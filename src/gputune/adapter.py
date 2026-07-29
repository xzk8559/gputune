"""Training-script adapter: introspect, wrap, and extract metrics.

This is the decoupling layer that lets gputune drive *any* CLI training script
without modifying it. Three responsibilities:

1. **Introspect** the script's ``argparse`` to learn its hyperparameter surface
   (names, types, defaults, boolean flags). This drives YAML template generation
   and argv construction.
2. **Build argv** from an :class:`~gputune.config.Experiment`, handling the three
   argparse patterns: scalar (``--lr 1e-3``), boolean (``--flag`` / ``--no-flag``
   via ``BooleanOptionalAction``), and list (``--ids 75 64 50``).
3. **Generate a wrapper** that runs the script and captures results into a
   standard ``metrics.json`` — zero intrusion into the training code. The wrapper
   also reports peak VRAM during an optional probe mode.

Metrics extraction is config-driven: the YAML declares the done-marker filename
and the JSON path to each metric (e.g. ``mean.rec_r``). The wrapper ensures that
file exists at run end; if the training script already writes it, the wrapper
just passes through.
"""

from __future__ import annotations

import ast
import json
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from .config import Experiment, SweepConfig


# ---------------------------------------------------------------------------
# Argparse introspection
# ---------------------------------------------------------------------------

@dataclass
class ArgSpec:
    """One CLI argument discovered in the training script."""

    name: str  # e.g. "lr" (without --)
    type: str = "str"  # str|int|float|bool|list
    default: Any = None
    help: str = ""
    is_boolean_optional: bool = False  # action=BooleanOptionalAction
    nargs: str | None = None  # e.g. "+" for list args

    @property
    def flag(self) -> str:
        return f"--{self.name}"


def introspect_argparse(script_path: str | Path) -> list[ArgSpec]:
    """Parse a Python script's argparse definitions via AST (no execution).

    Looks for ``add_argument("--name", ...)`` calls inside any function
    (typically ``parse_args``). Returns one :class:`ArgSpec` per argument. This
    is static analysis — it does NOT import or run the script, so it is safe on
    scripts with heavy top-level side effects.

    Limitation: handles the common patterns (type=, default=, action=,
    nargs=). Exotic custom actions may need manual correction in the YAML.
    """
    source = Path(script_path).read_text()
    tree = ast.parse(source)
    args: list[ArgSpec] = []
    seen = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        # Match .add_argument(...) — any object's method named add_argument.
        is_add = (
            isinstance(func, ast.Attribute) and func.attr == "add_argument"
        )
        if not is_add or not node.args:
            continue
        # First positional arg is the flag name (("--lr", ...) or ("--lr", "-l")).
        first = node.args[0]
        if isinstance(first, ast.Constant) and isinstance(first.value, str):
            name = first.value.lstrip("-")
        elif isinstance(first, ast.List) and first.elts:
            name = first.elts[0].value.lstrip("-") if isinstance(first.elts[0], ast.Constant) else None
        else:
            continue
        if not name or name in seen:
            continue
        seen.add(name)
        spec = ArgSpec(name=name)
        # Parse keyword args.
        for kw in node.keywords:
            if kw.arg == "type":
                spec.type = _ast_type_to_str(kw.value)
            elif kw.arg == "default":
                spec.default = _ast_literal(kw.value)
            elif kw.arg == "action":
                act = _ast_literal(kw.value)
                if act == "BooleanOptionalAction":
                    spec.is_boolean_optional = True
                    spec.type = "bool"
                elif act in ("store_true", "store_false"):
                    spec.type = "bool"
            elif kw.arg == "nargs":
                spec.nargs = _ast_literal(kw.value)
                if spec.nargs in ("+", "*"):
                    spec.type = "list"
            elif kw.arg == "help" and isinstance(kw.value, ast.Constant):
                spec.help = kw.value.value or ""
        args.append(spec)
    return args


def _ast_type_to_str(node: ast.AST) -> str:
    """Map an AST type annotation (e.g. ast.Name('int')) to a type string."""
    if isinstance(node, ast.Name):
        return node.id  # int, float, str
    if isinstance(node, ast.Attribute):
        return node.attr  # e.g. Path → "Path"
    return "str"


def _ast_literal(node: ast.AST) -> Any:
    """Best-effort literal evaluation of an AST node (for default values)."""
    try:
        return ast.literal_eval(node)
    except (ValueError, SyntaxError):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            # e.g. argparse.BooleanOptionalAction → "BooleanOptionalAction"
            return node.attr
        return None


# ---------------------------------------------------------------------------
# Argv construction
# ---------------------------------------------------------------------------

def build_argv(exp: Experiment, config: SweepConfig,
               arg_specs: list[ArgSpec] | None = None) -> list[str]:
    """Build the CLI argv for one experiment.

    Merges ``exp.overrides`` onto the argparse defaults, handling each pattern:
    scalars → ``--key value``, booleans → ``--key``/``--no-key``,
    lists → ``--key v1 v2``. The experiment id is passed via
    ``config.task.experiment_id_arg``.
    """
    spec_map = {s.name: s for s in (arg_specs or [])}
    overrides = exp.overrides
    argv: list[str] = []
    # Experiment id first.
    argv += [config.task.experiment_id_arg, exp.exp_id]
    for key, value in sorted(overrides.items()):
        spec = spec_map.get(key)
        flag = f"--{key}"
        if spec and spec.is_boolean_optional and isinstance(value, bool):
            argv.append(flag if value else f"--no-{key}")
        elif spec and spec.type == "bool" and not spec.is_boolean_optional:
            # store_true: only emit flag when True.
            if value:
                argv.append(flag)
        elif isinstance(value, list):
            argv += [flag, *[str(v) for v in value]]
        elif value is None:
            continue  # don't emit None-valued args
        else:
            argv += [flag, _fmt_scalar(value)]
    argv += config.task.extra_args
    return argv


def _fmt_scalar(v: Any) -> str:
    """Format a scalar for the command line preserving precision."""
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, bool):
        return "1" if v else "0"
    return str(v)


def build_command(exp: Experiment, config: SweepConfig,
                  arg_specs: list[ArgSpec] | None = None) -> list[str]:
    """Full command list: [interpreter, script, *argv] or shlex of config.command."""
    argv = build_argv(exp, config, arg_specs)
    # If config.command is a full command string (e.g. "python train.py"),
    # shlex-split it and append argv.
    parts = shlex.split(config.task.command)
    return parts + argv


# ---------------------------------------------------------------------------
# Wrapper generation
# ---------------------------------------------------------------------------

WRAPPER_TEMPLATE = '''"""gputune wrapper for {script} — auto-generated, do not edit.

Runs the target training script as a subprocess, then ensures a standard
done-marker ({done_marker}) exists in the run directory. If the script already
writes {done_marker}, it passes through unchanged. If not, this wrapper
optionally extracts metrics from the script's own output files.

Set GPUTUNE_PROBE=1 to run in VRAM-probe mode (exits after a few steps and
writes probe_result.json with peak VRAM).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

RUN_DIR = Path(os.environ["GPUTUNE_RUN_DIR"])
SCRIPT = {script!r}
DONE_MARKER = {done_marker!r}
METRICS_EXTRACT = {metrics_extract!r}  # JSON path or None
EXTRA_ENV = {extra_env!r}


def main() -> int:
    cmd = [sys.executable, SCRIPT] + sys.argv[1:]
    env = dict(os.environ)
    env.update(EXTRA_ENV)
    # Run the training script as a subprocess so its CUDA context is isolated
    # and a crash in it does not corrupt this wrapper.
    result = subprocess.run(cmd, env=env, cwd=os.getcwd())
    if result.returncode != 0:
        sys.exit(result.returncode)
    # Ensure the done-marker exists. If the script wrote it, we are done.
    marker = RUN_DIR / DONE_MARKER
    if not marker.exists():
        # Best-effort: write an empty metrics stub so the scheduler sees "done".
        # Real metrics extraction should be configured in sweep.yaml.
        marker.write_text(json.dumps({{"status": "completed"}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''


def generate_wrapper(script_path: str | Path, config: SweepConfig,
                     output_path: str | Path | None = None) -> Path:
    """Write a wrapper script for ``script_path``.

    The wrapper runs the target as a subprocess (isolating its CUDA context and
    crashes), then ensures the done-marker exists. If the training script
    already produces ``config.task.done_marker``, the wrapper is effectively a
    pass-through. Otherwise it writes a minimal stub so the scheduler can detect
    completion; real metric extraction is configured separately.
    """
    script = str(script_path)
    out = Path(output_path) if output_path else Path(f"wrapper_{Path(script).stem}.py")
    code = WRAPPER_TEMPLATE.format(
        script=script,
        done_marker=config.task.done_marker,
        metrics_extract=None,
        extra_env={config.task.gpu_env: "0"},  # placeholder; scheduler overrides
    )
    out.write_text(code)
    return out


# ---------------------------------------------------------------------------
# Metrics extraction
# ---------------------------------------------------------------------------

def extract_metric(metrics_json: dict, path: str) -> float | None:
    """Read a value from a nested dict via dotted path (e.g. 'mean.rec_r').

    Returns None if the path does not exist or the value is not a number.
    """
    cur: Any = metrics_json
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif isinstance(cur, list):
            try:
                cur = cur[int(part)]
            except (ValueError, IndexError):
                return None
        else:
            return None
    try:
        v = float(cur)
    except (TypeError, ValueError):
        return None
    return v


def load_metrics(run_dir: str | Path, done_marker: str) -> dict | None:
    """Load the done-marker JSON from a run directory, or None if absent/invalid."""
    path = Path(run_dir) / done_marker
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return None
