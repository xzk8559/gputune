"""YAML sweep configuration parsing and validation.

A sweep is described declaratively in a ``sweep.yaml`` file. This module loads
it into typed dataclasses, validates the shape, and resolves ``auto`` values
(GPU count, slots-per-GPU) at load time or lazily (after probing).

The config is the *single source of truth* for the whole framework: the
scheduler, adapter, and leaderboard all read from one :class:`SweepConfig`.
This keeps the LLM-driven workflow simple — the LLM writes one YAML, then runs
``gputune sweep``.

Example ``sweep.yaml``::

    task:
      command: "python train.py"
      done_marker: "metrics.json"
      experiment_id_arg: "--run_name"
      gpu_env: "CUDA_VISIBLE_DEVICES"

    metrics:
      primary: {path: "mean.rec_r", direction: max}
      secondary: [{path: "mean.residual_mae_mm", direction: min}]

    sampler:
      strategy: grid
      base: {lr: 1.2e-3, width: 256}
      search_space:
        lr: {values: [6.0e-4, 1.2e-3, 1.8e-3]}
        width: {values: [256, 288]}

    resources:
      gpus: auto
      slots_per_gpu: auto
      max_runtime_hours: 4.0
      min_free_gb: 8.0
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class MetricSpec:
    """One ranking metric: where to find it and which direction is better."""

    path: str  # dotted JSON path into the done-marker, e.g. "mean.rec_r"
    direction: Literal["max", "min"] = "max"

    @property
    def is_max(self) -> bool:
        return self.direction == "max"


@dataclass
class TaskSpec:
    """How to invoke and identify a completed training run."""

    command: str = "python train.py"  # command template (exp_id appended via experiment_id_arg)
    done_marker: str = "metrics.json"  # file whose existence signals success
    experiment_id_arg: str = "--run_name"  # CLI flag that receives the exp_id
    gpu_env: str = "CUDA_VISIBLE_DEVICES"  # env var for GPU pinning
    run_dir_template: str = "runs/{exp_id}"  # output dir template
    extra_args: list[str] = field(default_factory=list)  # fixed args appended to every run
    workdir: str = "."  # cwd for the training command


@dataclass
class ResourceSpec:
    """Hardware resource limits and auto-detection switches."""

    gpus: list[int] | Literal["auto"] = "auto"
    slots_per_gpu: int | Literal["auto"] = "auto"
    per_job_peak_gb: float = 0.0  # 0 = probe at sweep start
    max_runtime_hours: float = 4.0
    min_free_gb: float = 8.0
    prune_free_gb: float = 5.0  # critical threshold below which we prune
    prune_globs: list[str] = field(default_factory=lambda: ["*.pt", "*.npz", "*.ckpt"])
    poll_interval: float = 90.0  # seconds between scheduler polls
    launch_stagger: float = 5.0  # seconds between consecutive launches
    started_stale_hours: float = 6.0  # STARTED marker max age before considered stale


@dataclass
class SweepConfig:
    """The fully-resolved sweep configuration."""

    task: TaskSpec = field(default_factory=TaskSpec)
    metrics_primary: MetricSpec = field(default_factory=lambda: MetricSpec("score", "max"))
    metrics_secondary: list[MetricSpec] = field(default_factory=list)
    sampler_strategy: str = "grid"  # grid|random|bayesian|staged
    sampler_spec: dict[str, Any] = field(default_factory=dict)  # raw sampler config
    base: dict[str, Any] = field(default_factory=dict)  # baseline hyperparameter values
    search_space: dict[str, Any] = field(default_factory=dict)  # what to vary
    resources: ResourceSpec = field(default_factory=ResourceSpec)
    config_path: Path | None = None  # where this was loaded from (for relative paths)
    # Resolved at sweep-start (not in YAML):
    resolved_gpus: list[int] = field(default_factory=list)
    resolved_slots: dict[int, int] = field(default_factory=dict)

    def run_dir(self, exp_id: str) -> Path:
        """Absolute path to one experiment's output directory.

        Relative run_dir is resolved against ``task.workdir`` (where the
        training command runs), NOT the config file's location — so a sweep.yaml
        in one directory can point at a training project in another.
        """
        d = Path(self.task.run_dir_template.format(exp_id=exp_id))
        if not d.is_absolute():
            d = Path(self.task.workdir) / d
        return d

    @property
    def runs_root(self) -> Path:
        """The directory containing all experiment subdirectories.

        Resolved from the run_dir_template by substituting a sentinel and
        taking the parent, so ``runs/{exp_id}`` → ``runs/`` (not ``runs/``'s
        parent, which ``run_dir("").parent`` would wrongly give).
        """
        sentinel = self.run_dir("__GPUTUNE_SENTINEL__")
        return sentinel.parent

    @property
    def done_marker_path(self) -> str:
        return self.task.done_marker


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _parse_metric(raw: dict | str) -> MetricSpec:
    if isinstance(raw, str):
        # Shorthand: "mean.rec_r" → MetricSpec(path, direction="max")
        return MetricSpec(path=raw)
    return MetricSpec(
        path=raw["path"],
        direction=raw.get("direction", "max"),
    )


def load_config(path: str | Path) -> SweepConfig:
    """Load and validate a sweep.yaml file into a :class:`SweepConfig`.

    Raises ``ValueError`` with a helpful message on schema errors (missing
    required keys, bad metric direction, unknown strategy).
    """
    path = Path(path)
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: top-level YAML must be a mapping, got {type(raw)}")

    task_raw = raw.get("task", {})
    task = TaskSpec(
        command=task_raw.get("command", "python train.py"),
        done_marker=task_raw.get("done_marker", "metrics.json"),
        experiment_id_arg=task_raw.get("experiment_id_arg", "--run_name"),
        gpu_env=task_raw.get("gpu_env", "CUDA_VISIBLE_DEVICES"),
        run_dir_template=task_raw.get("run_dir", "runs/{exp_id}"),
        extra_args=list(task_raw.get("extra_args", [])),
        workdir=task_raw.get("workdir", "."),
    )

    metrics_raw = raw.get("metrics", {})
    primary_raw = metrics_raw.get("primary", "score")
    primary = _parse_metric(primary_raw) if not isinstance(primary_raw, MetricSpec) else primary_raw
    secondary = [
        _parse_metric(m) for m in metrics_raw.get("secondary", [])
    ]

    sampler_raw = raw.get("sampler", {})
    strategy = sampler_raw.get("strategy", "grid")
    if strategy not in ("grid", "random", "bayesian", "staged"):
        raise ValueError(
            f"sampler.strategy must be grid|random|bayesian|staged, got {strategy!r}"
        )

    base = dict(sampler_raw.get("base", {}))
    search_space = dict(sampler_raw.get("search_space", {}))

    res_raw = raw.get("resources", {})
    gpus_raw = res_raw.get("gpus", "auto")
    resources = ResourceSpec(
        gpus=gpus_raw if gpus_raw == "auto" else [int(g) for g in gpus_raw],
        slots_per_gpu=res_raw.get("slots_per_gpu", "auto"),
        per_job_peak_gb=float(res_raw.get("per_job_peak_gb", 0.0)),
        max_runtime_hours=float(res_raw.get("max_runtime_hours", 4.0)),
        min_free_gb=float(res_raw.get("min_free_gb", 8.0)),
        prune_free_gb=float(res_raw.get("prune_free_gb", 5.0)),
        prune_globs=list(res_raw.get("prune_globs", ["*.pt", "*.npz", "*.ckpt"])),
        poll_interval=float(res_raw.get("poll_interval", 90.0)),
        launch_stagger=float(res_raw.get("launch_stagger", 5.0)),
        started_stale_hours=float(res_raw.get("started_stale_hours", 6.0)),
    )

    cfg = SweepConfig(
        task=task,
        metrics_primary=primary,
        metrics_secondary=secondary,
        sampler_strategy=strategy,
        sampler_spec=sampler_raw,
        base=base,
        search_space=search_space,
        resources=resources,
        config_path=path,
    )
    return cfg


# ---------------------------------------------------------------------------
# Experiment representation
# ---------------------------------------------------------------------------

@dataclass
class Experiment:
    """One hyperparameter configuration to run."""

    exp_id: str
    overrides: dict[str, Any]  # full merged config (base + delta)
    phase: str = "main"
    note: str = ""

    @property
    def delta(self) -> dict[str, Any]:
        """Only the keys that differ from base (for logging)."""
        return self.overrides  # caller computes delta against base if needed


def make_exp_id(overrides: dict[str, Any], base: dict[str, Any], prefix: str = "") -> str:
    """Generate a readable experiment ID from the parameters that differ from base.

    E.g. base={lr:1.2e-3,width:256}, overrides={lr:1.8e-3,width:256} → "lr1p8e3".
    Falls back to a short hash if no differences or values are unstringifiable.
    """
    diffs = {k: v for k, v in overrides.items() if base.get(k) != v}
    if not diffs:
        return f"{prefix}baseline" if prefix else "baseline"
    parts = []
    for k, v in sorted(diffs.items()):
        s = _value_to_id(v)
        parts.append(f"{k}{s}")
    name = "_".join(parts)
    return f"{prefix}{name}" if prefix else name


def _value_to_id(v: Any) -> str:
    """Compact, filesystem-safe string for an experiment ID."""
    if isinstance(v, bool):
        return "T" if v else "F"
    if isinstance(v, float):
        # 1.8e-3 → "1p8e3"; 0.05 → "0p05"; strip trailing zeros
        s = repr(v).replace(".", "p")
        return s
    if isinstance(v, int):
        return str(v)
    s = str(v).replace(" ", "").replace("/", "_").replace(".", "p")
    return s[:12]
