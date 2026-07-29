"""Command-line interface for gputune.

Six subcommands map to the LLM-driven workflow steps:

    gputune init <script.py>    # introspect argparse → generate sweep.yaml + wrapper
    gputune detect              # show GPUs + concurrency estimate
    gputune probe <cmd>         # measure per-job peak VRAM
    gputune sweep               # run the sweep (blocking; resumes on restart)
    gputune status              # live progress of running/completed experiments
    gputune report              # leaderboard + significance analysis

Each command is thin — the real logic lives in the library modules. This keeps
the CLI easy for both humans and LLMs to call (one command per step, clear
output).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__


def _cmd_init(args: argparse.Namespace) -> int:
    """Introspect a training script and generate a sweep.yaml template + wrapper."""
    from .adapter import introspect_argparse, generate_wrapper
    from .config import SweepConfig, TaskSpec, MetricSpec
    import yaml

    script = Path(args.script)
    if not script.exists():
        print(f"Error: script not found: {script}", file=sys.stderr)
        return 1
    specs = introspect_argparse(script)
    print(f"Introspected {len(specs)} arguments from {script.name}:")
    for s in specs:
        default_str = f" (default: {s.default!r})" if s.default is not None else ""
        print(f"  {s.flag:<30} {s.type:<6}{default_str}")
    # Generate a sweep.yaml template using the introspected defaults as base.
    base = {}
    for s in specs:
        if s.default is not None and s.name not in ("run_name", "data_path"):
            base[s.name] = s.default
    template = {
        "task": {
            "command": f"python {script.name}",
            "done_marker": "metrics.json",
            "experiment_id_arg": next(
                (s.name for s in specs if "run_name" in s.name or "exp" in s.name),
                "--run_name",
            ),
            "gpu_env": "CUDA_VISIBLE_DEVICES",
            "run_dir": "runs/{exp_id}",
        },
        "metrics": {
            "primary": {"path": "REPLACE_WITH_YOUR_PRIMARY_METRIC", "direction": "max"},
        },
        "sampler": {
            "strategy": "grid",
            "base": base,
            "search_space": {
                "# TODO": "add parameters to sweep, e.g. lr: {values: [1e-3, 1e-2]}",
            },
        },
        "resources": {
            "gpus": "auto",
            "slots_per_gpu": "auto",
        },
    }
    out = Path(args.output or "sweep.yaml")
    out.write_text(yaml.dump(template, default_flow_style=False, sort_keys=False))
    print(f"\nWrote {out} — edit the metrics.primary.path and search_space, then run:")
    print(f"  gputune sweep --config {out}")
    # Also generate a wrapper.
    cfg = SweepConfig(task=TaskSpec(done_marker="metrics.json"))
    wrapper = generate_wrapper(script, cfg)
    print(f"Wrote wrapper: {wrapper}")
    return 0


def _cmd_detect(args: argparse.Namespace) -> int:
    """Detect GPUs and show the concurrency estimate."""
    from .gpu import detect_gpus, estimate_concurrency, format_gpu_report
    gpus = detect_gpus()
    if args.peak:
        conc = estimate_concurrency(gpus, per_job_peak_gb=args.peak)
        print(format_gpu_report(gpus, conc))
    else:
        print(format_gpu_report(gpus))
        if gpus:
            print("\n(No --peak given; run `gputune probe` to measure per-job VRAM, "
                  "or set resources.per_job_peak_gb in sweep.yaml.)")
    return 0


def _cmd_probe(args: argparse.Namespace) -> int:
    """Measure per-job peak VRAM by running a command briefly."""
    from .probe import run_probe
    import shlex
    cmd = shlex.split(args.command)
    gpu = int(args.gpu) if args.gpu is not None else None
    peak = run_probe(cmd, gpu_index=gpu, timeout=args.timeout)
    print(f"Peak VRAM: {peak:.3f} GB")
    if peak > 0:
        from .gpu import detect_gpus, estimate_concurrency, format_gpu_report
        gpus = detect_gpus()
        conc = estimate_concurrency(gpus, peak)
        print(format_gpu_report(gpus, conc))
    return 0 if peak > 0 else 1


def _cmd_sweep(args: argparse.Namespace) -> int:
    """Run the sweep described in sweep.yaml (blocking; resumes on restart)."""
    from .config import load_config
    from .sampler import create_sampler
    from .scheduler import Scheduler
    from .adapter import introspect_argparse
    import shlex

    cfg = load_config(args.config)
    sampler = create_sampler(cfg)
    experiments = sampler.generate()
    # Introspect the training script for correct argv construction.
    cmd_parts = shlex.split(cfg.task.command)
    script = cmd_parts[-1] if len(cmd_parts) >= 2 else None
    arg_specs = introspect_argparse(script) if script and Path(script).exists() else None
    sched = Scheduler(cfg)
    sched.resolve_resources()
    sched.run(experiments, arg_specs=arg_specs)
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    """Show live progress of all experiments."""
    from .config import load_config
    from . import markers
    from .sampler import create_sampler
    cfg = load_config(args.config)
    sampler = create_sampler(cfg)
    experiments = sampler.generate()
    stale_s = cfg.resources.started_stale_hours * 3600
    counts = {"done": 0, "running": 0, "failed": 0, "pending": 0}
    rows = []
    for e in experiments:
        st = markers.status_of(cfg.runs_root, e.exp_id, cfg.task.done_marker, stale_s)
        counts[st] += 1
        rows.append((e.exp_id, e.phase, st))
    # Print table.
    print(f"\n{'exp_id':<36} {'phase':<10} {'status':<10}")
    print("-" * 58)
    for eid, phase, st in rows:
        print(f"{eid:<36} {phase:<10} {st:<10}")
    print("-" * 58)
    print(f"summary: {counts['done']} done, {counts['running']} running, "
          f"{counts['failed']} failed, {counts['pending']} pending "
          f"({len(experiments)} total)")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    """Generate leaderboard + significance analysis."""
    from .config import load_config
    from .sampler import create_sampler
    from .leaderboard import collect_results, format_report, write_leaderboard
    cfg = load_config(args.config)
    sampler = create_sampler(cfg)
    experiments = sampler.generate()
    results = collect_results(cfg, experiments)
    if not results:
        print("No completed runs found yet.")
        return 1
    out = Path(args.output or "leaderboard.tsv")
    write_leaderboard(results, cfg, out)
    print(format_report(results, cfg, top=args.top))
    print(f"\nWrote {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="gputune",
        description="Generic GPU hyperparameter tuning framework.",
    )
    p.add_argument("--version", action="version", version=f"gputune {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    # init
    p_init = sub.add_parser("init", help="introspect a training script → generate sweep.yaml + wrapper")
    p_init.add_argument("script", help="path to the training script (.py)")
    p_init.add_argument("-o", "--output", default="sweep.yaml", help="output config path")
    p_init.set_defaults(func=_cmd_init)

    # detect
    p_det = sub.add_parser("detect", help="detect GPUs + show concurrency estimate")
    p_det.add_argument("--peak", type=float, default=None,
                       help="per-job peak VRAM in GB (skip probing)")
    p_det.set_defaults(func=_cmd_detect)

    # probe
    p_probe = sub.add_parser("probe", help="measure per-job peak VRAM")
    p_probe.add_argument("command", help="training command to probe (quoted)")
    p_probe.add_argument("--gpu", type=int, default=None, help="GPU index to probe on")
    p_probe.add_argument("--timeout", type=int, default=120, help="probe timeout (seconds)")
    p_probe.set_defaults(func=_cmd_probe)

    # sweep
    p_sweep = sub.add_parser("sweep", help="run the sweep (blocking; resumes on restart)")
    p_sweep.add_argument("-c", "--config", default="sweep.yaml", help="config file path")
    p_sweep.set_defaults(func=_cmd_sweep)

    # status
    p_status = sub.add_parser("status", help="show live experiment progress")
    p_status.add_argument("-c", "--config", default="sweep.yaml", help="config file path")
    p_status.set_defaults(func=_cmd_status)

    # report
    p_report = sub.add_parser("report", help="generate leaderboard + analysis")
    p_report.add_argument("-c", "--config", default="sweep.yaml", help="config file path")
    p_report.add_argument("-o", "--output", default="leaderboard.tsv", help="output TSV path")
    p_report.add_argument("--top", type=int, default=20, help="show top N results")
    p_report.set_defaults(func=_cmd_report)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
