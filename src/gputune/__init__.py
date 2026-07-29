"""gputune — Generic GPU hyperparameter tuning framework.

A reusable infrastructure for systematic hyperparameter sweeps that:

* **Wraps any CLI training script** via a zero-intrusion adapter layer — no need
  to modify the training code. The adapter introspects ``argparse``, generates a
  thin wrapper that captures results into a standard ``metrics.json``, and builds
  the experiment command-line.
* **Auto-detects and adapts to the GPU topology** — single GPU, multiple GPUs,
  or CPU-only. It probes per-task peak VRAM and estimates how many jobs can run
  concurrently on each card (no manual ``slots_per_gpu`` guessing).
* **Survives crashes and restarts** — file-marker state (STARTED / FAILED /
  done-marker) persists across scheduler restarts; orphaned training processes
  are automatically reclaimed into their slots so a restart never over-launches.
* **Drives the whole sweep from natural language** — an LLM reads the request,
  adapts the script, chooses a search strategy, generates the YAML config, and
  monitors the run (see ``SKILL.md``).

Quick start::

    pip install -e .
    gputune init train.py          # introspect → generate sweep.yaml + wrapper
    gputune detect                 # show GPUs + concurrency estimate
    gputune sweep --config sweep.yaml
    gputune status                 # live progress
    gputune report                 # leaderboard + analysis

Public API (for programmatic use)::

    from gputune.config import load_config
    from gputune.scheduler import Scheduler

    cfg = load_config("sweep.yaml")
    sched = Scheduler(cfg)
    sched.run()                    # blocking; resumes on restart
"""

__version__ = "0.1.0"
__all__ = ["__version__"]
