# gputune

> Generic GPU hyperparameter tuning framework — wraps any CLI training script,
> auto-adapts to single/multi-GPU, and drives the whole sweep from natural
> language via an LLM.

gputune takes a training script you already have and runs a systematic
hyperparameter sweep across your GPUs — without modifying the script. It
introspects the script's `argparse`, generates a declarative YAML config,
auto-detects how many jobs can run concurrently on each GPU, and manages the
whole sweep with crash-safe reliability (survives restarts, reclaims orphaned
jobs, prunes disk automatically).

## Why

Hand-rolled tuning scripts work for 5 experiments. At 50–100+ they break in
predictable ways: race conditions on simultaneous completion, orphaned processes
after a restart, disk filling up, no significance analysis. gputune is the
infrastructure extracted from a real 100-experiment GPU tuning campaign — every
reliability mechanism in it was learned from a bug that actually happened.

## Install

```bash
cd /root/shared-nvme/gputune
pip install -e .
# Optional: Bayesian optimization strategy
pip install -e ".[bayesian]"
```

## Quick start

```bash
# 1. Introspect your training script → generate sweep.yaml
gputune init train.py

# 2. Edit sweep.yaml: set metrics.primary.path and search_space

# 3. Check your GPUs
gputune detect

# 4. Run the sweep
gputune sweep -c sweep.yaml

# 5. Check progress (anytime, even mid-sweep)
gputune status -c sweep.yaml

# 6. Get the ranked results
gputune report -c sweep.yaml
```

## LLM-driven workflow

gputune ships with a `SKILL.md` that lets an AI assistant drive the entire flow
from a natural-language request:

> **User**: "Tune the learning rate (1e-4 to 1e-2) and width (128/256/512) of
> train.py, 30 experiments, maximize val_accuracy."

The assistant then: introspects the script, confirms the metric with you,
detects GPUs, asks which search strategy (grid/random/Bayesian), generates the
YAML, launches the sweep, monitors it, and reports the best config with
significance analysis. See `SKILL.md` for the full 8-step protocol.

## Features

### Wraps any CLI training script
- **Zero intrusion**: never modifies your training code.
- AST-based `argparse` introspection discovers all hyperparameters (names,
  types, defaults, boolean flags, list args).
- Generates a thin wrapper that ensures a standard done-marker exists.

### Auto-adapts to GPU topology
- Detects single GPU, multiple GPUs, or CPU-only — same config works everywhere.
- Probes per-job peak VRAM (runs a few warmup steps, reads
  `torch.cuda.max_memory_allocated()`), then estimates safe concurrency per GPU.
- No manual `slots_per_gpu` guessing.

### Four search strategies
| Strategy | When to use |
|---|---|
| **Grid** | Few knobs, want exhaustive coverage |
| **Random** | Large space, fixed budget |
| **Bayesian** | Large space, want sample-efficiency (Optuna TPE) |
| **Staged** | Rigorous scientific study (baseline variance → single-factor → combos → confirmation) |

### Crash-safe scheduling
Every reliability mechanism was learned from a real bug:

| Mechanism | Prevents |
|---|---|
| STARTED/FAILED/done-marker file protocol | State loss on crash |
| Orphan reclamation before dispatch | Over-launch on restart (16 concurrent) |
| In-flight double-check (process + marker) | Relaunch race (overwrites run dir) |
| Drain-exit marker check | Premature phase completion after restart |
| FAILED marker | Infinite retry of crashing configs |
| Process-group kill (`killpg`) | GPU memory leaks from orphaned workers |
| Disk guard + auto-prune | Disk-full corruption |

### Config-driven metric extraction
- Declare metrics as dotted JSON paths: `mean.rec_r`, `val_accuracy`, `mse`.
- Leaderboard sorts by primary metric (NaN-safe), with secondary tiebreakers.
- Baseline seed-variance → +2σ significance threshold.

## Configuration

See `examples/lstm_bridge/sweep.yaml` for a complete, commented example. The
key sections:

```yaml
task:        # how to run + identify the training script
metrics:     # what to optimize (primary + secondary)
sampler:     # strategy + base config + search space
resources:   # GPUs, concurrency, runtime/disk limits
```

## Architecture

```
src/gputune/
├── gpu.py          # GPU detection + concurrency estimation
├── probe.py        # per-job VRAM peak probing
├── config.py       # YAML parsing + experiment representation
├── sampler.py      # Grid / Random / Bayesian / Staged samplers
├── adapter.py      # argparse introspection + wrapper generation + argv building
├── markers.py      # STARTED/FAILED/done-marker state machine
├── scheduler.py    # core GPU slot scheduler (crash-safe, restart-resilient)
├── leaderboard.py  # result collection + ranking + significance analysis
└── cli.py          # gputune init/detect/probe/sweep/status/report
```

## Python API

```python
from gputune.config import load_config
from gputune.sampler import create_sampler
from gputune.scheduler import Scheduler
from gputune.adapter import introspect_argparse

cfg = load_config("sweep.yaml")
experiments = create_sampler(cfg).generate()
arg_specs = introspect_argparse("train.py")

sched = Scheduler(cfg)
sched.resolve_resources()
sched.run(experiments, arg_specs=arg_specs)
```

## Limitations

- **No distributed training**: each experiment runs on one GPU (no DDP/DataParallel).
  Multiple experiments share a GPU via time-slicing.
- **No database**: state is file-based (STARTED/FAILED markers). This is a feature
  for portability, not a limitation — it makes the scheduler stateless and
  inspectable.
- **Linux-only**: the orphan reclamation scans `/proc`. macOS/Windows would need
  a different process-discovery mechanism.

## License

MIT
