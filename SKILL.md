---
name: gputune
description: Drive a systematic GPU hyperparameter tuning sweep from a natural-language request. Introspects any CLI training script, auto-detects GPUs and concurrency, chooses a search strategy with the user, generates a YAML config, runs the sweep crash-safely, and reports the best configuration with significance analysis.
---

# gputune — LLM-Driven Hyperparameter Tuning

You are helping the user run a systematic hyperparameter sweep with **gputune**, a
generic GPU tuning framework. The whole flow is conversational: the user describes
*what* to tune in natural language, and you drive the framework end-to-end.

## When to use this skill

Use this when the user wants to **tune hyperparameters** of a training script —
e.g. "tune the learning rate and batch size of train.py", "find the best config
for 50 experiments", "run a Bayesian optimization on my model". Do NOT use it for
single training runs, debugging, or non-hyperparameter tasks.

## The workflow (8 steps)

Follow these steps in order. **Ask the user before steps that require their
judgment** (marked 👤). Never skip the asking steps — they prevent costly mistakes.

### Step 1 — Understand the request 👤
Clarify from the user's natural-language request:
- **Which script** to tune (path to the `.py` training file).
- **Which parameters** to sweep and their ranges (if not stated, propose based on
  introspection in step 2).
- **Budget**: how many experiments (total), and epochs/steps each.
- **Goal metric**: what defines "best" (accuracy? loss? a domain metric?).

### Step 2 — Adapt the script
```bash
cd <project_dir>
gputune init <script.py> -o sweep.yaml
```
This introspects the script's `argparse` and generates a `sweep.yaml` template.
Review the output with the user. 👤 **Confirm the primary metric** (the template
leaves `metrics.primary.path` as a placeholder — read the script's evaluation
code to determine the right metric, then ask the user to confirm). If the script
doesn't already write a `metrics.json`-style done-marker, set `done_marker` to
whatever file it does produce at the end.

### Step 3 — Detect hardware
```bash
gputune detect
```
Shows available GPUs. If the user knows the per-job VRAM, pass `--peak <GB>` to
get the concurrency estimate immediately. Otherwise, proceed to probe.

### Step 4 — Probe VRAM (if auto concurrency)
```bash
gputune probe "<training command with minimal steps>" --gpu 0
```
Runs the command briefly and measures peak VRAM, then recommends slots-per-GPU.
Skip this if the user set `per_job_peak_gb` in the YAML or passed `--peak`.

### Step 5 — Choose search strategy 👤
Ask the user which sampling strategy fits their goal:
- **Grid** — exhaustive over explicit value lists. Best for few knobs, full
  coverage. *(e.g. "I want to try these exact lr and width values.")*
- **Random** — sample N configs from distributions. Good for large spaces.
- **Bayesian** — Optuna TPE; uses results to guide the next batch. Most
  sample-efficient for large spaces. *(needs `pip install gputune[bayesian]`)*
- **Staged** — manually-defined phases (baseline variance → single-factor →
  combos → confirmation). Best for rigorous scientific studies.

Set `sampler.strategy` in the YAML accordingly. Fill in `search_space` with the
parameter ranges confirmed in step 1.

### Step 6 — Launch the sweep
```bash
gputune sweep -c sweep.yaml
```
This runs in the **foreground** (blocking). For long sweeps, run it in the
background and poll with `gputune status`:
```bash
nohup gputune sweep -c sweep.yaml > sweep.log 2>&1 &
gputune status -c sweep.yaml   # check progress anytime
```
The scheduler is **crash-safe**: if it dies or the machine reboots, re-running
`gputune sweep` resumes exactly where it stopped (completed experiments are
skipped; orphaned training jobs are reclaimed).

### Step 7 — Monitor
```bash
gputune status -c sweep.yaml
```
Shows each experiment's status (done/running/failed/pending) and a summary.
For Bayesian/staged sweeps, check periodically and feed results back.

### Step 8 — Report 👤
```bash
gputune report -c sweep.yaml --top 20
```
Generates a ranked leaderboard + significance analysis (baseline seed-variance
threshold). Present the top results to the user with a recommendation. The best
config's full hyperparameters are in `leaderboard.tsv`.

## Key principles

1. **Never modify the training script.** gputune wraps it (zero intrusion). If
   the script needs changes to output metrics, generate a wrapper or ask the user
   to add a metrics dump — don't edit training logic.
2. **Always confirm the metric before launching.** A wrong `metrics.primary.path`
   means the sweep optimizes the wrong thing. Read the script's eval code.
3. **Respect the budget.** Grid search on 5 parameters × 5 values = 3125 runs.
   Suggest random/Bayesian if the user's budget is smaller than the grid.
4. **Disk safety.** gputune auto-prunes failed runs' large artifacts. But if the
   user is running many experiments, confirm disk headroom in step 3.

## Configuration reference (sweep.yaml)

```yaml
task:
  command: "python train.py"        # training command
  done_marker: "metrics.json"       # file whose existence = success
  experiment_id_arg: "--run_name"   # flag receiving the experiment ID
  gpu_env: "CUDA_VISIBLE_DEVICES"   # GPU pinning env var
  run_dir: "runs/{exp_id}"          # output directory template
  workdir: "."                      # where the command runs

metrics:
  primary: {path: "val_accuracy", direction: max}
  secondary: [{path: "val_loss", direction: min}]

sampler:
  strategy: grid                     # grid|random|bayesian|staged
  base: {lr: 1e-3, batch_size: 32}   # baseline config
  search_space:
    lr: {values: [1e-4, 1e-3, 1e-2]}
    batch_size: {values: [16, 32, 64]}
    # OR for random/bayesian:
    # lr: {min: 1e-4, max: 1e-2, log: true}

resources:
  gpus: auto                         # auto-detect or [0,1,2,3]
  slots_per_gpu: auto                # auto-estimate or integer
  per_job_peak_gb: 0.0               # 0 = probe at sweep start
  max_runtime_hours: 4.0
  min_free_gb: 8.0
```

## Troubleshooting

- **"No GPUs detected"** → CPU-only mode. Set `slots_per_gpu: 1` and remove the
  gpu_env (or keep it; the wrapper will just see CPU).
- **OOM during probe/sweep** → lower `slots_per_gpu` or `per_job_peak_gb`.
- **optuna not installed** → `pip install gputune[bayesian]` for Bayesian strategy.
- **Experiments keep failing** → check `runs/<exp_id>/FAILED` for the reason;
  read the log at `runs/logs/<exp_id>.log`.
