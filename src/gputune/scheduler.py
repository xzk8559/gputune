"""Core GPU job scheduler — generic, crash-safe, restart-resilient.

This is the heart of gputune. It runs experiments concurrently across GPU
slots, where each job is pinned to ONE GPU (no cross-GPU training). Every
reliability mechanism here was learned the hard way during a real 100-experiment
tuning campaign — the docstrings cite the specific bug each pattern prevents.

Design principles
-----------------
* **File markers are the source of truth**, not the process table. A scheduler
  crash or restart must not lose state or over-launch. (markers.py)
* **Orphan reclamation before dispatch.** On restart, surviving jobs are
  re-adopted into slots *before* any new launch, or else every "free" slot fills
  with a duplicate (the "16 concurrent" bug).
* **In-flight exclusion is double-checked** (process-level AND marker-level) so
  a job in its final post-training eval (done-marker not yet written) is never
  relaunched into a freed slot.
* **Conservative disk guard.** Below a free-space threshold, prune before
  launching; below a critical threshold, halt.

The scheduler reads a :class:`~gputune.config.SweepConfig` and a list of
:class:`~gputune.config.Experiment` objects. It is agnostic to *what* the
training script is — that's the adapter's job.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from . import markers
from .adapter import build_command
from .config import Experiment, SweepConfig


def _log(msg: str) -> None:
    print(f"[gputune {time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Slot: one execution slot bound to one GPU
# ---------------------------------------------------------------------------

class Slot:
    """One execution slot on one GPU, holding at most one running process.

    Lifecycle::

        open ──launch(exp)──▶ running ──reap()──▶ open (done|failed)
                                  │
                                  └──timeout──▶  _kill() ──▶ open (failed)

    The slot does NOT own the experiment queue — it just runs whatever it's
    given and reports status. This keeps the scheduling policy in the
    :class:`Scheduler` and the execution mechanics here.
    """

    def __init__(self, gpu: int, slot: int, config: SweepConfig) -> None:
        self.gpu = gpu
        self.slot = slot
        self.config = config
        self.exp_id: str | None = None
        self.proc: subprocess.Popen | None = None
        self.log_path: Path | None = None
        self.logf = None  # declared here to avoid AttributeError on never-launched slots
        self.start_time: float = 0.0
        self.cmd: list[str] | None = None
        self._arg_specs = None  # cached argparse introspection

    @property
    def busy(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    @property
    def runs_root(self) -> Path:
        return self.config.runs_root

    def launch(self, exp: Experiment, arg_specs=None) -> None:
        """Spawn the training process for ``exp`` on this GPU.

        Writes the STARTED marker *twice* (pid='?' before Popen, real pid after)
        so a crash in the launch window leaves a detectable marker rather than
        none. Uses ``start_new_session=True`` so a later ``killpg`` reaches the
        whole process tree (CUDA workers, dataloaders) — killing only the parent
        leaks GPU memory.
        """
        self.exp_id = exp.exp_id
        self._arg_specs = arg_specs
        cmd = build_command(exp, self.config, arg_specs)
        self.cmd = cmd
        run_dir = self.config.run_dir(exp.exp_id)
        run_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = run_dir.parent.parent / "logs" / f"{exp.exp_id}.log"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        # Pin to this GPU (the only CUDA device the process will see).
        env[self.config.task.gpu_env] = str(self.gpu)
        env["GPUTUNE_RUN_DIR"] = str(run_dir)
        env["GPUTUNE_EXP_ID"] = exp.exp_id
        self.logf = self.log_path.open("w")
        # --- STARTED marker: pre-write with pid='?' (crash-safety) ---
        markers.mark_started(self.runs_root, exp.exp_id, pid="?")
        self.proc = subprocess.Popen(
            cmd, cwd=self.config.task.workdir, env=env,
            stdout=self.logf, stderr=subprocess.STDOUT,
            start_new_session=True,  # own process group → killpg reaches children
        )
        # --- STARTED marker: update with real pid ---
        markers.mark_started(self.runs_root, exp.exp_id, pid=self.proc.pid)
        self.start_time = time.time()
        _log(f"GPU{self.gpu}#{self.slot} LAUNCH {exp.exp_id} (pid {self.proc.pid})")

    def reap(self) -> str:
        """Check a slot. Returns 'done' | 'failed' | 'running' | 'open'.

        On process exit: determines done vs failed by the done-marker's existence
        (NOT the exit code — a script may exit 0 after a failed eval, or non-zero
        after writing results). Writes FAILED marker on failure to prevent
        infinite retry of a deterministically-crashing config. Clears STARTED.
        """
        if self.proc is None:
            return "open"
        rc = self.proc.poll()
        if rc is None:
            # Still running — enforce max runtime to kill stuck jobs.
            elapsed_h = (time.time() - self.start_time) / 3600.0
            if elapsed_h > self.config.resources.max_runtime_hours:
                _log(f"GPU{self.gpu}#{self.slot} TIMEOUT {self.exp_id} "
                     f"({elapsed_h:.1f}h) -> kill")
                self._kill()
                markers.mark_failed(self.runs_root, self.exp_id, f"timeout {elapsed_h:.1f}h")
                return "failed"
            return "running"
        # Process exited.
        if self.logf is not None:
            self.logf.close()
        rc_str = "ok" if rc == 0 else f"rc={rc}"
        done = markers.is_completed(self.runs_root, self.exp_id,
                                    self.config.task.done_marker)
        status = "done" if done else "failed"
        if status == "failed":
            markers.mark_failed(self.runs_root, self.exp_id, f"exit {rc_str}")
        # Clear STARTED now that the run has settled (done or failed), so a
        # future re-dispatch of this exp_id isn't blocked by a stale marker.
        markers.clear_started(self.runs_root, self.exp_id)
        elapsed = time.time() - self.start_time
        _log(f"GPU{self.gpu}#{self.slot} {status.upper()} {self.exp_id} "
             f"({rc_str}, {elapsed/60:.1f}min)")
        self.proc = None
        self.exp_id = None
        self.cmd = None
        return status

    def _kill(self) -> None:
        """Kill the whole process group (parent + children), then close log."""
        if self.proc and self.proc.poll() is None:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        if self.logf is not None:
            try:
                self.logf.close()
            except Exception:
                pass
        self.proc = None


# ---------------------------------------------------------------------------
# Scheduler
# ---------------------------------------------------------------------------

class Scheduler:
    """Manages GPU slots, dispatches experiments, and survives restarts.

    Usage::

        sched = Scheduler(config)
        sched.resolve_resources()    # detect GPUs + estimate concurrency
        sched.run(experiments)       # blocking; resumes on restart

    On restart (same config/workdir), call :meth:`reclaim_orphans` (done
    automatically by :meth:`run`) to re-adopt surviving jobs before dispatching.
    """

    def __init__(self, config: SweepConfig) -> None:
        self.config = config
        self.slots: list[Slot] = []
        self._arg_specs = None
        self._build_slots()

    def _build_slots(self) -> None:
        """Create slots from resolved GPU + concurrency config."""
        gpus = self.config.resolved_gpus or list(range(4))  # fallback
        slots_map = self.config.resolved_slots or {g: 2 for g in gpus}
        self.slots = []
        for gpu in gpus:
            for s in range(slots_map.get(gpu, 1)):
                self.slots.append(Slot(gpu, s, self.config))

    def _open_slots(self) -> list[Slot]:
        return [s for s in self.slots if not s.busy]

    def _stale_seconds(self) -> float:
        return self.config.resources.started_stale_hours * 3600.0

    # --- resource resolution (GPU detection + concurrency) ---

    def resolve_resources(self, per_job_peak_gb: float | None = None) -> None:
        """Detect GPUs and estimate slots-per-GPU if set to 'auto' in config.

        ``per_job_peak_gb`` overrides the config's value (e.g. from a probe).
        """
        from .gpu import detect_gpus, estimate_concurrency, format_gpu_report

        res = self.config.resources
        if res.gpus == "auto":
            gpus = detect_gpus()
            self.config.resolved_gpus = [g.index for g in gpus]
        else:
            self.config.resolved_gpus = list(res.gpus)

        if res.slots_per_gpu == "auto":
            peak = per_job_peak_gb if per_job_peak_gb is not None else res.per_job_peak_gb
            gpus_info = detect_gpus()
            conc = estimate_concurrency(gpus_info, peak)
            self.config.resolved_slots = dict(conc.estimates)
            _log(format_gpu_report(gpus_info, conc))
        else:
            self.config.resolved_slots = {
                g: res.slots_per_gpu for g in self.config.resolved_gpus
            }
            gpus_info = detect_gpus()
            _log(format_gpu_report(gpus_info))
        self._build_slots()

    # --- orphan reclamation (restart-safety) ---

    def reclaim_orphans(self) -> int:
        """Re-adopt training processes that survived a scheduler restart.

        ``start_new_session`` detaches spawned jobs into their own process
        groups, so they keep running after the scheduler dies. On restart, this
        scheduler's slots are all empty even though those jobs are alive.
        Without reclamation, every "free" slot gets a NEW job → over-launch
        (the "16 concurrent processes" bug). This scans /proc, matches the
        training command signature, reads each job's GPU from its environment,
        and re-binds it to a slot on that GPU.

        MUST run before any dispatch. Returns the number of orphans reclaimed.
        """
        import glob
        reclaimed = 0
        stale_s = self._stale_seconds()
        for cmdline_path in glob.glob("/proc/[0-9]*/cmdline"):
            try:
                parts = open(cmdline_path, "rb").read().split(b"\0")
                parts = [x.decode(errors="replace") for x in parts if x]
            except (OSError, ValueError):
                continue
            # Match the configured command signature.
            cmd_parts = self.config.task.command.split()
            script_name = cmd_parts[-1] if cmd_parts else "run.py"
            if not any(script_name in p for p in parts):
                continue
            # Extract experiment id from the --run_name (or configured) flag.
            id_flag = self.config.task.experiment_id_arg
            run_name = ""
            for i, tok in enumerate(parts):
                if tok == id_flag and i + 1 < len(parts):
                    run_name = parts[i + 1]
                    break
            if not run_name:
                continue
            # Skip if this exp is already completed/failed (stale process?).
            if markers.is_completed(self.runs_root, run_name, self.config.task.done_marker):
                continue
            if markers.is_failed(self.runs_root, run_name):
                continue
            pid = int(cmdline_path.split("/")[2])
            # Read GPU from the process environment.
            gpu = -1
            try:
                env_bytes = open(f"/proc/{pid}/environ", "rb").read().split(b"\0")
                for e in env_bytes:
                    key = self.config.task.gpu_env.encode()
                    if e.startswith(key + b"="):
                        gpu = int(e.split(b"=")[1].decode())
                        break
            except (OSError, ValueError):
                pass
            if gpu < 0 or gpu not in self.config.resolved_gpus:
                continue
            # Find a free slot on that GPU.
            target = None
            for slot in self.slots:
                if slot.gpu == gpu and not slot.busy:
                    target = slot
                    break
            if target is None:
                continue  # GPU's slots all taken by other orphans
            # --- Synthetic Popen: adopt the live process without spawning ---
            try:
                proc = subprocess.Popen.__new__(subprocess.Popen)
                proc.pid = pid
                # poll() treats /proc/<pid> existence as liveness.
                proc.poll = lambda p=proc: None if os.path.exists(f"/proc/{p.pid}") else 0
                target.exp_id = run_name
                target.proc = proc
                target.cmd = parts
                target.log_path = self.config.run_dir(run_name).parent / "logs" / f"{run_name}.log"
                try:
                    target.start_time = os.path.getmtime(cmdline_path)
                except OSError:
                    target.start_time = time.time()
                # Reopen log in APPEND mode — never truncate the orphan's log.
                target.logf = target.log_path.open("a")
                reclaimed += 1
                _log(f"RECLAIM orphan {run_name} (pid {pid}) -> GPU{gpu}#{target.slot}")
            except Exception as exc:
                _log(f"reclaim failed for pid {pid} ({exc})")
        if reclaimed:
            _log(f"reclaimed {reclaimed} orphan job(s) into slots")
        return reclaimed

    @property
    def runs_root(self) -> Path:
        return self.config.runs_root

    # --- experiment filtering (prevents the relaunch race) ---

    def in_flight_exp_ids(self) -> set[str]:
        """exp_ids currently bound to a live process across all slots."""
        return {s.exp_id for s in self.slots if s.busy and s.exp_id is not None}

    def remaining_experiments(self, experiments: list[Experiment],
                              in_flight: set[str] | None = None) -> list[Experiment]:
        """Experiments not yet completed, failed, in-flight, or marker-running.

        The double-check (in_flight process-level + is_running marker-level)
        prevents the relaunch race: a job doing its final post-training eval
        hasn't written the done-marker yet but is still running. Without both
        checks, a freed slot would relaunch it, overwriting the run directory.
        """
        in_flight = in_flight or set()
        stale_s = self._stale_seconds()
        out = []
        for e in experiments:
            if e.exp_id in in_flight:
                continue
            if markers.is_completed(self.runs_root, e.exp_id, self.config.task.done_marker):
                continue
            if markers.is_failed(self.runs_root, e.exp_id):
                continue
            if markers.is_running(self.runs_root, e.exp_id, stale_s):
                continue
            out.append(e)
        return out

    # --- disk guard ---

    def free_disk_gb(self) -> float:
        import shutil
        total, used, free = shutil.disk_usage(self.config.task.workdir)
        return free / (1024 ** 3)

    def prune_failed_runs(self) -> float:
        """Delete large artifacts (checkpoints, arrays) of incomplete runs.

        Frees disk without losing completed results (the done-marker JSON is
        tiny). Returns bytes reclaimed.
        """
        reclaimed = 0
        runs_root = self.runs_root
        if not runs_root.exists():
            return 0.0
        for run_dir in runs_root.iterdir():
            if not run_dir.is_dir():
                continue
            if markers.is_completed(self.runs_root, run_dir.name,
                                    self.config.task.done_marker):
                continue
            for pattern in self.config.resources.prune_globs:
                for f in run_dir.glob(pattern):
                    reclaimed += f.stat().st_size
                    f.unlink()
        if reclaimed:
            _log(f"pruned {reclaimed/1e6:.1f}MB from incomplete runs")
        return reclaimed

    # --- polling ---

    def poll_all(self) -> None:
        for s in self.slots:
            if s.proc is not None:
                s.reap()

    # --- dispatch ---

    def _dispatch(self, experiments: list[Experiment], stagger: float | None = None) -> None:
        """Fill open slots with pending experiments, respecting the disk guard.

        Staggers launches by ``launch_stagger`` seconds to spread CUDA context
        initialization and kernel compilation (without it, concurrent launches
        can transiently OOM).
        """
        if stagger is None:
            stagger = self.config.resources.launch_stagger
        in_flight = self.in_flight_exp_ids()
        pending = self.remaining_experiments(experiments, in_flight)
        if not pending:
            return
        idx = 0
        res = self.config.resources
        for slot in self._open_slots():
            if idx >= len(pending):
                break
            # Disk guard: prune if low, halt if critical.
            free = self.free_disk_gb()
            if free < res.min_free_gb:
                _log(f"disk low ({free:.1f}GB free) — pruning then pausing launch")
                self.prune_failed_runs()
                free = self.free_disk_gb()
                if free < res.prune_free_gb:
                    _log(f"disk critical ({free:.1f}GB) — halting launch")
                    break
            slot.launch(pending[idx], arg_specs=self._arg_specs)
            idx += 1
            if stagger > 0:
                time.sleep(stagger)

    # --- main run loop ---

    def run(self, experiments: list[Experiment], arg_specs=None,
            poll_interval: float | None = None) -> None:
        """Run all experiments to completion (blocking; resumes on restart).

        ``arg_specs`` is the introspected argparse surface (for correct argv
        construction); if None, build_command falls back to plain --key value.
        """
        self._arg_specs = arg_specs
        if poll_interval is None:
            poll_interval = self.config.resources.poll_interval
        # CRITICAL: reclaim orphans BEFORE dispatch, or restart over-launches.
        if not self.config.resolved_gpus:
            self.resolve_resources()
        self.reclaim_orphans()
        _log(f"sweep start: {len(experiments)} experiments, "
             f"{len(self.slots)} slots across GPUs {self.config.resolved_gpus}")
        while True:
            self.poll_all()
            in_flight = self.in_flight_exp_ids()
            pending = self.remaining_experiments(experiments, in_flight)
            busy = [s for s in self.slots if s.busy]
            # Also count jobs running only by marker (reclaimed but not tracked
            # as busy after a restart edge case) — prevents premature exit.
            stale_s = self._stale_seconds()
            marker_running = [
                e.exp_id for e in experiments
                if markers.is_running(self.runs_root, e.exp_id, stale_s)
                and e.exp_id not in in_flight
                and not markers.is_completed(self.runs_root, e.exp_id,
                                             self.config.task.done_marker)
            ]
            if not pending and not busy and not marker_running:
                _log("sweep complete — all experiments done.")
                break
            self._dispatch(experiments)
            time.sleep(poll_interval)
