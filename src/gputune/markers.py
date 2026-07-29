"""File-marker state machine for crash-safe experiment tracking.

The scheduler's reliability rests on filesystem state that survives process
crashes and scheduler restarts — because the process table does not. Three
markers, each a single file in the experiment's run directory, encode the full
lifecycle:

::

    [no markers]  ──launch──▶  STARTED  ──process exits──▶  done_marker | FAILED
                                   │
                                   └──stale (age > limit)──▶  treated as not-running

* **STARTED** — written *before* the process is spawned (twice: once with
  ``pid=?`` so a crash mid-launch is detectable, then with the real pid). Cleared
  in ``reap()`` once the run settles. Its presence + freshness means "in flight".
* **done_marker** — the success signal produced by the training script itself
  (e.g. ``metrics.json``). Its existence means "completed". Configurable name.
* **FAILED** — written when a process exits without the done-marker. Its
  presence permanently excludes a deterministically-crashing config from the
  queue, preventing the infinite-retry-starvation bug.

A stale STARTED (older than ``stale_seconds``) is ignored so a crashed-mid-launch
marker never blocks re-launch forever. This module is deliberately stateless —
all state lives in the filesystem, so any process can read it.
"""

from __future__ import annotations

import time
from pathlib import Path

STARTED = "STARTED"
FAILED = "FAILED"


def _run_dir(runs_root: Path, exp_id: str) -> Path:
    return Path(runs_root) / exp_id


def is_completed(runs_root: str | Path, exp_id: str, done_marker: str) -> bool:
    """True if the success file (done_marker) exists in the run directory."""
    return (_run_dir(Path(runs_root), exp_id) / done_marker).exists()


def is_failed(runs_root: str | Path, exp_id: str) -> bool:
    """True if a FAILED marker exists (process exited without success)."""
    return (_run_dir(Path(runs_root), exp_id) / FAILED).exists()


def is_running(runs_root: str | Path, exp_id: str, stale_seconds: float) -> bool:
    """True if a fresh STARTED marker exists (job believed in flight).

    A marker older than ``stale_seconds`` is treated as stale (orphaned by a
    scheduler crash mid-launch) and ignored, so it never blocks re-launch
    forever. ``stale_seconds`` should exceed the longest single-job runtime.
    """
    started = _run_dir(Path(runs_root), exp_id) / STARTED
    if not started.exists():
        return False
    try:
        age = time.time() - started.stat().st_mtime
    except OSError:
        return False
    return age < stale_seconds


def mark_started(runs_root: str | Path, exp_id: str, pid: int | str = "?") -> Path:
    """Write (or update) the STARTED marker with a pid and current timestamp.

    Called twice during launch: first with ``pid="?"`` *before* the Popen (so a
    crash between the marker write and process spawn leaves a detectable
    pid-less marker), then with the real pid after spawn returns.
    """
    run_dir = _run_dir(Path(runs_root), exp_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    marker = run_dir / STARTED
    marker.write_text(f"pid={pid}\n{time.time()}\n")
    return marker


def mark_failed(runs_root: str | Path, exp_id: str, reason: str) -> Path:
    """Write the FAILED marker, permanently excluding this config from the queue."""
    run_dir = _run_dir(Path(runs_root), exp_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    marker = run_dir / FAILED
    marker.write_text(f"{reason}\n{time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    return marker


def clear_started(runs_root: str | Path, exp_id: str) -> None:
    """Remove the STARTED marker (called after a run settles: done or failed)."""
    marker = _run_dir(Path(runs_root), exp_id) / STARTED
    if marker.exists():
        marker.unlink()


def status_of(runs_root: str | Path, exp_id: str, done_marker: str,
              stale_seconds: float) -> str:
    """Return 'done' | 'failed' | 'running' | 'pending' for one experiment."""
    if is_completed(runs_root, exp_id, done_marker):
        return "done"
    if is_failed(runs_root, exp_id):
        return "failed"
    if is_running(runs_root, exp_id, stale_seconds):
        return "running"
    return "pending"
