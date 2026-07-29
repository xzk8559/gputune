"""GPU detection and concurrency auto-estimation.

The framework must run unchanged on a single GPU, multiple GPUs, or CPU-only.
This module discovers the available hardware (preferring ``nvidia-smi`` for its
per-process memory detail, falling back to ``torch.cuda``) and, given a measured
per-job peak VRAM, recommends how many jobs can safely co-reside on each card.

The concurrency estimate is deliberately conservative (``safety_factor``) because
two errors are asymmetric: under-estimating wastes a little throughput, but
over-estimating causes OOM crashes that kill jobs mid-training. The estimate is
always overridable by the user (``slots_per_gpu`` in the config) — auto-detection
is a convenience, not a constraint.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from dataclasses import dataclass, field


@dataclass
class GPUInfo:
    """One visible GPU and its memory state at detection time."""

    index: int
    name: str
    total_mib: int
    used_mib: int
    free_mib: int
    util_pct: int  # GPU compute utilization (0-100)

    @property
    def total_gb(self) -> float:
        return self.total_mib / 1024.0

    @property
    def free_gb(self) -> float:
        return self.free_mib / 1024.0

    def __repr__(self) -> str:
        return (
            f"GPU{self.index} ({self.name}): "
            f"{self.free_mib}/{self.total_mib} MiB free, {self.util_pct}% util"
        )


@dataclass
class ConcurrencyEstimate:
    """Per-GPU recommendation for how many jobs can run concurrently."""

    estimates: dict[int, int] = field(default_factory=dict)
    per_job_peak_gb: float = 0.0
    method: str = ""  # "probed" | "user-specified" | "fallback"

    @property
    def total_slots(self) -> int:
        return sum(self.estimates.values())

    def for_gpu(self, gpu_index: int) -> int:
        return self.estimates.get(gpu_index, 1)


def _query_nvidia_smi() -> list[GPUInfo] | None:
    """Return GPU list from nvidia-smi, or None if nvidia-smi is unavailable.

    nvidia-smi is preferred over torch.cuda because it exposes per-process
    memory (used by :func:`query_process_memory`) and does not require importing
    torch (which allocates a CUDA context just by importing).
    """
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True, text=True, timeout=15, check=True,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    gpus: list[GPUInfo] = []
    for line in out.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        try:
            gpus.append(GPUInfo(
                index=int(parts[0]),
                name=parts[1],
                total_mib=int(parts[2]),
                used_mib=int(parts[3]),
                free_mib=int(parts[4]),
                util_pct=int(parts[5]),
            ))
        except ValueError:
            continue
    return gpus or None


def _query_torch() -> list[GPUInfo] | None:
    """Fallback GPU detection via torch.cuda (no per-process memory detail)."""
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    gpus: list[GPUInfo] = []
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        total_mib = props.total_memory // (1024 * 1024)
        gpus.append(GPUInfo(
            index=i,
            name=props.name,
            total_mib=total_mib,
            used_mib=0,
            free_mib=total_mib,
            util_pct=0,
        ))
    return gpus or None


def detect_gpus(allow_cpu: bool = True) -> list[GPUInfo]:
    """Discover available GPUs. Returns an empty list in CPU-only mode.

    Tries nvidia-smi first (per-process memory detail), then torch.cuda. When
    no GPU is found, returns ``[]`` — callers should treat that as CPU-only
    (one slot, no CUDA pinning) rather than erroring, so the same config runs
    on a laptop and a GPU box.
    """
    for probe in (_query_nvidia_smi, _query_torch):
        gpus = probe()
        if gpus:
            return sorted(gpus, key=lambda g: g.index)
    return []


def query_process_memory() -> dict[int, int]:
    """Map GPU index → sum of VRAM (MiB) used by live compute processes.

    Used to compute *actually free* VRAM (vs. the snapshot in GPUInfo.free_mib,
    which may be stale by the time we launch). Returns ``{}`` if unavailable.
    """
    if shutil.which("nvidia-smi") is None:
        return {}
    # nvidia-smi gives process→gpu_uuid + gpu index→uuid maps. Join them.
    try:
        apps = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,used_memory",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True,
        )
        uuids = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10, check=True,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError):
        return {}
    # Build uuid → gpu_index map.
    uuid_to_idx: dict[str, int] = {}
    for line in uuids.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2:
            try:
                uuid_to_idx[parts[1]] = int(parts[0])
            except ValueError:
                continue
    usage: dict[int, int] = {}
    for line in apps.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        uuid = parts[0]
        try:
            mib = int(parts[1])
        except ValueError:
            continue
        idx = uuid_to_idx.get(uuid)
        if idx is not None:
            usage[idx] = usage.get(idx, 0) + mib
    return usage


def estimate_concurrency(
    gpus: list[GPUInfo],
    per_job_peak_gb: float,
    safety_factor: float = 0.85,
    min_slots: int = 1,
    max_slots_per_gpu: int = 8,
) -> ConcurrencyEstimate:
    """Recommend jobs-per-GPU from measured peak VRAM and current free VRAM.

    The formula accounts for VRAM *already in use* by other processes (so a
    shared box with other tenants gets fewer slots), applies a safety factor,
    and clamps to ``[min_slots, max_slots_per_gpu]``. On CPU-only (``gpus==[]``)
    it returns one slot (CPU mode).

    Parameters
    ----------
    per_job_peak_gb
        Measured peak VRAM of one training job (from :mod:`gputune.probe`).
        If <=0, falls back to 1 slot/GPU (unknown — let the user override).
    safety_factor
        Fraction of free VRAM considered safe to allocate. <1.0 leaves headroom
        for allocator fragmentation and transient spikes.
    """
    if not gpus:
        return ConcurrencyEstimate(estimates={}, per_job_peak_gb=per_job_peak_gb,
                                   method="cpu-only")
    if per_job_peak_gb <= 0:
        return ConcurrencyEstimate(
            estimates={g.index: 1 for g in gpus},
            per_job_peak_gb=per_job_peak_gb, method="fallback",
        )
    proc_mem = query_process_memory()
    estimates: dict[int, int] = {}
    for gpu in gpus:
        # Truly free = reported free minus anything other processes grabbed
        # since the GPUInfo snapshot (query_process_memory is fresher).
        proc_used_gb = proc_mem.get(gpu.index, 0) / 1024.0
        snapshot_used_gb = gpu.used_mib / 1024.0
        used_gb = max(proc_used_gb, snapshot_used_gb)
        safe_free_gb = max(0.0, gpu.total_gb - used_gb) * safety_factor
        n = int(safe_free_gb // per_job_peak_gb) if per_job_peak_gb > 0 else 1
        n = max(min_slots, min(n, max_slots_per_gpu))
        estimates[gpu.index] = n
    return ConcurrencyEstimate(
        estimates=estimates, per_job_peak_gb=per_job_peak_gb, method="probed",
    )


def format_gpu_report(gpus: list[GPUInfo], conc: ConcurrencyEstimate | None = None) -> str:
    """Human-readable GPU + concurrency summary for CLI output."""
    if not gpus:
        return "No GPUs detected — CPU-only mode (1 slot, no CUDA pinning)."
    lines = [f"Detected {len(gpus)} GPU(s):"]
    for g in gpus:
        slot_info = ""
        if conc is not None:
            slot_info = f"  → {conc.for_gpu(g.index)} job slot(s)"
        lines.append(f"  {g!r}{slot_info}")
    if conc is not None:
        lines.append(f"Total concurrent slots: {conc.total_slots} "
                     f"(per-job peak VRAM={conc.per_job_peak_gb:.2f} GB, method={conc.method})")
    return "\n".join(lines)
