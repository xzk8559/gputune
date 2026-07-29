"""Result collection, ranking, and significance analysis.

After experiments complete, this module reads each run's done-marker JSON,
extracts the configured metrics, ranks experiments by the primary metric, and
writes a TSV leaderboard. It also computes baseline seed-variance statistics
(for the significance threshold used in single-factor analysis).

All metric extraction is config-driven (dotted JSON paths like ``mean.rec_r``),
so the same leaderboard code works for any training task — classification
(``val_accuracy``), regression (``mse``), or the multi-bridge LSTM
(``mean.rec_r``).
"""

from __future__ import annotations

import csv
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .adapter import extract_metric, load_metrics
from .config import Experiment, MetricSpec, SweepConfig


@dataclass
class Result:
    """One completed experiment's metrics row."""

    exp_id: str
    phase: str = ""
    metrics: dict[str, float] = field(default_factory=dict)  # path → value
    config: dict[str, Any] = field(default_factory=dict)  # the overrides used
    rank_score: float = float("inf")  # composite (lower=better), if computed

    def get(self, path: str) -> float | None:
        return self.metrics.get(path)


def collect_results(config: SweepConfig, experiments: list[Experiment] | None = None) -> list[Result]:
    """Scan run directories, extract metrics from each done-marker JSON.

    ``experiments`` (optional) provides phase + config info per exp_id. Runs
    without a valid done-marker are skipped (incomplete).
    """
    exp_map = {e.exp_id: e for e in (experiments or [])}
    runs_root = config.runs_root
    results: list[Result] = []
    if not runs_root.exists():
        return results
    for run_dir in sorted(runs_root.iterdir()):
        if not run_dir.is_dir():
            continue
        data = load_metrics(run_dir, config.task.done_marker)
        if data is None:
            continue
        eid = run_dir.name
        exp = exp_map.get(eid)
        result = Result(exp_id=eid, phase=exp.phase if exp else "")
        if exp:
            result.config = dict(exp.overrides)
        # Extract primary + all secondary metrics.
        for spec in [config.metrics_primary] + config.metrics_secondary:
            val = extract_metric(data, spec.path)
            if val is not None:
                result.metrics[spec.path] = val
        if result.metrics:
            results.append(result)
    return results


def compute_rank_score(result: Result, primary: MetricSpec,
                       secondary: list[MetricSpec]) -> float:
    """Composite rank score (lower = better).

    For a 'max' primary, we negate it so lower=composite still means better.
    Secondary metrics are added with a small weight (1/10) as tiebreakers.
    NaN/missing values contribute a large penalty.
    """
    score = 0.0
    val = result.get(primary.path)
    if val is None or val != val:
        return float("inf")
    score += -val if primary.is_max else val
    for spec in secondary:
        v = result.get(spec.path)
        if v is None or v != v:
            score += 10.0  # penalty for missing secondary
        else:
            score += (-v if spec.is_max else v) / 10.0
    return score


def rank_results(results: list[Result], config: SweepConfig) -> list[Result]:
    """Sort results by primary metric (NaN-safe), set rank_score."""
    for r in results:
        r.rank_score = compute_rank_score(r, config.metrics_primary, config.metrics_secondary)
    # NaN-safe sort: valid first (by rank_score asc), then NaNs last.
    return sorted(results, key=lambda r: (
        r.rank_score != r.rank_score,  # False (valid) sorts before True (NaN)
        r.rank_score,
    ))


def baseline_stats(results: list[Result], primary: MetricSpec,
                   phase: str | None = None) -> tuple[float, float]:
    """Mean and stdev of the primary metric over baseline (phase 'A' or 'baseline').

    Used to set the +2σ significance threshold for single-factor analysis.
    Returns (nan, nan) if fewer than 2 baseline runs.
    """
    vals = []
    for r in results:
        if phase and r.phase != phase:
            continue
        if not phase and r.phase not in ("A", "baseline", ""):
            continue
        v = r.get(primary.path)
        if v is not None and v == v:
            vals.append(v)
    if len(vals) < 2:
        return (float("nan"), float("nan"))
    return (statistics.mean(vals), statistics.stdev(vals))


def write_leaderboard(results: list[Result], config: SweepConfig,
                      path: str | Path) -> None:
    """Write a TSV leaderboard sorted by primary metric (best first)."""
    ranked = rank_results(results, config)
    primary = config.metrics_primary
    secondary = config.metrics_secondary
    fields = ["rank", "exp_id", "phase", primary.path] + [s.path for s in secondary]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(fields)
        for i, r in enumerate(ranked, 1):
            row = [i, r.exp_id, r.phase]
            row.append(_fmt(r.get(primary.path)))
            for s in secondary:
                row.append(_fmt(r.get(s.path)))
            w.writerow(row)


def _fmt(v: float | None) -> str:
    if v is None or v != v:
        return ""
    return f"{v:.6f}"


def format_report(results: list[Result], config: SweepConfig, top: int = 20) -> str:
    """Human-readable leaderboard + significance summary for CLI output."""
    ranked = rank_results(results, config)
    primary = config.metrics_primary
    secondary = config.metrics_secondary
    lines = [f"\n{'exp_id':<32} {'phase':<8} {primary.path:>14}" +
             "".join(f"  {s.path:>12}" for s in secondary)]
    lines.append("-" * (60 + 14 * len(secondary)))
    for r in ranked[:top]:
        pv = r.get(primary.path)
        pvs = f"{pv:.4f}" if pv is not None and pv == pv else "  nan"
        secs = "".join(
            f"{(f'{r.get(s.path):.4f}' if r.get(s.path) is not None and r.get(s.path) == r.get(s.path) else 'nan'):>14}"
            for s in secondary
        )
        lines.append(f"{r.exp_id:<32} {r.phase:<8} {pvs:>12}{secs}")
    # Baseline stats.
    bm, bs = baseline_stats(results, primary)
    if bm == bm:
        lines.append(f"\nBaseline {primary.path}: {bm:.4f} ± {bs:.4f}")
        if bs == bs and bs > 0:
            thresh = bm + 2 * bs if primary.is_max else bm - 2 * bs
            better = "above" if primary.is_max else "below"
            lines.append(f"  → significance bar (+2σ): {primary.path} {better} {thresh:.4f}")
            wins = [r for r in ranked
                    if (r.get(primary.path) is not None and r.get(primary.path) == r.get(primary.path)
                        and ((r.get(primary.path) > thresh) if primary.is_max else (r.get(primary.path) < thresh)))]
            if wins:
                lines.append(f"  → {len(wins)} run(s) clear the bar: "
                             + ", ".join(w.exp_id for w in wins[:5]))
    return "\n".join(lines)
