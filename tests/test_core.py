"""Unit tests for gputune core logic (no GPU/training required).

Run with: pytest tests/  (after `pip install -e ".[dev]"`)
"""

import json
import sys
import tempfile
from pathlib import Path

# Ensure src is on the path when running from the repo root without install.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from gputune.config import make_exp_id, Experiment, SweepConfig, TaskSpec, MetricSpec, _value_to_id
from gputune.markers import (mark_started, mark_failed, clear_started,
                              is_completed, is_failed, is_running, status_of)
from gputune.adapter import extract_metric
from gputune.sampler import GridSampler, RandomSampler, create_sampler


# --- config.py ---

def test_make_exp_id_differences_only():
    base = {"lr": 1.2e-3, "width": 256}
    overrides = {"lr": 1.8e-3, "width": 256}
    eid = make_exp_id(overrides, base)
    assert eid.startswith("lr")  # only the changed param appears
    assert "width" not in eid    # unchanged param not in ID


def test_make_exp_id_baseline():
    base = {"lr": 1.2e-3}
    eid = make_exp_id(dict(base), base)
    assert eid == "baseline"


def test_value_to_id_formats():
    # repr(1.8e-3) is '0.0018' in Python → '0p0018'
    assert _value_to_id(1.8e-3) == "0p0018"
    assert _value_to_id(256) == "256"
    assert _value_to_id(True) == "T"
    assert _value_to_id(0.05) == "0p05"


def test_run_dir_resolves_against_workdir():
    cfg = SweepConfig(task=TaskSpec(run_dir_template="runs/{exp_id}", workdir="/tmp/proj"))
    assert cfg.run_dir("exp1") == Path("/tmp/proj/runs/exp1")
    assert cfg.runs_root == Path("/tmp/proj/runs")


# --- markers.py ---

def test_marker_lifecycle(tmp_path):
    root = tmp_path / "runs"
    eid = "test_exp"
    stale = 3600.0
    done = "metrics.json"

    # Initially pending.
    assert status_of(root, eid, done, stale) == "pending"

    # Mark started → running.
    mark_started(root, eid, pid=12345)
    assert is_running(root, eid, stale)
    assert status_of(root, eid, done, stale) == "running"

    # Simulate completion: write done marker, clear started.
    (root / eid).mkdir(parents=True, exist_ok=True)
    (root / eid / done).write_text("{}")
    clear_started(root, eid)
    assert is_completed(root, eid, done)
    assert status_of(root, eid, done, stale) == "done"


def test_marker_failed(tmp_path):
    root = tmp_path / "runs"
    eid = "crash_exp"
    mark_failed(root, eid, "exit rc=1")
    assert is_failed(root, eid)
    assert status_of(root, eid, "metrics.json", 3600) == "failed"


def test_marker_stale(tmp_path):
    root = tmp_path / "runs"
    eid = "stale_exp"
    # Write a STARTED marker with an old timestamp (simulate by tiny stale window).
    mark_started(root, eid, pid=999)
    # With stale_seconds=0, it should be considered stale (not running).
    assert not is_running(root, eid, stale_seconds=0.0)


# --- adapter.py ---

def test_extract_metric_nested():
    data = {"mean": {"rec_r": 0.95, "nested": {"deep": 1.5}}, "list": [10, 20]}
    assert extract_metric(data, "mean.rec_r") == 0.95
    assert extract_metric(data, "mean.nested.deep") == 1.5
    assert extract_metric(data, "list.1") == 20.0
    assert extract_metric(data, "nonexistent.path") is None


def test_extract_metric_nan_safe():
    data = {"val": float("nan")}
    result = extract_metric(data, "val")
    assert result != result  # NaN


# --- sampler.py ---

def test_grid_sampler_cartesian():
    cfg = SweepConfig(
        base={"lr": 1e-3, "wd": 1e-4},
        search_space={
            "lr": {"values": [1e-3, 1e-2]},
            "wd": {"values": [1e-4, 1e-3]},
        },
        sampler_strategy="grid",
    )
    experiments = GridSampler(cfg).generate()
    assert len(experiments) == 4  # 2 × 2


def test_grid_sampler_empty_space():
    cfg = SweepConfig(base={"lr": 1e-3}, search_space={}, sampler_strategy="grid")
    experiments = GridSampler(cfg).generate()
    assert len(experiments) == 1
    assert experiments[0].exp_id == "baseline"


def test_random_sampler_count():
    cfg = SweepConfig(
        base={"lr": 1e-3},
        search_space={"lr": {"min": 1e-4, "max": 1e-2, "log": True}},
        sampler_strategy="random",
    )
    experiments = RandomSampler(cfg, n=10).generate()
    assert len(experiments) == 10
    for e in experiments:
        assert 1e-4 <= e.overrides["lr"] <= 1e-2


def test_create_sampler_factory():
    for strategy in ("grid", "random"):
        cfg = SweepConfig(sampler_strategy=strategy, base={}, search_space={})
        s = create_sampler(cfg)
        assert s is not None


if __name__ == "__main__":
    # Allow running without pytest: python tests/test_core.py
    import pytest
    sys.exit(pytest.main([__file__, "-v"]))
