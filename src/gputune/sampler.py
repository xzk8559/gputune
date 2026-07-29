"""Hyperparameter sampling strategies.

Four strategies, chosen by the user (with LLM guidance) before a sweep:

* **Grid** — full Cartesian product of explicit value lists. Best when you have
  few knobs and want exhaustive coverage.
* **Random** — sample N configurations from declared distributions. Good for
  large spaces with a fixed budget.
* **Bayesian** — Optuna's TPE; uses completed results to guide the next batch.
  Most sample-efficient for large spaces, but needs ``optuna`` installed.
* **Staged** — manually-defined experiment groups (phases), where each phase's
  results can inform the next. This is what the original LSTM tuning campaign
  used (baseline variance → single-factor → combos → confirmation).

All samplers implement the same interface: ``generate()`` returns the initial
experiment list, and ``update(results)`` lets feedback-driven samplers
(Bayesian, Staged) produce more experiments after a batch completes.
"""

from __future__ import annotations

import itertools
import random
from abc import ABC, abstractmethod
from typing import Any, Protocol

from .config import Experiment, SweepConfig, make_exp_id


class MetricResult(Protocol):
    """Minimal interface for a completed experiment's metrics (for feedback)."""

    exp_id: str
    metrics: dict[str, float]


class Sampler(ABC):
    """Base class for all sampling strategies."""

    def __init__(self, config: SweepConfig) -> None:
        self.config = config

    @abstractmethod
    def generate(self) -> list[Experiment]:
        """Return the initial batch of experiments to run."""

    def update(self, results: list[MetricResult]) -> list[Experiment]:
        """After a batch completes, optionally produce more experiments.

        Default: no feedback-driven generation (grid/random are static).
        Returns an empty list.
        """
        return []


# ---------------------------------------------------------------------------
# Grid
# ---------------------------------------------------------------------------

class GridSampler(Sampler):
    """Full Cartesian product over ``search_space`` value lists.

    Each entry in ``search_space`` must be ``{values: [v1, v2, ...]}``.
    Produces ``prod(len(values))`` experiments.
    """

    def generate(self) -> list[Experiment]:
        space = self.config.search_space
        if not space:
            return [Experiment(
                exp_id="baseline", overrides=dict(self.config.base), phase="grid",
            )]
        keys = list(space.keys())
        value_lists = []
        for k in keys:
            spec = space[k]
            if isinstance(spec, dict) and "values" in spec:
                value_lists.append(spec["values"])
            else:
                raise ValueError(
                    f"GridSampler: search_space.{k} must have a 'values' list, got {spec}"
                )
        experiments = []
        for combo in itertools.product(*value_lists):
            overrides = dict(self.config.base)
            overrides.update(dict(zip(keys, combo)))
            exp_id = make_exp_id(overrides, self.config.base, prefix="")
            experiments.append(Experiment(exp_id=exp_id, overrides=overrides, phase="grid"))
        return experiments


# ---------------------------------------------------------------------------
# Random
# ---------------------------------------------------------------------------

class RandomSampler(Sampler):
    """Sample ``n`` configurations from declared distributions.

    Each search_space entry is one of::

        param: {values: [a, b, c]}              # uniform choice
        param: {min: 1e-4, max: 1e-2}           # uniform float
        param: {min: 1e-4, max: 1e-2, log: true} # log-uniform float
        param: {min: 16, max: 256, step: 16}    # uniform int with step
    """

    def __init__(self, config: SweepConfig, n: int = 20, seed: int = 42) -> None:
        super().__init__(config)
        self.n = n
        self.rng = random.Random(seed)

    def _sample_one(self, key: str, spec: dict[str, Any]) -> Any:
        if "values" in spec:
            return self.rng.choice(spec["values"])
        lo = float(spec["min"])
        hi = float(spec["max"])
        if spec.get("log"):
            import math
            return math.exp(self.rng.uniform(math.log(lo), math.log(hi)))
        if "step" in spec:
            step = int(spec["step"])
            return self.rng.randrange(int(lo), int(hi) + 1, step)
        return self.rng.uniform(lo, hi)

    def generate(self) -> list[Experiment]:
        space = self.config.search_space
        keys = list(space.keys())
        experiments = []
        for i in range(self.n):
            overrides = dict(self.config.base)
            for k in keys:
                overrides[k] = self._sample_one(k, space[k])
            exp_id = f"rand{i:03d}_" + make_exp_id(overrides, self.config.base)
            experiments.append(Experiment(exp_id=exp_id, overrides=overrides, phase="random"))
        return experiments


# ---------------------------------------------------------------------------
# Bayesian (Optuna TPE)
# ---------------------------------------------------------------------------

class BayesianSampler(Sampler):
    """Feedback-driven sampling via Optuna's Tree-structured Parzen Estimator.

    Generates an initial random batch (``n_initial``), then after each
    :meth:`update` call produces ``n_per_batch`` more configurations guided by
    completed results. Requires ``optuna`` (``pip install gputune[bayesian]``).

    The objective direction is taken from ``config.metrics_primary``.
    """

    def __init__(self, config: SweepConfig, n_initial: int = 10,
                 n_per_batch: int = 8, seed: int = 42) -> None:
        super().__init__(config)
        self.n_initial = n_initial
        self.n_per_batch = n_per_batch
        self.seed = seed
        self._study = None
        self._trial_to_exp: dict[str, str] = {}

    def _ensure_study(self):
        if self._study is not None:
            return
        try:
            import optuna
        except ImportError as e:
            raise ImportError(
                "BayesianSampler requires optuna. Install with: pip install gputune[bayesian]"
            ) from e
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        direction = "maximize" if self.config.metrics_primary.is_max else "minimize"
        self._study = optuna.create_study(
            direction=direction,
            sampler=optuna.samplers.TPESampler(seed=self.seed),
        )

    def _suggest_params(self, trial) -> dict[str, Any]:
        space = self.config.search_space
        params = {}
        for k, spec in space.items():
            if "values" in spec:
                params[k] = trial.suggest_categorical(k, spec["values"])
            elif spec.get("log"):
                params[k] = trial.suggest_float(k, float(spec["min"]), float(spec["max"]), log=True)
            elif "step" in spec:
                params[k] = trial.suggest_int(k, int(spec["min"]), int(spec["max"]), step=int(spec["step"]))
            else:
                params[k] = trial.suggest_float(k, float(spec["min"]), float(spec["max"]))
        return params

    def generate(self) -> list[Experiment]:
        self._ensure_study()
        experiments = []
        for i in range(self.n_initial):
            trial = self._study.ask()
            params = self._suggest_params(trial)
            overrides = dict(self.config.base)
            overrides.update(params)
            exp_id = f"bay{i:03d}_" + make_exp_id(overrides, self.config.base)
            self._trial_to_exp[exp_id] = str(trial.number)
            experiments.append(Experiment(
                exp_id=exp_id, overrides=overrides, phase="bayesian",
                note=f"trial={trial.number}",
            ))
        return experiments

    def update(self, results: list[MetricResult]) -> list[Experiment]:
        """Feed completed results back to Optuna, then ask for the next batch."""
        self._ensure_study()
        import optuna
        # Report each completed result to its trial.
        for r in results:
            exp_to_trial = {v: k for k, v in self._trial_to_exp.items()}
            trial_num = self._trial_to_exp.get(r.exp_id)
            if trial_num is None:
                continue
            value = r.metrics.get(self.config.metrics_primary.path)
            if value is None or value != value:  # NaN check
                continue
            # Find the frozen trial and enqueue its result.
            frozen = [t for t in self._study.trials if str(t.number) == trial_num]
            if frozen and frozen[0].state == optuna.trial.TrialState.RUNNING:
                self._study.enqueue_trial(frozen[0].params, skip_if_exists=True)
        # Ask for the next batch.
        experiments = []
        for i in range(self.n_per_batch):
            trial = self._study.ask()
            params = self._suggest_params(trial)
            overrides = dict(self.config.base)
            overrides.update(params)
            exp_id = f"bay{self._study.n_trials - self.n_per_batch + i:03d}_" + make_exp_id(overrides, self.config.base)
            self._trial_to_exp[exp_id] = str(trial.number)
            experiments.append(Experiment(exp_id=exp_id, overrides=overrides, phase="bayesian"))
        return experiments


# ---------------------------------------------------------------------------
# Staged
# ---------------------------------------------------------------------------

class StagedSampler(Sampler):
    """Manually-defined experiment phases, loaded from the YAML.

    The ``sampler_spec`` in the YAML can contain a ``stages`` key: a list of
    stages, each with a ``name`` and an ``experiments`` list (each experiment is
    a dict of overrides). This reproduces the original campaign's A/B/C/D
    structure. After all static stages complete, :meth:`update` can optionally
    build a confirmation phase from the leaderboard top-K (if
    ``confirm_top_k`` and ``confirm_seeds`` are set).
    """

    def __init__(self, config: SweepConfig) -> None:
        super().__init__(config)
        stages = config.sampler_spec.get("stages", [])
        self._all_experiments: list[Experiment] = []
        for stage in stages:
            name = stage.get("name", "stage")
            for exp_raw in stage.get("experiments", []):
                overrides = dict(config.base)
                overrides.update(exp_raw.get("overrides", exp_raw))
                eid = exp_raw.get("exp_id") or make_exp_id(overrides, config.base, prefix=f"{name}_")
                self._all_experiments.append(Experiment(
                    exp_id=eid, overrides=overrides, phase=name,
                    note=exp_raw.get("note", ""),
                ))
        self._confirm_top_k = int(config.sampler_spec.get("confirm_top_k", 0))
        self._confirm_seeds = list(config.sampler_spec.get("confirm_seeds", []))
        self._confirmed = False

    def generate(self) -> list[Experiment]:
        return list(self._all_experiments)

    def update(self, results: list[MetricResult]) -> list[Experiment]:
        """Optionally build a seed-variance confirmation phase from top-K."""
        if self._confirmed or self._confirm_top_k <= 0:
            return []
        self._confirmed = True
        primary = self.config.metrics_primary
        valid = [r for r in results
                 if r.metrics.get(primary.path) is not None
                 and r.metrics[primary.path] == r.metrics[primary.path]]
        valid.sort(key=lambda r: r.metrics[primary.path], reverse=primary.is_max)
        top = valid[:self._confirm_top_k]
        experiments = []
        for r in top:
            for seed in self._confirm_seeds:
                overrides = dict(r.config) if hasattr(r, "config") else dict(self.config.base)
                overrides["seed"] = seed
                eid = f"confirm_{r.exp_id}_s{seed}"
                experiments.append(Experiment(exp_id=eid, overrides=overrides, phase="confirm"))
        return experiments


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

_SAMPLERS = {
    "grid": GridSampler,
    "random": RandomSampler,
    "bayesian": BayesianSampler,
    "staged": StagedSampler,
}


def create_sampler(config: SweepConfig) -> Sampler:
    """Instantiate the sampler for ``config.sampler_strategy``."""
    strategy = config.sampler_strategy
    cls = _SAMPLERS.get(strategy)
    if cls is None:
        raise ValueError(f"Unknown sampler strategy: {strategy!r}. "
                         f"Choose from {list(_SAMPLERS)}")
    return cls(config)
