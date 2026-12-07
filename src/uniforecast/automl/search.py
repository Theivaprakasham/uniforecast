"""Hyperparameter tuning utilities (GridSearch, RandomSearch, and lazy Optuna)."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from uniforecast._compat import require_optional_dependency
from uniforecast.data.dataset import ForecastDataset
from uniforecast.data.splits import RollingOriginCV
from uniforecast.metrics.base import MetricRegistry, evaluate
from uniforecast.models.base import BaseForecaster


@dataclass
class TuningResult:
    """Output of hyperparameter search."""

    best_params: dict[str, Any]
    best_score: float
    best_model: BaseForecaster
    trials_df: pd.DataFrame


def _score_model_cv(
    model: BaseForecaster,
    dataset: ForecastDataset,
    cv: RollingOriginCV,
    metric: str,
) -> float:
    cv_preds = model.cross_validate(dataset, cv)
    # Build combined actuals from CV test splits
    act_frames = [fold.test.to_pandas() for fold in cv.split(dataset)]
    act_df = pd.concat(act_frames, ignore_index=True)
    eval_df = evaluate(
        act_df,
        cv_preds,
        metrics=[metric],
        train_df=dataset,
        seasonality=dataset.inferred_seasonality,
        schema=dataset.schema,
    )
    return float(eval_df[metric].mean())


class GridSearchTuner:
    """Exhaustive grid search over `RollingOriginCV` optimizing any registered metric."""

    def __init__(
        self,
        model_cls: type[BaseForecaster],
        param_grid: dict[str, Sequence[Any]],
        *,
        cv: RollingOriginCV,
        metric: str = "mae",
        fixed_params: dict[str, Any] | None = None,
    ) -> None:
        self.model_cls = model_cls
        self.param_grid = param_grid
        self.cv = cv
        self.metric = metric
        self.fixed_params = dict(fixed_params) if fixed_params else {}

    def fit(self, dataset: ForecastDataset) -> TuningResult:
        spec = MetricRegistry.get(self.metric)
        keys = list(self.param_grid.keys())
        combos = list(itertools.product(*(self.param_grid[k] for k in keys)))

        records = []
        best_score = -np.inf if spec.greater_is_better else np.inf
        best_params: dict[str, Any] = {}

        for vals in combos:
            params = {**self.fixed_params, **dict(zip(keys, vals, strict=False))}
            model = self.model_cls(**params)
            score = _score_model_cv(model, dataset, self.cv, self.metric)
            records.append({**params, self.metric: score})
            is_better = (score > best_score) if spec.greater_is_better else (score < best_score)
            if np.isfinite(score) and is_better:
                best_score = score
                best_params = params

        best_model = self.model_cls(**best_params)
        best_model.fit(dataset)
        trials_df = (
            pd.DataFrame(records)
            .sort_values(self.metric, ascending=not spec.greater_is_better)
            .reset_index(drop=True)
        )
        return TuningResult(
            best_params=best_params,
            best_score=float(best_score),
            best_model=best_model,
            trials_df=trials_df,
        )


class RandomSearchTuner:
    """Randomized hyperparameter search over `RollingOriginCV`."""

    def __init__(
        self,
        model_cls: type[BaseForecaster],
        param_distributions: dict[str, Sequence[Any]],
        *,
        cv: RollingOriginCV,
        n_trials: int = 8,
        metric: str = "mae",
        fixed_params: dict[str, Any] | None = None,
        seed: int = 42,
    ) -> None:
        self.model_cls = model_cls
        self.param_distributions = param_distributions
        self.cv = cv
        self.n_trials = int(n_trials)
        self.metric = metric
        self.fixed_params = dict(fixed_params) if fixed_params else {}
        self.seed = int(seed)

    def fit(self, dataset: ForecastDataset) -> TuningResult:
        spec = MetricRegistry.get(self.metric)
        rng = np.random.default_rng(self.seed)
        records = []
        best_score = -np.inf if spec.greater_is_better else np.inf
        best_params: dict[str, Any] = {}

        for _ in range(self.n_trials):
            sampled = {
                k: vals[int(rng.integers(0, len(vals)))]
                for k, vals in self.param_distributions.items()
            }
            params = {**self.fixed_params, **sampled}
            model = self.model_cls(**params)
            score = _score_model_cv(model, dataset, self.cv, self.metric)
            records.append({**params, self.metric: score})
            is_better = (score > best_score) if spec.greater_is_better else (score < best_score)
            if np.isfinite(score) and is_better:
                best_score = score
                best_params = params

        best_model = self.model_cls(**best_params)
        best_model.fit(dataset)
        trials_df = (
            pd.DataFrame(records)
            .sort_values(self.metric, ascending=not spec.greater_is_better)
            .reset_index(drop=True)
        )
        return TuningResult(
            best_params=best_params,
            best_score=float(best_score),
            best_model=best_model,
            trials_df=trials_df,
        )


class OptunaTuner:
    """Optuna-powered Bayesian hyperparameter tuner (requires `optuna` extra)."""

    def __init__(
        self,
        model_cls: type[BaseForecaster],
        suggest_fn: Callable[[Any], dict[str, Any]],
        *,
        cv: RollingOriginCV,
        n_trials: int = 15,
        metric: str = "mae",
        fixed_params: dict[str, Any] | None = None,
    ) -> None:
        self.model_cls = model_cls
        self.suggest_fn = suggest_fn
        self.cv = cv
        self.n_trials = int(n_trials)
        self.metric = metric
        self.fixed_params = dict(fixed_params) if fixed_params else {}

    def fit(self, dataset: ForecastDataset) -> TuningResult:
        optuna = require_optional_dependency("optuna", extra="optuna", purpose="OptunaTuner")
        spec = MetricRegistry.get(self.metric)
        direction = "maximize" if spec.greater_is_better else "minimize"

        def _objective(trial: Any) -> float:
            params = {**self.fixed_params, **self.suggest_fn(trial)}
            model = self.model_cls(**params)
            return _score_model_cv(model, dataset, self.cv, self.metric)

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(direction=direction)
        study.optimize(_objective, n_trials=self.n_trials)

        best_params = {**self.fixed_params, **study.best_params}
        best_model = self.model_cls(**best_params)
        best_model.fit(dataset)
        trials_df = study.trials_dataframe()
        return TuningResult(
            best_params=best_params,
            best_score=float(study.best_value),
            best_model=best_model,
            trials_df=trials_df,
        )
