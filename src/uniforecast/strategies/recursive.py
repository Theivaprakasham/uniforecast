"""Recursive (step-by-step autoregressive rollout) forecasting strategy."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd

from uniforecast.data.dataset import ForecastDataset
from uniforecast.exceptions import DataValidationError, NotFittedError
from uniforecast.preprocessing.features import TabularFeatureEngine
from uniforecast.strategies.base import (
    BaseStrategy,
    _align_feature_frame,
    _extract_series_contexts,
)


class RecursiveStrategy(BaseStrategy):
    """Train a 1-step-ahead global model (per target) and roll forward for ``h`` steps."""

    name = "recursive"

    def __init__(self) -> None:
        super().__init__()
        self._models: dict[str, Any] = {}
        self._q_models: dict[tuple[str, float], Any] = {}

    def fit(
        self,
        dataset: ForecastDataset,
        estimator_factory: Callable[[], Any],
        feature_engine: TabularFeatureEngine,
        *,
        horizon: int = 1,
        quantile_estimator_factory: Callable[[float], Any] | None = None,
        quantiles: Sequence[float] = (),
    ) -> RecursiveStrategy:
        feature_engine.fit(dataset)
        X_df, y_mat, feat_names = feature_engine.build_training_table(
            dataset, horizon=1, pooled=False, multi_output=False
        )
        if X_df.empty:
            raise DataValidationError(
                "Training table is empty; series length is too short for configured lags."
            )

        self._feature_names = feat_names
        self._target_cols = list(dataset.schema.target_cols)
        self._quantiles = list(quantiles)
        self._models = {}
        self._q_models = {}

        y_2d = y_mat.reshape(-1, 1) if y_mat.ndim == 1 else y_mat
        for idx, tgt in enumerate(self._target_cols):
            model = estimator_factory()
            model.fit(X_df, y_2d[:, idx])
            self._models[tgt] = model

            if quantile_estimator_factory is not None:
                for q in self._quantiles:
                    q_model = quantile_estimator_factory(q)
                    q_model.fit(X_df, y_2d[:, idx])
                    self._q_models[(tgt, q)] = q_model

        return self

    def predict(
        self,
        dataset: ForecastDataset,
        h: int,
        feature_engine: TabularFeatureEngine,
        *,
        future_df: pd.DataFrame | None = None,
    ) -> tuple[dict[tuple[Any, str], np.ndarray], dict[tuple[Any, str, float], np.ndarray]]:
        if not self._models:
            raise NotFittedError("RecursiveStrategy must be fitted before predict().")

        contexts = _extract_series_contexts(dataset, h=h, future_df=future_df)
        point_preds: dict[tuple[Any, str], np.ndarray] = {
            (ctx["series_id"], tgt): np.empty(h, dtype=float)
            for ctx in contexts
            for tgt in self._target_cols
        }
        q_preds: dict[tuple[Any, str, float], np.ndarray] = {
            (ctx["series_id"], tgt, q): np.empty(h, dtype=float)
            for ctx in contexts
            for tgt in self._target_cols
            for q in self._quantiles
        }

        for step in range(h):
            step_rows: list[dict[str, float]] = []
            for ctx in contexts:
                row = feature_engine.build_step_feature_row(
                    hist_targets=ctx["target_hist"],
                    past_covs=ctx["past_covs"],
                    future_covs_at_target=ctx["futr_rows"][step],
                    static_values=ctx["static_vals"],
                    series_id=ctx["series_id"],
                )
                step_rows.append(row)

            X_step = _align_feature_frame(step_rows, self._feature_names)
            for tgt in self._target_cols:
                preds = np.asarray(self._models[tgt].predict(X_step), dtype=float).ravel()
                for c_idx, ctx in enumerate(contexts):
                    val = float(preds[c_idx])
                    point_preds[(ctx["series_id"], tgt)][step] = val
                    ctx["target_hist"][tgt] = np.append(ctx["target_hist"][tgt], val)

                for q in self._quantiles:
                    if (tgt, q) in self._q_models:
                        q_vals = np.asarray(
                            self._q_models[(tgt, q)].predict(X_step), dtype=float
                        ).ravel()
                        for c_idx, ctx in enumerate(contexts):
                            q_preds[(ctx["series_id"], tgt, q)][step] = float(q_vals[c_idx])

        if not self._q_models:
            q_preds = {}
        return point_preds, q_preds
