"""Pooled direct forecasting strategy (single global model across all origins and horizons)."""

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


class PooledDirectStrategy(BaseStrategy):
    """Pool ``(origin, horizon)`` pairs into one global model conditioned on ``horizon_step``.

    Unlike ``DirectStrategy`` (which trains ``H`` separate models) and ``RecursiveStrategy``
    (which accumulates rollout error), ``PooledDirectStrategy`` shares cross-horizon and
    cross-series statistical strength in a single model and predicts all ``n_series * h``
    points in one vectorized batch.
    """

    name = "pooled_direct"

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
    ) -> PooledDirectStrategy:
        if horizon <= 0:
            raise DataValidationError("PooledDirectStrategy requires `horizon > 0`.")
        feature_engine.fit(dataset)
        X_df, y_mat, feat_names = feature_engine.build_training_table(
            dataset, horizon=horizon, pooled=True, multi_output=False
        )
        if X_df.empty:
            raise DataValidationError(
                "Training table empty for PooledDirectStrategy; series too short for lags + horizon."
            )

        self._feature_names = feat_names
        self._target_cols = list(dataset.schema.target_cols)
        self._trained_horizon = horizon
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
        if not self._models or self._trained_horizon is None:
            raise NotFittedError("PooledDirectStrategy must be fitted before predict().")

        contexts = _extract_series_contexts(dataset, h=h, future_df=future_df)
        norm_denom = self._trained_horizon

        pooled_rows: list[dict[str, float]] = []
        row_index: list[tuple[Any, int]] = []
        for ctx in contexts:
            sid = ctx["series_id"]
            for step in range(h):
                h_step = step + 1
                row = feature_engine.build_step_feature_row(
                    hist_targets=ctx["target_hist"],
                    past_covs=ctx["past_covs"],
                    future_covs_at_target=ctx["futr_rows"][step],
                    static_values=ctx["static_vals"],
                    series_id=sid,
                    horizon_step=h_step,
                    max_horizon=norm_denom,
                )
                pooled_rows.append(row)
                row_index.append((sid, step))

        X_pred = _align_feature_frame(pooled_rows, self._feature_names)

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

        for tgt in self._target_cols:
            preds = np.asarray(self._models[tgt].predict(X_pred), dtype=float).ravel()
            for idx_row, (sid, step) in enumerate(row_index):
                point_preds[(sid, tgt)][step] = float(preds[idx_row])

            for q in self._quantiles:
                if (tgt, q) in self._q_models:
                    q_vals = np.asarray(
                        self._q_models[(tgt, q)].predict(X_pred), dtype=float
                    ).ravel()
                    for idx_row, (sid, step) in enumerate(row_index):
                        q_preds[(sid, tgt, q)][step] = float(q_vals[idx_row])

        if not self._q_models:
            q_preds = {}
        return point_preds, q_preds
