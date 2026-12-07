"""Direct multi-horizon forecasting strategy (one model per horizon step)."""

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


class DirectStrategy(BaseStrategy):
    """Train ``H`` separate horizon-specific models (for ``h = 1 .. H``)."""

    name = "direct"

    def __init__(self) -> None:
        super().__init__()
        self._models: dict[tuple[str, int], Any] = {}
        self._q_models: dict[tuple[str, int, float], Any] = {}

    def fit(
        self,
        dataset: ForecastDataset,
        estimator_factory: Callable[[], Any],
        feature_engine: TabularFeatureEngine,
        *,
        horizon: int = 1,
        quantile_estimator_factory: Callable[[float], Any] | None = None,
        quantiles: Sequence[float] = (),
    ) -> DirectStrategy:
        if horizon <= 0:
            raise DataValidationError("DirectStrategy requires `horizon > 0` during fit().")
        feature_engine.fit(dataset)
        self._target_cols = list(dataset.schema.target_cols)
        self._trained_horizon = horizon
        self._quantiles = list(quantiles)
        self._models = {}
        self._q_models = {}

        feat_names_ref: list[str] = []
        for h_step in range(1, horizon + 1):
            X_df, y_mat, feat_names = feature_engine.build_training_table(
                dataset, horizon=h_step, pooled=False, multi_output=False
            )
            if X_df.empty:
                raise DataValidationError(
                    f"Training table empty for horizon {h_step}; series too short."
                )
            if not feat_names_ref:
                feat_names_ref = feat_names
            y_2d = y_mat.reshape(-1, 1) if y_mat.ndim == 1 else y_mat
            for idx, tgt in enumerate(self._target_cols):
                model = estimator_factory()
                model.fit(X_df[feat_names_ref], y_2d[:, idx])
                self._models[(tgt, h_step)] = model

                if quantile_estimator_factory is not None:
                    for q in self._quantiles:
                        q_model = quantile_estimator_factory(q)
                        q_model.fit(X_df[feat_names_ref], y_2d[:, idx])
                        self._q_models[(tgt, h_step, q)] = q_model

        self._feature_names = feat_names_ref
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
            raise NotFittedError("DirectStrategy must be fitted before predict().")
        if h > self._trained_horizon:
            raise DataValidationError(
                f"DirectStrategy was fitted for max horizon={self._trained_horizon}, got h={h}."
            )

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
            h_step = step + 1
            step_rows = [
                feature_engine.build_step_feature_row(
                    hist_targets=ctx["target_hist"],
                    past_covs=ctx["past_covs"],
                    future_covs_at_target=ctx["futr_rows"][step],
                    static_values=ctx["static_vals"],
                    series_id=ctx["series_id"],
                )
                for ctx in contexts
            ]
            X_step = _align_feature_frame(step_rows, self._feature_names)

            for tgt in self._target_cols:
                preds = np.asarray(self._models[(tgt, h_step)].predict(X_step), dtype=float).ravel()
                for c_idx, ctx in enumerate(contexts):
                    point_preds[(ctx["series_id"], tgt)][step] = float(preds[c_idx])

                for q in self._quantiles:
                    if (tgt, h_step, q) in self._q_models:
                        q_vals = np.asarray(
                            self._q_models[(tgt, h_step, q)].predict(X_step), dtype=float
                        ).ravel()
                        for c_idx, ctx in enumerate(contexts):
                            q_preds[(ctx["series_id"], tgt, q)][step] = float(q_vals[c_idx])

        if not self._q_models:
            q_preds = {}
        return point_preds, q_preds
