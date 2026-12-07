"""Multi-output direct forecasting strategy (joint vector prediction of all horizon steps)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.multioutput import MultiOutputRegressor

from uniforecast.data.dataset import ForecastDataset
from uniforecast.exceptions import DataValidationError, NotFittedError
from uniforecast.preprocessing.features import TabularFeatureEngine
from uniforecast.strategies.base import (
    BaseStrategy,
    _align_feature_frame,
    _extract_series_contexts,
)


def _ensure_multioutput_estimator(estimator: Any) -> Any:
    """Wrap single-output sklearn estimators with MultiOutputRegressor when appropriate."""
    # Native multi-output models in sklearn (Ridge, LinearRegression, RandomForest, MLP, etc.)
    # support 2D targets directly; boosting models typically require MultiOutputRegressor.
    cls_name = type(estimator).__name__.lower()
    native_multi = any(
        key in cls_name
        for key in ("ridge", "linear", "lasso", "elasticnet", "randomforest", "extratrees", "mlp")
    )
    if native_multi:
        return estimator
    return MultiOutputRegressor(estimator)


class MultiOutputStrategy(BaseStrategy):
    """Predict ``[y_{t+1}, ..., y_{t+H}]`` jointly in a single multi-output forward pass."""

    name = "multi_output"

    def __init__(self) -> None:
        super().__init__()
        self._model: Any = None
        self._q_models: dict[float, Any] = {}

    def fit(
        self,
        dataset: ForecastDataset,
        estimator_factory: Callable[[], Any],
        feature_engine: TabularFeatureEngine,
        *,
        horizon: int = 1,
        quantile_estimator_factory: Callable[[float], Any] | None = None,
        quantiles: Sequence[float] = (),
    ) -> MultiOutputStrategy:
        if horizon <= 0:
            raise DataValidationError("MultiOutputStrategy requires `horizon > 0`.")
        feature_engine.fit(dataset)
        X_df, y_mat, feat_names = feature_engine.build_training_table(
            dataset, horizon=horizon, pooled=False, multi_output=True
        )
        if X_df.empty:
            raise DataValidationError("MultiOutputStrategy training table is empty.")

        self._feature_names = feat_names
        self._target_cols = list(dataset.schema.target_cols)
        self._trained_horizon = horizon
        self._quantiles = list(quantiles)

        self._model = _ensure_multioutput_estimator(estimator_factory())
        self._model.fit(X_df, y_mat)

        self._q_models = {}
        if quantile_estimator_factory is not None:
            for q in self._quantiles:
                qm = MultiOutputRegressor(quantile_estimator_factory(q))
                qm.fit(X_df, y_mat)
                self._q_models[q] = qm

        return self

    def predict(
        self,
        dataset: ForecastDataset,
        h: int,
        feature_engine: TabularFeatureEngine,
        *,
        future_df: pd.DataFrame | None = None,
    ) -> tuple[dict[tuple[Any, str], np.ndarray], dict[tuple[Any, str, float], np.ndarray]]:
        if self._model is None or self._trained_horizon is None:
            raise NotFittedError("MultiOutputStrategy must be fitted before predict().")
        if h > self._trained_horizon:
            raise DataValidationError(
                f"MultiOutputStrategy fitted for horizon={self._trained_horizon}, got h={h}."
            )

        contexts = _extract_series_contexts(dataset, h=self._trained_horizon, future_df=future_df)
        rows: list[dict[str, float]] = []
        for ctx in contexts:
            row = feature_engine.compute_causal_history_features(
                hist_targets=ctx["target_hist"],
                past_covs=ctx["past_covs"],
                static_values=ctx["static_vals"],
                series_id=ctx["series_id"],
            )
            for h_step in range(1, self._trained_horizon + 1):
                for cov, val in ctx["futr_rows"][h_step - 1].items():
                    row[f"futr_{cov}_h{h_step}"] = float(val)
            rows.append(row)

        X_pred = _align_feature_frame(rows, self._feature_names)
        raw_pred = np.asarray(self._model.predict(X_pred), dtype=float)
        if raw_pred.ndim == 1:
            raw_pred = raw_pred.reshape(len(contexts), -1)

        point_preds: dict[tuple[Any, str], np.ndarray] = {}
        q_preds: dict[tuple[Any, str, float], np.ndarray] = {}
        n_h = self._trained_horizon

        for c_idx, ctx in enumerate(contexts):
            sid = ctx["series_id"]
            for t_idx, tgt in enumerate(self._target_cols):
                start = t_idx * n_h
                point_preds[(sid, tgt)] = raw_pred[c_idx, start : start + h].copy()

        for q, qm in self._q_models.items():
            q_raw = np.asarray(qm.predict(X_pred), dtype=float)
            if q_raw.ndim == 1:
                q_raw = q_raw.reshape(len(contexts), -1)
            for c_idx, ctx in enumerate(contexts):
                sid = ctx["series_id"]
                for t_idx, tgt in enumerate(self._target_cols):
                    start = t_idx * n_h
                    q_preds[(sid, tgt, q)] = q_raw[c_idx, start : start + h].copy()

        return point_preds, q_preds
