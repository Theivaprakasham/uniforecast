"""DirRec hybrid forecasting strategy (direct per-horizon models fed prior predictions)."""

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


class DirRecStrategy(BaseStrategy):
    """Hybrid Direct-Recursive strategy: step ``h`` model receives predictions from ``1 .. h-1``."""

    name = "dirrec"

    def __init__(self) -> None:
        super().__init__()
        self._models: dict[tuple[str, int], Any] = {}
        self._q_models: dict[tuple[str, int, float], Any] = {}
        self._step_features: dict[int, list[str]] = {}

    def fit(
        self,
        dataset: ForecastDataset,
        estimator_factory: Callable[[], Any],
        feature_engine: TabularFeatureEngine,
        *,
        horizon: int = 1,
        quantile_estimator_factory: Callable[[float], Any] | None = None,
        quantiles: Sequence[float] = (),
    ) -> DirRecStrategy:
        if horizon <= 0:
            raise DataValidationError("DirRecStrategy requires `horizon > 0`.")
        feature_engine.fit(dataset)
        self._target_cols = list(dataset.schema.target_cols)
        self._trained_horizon = horizon
        self._quantiles = list(quantiles)
        self._models = {}
        self._q_models = {}
        self._step_features = {}

        df = dataset.to_pandas()
        id_col = dataset.schema.id_col
        min_history = max(feature_engine.lags) if feature_engine.lags else 1

        # Build aligned origin dataset up to n - horizon - 1 so all horizons share origin samples
        base_rows: list[dict[str, float]] = []
        future_cov_by_step: dict[int, list[dict[str, float]]] = {
            s: [] for s in range(1, horizon + 1)
        }
        targets_by_step: dict[tuple[str, int], list[float]] = {
            (t, s): [] for t in self._target_cols for s in range(1, horizon + 1)
        }

        for sid, grp in df.groupby(id_col, sort=False):
            grp = grp.reset_index(drop=True)
            n = len(grp)
            static_vals = {
                c: grp[c].iloc[0] for c in dataset.schema.static_features if c in grp.columns
            }
            target_arrays = {t: grp[t].to_numpy(dtype=float) for t in self._target_cols}
            past_arrays = {c: grp[c].to_numpy(dtype=float) for c in dataset.schema.past_covariates}
            futr_arrays = {
                c: grp[c].to_numpy(dtype=float) for c in dataset.schema.future_covariates
            }

            for t in range(min_history - 1, n - horizon):
                hist_slice = {tgt: target_arrays[tgt][: t + 1] for tgt in self._target_cols}
                past_slice = {
                    cov: past_arrays[cov][: t + 1] for cov in dataset.schema.past_covariates
                }
                causal = feature_engine.compute_causal_history_features(
                    hist_targets=hist_slice,
                    past_covs=past_slice,
                    static_values=static_vals,
                    series_id=sid,
                )
                base_rows.append(causal)
                for h_step in range(1, horizon + 1):
                    fc = {
                        cov: float(futr_arrays[cov][t + h_step])
                        for cov in dataset.schema.future_covariates
                    }
                    future_cov_by_step[h_step].append(fc)
                    for tgt in self._target_cols:
                        targets_by_step[(tgt, h_step)].append(float(target_arrays[tgt][t + h_step]))

        if not base_rows:
            raise DataValidationError("DirRecStrategy training set is empty; series too short.")

        X_base = pd.DataFrame(base_rows).fillna(0.0)
        prior_preds_df = pd.DataFrame(index=X_base.index)

        for h_step in range(1, horizon + 1):
            futr_df_step = pd.DataFrame(
                [{f"futr_{k}": v for k, v in r.items()} for r in future_cov_by_step[h_step]],
                index=X_base.index,
            )
            X_step = pd.concat([X_base, futr_df_step, prior_preds_df], axis=1).fillna(0.0)
            self._step_features[h_step] = list(X_step.columns)

            for tgt in self._target_cols:
                y_vec = np.asarray(targets_by_step[(tgt, h_step)], dtype=float)
                model = estimator_factory()
                model.fit(X_step, y_vec)
                self._models[(tgt, h_step)] = model
                prior_preds_df[f"pred_{tgt}_h{h_step}"] = np.asarray(
                    model.predict(X_step), dtype=float
                ).ravel()

                if quantile_estimator_factory is not None:
                    for q in self._quantiles:
                        qm = quantile_estimator_factory(q)
                        qm.fit(X_step, y_vec)
                        self._q_models[(tgt, h_step, q)] = qm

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
            raise NotFittedError("DirRecStrategy must be fitted before predict().")
        if h > self._trained_horizon:
            raise DataValidationError(
                f"DirRecStrategy fitted for max horizon={self._trained_horizon}, got h={h}."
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

        base_rows = [
            feature_engine.compute_causal_history_features(
                hist_targets=ctx["target_hist"],
                past_covs=ctx["past_covs"],
                static_values=ctx["static_vals"],
                series_id=ctx["series_id"],
            )
            for ctx in contexts
        ]
        prior_cols: dict[str, np.ndarray] = {}

        for step in range(h):
            h_step = step + 1
            step_rows: list[dict[str, float]] = []
            for idx_ctx, ctx in enumerate(contexts):
                row = dict(base_rows[idx_ctx])
                for cov, val in ctx["futr_rows"][step].items():
                    row[f"futr_{cov}"] = float(val)
                for p_col, p_vals in prior_cols.items():
                    row[p_col] = float(p_vals[idx_ctx])
                step_rows.append(row)

            X_step = _align_feature_frame(step_rows, self._step_features[h_step])
            for tgt in self._target_cols:
                preds = np.asarray(self._models[(tgt, h_step)].predict(X_step), dtype=float).ravel()
                prior_cols[f"pred_{tgt}_h{h_step}"] = preds
                for idx_ctx, ctx in enumerate(contexts):
                    point_preds[(ctx["series_id"], tgt)][step] = float(preds[idx_ctx])

                for q in self._quantiles:
                    if (tgt, h_step, q) in self._q_models:
                        q_vals = np.asarray(
                            self._q_models[(tgt, h_step, q)].predict(X_step), dtype=float
                        ).ravel()
                        for idx_ctx, ctx in enumerate(contexts):
                            q_preds[(ctx["series_id"], tgt, q)][step] = float(q_vals[idx_ctx])

        if not self._q_models:
            q_preds = {}
        return point_preds, q_preds
