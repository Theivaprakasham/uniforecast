"""Ensemble forecaster combining heterogeneous models via averaging or CV-weighted stacking."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from uniforecast.data.dataset import ForecastDataset
from uniforecast.data.result import ForecastResult
from uniforecast.data.splits import RollingOriginCV
from uniforecast.exceptions import DataValidationError
from uniforecast.models.base import BaseForecaster, ModelCapabilities, ModelFamily
from uniforecast.models.registry import register_model


@register_model("ensemble")
class EnsembleForecaster(BaseForecaster):
    """Combine multiple `BaseForecaster` models using mean, median, inverse-error, or NNLS stacking."""

    family = ModelFamily.ENSEMBLE
    capabilities = ModelCapabilities(
        univariate=True,
        multivariate=True,
        panel_global=True,
        supports_static=True,
        supports_past_covariates=True,
        supports_future_covariates=True,
        supports_probabilistic=True,
        supports_quantiles=True,
    )

    def __init__(
        self,
        models: Sequence[BaseForecaster],
        *,
        method: Literal["mean", "median", "inverse_error", "nnls"] = "mean",
        cv: RollingOriginCV | None = None,
        horizon: int = 7,
        name: str | None = None,
    ) -> None:
        if not models:
            raise DataValidationError("EnsembleForecaster requires at least one member model.")
        if method not in {"mean", "median", "inverse_error", "nnls"}:
            raise DataValidationError(f"Unknown ensemble method '{method}'.")
        super().__init__(name=name or f"Ensemble({method})")
        self.models = list(models)
        self.method = method
        self.cv = cv
        self.horizon = int(horizon)
        self.weights_: np.ndarray = np.ones(len(self.models), dtype=float) / len(self.models)

    def _fit(self, dataset: ForecastDataset) -> None:
        n_m = len(self.models)
        if self.method in {"inverse_error", "nnls"}:
            cv = self.cv or RollingOriginCV(horizon=self.horizon, n_windows=2)
            oof_actuals: list[pd.DataFrame] = []
            oof_preds_per_model: list[list[pd.DataFrame]] = [[] for _ in range(n_m)]

            for fold in cv.split(dataset):
                act = fold.test.to_pandas()
                # Melt actuals into (unique_id, ds, target, y_true)
                melted = act.melt(
                    id_vars=[dataset.schema.id_col, dataset.schema.time_col],
                    value_vars=dataset.schema.target_cols,
                    var_name="target",
                    value_name="y_true",
                ).rename(
                    columns={dataset.schema.id_col: "unique_id", dataset.schema.time_col: "ds"}
                )
                melted["fold_id"] = fold.fold_id
                oof_actuals.append(melted)

                for m_idx, member in enumerate(self.models):
                    cloned = member.clone()
                    cloned.fit(fold.train)
                    pred_df = cloned.predict(
                        h=cv.horizon, future_df=fold.test.future_df
                    ).to_pandas()
                    pred_df["fold_id"] = fold.fold_id
                    oof_preds_per_model[m_idx].append(pred_df)

            act_all = pd.concat(oof_actuals, ignore_index=True)
            merged = act_all[["unique_id", "ds", "target", "fold_id", "y_true"]].copy()
            pred_cols: list[str] = []
            for m_idx in range(n_m):
                m_df = pd.concat(oof_preds_per_model[m_idx], ignore_index=True)
                col = f"yhat_{m_idx}"
                pred_cols.append(col)
                merged = merged.merge(
                    m_df[["unique_id", "ds", "target", "fold_id", "yhat"]].rename(
                        columns={"yhat": col}
                    ),
                    on=["unique_id", "ds", "target", "fold_id"],
                    how="inner",
                )

            P = merged[pred_cols].to_numpy(dtype=float)
            y = merged["y_true"].to_numpy(dtype=float)
            if self.method == "inverse_error":
                maes = np.mean(np.abs(P - y[:, None]), axis=0)
                inv = 1.0 / np.maximum(maes, 1e-8)
                self.weights_ = inv / np.sum(inv)
            else:
                raw_w, _ = nnls(P, y)
                w_sum = float(np.sum(raw_w))
                self.weights_ = raw_w / w_sum if w_sum > 1e-12 else (np.ones(n_m) / n_m)
        else:
            self.weights_ = np.ones(n_m, dtype=float) / n_m

        # Fit all member models on full dataset
        for member in self.models:
            member.fit(dataset)

    def _predict(
        self,
        h: int,
        dataset: ForecastDataset,
        future_df: pd.DataFrame | None,
        levels: list[int | float] | None,
        quantiles: list[float] | None,
    ) -> ForecastResult:
        member_results = [
            m.predict(
                h=h,
                dataset=dataset,
                future_df=future_df,
                levels=levels,
                quantiles=quantiles,
            )
            for m in self.models
        ]
        dfs = [r.to_pandas() for r in member_results]
        base = dfs[0][["unique_id", "ds", "target", "cutoff"]].copy()
        base["model"] = self.name

        def _combine(col_name: str) -> np.ndarray:
            stacked = np.vstack([d[col_name].to_numpy(dtype=float) for d in dfs])
            if self.method == "median":
                return np.asarray(np.median(stacked, axis=0), dtype=float)
            return np.asarray(np.tensordot(self.weights_, stacked, axes=(0, 0)), dtype=float)

        base["yhat"] = _combine("yhat")

        # Combine shared quantile & interval columns via linear opinion pool
        shared_cols = set(dfs[0].columns)
        for d in dfs[1:]:
            shared_cols &= set(d.columns)
        for col in sorted(shared_cols):
            if col.startswith("q_") or col.startswith("yhat_lo_") or col.startswith("yhat_hi_"):
                base[col] = _combine(col)

        return ForecastResult(
            df=base,
            model_name=self.name,
            horizon=h,
            metadata={"weights": self.weights_.tolist(), "members": [m.name for m in self.models]},
        )

    def clone(self) -> EnsembleForecaster:
        return EnsembleForecaster(
            models=[m.clone() for m in self.models],
            method=self.method,
            cv=self.cv,
            horizon=self.horizon,
            name=self._custom_name,
        )
