"""Residual bootstrap calibrator for probabilistic quantiles and intervals."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
import pandas as pd

from uniforecast.calibration.base import BaseCalibrator, _align_actuals_and_forecasts
from uniforecast.calibration.conformal import _add_horizon_step
from uniforecast.data.dataset import ForecastDataset
from uniforecast.data.result import ForecastResult
from uniforecast.data.schema import ForecastSchema


class ResidualBootstrapCalibrator(BaseCalibrator):
    """Horizon-stratified residual bootstrap uncertainty calibrator."""

    def __init__(
        self,
        *,
        n_samples: int = 500,
        grouping: Literal["global", "horizon"] = "horizon",
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.n_samples = int(n_samples)
        self.grouping = grouping
        self.seed = int(seed)
        self._global_resids: np.ndarray = np.array([0.0])
        self._horizon_resids: dict[int, np.ndarray] = {}

    def fit(
        self,
        actuals: pd.DataFrame | ForecastDataset,
        cv_forecasts: ForecastResult | pd.DataFrame,
        *,
        schema: ForecastSchema | None = None,
    ) -> ResidualBootstrapCalibrator:
        merged = _align_actuals_and_forecasts(actuals, cv_forecasts, schema=schema)
        resids = merged["y_true"].to_numpy(dtype=float) - merged["yhat"].to_numpy(dtype=float)
        self._global_resids = resids
        self._horizon_resids = {}
        if self.grouping == "horizon":
            for h_val, idx in merged.groupby("horizon_step", sort=False).groups.items():
                pos = merged.index.get_indexer(idx)
                self._horizon_resids[int(str(h_val))] = resids[pos]
        self._is_fitted = True
        return self

    def calibrate(
        self,
        forecasts: ForecastResult,
        *,
        levels: Sequence[int | float] | None = (80, 95),
        quantiles: Sequence[float] | None = (0.1, 0.5, 0.9),
    ) -> ForecastResult:
        self._check_fitted()
        rng = np.random.default_rng(self.seed)
        df = _add_horizon_step(forecasts.to_pandas())

        n_rows = len(df)
        samples = np.empty((n_rows, self.n_samples), dtype=float)
        h_steps = df["_h_step"].to_numpy(dtype=int)
        yhats = df["yhat"].to_numpy(dtype=float)
        for i in range(n_rows):
            pool = (
                self._horizon_resids.get(int(h_steps[i]), self._global_resids)
                if self.grouping == "horizon"
                else self._global_resids
            )
            draws = rng.choice(pool, size=self.n_samples, replace=True)
            samples[i] = float(yhats[i]) + draws

        if quantiles:
            for q in quantiles:
                df[f"q_{q}"] = np.quantile(samples, float(q), axis=1)

        if levels:
            for lvl in levels:
                lvl_key = int(lvl) if float(lvl).is_integer() else lvl
                alpha = 1.0 - float(lvl) / 100.0
                df[f"yhat_lo_{lvl_key}"] = np.quantile(samples, alpha / 2.0, axis=1)
                df[f"yhat_hi_{lvl_key}"] = np.quantile(samples, 1.0 - alpha / 2.0, axis=1)

        df = df.drop(columns=["_h_step"])
        return ForecastResult(
            df=df,
            model_name=forecasts.model_name,
            horizon=forecasts.horizon,
            metadata={**forecasts.metadata, "calibrator": "ResidualBootstrapCalibrator"},
        )
