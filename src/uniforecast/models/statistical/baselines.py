"""Native statistical baseline forecasters with analytical uncertainty bounds."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from uniforecast.data.dataset import ForecastDataset
from uniforecast.data.result import ForecastResult
from uniforecast.models.base import BaseForecaster, ModelCapabilities, ModelFamily
from uniforecast.models.registry import register_model


class _BaseBaselineForecaster(BaseForecaster):
    """Shared base for fast statistical baselines supporting univariate & multivariate targets."""

    family = ModelFamily.STATISTICAL
    capabilities = ModelCapabilities(
        univariate=True,
        multivariate=True,
        panel_global=True,
        supports_probabilistic=True,
        supports_quantiles=True,
    )

    def __init__(self, *, name: str | None = None) -> None:
        super().__init__(name=name)
        self._series_data: dict[tuple[Any, str], np.ndarray] = {}
        self._sigma: dict[tuple[Any, str], float] = {}

    def _fit(self, dataset: ForecastDataset) -> None:
        df = dataset.to_pandas()
        id_col = dataset.schema.id_col
        self._series_data = {}
        self._sigma = {}
        for sid, grp in df.groupby(id_col, sort=False):
            for tgt in dataset.schema.target_cols:
                arr = grp[tgt].to_numpy(dtype=float)
                arr = arr[np.isfinite(arr)]
                self._series_data[(sid, tgt)] = arr
                self._sigma[(sid, tgt)] = self._estimate_sigma(arr)

    def _estimate_sigma(self, arr: np.ndarray) -> float:
        if len(arr) < 2:
            return 1.0
        diffs = np.diff(arr)
        sd = float(np.std(diffs))
        return max(sd, 1e-6)

    def _forecast_one(self, arr: np.ndarray, sigma: float, h: int) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def _predict(
        self,
        h: int,
        dataset: ForecastDataset,
        future_df: pd.DataFrame | None,
        levels: list[int | float] | None,
        quantiles: list[float] | None,
    ) -> ForecastResult:
        df = dataset.to_pandas()
        id_col = dataset.schema.id_col
        point_preds: dict[tuple[Any, str], np.ndarray] = {}
        std_preds: dict[tuple[Any, str], np.ndarray] = {}

        for sid, grp in df.groupby(id_col, sort=False):
            for tgt in dataset.schema.target_cols:
                arr = grp[tgt].to_numpy(dtype=float)
                arr = arr[np.isfinite(arr)]
                if len(arr) == 0:
                    arr = self._series_data.get((sid, tgt), np.array([0.0]))
                sigma = self._sigma.get((sid, tgt), self._estimate_sigma(arr))
                yhat, std = self._forecast_one(arr, sigma, h)
                point_preds[(sid, tgt)] = yhat
                std_preds[(sid, tgt)] = std

        return self._build_forecast_result(
            dataset=dataset,
            h=h,
            point_preds=point_preds,
            std_preds=std_preds,
            future_df=future_df,
            levels=levels,
            quantiles=quantiles,
        )


@register_model("naive")
class NaiveForecaster(_BaseBaselineForecaster):
    """Forecast equal to the last observed value with random-walk standard errors."""

    def _forecast_one(self, arr: np.ndarray, sigma: float, h: int) -> tuple[np.ndarray, np.ndarray]:
        last = float(arr[-1])
        yhat = np.full(h, last, dtype=float)
        std = sigma * np.sqrt(np.arange(1, h + 1, dtype=float))
        return yhat, std


@register_model("seasonal_naive")
class SeasonalNaiveForecaster(_BaseBaselineForecaster):
    """Forecast repeating the last observed season of length ``season_length``."""

    def __init__(self, season_length: int = 7, *, name: str | None = None) -> None:
        super().__init__(name=name)
        self.season_length = max(1, int(season_length))

    def _estimate_sigma(self, arr: np.ndarray) -> float:
        m = self.season_length
        if len(arr) <= m:
            return super()._estimate_sigma(arr)
        diffs = arr[m:] - arr[:-m]
        return max(float(np.std(diffs)), 1e-6)

    def _forecast_one(self, arr: np.ndarray, sigma: float, h: int) -> tuple[np.ndarray, np.ndarray]:
        m = min(self.season_length, len(arr))
        tail = arr[-m:]
        reps = int(np.ceil(h / m))
        yhat = np.tile(tail, reps)[:h].astype(float)
        k = np.floor(np.arange(h, dtype=float) / max(1, self.season_length)) + 1.0
        std = sigma * np.sqrt(k)
        return yhat, std


@register_model("historic_average")
class HistoricAverageForecaster(_BaseBaselineForecaster):
    """Constant forecast equal to the historical sample mean."""

    def _estimate_sigma(self, arr: np.ndarray) -> float:
        if len(arr) < 2:
            return 1.0
        return max(float(np.std(arr)), 1e-6)

    def _forecast_one(self, arr: np.ndarray, sigma: float, h: int) -> tuple[np.ndarray, np.ndarray]:
        mean_val = float(np.mean(arr))
        yhat = np.full(h, mean_val, dtype=float)
        n = max(len(arr), 1)
        std = np.full(h, sigma * np.sqrt(1.0 + 1.0 / n), dtype=float)
        return yhat, std


@register_model("drift")
class DriftForecaster(_BaseBaselineForecaster):
    """Linear extrapolation connecting the first and last historical observations."""

    def _forecast_one(self, arr: np.ndarray, sigma: float, h: int) -> tuple[np.ndarray, np.ndarray]:
        n = len(arr)
        if n < 2:
            return np.full(h, float(arr[-1]), dtype=float), np.full(h, sigma, dtype=float)
        slope = float((arr[-1] - arr[0]) / (n - 1))
        steps = np.arange(1, h + 1, dtype=float)
        yhat = float(arr[-1]) + slope * steps
        std = sigma * np.sqrt(steps * (1.0 + steps / max(n - 1, 1)))
        return yhat, std


@register_model("window_average")
class WindowAverageForecaster(_BaseBaselineForecaster):
    """Forecast equal to the mean of the last ``window_size`` observations."""

    def __init__(self, window_size: int = 7, *, name: str | None = None) -> None:
        super().__init__(name=name)
        self.window_size = max(1, int(window_size))

    def _forecast_one(self, arr: np.ndarray, sigma: float, h: int) -> tuple[np.ndarray, np.ndarray]:
        w = min(self.window_size, len(arr))
        val = float(np.mean(arr[-w:]))
        yhat = np.full(h, val, dtype=float)
        std = sigma * np.sqrt(1.0 + np.arange(1, h + 1, dtype=float) / max(w, 1))
        return yhat, std
