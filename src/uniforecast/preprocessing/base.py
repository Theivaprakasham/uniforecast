"""Base interface for leakage-safe time-series transformers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import pandas as pd

from uniforecast.data.dataset import ForecastDataset
from uniforecast.data.result import ForecastResult
from uniforecast.data.schema import ForecastSchema
from uniforecast.exceptions import NotFittedError


class BaseTransformer(ABC):
    """Abstract base class for leakage-safe dataset transformers.

    Subclasses fit parameters strictly on training data and support inverse
    transforming point, quantile, and prediction-interval columns in forecasts.
    """

    def __init__(self) -> None:
        self._is_fitted: bool = False

    @property
    def is_fitted(self) -> bool:
        """Return True if the transformer has been fitted."""
        return self._is_fitted

    def _check_fitted(self) -> None:
        if not self._is_fitted:
            raise NotFittedError(f"{type(self).__name__} must be fitted before calling transform.")

    @abstractmethod
    def fit(self, dataset: ForecastDataset) -> BaseTransformer:
        """Fit transformer statistics strictly on ``dataset``."""

    @abstractmethod
    def transform(self, dataset: ForecastDataset) -> ForecastDataset:
        """Transform ``dataset`` using fitted parameters."""

    def fit_transform(self, dataset: ForecastDataset) -> ForecastDataset:
        """Fit on ``dataset`` and return transformed dataset."""
        return self.fit(dataset).transform(dataset)

    def transform_future_df(
        self,
        future_df: pd.DataFrame,
        schema: ForecastSchema,
    ) -> pd.DataFrame:
        """Optionally transform standalone ``future_df`` at prediction time."""
        return future_df

    def inverse_transform_values(
        self,
        values: pd.Series | Any,
        *,
        series_id: Any,
        target: str,
    ) -> Any:
        """Invert transformation on a 1D array/series for a specific `(series_id, target)`."""
        return values

    def inverse_transform_result(self, result: ForecastResult) -> ForecastResult:
        """Inverse-transform `yhat`, quantile columns, and interval bounds in a ForecastResult."""
        self._check_fitted()
        df = result.to_pandas()
        prob_cols = ["yhat", *result.quantile_cols]
        for lvl in result.interval_levels:
            prob_cols.extend([f"yhat_lo_{lvl}", f"yhat_hi_{lvl}"])
        prob_cols = [c for c in dict.fromkeys(prob_cols) if c in df.columns]

        out_parts = []
        for (sid, tgt), grp in df.groupby(["unique_id", "target"], sort=False):
            part = grp.copy()
            for col in prob_cols:
                part[col] = self.inverse_transform_values(
                    part[col].to_numpy(dtype=float),
                    series_id=sid,
                    target=str(tgt),
                )
            out_parts.append(part)

        new_df = pd.concat(out_parts, ignore_index=True) if out_parts else df
        return ForecastResult(
            df=new_df,
            model_name=result.model_name,
            horizon=result.horizon,
            metadata=dict(result.metadata),
        )
