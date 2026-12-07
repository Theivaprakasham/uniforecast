"""Base strategy protocol and factory for multi-step time-series forecasting."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd

from uniforecast.data.dataset import ForecastDataset
from uniforecast.preprocessing.features import TabularFeatureEngine

StrategyType = Literal["recursive", "direct", "pooled_direct", "dirrec", "multi_output"]


def _extract_series_contexts(
    dataset: ForecastDataset,
    h: int,
    future_df: pd.DataFrame | None,
) -> list[dict[str, Any]]:
    """Extract per-series history, past covariates, static values, and future covariates."""
    schema = dataset.schema
    id_col = schema.id_col
    df = dataset.to_pandas()
    futr_grid = dataset.make_future_dataframe(h, future_df=future_df) if h > 0 else pd.DataFrame()

    contexts: list[dict[str, Any]] = []
    for sid, grp in df.groupby(id_col, sort=False):
        target_hist = {t: grp[t].to_numpy(dtype=float).copy() for t in schema.target_cols}
        past_covs = {c: grp[c].to_numpy(dtype=float).copy() for c in schema.past_covariates}
        static_vals = {c: grp[c].iloc[0] for c in schema.static_features if c in grp.columns}

        futr_rows: list[dict[str, float]] = []
        if schema.future_covariates and not futr_grid.empty:
            f_sub = futr_grid[futr_grid[id_col] == sid]
            for _, r in f_sub.iterrows():
                futr_rows.append({c: float(r[c]) for c in schema.future_covariates})
        else:
            futr_rows = [{} for _ in range(h)]

        contexts.append(
            {
                "series_id": sid,
                "target_hist": target_hist,
                "past_covs": past_covs,
                "static_vals": static_vals,
                "futr_rows": futr_rows,
            }
        )
    return contexts


def _align_feature_frame(rows: list[dict[str, float]], feature_names: list[str]) -> pd.DataFrame:
    """Create a DataFrame with exact column alignment and NaN fallback matching training."""
    frame = pd.DataFrame(rows)
    for col in feature_names:
        if col not in frame.columns:
            frame[col] = 0.0
    return frame[feature_names].fillna(0.0)


class BaseStrategy(ABC):
    """Abstract base class for multi-step forecasting strategies."""

    name: str = "base"

    def __init__(self) -> None:
        self._feature_names: list[str] = []
        self._target_cols: list[str] = []
        self._trained_horizon: int | None = None
        self._quantiles: list[float] = []

    @abstractmethod
    def fit(
        self,
        dataset: ForecastDataset,
        estimator_factory: Callable[[], Any],
        feature_engine: TabularFeatureEngine,
        *,
        horizon: int = 1,
        quantile_estimator_factory: Callable[[float], Any] | None = None,
        quantiles: Sequence[float] = (),
    ) -> BaseStrategy:
        """Fit strategy model(s) on ``dataset``."""

    @abstractmethod
    def predict(
        self,
        dataset: ForecastDataset,
        h: int,
        feature_engine: TabularFeatureEngine,
        *,
        future_df: pd.DataFrame | None = None,
    ) -> tuple[dict[tuple[Any, str], np.ndarray], dict[tuple[Any, str, float], np.ndarray]]:
        """Generate point and optional quantile predictions for horizon ``h``."""
