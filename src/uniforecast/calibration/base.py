"""Base interface and alignment helpers for post-hoc forecast calibration."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np
import pandas as pd

from uniforecast.data.dataset import ForecastDataset
from uniforecast.data.result import ForecastResult
from uniforecast.data.schema import ForecastSchema
from uniforecast.exceptions import DataValidationError, NotFittedError


def _align_actuals_and_forecasts(
    actuals: pd.DataFrame | ForecastDataset,
    forecasts: ForecastResult | pd.DataFrame,
    *,
    schema: ForecastSchema | None = None,
) -> pd.DataFrame:
    """Align actual observations with ForecastResult rows and compute `horizon_step`."""
    if isinstance(actuals, ForecastDataset):
        act_df = actuals.to_pandas()
        schema = schema or actuals.schema
    else:
        act_df = actuals.copy()

    fc_df = forecasts.to_pandas() if isinstance(forecasts, ForecastResult) else forecasts.copy()

    if schema is not None:
        id_col = schema.id_col
        time_col = schema.time_col
        target_cols = schema.target_cols
        melted = act_df.melt(
            id_vars=[id_col, time_col],
            value_vars=[c for c in target_cols if c in act_df.columns],
            var_name="target",
            value_name="y_true",
        ).rename(columns={id_col: "unique_id", time_col: "ds"})
    elif {"unique_id", "ds", "target", "y_true"}.issubset(act_df.columns):
        melted = act_df[["unique_id", "ds", "target", "y_true"]].copy()
    elif {"unique_id", "ds", "y"}.issubset(act_df.columns):
        melted = act_df[["unique_id", "ds", "y"]].rename(columns={"y": "y_true"})
        melted["target"] = "y"
    else:
        # Infer wide columns other than unique_id, ds
        id_c = "unique_id" if "unique_id" in act_df.columns else act_df.columns[0]
        t_c = "ds" if "ds" in act_df.columns else act_df.columns[1]
        val_cols = [c for c in act_df.columns if c not in {id_c, t_c}]
        if not val_cols:
            raise DataValidationError("Could not infer target columns from `actuals`.")
        melted = act_df.melt(
            id_vars=[id_c, t_c],
            value_vars=val_cols,
            var_name="target",
            value_name="y_true",
        ).rename(columns={id_c: "unique_id", t_c: "ds"})

    # Add horizon_step per (unique_id, target, model, cutoff)
    fc_df = fc_df.sort_values(
        ["model", "target", "unique_id", "cutoff", "ds"], kind="mergesort"
    ).reset_index(drop=True)
    group_keys = ["model", "target", "unique_id"]
    if "cutoff" in fc_df.columns and not fc_df["cutoff"].isna().all():
        group_keys.append("cutoff")
    fc_df["horizon_step"] = fc_df.groupby(group_keys, sort=False).cumcount() + 1

    merged = fc_df.merge(melted, on=["unique_id", "ds", "target"], how="inner")
    if merged.empty:
        raise DataValidationError(
            "No overlapping `(unique_id, ds, target)` rows between actuals and forecasts."
        )
    return merged


def _finite_sample_quantile(scores: np.ndarray, level_prob: float, finite_sample: bool) -> float:
    """Compute conformal quantile with optional finite-sample `(n+1)/n` correction."""
    arr = np.asarray(scores, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return 0.0
    if finite_sample:
        q = min(1.0, float(np.ceil((n + 1) * level_prob) / n))
    else:
        q = float(np.clip(level_prob, 0.0, 1.0))
    return float(np.quantile(arr, q, method="higher" if hasattr(np, "quantile") else "linear"))


class BaseCalibrator(ABC):
    """Abstract base class for post-hoc uncertainty and quantile calibrators."""

    def __init__(self) -> None:
        self._is_fitted: bool = False

    @property
    def is_fitted(self) -> bool:
        """Return True once calibrated on out-of-sample residuals."""
        return self._is_fitted

    def _check_fitted(self) -> None:
        if not self._is_fitted:
            raise NotFittedError(f"{type(self).__name__} must be fitted before calibrate().")

    @abstractmethod
    def fit(
        self,
        actuals: pd.DataFrame | ForecastDataset,
        cv_forecasts: ForecastResult | pd.DataFrame,
        *,
        schema: ForecastSchema | None = None,
    ) -> BaseCalibrator:
        """Fit calibration parameters using out-of-sample CV forecasts and actuals."""

    @abstractmethod
    def calibrate(
        self,
        forecasts: ForecastResult,
        *,
        levels: Sequence[int | float] | None = (80, 95),
        quantiles: Sequence[float] | None = None,
    ) -> ForecastResult:
        """Produce calibrated prediction intervals and/or quantiles for ``forecasts``."""
