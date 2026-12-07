"""Calibration diagnostics and quantile monotonicity enforcement."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from uniforecast.calibration.base import _align_actuals_and_forecasts
from uniforecast.data.dataset import ForecastDataset
from uniforecast.data.result import ForecastResult
from uniforecast.data.schema import ForecastSchema


class QuantileMonotonicityFixer:
    """Resolve quantile crossing via non-decreasing isotonic sorting across quantile levels."""

    @staticmethod
    def fix(result: ForecastResult) -> ForecastResult:
        """Return a new ForecastResult with non-crossing quantiles and valid interval bounds."""
        df = result.to_pandas()
        q_cols = result.quantile_cols
        if len(q_cols) >= 2:
            q_mat = df[q_cols].to_numpy(dtype=float)
            q_mat_sorted = np.sort(q_mat, axis=1)
            for j, col in enumerate(q_cols):
                df[col] = q_mat_sorted[:, j]

        for lvl in result.interval_levels:
            lo_c, hi_c = f"yhat_lo_{lvl}", f"yhat_hi_{lvl}"
            lo = df[lo_c].to_numpy(dtype=float)
            hi = df[hi_c].to_numpy(dtype=float)
            df[lo_c] = np.minimum(lo, hi)
            df[hi_c] = np.maximum(lo, hi)

        return ForecastResult(
            df=df,
            model_name=result.model_name,
            horizon=result.horizon,
            metadata={**result.metadata, "monotonicity_fixed": True},
        )


def calibration_summary(
    actuals: pd.DataFrame | ForecastDataset,
    forecasts: ForecastResult,
    *,
    levels: Sequence[int | float] | None = None,
    schema: ForecastSchema | None = None,
) -> pd.DataFrame:
    """Compute nominal vs empirical coverage, ACE, Winkler score, and MPIW per interval level."""
    merged = _align_actuals_and_forecasts(actuals, forecasts, schema=schema)
    target_levels = list(levels) if levels is not None else forecasts.interval_levels
    y = merged["y_true"].to_numpy(dtype=float)
    rows = []

    for lvl in target_levels:
        lvl_key = int(lvl) if float(lvl).is_integer() else lvl
        lo_c, hi_c = f"yhat_lo_{lvl_key}", f"yhat_hi_{lvl_key}"
        if lo_c not in merged.columns or hi_c not in merged.columns:
            continue
        lo = merged[lo_c].to_numpy(dtype=float)
        hi = merged[hi_c].to_numpy(dtype=float)
        alpha = 1.0 - float(lvl) / 100.0
        covered = (y >= lo) & (y <= hi)
        emp_cov = float(np.mean(covered))
        nom_cov = float(lvl) / 100.0
        width = hi - lo
        winkler = width + (2.0 / max(alpha, 1e-8)) * (
            np.maximum(lo - y, 0.0) + np.maximum(y - hi, 0.0)
        )
        rows.append(
            {
                "level": lvl_key,
                "nominal_coverage": nom_cov,
                "empirical_coverage": emp_cov,
                "ace": emp_cov - nom_cov,
                "mpiw": float(np.mean(width)),
                "winkler_score": float(np.mean(winkler)),
                "n_obs": len(y),
            }
        )

    return pd.DataFrame(rows)
