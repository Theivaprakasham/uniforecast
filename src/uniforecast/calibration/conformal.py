"""Conformal prediction calibrators: Split Conformal, CQR, and Adaptive Conformal (ACI)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd

from uniforecast.calibration.base import (
    BaseCalibrator,
    _align_actuals_and_forecasts,
    _finite_sample_quantile,
)
from uniforecast.data.dataset import ForecastDataset
from uniforecast.data.result import ForecastResult
from uniforecast.data.schema import ForecastSchema
from uniforecast.exceptions import DataValidationError


def _add_horizon_step(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values(["model", "target", "unique_id", "cutoff", "ds"], kind="mergesort").copy()
    group_keys = ["model", "target", "unique_id"]
    if "cutoff" in out.columns and not out["cutoff"].isna().all():
        group_keys.append("cutoff")
    out["_h_step"] = out.groupby(group_keys, sort=False).cumcount() + 1
    return out


class SplitConformalCalibrator(BaseCalibrator):
    """Split / cross-conformal prediction intervals with finite-sample coverage guarantees.

    Supports global, per-horizon, or per-series residual grouping, and symmetric (`|y - yhat|`)
    or asymmetric (`yhat - y`, `y - yhat`) nonconformity scores.
    """

    def __init__(
        self,
        *,
        grouping: Literal["global", "horizon", "series"] = "horizon",
        symmetric: bool = True,
        finite_sample: bool = True,
    ) -> None:
        super().__init__()
        if grouping not in {"global", "horizon", "series"}:
            raise DataValidationError("`grouping` must be 'global', 'horizon', or 'series'.")
        self.grouping = grouping
        self.symmetric = symmetric
        self.finite_sample = finite_sample
        self._global_scores: np.ndarray = np.array([])
        self._global_signed: np.ndarray = np.array([])
        self._group_scores: dict[Any, np.ndarray] = {}
        self._group_signed: dict[Any, np.ndarray] = {}

    def fit(
        self,
        actuals: pd.DataFrame | ForecastDataset,
        cv_forecasts: ForecastResult | pd.DataFrame,
        *,
        schema: ForecastSchema | None = None,
    ) -> SplitConformalCalibrator:
        merged = _align_actuals_and_forecasts(actuals, cv_forecasts, schema=schema)
        signed = merged["y_true"].to_numpy(dtype=float) - merged["yhat"].to_numpy(dtype=float)
        abs_scores = np.abs(signed)

        self._global_signed = signed
        self._global_scores = abs_scores
        self._group_scores = {}
        self._group_signed = {}

        if self.grouping == "horizon":
            for h_val, idx in merged.groupby("horizon_step", sort=False).groups.items():
                pos = merged.index.get_indexer(idx)
                h_int = int(str(h_val))
                self._group_scores[h_int] = abs_scores[pos]
                self._group_signed[h_int] = signed[pos]
        elif self.grouping == "series":
            for sid, idx in merged.groupby("unique_id", sort=False).groups.items():
                pos = merged.index.get_indexer(idx)
                self._group_scores[sid] = abs_scores[pos]
                self._group_signed[sid] = signed[pos]

        self._is_fitted = True
        return self

    def _get_arrays(self, h_step: int, series_id: Any) -> tuple[np.ndarray, np.ndarray]:
        if self.grouping == "horizon":
            return (
                self._group_scores.get(h_step, self._global_scores),
                self._group_signed.get(h_step, self._global_signed),
            )
        if self.grouping == "series":
            return (
                self._group_scores.get(series_id, self._global_scores),
                self._group_signed.get(series_id, self._global_signed),
            )
        return self._global_scores, self._global_signed

    def calibrate(
        self,
        forecasts: ForecastResult,
        *,
        levels: Sequence[int | float] | None = (80, 95),
        quantiles: Sequence[float] | None = None,
    ) -> ForecastResult:
        self._check_fitted()
        df = _add_horizon_step(forecasts.to_pandas())
        h_steps = df["_h_step"].to_numpy(dtype=int)
        sids = df["unique_id"].tolist()
        yhats = df["yhat"].to_numpy(dtype=float)

        if levels:
            for lvl in levels:
                lvl_key = int(lvl) if float(lvl).is_integer() else lvl
                alpha = 1.0 - float(lvl) / 100.0
                lo_vals = np.empty(len(df), dtype=float)
                hi_vals = np.empty(len(df), dtype=float)
                for i in range(len(df)):
                    abs_arr, signed_arr = self._get_arrays(int(h_steps[i]), sids[i])
                    yhat = float(yhats[i])
                    if self.symmetric:
                        radius = _finite_sample_quantile(abs_arr, 1.0 - alpha, self.finite_sample)
                        lo_vals[i] = yhat - radius
                        hi_vals[i] = yhat + radius
                    else:
                        q_lo = float(np.quantile(signed_arr, alpha / 2.0))
                        q_hi = float(np.quantile(signed_arr, 1.0 - alpha / 2.0))
                        lo_vals[i] = yhat + q_lo
                        hi_vals[i] = yhat + q_hi
                df[f"yhat_lo_{lvl_key}"] = lo_vals
                df[f"yhat_hi_{lvl_key}"] = hi_vals

        if quantiles:
            for q in quantiles:
                q_vals = np.empty(len(df), dtype=float)
                for i in range(len(df)):
                    _, signed_arr = self._get_arrays(int(h_steps[i]), sids[i])
                    shift = float(np.quantile(signed_arr, float(q))) if len(signed_arr) else 0.0
                    q_vals[i] = float(yhats[i]) + shift
                df[f"q_{q}"] = q_vals

        df = df.drop(columns=["_h_step"])
        return ForecastResult(
            df=df,
            model_name=forecasts.model_name,
            horizon=forecasts.horizon,
            metadata={**forecasts.metadata, "calibrator": "SplitConformalCalibrator"},
        )


class ConformalizedQuantileRegression(BaseCalibrator):
    """Conformalized Quantile Regression (CQR — Romano et al. 2019).

    Adjusts raw quantile forecasts `[q_lo, q_hi]` using the nonconformity score
    `E_i = max(q_lo_i - y_i, y_i - q_hi_i)` to guarantee finite-sample coverage
    while preserving heteroscedastic interval widths.
    """

    def __init__(
        self,
        *,
        grouping: Literal["global", "horizon"] = "horizon",
        finite_sample: bool = True,
    ) -> None:
        super().__init__()
        self.grouping = grouping
        self.finite_sample = finite_sample
        self._scores_by_level: dict[tuple[float, Any], np.ndarray] = {}
        self._global_by_level: dict[float, np.ndarray] = {}
        self._fallback_conformal = SplitConformalCalibrator(
            grouping=grouping, symmetric=True, finite_sample=finite_sample
        )

    @staticmethod
    def _find_quantile_pair(df: pd.DataFrame, level: float) -> tuple[str, str] | None:
        alpha = 1.0 - float(level) / 100.0
        target_lo = alpha / 2.0
        target_hi = 1.0 - alpha / 2.0
        q_cols = [c for c in df.columns if c.startswith("q_")]
        if not q_cols:
            return None
        q_map = {float(c.split("_", 1)[1]): c for c in q_cols}
        lo_match = min(q_map, key=lambda k: abs(k - target_lo))
        hi_match = min(q_map, key=lambda k: abs(k - target_hi))
        if abs(lo_match - target_lo) <= 0.06 and abs(hi_match - target_hi) <= 0.06:
            return q_map[lo_match], q_map[hi_match]
        return None

    def fit(
        self,
        actuals: pd.DataFrame | ForecastDataset,
        cv_forecasts: ForecastResult | pd.DataFrame,
        *,
        schema: ForecastSchema | None = None,
    ) -> ConformalizedQuantileRegression:
        self._fallback_conformal.fit(actuals, cv_forecasts, schema=schema)
        merged = _align_actuals_and_forecasts(actuals, cv_forecasts, schema=schema)
        self._scores_by_level = {}
        self._global_by_level = {}

        y = merged["y_true"].to_numpy(dtype=float)
        q_cols = sorted([c for c in merged.columns if c.startswith("q_")])
        # Pre-compute CQR scores for common levels whenever symmetric quantile pairs exist
        for lvl in (50, 80, 90, 95, 99):
            pair = self._find_quantile_pair(merged, float(lvl))
            if pair is None:
                continue
            lo_col, hi_col = pair
            q_lo = merged[lo_col].to_numpy(dtype=float)
            q_hi = merged[hi_col].to_numpy(dtype=float)
            scores = np.maximum(q_lo - y, y - q_hi)
            self._global_by_level[float(lvl)] = scores
            if self.grouping == "horizon":
                for h_val, idx in merged.groupby("horizon_step", sort=False).groups.items():
                    pos = merged.index.get_indexer(idx)
                    self._scores_by_level[(float(lvl), int(str(h_val)))] = scores[pos]

        # If quantile columns exist but none matched standard levels, still record available pair
        if not self._global_by_level and len(q_cols) >= 2:
            lo_col, hi_col = q_cols[0], q_cols[-1]
            q_lo_p = float(lo_col.split("_", 1)[1])
            q_hi_p = float(hi_col.split("_", 1)[1])
            inferred_lvl = round((q_hi_p - q_lo_p) * 100.0, 2)
            scores = np.maximum(
                merged[lo_col].to_numpy(dtype=float) - y,
                y - merged[hi_col].to_numpy(dtype=float),
            )
            self._global_by_level[inferred_lvl] = scores

        self._is_fitted = True
        return self

    def calibrate(
        self,
        forecasts: ForecastResult,
        *,
        levels: Sequence[int | float] | None = (80, 95),
        quantiles: Sequence[float] | None = None,
    ) -> ForecastResult:
        self._check_fitted()
        df = _add_horizon_step(forecasts.to_pandas())
        req_levels = list(levels) if levels is not None else [80, 95]

        fallback_levels = []
        for lvl in req_levels:
            lvl_f = float(lvl)
            lvl_key = int(lvl) if lvl_f.is_integer() else lvl
            pair = self._find_quantile_pair(df, lvl_f)
            if pair is None or lvl_f not in self._global_by_level:
                fallback_levels.append(lvl)
                continue

            lo_col, hi_col = pair
            alpha = 1.0 - lvl_f / 100.0
            lo_out = np.empty(len(df), dtype=float)
            hi_out = np.empty(len(df), dtype=float)
            h_steps = df["_h_step"].to_numpy(dtype=int)
            lo_src = df[lo_col].to_numpy(dtype=float)
            hi_src = df[hi_col].to_numpy(dtype=float)
            for i in range(len(df)):
                h_step = int(h_steps[i])
                scores = self._scores_by_level.get((lvl_f, h_step), self._global_by_level[lvl_f])
                delta = _finite_sample_quantile(scores, 1.0 - alpha, self.finite_sample)
                lo_out[i] = float(lo_src[i]) - delta
                hi_out[i] = float(hi_src[i]) + delta
            df[f"yhat_lo_{lvl_key}"] = lo_out
            df[f"yhat_hi_{lvl_key}"] = hi_out

        df = df.drop(columns=["_h_step"])
        res = ForecastResult(
            df=df,
            model_name=forecasts.model_name,
            horizon=forecasts.horizon,
            metadata={**forecasts.metadata, "calibrator": "ConformalizedQuantileRegression"},
        )
        if fallback_levels or quantiles:
            res = self._fallback_conformal.calibrate(
                res, levels=fallback_levels or None, quantiles=quantiles
            )
        return res


class AdaptiveConformalCalibrator(BaseCalibrator):
    """Adaptive Conformal Inference (ACI — Gibbs & Candès 2021) for non-stationary streams.

    Dynamically adapts effective miscoverage rate ``alpha_t`` after each observed batch via
    ``alpha_{t+1} = alpha_t + gamma * (alpha - err_t)`` so long-run empirical coverage tracks
    ``1 - alpha`` even under distribution shift.
    """

    def __init__(
        self,
        *,
        alpha: float = 0.10,
        gamma: float = 0.05,
        window_size: int | None = None,
    ) -> None:
        super().__init__()
        if not (0.0 < alpha < 1.0):
            raise DataValidationError("`alpha` must be in (0, 1).")
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.window_size = window_size
        self.alpha_t: float = float(alpha)
        self._scores: list[float] = []

    def fit(
        self,
        actuals: pd.DataFrame | ForecastDataset,
        cv_forecasts: ForecastResult | pd.DataFrame,
        *,
        schema: ForecastSchema | None = None,
    ) -> AdaptiveConformalCalibrator:
        merged = _align_actuals_and_forecasts(actuals, cv_forecasts, schema=schema)
        abs_err = np.abs(
            merged["y_true"].to_numpy(dtype=float) - merged["yhat"].to_numpy(dtype=float)
        )
        self._scores = abs_err.tolist()
        if self.window_size is not None and len(self._scores) > self.window_size:
            self._scores = self._scores[-self.window_size :]
        self.alpha_t = self.alpha
        self._is_fitted = True
        return self

    def update(
        self,
        actuals: pd.DataFrame | ForecastDataset,
        calibrated_forecasts: ForecastResult,
        *,
        schema: ForecastSchema | None = None,
    ) -> float:
        """Update ``alpha_t`` and residual buffer using newly observed actuals."""
        self._check_fitted()
        merged = _align_actuals_and_forecasts(actuals, calibrated_forecasts, schema=schema)
        lvl = round((1.0 - self.alpha) * 100.0, 4)
        lvl_key = int(lvl) if float(lvl).is_integer() else lvl
        lo_col, hi_col = f"yhat_lo_{lvl_key}", f"yhat_hi_{lvl_key}"

        y = merged["y_true"].to_numpy(dtype=float)
        yhat = merged["yhat"].to_numpy(dtype=float)
        new_scores = np.abs(y - yhat).tolist()

        if lo_col in merged.columns and hi_col in merged.columns:
            lo = merged[lo_col].to_numpy(dtype=float)
            hi = merged[hi_col].to_numpy(dtype=float)
            for yi, loi, hii in zip(y, lo, hi, strict=False):
                err_t = 0.0 if (loi <= yi <= hii) else 1.0
                self.alpha_t = float(
                    np.clip(self.alpha_t + self.gamma * (self.alpha - err_t), 0.001, 0.999)
                )

        self._scores.extend(new_scores)
        if self.window_size is not None and len(self._scores) > self.window_size:
            self._scores = self._scores[-self.window_size :]
        return self.alpha_t

    def calibrate(
        self,
        forecasts: ForecastResult,
        *,
        levels: Sequence[int | float] | None = None,
        quantiles: Sequence[float] | None = None,
    ) -> ForecastResult:
        self._check_fitted()
        df = forecasts.to_pandas()
        scores = np.asarray(self._scores, dtype=float)
        req_levels = list(levels) if levels is not None else [round((1.0 - self.alpha) * 100.0, 4)]

        for lvl in req_levels:
            lvl_f = float(lvl)
            lvl_key = int(lvl_f) if lvl_f.is_integer() else lvl_f
            # Scale adaptive alpha_t around nominal level
            nominal_alpha = 1.0 - lvl_f / 100.0
            eff_alpha = float(
                np.clip(nominal_alpha * (self.alpha_t / max(self.alpha, 1e-6)), 0.001, 0.999)
            )
            radius = _finite_sample_quantile(scores, 1.0 - eff_alpha, finite_sample=True)
            df[f"yhat_lo_{lvl_key}"] = df["yhat"] - radius
            df[f"yhat_hi_{lvl_key}"] = df["yhat"] + radius

        return ForecastResult(
            df=df,
            model_name=forecasts.model_name,
            horizon=forecasts.horizon,
            metadata={
                **forecasts.metadata,
                "calibrator": "AdaptiveConformalCalibrator",
                "alpha_t": self.alpha_t,
            },
        )
