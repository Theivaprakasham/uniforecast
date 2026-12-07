"""Leakage-safe time-series preprocessors, scalers, imputers, and calendar extractors."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import special, stats

from uniforecast.data.dataset import ForecastDataset
from uniforecast.data.schema import ForecastSchema
from uniforecast.exceptions import DataValidationError
from uniforecast.preprocessing.base import BaseTransformer


class PerSeriesScaler(BaseTransformer):
    """Per-series (or global) scaler supporting standard, minmax, and robust scaling."""

    def __init__(
        self,
        method: Literal["standard", "minmax", "robust"] = "standard",
        *,
        cols: Sequence[str] | None = None,
        per_series: bool = True,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        if method not in {"standard", "minmax", "robust"}:
            raise DataValidationError(f"Unsupported scaling method '{method}'.")
        self.method = method
        self.cols = list(cols) if cols is not None else None
        self.per_series = per_series
        self.eps = eps
        self._stats: dict[tuple[Any, str], tuple[float, float]] = {}
        self._fitted_cols: list[str] = []

    def _compute_loc_scale(self, arr: np.ndarray) -> tuple[float, float]:
        clean = arr[np.isfinite(arr)]
        if len(clean) == 0:
            return 0.0, 1.0
        if self.method == "standard":
            loc = float(np.mean(clean))
            scale = float(np.std(clean))
        elif self.method == "minmax":
            loc = float(np.min(clean))
            scale = float(np.max(clean) - loc)
        else:
            loc = float(np.median(clean))
            q75, q25 = np.percentile(clean, [75.0, 25.0])
            scale = float(q75 - q25)
        return loc, max(scale, self.eps)

    def fit(self, dataset: ForecastDataset) -> PerSeriesScaler:
        df = dataset.to_pandas()
        id_col = dataset.schema.id_col
        self._fitted_cols = (
            list(self.cols) if self.cols is not None else list(dataset.schema.target_cols)
        )
        self._stats = {}

        if self.per_series:
            for sid, grp in df.groupby(id_col, sort=False):
                for col in self._fitted_cols:
                    self._stats[(sid, col)] = self._compute_loc_scale(
                        grp[col].to_numpy(dtype=float)
                    )
        else:
            for col in self._fitted_cols:
                self._stats[("__global__", col)] = self._compute_loc_scale(
                    df[col].to_numpy(dtype=float)
                )

        self._is_fitted = True
        return self

    def transform(self, dataset: ForecastDataset) -> ForecastDataset:
        self._check_fitted()
        df = dataset.to_pandas()
        id_col = dataset.schema.id_col
        for sid, idx in df.groupby(id_col, sort=False).groups.items():
            key_id = sid if self.per_series else "__global__"
            for col in self._fitted_cols:
                if col not in df.columns:
                    continue
                loc, scale = self._stats.get((key_id, col), (0.0, 1.0))
                df.loc[idx, col] = (df.loc[idx, col].to_numpy(dtype=float) - loc) / scale
        return dataset.with_data(df)

    def inverse_transform_values(
        self,
        values: Any,
        *,
        series_id: Any,
        target: str,
    ) -> np.ndarray:
        self._check_fitted()
        arr = np.asarray(values, dtype=float)
        key_id = series_id if self.per_series else "__global__"
        loc, scale = self._stats.get((key_id, target), (0.0, 1.0))
        return arr * scale + loc


class Log1pTransformer(BaseTransformer):
    """Log(1 + x - shift) variance-stabilizing transform with safe negative shift per series."""

    def __init__(self, *, cols: Sequence[str] | None = None, eps: float = 1e-6) -> None:
        super().__init__()
        self.cols = list(cols) if cols is not None else None
        self.eps = eps
        self._shifts: dict[tuple[Any, str], float] = {}
        self._fitted_cols: list[str] = []

    def fit(self, dataset: ForecastDataset) -> Log1pTransformer:
        df = dataset.to_pandas()
        id_col = dataset.schema.id_col
        self._fitted_cols = (
            list(self.cols) if self.cols is not None else list(dataset.schema.target_cols)
        )
        self._shifts = {}
        for sid, grp in df.groupby(id_col, sort=False):
            for col in self._fitted_cols:
                min_v = float(np.nanmin(grp[col].to_numpy(dtype=float)))
                self._shifts[(sid, col)] = 0.0 if min_v >= 0.0 else (-min_v + self.eps)
        self._is_fitted = True
        return self

    def transform(self, dataset: ForecastDataset) -> ForecastDataset:
        self._check_fitted()
        df = dataset.to_pandas()
        id_col = dataset.schema.id_col
        for sid, idx in df.groupby(id_col, sort=False).groups.items():
            for col in self._fitted_cols:
                if col not in df.columns:
                    continue
                shift = self._shifts.get((sid, col), 0.0)
                vals = np.maximum(df.loc[idx, col].to_numpy(dtype=float) + shift, -1.0 + self.eps)
                df.loc[idx, col] = np.log1p(vals)
        return dataset.with_data(df)

    def inverse_transform_values(self, values: Any, *, series_id: Any, target: str) -> np.ndarray:
        self._check_fitted()
        arr = np.asarray(values, dtype=float)
        shift = self._shifts.get((series_id, target), 0.0)
        return np.asarray(np.expm1(arr) - shift, dtype=float)


class BoxCoxTransformer(BaseTransformer):
    """Per-series Box-Cox power transform estimated via MLE on training data."""

    def __init__(self, *, cols: Sequence[str] | None = None, eps: float = 1e-4) -> None:
        super().__init__()
        self.cols = list(cols) if cols is not None else None
        self.eps = eps
        self._params: dict[tuple[Any, str], tuple[float, float]] = {}
        self._fitted_cols: list[str] = []

    def fit(self, dataset: ForecastDataset) -> BoxCoxTransformer:
        df = dataset.to_pandas()
        id_col = dataset.schema.id_col
        self._fitted_cols = (
            list(self.cols) if self.cols is not None else list(dataset.schema.target_cols)
        )
        self._params = {}
        for sid, grp in df.groupby(id_col, sort=False):
            for col in self._fitted_cols:
                arr = grp[col].to_numpy(dtype=float)
                finite = arr[np.isfinite(arr)]
                min_v = float(np.min(finite)) if len(finite) else 1.0
                shift = 0.0 if min_v > 0.0 else (-min_v + self.eps)
                shifted = finite + shift
                if len(shifted) < 4 or np.std(shifted) < 1e-10:
                    lam = 1.0
                else:
                    _, lam_raw = stats.boxcox(shifted)
                    lam = float(np.clip(lam_raw, -2.0, 2.0))
                self._params[(sid, col)] = (shift, lam)
        self._is_fitted = True
        return self

    def transform(self, dataset: ForecastDataset) -> ForecastDataset:
        self._check_fitted()
        df = dataset.to_pandas()
        id_col = dataset.schema.id_col
        for sid, idx in df.groupby(id_col, sort=False).groups.items():
            for col in self._fitted_cols:
                if col not in df.columns:
                    continue
                shift, lam = self._params.get((sid, col), (0.0, 1.0))
                vals = np.maximum(df.loc[idx, col].to_numpy(dtype=float) + shift, self.eps)
                df.loc[idx, col] = special.boxcox(vals, lam)
        return dataset.with_data(df)

    def inverse_transform_values(self, values: Any, *, series_id: Any, target: str) -> np.ndarray:
        self._check_fitted()
        arr = np.asarray(values, dtype=float)
        shift, lam = self._params.get((series_id, target), (0.0, 1.0))
        inv = np.asarray(special.inv_boxcox(arr, lam), dtype=float) - shift
        return np.asarray(inv, dtype=float)


class Differencer(BaseTransformer):
    """Regular (`d`) and seasonal (`D`) differencing with exact multi-step forecast inversion."""

    def __init__(self, d: int = 1, D: int = 0, seasonal_period: int = 1) -> None:
        super().__init__()
        if d < 0 or D < 0:
            raise DataValidationError("Differencing orders `d` and `D` must be >= 0.")
        if D > 0 and seasonal_period < 2:
            raise DataValidationError("`seasonal_period` must be >= 2 when `D > 0`.")
        self.d = d
        self.D = D
        self.seasonal_period = seasonal_period
        self._tails: dict[tuple[Any, str], np.ndarray] = {}
        self._target_cols: list[str] = []

    def fit(self, dataset: ForecastDataset) -> Differencer:
        df = dataset.to_pandas()
        id_col = dataset.schema.id_col
        self._target_cols = list(dataset.schema.target_cols)
        self._tails = {}
        tail_len = self.d + self.D * self.seasonal_period + 1
        for sid, grp in df.groupby(id_col, sort=False):
            for col in self._target_cols:
                arr = grp[col].to_numpy(dtype=float)
                self._tails[(sid, col)] = arr[-tail_len:].copy()
        self._is_fitted = True
        return self

    def _diff_array(self, arr: np.ndarray) -> np.ndarray:
        out = arr.astype(float).copy()
        for _ in range(self.D):
            shifted = np.roll(out, self.seasonal_period)
            shifted[: self.seasonal_period] = np.nan
            out = out - shifted
        for _ in range(self.d):
            prev = np.roll(out, 1)
            prev[0] = np.nan
            out = out - prev
        return out

    def transform(self, dataset: ForecastDataset) -> ForecastDataset:
        self._check_fitted()
        df = dataset.to_pandas()
        id_col = dataset.schema.id_col
        for _sid, idx in df.groupby(id_col, sort=False).groups.items():
            for col in self._target_cols:
                diffed = self._diff_array(df.loc[idx, col].to_numpy(dtype=float))
                # Fill initial NaNs with 0.0 to keep downstream models clean without dropping rows
                diffed = np.nan_to_num(diffed, nan=0.0)
                df.loc[idx, col] = diffed
        return dataset.with_data(df)

    def inverse_transform_values(self, values: Any, *, series_id: Any, target: str) -> np.ndarray:
        self._check_fitted()
        diffs = np.asarray(values, dtype=float).copy()
        if self.d == 0 and self.D == 0:
            return diffs
        hist = self._tails.get((series_id, target))
        if hist is None or len(hist) == 0:
            return diffs

        # Compute intermediate series before last differencing operations cleanly
        states: list[np.ndarray] = [hist.copy()]
        cur = hist.copy()
        for _ in range(self.D):
            cur = cur[self.seasonal_period :] - cur[: -self.seasonal_period]
            states.append(cur.copy())
        for _ in range(self.d):
            cur = np.diff(cur)
            states.append(cur.copy())

        # Invert regular differencing steps
        h = len(diffs)
        cur_future = diffs
        state_idx = len(states) - 2
        for _ in range(self.d):
            anchor = float(states[state_idx][-1])
            restored = np.empty(h, dtype=float)
            for i in range(h):
                anchor = anchor + cur_future[i]
                restored[i] = anchor
            cur_future = restored
            state_idx -= 1

        # Invert seasonal differencing steps
        for _ in range(self.D):
            base_tail = states[state_idx][-self.seasonal_period :]
            restored = np.empty(h, dtype=float)
            for i in range(h):
                prev_val = (
                    base_tail[i] if i < self.seasonal_period else restored[i - self.seasonal_period]
                )
                restored[i] = cur_future[i] + prev_val
            cur_future = restored
            state_idx -= 1

        return cur_future


class MissingValueImputer(BaseTransformer):
    """Per-series missing value imputation with optional missingness indicator columns."""

    def __init__(
        self,
        strategy: Literal["ffill", "bfill", "linear", "seasonal", "constant"] = "linear",
        *,
        fill_value: float = 0.0,
        seasonal_period: int = 1,
        cols: Sequence[str] | None = None,
        add_indicators: bool = False,
    ) -> None:
        super().__init__()
        self.strategy = strategy
        self.fill_value = fill_value
        self.seasonal_period = max(1, seasonal_period)
        self.cols = list(cols) if cols is not None else None
        self.add_indicators = add_indicators
        self._medians: dict[tuple[Any, str], float] = {}
        self._fitted_cols: list[str] = []

    def fit(self, dataset: ForecastDataset) -> MissingValueImputer:
        df = dataset.to_pandas()
        id_col = dataset.schema.id_col
        self._fitted_cols = (
            list(self.cols)
            if self.cols is not None
            else [*dataset.schema.target_cols, *dataset.schema.dynamic_covariates]
        )
        self._medians = {}
        for sid, grp in df.groupby(id_col, sort=False):
            for col in self._fitted_cols:
                if col in grp.columns:
                    med = float(np.nanmedian(grp[col].to_numpy(dtype=float)))
                    self._medians[(sid, col)] = med if np.isfinite(med) else self.fill_value
        self._is_fitted = True
        return self

    def transform(self, dataset: ForecastDataset) -> ForecastDataset:
        self._check_fitted()
        df = dataset.to_pandas()
        id_col = dataset.schema.id_col
        new_past_covs = list(dataset.schema.past_covariates)

        for col in self._fitted_cols:
            if col not in df.columns:
                continue
            if self.add_indicators:
                ind_col = f"{col}_isna"
                df[ind_col] = df[col].isna().astype(float)
                if ind_col not in new_past_covs:
                    new_past_covs.append(ind_col)

        for sid, idx in df.groupby(id_col, sort=False).groups.items():
            for col in self._fitted_cols:
                if col not in df.columns:
                    continue
                s = df.loc[idx, col].astype(float)
                if not s.isna().any():
                    continue
                if self.strategy == "ffill":
                    filled = s.ffill().bfill()
                elif self.strategy == "bfill":
                    filled = s.bfill().ffill()
                elif self.strategy == "linear":
                    filled = s.interpolate(method="linear", limit_direction="both")
                elif self.strategy == "seasonal" and self.seasonal_period > 1:
                    filled = s.copy()
                    nan_mask = filled.isna()
                    shifted = filled.shift(self.seasonal_period)
                    filled = filled.where(~nan_mask, shifted)
                    filled = filled.interpolate(method="linear", limit_direction="both")
                else:
                    filled = s.fillna(self.fill_value)
                fallback = self._medians.get((sid, col), self.fill_value)
                df.loc[idx, col] = filled.fillna(fallback)

        new_schema: ForecastSchema = dataset.schema
        if self.add_indicators:
            new_schema = dataset.schema.with_overrides(past_covariates=new_past_covs)
        return dataset.with_data(df, schema=new_schema)


class OutlierClipper(BaseTransformer):
    """Winsorize outliers per series using IQR or z-score fences fitted on training data."""

    def __init__(
        self,
        method: Literal["iqr", "zscore"] = "iqr",
        *,
        threshold: float = 3.0,
        cols: Sequence[str] | None = None,
    ) -> None:
        super().__init__()
        self.method = method
        self.threshold = threshold
        self.cols = list(cols) if cols is not None else None
        self._bounds: dict[tuple[Any, str], tuple[float, float]] = {}
        self._fitted_cols: list[str] = []

    def fit(self, dataset: ForecastDataset) -> OutlierClipper:
        df = dataset.to_pandas()
        id_col = dataset.schema.id_col
        self._fitted_cols = (
            list(self.cols) if self.cols is not None else list(dataset.schema.target_cols)
        )
        self._bounds = {}
        for sid, grp in df.groupby(id_col, sort=False):
            for col in self._fitted_cols:
                arr = grp[col].to_numpy(dtype=float)
                finite = arr[np.isfinite(arr)]
                if len(finite) < 4:
                    self._bounds[(sid, col)] = (-np.inf, np.inf)
                    continue
                if self.method == "iqr":
                    q25, q75 = np.percentile(finite, [25.0, 75.0])
                    iqr = max(float(q75 - q25), 1e-8)
                    lo = float(q25 - self.threshold * iqr)
                    hi = float(q75 + self.threshold * iqr)
                else:
                    mu = float(np.mean(finite))
                    sd = max(float(np.std(finite)), 1e-8)
                    lo = mu - self.threshold * sd
                    hi = mu + self.threshold * sd
                self._bounds[(sid, col)] = (lo, hi)
        self._is_fitted = True
        return self

    def transform(self, dataset: ForecastDataset) -> ForecastDataset:
        self._check_fitted()
        df = dataset.to_pandas()
        id_col = dataset.schema.id_col
        for sid, idx in df.groupby(id_col, sort=False).groups.items():
            for col in self._fitted_cols:
                if col not in df.columns:
                    continue
                lo, hi = self._bounds.get((sid, col), (-np.inf, np.inf))
                df.loc[idx, col] = np.clip(df.loc[idx, col].to_numpy(dtype=float), lo, hi)
        return dataset.with_data(df)


class CalendarFeatureExtractor(BaseTransformer):
    """Extract deterministic cyclical & calendar future covariates from timestamps."""

    def __init__(
        self,
        *,
        include_dow: bool = True,
        include_month: bool = True,
        include_hour: bool = False,
        fourier_period: int | None = None,
        fourier_order: int = 2,
    ) -> None:
        super().__init__()
        self.include_dow = include_dow
        self.include_month = include_month
        self.include_hour = include_hour
        self.fourier_period = fourier_period
        self.fourier_order = fourier_order
        self._added_cols: list[str] = []
        self._t0_map: dict[Any, Any] = {}

    def _build_features(self, df: pd.DataFrame, id_col: str, time_col: str) -> pd.DataFrame:
        out = df.copy()
        ts = out[time_col]
        is_dt = pd.api.types.is_datetime64_any_dtype(ts)
        added: list[str] = []

        if is_dt:
            dt = pd.to_datetime(ts).dt
            if self.include_dow:
                dow = dt.dayofweek.to_numpy(dtype=float)
                out["cal_dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
                out["cal_dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
                added.extend(["cal_dow_sin", "cal_dow_cos"])
            if self.include_month:
                month = (dt.month - 1).to_numpy(dtype=float)
                out["cal_month_sin"] = np.sin(2.0 * np.pi * month / 12.0)
                out["cal_month_cos"] = np.cos(2.0 * np.pi * month / 12.0)
                added.extend(["cal_month_sin", "cal_month_cos"])
            if self.include_hour:
                hour = dt.hour.to_numpy(dtype=float)
                out["cal_hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
                out["cal_hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
                added.extend(["cal_hour_sin", "cal_hour_cos"])

        if self.fourier_period and self.fourier_period > 1:
            for sid, idx in out.groupby(id_col, sort=False).groups.items():
                t0 = self._t0_map.get(sid, out.loc[idx, time_col].iloc[0])
                if is_dt:
                    step_idx = np.arange(len(idx), dtype=float)
                    # Approximate integer step delta if t0 is datetime
                    t_vals = pd.to_datetime(out.loc[idx, time_col])
                    diffs = t_vals.diff().dropna()
                    if not diffs.empty and diffs.median().total_seconds() > 0:
                        step_sec = diffs.median().total_seconds()
                        step_idx = (
                            t_vals - pd.Timestamp(t0)
                        ).dt.total_seconds().to_numpy() / step_sec
                else:
                    step_idx = out.loc[idx, time_col].to_numpy(dtype=float) - float(t0)

                for k in range(1, self.fourier_order + 1):
                    s_col = f"cal_fourier_sin_{self.fourier_period}_{k}"
                    c_col = f"cal_fourier_cos_{self.fourier_period}_{k}"
                    out.loc[idx, s_col] = np.sin(2.0 * np.pi * k * step_idx / self.fourier_period)
                    out.loc[idx, c_col] = np.cos(2.0 * np.pi * k * step_idx / self.fourier_period)
                    if s_col not in added:
                        added.extend([s_col, c_col])

        self._added_cols = added
        return out

    def fit(self, dataset: ForecastDataset) -> CalendarFeatureExtractor:
        df = dataset.to_pandas()
        id_col = dataset.schema.id_col
        time_col = dataset.schema.time_col
        self._t0_map = {sid: grp[time_col].iloc[0] for sid, grp in df.groupby(id_col, sort=False)}
        _ = self._build_features(df.head(min(len(df), 32)), id_col, time_col)
        self._is_fitted = True
        return self

    def transform(self, dataset: ForecastDataset) -> ForecastDataset:
        self._check_fitted()
        id_col = dataset.schema.id_col
        time_col = dataset.schema.time_col
        new_df = self._build_features(dataset.to_pandas(), id_col, time_col)
        new_futr = (
            self._build_features(dataset.future_df, id_col, time_col)
            if dataset.future_df is not None
            else None
        )
        new_covs = list(dict.fromkeys([*dataset.schema.future_covariates, *self._added_cols]))
        new_schema = dataset.schema.with_overrides(future_covariates=new_covs)
        return dataset.with_data(new_df, schema=new_schema, future_df=new_futr)

    def transform_future_df(
        self,
        future_df: pd.DataFrame,
        schema: ForecastSchema,
    ) -> pd.DataFrame:
        self._check_fitted()
        return self._build_features(future_df, schema.id_col, schema.time_col)
