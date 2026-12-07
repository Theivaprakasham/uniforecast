"""Unified panel and multivariate time-series dataset container."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from uniforecast._compat import (
    detect_dataframe_backend,
    from_pandas_df,
    infer_seasonality_from_freq,
    normalize_freq_alias,
    require_optional_dependency,
    to_pandas_df,
)
from uniforecast.data.schema import ForecastSchema
from uniforecast.exceptions import DataValidationError


def _coerce_time_series(series: pd.Series) -> pd.Series:
    """Parse datetime-like strings/objects to Timestamp while preserving integer step indices."""
    if pd.api.types.is_integer_dtype(series):
        return series.astype(np.int64)
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series)
    try:
        return pd.to_datetime(series)
    except (ValueError, TypeError) as exc:
        raise DataValidationError(
            f"Time column '{series.name}' could not be parsed as datetime or integer step."
        ) from exc


def _infer_freq_for_series(times: pd.Series) -> str | None:
    """Infer frequency alias from sorted timestamps for a single series."""
    if pd.api.types.is_integer_dtype(times):
        return None
    if len(times) < 3:
        return None
    try:
        inferred = pd.infer_freq(pd.DatetimeIndex(times))
        if inferred is not None:
            return normalize_freq_alias(inferred)
    except (ValueError, TypeError):
        pass
    diffs = times.diff().dropna()
    if diffs.empty:
        return None
    median_delta = diffs.median()
    if pd.isna(median_delta) or not isinstance(median_delta, pd.Timedelta):
        return None
    seconds = float(median_delta.total_seconds())
    if abs(seconds - 3600) < 1:
        return "h"
    if abs(seconds - 86400) < 1:
        return "D"
    if abs(seconds - 7 * 86400) < 1:
        return "W"
    if 28 * 86400 <= seconds <= 31 * 86400:
        return "ME"
    return None


def _estimate_adf_like_pvalue(values: np.ndarray) -> float:
    """Compute a lightweight Dickey-Fuller t-statistic p-value proxy via OLS on diff(y)."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 12 or np.std(arr) < 1e-12:
        return 1.0
    dy = np.diff(arr)
    y_lag = arr[:-1]
    X = np.column_stack([np.ones(len(y_lag)), y_lag])
    coef, *_ = np.linalg.lstsq(X, dy, rcond=None)
    residuals = dy - X @ coef
    dof = max(len(dy) - 2, 1)
    sigma2 = float(np.sum(residuals**2) / dof)
    xtx_inv = np.linalg.pinv(X.T @ X)
    se_gamma = float(np.sqrt(max(sigma2 * xtx_inv[1, 1], 1e-18)))
    t_stat = float(coef[1] / se_gamma)
    # Approximate MacKinnon critical value mapping: t < -2.89 ~ p < 0.05
    if t_stat <= -3.5:
        return 0.01
    if t_stat <= -2.89:
        return 0.04
    if t_stat <= -2.58:
        return 0.09
    if t_stat <= -1.95:
        return 0.30
    return 0.75


def _detect_dominant_seasonal_lag(values: np.ndarray, max_lag: int = 60) -> int:
    """Detect strongest seasonal lag >= 2 via demeaned autocorrelation."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 8:
        return 1
    max_k = min(max_lag, n // 2)
    if max_k < 2:
        return 1
    centered = arr - np.mean(arr)
    denom = float(np.dot(centered, centered))
    if denom <= 1e-12:
        return 1
    acfs = [float(np.dot(centered[:-k], centered[k:]) / denom) for k in range(1, max_k + 1)]
    best_lag = 1
    best_acf = 0.25
    for idx in range(1, len(acfs) - 1):
        lag = idx + 1
        val = acfs[idx]
        if val > best_acf and val >= acfs[idx - 1] and val >= acfs[idx + 1]:
            best_acf = val
            best_lag = lag
    return best_lag


class ForecastDataset:
    """Canonical container for univariate/multivariate panel time-series data.

    Accepts ``pandas.DataFrame`` or ``polars.DataFrame`` (via ``narwhals``) and
    validates temporal ordering, uniqueness, and covariate consistency.
    """

    def __init__(
        self,
        data: Any,
        schema: ForecastSchema | None = None,
        *,
        static_df: Any | None = None,
        future_df: Any | None = None,
        id_col: str | None = None,
        time_col: str | None = None,
        target_col: str | list[str] | None = None,
        static_features: list[str] | None = None,
        past_covariates: list[str] | None = None,
        future_covariates: list[str] | None = None,
        freq: str | None = None,
        validate: bool = True,
    ) -> None:
        self._native_backend = detect_dataframe_backend(data)
        df = to_pandas_df(data)

        if schema is None:
            resolved_id = id_col or "unique_id"
            if id_col is None and resolved_id not in df.columns:
                df[resolved_id] = "series_0"
            schema = ForecastSchema(
                id_col=resolved_id,
                time_col=time_col or "ds",
                target_col=target_col or "y",
                static_features=static_features or [],
                past_covariates=past_covariates or [],
                future_covariates=future_covariates or [],
                freq=freq,
            )
        elif any(
            v is not None
            for v in (
                id_col,
                time_col,
                target_col,
                static_features,
                past_covariates,
                future_covariates,
                freq,
            )
        ):
            overrides: dict[str, Any] = {}
            if id_col is not None:
                overrides["id_col"] = id_col
            if time_col is not None:
                overrides["time_col"] = time_col
            if target_col is not None:
                overrides["target_col"] = target_col
            if static_features is not None:
                overrides["static_features"] = static_features
            if past_covariates is not None:
                overrides["past_covariates"] = past_covariates
            if future_covariates is not None:
                overrides["future_covariates"] = future_covariates
            if freq is not None:
                overrides["freq"] = freq
            schema = schema.with_overrides(**overrides)

        static_pd = to_pandas_df(static_df) if static_df is not None else None
        future_pd = to_pandas_df(future_df) if future_df is not None else None

        if schema.id_col not in df.columns:
            raise DataValidationError(f"Missing id column '{schema.id_col}' in input DataFrame.")
        if schema.time_col not in df.columns:
            raise DataValidationError(
                f"Missing time column '{schema.time_col}' in input DataFrame."
            )

        schema.validate_columns(
            list(df.columns),
            static_columns=list(static_pd.columns) if static_pd is not None else None,
            future_columns=list(future_pd.columns) if future_pd is not None else None,
        )

        # Normalize time column & sort chronologically per series
        df[schema.time_col] = _coerce_time_series(df[schema.time_col])
        df = df.sort_values([schema.id_col, schema.time_col], kind="mergesort").reset_index(
            drop=True
        )

        # If static features live in main df and static_df wasn't supplied, extract static_df
        if static_pd is None and schema.static_features:
            static_cols_in_main = [c for c in schema.static_features if c in df.columns]
            if static_cols_in_main:
                static_pd = (
                    df.groupby(schema.id_col, sort=False)[static_cols_in_main].first().reset_index()
                )
        elif static_pd is not None:
            if schema.id_col not in static_pd.columns:
                raise DataValidationError(f"`static_df` must include id column '{schema.id_col}'.")
            if static_pd[schema.id_col].duplicated().any():
                raise DataValidationError("`static_df` contains duplicate series IDs.")
            # Ensure static features are also present cleanly in main df for tabular workflows
            missing_in_main = [c for c in schema.static_features if c not in df.columns]
            if missing_in_main:
                df = df.merge(
                    static_pd[[schema.id_col, *missing_in_main]],
                    on=schema.id_col,
                    how="left",
                )

        if future_pd is not None:
            if schema.id_col not in future_pd.columns and schema.id_col in df.columns:
                if df[schema.id_col].nunique() == 1:
                    future_pd[schema.id_col] = df[schema.id_col].iloc[0]
                else:
                    raise DataValidationError(
                        f"`future_df` must include id column '{schema.id_col}' for panel data."
                    )
            if schema.time_col not in future_pd.columns:
                raise DataValidationError(
                    f"`future_df` must include time column '{schema.time_col}'."
                )
            future_pd[schema.time_col] = _coerce_time_series(future_pd[schema.time_col])
            future_pd = future_pd.sort_values(
                [schema.id_col, schema.time_col], kind="mergesort"
            ).reset_index(drop=True)

        if validate:
            self._validate_integrity(df, schema, future_pd)

        inferred_freq = schema.freq
        if inferred_freq is None and not df.empty:
            first_id = df[schema.id_col].iloc[0]
            first_times = df.loc[df[schema.id_col] == first_id, schema.time_col]
            inferred_freq = _infer_freq_for_series(first_times)
            if inferred_freq is not None:
                schema = schema.with_overrides(freq=inferred_freq)

        self.schema: ForecastSchema = schema
        self._data: pd.DataFrame = df
        self._static_df: pd.DataFrame | None = static_pd
        self._future_df: pd.DataFrame | None = future_pd

    @staticmethod
    def _validate_integrity(
        df: pd.DataFrame, schema: ForecastSchema, future_pd: pd.DataFrame | None
    ) -> None:
        if df.empty:
            raise DataValidationError("Input DataFrame is empty.")
        if df[schema.time_col].isna().any():
            raise DataValidationError(f"Time column '{schema.time_col}' contains null values.")
        if df[schema.id_col].isna().any():
            raise DataValidationError(f"ID column '{schema.id_col}' contains null values.")
        if df.duplicated(subset=[schema.id_col, schema.time_col]).any():
            raise DataValidationError(
                f"Duplicate ({schema.id_col}, {schema.time_col}) timestamps found in main data."
            )
        if (
            future_pd is not None
            and future_pd.duplicated(subset=[schema.id_col, schema.time_col]).any()
        ):
            raise DataValidationError(
                f"Duplicate ({schema.id_col}, {schema.time_col}) timestamps found in future_df."
            )

    @property
    def data(self) -> pd.DataFrame:
        """Return a copy of the canonical historical DataFrame."""
        return self._data.copy()

    @property
    def static_df(self) -> pd.DataFrame | None:
        """Return a copy of static features table if present."""
        return self._static_df.copy() if self._static_df is not None else None

    @property
    def future_df(self) -> pd.DataFrame | None:
        """Return a copy of future covariates table if present."""
        return self._future_df.copy() if self._future_df is not None else None

    @property
    def series_ids(self) -> list[Any]:
        """Return ordered unique series identifiers."""
        return list(self._data[self.schema.id_col].drop_duplicates().tolist())

    @property
    def n_series(self) -> int:
        """Return number of distinct series."""
        return len(self.series_ids)

    @property
    def freq(self) -> str | None:
        """Return schema frequency alias if known."""
        return self.schema.freq

    @property
    def inferred_seasonality(self) -> int:
        """Return inferred seasonal period from frequency or autocorrelation."""
        by_freq = infer_seasonality_from_freq(self.schema.freq)
        if by_freq > 1:
            return by_freq
        first_id = self.series_ids[0]
        vals = self._data.loc[
            self._data[self.schema.id_col] == first_id, self.schema.primary_target
        ].to_numpy(dtype=float)
        return _detect_dominant_seasonal_lag(vals)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return (
            f"ForecastDataset(n_series={self.n_series}, n_rows={len(self)}, "
            f"targets={self.schema.target_cols}, freq={self.schema.freq!r})"
        )

    def missing_summary(self) -> pd.DataFrame:
        """Return missing-value counts and percentages across all columns."""
        total = len(self._data)
        rows = []
        for col in self._data.columns:
            n_miss = int(self._data[col].isna().sum())
            rows.append(
                {
                    "column": col,
                    "missing_count": n_miss,
                    "missing_pct": (100.0 * n_miss / total) if total else 0.0,
                    "dtype": str(self._data[col].dtype),
                }
            )
        return pd.DataFrame(rows)

    def diagnostics(self) -> pd.DataFrame:
        """Compute per-series summary statistics, stationarity proxy, and dominant seasonality."""
        id_col = self.schema.id_col
        time_col = self.schema.time_col
        target_col = self.schema.primary_target
        records = []
        for sid, grp in self._data.groupby(id_col, sort=False):
            y = grp[target_col].to_numpy(dtype=float)
            finite_y = y[np.isfinite(y)]
            records.append(
                {
                    "unique_id": sid,
                    "n_obs": len(grp),
                    "start": grp[time_col].iloc[0],
                    "end": grp[time_col].iloc[-1],
                    "freq": _infer_freq_for_series(grp[time_col]) or self.schema.freq,
                    "missing_target": int(np.isnan(y).sum()),
                    "mean": float(np.mean(finite_y)) if len(finite_y) else np.nan,
                    "std": float(np.std(finite_y)) if len(finite_y) else np.nan,
                    "min": float(np.min(finite_y)) if len(finite_y) else np.nan,
                    "max": float(np.max(finite_y)) if len(finite_y) else np.nan,
                    "adf_pvalue_approx": _estimate_adf_like_pvalue(finite_y),
                    "stationary_approx": _estimate_adf_like_pvalue(finite_y) < 0.05,
                    "dominant_seasonal_lag": _detect_dominant_seasonal_lag(finite_y),
                }
            )
        return pd.DataFrame(records)

    def filter_series(self, ids: Sequence[Any]) -> ForecastDataset:
        """Return a new ForecastDataset containing only the specified series IDs."""
        id_set = set(ids)
        sub_df = self._data[self._data[self.schema.id_col].isin(id_set)].copy()
        if sub_df.empty:
            raise DataValidationError("No rows match the requested series IDs.")
        sub_static = (
            self._static_df[self._static_df[self.schema.id_col].isin(id_set)].copy()
            if self._static_df is not None
            else None
        )
        sub_future = (
            self._future_df[self._future_df[self.schema.id_col].isin(id_set)].copy()
            if self._future_df is not None
            else None
        )
        return ForecastDataset(
            sub_df,
            schema=self.schema,
            static_df=sub_static,
            future_df=sub_future,
            validate=False,
        )

    def with_data(
        self,
        new_data: pd.DataFrame,
        *,
        schema: ForecastSchema | None = None,
        static_df: pd.DataFrame | None = None,
        future_df: pd.DataFrame | None = None,
    ) -> ForecastDataset:
        """Return a new ForecastDataset preserving metadata/backend with updated DataFrame."""
        ds = ForecastDataset(
            new_data,
            schema=schema or self.schema,
            static_df=static_df if static_df is not None else self._static_df,
            future_df=future_df if future_df is not None else self._future_df,
            validate=False,
        )
        ds._native_backend = self._native_backend
        return ds

    def make_future_dataframe(
        self,
        h: int,
        future_df: pd.DataFrame | None = None,
        *,
        require_future_covariates: bool = True,
    ) -> pd.DataFrame:
        """Construct future `(id_col, time_col)` grid of length `h` per series."""
        if h <= 0:
            raise DataValidationError("Forecast horizon `h` must be a positive integer.")
        id_col = self.schema.id_col
        time_col = self.schema.time_col
        freq = self.schema.freq
        frames = []

        for sid, grp in self._data.groupby(id_col, sort=False):
            last_t = grp[time_col].iloc[-1]
            future_times: Any
            if pd.api.types.is_integer_dtype(grp[time_col]):
                future_times = np.arange(int(last_t) + 1, int(last_t) + h + 1, dtype=np.int64)
            else:
                step_freq = freq or _infer_freq_for_series(grp[time_col])
                if step_freq is None:
                    diffs = grp[time_col].diff().dropna()
                    delta = diffs.median() if not diffs.empty else pd.Timedelta(days=1)
                    future_times = pd.DatetimeIndex([last_t + delta * (k + 1) for k in range(h)])
                else:
                    rng = pd.date_range(start=last_t, periods=h + 1, freq=step_freq)
                    future_times = rng[1:]
            frames.append(pd.DataFrame({id_col: sid, time_col: future_times}))

        grid = pd.concat(frames, ignore_index=True)

        # Merge future covariates from argument or stored future_df
        cov_source = future_df if future_df is not None else self._future_df
        if self.schema.future_covariates and require_future_covariates:
            if cov_source is None:
                raise DataValidationError(
                    f"Schema declares `future_covariates={self.schema.future_covariates}` "
                    "but no `future_df` containing horizon values was provided."
                )
            cov_pd = to_pandas_df(cov_source).copy()
            cov_pd[time_col] = _coerce_time_series(cov_pd[time_col])
            keep_cols = [id_col, time_col, *self.schema.future_covariates]
            missing_cov = [c for c in keep_cols if c not in cov_pd.columns]
            if missing_cov:
                raise DataValidationError(f"`future_df` is missing columns: {missing_cov}")
            grid = grid.merge(cov_pd[keep_cols], on=[id_col, time_col], how="left")
            if grid[self.schema.future_covariates].isna().any().any():
                raise DataValidationError(
                    "`future_df` does not cover all required (id, ds) steps in the horizon."
                )

        if self._static_df is not None and self.schema.static_features:
            static_cols = [id_col, *self.schema.static_features]
            avail = [c for c in static_cols if c in self._static_df.columns]
            if len(avail) > 1:
                grid = grid.merge(self._static_df[avail], on=id_col, how="left")

        return grid

    def to_pandas(self) -> pd.DataFrame:
        """Return canonical pandas DataFrame."""
        return self._data.copy()

    def to_polars(self) -> Any:
        """Convert historical DataFrame to a Polars DataFrame (requires `polars`)."""
        return from_pandas_df(self._data, backend="polars")

    def to_native(self) -> Any:
        """Return historical DataFrame in the original input backend (pandas or polars)."""
        return from_pandas_df(self._data, backend=self._native_backend)

    def to_nixtla(
        self,
        *,
        target: str | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None]:
        """Export `(df, static_df, futr_df)` formatted with Nixtla column names (`unique_id`, `ds`, `y`)."""
        tgt = target or self.schema.primary_target
        df = self._data.copy()
        rename_map = {
            self.schema.id_col: "unique_id",
            self.schema.time_col: "ds",
            tgt: "y",
        }
        df = df.rename(columns=rename_map)
        static_out = (
            self._static_df.rename(columns={self.schema.id_col: "unique_id"}).copy()
            if self._static_df is not None
            else None
        )
        futr_out = (
            self._future_df.rename(
                columns={self.schema.id_col: "unique_id", self.schema.time_col: "ds"}
            ).copy()
            if self._future_df is not None
            else None
        )
        return df, static_out, futr_out

    def to_darts(self, series_id: Any | None = None) -> Any:
        """Convert one series (or a dict of series) to `darts.TimeSeries`."""
        darts = require_optional_dependency("darts", extra="darts", purpose="Darts conversion")
        id_col = self.schema.id_col
        time_col = self.schema.time_col

        def _build_one(grp: pd.DataFrame) -> Any:
            ts = darts.TimeSeries.from_dataframe(
                grp,
                time_col=time_col,
                value_cols=self.schema.target_cols,
                freq=self.schema.freq,
            )
            return ts

        if series_id is not None:
            grp = self._data[self._data[id_col] == series_id]
            if grp.empty:
                raise DataValidationError(f"Series ID '{series_id}' not found.")
            return _build_one(grp)
        if self.n_series == 1:
            return _build_one(self._data)
        return {sid: _build_one(grp) for sid, grp in self._data.groupby(id_col, sort=False)}

    @classmethod
    def from_darts(
        cls,
        target: Any,
        *,
        past_covariates: Any | None = None,
        future_covariates: Any | None = None,
        series_id: str = "series_0",
    ) -> ForecastDataset:
        """Create a ForecastDataset from a `darts.TimeSeries` (or list/dict of them)."""
        require_optional_dependency("darts", extra="darts", purpose="Darts import")

        def _ts_to_df(ts: Any) -> pd.DataFrame:
            if hasattr(ts, "to_dataframe"):
                return pd.DataFrame(ts.to_dataframe())
            return pd.DataFrame(ts.pd_dataframe())

        if isinstance(target, (list, tuple)):
            frames = []
            for idx, item in enumerate(target):
                part = _ts_to_df(item).reset_index()
                time_col_name = part.columns[0]
                part = part.rename(columns={time_col_name: "ds"})
                part["unique_id"] = f"series_{idx}"
                frames.append(part)
            merged = pd.concat(frames, ignore_index=True)
            val_cols = [c for c in merged.columns if c not in {"unique_id", "ds"}]
            t_col: str | list[str] = val_cols[0] if len(val_cols) == 1 else val_cols
            return cls(merged, id_col="unique_id", time_col="ds", target_col=t_col)

        df = _ts_to_df(target).reset_index()
        time_col_name = df.columns[0]
        df = df.rename(columns={time_col_name: "ds"})
        df["unique_id"] = series_id
        target_cols = [c for c in df.columns if c not in {"unique_id", "ds"}]
        past_cols: list[str] = []
        future_cols: list[str] = []
        futr_df: pd.DataFrame | None = None

        if past_covariates is not None:
            pc = _ts_to_df(past_covariates).reset_index()
            pc = pc.rename(columns={pc.columns[0]: "ds"})
            pc["unique_id"] = series_id
            past_cols = [c for c in pc.columns if c not in {"unique_id", "ds"}]
            df = df.merge(pc, on=["unique_id", "ds"], how="left")

        if future_covariates is not None:
            fc = _ts_to_df(future_covariates).reset_index()
            fc = fc.rename(columns={fc.columns[0]: "ds"})
            fc["unique_id"] = series_id
            future_cols = [c for c in fc.columns if c not in {"unique_id", "ds"}]
            df = df.merge(fc, on=["unique_id", "ds"], how="left")
            futr_df = fc

        return cls(
            df,
            future_df=futr_df,
            id_col="unique_id",
            time_col="ds",
            target_col=target_cols[0] if len(target_cols) == 1 else target_cols,
            past_covariates=past_cols,
            future_covariates=future_cols,
        )
