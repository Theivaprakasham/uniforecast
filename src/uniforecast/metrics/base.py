"""Metrics registry, evaluation orchestrator, bootstrap CIs, and Diebold-Mariano tests."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from scipy import stats

from uniforecast.calibration.base import _align_actuals_and_forecasts
from uniforecast.data.dataset import ForecastDataset
from uniforecast.data.result import ForecastResult
from uniforecast.data.schema import ForecastSchema
from uniforecast.exceptions import DataValidationError
from uniforecast.metrics import peak, point, probabilistic


@dataclass(frozen=True)
class MetricSpec:
    """Metadata describing a registered forecasting metric."""

    name: str
    fn: Callable[..., float]
    category: str  # "point" | "probabilistic" | "peak"
    greater_is_better: bool = False


class MetricRegistry:
    """Registry of built-in and custom forecasting metrics."""

    _metrics: ClassVar[dict[str, MetricSpec]] = {}

    @classmethod
    def register(
        cls,
        name: str,
        fn: Callable[..., float],
        *,
        category: str = "point",
        greater_is_better: bool = False,
    ) -> None:
        cls._metrics[name.lower()] = MetricSpec(
            name=name.lower(),
            fn=fn,
            category=category,
            greater_is_better=greater_is_better,
        )

    @classmethod
    def get(cls, name: str) -> MetricSpec:
        key = name.lower()
        if key not in cls._metrics:
            raise DataValidationError(
                f"Metric '{name}' is not registered. Available: {sorted(cls._metrics)}."
            )
        return cls._metrics[key]

    @classmethod
    def list_metrics(cls, *, category: str | None = None) -> list[str]:
        return sorted(
            k for k, spec in cls._metrics.items() if category is None or spec.category == category
        )


def register_metric(
    name: str,
    *,
    category: str = "point",
    greater_is_better: bool = False,
) -> Callable[[Callable[..., float]], Callable[..., float]]:
    """Decorator to register a custom metric function."""

    def _decorator(fn: Callable[..., float]) -> Callable[..., float]:
        MetricRegistry.register(name, fn, category=category, greater_is_better=greater_is_better)
        return fn

    return _decorator


def get_metric(name: str) -> MetricSpec:
    """Retrieve a registered MetricSpec."""
    return MetricRegistry.get(name)


def list_metrics(*, category: str | None = None) -> list[str]:
    """List registered metric names."""
    return MetricRegistry.list_metrics(category=category)


def _register_builtin_metrics() -> None:
    # Point metrics
    point_entries: list[tuple[str, Callable[..., float], bool]] = [
        ("mae", point.mae, False),
        ("mse", point.mse, False),
        ("rmse", point.rmse, False),
        ("medae", point.medae, False),
        ("max_error", point.max_error, False),
        ("mbe", point.mbe, False),
        ("r2", point.r2, True),
        ("mape", point.mape, False),
        ("smape", point.smape, False),
        ("wmape", point.wmape, False),
        ("mdape", point.mdape, False),
        ("nrmse", point.nrmse, False),
        ("nrmse_mean", lambda yt, yp: point.nrmse(yt, yp, norm="mean"), False),
        ("nrmse_std", lambda yt, yp: point.nrmse(yt, yp, norm="std"), False),
        ("nrmse_range", lambda yt, yp: point.nrmse(yt, yp, norm="range"), False),
        ("nrmse_iqr", lambda yt, yp: point.nrmse(yt, yp, norm="iqr"), False),
        ("mase", point.mase, False),
        ("rmsse", point.rmsse, False),
        ("rel_mae", point.rel_mae, False),
    ]
    for name, fn, higher in point_entries:
        MetricRegistry.register(name, fn, category="point", greater_is_better=higher)

    # Probabilistic metrics
    prob_entries: list[tuple[str, Callable[..., float], bool]] = [
        ("pinball_loss", probabilistic.pinball_loss, False),
        ("multi_quantile_loss", probabilistic.multi_quantile_loss, False),
        ("crps", probabilistic.crps_quantiles, False),
        ("crps_quantiles", probabilistic.crps_quantiles, False),
        ("crps_samples", probabilistic.crps_samples, False),
        ("winkler_score", probabilistic.winkler_score, False),
        ("picp", probabilistic.picp, True),
        ("ace", probabilistic.ace, False),
        ("mpiw", probabilistic.mpiw, False),
        ("energy_score", probabilistic.energy_score, False),
    ]
    for name, fn, higher in prob_entries:
        MetricRegistry.register(name, fn, category="probabilistic", greater_is_better=higher)

    # Peak & ramp metrics
    peak_entries: list[tuple[str, Callable[..., float], bool]] = [
        ("peak_magnitude_error", peak.peak_magnitude_error, False),
        ("peak_magnitude_abs_error", peak.peak_magnitude_abs_error, False),
        ("peak_magnitude_pct_error", peak.peak_magnitude_pct_error, False),
        ("peak_timing_error", peak.peak_timing_error, False),
        ("peak_timing_abs_error", peak.peak_timing_abs_error, False),
        ("topk_peak_mae", peak.topk_peak_mae, False),
        ("topk_peak_rmse", peak.topk_peak_rmse, False),
        ("topk_peak_mape", peak.topk_peak_mape, False),
        ("peak_precision", peak.peak_precision, True),
        ("peak_recall", peak.peak_recall, True),
        ("peak_f1", peak.peak_f1, True),
        ("asymmetric_peak_loss", peak.asymmetric_peak_loss, False),
        ("trough_magnitude_error", peak.trough_magnitude_error, False),
        ("trough_timing_error", peak.trough_timing_error, False),
        ("surge_capture_ratio", peak.surge_capture_ratio, True),
        ("ramp_rate_mae", peak.ramp_rate_mae, False),
        ("ramp_rate_rmse", peak.ramp_rate_rmse, False),
    ]
    for name, fn, higher in peak_entries:
        MetricRegistry.register(name, fn, category="peak", greater_is_better=higher)


_register_builtin_metrics()


def bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    *,
    stat_fn: Callable[[np.ndarray], float] = np.mean,
    n_boot: int = 500,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute point estimate and `(1 - alpha)` percentile bootstrap confidence interval."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return float("nan"), float("nan"), float("nan")
    est = float(stat_fn(arr))
    if len(arr) == 1:
        return est, est, est
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boot_stats = np.array([stat_fn(arr[row]) for row in idx], dtype=float)
    lo = float(np.quantile(boot_stats, alpha / 2.0))
    hi = float(np.quantile(boot_stats, 1.0 - alpha / 2.0))
    return est, lo, hi


def diebold_mariano_test(
    e1: Sequence[float] | np.ndarray,
    e2: Sequence[float] | np.ndarray,
    *,
    h: int = 1,
    loss: str = "squared",
) -> tuple[float, float]:
    """Harvey-Leybourne-Newbold modified Diebold-Mariano test comparing forecast errors `e1` vs `e2`.

    Returns ``(dm_statistic, two_sided_p_value)``. Negative `dm_statistic` indicates model 1 has
    lower loss than model 2.
    """
    err1 = np.asarray(e1, dtype=float).ravel()
    err2 = np.asarray(e2, dtype=float).ravel()
    n = min(len(err1), len(err2))
    err1, err2 = err1[:n], err2[:n]
    if n < 3:
        return 0.0, 1.0

    if loss == "squared":
        d = err1**2 - err2**2
    elif loss == "absolute":
        d = np.abs(err1) - np.abs(err2)
    else:
        raise DataValidationError("`loss` must be 'squared' or 'absolute'.")

    d_mean = float(np.mean(d))
    centered = d - d_mean
    gamma0 = float(np.dot(centered, centered) / n)
    var_d = gamma0
    max_lag = min(max(0, h - 1), n - 1)
    for k in range(1, max_lag + 1):
        gamma_k = float(np.dot(centered[k:], centered[:-k]) / n)
        var_d += 2.0 * (1.0 - k / (max_lag + 1.0)) * gamma_k

    var_mean = max(var_d / n, 1e-18)
    dm_stat = d_mean / float(np.sqrt(var_mean))
    # Harvey-Leybourne-Newbold finite-sample correction
    h_eff = max(1, h)
    corr = float(np.sqrt((n + 1 - 2 * h_eff + h_eff * (h_eff - 1) / n) / n))
    dm_hln = dm_stat * corr
    p_val = float(2.0 * stats.t.sf(abs(dm_hln), df=max(n - 1, 1)))
    return float(dm_hln), p_val


def _compute_single_metric(
    spec: MetricSpec,
    group: pd.DataFrame,
    *,
    train_lookup: dict[tuple[Any, str], np.ndarray],
    seasonality: int,
    peak_kwargs: dict[str, Any],
) -> float:
    yt = group["y_true"].to_numpy(dtype=float)
    yp = group["yhat"].to_numpy(dtype=float)

    if spec.name in {"mase", "rmsse"}:
        # Pool or average across series in group
        vals = []
        for (sid, tgt), sub in group.groupby(["unique_id", "target"], sort=False):
            y_tr = train_lookup.get((sid, str(tgt)))
            vals.append(
                spec.fn(
                    sub["y_true"].to_numpy(dtype=float),
                    sub["yhat"].to_numpy(dtype=float),
                    y_train=y_tr,
                    seasonality=seasonality,
                )
            )
        return float(np.mean(vals)) if vals else float("nan")

    if spec.category == "peak":
        # Peak timing/magnitude metrics are computed per (unique_id, target, cutoff) and averaged
        sub_keys = ["unique_id", "target"]
        if "cutoff" in group.columns and not group["cutoff"].isna().all():
            sub_keys.append("cutoff")
        vals = []
        for _, sub in group.groupby(sub_keys, sort=False):
            sub_sorted = sub.sort_values("ds", kind="mergesort")
            s_yt = sub_sorted["y_true"].to_numpy(dtype=float)
            s_yp = sub_sorted["yhat"].to_numpy(dtype=float)
            if spec.name in {
                "topk_peak_mae",
                "topk_peak_rmse",
                "topk_peak_mape",
                "peak_precision",
                "peak_recall",
                "peak_f1",
            }:
                sig_params = inspect.signature(spec.fn).parameters
                has_var_kw = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
                )
                filtered_kw = (
                    peak_kwargs
                    if has_var_kw
                    else {k: v for k, v in peak_kwargs.items() if k in sig_params}
                )
                vals.append(spec.fn(s_yt, s_yp, **filtered_kw))
            else:
                vals.append(spec.fn(s_yt, s_yp))
        return float(np.mean(vals)) if vals else float("nan")

    if spec.category == "probabilistic":
        q_cols = [c for c in group.columns if c.startswith("q_")]
        q_dict = {float(c.split("_", 1)[1]): group[c].to_numpy(dtype=float) for c in q_cols}
        if spec.name in {"crps", "crps_quantiles", "multi_quantile_loss"}:
            return spec.fn(yt, q_dict) if q_dict else float("nan")
        if spec.name == "pinball_loss":
            return probabilistic.multi_quantile_loss(yt, q_dict) if q_dict else float("nan")

        # Interval metrics: pick highest interval level available (e.g. 95 or 90 or 80)
        lo_cols = sorted([c for c in group.columns if c.startswith("yhat_lo_")])
        if lo_cols:
            lvl_str = lo_cols[-1].split("yhat_lo_", 1)[1]
            hi_col = f"yhat_hi_{lvl_str}"
            if hi_col in group.columns:
                lo = group[lo_cols[-1]].to_numpy(dtype=float)
                hi = group[hi_col].to_numpy(dtype=float)
                lvl_val = float(lvl_str)
                alpha = 1.0 - lvl_val / 100.0
                if spec.name == "winkler_score":
                    return probabilistic.winkler_score(yt, lo, hi, alpha=alpha)
                if spec.name == "picp":
                    return probabilistic.picp(yt, lo, hi)
                if spec.name == "ace":
                    return probabilistic.ace(yt, lo, hi, nominal_coverage=lvl_val / 100.0)
                if spec.name == "mpiw":
                    return probabilistic.mpiw(lo, hi)
        return float("nan")

    return spec.fn(yt, yp)


def evaluate(
    actuals: pd.DataFrame | ForecastDataset,
    forecasts: ForecastResult | pd.DataFrame,
    *,
    metrics: Sequence[str] | None = None,
    train_df: pd.DataFrame | ForecastDataset | None = None,
    seasonality: int = 1,
    by_series: bool = False,
    by_horizon: bool = False,
    schema: ForecastSchema | None = None,
    peak_kwargs: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Evaluate one or more models across point, probabilistic, and peak metrics."""
    if isinstance(actuals, ForecastDataset) and schema is None:
        schema = actuals.schema

    merged = _align_actuals_and_forecasts(actuals, forecasts, schema=schema)

    default_metrics = [
        "mae",
        "rmse",
        "smape",
        "mase",
        "peak_magnitude_abs_error",
        "peak_timing_abs_error",
    ]
    if any(c.startswith("q_") for c in merged.columns):
        default_metrics.append("crps")
    if any(c.startswith("yhat_lo_") for c in merged.columns):
        default_metrics.extend(["winkler_score", "picp"])

    metric_names = list(metrics) if metrics is not None else default_metrics
    specs = [MetricRegistry.get(m) for m in metric_names]

    # Build training lookup for MASE / RMSSE
    train_lookup: dict[tuple[Any, str], np.ndarray] = {}
    if train_df is not None:
        if isinstance(train_df, ForecastDataset):
            t_df = train_df.to_pandas()
            t_schema = train_df.schema
            for sid, grp in t_df.groupby(t_schema.id_col, sort=False):
                for tgt in t_schema.target_cols:
                    train_lookup[(sid, tgt)] = grp[tgt].to_numpy(dtype=float)
        else:
            id_c = "unique_id" if "unique_id" in train_df.columns else train_df.columns[0]
            t_c = "ds" if "ds" in train_df.columns else train_df.columns[1]
            val_cols = [c for c in train_df.columns if c not in {id_c, t_c}]
            for sid, grp in train_df.groupby(id_c, sort=False):
                for tgt in val_cols:
                    train_lookup[(sid, tgt)] = grp[tgt].to_numpy(dtype=float)

    group_cols = ["model", "target"]
    if by_series:
        group_cols.append("unique_id")
    if by_horizon:
        group_cols.append("horizon_step")

    pk_args = dict(peak_kwargs) if peak_kwargs else {}
    rows = []
    for keys, grp in merged.groupby(group_cols, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        rec: dict[str, Any] = dict(zip(group_cols, keys, strict=False))
        for spec in specs:
            rec[spec.name] = _compute_single_metric(
                spec,
                grp,
                train_lookup=train_lookup,
                seasonality=seasonality,
                peak_kwargs=pk_args,
            )
        rows.append(rec)

    return pd.DataFrame(rows)
