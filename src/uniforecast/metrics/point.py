"""Point forecast accuracy, bias, scale-free, and relative metrics."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np


def _to_1d(y_true: Any, y_pred: Any) -> tuple[np.ndarray, np.ndarray]:
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_pred, dtype=float).ravel()
    mask = np.isfinite(yt) & np.isfinite(yp)
    return yt[mask], yp[mask]


def mae(y_true: Any, y_pred: Any) -> float:
    """Mean Absolute Error."""
    yt, yp = _to_1d(y_true, y_pred)
    return float(np.mean(np.abs(yt - yp))) if len(yt) else float("nan")


def mse(y_true: Any, y_pred: Any) -> float:
    """Mean Squared Error."""
    yt, yp = _to_1d(y_true, y_pred)
    return float(np.mean((yt - yp) ** 2)) if len(yt) else float("nan")


def rmse(y_true: Any, y_pred: Any) -> float:
    """Root Mean Squared Error."""
    return float(np.sqrt(mse(y_true, y_pred)))


def medae(y_true: Any, y_pred: Any) -> float:
    """Median Absolute Error."""
    yt, yp = _to_1d(y_true, y_pred)
    return float(np.median(np.abs(yt - yp))) if len(yt) else float("nan")


def max_error(y_true: Any, y_pred: Any) -> float:
    """Maximum Absolute Error (L-infinity norm)."""
    yt, yp = _to_1d(y_true, y_pred)
    return float(np.max(np.abs(yt - yp))) if len(yt) else float("nan")


def mbe(y_true: Any, y_pred: Any) -> float:
    """Mean Bias Error (`mean(y_pred - y_true)`, positive = over-forecast)."""
    yt, yp = _to_1d(y_true, y_pred)
    return float(np.mean(yp - yt)) if len(yt) else float("nan")


def r2(y_true: Any, y_pred: Any) -> float:
    """Coefficient of Determination (R^2)."""
    yt, yp = _to_1d(y_true, y_pred)
    if len(yt) < 2:
        return float("nan")
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    if ss_tot <= 1e-12:
        return 0.0 if ss_res > 1e-12 else 1.0
    return 1.0 - ss_res / ss_tot


def mape(y_true: Any, y_pred: Any, *, eps: float = 1e-8) -> float:
    """Mean Absolute Percentage Error (in percentage points, 0-100+ scale)."""
    yt, yp = _to_1d(y_true, y_pred)
    if len(yt) == 0:
        return float("nan")
    denom = np.maximum(np.abs(yt), eps)
    return float(100.0 * np.mean(np.abs(yt - yp) / denom))


def smape(y_true: Any, y_pred: Any, *, eps: float = 1e-8) -> float:
    """Symmetric Mean Absolute Percentage Error (0-200 scale)."""
    yt, yp = _to_1d(y_true, y_pred)
    if len(yt) == 0:
        return float("nan")
    denom = np.maximum(np.abs(yt) + np.abs(yp), eps)
    return float(100.0 * np.mean(2.0 * np.abs(yt - yp) / denom))


def wmape(y_true: Any, y_pred: Any, *, eps: float = 1e-8) -> float:
    """Weighted Mean Absolute Percentage Error (`sum(|y - yhat|) / sum(|y|) * 100`)."""
    yt, yp = _to_1d(y_true, y_pred)
    if len(yt) == 0:
        return float("nan")
    denom = max(float(np.sum(np.abs(yt))), eps)
    return float(100.0 * np.sum(np.abs(yt - yp)) / denom)


def mdape(y_true: Any, y_pred: Any, *, eps: float = 1e-8) -> float:
    """Median Absolute Percentage Error (percentage points)."""
    yt, yp = _to_1d(y_true, y_pred)
    if len(yt) == 0:
        return float("nan")
    denom = np.maximum(np.abs(yt), eps)
    return float(100.0 * np.median(np.abs(yt - yp) / denom))


def nrmse(
    y_true: Any,
    y_pred: Any,
    *,
    norm: Literal["std", "mean", "range", "iqr"] = "std",
    eps: float = 1e-8,
) -> float:
    """Normalized RMSE using `'std'`, `'mean'`, `'range'`, or `'iqr'`."""
    yt, yp = _to_1d(y_true, y_pred)
    if len(yt) == 0:
        return float("nan")
    val_rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    if norm == "mean":
        denom = abs(float(np.mean(yt)))
    elif norm == "range":
        denom = float(np.max(yt) - np.min(yt))
    elif norm == "iqr":
        q75, q25 = np.percentile(yt, [75.0, 25.0])
        denom = float(q75 - q25)
    else:
        denom = float(np.std(yt))
    return val_rmse / max(denom, eps)


def mase(
    y_true: Any,
    y_pred: Any,
    *,
    y_train: Any | None = None,
    seasonality: int = 1,
    eps: float = 1e-8,
) -> float:
    """Mean Absolute Scaled Error (Hyndman & Koehler 2006)."""
    yt, yp = _to_1d(y_true, y_pred)
    if len(yt) == 0:
        return float("nan")
    ref = np.asarray(y_train if y_train is not None else yt, dtype=float).ravel()
    ref = ref[np.isfinite(ref)]
    m = max(1, int(seasonality))
    if len(ref) <= m:
        m = 1
    naive_diffs = np.abs(ref[m:] - ref[:-m]) if len(ref) > 1 else np.array([1.0])
    scale = max(float(np.mean(naive_diffs)), eps)
    return float(np.mean(np.abs(yt - yp)) / scale)


def rmsse(
    y_true: Any,
    y_pred: Any,
    *,
    y_train: Any | None = None,
    seasonality: int = 1,
    eps: float = 1e-8,
) -> float:
    """Root Mean Squared Scaled Error (M5 competition metric)."""
    yt, yp = _to_1d(y_true, y_pred)
    if len(yt) == 0:
        return float("nan")
    ref = np.asarray(y_train if y_train is not None else yt, dtype=float).ravel()
    ref = ref[np.isfinite(ref)]
    m = max(1, int(seasonality))
    if len(ref) <= m:
        m = 1
    naive_sq = (ref[m:] - ref[:-m]) ** 2 if len(ref) > 1 else np.array([1.0])
    scale = max(float(np.mean(naive_sq)), eps)
    return float(np.sqrt(np.mean((yt - yp) ** 2) / scale))


def rel_mae(
    y_true: Any,
    y_pred: Any,
    *,
    y_bench: Any | None = None,
    eps: float = 1e-8,
) -> float:
    """Relative MAE compared against a benchmark forecast (defaults to naive persistence)."""
    yt, yp = _to_1d(y_true, y_pred)
    if len(yt) == 0:
        return float("nan")
    if y_bench is not None:
        yb = np.asarray(y_bench, dtype=float).ravel()[: len(yt)]
    else:
        yb = np.roll(yt, 1)
        yb[0] = yt[0]
    bench_mae = max(float(np.mean(np.abs(yt - yb))), eps)
    return float(np.mean(np.abs(yt - yp)) / bench_mae)
