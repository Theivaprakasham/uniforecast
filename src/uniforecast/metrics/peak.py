"""Peak, trough, surge, and ramp-rate metrics for extreme-event and demand forecasting."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import find_peaks


def _clean_pair(y_true: Any, y_pred: Any) -> tuple[np.ndarray, np.ndarray]:
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_pred, dtype=float).ravel()
    mask = np.isfinite(yt) & np.isfinite(yp)
    return yt[mask], yp[mask]


def peak_magnitude_error(y_true: Any, y_pred: Any) -> float:
    """Signed error between predicted peak value and actual peak value (`max(y_pred) - max(y_true)`)."""
    yt, yp = _clean_pair(y_true, y_pred)
    if len(yt) == 0:
        return float("nan")
    return float(np.max(yp) - np.max(yt))


def peak_magnitude_abs_error(y_true: Any, y_pred: Any) -> float:
    """Absolute error between predicted maximum and actual maximum."""
    val = peak_magnitude_error(y_true, y_pred)
    return float(abs(val)) if np.isfinite(val) else float("nan")


def peak_magnitude_pct_error(y_true: Any, y_pred: Any, *, eps: float = 1e-8) -> float:
    """Percentage error of the predicted peak magnitude (`|max(yp) - max(yt)| / |max(yt)| * 100`)."""
    yt, yp = _clean_pair(y_true, y_pred)
    if len(yt) == 0:
        return float("nan")
    true_peak = float(np.max(yt))
    pred_peak = float(np.max(yp))
    return float(100.0 * abs(pred_peak - true_peak) / max(abs(true_peak), eps))


def peak_timing_error(y_true: Any, y_pred: Any) -> float:
    """Signed step offset between predicted and actual peak index (`argmax(y_pred) - argmax(y_true)`)."""
    yt, yp = _clean_pair(y_true, y_pred)
    if len(yt) == 0:
        return float("nan")
    return float(int(np.argmax(yp)) - int(np.argmax(yt)))


def peak_timing_abs_error(y_true: Any, y_pred: Any) -> float:
    """Absolute step offset between predicted and actual peak timestamp index."""
    val = peak_timing_error(y_true, y_pred)
    return float(abs(val)) if np.isfinite(val) else float("nan")


def _topk_indices(yt: np.ndarray, k: int | None = None, quantile: float = 0.85) -> np.ndarray:
    n = len(yt)
    if n == 0:
        return np.array([], dtype=int)
    if k is not None:
        k_eff = min(max(1, int(k)), n)
        return np.argsort(yt)[-k_eff:]
    thresh = float(np.quantile(yt, quantile))
    idx = np.where(yt >= thresh)[0]
    return idx if len(idx) > 0 else np.array([int(np.argmax(yt))], dtype=int)


def topk_peak_mae(
    y_true: Any,
    y_pred: Any,
    *,
    k: int | None = None,
    quantile: float = 0.85,
) -> float:
    """MAE computed exclusively on the top-K (or top-quantile) peak observations."""
    yt, yp = _clean_pair(y_true, y_pred)
    if len(yt) == 0:
        return float("nan")
    idx = _topk_indices(yt, k=k, quantile=quantile)
    return float(np.mean(np.abs(yt[idx] - yp[idx])))


def topk_peak_rmse(
    y_true: Any,
    y_pred: Any,
    *,
    k: int | None = None,
    quantile: float = 0.85,
) -> float:
    """RMSE computed exclusively on the top-K (or top-quantile) peak observations."""
    yt, yp = _clean_pair(y_true, y_pred)
    if len(yt) == 0:
        return float("nan")
    idx = _topk_indices(yt, k=k, quantile=quantile)
    return float(np.sqrt(np.mean((yt[idx] - yp[idx]) ** 2)))


def topk_peak_mape(
    y_true: Any,
    y_pred: Any,
    *,
    k: int | None = None,
    quantile: float = 0.85,
    eps: float = 1e-8,
) -> float:
    """MAPE (percentage points) evaluated on the top-K (or top-quantile) peak observations."""
    yt, yp = _clean_pair(y_true, y_pred)
    if len(yt) == 0:
        return float("nan")
    idx = _topk_indices(yt, k=k, quantile=quantile)
    denom = np.maximum(np.abs(yt[idx]), eps)
    return float(100.0 * np.mean(np.abs(yt[idx] - yp[idx]) / denom))


def peak_event_metrics(
    y_true: Any,
    y_pred: Any,
    *,
    quantile_threshold: float = 0.80,
    distance: int = 1,
    tolerance: int = 1,
) -> dict[str, float]:
    """Detect local peak events via `scipy.signal.find_peaks` and compute Precision, Recall, and F1.

    A predicted peak matches an actual peak if it falls within `±tolerance` time steps
    (greedy 1-to-1 matching).
    """
    yt, yp = _clean_pair(y_true, y_pred)
    if len(yt) < 3:
        return {"peak_precision": 1.0, "peak_recall": 1.0, "peak_f1": 1.0}

    height_thresh = float(np.quantile(yt, quantile_threshold))
    true_peaks, _ = find_peaks(yt, height=height_thresh, distance=max(1, distance))
    pred_peaks, _ = find_peaks(yp, height=height_thresh, distance=max(1, distance))

    # Include boundary argmax if find_peaks found none (e.g. peak on series edge)
    if len(true_peaks) == 0:
        true_peaks = np.array([int(np.argmax(yt))], dtype=int)
    if len(pred_peaks) == 0 and float(np.max(yp)) >= height_thresh:
        pred_peaks = np.array([int(np.argmax(yp))], dtype=int)

    matched_pred: set[int] = set()
    tp = 0
    for tp_idx in true_peaks:
        best_p = None
        best_dist = tolerance + 1
        for p_idx in pred_peaks:
            if int(p_idx) in matched_pred:
                continue
            d = abs(int(p_idx) - int(tp_idx))
            if d <= tolerance and d < best_dist:
                best_dist = d
                best_p = int(p_idx)
        if best_p is not None:
            matched_pred.add(best_p)
            tp += 1

    precision = tp / len(pred_peaks) if len(pred_peaks) > 0 else 0.0
    recall = tp / len(true_peaks) if len(true_peaks) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "peak_precision": float(precision),
        "peak_recall": float(recall),
        "peak_f1": float(f1),
    }


def peak_precision(y_true: Any, y_pred: Any, **kwargs: Any) -> float:
    """Precision of detected peak events within timing tolerance."""
    return peak_event_metrics(y_true, y_pred, **kwargs)["peak_precision"]


def peak_recall(y_true: Any, y_pred: Any, **kwargs: Any) -> float:
    """Recall of detected peak events within timing tolerance."""
    return peak_event_metrics(y_true, y_pred, **kwargs)["peak_recall"]


def peak_f1(y_true: Any, y_pred: Any, **kwargs: Any) -> float:
    """F1 score of detected peak events within timing tolerance."""
    return peak_event_metrics(y_true, y_pred, **kwargs)["peak_f1"]


def asymmetric_peak_loss(
    y_true: Any,
    y_pred: Any,
    *,
    peak_quantile: float = 0.85,
    peak_weight: float = 3.0,
    under_weight: float = 2.0,
) -> float:
    """Weighted loss penalizing under-prediction during peak regimes more heavily."""
    yt, yp = _clean_pair(y_true, y_pred)
    if len(yt) == 0:
        return float("nan")
    thresh = float(np.quantile(yt, peak_quantile))
    is_peak = yt >= thresh
    err = np.abs(yt - yp)
    weights = np.ones_like(err)
    weights = np.where(is_peak, peak_weight, weights)
    weights = np.where(is_peak & (yp < yt), peak_weight * under_weight, weights)
    return float(np.mean(weights * err))


def trough_magnitude_error(y_true: Any, y_pred: Any) -> float:
    """Signed error between predicted minimum and actual minimum (`min(yp) - min(yt)`)."""
    yt, yp = _clean_pair(y_true, y_pred)
    if len(yt) == 0:
        return float("nan")
    return float(np.min(yp) - np.min(yt))


def trough_timing_error(y_true: Any, y_pred: Any) -> float:
    """Signed step offset between predicted trough and actual trough (`argmin(yp) - argmin(yt)`)."""
    yt, yp = _clean_pair(y_true, y_pred)
    if len(yt) == 0:
        return float("nan")
    return float(int(np.argmin(yp)) - int(np.argmin(yt)))


def surge_capture_ratio(
    y_true: Any,
    y_pred: Any,
    *,
    baseline_quantile: float = 0.50,
    eps: float = 1e-8,
) -> float:
    """Ratio of predicted peak excursion above median baseline to actual excursion (`1.0 = exact`)."""
    yt, yp = _clean_pair(y_true, y_pred)
    if len(yt) == 0:
        return float("nan")
    baseline = float(np.quantile(yt, baseline_quantile))
    actual_surge = max(float(np.max(yt)) - baseline, eps)
    pred_surge = float(np.max(yp)) - baseline
    return float(pred_surge / actual_surge)


def ramp_rate_mae(y_true: Any, y_pred: Any) -> float:
    """MAE of first-order temporal ramps (`diff(y_t)`)."""
    yt, yp = _clean_pair(y_true, y_pred)
    if len(yt) < 2:
        return float("nan")
    return float(np.mean(np.abs(np.diff(yt) - np.diff(yp))))


def ramp_rate_rmse(y_true: Any, y_pred: Any) -> float:
    """RMSE of first-order temporal ramps (`diff(y_t)`)."""
    yt, yp = _clean_pair(y_true, y_pred)
    if len(yt) < 2:
        return float("nan")
    return float(np.sqrt(np.mean((np.diff(yt) - np.diff(yp)) ** 2)))
