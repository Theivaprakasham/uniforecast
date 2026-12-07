"""Probabilistic, quantile, and prediction-interval evaluation metrics."""

from __future__ import annotations

from typing import Any

import numpy as np


def pinball_loss(y_true: Any, y_pred_quantile: Any, *, q: float) -> float:
    """Pinball (quantile) loss for probability level `q` in (0, 1)."""
    yt = np.asarray(y_true, dtype=float).ravel()
    yq = np.asarray(y_pred_quantile, dtype=float).ravel()
    diff = yt - yq
    return float(np.mean(np.maximum(q * diff, (q - 1.0) * diff)))


def multi_quantile_loss(
    y_true: Any,
    q_preds: dict[float, Any],
) -> float:
    """Mean pinball loss averaged across multiple quantile levels."""
    if not q_preds:
        return float("nan")
    losses = [pinball_loss(y_true, preds, q=float(q)) for q, preds in q_preds.items()]
    return float(np.mean(losses))


def crps_quantiles(
    y_true: Any,
    q_preds: dict[float, Any],
) -> float:
    """Approximate Continuous Ranked Probability Score (CRPS) from quantile predictions.

    Uses `CRPS ≈ 2 * mean_q PinballLoss(y, q_hat, q)` integrated across sorted quantiles.
    """
    if not q_preds:
        return float("nan")
    qs = sorted(float(q) for q in q_preds)
    losses = np.array([pinball_loss(y_true, q_preds[q], q=q) for q in qs], dtype=float)
    if len(qs) == 1:
        return float(2.0 * losses[0])
    # Trapezoidal integration over quantile levels (multiplied by 2)
    area = float(
        np.trapezoid(losses, qs) if hasattr(np, "trapezoid") else np.interp(0.0, qs, losses) * 0.0
    )
    if not hasattr(np, "trapezoid"):
        # Manual trapezoidal integration fallback for NumPy < 2.0
        area = float(np.sum(0.5 * (losses[:-1] + losses[1:]) * np.diff(qs)))
    span = max(qs[-1] - qs[0], 1e-8)
    return float(2.0 * area / span)


def crps_samples(y_true: Any, samples: Any) -> float:
    """Empirical CRPS from ensemble/Monte-Carlo sample paths `(n_obs, n_samples)`."""
    yt = np.asarray(y_true, dtype=float).ravel()
    S = np.asarray(samples, dtype=float)
    if S.ndim == 1:
        S = S[:, None]
    term1 = np.mean(np.abs(S - yt[:, None]), axis=1)
    # Pairwise |X - X'| / (2 M^2)
    S_sorted = np.sort(S, axis=1)
    m = S.shape[1]
    if m < 2:
        return float(np.mean(term1))
    idx = np.arange(m, dtype=float)
    weights = (2.0 * idx - m + 1.0) / (m * m)
    term2 = np.sum(S_sorted * weights[None, :], axis=1)
    return float(np.mean(term1 - term2))


def winkler_score(
    y_true: Any,
    y_lo: Any,
    y_hi: Any,
    *,
    alpha: float = 0.10,
) -> float:
    """Winkler interval score rewarding narrow intervals and penalizing miscoverage."""
    yt = np.asarray(y_true, dtype=float).ravel()
    lo = np.asarray(y_lo, dtype=float).ravel()
    hi = np.asarray(y_hi, dtype=float).ravel()
    width = hi - lo
    penalty = (2.0 / max(alpha, 1e-8)) * (np.maximum(lo - yt, 0.0) + np.maximum(yt - hi, 0.0))
    return float(np.mean(width + penalty))


def picp(y_true: Any, y_lo: Any, y_hi: Any) -> float:
    """Prediction Interval Coverage Probability (empirical coverage in [0, 1])."""
    yt = np.asarray(y_true, dtype=float).ravel()
    lo = np.asarray(y_lo, dtype=float).ravel()
    hi = np.asarray(y_hi, dtype=float).ravel()
    return float(np.mean((yt >= lo) & (yt <= hi)))


def ace(y_true: Any, y_lo: Any, y_hi: Any, *, nominal_coverage: float = 0.90) -> float:
    """Average Coverage Error (`PICP - nominal_coverage`)."""
    return picp(y_true, y_lo, y_hi) - float(nominal_coverage)


def mpiw(y_lo: Any, y_hi: Any) -> float:
    """Mean Prediction Interval Width (sharpness)."""
    lo = np.asarray(y_lo, dtype=float).ravel()
    hi = np.asarray(y_hi, dtype=float).ravel()
    return float(np.mean(hi - lo))


def energy_score(y_true: Any, samples: Any) -> float:
    """Multivariate Energy Score generalizing CRPS to vector targets.

    ``y_true`` has shape ``(n_obs, d)`` and ``samples`` has shape ``(n_obs, n_samples, d)``.
    """
    yt = np.asarray(y_true, dtype=float)
    S = np.asarray(samples, dtype=float)
    if yt.ndim == 1:
        yt = yt[:, None]
    if S.ndim == 2:
        S = S[:, :, None]
    term1 = np.mean(np.linalg.norm(S - yt[:, None, :], axis=-1), axis=1)
    m = S.shape[1]
    if m < 2:
        return float(np.mean(term1))
    diffs = S[:, :, None, :] - S[:, None, :, :]
    term2 = 0.5 * np.mean(np.linalg.norm(diffs, axis=-1), axis=(1, 2))
    return float(np.mean(term1 - term2))
