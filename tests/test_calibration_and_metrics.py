"""Tests for calibration methods and comprehensive point/probabilistic/peak metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from uniforecast import (
    AdaptiveConformalCalibrator,
    ChronologicalSplitter,
    ConformalizedQuantileRegression,
    ForecastResult,
    HistGBForecaster,
    QuantileMonotonicityFixer,
    ResidualBootstrapCalibrator,
    RollingOriginCV,
    SplitConformalCalibrator,
    bootstrap_ci,
    calibration_summary,
    diebold_mariano_test,
    evaluate,
    list_metrics,
    make_peak_demand_dataset,
    register_metric,
)
from uniforecast.metrics import (
    asymmetric_peak_loss,
    crps_quantiles,
    crps_samples,
    energy_score,
    mae,
    mape,
    mase,
    max_error,
    mbe,
    mdape,
    medae,
    mpiw,
    mse,
    nrmse,
    peak_event_metrics,
    peak_magnitude_abs_error,
    peak_magnitude_error,
    peak_magnitude_pct_error,
    peak_timing_abs_error,
    peak_timing_error,
    picp,
    pinball_loss,
    r2,
    ramp_rate_mae,
    ramp_rate_rmse,
    rel_mae,
    rmse,
    rmsse,
    smape,
    surge_capture_ratio,
    topk_peak_mae,
    topk_peak_mape,
    topk_peak_rmse,
    trough_magnitude_error,
    trough_timing_error,
    winkler_score,
    wmape,
)


def test_conformal_cqr_aci_and_bootstrap_calibration() -> None:
    horizon = 12
    ds, _ = make_peak_demand_dataset(n_series=2, n_steps=120, horizon=horizon)
    split = ChronologicalSplitter(test_size=horizon).split(ds)
    cv = RollingOriginCV(horizon=horizon, n_windows=3)

    model = HistGBForecaster(
        strategy="pooled_direct",
        horizon=horizon,
        max_iter=40,
        quantiles=[0.05, 0.1, 0.5, 0.9, 0.95],
    )
    cv_preds = model.cross_validate(split.train, cv, quantiles=[0.05, 0.1, 0.5, 0.9, 0.95])
    act_df = pd.concat([f.test.to_pandas() for f in cv.split(split.train)], ignore_index=True)

    model.fit(split.train)
    raw_test_pred = model.predict(
        h=horizon,
        future_df=split.test.future_df,
        quantiles=[0.05, 0.1, 0.5, 0.9, 0.95],
    )

    for cal in (
        SplitConformalCalibrator(grouping="horizon", symmetric=True),
        SplitConformalCalibrator(grouping="series", symmetric=False),
        ConformalizedQuantileRegression(grouping="horizon"),
        ResidualBootstrapCalibrator(n_samples=200, grouping="horizon"),
    ):
        cal.fit(act_df, cv_preds, schema=ds.schema)
        cal_res = cal.calibrate(raw_test_pred, levels=(80, 90), quantiles=[0.1, 0.5, 0.9])
        fixed = QuantileMonotonicityFixer.fix(cal_res)
        summary = calibration_summary(split.test, fixed)
        assert not summary.empty
        df_f = fixed.to_pandas()
        assert (df_f["q_0.1"] <= df_f["q_0.5"]).all()
        assert (df_f["q_0.5"] <= df_f["q_0.9"]).all()
        assert (df_f["yhat_lo_80"] <= df_f["yhat_hi_80"]).all()

    # Adaptive Conformal Inference online update
    aci = AdaptiveConformalCalibrator(alpha=0.10, gamma=0.05).fit(
        act_df, cv_preds, schema=ds.schema
    )
    init_pred = aci.calibrate(raw_test_pred, levels=(90,))
    new_alpha = aci.update(split.test, init_pred, schema=ds.schema)
    assert 0.001 <= new_alpha <= 0.999


def test_all_point_probabilistic_and_peak_metrics() -> None:
    t = np.arange(30, dtype=float)
    yt = 50.0 + 30.0 * np.exp(-0.5 * ((t - 15.0) / 2.0) ** 2) + 1.0 * np.sin(t)
    # Shifted & slightly dampened forecast
    yp = 50.0 + 25.0 * np.exp(-0.5 * ((t - 16.0) / 2.0) ** 2) + 1.0 * np.sin(t)

    assert mae(yt, yp) > 0
    assert mse(yt, yp) > 0
    assert rmse(yt, yp) >= mae(yt, yp)
    assert medae(yt, yp) >= 0
    assert max_error(yt, yp) >= rmse(yt, yp)
    assert np.isfinite(mbe(yt, yp))
    assert r2(yt, yt) == 1.0
    assert mape(yt, yp) > 0 and smape(yt, yp) > 0 and wmape(yt, yp) > 0 and mdape(yt, yp) >= 0
    for norm in ("std", "mean", "range", "iqr"):
        assert nrmse(yt, yp, norm=norm) > 0
    assert mase(yt, yp, y_train=yt, seasonality=1) > 0
    assert rmsse(yt, yp, y_train=yt, seasonality=1) > 0
    assert rel_mae(yt, yp) > 0

    # Peak metrics
    assert peak_magnitude_error(yt, yp) < 0  # under-predicted peak
    assert peak_magnitude_abs_error(yt, yp) > 0
    assert peak_magnitude_pct_error(yt, yp) > 0
    assert peak_timing_error(yt, yp) == 1.0
    assert peak_timing_abs_error(yt, yp) == 1.0
    assert topk_peak_mae(yt, yp, k=5) > 0
    assert topk_peak_rmse(yt, yp, k=5) > 0
    assert topk_peak_mape(yt, yp, k=5) > 0
    ev_pk = peak_event_metrics(yt, yp, quantile_threshold=0.75, tolerance=2)
    assert 0.0 <= ev_pk["peak_f1"] <= 1.0
    assert asymmetric_peak_loss(yt, yp) > mae(yt, yp)
    assert np.isfinite(trough_magnitude_error(yt, yp))
    assert np.isfinite(trough_timing_error(yt, yp))
    assert 0.0 < surge_capture_ratio(yt, yp) < 1.0
    assert ramp_rate_mae(yt, yp) > 0 and ramp_rate_rmse(yt, yp) > 0

    # Probabilistic metrics
    q_dict = {0.1: yp - 4.0, 0.5: yp, 0.9: yp + 4.0}
    assert pinball_loss(yt, yp, q=0.5) > 0
    assert crps_quantiles(yt, q_dict) > 0
    rng = np.random.default_rng(0)
    samples = yp[:, None] + rng.normal(0, 2.0, size=(len(yt), 20))
    assert crps_samples(yt, samples) > 0
    assert energy_score(yt[:, None], samples[:, :, None]) > 0
    assert winkler_score(yt, yp - 4.0, yp + 4.0, alpha=0.2) > 0
    assert 0.0 <= picp(yt, yp - 4.0, yp + 4.0) <= 1.0
    assert mpiw(yp - 4.0, yp + 4.0) == 8.0

    # Bootstrap CI & Diebold-Mariano
    est, lo, hi = bootstrap_ci(np.abs(yt - yp), n_boot=200)
    assert lo <= est <= hi
    dm_stat, pval = diebold_mariano_test(yt - yp, yt - np.mean(yt), h=1)
    assert np.isfinite(dm_stat) and 0.0 <= pval <= 1.0

    # Custom metric registration & evaluate()
    @register_metric("custom_l1", category="point")
    def _custom_l1(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.mean(np.abs(a - b)))

    assert "custom_l1" in list_metrics(category="point")
    df_act = pd.DataFrame({"unique_id": "s0", "ds": np.arange(len(yt)), "y": yt})
    df_fc = ForecastResult(
        pd.DataFrame({"unique_id": "s0", "ds": np.arange(len(yt)), "target": "y", "yhat": yp}),
        model_name="M",
        horizon=len(yt),
    )
    ev_df = evaluate(df_act, df_fc, metrics=["mae", "custom_l1", "peak_f1", "topk_peak_mae"])
    assert np.isclose(ev_df["mae"].iloc[0], ev_df["custom_l1"].iloc[0])
