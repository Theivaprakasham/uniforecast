"""Example 02: Conformal calibration, peak metrics, and publication-grade plots."""

from __future__ import annotations

import matplotlib.pyplot as plt

from uniforecast import (
    ChronologicalSplitter,
    ConformalizedQuantileRegression,
    ForecastPipeline,
    HistGBForecaster,
    PerSeriesScaler,
    RollingOriginCV,
    calibration_summary,
    evaluate,
    get_palette,
    make_peak_demand_dataset,
    plot_calibration,
    plot_forecast,
    plot_peak_analysis,
)


def main() -> None:
    horizon = 24
    ds, _ = make_peak_demand_dataset(n_series=2, n_steps=168, horizon=horizon)
    split = ChronologicalSplitter(test_size=horizon).split(ds)

    pipe = ForecastPipeline(
        transformers=[PerSeriesScaler("standard")],
        forecaster=HistGBForecaster(
            strategy="pooled_direct",
            horizon=horizon,
            quantiles=[0.05, 0.1, 0.5, 0.9, 0.95],
            max_iter=80,
        ),
        calibrator=ConformalizedQuantileRegression(grouping="horizon"),
        calibration_cv=RollingOriginCV(horizon=horizon, n_windows=2),
    )
    pipe.fit(split.train)
    preds = pipe.predict(h=horizon, future_df=split.test.future_df, levels=(80, 90))

    metrics = evaluate(
        split.test,
        preds,
        metrics=[
            "mae",
            "rmse",
            "peak_magnitude_abs_error",
            "peak_timing_abs_error",
            "topk_peak_mae",
            "peak_f1",
            "surge_capture_ratio",
            "ramp_rate_mae",
            "crps",
            "winkler_score",
            "picp",
        ],
    )
    print("=== Peak & Probabilistic Metrics ===")
    print(metrics.to_string(index=False))

    print("\n=== Calibration Summary ===")
    print(calibration_summary(split.test, preds).to_string(index=False))

    custom_pal = get_palette("okabe_ito").with_overrides(actual_color="#000000")
    fig1, _ = plot_forecast(
        preds,
        history=split.train,
        actuals=split.test,
        annotate_peaks=True,
        palette=custom_pal,
        theme="nature",
    )
    fig2, _ = plot_calibration(split.test, preds, palette="tol_bright", theme="nature")
    fig3, _ = plot_peak_analysis(split.test, preds, palette="okabe_ito", theme="nature")
    plt.close(fig1)
    plt.close(fig2)
    plt.close(fig3)


if __name__ == "__main__":
    main()
