"""Example 03: AutoForecaster, ForecastBenchmark, statistical tests, and plots."""

from __future__ import annotations

import matplotlib.pyplot as plt

from uniforecast import (
    AutoForecaster,
    ChronologicalSplitter,
    ForecastBenchmark,
    HistGBForecaster,
    HoltWintersForecaster,
    RidgeForecaster,
    ThetaForecaster,
    make_panel_dataset,
    plot_horizon_degradation,
    plot_leaderboard,
    plot_pareto_frontier,
)


def main() -> None:
    horizon = 10
    ds, _ = make_panel_dataset(n_series=2, n_steps=90, horizon=horizon, include_covariates=True)
    split = ChronologicalSplitter(test_size=horizon).split(ds)

    auto = AutoForecaster(horizon=horizon, preset="fast", metric="mae", n_windows=2, calibrate=True)
    auto.fit(split.train)
    print("=== AutoForecaster Leaderboard ===")
    print(auto.leaderboard_.to_string(index=False))
    auto_preds = auto.predict(h=horizon, future_df=split.test.future_df, levels=(80, 95))
    print("\nAutoForecaster Test Evaluation:")
    print(
        auto_preds.evaluate(split.test, train_df=split.train, seasonality=7).to_string(index=False)
    )

    bench = ForecastBenchmark(
        models=[
            ThetaForecaster(season_length=7),
            HoltWintersForecaster(season_length=7),
            RidgeForecaster(strategy="pooled_direct", horizon=horizon),
            HistGBForecaster(strategy="pooled_direct", horizon=horizon, max_iter=60),
        ],
        horizon=horizon,
        n_windows=2,
        include_baselines=True,
    )
    bench_res = bench.run({"retail_panel": ds})
    print("\n=== Benchmark Summary (Markdown) ===")
    print(bench_res.to_markdown())
    print("\n=== Pairwise Diebold-Mariano Tests ===")
    print(bench_res.pairwise_dm().to_string(index=False))

    fig1, _ = plot_leaderboard(bench_res.summary(), metric="mae", palette="okabe_ito", theme="ieee")
    fig2, _ = plot_pareto_frontier(bench_res.summary(), metric="mae", time_col="fit_time_s")
    fig3, _ = plot_horizon_degradation(
        bench_res.actuals_by_dataset["retail_panel"],
        bench_res.forecasts_by_dataset["retail_panel"],
        metric="mae",
    )
    plt.close(fig1)
    plt.close(fig2)
    plt.close(fig3)


if __name__ == "__main__":
    main()
