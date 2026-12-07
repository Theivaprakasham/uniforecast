"""Tests for AutoForecaster, tuners, ForecastBenchmark, and publication plotting."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("Agg")

from uniforecast import (
    AutoForecaster,
    ChronologicalSplitter,
    ForecastBenchmark,
    GridSearchTuner,
    HistGBForecaster,
    RandomSearchTuner,
    RidgeForecaster,
    RollingOriginCV,
    ThetaForecaster,
    get_palette,
    list_palettes,
    make_panel_dataset,
    make_peak_demand_dataset,
    plot_backtest_splits,
    plot_calibration,
    plot_forecast,
    plot_horizon_degradation,
    plot_leaderboard,
    plot_pareto_frontier,
    plot_peak_analysis,
    plot_residuals,
    plot_series_overview,
    register_palette,
    save_publication_figure,
    set_theme,
    use_theme,
)


def test_tuners_and_autoforecaster() -> None:
    horizon = 7
    ds, _ = make_panel_dataset(n_series=2, n_steps=65, horizon=horizon, include_covariates=True)
    split = ChronologicalSplitter(test_size=horizon).split(ds)
    cv = RollingOriginCV(horizon=horizon, n_windows=2)

    grid = GridSearchTuner(
        RidgeForecaster,
        {"alpha": [0.1, 1.0]},
        cv=cv,
        fixed_params={"strategy": "pooled_direct", "horizon": horizon},
    ).fit(split.train)
    assert len(grid.trials_df) == 2

    rand = RandomSearchTuner(
        RidgeForecaster,
        {"alpha": [0.1, 1.0, 10.0]},
        n_trials=2,
        cv=cv,
        fixed_params={"strategy": "pooled_direct", "horizon": horizon},
    ).fit(split.train)
    assert len(rand.trials_df) == 2

    auto = AutoForecaster(horizon=horizon, preset="fast", n_windows=2, calibrate=True)
    auto.fit(split.train)
    assert not auto.leaderboard_.empty
    assert auto.best_model_ is not None
    pred = auto.predict(h=horizon, future_df=split.test.future_df, levels=(80, 95))
    assert "yhat_lo_80" in pred.df.columns


def test_forecast_benchmark_and_exports(tmp_path: Path) -> None:
    horizon = 8
    ds, _ = make_panel_dataset(n_series=2, n_steps=70, horizon=horizon, include_covariates=True)
    bench = ForecastBenchmark(
        models=[
            ThetaForecaster(season_length=7),
            RidgeForecaster(strategy="pooled_direct", horizon=horizon),
            HistGBForecaster(strategy="pooled_direct", horizon=horizon, max_iter=30),
        ],
        horizon=horizon,
        n_windows=2,
        include_baselines=True,
    )
    res = bench.run({"panel": ds})
    summary = res.summary()
    assert not summary.empty
    assert "avg_rank" in summary.columns
    assert "mae_ci95_lo" in summary.columns

    dm = res.pairwise_dm()
    assert not dm.empty
    assert "|" in res.to_markdown()
    assert "\\begin{tabular}" in res.to_latex()
    csv_p = res.to_csv(tmp_path / "bench.csv")
    json_p = res.to_json(tmp_path / "bench.json")
    assert csv_p.exists() and json_p.exists()


def test_publication_plotting_and_palettes(tmp_path: Path) -> None:
    assert "okabe_ito" in list_palettes()
    register_palette("custom_cb", ["#000000", "#E69F00", "#56B4E9"])
    pal = get_palette("okabe_ito").with_overrides(actual_color="#000000")
    assert pal.as_cmap() is not None

    set_theme("nature")
    horizon = 12
    ds, _ = make_peak_demand_dataset(n_series=2, n_steps=100, horizon=horizon)
    split = ChronologicalSplitter(test_size=horizon).split(ds)
    cv = RollingOriginCV(horizon=horizon, n_windows=2)

    m = HistGBForecaster(strategy="pooled_direct", horizon=horizon, max_iter=35).fit(split.train)
    pred = m.predict(h=horizon, future_df=split.test.future_df, levels=(80, 95))

    with use_theme("ieee"):
        fig1, _ = plot_forecast(
            pred, history=split.train, actuals=split.test, annotate_peaks=True, palette=pal
        )
        fig2, _ = plot_backtest_splits(cv, ds)
        fig3, _ = plot_horizon_degradation(split.test, pred, metric="mae")
        fig4, _ = plot_calibration(split.test, pred)
        fig5, _ = plot_peak_analysis(split.test, pred)
        fig6, _ = plot_residuals(split.test, pred)
        fig7, _ = plot_series_overview(ds, max_series=2)

        bench_df = (
            ForecastBenchmark(
                [
                    ThetaForecaster(season_length=24),
                    RidgeForecaster(strategy="pooled_direct", horizon=horizon),
                ],
                horizon=horizon,
                n_windows=2,
            )
            .run({"peaks": ds})
            .summary()
        )
        fig8, _ = plot_leaderboard(bench_df, metric="mae")
        fig9, _ = plot_pareto_frontier(bench_df, metric="mae", time_col="fit_time_s")

        saved = save_publication_figure(
            fig1, tmp_path / "forecast_fig", formats=("png", "pdf"), dpi=150
        )
        assert len(saved) == 2
        assert all(p.exists() for p in saved)

        for fig in (fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig9):
            plt.close(fig)
