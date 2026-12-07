"""Example 01: Multi-step strategies, multivariate targets, and covariate hygiene."""

from __future__ import annotations

from uniforecast import (
    ChronologicalSplitter,
    ForecastResult,
    HistGBForecaster,
    RidgeForecaster,
    VARForecaster,
    evaluate,
    make_multivariate_dataset,
    make_panel_dataset,
)


def main() -> None:
    horizon = 14
    panel_ds, _ = make_panel_dataset(
        n_series=3, n_steps=110, horizon=horizon, include_covariates=True
    )
    split = ChronologicalSplitter(test_size=horizon).split(panel_ds)

    strategies = ["recursive", "direct", "pooled_direct", "dirrec", "multi_output"]
    results = []
    for strat in strategies:
        model = RidgeForecaster(strategy=strat, horizon=horizon)  # type: ignore[arg-type]
        model.fit(split.train)
        pred = model.predict(h=horizon, future_df=split.test.future_df)
        results.append(pred)

    combined = ForecastResult.concat(results)
    metrics = evaluate(
        split.test,
        combined,
        metrics=["mae", "rmse", "smape", "mase", "peak_magnitude_abs_error"],
        train_df=split.train,
        seasonality=7,
    )
    print("=== Panel Strategy Comparison (with static, past, future covariates) ===")
    print(metrics.to_string(index=False))

    # Multivariate example (coupled load + price)
    mv_ds = make_multivariate_dataset(n_series=2, n_steps=100)
    mv_split = ChronologicalSplitter(test_size=10).split(mv_ds)
    var_model = VARForecaster(maxlags=4).fit(mv_split.train)
    hg_mv = HistGBForecaster(strategy="pooled_direct", horizon=10, max_iter=60).fit(mv_split.train)
    mv_res = ForecastResult.concat(
        [
            var_model.predict(h=10, future_df=mv_split.test.future_df),
            hg_mv.predict(h=10, future_df=mv_split.test.future_df),
        ]
    )
    mv_metrics = evaluate(mv_split.test, mv_res, metrics=["mae", "rmse"])
    print("\n=== Multivariate Comparison (load & price) ===")
    print(mv_metrics.to_string(index=False))


if __name__ == "__main__":
    main()
