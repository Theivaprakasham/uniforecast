# AutoML & Benchmarking

## AutoForecaster

```python
from uniforecast import AutoForecaster

auto = AutoForecaster(horizon=14, preset="medium", metric="mae", calibrate=True)
auto.fit(train_ds)
print(auto.leaderboard_)
```

## ForecastBenchmark

Run identical chronological CV splits across statistical, ML, DL, and foundation models, with automatic baselines, runtime/memory tracking, 95% bootstrap CIs, Diebold-Mariano p-values, and Markdown/LaTeX/CSV/JSON exports:

```python
from uniforecast import ForecastBenchmark, HistGBForecaster, HoltWintersForecaster, RidgeForecaster, ThetaForecaster

bench = ForecastBenchmark(
    models=[
        ThetaForecaster(season_length=7),
        HoltWintersForecaster(season_length=7),
        RidgeForecaster(strategy="pooled_direct", horizon=14),
        HistGBForecaster(strategy="pooled_direct", horizon=14),
    ],
    horizon=14,
    n_windows=3,
)
result = bench.run({"panel": dataset})
print(result.to_markdown())
print(result.to_latex())
```
