# uniforecast

Train and compare time-series forecasts in Python. Use the same chronological splits to compare a seasonal baseline with a regression model, evaluate errors during peaks, and check how often observations fall within a prediction interval.

[![CI](https://github.com/Theivaprakasham/uniforecast/actions/workflows/ci.yml/badge.svg)](https://github.com/Theivaprakasham/uniforecast/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/uniforecast)](https://pypi.org/project/uniforecast/)
[![Python versions](https://img.shields.io/pypi/pyversions/uniforecast)](https://pypi.org/project/uniforecast/)
[![License](https://img.shields.io/github/license/Theivaprakasham/uniforecast)](https://github.com/Theivaprakasham/uniforecast/blob/main/LICENSE)

## Installation

The core package requires Python 3.10 or later. To install the development version from GitHub, run

```bash
python -m pip install "git+https://github.com/Theivaprakasham/uniforecast.git"
```

For a published release, use `python -m pip install uniforecast` or `uv add uniforecast`. Optional extras include `gbdt` for LightGBM, XGBoost and CatBoost, `torch` for native neural models, `stats` for StatsForecast, and `polars` for Polars input. The [package configuration](https://github.com/Theivaprakasham/uniforecast/blob/main/pyproject.toml) lists the dependencies for each extra.

## Forecast the next 24 hours

The bundled electricity example contains hourly synthetic demand for two feeders. Hold out the final day for each feeder, then predict it by repeating the preceding day. MAE measures the average absolute error across the forecast. Peak magnitude error shows how far the predicted maximum was from the observed maximum.

```python
from uniforecast import (
    ChronologicalSplitter,
    SeasonalNaiveForecaster,
    evaluate,
    load_feeder_peak,
)

data = load_feeder_peak()
split = ChronologicalSplitter(test_size=24).split(data)

model = SeasonalNaiveForecaster(season_length=24).fit(split.train)
forecast = model.predict(h=24)
scores = evaluate(
    split.test,
    forecast,
    metrics=["mae", "peak_magnitude_abs_error"],
    by_series=True,
)
print(scores.to_string(index=False))
```

## Choosing a workflow

| Task | Where to start |
| --- | --- |
| Fit a model with historical observations, known future inputs, or static series attributes | [Quickstart](https://github.com/Theivaprakasham/uniforecast/blob/main/docs/quickstart.md) |
| Compare recursive, direct, pooled direct, direct-recursive and multi-output regression | [Forecasting strategies](https://github.com/Theivaprakasham/uniforecast/blob/main/docs/strategies_and_covariates.md) |
| Calibrate intervals and check coverage on held-out data | [Calibration](https://github.com/Theivaprakasham/uniforecast/blob/main/docs/calibration.md) |
| Measure peak size, timing, ramp errors and forecast accuracy | [Metrics](https://github.com/Theivaprakasham/uniforecast/blob/main/docs/metrics_and_peaks.md) |
| Select models and compare them across rolling forecast origins | [Model selection and benchmarking](https://github.com/Theivaprakasham/uniforecast/blob/main/docs/automl_and_benchmarking.md) |
| Plot forecasts, intervals and observed peaks | [Plotting guide](https://github.com/Theivaprakasham/uniforecast/blob/main/docs/plotting_guide.md) |

The package includes statistical baselines, scikit-learn regressors, native PyTorch models and ensembles. Optional adapters connect to StatsForecast, MLForecast, NeuralForecast, Darts, Chronos, TimesFM, Moirai and TimeGPT. Supported inputs and prediction types depend on the adapter and its backend.

The [worked notebooks](https://github.com/Theivaprakasham/uniforecast/tree/main/notebooks) use synthetic retail and electricity datasets included with the package. Shorter [Python examples](https://github.com/Theivaprakasham/uniforecast/tree/main/examples) cover model comparison, calibration and plotting.

## License

[Apache License 2.0](https://github.com/Theivaprakasham/uniforecast/blob/main/LICENSE).
