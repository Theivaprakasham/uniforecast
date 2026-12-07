# Interactive Notebooks & Bundled Datasets

`uniforecast` ships three fully executed, **Google Colab-ready** walkthrough notebooks under `notebooks/` with **zero manual file upload required**—all example datasets are packaged inside `uniforecast` and loaded in one line:

```python
from uniforecast import load_retail_panel, load_grid_multivariate, load_feeder_peak

retail_ds = load_retail_panel()
mv_ds = load_grid_multivariate()
feeder_ds = load_feeder_peak()
```

1. **[01 — End-to-End Walkthrough: Data, Strategies, GBDTs & PyTorch DL](https://github.com/Theivaprakasham/uniforecast/blob/main/notebooks/01_complete_walkthrough_data_strategies_and_covariates.ipynb)**
   Covers `pandas`/`polars` ingestion, diagnostics, chronological splits, leakage-safe preprocessing, all 5 multi-step strategies, `LightGBMForecaster`, `XGBoostForecaster`, `CatBoostForecaster`, PyTorch `DLinearForecaster` / `NLinearForecaster`, statistical baselines, and multivariate `VARForecaster`.

2. **[02 — Conformal Calibration, Peak Metrics & Publication Plots](https://github.com/Theivaprakasham/uniforecast/blob/main/notebooks/02_calibration_peak_metrics_and_publication_plots.ipynb)**
   Covers LightGBM quantile regression + `SplitConformalCalibrator`, `ConformalizedQuantileRegression` (CQR), `ResidualBootstrapCalibrator`, `AdaptiveConformalCalibrator` (ACI), `QuantileMonotonicityFixer`, peak/trough/ramp metrics, custom `@register_metric`, color-blind-safe `PaletteAdapter`, and journal themes.

3. **[03 — AutoML, Ensembles, Benchmarking & Foundation Adapters](https://github.com/Theivaprakasham/uniforecast/blob/main/notebooks/03_automl_benchmarking_ensembles_and_adapters.ipynb)**
   Covers `AutoForecaster`, `GridSearchTuner`, `RandomSearchTuner`, `EnsembleForecaster`, multi-dataset `ForecastBenchmark` across Statistical + GBDTs + PyTorch DL (`DLinear`, `NLinear`, `GRU`), bootstrap CIs, Diebold-Mariano tests, Pareto plots, and Foundation/DL adapters (`Chronos-2`, `TimesFM 2.5`, `Moirai 2.0`).
