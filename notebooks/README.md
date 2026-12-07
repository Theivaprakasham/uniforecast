# `uniforecast` Interactive Notebooks & Bundled Datasets

Each notebook includes a setup cell for Google Colab and loads synthetic data from the installed package (`load_retail_panel()`, `load_grid_multivariate()`, `load_feeder_peak()`).

## Notebooks

| Notebook | Topics Covered | Bundled Loader(s) |
| :--- | :--- | :--- |
| [01_complete_walkthrough_data_strategies_and_covariates.ipynb](01_complete_walkthrough_data_strategies_and_covariates.ipynb)<br>[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Theivaprakasham/uniforecast/blob/main/notebooks/01_complete_walkthrough_data_strategies_and_covariates.ipynb) | `pandas`/`polars` ingestion (`narwhals`), diagnostics, `ChronologicalSplitter`, `RollingOriginCV`, leakage-safe preprocessing, all 5 strategies (`recursive`, `direct`, `pooled_direct`, `dirrec`, `multi_output`), **LightGBM / XGBoost / CatBoost**, **PyTorch `DLinear` & `NLinear`**, statistical baselines, and multivariate `VARForecaster` | `load_retail_panel()`, `load_grid_multivariate()` |
| [02_calibration_peak_metrics_and_publication_plots.ipynb](02_calibration_peak_metrics_and_publication_plots.ipynb)<br>[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Theivaprakasham/uniforecast/blob/main/notebooks/02_calibration_peak_metrics_and_publication_plots.ipynb) | **LightGBM quantile regression**, `SplitConformalCalibrator`, `ConformalizedQuantileRegression` (CQR), `ResidualBootstrapCalibrator`, `AdaptiveConformalCalibrator` (ACI), `QuantileMonotonicityFixer`, 24 point/probabilistic/peak metrics, custom `@register_metric`, color-blind-safe `PaletteAdapter`, and journal themes (`nature`, `ieee`) | `load_feeder_peak()` |
| [03_automl_benchmarking_ensembles_and_adapters.ipynb](03_automl_benchmarking_ensembles_and_adapters.ipynb)<br>[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Theivaprakasham/uniforecast/blob/main/notebooks/03_automl_benchmarking_ensembles_and_adapters.ipynb) | `AutoForecaster`, `GridSearchTuner`, `RandomSearchTuner`, `EnsembleForecaster` (`nnls`), multi-dataset `ForecastBenchmark` across Statistical + LightGBM + XGBoost + CatBoost + PyTorch (`DLinear`, `NLinear`, `GRU`), bootstrap 95% CIs, Diebold-Mariano tests, Pareto plots, and Foundation/DL adapters (`Chronos-2`, `TimesFM 2.5`, `Moirai 2.0`) | `load_retail_panel()`, `load_feeder_peak()` |

## Bundled Datasets

The synthetic CSV files live in [src/uniforecast/data/bundled/](../src/uniforecast/data/bundled/) so they are installed automatically with `pip install uniforecast` / `uv add uniforecast`.
