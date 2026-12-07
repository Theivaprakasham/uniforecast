# Changelog

All notable changes to `uniforecast` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-07

### Added
- Unified `ForecastSchema`, `ForecastDataset`, and `ForecastResult` supporting pandas and polars via `narwhals`.
- Univariate, multivariate, panel/global, static, past, and future covariate support.
- Leakage-safe chronological splits (`ChronologicalSplitter`, `RollingOriginCV`) and preprocessing (`PerSeriesScaler`, `Differencer`, `BoxCoxTransformer`, `Log1pTransformer`, `MissingValueImputer`, `OutlierClipper`, `CalendarFeatureExtractor`, `ForecastPipeline`).
- Five forecasting strategies: `recursive`, `direct`, `pooled_direct`, `dirrec`, and `multi_output`.
- Native statistical models (`NaiveForecaster`, `SeasonalNaiveForecaster`, `HistoricAverageForecaster`, `DriftForecaster`, `WindowAverageForecaster`, `SimpleExponentialSmoothing`, `HoltWintersForecaster`, `ThetaForecaster`, `FourierRegressionForecaster`, `VARForecaster`) and `StatsForecastAdapter`.
- Tabular ML models (`TabularForecaster`, `RidgeForecaster`, `HistGBForecaster`, `RandomForestForecaster`, lazy `LightGBMForecaster`, `XGBoostForecaster`, `CatBoostForecaster`, `MLForecastAdapter`) with native quantile forecasting.
- Deep learning and Darts adapters (`NeuralForecastAdapter`, `DartsForecasterAdapter`, lazy PyTorch `DLinearForecaster`, `PatchMLPForecaster`).
- Foundation model adapters (`ChronosForecaster` for Chronos-2/Bolt/T5, `TimesFMForecaster` for TimesFM 2.5 with covariates, `MoiraiForecaster` for Moirai 2.0/1.1, `TimeGPTForecaster`).
- Ensemble forecaster (`EnsembleForecaster`) with mean, median, inverse-error, NNLS stacking, and quantile pooling.
- Calibration suite: `SplitConformalCalibrator`, `ConformalizedQuantileRegression`, `AdaptiveConformalCalibrator`, `ResidualBootstrapCalibrator`, `QuantileMonotonicityFixer`, and `calibration_summary`.
- Comprehensive metrics suite: point, probabilistic, and peak/trough/ramp metrics, bootstrap 95% CIs, and Diebold-Mariano tests.
- AutoML (`AutoForecaster`, `GridSearchTuner`, `RandomSearchTuner`, `OptunaTuner`) and `ForecastBenchmark` with Markdown/LaTeX/CSV/JSON exports.
- Publication-grade, color-blind-safe visualization suite (`okabe_ito`, `tol_bright`, `tol_muted`, `tol_high_contrast`, `ibm_cb`, `cividis`, `viridis`, journal themes, and 8 diagnostic/benchmark charts).
