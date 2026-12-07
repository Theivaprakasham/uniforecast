# Calibration & Uncertainty Quantification

Raw model intervals frequently undercover out-of-sample. `uniforecast.calibration` provides:

- `SplitConformalCalibrator(grouping="horizon" | "global" | "series", symmetric=True | False)`
- `ConformalizedQuantileRegression(grouping="horizon")` (CQR, Romano et al. 2019)
- `AdaptiveConformalCalibrator(alpha=0.10, gamma=0.05)` (ACI, Gibbs & Candès 2021)
- `ResidualBootstrapCalibrator(n_samples=500, grouping="horizon")`
- `QuantileMonotonicityFixer` & `calibration_summary(...)`

```python
from uniforecast import ForecastPipeline, HistGBForecaster, PerSeriesScaler, RollingOriginCV, SplitConformalCalibrator

pipe = ForecastPipeline(
    transformers=[PerSeriesScaler("standard")],
    forecaster=HistGBForecaster(strategy="pooled_direct", horizon=14),
    calibrator=SplitConformalCalibrator(grouping="horizon"),
    calibration_cv=RollingOriginCV(horizon=14, n_windows=3),
)
pipe.fit(train_ds)
cal_preds = pipe.predict(h=14, future_df=test_ds.future_df, levels=(80, 95))
```
