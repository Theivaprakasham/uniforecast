# Fit a model with known future inputs

This example uses hourly synthetic electricity demand for two feeders. The `heat_wave` column is a known scenario input for the forecast period. For real data, pass only values available when issuing the forecast.

```python
from uniforecast import ChronologicalSplitter, RidgeForecaster, evaluate, load_feeder_peak

data = load_feeder_peak()
split = ChronologicalSplitter(test_size=24).split(data)
model = RidgeForecaster(strategy="pooled_direct", horizon=24).fit(split.train)
forecast = model.predict(h=24, future_df=split.test.future_df)
print(evaluate(split.test, forecast, metrics=["mae"], by_series=True))
```

To use your own data, construct a `ForecastSchema` with the series identifier, timestamp, target and covariate column names. Pass the observations and schema to `ForecastDataset`. Supply series attributes through `static_df` and known future values through `future_df`.
