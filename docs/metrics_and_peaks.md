# Metrics & Peak Analysis

`uniforecast.metrics` includes point, probabilistic, and extreme-event/peak metrics:

- **Point**: `mae`, `mse`, `rmse`, `medae`, `max_error`, `mbe`, `r2`, `mape`, `smape`, `wmape`, `mdape`, `nrmse` (`mean`/`std`/`range`/`iqr`), `mase`, `rmsse`, `rel_mae`.
- **Probabilistic**: `pinball_loss`, `multi_quantile_loss`, `crps_quantiles`, `crps_samples`, `winkler_score`, `picp`, `ace`, `mpiw`, `energy_score`.
- **Peak, Trough & Ramp**: `peak_magnitude_error`, `peak_magnitude_abs_error`, `peak_magnitude_pct_error`, `peak_timing_error`, `peak_timing_abs_error`, `topk_peak_mae`, `topk_peak_rmse`, `topk_peak_mape`, `peak_precision`, `peak_recall`, `peak_f1`, `asymmetric_peak_loss`, `trough_magnitude_error`, `trough_timing_error`, `surge_capture_ratio`, `ramp_rate_mae`, `ramp_rate_rmse`.

Custom metrics can be registered globally using `@register_metric("my_metric", category="point")`.
