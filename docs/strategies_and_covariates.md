# Modeling Strategies & Covariates

`uniforecast` supports five multi-step forecasting strategies across tabular ML models (`TabularForecaster`, `RidgeForecaster`, `HistGBForecaster`, `RandomForestForecaster`, `LightGBMForecaster`, `XGBoostForecaster`, `CatBoostForecaster`):

1. **`recursive`**: Trains one 1-step-ahead global model and rolls forward iteratively across `h = 1 .. H`, dynamically updating target lags and rolling stats.
2. **`direct`**: Trains `H` separate horizon-specific models (`f_1 .. f_H`) without compounding rollout error.
3. **`pooled_direct`**: Stacks `(origin, horizon)` rows into a single global training matrix with `horizon_step` and `horizon_norm` features—combining cross-horizon pooling with direct single-shot vectorized inference.
4. **`dirrec`**: Direct-recursive hybrid where step `h` model receives predictions from steps `1 .. h-1`.
5. **`multi_output`**: Predicts `[y_{t+1}, ..., y_{t+H}]` jointly in a single forward pass.

## Strict Covariate Hygiene

- **`static_features`**: Time-invariant attributes per series (`region`, `store_size`).
- **`past_covariates`**: Observed only up to origin `t` (never accessed beyond `t`).
- **`future_covariates`**: Known across both history and future horizon `t + h` (validated via `future_df`).
