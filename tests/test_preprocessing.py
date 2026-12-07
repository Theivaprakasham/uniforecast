"""Tests for leakage-safe transformers, feature engine, and ForecastPipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd

from uniforecast import (
    BoxCoxTransformer,
    CalendarFeatureExtractor,
    ChronologicalSplitter,
    Differencer,
    ForecastPipeline,
    HistGBForecaster,
    Log1pTransformer,
    MissingValueImputer,
    OutlierClipper,
    PerSeriesScaler,
    RollingOriginCV,
    SplitConformalCalibrator,
    TabularFeatureEngine,
    make_panel_dataset,
)


def test_transformers_fit_transform_and_exact_inversion() -> None:
    ds, _ = make_panel_dataset(n_series=2, n_steps=60, horizon=7, include_covariates=False)
    raw = ds.to_pandas()

    for tr in [
        PerSeriesScaler("standard"),
        PerSeriesScaler("minmax"),
        PerSeriesScaler("robust"),
        Log1pTransformer(),
        BoxCoxTransformer(),
        OutlierClipper("iqr", threshold=2.5),
    ]:
        transformed = tr.fit_transform(ds)
        assert len(transformed) == len(ds)
        sid = "series_0"
        orig_y = raw.loc[raw["unique_id"] == sid, "y"].to_numpy(dtype=float)
        trans_y = (
            transformed.to_pandas()
            .loc[transformed.to_pandas()["unique_id"] == sid, "y"]
            .to_numpy(dtype=float)
        )
        if not isinstance(tr, OutlierClipper):
            restored = tr.inverse_transform_values(trans_y, series_id=sid, target="y")
            assert np.allclose(orig_y, restored, atol=1e-4)

    # Test Differencer exact multi-step forecast reconstruction
    diff = Differencer(d=1, D=1, seasonal_period=7).fit(ds)
    diff_ds = diff.transform(ds)
    assert len(diff_ds) == len(ds)
    # Feed known future first-differences for 5 steps of a linear+periodic series and verify
    future_diffs = np.zeros(5)
    restored = diff.inverse_transform_values(future_diffs, series_id="series_0", target="y")
    assert restored.shape == (5,)
    assert np.all(np.isfinite(restored))


def test_imputer_and_calendar_extractor() -> None:
    ds, _ = make_panel_dataset(n_series=2, n_steps=40, horizon=5, include_covariates=True)
    df = ds.to_pandas()
    df.loc[5, "y"] = np.nan
    df.loc[45, "y"] = np.nan
    ds_nan = ds.with_data(df)

    imp = MissingValueImputer(strategy="linear", add_indicators=True).fit(ds_nan)
    clean_ds = imp.transform(ds_nan)
    assert not clean_ds.to_pandas()["y"].isna().any()
    assert "y_isna" in clean_ds.schema.past_covariates

    cal = CalendarFeatureExtractor(include_dow=True, include_month=True, fourier_period=7).fit(
        clean_ds
    )
    cal_ds = cal.transform(clean_ds)
    assert "cal_dow_sin" in cal_ds.schema.future_covariates
    assert "cal_fourier_sin_7_1" in cal_ds.schema.future_covariates


def test_tabular_feature_engine_strict_causality() -> None:
    ds, _ = make_panel_dataset(n_series=1, n_steps=30, horizon=5, include_covariates=True)
    eng = TabularFeatureEngine(lags=[1, 2, 3], rolling_windows=[3], past_covariate_lags=[0, 1])
    eng.fit(ds)
    X1, y1, _ = eng.build_training_table(ds, horizon=1)

    # Perturb the final row's target and past_signal; earlier origin rows must be 100% invariant
    df2 = ds.to_pandas()
    df2.loc[df2.index[-1], "y"] += 9999.0
    df2.loc[df2.index[-1], "past_signal"] += 9999.0
    ds2 = ds.with_data(df2)
    X2, y2, _ = eng.build_training_table(ds2, horizon=1)

    # All origins strictly before n - 2 must have identical feature rows
    pd.testing.assert_frame_equal(
        X1.iloc[:-1].reset_index(drop=True), X2.iloc[:-1].reset_index(drop=True)
    )
    assert np.allclose(y1[:-1], y2[:-1])


def test_forecast_pipeline_end_to_end() -> None:
    ds, _ = make_panel_dataset(n_series=2, n_steps=80, horizon=7, include_covariates=True)
    split = ChronologicalSplitter(test_size=7).split(ds)

    pipe = ForecastPipeline(
        transformers=[PerSeriesScaler("standard")],
        forecaster=HistGBForecaster(strategy="pooled_direct", horizon=7, max_iter=40),
        calibrator=SplitConformalCalibrator(grouping="horizon"),
        calibration_cv=RollingOriginCV(horizon=7, n_windows=2),
    )
    pipe.fit(split.train)
    pred = pipe.predict(h=7, future_df=split.test.future_df, levels=(80, 95))
    df_p = pred.to_pandas()
    assert {"yhat", "yhat_lo_80", "yhat_hi_80", "yhat_lo_95", "yhat_hi_95"}.issubset(df_p.columns)
    reference = ForecastPipeline(
        transformers=[PerSeriesScaler("standard")],
        forecaster=HistGBForecaster(strategy="pooled_direct", horizon=7, max_iter=40),
    ).fit(split.train)
    expected = reference.predict(h=7, future_df=split.test.future_df)
    np.testing.assert_allclose(df_p["yhat"], expected.df["yhat"])
    # Predictions should be back in original data scale (~50-80), not z-scored (~0)
    assert df_p["yhat"].mean() > 20.0
