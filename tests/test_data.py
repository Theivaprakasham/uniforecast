"""Tests for ForecastSchema, ForecastDataset, splitters, and ForecastResult."""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl
import pytest

from uniforecast import (
    ChronologicalSplitter,
    DataValidationError,
    ForecastDataset,
    ForecastResult,
    ForecastSchema,
    RollingOriginCV,
    make_multivariate_dataset,
    make_panel_dataset,
)


def test_schema_validation_and_properties() -> None:
    schema = ForecastSchema(
        target_col=["load", "price"],
        static_features=["region"],
        past_covariates=["lagged_obs"],
        future_covariates=["temp"],
        freq="H",
    )
    assert schema.is_multivariate
    assert schema.freq == "h"
    assert schema.has_covariates
    assert schema.all_covariates == ["region", "lagged_obs", "temp"]

    with pytest.raises(DataValidationError):
        ForecastSchema(past_covariates=["x"], future_covariates=["x"])

    with pytest.raises(DataValidationError):
        ForecastSchema(target_col="y", static_features=["y"])


def test_dataset_pandas_and_polars_roundtrip() -> None:
    ds, futr_h = make_panel_dataset(n_series=2, n_steps=50, horizon=7, include_covariates=True)
    assert ds.n_series == 2
    assert len(ds) == 100
    assert futr_h is not None and len(futr_h) == 14

    diag = ds.diagnostics()
    assert len(diag) == 2
    assert set(diag["unique_id"]) == {"series_0", "series_1"}
    assert "dominant_seasonal_lag" in diag.columns

    miss = ds.missing_summary()
    assert (miss["missing_count"] == 0).all()

    pl_df = ds.to_polars()
    assert isinstance(pl_df, pl.DataFrame)
    ds_from_pl = ForecastDataset(
        pl_df,
        schema=ds.schema,
        static_df=ds.static_df,
        future_df=ds.future_df,
    )
    assert ds_from_pl.n_series == 2
    assert isinstance(ds_from_pl.to_native(), pl.DataFrame)


def test_single_series_auto_id_and_integrity_checks() -> None:
    dates = pd.date_range("2024-01-01", periods=20, freq="D")
    df = pd.DataFrame({"ds": dates, "y": np.arange(20, dtype=float)})
    ds = ForecastDataset(df)
    assert ds.series_ids == ["series_0"]

    # Duplicate timestamps must fail
    dup_df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    with pytest.raises(DataValidationError):
        ForecastDataset(dup_df)


def test_chronological_splitter_and_rolling_cv_no_leakage() -> None:
    ds, _ = make_panel_dataset(n_series=3, n_steps=80, horizon=7, include_covariates=True)
    split = ChronologicalSplitter(test_size=10, val_size=8, gap=2).split(ds)
    assert split.val is not None

    for _sid in ds.series_ids:
        tr_max = split.train.to_pandas().query("unique_id == @_sid")["ds"].max()
        val_df = split.val.to_pandas().query("unique_id == @_sid")
        te_min = split.test.to_pandas().query("unique_id == @_sid")["ds"].min()
        assert tr_max < val_df["ds"].min()
        assert val_df["ds"].max() < te_min

    cv = RollingOriginCV(horizon=7, n_windows=3, step_size=7, mode="expanding", gap=1)
    folds = list(cv.split(ds))
    assert len(folds) == 3
    for fold in folds:
        tr = fold.train.to_pandas()
        te = fold.test.to_pandas()
        for sid in ds.series_ids:
            assert (
                tr.loc[tr["unique_id"] == sid, "ds"].max()
                < te.loc[te["unique_id"] == sid, "ds"].min()
            )
    bounds = cv.get_fold_boundaries(ds)
    assert len(bounds) == 3


def test_forecast_result_operations() -> None:
    mv_ds = make_multivariate_dataset(n_series=2, n_steps=40)
    assert mv_ds.schema.is_multivariate
    futr = mv_ds.make_future_dataframe(
        5,
        future_df=pd.DataFrame(
            {
                "unique_id": ["grid_0"] * 5 + ["grid_1"] * 5,
                "ds": list(pd.date_range("2024-02-10", periods=5, freq="D")) * 2,
                "temperature": 20.0,
            }
        ),
    )
    assert len(futr) == 10

    df_res = pd.DataFrame(
        {
            "unique_id": ["series_0"] * 3,
            "ds": pd.date_range("2024-01-10", periods=3, freq="D"),
            "target": ["y"] * 3,
            "yhat": [1.0, 2.0, 3.0],
            "q_0.1": [0.5, 1.5, 2.5],
            "q_0.9": [1.5, 2.5, 3.5],
            "yhat_lo_80": [0.5, 1.5, 2.5],
            "yhat_hi_80": [1.5, 2.5, 3.5],
        }
    )
    res = ForecastResult(df=df_res, model_name="TestModel", horizon=3)
    assert res.quantile_levels == [0.1, 0.9]
    assert res.interval_levels == [80]
    assert len(res.get_quantiles()) == 3
    assert len(res.get_intervals(80)) == 3
    assert isinstance(res.to_polars(), pl.DataFrame)
