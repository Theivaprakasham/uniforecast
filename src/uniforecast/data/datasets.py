"""One-line loaders for bundled example datasets (zero external downloads or manual uploads)."""

from __future__ import annotations

from importlib import resources

import pandas as pd

from uniforecast.data.dataset import ForecastDataset
from uniforecast.data.schema import ForecastSchema


def _read_bundled_csv(filename: str) -> pd.DataFrame:
    resource = resources.files("uniforecast.data.bundled").joinpath(filename)
    with resources.as_file(resource) as path:
        return pd.read_csv(path)


def list_bundled_datasets() -> list[str]:
    """Return available bundled dataset loader names."""
    return ["retail_panel", "grid_multivariate", "feeder_peak"]


def load_retail_panel(*, include_missing: bool = True) -> ForecastDataset:
    """Load bundled daily retail panel (4 stores, static, past & future covariates).

    Parameters:
        include_missing: If True, keep the ~1% interior missingness in ``y`` for
            demonstrating ``MissingValueImputer``. If False, drop missing target rows.
    """
    df = _read_bundled_csv("retail_panel_daily.csv")
    if not include_missing:
        df = df.dropna(subset=["y"]).reset_index(drop=True)
    static_df = _read_bundled_csv("retail_static.csv")
    future_df = _read_bundled_csv("retail_future_covariates.csv")
    schema = ForecastSchema(
        id_col="unique_id",
        time_col="ds",
        target_col="y",
        static_features=["region", "store_size"],
        past_covariates=["past_signal"],
        future_covariates=["promo", "temperature"],
        freq="D",
    )
    return ForecastDataset(df, schema=schema, static_df=static_df, future_df=future_df)


def load_grid_multivariate() -> ForecastDataset:
    """Load bundled daily multivariate grid dataset (coupled ``load`` and ``price``)."""
    df = _read_bundled_csv("grid_multivariate_daily.csv")
    schema = ForecastSchema(
        id_col="unique_id",
        time_col="ds",
        target_col=["load", "price"],
        future_covariates=["temperature"],
        freq="D",
    )
    return ForecastDataset(
        df,
        schema=schema,
        future_df=df[["unique_id", "ds", "temperature"]].copy(),
    )


def load_feeder_peak() -> ForecastDataset:
    """Load bundled hourly distribution feeder dataset with diurnal peaks and heatwave surges."""
    df = _read_bundled_csv("feeder_peak_hourly.csv")
    future_df = _read_bundled_csv("feeder_future_covariates.csv")
    schema = ForecastSchema(
        id_col="unique_id",
        time_col="ds",
        target_col="y",
        future_covariates=["heat_wave"],
        freq="h",
    )
    return ForecastDataset(df, schema=schema, future_df=future_df)
