"""Deterministic synthetic time-series generators for testing, demos, and benchmarks."""

from __future__ import annotations

import numpy as np
import pandas as pd

from uniforecast.data.dataset import ForecastDataset
from uniforecast.data.schema import ForecastSchema


def make_panel_dataset(
    *,
    n_series: int = 4,
    n_steps: int = 120,
    horizon: int = 14,
    freq: str = "D",
    start: str = "2024-01-01",
    include_covariates: bool = True,
    seed: int = 42,
) -> tuple[ForecastDataset, pd.DataFrame | None]:
    """Generate a synthetic panel dataset with trend, seasonality, and optional covariates.

    Returns ``(dataset, future_horizon_df)`` where ``future_horizon_df`` includes known future
    covariates covering ``horizon`` steps beyond the historical end (or ``None`` if no covariates).
    """
    rng = np.random.default_rng(seed)
    total_steps = n_steps + horizon
    dates = pd.date_range(start=start, periods=total_steps, freq=freq)

    frames = []
    static_rows = []
    categories = ["north", "south", "east", "west"]

    for i in range(n_series):
        sid = f"series_{i}"
        t = np.arange(total_steps, dtype=float)
        base_level = 50.0 + 15.0 * i
        slope = 0.08 + 0.03 * i
        period = 7.0 if freq == "D" else 12.0
        seasonal = (8.0 + 2.0 * i) * np.sin(2.0 * np.pi * t / period)

        promo = (rng.random(total_steps) > 0.85).astype(float)
        temp = 20.0 + 8.0 * np.sin(2.0 * np.pi * t / 30.0) + rng.normal(0.0, 1.5, total_steps)
        lagged_obs = np.cos(2.0 * np.pi * t / 14.0) + rng.normal(0.0, 0.3, total_steps)
        noise = rng.normal(0.0, 1.5, total_steps)

        y = (
            base_level
            + slope * t
            + seasonal
            + (6.0 * promo + 0.4 * temp if include_covariates else 0.0)
            + noise
        )
        region = categories[i % len(categories)]
        store_size = float(100 + 25 * i)

        frame = pd.DataFrame(
            {
                "unique_id": sid,
                "ds": dates,
                "y": y,
            }
        )
        if include_covariates:
            frame["promo"] = promo
            frame["temperature"] = temp
            frame["past_signal"] = lagged_obs
            frame["region"] = region
            frame["store_size"] = store_size

        frames.append(frame)
        static_rows.append({"unique_id": sid, "region": region, "store_size": store_size})

    full_df = pd.concat(frames, ignore_index=True)
    hist_df = full_df.groupby("unique_id", sort=False).head(n_steps).reset_index(drop=True)

    if include_covariates:
        future_all = full_df[["unique_id", "ds", "promo", "temperature"]].copy()
        future_horizon = (
            full_df.groupby("unique_id", sort=False)
            .tail(horizon)[["unique_id", "ds", "promo", "temperature"]]
            .reset_index(drop=True)
        )
        static_df = pd.DataFrame(static_rows)
        schema = ForecastSchema(
            id_col="unique_id",
            time_col="ds",
            target_col="y",
            static_features=["region", "store_size"],
            past_covariates=["past_signal"],
            future_covariates=["promo", "temperature"],
            freq=freq,
        )
        ds = ForecastDataset(hist_df, schema=schema, static_df=static_df, future_df=future_all)
        return ds, future_horizon

    schema = ForecastSchema(id_col="unique_id", time_col="ds", target_col="y", freq=freq)
    return ForecastDataset(hist_df, schema=schema), None


def make_multivariate_dataset(
    *,
    n_series: int = 2,
    n_steps: int = 120,
    freq: str = "D",
    start: str = "2024-01-01",
    seed: int = 7,
) -> ForecastDataset:
    """Generate a coupled multivariate panel dataset with two targets (`load`, `price`)."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start, periods=n_steps, freq=freq)
    frames = []

    for i in range(n_series):
        sid = f"grid_{i}"
        t = np.arange(n_steps, dtype=float)
        temp = 18.0 + 7.0 * np.sin(2.0 * np.pi * t / 30.0) + rng.normal(0, 1.0, n_steps)
        load = (
            100.0
            + 0.1 * t
            + 12.0 * np.sin(2.0 * np.pi * t / 7.0)
            + 0.5 * temp
            + rng.normal(0, 2.0, n_steps)
        )
        # Price depends on lagged load and temperature
        load_lag1 = np.roll(load, 1)
        load_lag1[0] = load[0]
        price = 25.0 + 0.35 * load_lag1 + 0.2 * temp + rng.normal(0, 1.5, n_steps)

        frames.append(
            pd.DataFrame(
                {
                    "unique_id": sid,
                    "ds": dates,
                    "load": load,
                    "price": price,
                    "temperature": temp,
                }
            )
        )

    df = pd.concat(frames, ignore_index=True)
    schema = ForecastSchema(
        id_col="unique_id",
        time_col="ds",
        target_col=["load", "price"],
        future_covariates=["temperature"],
        freq=freq,
    )
    return ForecastDataset(df, schema=schema, future_df=df[["unique_id", "ds", "temperature"]])


def make_peak_demand_dataset(
    *,
    n_series: int = 2,
    n_steps: int = 168,
    horizon: int = 24,
    freq: str = "h",
    start: str = "2024-06-01",
    seed: int = 99,
) -> tuple[ForecastDataset, pd.DataFrame]:
    """Generate hourly demand series with pronounced diurnal peaks & surge events."""
    rng = np.random.default_rng(seed)
    total_steps = n_steps + horizon
    dates = pd.date_range(start=start, periods=total_steps, freq=freq)
    frames = []

    for i in range(n_series):
        sid = f"feeder_{i}"
        t = np.arange(total_steps, dtype=float)
        hour = t % 24.0
        # Morning & evening Gaussian-like diurnal peaks
        morning_peak = 25.0 * np.exp(-0.5 * ((hour - 9.0) / 2.0) ** 2)
        evening_peak = 45.0 * np.exp(-0.5 * ((hour - 19.0) / 2.2) ** 2)
        heat_wave = (np.sin(2.0 * np.pi * t / 72.0) > 0.7).astype(float)
        surge = 20.0 * heat_wave * np.exp(-0.5 * ((hour - 18.0) / 2.5) ** 2)
        y = (
            60.0
            + 10.0 * i
            + morning_peak
            + evening_peak
            + surge
            + rng.normal(0.0, 2.0, total_steps)
        )
        frames.append(
            pd.DataFrame(
                {
                    "unique_id": sid,
                    "ds": dates,
                    "y": y,
                    "heat_wave": heat_wave,
                }
            )
        )

    full_df = pd.concat(frames, ignore_index=True)
    hist_df = full_df.groupby("unique_id", sort=False).head(n_steps).reset_index(drop=True)
    futr_horizon = (
        full_df.groupby("unique_id", sort=False)
        .tail(horizon)[["unique_id", "ds", "heat_wave"]]
        .reset_index(drop=True)
    )
    schema = ForecastSchema(
        id_col="unique_id",
        time_col="ds",
        target_col="y",
        future_covariates=["heat_wave"],
        freq=freq,
    )
    ds = ForecastDataset(
        hist_df,
        schema=schema,
        future_df=full_df[["unique_id", "ds", "heat_wave"]],
    )
    return ds, futr_horizon
