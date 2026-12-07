"""Generate reproducible example CSV datasets for uniforecast notebooks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from uniforecast import (
    make_multivariate_dataset,
    make_panel_dataset,
    make_peak_demand_dataset,
)


def main() -> None:
    out_dir = Path(__file__).resolve().parents[1] / "src" / "uniforecast" / "data" / "bundled"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Retail daily panel (4 stores, 180 historical days + 14-day future covariates, ~1% missing y)
    retail_ds, retail_futr_h = make_panel_dataset(
        n_series=4,
        n_steps=180,
        horizon=14,
        freq="D",
        start="2024-01-01",
        include_covariates=True,
        seed=42,
    )
    retail_df = retail_ds.to_pandas()
    rng = np.random.default_rng(123)
    # Inject ~1% missingness strictly inside interior observations (never on boundary endpoints)
    candidate_idx = retail_df.index[(retail_df.index % 180 > 5) & (retail_df.index % 180 < 170)]
    miss_idx = rng.choice(candidate_idx, size=max(4, int(0.01 * len(retail_df))), replace=False)
    retail_df.loc[miss_idx, "y"] = np.nan
    retail_df.to_csv(out_dir / "retail_panel_daily.csv", index=False)

    static_df = retail_ds.static_df
    if static_df is not None:
        static_df.to_csv(out_dir / "retail_static.csv", index=False)

    futr_df = retail_ds.future_df
    if futr_df is not None:
        futr_df.to_csv(out_dir / "retail_future_covariates.csv", index=False)
    elif retail_futr_h is not None:
        retail_futr_h.to_csv(out_dir / "retail_future_covariates.csv", index=False)

    # 2. Multivariate coupled grid dataset (2 zones, 150 daily observations, load & price)
    mv_ds = make_multivariate_dataset(
        n_series=2,
        n_steps=150,
        freq="D",
        start="2024-01-01",
        seed=7,
    )
    mv_ds.to_pandas().to_csv(out_dir / "grid_multivariate_daily.csv", index=False)

    # 3. Hourly feeder peak-demand dataset (2 feeders, 240 historical hours + 24-hour future)
    peak_ds, peak_futr = make_peak_demand_dataset(
        n_series=2,
        n_steps=240,
        horizon=24,
        freq="h",
        start="2024-06-01",
        seed=99,
    )
    peak_df = peak_ds.to_pandas()
    peak_df.to_csv(out_dir / "feeder_peak_hourly.csv", index=False)
    if peak_ds.future_df is not None:
        peak_ds.future_df.to_csv(out_dir / "feeder_future_covariates.csv", index=False)
    else:
        pd.concat([peak_df[["unique_id", "ds", "heat_wave"]], peak_futr], ignore_index=True).to_csv(
            out_dir / "feeder_future_covariates.csv", index=False
        )

    for p in sorted(out_dir.glob("*.csv")):
        df_tmp = pd.read_csv(p)
        print(f"Generated {p.name}: shape={df_tmp.shape}, cols={list(df_tmp.columns)}")


if __name__ == "__main__":
    main()
