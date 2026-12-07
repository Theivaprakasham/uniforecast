"""Lazy-imported adapter for Nixtla's StatsForecast library."""

from __future__ import annotations

from typing import Any

import pandas as pd

from uniforecast._compat import require_optional_dependency
from uniforecast.data.dataset import ForecastDataset
from uniforecast.data.result import ForecastResult
from uniforecast.exceptions import DataValidationError
from uniforecast.models.base import BaseForecaster, ModelCapabilities, ModelFamily
from uniforecast.models.registry import register_model


@register_model("statsforecast")
class StatsForecastAdapter(BaseForecaster):
    """Unified wrapper around Nixtla ``statsforecast`` models (AutoARIMA, AutoETS, MSTL, etc.)."""

    family = ModelFamily.STATISTICAL
    capabilities = ModelCapabilities(
        univariate=True,
        multivariate=False,
        panel_global=True,
        supports_future_covariates=True,
        supports_probabilistic=True,
        supports_quantiles=False,
    )

    def __init__(
        self,
        model_name: str = "AutoETS",
        *,
        season_length: int | None = None,
        n_jobs: int = -1,
        model_kwargs: dict[str, Any] | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(name=name or f"StatsForecast({model_name})")
        self.model_name = model_name
        self.season_length = season_length
        self.n_jobs = n_jobs
        self.model_kwargs = dict(model_kwargs) if model_kwargs else {}
        self._sf: Any = None
        self._alias: str = model_name

    def _fit(self, dataset: ForecastDataset) -> None:
        sf_mod = require_optional_dependency(
            "statsforecast", extra="stats", purpose="StatsForecastAdapter"
        )
        models_mod = require_optional_dependency(
            "statsforecast.models", extra="stats", purpose="StatsForecast models"
        )
        if not hasattr(models_mod, self.model_name):
            raise DataValidationError(
                f"Model '{self.model_name}' not found in `statsforecast.models`."
            )
        cls = getattr(models_mod, self.model_name)
        kwargs = dict(self.model_kwargs)
        if self.season_length is not None and "season_length" not in kwargs:
            kwargs["season_length"] = self.season_length
        model_obj = cls(**kwargs)
        self._alias = getattr(model_obj, "alias", self.model_name)

        freq = dataset.freq or "D"
        nixtla_df, _, _ = dataset.to_nixtla()
        keep_cols = ["unique_id", "ds", "y", *dataset.schema.future_covariates]
        nixtla_df = nixtla_df[[c for c in keep_cols if c in nixtla_df.columns]]
        self._sf = sf_mod.StatsForecast(models=[model_obj], freq=freq, n_jobs=self.n_jobs)
        self._sf.fit(df=nixtla_df)

    def _predict(
        self,
        h: int,
        dataset: ForecastDataset,
        future_df: pd.DataFrame | None,
        levels: list[int | float] | None,
        quantiles: list[float] | None,
    ) -> ForecastResult:
        kwargs: dict[str, Any] = {"h": h}
        if levels:
            kwargs["level"] = levels
        if dataset.schema.future_covariates:
            futr_grid = dataset.make_future_dataframe(h, future_df=future_df)
            futr_grid = futr_grid.rename(
                columns={dataset.schema.id_col: "unique_id", dataset.schema.time_col: "ds"}
            )
            kwargs["X_df"] = futr_grid[["unique_id", "ds", *dataset.schema.future_covariates]]

        pred_df = self._sf.predict(**kwargs).reset_index()
        tgt = dataset.schema.primary_target
        raw_df = dataset.to_pandas()
        cutoffs = (
            raw_df.groupby(dataset.schema.id_col, sort=False)[dataset.schema.time_col]
            .max()
            .to_dict()
        )

        out = pd.DataFrame(
            {
                "unique_id": pred_df["unique_id"],
                "ds": pred_df["ds"],
                "target": tgt,
                "yhat": pred_df[self._alias].to_numpy(dtype=float),
                "model": self.name,
                "cutoff": pred_df["unique_id"].map(cutoffs),
            }
        )
        if levels:
            for lvl in levels:
                lvl_key = int(lvl) if float(lvl).is_integer() else lvl
                lo_src = f"{self._alias}-lo-{lvl_key}"
                hi_src = f"{self._alias}-hi-{lvl_key}"
                if lo_src in pred_df.columns and hi_src in pred_df.columns:
                    out[f"yhat_lo_{lvl_key}"] = pred_df[lo_src].to_numpy(dtype=float)
                    out[f"yhat_hi_{lvl_key}"] = pred_df[hi_src].to_numpy(dtype=float)

        return ForecastResult(df=out, model_name=self.name, horizon=h)
