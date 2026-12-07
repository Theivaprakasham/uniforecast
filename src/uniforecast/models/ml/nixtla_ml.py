"""Lazy-imported adapter for Nixtla's MLForecast library."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pandas as pd

from uniforecast._compat import require_optional_dependency
from uniforecast.data.dataset import ForecastDataset
from uniforecast.data.result import ForecastResult
from uniforecast.models.base import BaseForecaster, ModelCapabilities, ModelFamily
from uniforecast.models.registry import register_model


@register_model("mlforecast")
class MLForecastAdapter(BaseForecaster):
    """Unified wrapper around Nixtla ``mlforecast.MLForecast``."""

    family = ModelFamily.ML
    capabilities = ModelCapabilities(
        univariate=True,
        multivariate=False,
        panel_global=True,
        supports_static=True,
        supports_future_covariates=True,
        supports_probabilistic=False,
    )

    def __init__(
        self,
        models: Any | None = None,
        *,
        lags: Sequence[int] = (1, 2, 3, 7),
        freq: str | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(name=name or "MLForecast")
        self.models = models
        self.lags = list(lags)
        self.freq = freq
        self._fcst: Any = None
        self._model_col: str = "model"

    def _fit(self, dataset: ForecastDataset) -> None:
        mlf_mod = require_optional_dependency("mlforecast", extra="ml", purpose="MLForecastAdapter")
        from sklearn.linear_model import Ridge

        models = self.models if self.models is not None else [Ridge()]
        freq = self.freq or dataset.freq or "D"
        self._fcst = mlf_mod.MLForecast(models=models, freq=freq, lags=self.lags)

        nixtla_df, _, _ = dataset.to_nixtla()
        keep_cols = [
            "unique_id",
            "ds",
            "y",
            *dataset.schema.static_features,
            *dataset.schema.future_covariates,
        ]
        nixtla_df = nixtla_df[[c for c in keep_cols if c in nixtla_df.columns]]
        self._fcst.fit(
            nixtla_df,
            static_features=list(dataset.schema.static_features) or [],
        )
        first_m = models[0] if isinstance(models, (list, tuple)) else models
        self._model_col = type(first_m).__name__

    def _predict(
        self,
        h: int,
        dataset: ForecastDataset,
        future_df: pd.DataFrame | None,
        levels: list[int | float] | None,
        quantiles: list[float] | None,
    ) -> ForecastResult:
        kwargs: dict[str, Any] = {"h": h}
        if dataset.schema.future_covariates:
            futr_grid = dataset.make_future_dataframe(h, future_df=future_df)
            futr_grid = futr_grid.rename(
                columns={dataset.schema.id_col: "unique_id", dataset.schema.time_col: "ds"}
            )
            kwargs["X_df"] = futr_grid[["unique_id", "ds", *dataset.schema.future_covariates]]

        pred_df = self._fcst.predict(**kwargs)
        pred_col = (
            self._model_col
            if self._model_col in pred_df.columns
            else next(c for c in pred_df.columns if c not in {"unique_id", "ds"})
        )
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
                "target": dataset.schema.primary_target,
                "yhat": pred_df[pred_col].to_numpy(dtype=float),
                "model": self.name,
                "cutoff": pred_df["unique_id"].map(cutoffs),
            }
        )
        return ForecastResult(df=out, model_name=self.name, horizon=h)
