"""Lazy-imported adapter for Nixtla's NeuralForecast library."""

from __future__ import annotations

from typing import Any

import pandas as pd

from uniforecast._compat import require_optional_dependency
from uniforecast.data.dataset import ForecastDataset
from uniforecast.data.result import ForecastResult
from uniforecast.exceptions import DataValidationError
from uniforecast.models.base import BaseForecaster, ModelCapabilities, ModelFamily
from uniforecast.models.registry import register_model


@register_model("neuralforecast")
class NeuralForecastAdapter(BaseForecaster):
    """Unified wrapper around Nixtla ``neuralforecast`` architectures (NHITS, TFT, PatchTST, iTransformer, etc.)."""

    family = ModelFamily.DEEP_LEARNING
    capabilities = ModelCapabilities(
        univariate=True,
        multivariate=False,
        panel_global=True,
        supports_static=True,
        supports_past_covariates=True,
        supports_future_covariates=True,
        supports_probabilistic=True,
        supports_quantiles=True,
        requires_fixed_horizon=True,
    )

    def __init__(
        self,
        model_name: str = "NHITS",
        *,
        h: int = 14,
        input_size: int = 28,
        max_steps: int = 100,
        model_kwargs: dict[str, Any] | None = None,
        freq: str | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(name=name or f"NeuralForecast({model_name})")
        self.model_name = model_name
        self.h = int(h)
        self.input_size = int(input_size)
        self.max_steps = int(max_steps)
        self.model_kwargs = dict(model_kwargs) if model_kwargs else {}
        self.freq = freq
        self._nf: Any = None
        self._alias: str = model_name

    def _fit(self, dataset: ForecastDataset) -> None:
        nf_mod = require_optional_dependency(
            "neuralforecast", extra="dl", purpose="NeuralForecastAdapter"
        )
        models_mod = require_optional_dependency(
            "neuralforecast.models", extra="dl", purpose="NeuralForecast models"
        )
        if not hasattr(models_mod, self.model_name):
            raise DataValidationError(
                f"Model '{self.model_name}' not found in `neuralforecast.models`."
            )
        cls = getattr(models_mod, self.model_name)
        kwargs: dict[str, Any] = {
            "h": self.h,
            "input_size": self.input_size,
            "max_steps": self.max_steps,
            **self.model_kwargs,
        }
        if dataset.schema.static_features and "stat_exog_list" not in kwargs:
            kwargs["stat_exog_list"] = list(dataset.schema.static_features)
        if dataset.schema.past_covariates and "hist_exog_list" not in kwargs:
            kwargs["hist_exog_list"] = list(dataset.schema.past_covariates)
        if dataset.schema.future_covariates and "futr_exog_list" not in kwargs:
            kwargs["futr_exog_list"] = list(dataset.schema.future_covariates)

        model_obj = cls(**kwargs)
        self._alias = getattr(model_obj, "alias", self.model_name)
        freq = self.freq or dataset.freq or "D"
        self._nf = nf_mod.NeuralForecast(models=[model_obj], freq=freq)

        nixtla_df, static_df, _ = dataset.to_nixtla()
        self._nf.fit(df=nixtla_df, static_df=static_df)

    def _predict(
        self,
        h: int,
        dataset: ForecastDataset,
        future_df: pd.DataFrame | None,
        levels: list[int | float] | None,
        quantiles: list[float] | None,
    ) -> ForecastResult:
        if h != self.h:
            raise DataValidationError(
                f"NeuralForecastAdapter was fitted with fixed horizon h={self.h}, got h={h}."
            )
        kwargs: dict[str, Any] = {}
        if dataset.schema.future_covariates:
            futr_grid = dataset.make_future_dataframe(h, future_df=future_df)
            futr_grid = futr_grid.rename(
                columns={dataset.schema.id_col: "unique_id", dataset.schema.time_col: "ds"}
            )
            kwargs["futr_df"] = futr_grid[["unique_id", "ds", *dataset.schema.future_covariates]]

        pred_df = self._nf.predict(**kwargs).reset_index()
        raw_df = dataset.to_pandas()
        cutoffs = (
            raw_df.groupby(dataset.schema.id_col, sort=False)[dataset.schema.time_col]
            .max()
            .to_dict()
        )

        point_col = self._alias if self._alias in pred_df.columns else f"{self._alias}-median"
        if point_col not in pred_df.columns:
            candidates = [c for c in pred_df.columns if c not in {"unique_id", "ds", "index"}]
            point_col = candidates[0]

        out = pd.DataFrame(
            {
                "unique_id": pred_df["unique_id"],
                "ds": pred_df["ds"],
                "target": dataset.schema.primary_target,
                "yhat": pred_df[point_col].to_numpy(dtype=float),
                "model": self.name,
                "cutoff": pred_df["unique_id"].map(cutoffs),
            }
        )
        return ForecastResult(df=out, model_name=self.name, horizon=h)
