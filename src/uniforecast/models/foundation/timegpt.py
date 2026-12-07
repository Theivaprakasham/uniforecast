"""Foundation model adapter for Nixtla TimeGPT."""

from __future__ import annotations

from typing import Any

import pandas as pd

from uniforecast._compat import require_optional_dependency
from uniforecast.data.dataset import ForecastDataset
from uniforecast.data.result import ForecastResult
from uniforecast.models.base import BaseForecaster, ModelCapabilities, ModelFamily
from uniforecast.models.registry import register_model


@register_model("timegpt")
class TimeGPTForecaster(BaseForecaster):
    """Adapter for Nixtla's TimeGPT API (`nixtla.NixtlaClient`)."""

    family = ModelFamily.FOUNDATION
    capabilities = ModelCapabilities(
        univariate=True,
        multivariate=False,
        panel_global=True,
        supports_future_covariates=True,
        supports_probabilistic=True,
        supports_quantiles=True,
        zero_shot=True,
    )

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = "timegpt-1",
        finetune_steps: int = 0,
        _client: Any | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(name=name or f"TimeGPT({model})")
        self.api_key = api_key
        self.model = model
        self.finetune_steps = finetune_steps
        self._client: Any = _client

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        nixtla_mod = require_optional_dependency(
            "nixtla", extra="foundation", purpose="TimeGPTForecaster"
        )
        kwargs = {"api_key": self.api_key} if self.api_key else {}
        self._client = nixtla_mod.NixtlaClient(**kwargs)
        return self._client

    def _fit(self, dataset: ForecastDataset) -> None:
        self._get_client()

    def _predict(
        self,
        h: int,
        dataset: ForecastDataset,
        future_df: pd.DataFrame | None,
        levels: list[int | float] | None,
        quantiles: list[float] | None,
    ) -> ForecastResult:
        client = self._get_client()
        nixtla_df, _, _ = dataset.to_nixtla()
        kwargs: dict[str, Any] = {
            "df": nixtla_df,
            "h": h,
            "freq": dataset.freq or "D",
            "model": self.model,
            "finetune_steps": self.finetune_steps,
        }
        if levels:
            kwargs["level"] = levels
        if quantiles:
            kwargs["quantiles"] = quantiles
        if dataset.schema.future_covariates:
            futr_grid = dataset.make_future_dataframe(h, future_df=future_df).rename(
                columns={dataset.schema.id_col: "unique_id", dataset.schema.time_col: "ds"}
            )
            kwargs["X_df"] = futr_grid[["unique_id", "ds", *dataset.schema.future_covariates]]

        pred_df = client.forecast(**kwargs)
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
                "yhat": pred_df["TimeGPT"].to_numpy(dtype=float),
                "model": self.name,
                "cutoff": pred_df["unique_id"].map(cutoffs),
            }
        )
        if levels:
            for lvl in levels:
                lvl_key = int(lvl) if float(lvl).is_integer() else lvl
                lo_c, hi_c = f"TimeGPT-lo-{lvl_key}", f"TimeGPT-hi-{lvl_key}"
                if lo_c in pred_df.columns and hi_c in pred_df.columns:
                    out[f"yhat_lo_{lvl_key}"] = pred_df[lo_c].to_numpy(dtype=float)
                    out[f"yhat_hi_{lvl_key}"] = pred_df[hi_c].to_numpy(dtype=float)
        if quantiles:
            for q in quantiles:
                q_c = f"TimeGPT-q-{round(q * 100)}"
                if q_c in pred_df.columns:
                    out[f"q_{q}"] = pred_df[q_c].to_numpy(dtype=float)

        return ForecastResult(df=out, model_name=self.name, horizon=h)
