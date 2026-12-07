"""Foundation model adapter for Amazon Chronos-2, Chronos-Bolt, and Chronos-T5."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from uniforecast._compat import require_optional_dependency
from uniforecast.data.dataset import ForecastDataset
from uniforecast.data.result import ForecastResult
from uniforecast.models.base import BaseForecaster, ModelCapabilities, ModelFamily
from uniforecast.models.registry import register_model


@register_model("chronos")
class ChronosForecaster(BaseForecaster):
    """Unified zero-shot adapter for Amazon Chronos-2, Chronos-Bolt, and Chronos-T5.

    Supports ``amazon/chronos-2`` (via ``Chronos2Pipeline.predict_df`` with past/future
    covariates) as well as ``amazon/chronos-bolt-*`` and ``amazon/chronos-t5-*``
    (via ``BaseChronosPipeline.predict_quantiles``).
    """

    family = ModelFamily.FOUNDATION
    capabilities = ModelCapabilities(
        univariate=True,
        multivariate=True,
        panel_global=True,
        supports_static=False,
        supports_past_covariates=True,
        supports_future_covariates=True,
        supports_probabilistic=True,
        supports_quantiles=True,
        zero_shot=True,
    )

    def __init__(
        self,
        model_id: str = "amazon/chronos-bolt-small",
        *,
        device_map: str = "cpu",
        torch_dtype: str | Any = "auto",
        quantile_levels: Sequence[float] = (0.1, 0.5, 0.9),
        _pipeline: Any | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(name=name or f"Chronos({model_id.split('/')[-1]})")
        self.model_id = model_id
        self.device_map = device_map
        self.torch_dtype = torch_dtype
        self.quantile_levels = sorted(set(float(q) for q in quantile_levels))
        self._pipeline: Any = _pipeline

    def _load_pipeline(self) -> Any:
        if self._pipeline is not None:
            return self._pipeline
        chronos_mod = require_optional_dependency(
            "chronos",
            extra="foundation",
            package_name="chronos-forecasting",
            purpose="ChronosForecaster",
        )
        torch = require_optional_dependency(
            "torch", extra="foundation", purpose="ChronosForecaster"
        )
        dtype = (
            getattr(torch, self.torch_dtype)
            if isinstance(self.torch_dtype, str) and self.torch_dtype != "auto"
            else None
        )
        kwargs: dict[str, Any] = {"device_map": self.device_map}
        if dtype is not None:
            kwargs["torch_dtype"] = dtype

        if "chronos-2" in self.model_id.lower() and hasattr(chronos_mod, "Chronos2Pipeline"):
            self._pipeline = chronos_mod.Chronos2Pipeline.from_pretrained(self.model_id, **kwargs)
        else:
            self._pipeline = chronos_mod.BaseChronosPipeline.from_pretrained(
                self.model_id, **kwargs
            )
        return self._pipeline

    def _fit(self, dataset: ForecastDataset) -> None:
        # Zero-shot foundation model: load pipeline lazily (or reuse injected mock)
        self._load_pipeline()

    def _predict(
        self,
        h: int,
        dataset: ForecastDataset,
        future_df: pd.DataFrame | None,
        levels: list[int | float] | None,
        quantiles: list[float] | None,
    ) -> ForecastResult:
        pipeline = self._load_pipeline()
        req_qs = sorted(set(quantiles or self.quantile_levels))
        if levels:
            for lvl in levels:
                alpha = 1.0 - float(lvl) / 100.0
                req_qs.extend([round(alpha / 2.0, 6), round(1.0 - alpha / 2.0, 6)])
            req_qs = sorted(set(req_qs))
        if 0.5 not in req_qs:
            req_qs = sorted([*req_qs, 0.5])

        # Path 1: Chronos2Pipeline.predict_df (supports covariates directly)
        if hasattr(pipeline, "predict_df") and (
            dataset.schema.has_covariates or "chronos-2" in self.model_id.lower()
        ):
            futr_grid = (
                dataset.make_future_dataframe(h, future_df=future_df)
                if dataset.schema.future_covariates
                else None
            )
            raw_df = dataset.to_pandas()
            target_arg: str | list[str] = (
                dataset.schema.primary_target
                if not dataset.schema.is_multivariate
                else dataset.schema.target_cols
            )
            pred_df = pipeline.predict_df(
                raw_df,
                future_df=futr_grid,
                prediction_length=h,
                quantile_levels=req_qs,
                id_column=dataset.schema.id_col,
                timestamp_column=dataset.schema.time_col,
                target=target_arg,
            )
            point_preds: dict[tuple[Any, str], np.ndarray] = {}
            q_preds: dict[tuple[Any, str, float], np.ndarray] = {}
            for sid in dataset.series_ids:
                sub = pred_df[pred_df[dataset.schema.id_col] == sid]
                for tgt in dataset.schema.target_cols:
                    tgt_sub = (
                        sub[sub["target_name"] == tgt] if "target_name" in sub.columns else sub
                    )
                    point_col = (
                        "predictions"
                        if "predictions" in tgt_sub.columns
                        else ("0.5" if "0.5" in tgt_sub.columns else "yhat")
                    )
                    point_preds[(sid, tgt)] = tgt_sub[point_col].to_numpy(dtype=float)[:h]
                    for q in req_qs:
                        q_key = str(q)
                        if q_key in tgt_sub.columns:
                            q_preds[(sid, tgt, q)] = tgt_sub[q_key].to_numpy(dtype=float)[:h]
            return self._build_forecast_result(
                dataset,
                h,
                point_preds,
                q_preds=q_preds or None,
                future_df=future_df,
                levels=levels,
                quantiles=req_qs,
            )

        # Path 2: BaseChronosPipeline.predict_quantiles (tensor/list context)
        df = dataset.to_pandas()
        id_col = dataset.schema.id_col
        point_preds = {}
        q_preds = {}

        for tgt in dataset.schema.target_cols:
            contexts: list[Any] = []
            sids: list[Any] = []
            for sid, grp in df.groupby(id_col, sort=False):
                sids.append(sid)
                arr = grp[tgt].to_numpy(dtype=np.float32)
                try:
                    import torch

                    contexts.append(torch.tensor(arr, dtype=torch.float32))
                except ImportError:
                    contexts.append(arr)

            q_out, median_out = pipeline.predict_quantiles(
                context=contexts,
                prediction_length=h,
                quantile_levels=req_qs,
            )
            q_arr = np.asarray(q_out)
            m_arr = np.asarray(median_out)
            for idx_s, sid in enumerate(sids):
                point_preds[(sid, tgt)] = m_arr[idx_s, :h].astype(float)
                for idx_q, q in enumerate(req_qs):
                    q_preds[(sid, tgt, q)] = q_arr[idx_s, :h, idx_q].astype(float)

        return self._build_forecast_result(
            dataset=dataset,
            h=h,
            point_preds=point_preds,
            q_preds=q_preds,
            future_df=future_df,
            levels=levels,
            quantiles=req_qs,
        )
