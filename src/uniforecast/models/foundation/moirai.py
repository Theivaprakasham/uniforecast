"""Foundation model adapter for Salesforce Moirai 2.0 and Moirai 1.1 (uni2ts)."""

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


@register_model("moirai")
class MoiraiForecaster(BaseForecaster):
    """Unified zero-shot adapter for Salesforce ``uni2ts`` Moirai 2.0 and Moirai 1.x."""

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
        requires_fixed_horizon=True,
    )

    def __init__(
        self,
        model_size: str = "small",
        *,
        version: str = "2.0",
        context_length: int = 200,
        prediction_length: int = 14,
        patch_size: str | int = "auto",
        batch_size: int = 32,
        num_samples: int = 100,
        quantile_levels: Sequence[float] = (0.1, 0.5, 0.9),
        _predictor: Any | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(name=name or f"Moirai-{version}-{model_size}")
        self.model_size = model_size
        self.version = version
        self.context_length = int(context_length)
        self.prediction_length = int(prediction_length)
        self.patch_size = patch_size
        self.batch_size = int(batch_size)
        self.num_samples = int(num_samples)
        self.quantile_levels = sorted(set(float(q) for q in quantile_levels))
        self._predictor: Any = _predictor

    def _fit(self, dataset: ForecastDataset) -> None:
        if self._predictor is not None:
            return
        n_targets = len(dataset.schema.target_cols)
        n_futr = len(dataset.schema.future_covariates)
        n_past = len(dataset.schema.past_covariates)

        if self.version.startswith("2"):
            m2 = require_optional_dependency(
                "uni2ts.model.moirai2",
                extra="foundation",
                package_name="uni2ts",
                purpose="Moirai 2.0",
            )
            module = m2.Moirai2Module.from_pretrained(f"Salesforce/moirai-2.0-R-{self.model_size}")
            model = m2.Moirai2Forecast(
                module=module,
                prediction_length=self.prediction_length,
                context_length=self.context_length,
                patch_size=self.patch_size,
                target_dim=n_targets,
                feat_dynamic_real_dim=n_futr,
                past_feat_dynamic_real_dim=n_past,
            )
        else:
            m1 = require_optional_dependency(
                "uni2ts.model.moirai",
                extra="foundation",
                package_name="uni2ts",
                purpose="Moirai 1.x",
            )
            module = m1.MoiraiModule.from_pretrained(
                f"Salesforce/moirai-{self.version}-R-{self.model_size}"
            )
            model = m1.MoiraiForecast(
                module=module,
                prediction_length=self.prediction_length,
                context_length=self.context_length,
                patch_size=self.patch_size,
                num_samples=self.num_samples,
                target_dim=n_targets,
                feat_dynamic_real_dim=n_futr,
                past_feat_dynamic_real_dim=n_past,
            )
        self._predictor = model.create_predictor(batch_size=self.batch_size)

    def _predict(
        self,
        h: int,
        dataset: ForecastDataset,
        future_df: pd.DataFrame | None,
        levels: list[int | float] | None,
        quantiles: list[float] | None,
    ) -> ForecastResult:
        df = dataset.to_pandas()
        id_col = dataset.schema.id_col
        time_col = dataset.schema.time_col
        targets = dataset.schema.target_cols
        req_qs = sorted(set(quantiles or self.quantile_levels))
        if levels:
            for lvl in levels:
                alpha = 1.0 - float(lvl) / 100.0
                req_qs.extend([round(alpha / 2.0, 6), round(1.0 - alpha / 2.0, 6)])
            req_qs = sorted(set(req_qs))

        # Build GluonTS-compatible list of input dicts (works for both real predictor and mocks)
        input_entries: list[dict[str, Any]] = []
        sids: list[Any] = []
        futr_grid = (
            dataset.make_future_dataframe(h, future_df=future_df)
            if dataset.schema.future_covariates
            else None
        )

        for sid, grp in df.groupby(id_col, sort=False):
            sids.append(sid)
            target_arr = grp[targets].to_numpy(dtype=np.float32).T  # (target_dim, T)
            if target_arr.shape[0] == 1:
                target_arr = target_arr[0]
            entry: dict[str, Any] = {
                "item_id": sid,
                "start": grp[time_col].iloc[0],
                "target": target_arr,
            }
            if dataset.schema.past_covariates:
                entry["past_feat_dynamic_real"] = (
                    grp[dataset.schema.past_covariates].to_numpy(dtype=np.float32).T
                )
            if dataset.schema.future_covariates and futr_grid is not None:
                f_sub = futr_grid[futr_grid[id_col] == sid]
                hist_f = grp[dataset.schema.future_covariates].to_numpy(dtype=np.float32)
                fut_f = f_sub[dataset.schema.future_covariates].to_numpy(dtype=np.float32)
                entry["feat_dynamic_real"] = np.vstack([hist_f, fut_f]).T
            input_entries.append(entry)

        forecasts = list(self._predictor.predict(input_entries))
        point_preds: dict[tuple[Any, str], np.ndarray] = {}
        q_preds: dict[tuple[Any, str, float], np.ndarray] = {}

        for sid, fc in zip(sids, forecasts, strict=False):
            # GluonTS Forecast objects expose .quantile(q) and .mean / .median
            med = np.asarray(fc.quantile(0.5) if hasattr(fc, "quantile") else fc.mean, dtype=float)
            if med.ndim == 1:
                med = med[:, None]
            elif med.shape[0] == len(targets) and med.shape[1] >= h:
                med = med.T
            for idx_t, tgt in enumerate(targets):
                point_preds[(sid, tgt)] = med[:h, idx_t]

            if hasattr(fc, "quantile"):
                for q in req_qs:
                    qv = np.asarray(fc.quantile(q), dtype=float)
                    if qv.ndim == 1:
                        qv = qv[:, None]
                    elif qv.shape[0] == len(targets) and qv.shape[1] >= h:
                        qv = qv.T
                    for idx_t, tgt in enumerate(targets):
                        q_preds[(sid, tgt, q)] = qv[:h, idx_t]

        return self._build_forecast_result(
            dataset=dataset,
            h=h,
            point_preds=point_preds,
            q_preds=q_preds or None,
            future_df=future_df,
            levels=levels,
            quantiles=req_qs if q_preds else None,
        )
