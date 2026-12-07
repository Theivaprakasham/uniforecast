"""Foundation model adapter for Google Research TimesFM (2.5 / 2.0)."""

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


@register_model("timesfm")
class TimesFMForecaster(BaseForecaster):
    """Unified zero-shot adapter for Google ``timesfm`` (TimesFM 2.5 with covariates)."""

    family = ModelFamily.FOUNDATION
    capabilities = ModelCapabilities(
        univariate=True,
        multivariate=True,
        panel_global=True,
        supports_static=True,
        supports_past_covariates=False,
        supports_future_covariates=True,
        supports_probabilistic=True,
        supports_quantiles=True,
        zero_shot=True,
    )

    def __init__(
        self,
        model_id: str = "google/timesfm-2.5-200m-pytorch",
        *,
        max_context: int = 1024,
        max_horizon: int = 128,
        xreg_mode: str = "xreg + timesfm",
        quantile_levels: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
        _model: Any | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(name=name or "TimesFM-2.5")
        self.model_id = model_id
        self.max_context = int(max_context)
        self.max_horizon = int(max_horizon)
        self.xreg_mode = xreg_mode
        self.quantile_levels = list(quantile_levels)
        self._model: Any = _model

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model
        tfm_mod = require_optional_dependency(
            "timesfm", extra="foundation", purpose="TimesFMForecaster"
        )
        cls = tfm_mod.TimesFM_2p5_200M_torch
        model = cls.from_pretrained(self.model_id)
        if hasattr(tfm_mod, "ForecastConfig") and hasattr(model, "compile"):
            cfg = tfm_mod.ForecastConfig(
                max_context=self.max_context,
                max_horizon=self.max_horizon,
                normalize_inputs=True,
                use_continuous_quantile_head=True,
                fix_quantile_crossing=True,
            )
            model.compile(cfg)
        self._model = model
        return self._model

    def _fit(self, dataset: ForecastDataset) -> None:
        self._load_model()

    def _predict(
        self,
        h: int,
        dataset: ForecastDataset,
        future_df: pd.DataFrame | None,
        levels: list[int | float] | None,
        quantiles: list[float] | None,
    ) -> ForecastResult:
        model = self._load_model()
        df = dataset.to_pandas()
        id_col = dataset.schema.id_col
        futr_cols = list(dataset.schema.future_covariates)
        static_cols = list(dataset.schema.static_features)
        futr_grid = dataset.make_future_dataframe(h, future_df=future_df) if futr_cols else None

        point_preds: dict[tuple[Any, str], np.ndarray] = {}
        q_preds: dict[tuple[Any, str, float], np.ndarray] = {}

        # TimesFM quantile output typically has 10 columns: [mean, q0.1, ..., q0.9] or [q0.1..q0.9]
        default_qs = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        req_qs = sorted(set(quantiles or [0.1, 0.5, 0.9]))

        for tgt in dataset.schema.target_cols:
            inputs: list[np.ndarray] = []
            sids: list[Any] = []
            dyn_num: dict[str, list[np.ndarray]] = {c: [] for c in futr_cols}
            dyn_cat: dict[str, list[np.ndarray]] = {}
            stat_cat: dict[str, list[Any]] = {c: [] for c in static_cols}

            for sid, grp in df.groupby(id_col, sort=False):
                sids.append(sid)
                inputs.append(grp[tgt].to_numpy(dtype=np.float32)[-self.max_context :])
                for c in static_cols:
                    stat_cat[c].append(grp[c].iloc[0])

                if futr_cols and futr_grid is not None:
                    f_sub = futr_grid[futr_grid[id_col] == sid]
                    for c in futr_cols:
                        hist_c = grp[c].to_numpy()
                        fut_c = f_sub[c].to_numpy()
                        combined = np.concatenate([hist_c, fut_c])
                        if pd.api.types.is_numeric_dtype(grp[c]):
                            dyn_num[c].append(combined.astype(np.float32))
                        else:
                            dyn_num.pop(c, None)
                            dyn_cat.setdefault(c, []).append(combined)

            if (futr_cols or static_cols) and hasattr(model, "forecast_with_covariates"):
                pt_out, q_out = model.forecast_with_covariates(
                    inputs=inputs,
                    dynamic_numerical_covariates=dyn_num,
                    dynamic_categorical_covariates=dyn_cat,
                    static_categorical_covariates=stat_cat,
                    xreg_mode=self.xreg_mode,
                )
            else:
                pt_out, q_out = model.forecast(horizon=h, inputs=inputs)

            pt_arr = np.asarray(pt_out, dtype=float)
            q_arr = np.asarray(q_out, dtype=float) if q_out is not None else None

            for idx_s, sid in enumerate(sids):
                point_preds[(sid, tgt)] = pt_arr[idx_s, :h]
                if q_arr is not None and q_arr.ndim == 3:
                    n_q_cols = q_arr.shape[-1]
                    # Skip leading mean column if 10 cols (TimesFM convention: col 0 = mean, 1..9 = q0.1..q0.9)
                    offset = 1 if n_q_cols == 10 else 0
                    for idx_q, q_val in enumerate(default_qs):
                        col_idx = offset + idx_q
                        if col_idx < n_q_cols and q_val in req_qs:
                            q_preds[(sid, tgt, q_val)] = q_arr[idx_s, :h, col_idx]

        return self._build_forecast_result(
            dataset=dataset,
            h=h,
            point_preds=point_preds,
            q_preds=q_preds or None,
            future_df=future_df,
            levels=levels,
            quantiles=req_qs if q_preds else None,
        )
