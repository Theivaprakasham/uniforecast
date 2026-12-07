"""Lazy-imported adapter for Unit8's Darts forecasting library."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from uniforecast._compat import require_optional_dependency
from uniforecast.data.dataset import ForecastDataset
from uniforecast.data.result import ForecastResult
from uniforecast.models.base import BaseForecaster, ModelCapabilities, ModelFamily
from uniforecast.models.registry import register_model


@register_model("darts")
class DartsForecasterAdapter(BaseForecaster):
    """Unified wrapper around any ``darts.models.forecasting`` model (TFTModel, NBEATS, TCN, etc.)."""

    family = ModelFamily.DEEP_LEARNING
    capabilities = ModelCapabilities(
        univariate=True,
        multivariate=True,
        panel_global=True,
        supports_static=True,
        supports_past_covariates=True,
        supports_future_covariates=True,
        supports_probabilistic=True,
        supports_quantiles=True,
    )

    def __init__(
        self,
        model: Any,
        *,
        num_samples: int = 1,
        name: str | None = None,
    ) -> None:
        self.model = model
        self.num_samples = int(num_samples)
        model_label = type(model).__name__ if not isinstance(model, str) else model
        super().__init__(name=name or f"Darts({model_label})")
        self._series_list: list[Any] = []
        self._series_ids: list[Any] = []
        self._past_cov_list: list[Any] | None = None

    def _fit(self, dataset: ForecastDataset) -> None:
        darts = require_optional_dependency(
            "darts", extra="darts", purpose="DartsForecasterAdapter"
        )
        df = dataset.to_pandas()
        id_col = dataset.schema.id_col
        time_col = dataset.schema.time_col

        self._series_list = []
        self._series_ids = []
        past_list = []
        futr_list = []

        for sid, grp in df.groupby(id_col, sort=False):
            self._series_ids.append(sid)
            ts = darts.TimeSeries.from_dataframe(
                grp,
                time_col=time_col,
                value_cols=dataset.schema.target_cols,
                freq=dataset.freq,
            )
            self._series_list.append(ts)
            if dataset.schema.past_covariates:
                past_list.append(
                    darts.TimeSeries.from_dataframe(
                        grp,
                        time_col=time_col,
                        value_cols=dataset.schema.past_covariates,
                        freq=dataset.freq,
                    )
                )
            if dataset.schema.future_covariates:
                futr_list.append(
                    darts.TimeSeries.from_dataframe(
                        grp,
                        time_col=time_col,
                        value_cols=dataset.schema.future_covariates,
                        freq=dataset.freq,
                    )
                )

        self._past_cov_list = past_list or None
        fit_kwargs: dict[str, Any] = {}
        if past_list:
            fit_kwargs["past_covariates"] = past_list if len(past_list) > 1 else past_list[0]
        if futr_list:
            fit_kwargs["future_covariates"] = futr_list if len(futr_list) > 1 else futr_list[0]

        series_arg = self._series_list if len(self._series_list) > 1 else self._series_list[0]
        try:
            self.model.fit(series_arg, **fit_kwargs)
        except TypeError:
            self.model.fit(series_arg)

    def _predict(
        self,
        h: int,
        dataset: ForecastDataset,
        future_df: pd.DataFrame | None,
        levels: list[int | float] | None,
        quantiles: list[float] | None,
    ) -> ForecastResult:
        darts = require_optional_dependency(
            "darts", extra="darts", purpose="DartsForecasterAdapter"
        )
        pred_kwargs: dict[str, Any] = {"n": h}
        if self.num_samples > 1:
            pred_kwargs["num_samples"] = self.num_samples
        if self._past_cov_list is not None:
            pred_kwargs["past_covariates"] = (
                self._past_cov_list if len(self._past_cov_list) > 1 else self._past_cov_list[0]
            )
        if dataset.schema.future_covariates:
            futr_grid = dataset.make_future_dataframe(h, future_df=future_df)
            raw_df = dataset.to_pandas()
            id_col = dataset.schema.id_col
            time_col = dataset.schema.time_col
            futr_ts_list = []
            for sid in self._series_ids:
                hist_part = raw_df[raw_df[id_col] == sid][
                    [time_col, *dataset.schema.future_covariates]
                ]
                fut_part = futr_grid[futr_grid[id_col] == sid][
                    [time_col, *dataset.schema.future_covariates]
                ]
                combined = pd.concat([hist_part, fut_part], ignore_index=True)
                futr_ts_list.append(
                    darts.TimeSeries.from_dataframe(
                        combined,
                        time_col=time_col,
                        value_cols=dataset.schema.future_covariates,
                        freq=dataset.freq,
                    )
                )
            pred_kwargs["future_covariates"] = (
                futr_ts_list if len(futr_ts_list) > 1 else futr_ts_list[0]
            )

        series_arg = self._series_list if len(self._series_list) > 1 else self._series_list[0]
        try:
            preds = self.model.predict(series=series_arg, **pred_kwargs)
        except TypeError:
            preds = self.model.predict(n=h)

        if not isinstance(preds, list):
            preds = [preds]

        point_preds: dict[tuple[Any, str], np.ndarray] = {}
        q_preds: dict[tuple[Any, str, float], np.ndarray] = {}
        req_qs = sorted(set(quantiles or []))
        if levels:
            for lvl in levels:
                alpha = 1.0 - float(lvl) / 100.0
                req_qs.extend([round(alpha / 2.0, 6), round(1.0 - alpha / 2.0, 6)])
            req_qs = sorted(set(req_qs))

        for sid, ts_pred in zip(self._series_ids, preds, strict=False):
            vals = ts_pred.values() if hasattr(ts_pred, "values") else np.asarray(ts_pred)
            for idx_t, tgt in enumerate(dataset.schema.target_cols):
                point_preds[(sid, tgt)] = np.asarray(vals[:, idx_t], dtype=float)
                if self.num_samples > 1 and req_qs and hasattr(ts_pred, "quantile"):
                    for q in req_qs:
                        q_ts = ts_pred.quantile(q)
                        q_vals = q_ts.values()[:, idx_t]
                        q_preds[(sid, tgt, q)] = np.asarray(q_vals, dtype=float)

        return self._build_forecast_result(
            dataset=dataset,
            h=h,
            point_preds=point_preds,
            q_preds=q_preds or None,
            future_df=future_df,
            levels=levels,
            quantiles=quantiles,
        )
