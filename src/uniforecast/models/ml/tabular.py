"""Unified tabular ML forecaster supporting all 5 multi-step strategies and quantiles."""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from uniforecast.data.dataset import ForecastDataset
from uniforecast.data.result import ForecastResult
from uniforecast.models.base import BaseForecaster, ModelCapabilities, ModelFamily
from uniforecast.models.registry import register_model
from uniforecast.preprocessing.features import TabularFeatureEngine
from uniforecast.strategies import BaseStrategy, StrategyType, get_strategy


def _infer_quantile_factory(estimator: Any) -> Callable[[float], Any] | None:
    """Build a quantile-estimator factory for supported sklearn/GBDT regressors."""
    cls_name = type(estimator).__name__
    params = estimator.get_params() if hasattr(estimator, "get_params") else {}

    if cls_name == "HistGradientBoostingRegressor":

        def _hgb_q(q: float) -> Any:
            p = dict(params)
            p["loss"] = "quantile"
            p["quantile"] = float(q)
            return type(estimator)(**p)

        return _hgb_q

    if cls_name == "GradientBoostingRegressor":

        def _gbr_q(q: float) -> Any:
            p = dict(params)
            p["loss"] = "quantile"
            p["alpha"] = float(q)
            return type(estimator)(**p)

        return _gbr_q

    if cls_name == "LGBMRegressor":

        def _lgb_q(q: float) -> Any:
            p = dict(params)
            p["objective"] = "quantile"
            p["alpha"] = float(q)
            return type(estimator)(**p)

        return _lgb_q

    if cls_name == "XGBRegressor":

        def _xgb_q(q: float) -> Any:
            p = dict(params)
            p["objective"] = "reg:quantileerror"
            p["quantile_alpha"] = float(q)
            return type(estimator)(**p)

        return _xgb_q

    if cls_name == "CatBoostRegressor":

        def _cat_q(q: float) -> Any:
            p = dict(params)
            p["loss_function"] = f"Quantile:alpha={q}"
            return type(estimator)(**p)

        return _cat_q

    return None


@register_model("tabular")
class TabularForecaster(BaseForecaster):
    """Unified tabular ML forecaster supporting recursive, direct, pooled_direct, dirrec, and multi_output.

    Supports univariate and multivariate targets, panel/global learning, static features,
    past-only covariates, known future covariates, and native quantile estimation.
    """

    family = ModelFamily.ML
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
        estimator: Any | None = None,
        *,
        strategy: StrategyType = "pooled_direct",
        horizon: int = 14,
        lags: Sequence[int] | None = None,
        rolling_windows: Sequence[int] = (3, 7),
        rolling_stats: Sequence[str] = ("mean", "std"),
        ewm_alphas: Sequence[float] = (),
        expanding_mean: bool = False,
        quantiles: Sequence[float] | None = None,
        quantile_estimator_factory: Callable[[float], Any] | None = None,
        name: str | None = None,
    ) -> None:
        self.estimator = (
            estimator
            if estimator is not None
            else HistGradientBoostingRegressor(max_iter=120, max_depth=6, random_state=42)
        )
        self.strategy: StrategyType = strategy
        self.horizon = int(horizon)
        self.lags = list(lags) if lags is not None else [1, 2, 3, 7]
        self.rolling_windows = list(rolling_windows)
        self.rolling_stats = list(rolling_stats)
        self.ewm_alphas = list(ewm_alphas)
        self.expanding_mean = expanding_mean
        self.quantiles = list(quantiles) if quantiles is not None else None
        self.quantile_estimator_factory = quantile_estimator_factory

        est_label = type(self.estimator).__name__
        super().__init__(name=name or f"{est_label}({self.strategy})")

        self._strategy_impl: BaseStrategy | None = None
        self._feature_engine: TabularFeatureEngine | None = None
        self._residual_std: dict[str, float] = {}

    def _make_estimator(self) -> Any:
        try:
            from sklearn.base import clone

            return clone(self.estimator)
        except Exception:
            return copy.deepcopy(self.estimator)

    def _fit(self, dataset: ForecastDataset) -> None:
        # Adapt lags safely for short series
        min_len = min(len(grp) for _, grp in dataset.to_pandas().groupby(dataset.schema.id_col))
        eff_horizon = self.horizon if self.strategy != "recursive" else 1
        max_allowed_lag = max(1, min_len - eff_horizon - 1)
        safe_lags = [k for k in self.lags if k <= max_allowed_lag] or [1]
        safe_windows = [w for w in self.rolling_windows if w <= max_allowed_lag]

        self._feature_engine = TabularFeatureEngine(
            lags=safe_lags,
            rolling_windows=safe_windows,
            rolling_stats=self.rolling_stats,  # type: ignore[arg-type]
            ewm_alphas=self.ewm_alphas,
            expanding_mean=self.expanding_mean,
        )
        self._strategy_impl = get_strategy(self.strategy)

        q_levels = list(self.quantiles) if self.quantiles else []
        q_factory = (
            self.quantile_estimator_factory
            if self.quantile_estimator_factory is not None
            else (_infer_quantile_factory(self.estimator) if q_levels else None)
        )

        self._strategy_impl.fit(
            dataset=dataset,
            estimator_factory=self._make_estimator,
            feature_engine=self._feature_engine,
            horizon=self.horizon,
            quantile_estimator_factory=q_factory,
            quantiles=q_levels,
        )

        # Estimate fallback residual scale per target from target first-differences
        df = dataset.to_pandas()
        self._residual_std = {}
        for tgt in dataset.schema.target_cols:
            diffs = df.groupby(dataset.schema.id_col, sort=False)[tgt].diff().dropna()
            sd = float(diffs.std()) if not diffs.empty else float(df[tgt].std())
            self._residual_std[tgt] = max(sd * 0.75, 1e-6) if np.isfinite(sd) else 1.0

    def _predict(
        self,
        h: int,
        dataset: ForecastDataset,
        future_df: pd.DataFrame | None,
        levels: list[int | float] | None,
        quantiles: list[float] | None,
    ) -> ForecastResult:
        assert self._strategy_impl is not None and self._feature_engine is not None
        point_preds, q_preds = self._strategy_impl.predict(
            dataset=dataset,
            h=h,
            feature_engine=self._feature_engine,
            future_df=future_df,
        )

        # Provide Gaussian residual std fallback if quantiles/levels requested & no native quantiles
        std_preds: dict[tuple[Any, str], np.ndarray] | None = None
        if (levels or quantiles) and not q_preds:
            steps = np.sqrt(np.arange(1, h + 1, dtype=float))
            std_preds = {
                (sid, tgt): self._residual_std.get(tgt, 1.0) * steps
                for sid in dataset.series_ids
                for tgt in dataset.schema.target_cols
            }

        return self._build_forecast_result(
            dataset=dataset,
            h=h,
            point_preds=point_preds,
            std_preds=std_preds,
            q_preds=q_preds or None,
            future_df=future_df,
            levels=levels,
            quantiles=quantiles,
        )
