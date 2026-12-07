"""Pre-configured ML forecaster presets (native sklearn + lazy GBDT libraries)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge

from uniforecast._compat import require_optional_dependency
from uniforecast.data.dataset import ForecastDataset
from uniforecast.models.ml.tabular import TabularForecaster
from uniforecast.models.registry import register_model
from uniforecast.strategies import StrategyType


@register_model("ridge")
class RidgeForecaster(TabularForecaster):
    """L2-regularized linear tabular forecaster supporting all 5 strategies."""

    def __init__(
        self,
        alpha: float = 1.0,
        *,
        strategy: StrategyType = "pooled_direct",
        horizon: int = 14,
        lags: Sequence[int] | None = None,
        rolling_windows: Sequence[int] = (3, 7),
        name: str | None = None,
    ) -> None:
        self.alpha = float(alpha)
        super().__init__(
            estimator=Ridge(alpha=self.alpha),
            strategy=strategy,
            horizon=horizon,
            lags=lags,
            rolling_windows=rolling_windows,
            name=name or f"Ridge({strategy})",
        )


@register_model("histgb")
class HistGBForecaster(TabularForecaster):
    """Histogram Gradient Boosting forecaster with native quantile support."""

    def __init__(
        self,
        *,
        max_iter: int = 150,
        learning_rate: float = 0.08,
        max_depth: int | None = 6,
        strategy: StrategyType = "pooled_direct",
        horizon: int = 14,
        lags: Sequence[int] | None = None,
        rolling_windows: Sequence[int] = (3, 7),
        quantiles: Sequence[float] | None = None,
        random_state: int = 42,
        name: str | None = None,
    ) -> None:
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.random_state = random_state
        super().__init__(
            estimator=HistGradientBoostingRegressor(
                max_iter=max_iter,
                learning_rate=learning_rate,
                max_depth=max_depth,
                random_state=random_state,
            ),
            strategy=strategy,
            horizon=horizon,
            lags=lags,
            rolling_windows=rolling_windows,
            quantiles=quantiles,
            name=name or f"HistGB({strategy})",
        )


@register_model("random_forest")
class RandomForestForecaster(TabularForecaster):
    """Random Forest tabular forecaster supporting native multi-output & pooled direct."""

    def __init__(
        self,
        *,
        n_estimators: int = 100,
        max_depth: int | None = 10,
        strategy: StrategyType = "pooled_direct",
        horizon: int = 14,
        lags: Sequence[int] | None = None,
        rolling_windows: Sequence[int] = (3, 7),
        random_state: int = 42,
        n_jobs: int = -1,
        name: str | None = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        self.n_jobs = n_jobs
        super().__init__(
            estimator=RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                random_state=random_state,
                n_jobs=n_jobs,
            ),
            strategy=strategy,
            horizon=horizon,
            lags=lags,
            rolling_windows=rolling_windows,
            name=name or f"RandomForest({strategy})",
        )


class _LazyGBDTForecaster(TabularForecaster):
    """Base preset that lazily instantiates an optional GBDT estimator at fit time."""

    _module_name: str = ""
    _class_name: str = ""
    _extra_name: str = "ml"

    def __init__(
        self,
        *,
        strategy: StrategyType = "pooled_direct",
        horizon: int = 14,
        lags: Sequence[int] | None = None,
        rolling_windows: Sequence[int] = (3, 7),
        quantiles: Sequence[float] | None = None,
        estimator_kwargs: dict[str, Any] | None = None,
        name: str | None = None,
    ) -> None:
        self.estimator_kwargs = dict(estimator_kwargs) if estimator_kwargs else {}
        super().__init__(
            estimator=_PlaceholderEstimator(),
            strategy=strategy,
            horizon=horizon,
            lags=lags,
            rolling_windows=rolling_windows,
            quantiles=quantiles,
            name=name or f"{self._class_name}({strategy})",
        )

    def _fit(self, dataset: ForecastDataset) -> None:
        mod = require_optional_dependency(
            self._module_name, extra=self._extra_name, purpose=self._class_name
        )
        cls = getattr(mod, self._class_name)
        self.estimator = cls(**self.estimator_kwargs)
        super()._fit(dataset)


class _PlaceholderEstimator:
    """Placeholder before lazy GBDT import occurs."""


@register_model("lightgbm")
class LightGBMForecaster(_LazyGBDTForecaster):
    """LightGBM tabular forecaster (requires `lightgbm` extra)."""

    _module_name = "lightgbm"
    _class_name = "LGBMRegressor"

    def __init__(
        self,
        *,
        n_estimators: int = 200,
        learning_rate: float = 0.05,
        num_leaves: int = 31,
        strategy: StrategyType = "pooled_direct",
        horizon: int = 14,
        lags: Sequence[int] | None = None,
        rolling_windows: Sequence[int] = (3, 7),
        quantiles: Sequence[float] | None = None,
        random_state: int = 42,
        name: str | None = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.random_state = random_state
        super().__init__(
            strategy=strategy,
            horizon=horizon,
            lags=lags,
            rolling_windows=rolling_windows,
            quantiles=quantiles,
            estimator_kwargs={
                "n_estimators": n_estimators,
                "learning_rate": learning_rate,
                "num_leaves": num_leaves,
                "random_state": random_state,
                "verbosity": -1,
            },
            name=name or f"LightGBM({strategy})",
        )


@register_model("xgboost")
class XGBoostForecaster(_LazyGBDTForecaster):
    """XGBoost tabular forecaster (requires `xgboost` extra)."""

    _module_name = "xgboost"
    _class_name = "XGBRegressor"

    def __init__(
        self,
        *,
        n_estimators: int = 200,
        learning_rate: float = 0.05,
        max_depth: int = 6,
        strategy: StrategyType = "pooled_direct",
        horizon: int = 14,
        lags: Sequence[int] | None = None,
        rolling_windows: Sequence[int] = (3, 7),
        quantiles: Sequence[float] | None = None,
        random_state: int = 42,
        name: str | None = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.random_state = random_state
        super().__init__(
            strategy=strategy,
            horizon=horizon,
            lags=lags,
            rolling_windows=rolling_windows,
            quantiles=quantiles,
            estimator_kwargs={
                "n_estimators": n_estimators,
                "learning_rate": learning_rate,
                "max_depth": max_depth,
                "random_state": random_state,
                "verbosity": 0,
            },
            name=name or f"XGBoost({strategy})",
        )


@register_model("catboost")
class CatBoostForecaster(_LazyGBDTForecaster):
    """CatBoost tabular forecaster (requires `catboost` extra)."""

    _module_name = "catboost"
    _class_name = "CatBoostRegressor"

    def __init__(
        self,
        *,
        iterations: int = 300,
        learning_rate: float = 0.06,
        depth: int = 6,
        strategy: StrategyType = "pooled_direct",
        horizon: int = 14,
        lags: Sequence[int] | None = None,
        rolling_windows: Sequence[int] = (3, 7),
        quantiles: Sequence[float] | None = None,
        random_seed: int = 42,
        name: str | None = None,
    ) -> None:
        self.iterations = iterations
        self.learning_rate = learning_rate
        self.depth = depth
        self.random_seed = random_seed
        super().__init__(
            strategy=strategy,
            horizon=horizon,
            lags=lags,
            rolling_windows=rolling_windows,
            quantiles=quantiles,
            estimator_kwargs={
                "iterations": iterations,
                "learning_rate": learning_rate,
                "depth": depth,
                "random_seed": random_seed,
                "verbose": 0,
            },
            name=name or f"CatBoost({strategy})",
        )
