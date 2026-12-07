"""Forecasting strategies registry and public exports."""

from __future__ import annotations

from uniforecast.exceptions import DataValidationError
from uniforecast.strategies.base import BaseStrategy, StrategyType
from uniforecast.strategies.direct import DirectStrategy
from uniforecast.strategies.dirrec import DirRecStrategy
from uniforecast.strategies.multi_output import MultiOutputStrategy
from uniforecast.strategies.pooled_direct import PooledDirectStrategy
from uniforecast.strategies.recursive import RecursiveStrategy

_STRATEGIES: dict[str, type[BaseStrategy]] = {
    "recursive": RecursiveStrategy,
    "direct": DirectStrategy,
    "pooled_direct": PooledDirectStrategy,
    "dirrec": DirRecStrategy,
    "multi_output": MultiOutputStrategy,
}


def get_strategy(name: str) -> BaseStrategy:
    """Instantiate a forecasting strategy by name."""
    key = name.lower()
    if key not in _STRATEGIES:
        raise DataValidationError(
            f"Unknown strategy '{name}'. Supported strategies: {sorted(_STRATEGIES)}."
        )
    return _STRATEGIES[key]()


__all__ = [
    "BaseStrategy",
    "DirRecStrategy",
    "DirectStrategy",
    "MultiOutputStrategy",
    "PooledDirectStrategy",
    "RecursiveStrategy",
    "StrategyType",
    "get_strategy",
]
