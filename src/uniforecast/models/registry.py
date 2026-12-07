"""Global model registry for discovery, AutoML selection, and user extensions."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar

from uniforecast.exceptions import DataValidationError
from uniforecast.models.base import BaseForecaster, ModelFamily


class ModelRegistry:
    """Singleton registry mapping canonical model names to forecaster classes."""

    _models: ClassVar[dict[str, type[BaseForecaster]]] = {}

    @classmethod
    def register(cls, name: str, model_cls: type[BaseForecaster]) -> None:
        """Register a forecaster class under ``name``."""
        cls._models[name.lower()] = model_cls

    @classmethod
    def get(cls, name: str, **kwargs: Any) -> BaseForecaster:
        """Instantiate a registered forecaster by name."""
        key = name.lower()
        if key not in cls._models:
            raise DataValidationError(
                f"Model '{name}' is not registered. Available: {sorted(cls._models)}."
            )
        return cls._models[key](**kwargs)

    @classmethod
    def list_models(
        cls,
        *,
        family: ModelFamily | str | None = None,
        multivariate: bool | None = None,
        supports_future_covariates: bool | None = None,
        supports_past_covariates: bool | None = None,
        supports_static: bool | None = None,
        zero_shot: bool | None = None,
    ) -> list[str]:
        """List registered model names matching optional capability filters."""
        target_family = ModelFamily(family) if family is not None else None
        matched: list[str] = []
        for key, model_cls in sorted(cls._models.items()):
            if target_family is not None and model_cls.family != target_family:
                continue
            caps = model_cls.capabilities
            if multivariate is not None and caps.multivariate != multivariate:
                continue
            if (
                supports_future_covariates is not None
                and caps.supports_future_covariates != supports_future_covariates
            ):
                continue
            if (
                supports_past_covariates is not None
                and caps.supports_past_covariates != supports_past_covariates
            ):
                continue
            if supports_static is not None and caps.supports_static != supports_static:
                continue
            if zero_shot is not None and caps.zero_shot != zero_shot:
                continue
            matched.append(key)
        return matched


def register_model(name: str) -> Callable[[type[BaseForecaster]], type[BaseForecaster]]:
    """Decorator to register a `BaseForecaster` subclass in `ModelRegistry`."""

    def _decorator(cls: type[BaseForecaster]) -> type[BaseForecaster]:
        ModelRegistry.register(name, cls)
        return cls

    return _decorator


def get_model(name: str, **kwargs: Any) -> BaseForecaster:
    """Convenience helper to instantiate a registered model."""
    return ModelRegistry.get(name, **kwargs)


def list_models(**filters: Any) -> list[str]:
    """Convenience helper to list registered models with capability filters."""
    return ModelRegistry.list_models(**filters)
