"""Custom exception hierarchy for uniforecast."""

from __future__ import annotations


class UniforecastError(Exception):
    """Base exception for all uniforecast errors."""


class MissingDependencyError(UniforecastError, ImportError):
    """Raised when an optional dependency required for a feature is not installed."""

    def __init__(self, package: str, extra: str | None = None, purpose: str | None = None) -> None:
        self.package = package
        self.extra = extra
        hint = f"uniforecast[{extra}]" if extra else package
        reason = f" for {purpose}" if purpose else ""
        message = (
            f"Optional package '{package}' is required{reason} but is not installed. "
            f"Install it with: `uv add {hint}` or `pip install {hint}`."
        )
        super().__init__(message)


class DataValidationError(UniforecastError, ValueError):
    """Raised when input time-series data violates schema or integrity constraints."""


class LeakageError(UniforecastError, ValueError):
    """Raised when a temporal split, feature, or covariate would leak future information."""


class NotFittedError(UniforecastError, RuntimeError):
    """Raised when predict/transform/calibrate is called before fitting."""


class IncompatibleModelError(UniforecastError, ValueError):
    """Raised when a model lacks required capabilities for the dataset or task."""
