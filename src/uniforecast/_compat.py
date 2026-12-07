"""Compatibility helpers: lazy optional imports and narwhals DataFrame conversion."""

from __future__ import annotations

import importlib
from typing import Any, cast

import narwhals as nw
import pandas as pd

from uniforecast.exceptions import DataValidationError, MissingDependencyError


def require_optional_dependency(
    module_name: str,
    *,
    extra: str | None = None,
    package_name: str | None = None,
    purpose: str | None = None,
) -> Any:
    """Import an optional module lazily or raise a helpful MissingDependencyError."""
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:
        pkg = package_name or module_name.split(".")[0]
        raise MissingDependencyError(pkg, extra=extra, purpose=purpose) from exc


def is_optional_available(module_name: str) -> bool:
    """Return True if an optional module can be imported."""
    try:
        importlib.import_module(module_name)
        return True
    except ImportError:
        return False


def to_pandas_df(df: Any) -> pd.DataFrame:
    """Convert a pandas, polars, or narwhals-compatible DataFrame into a pandas DataFrame copy."""
    if isinstance(df, pd.DataFrame):
        return df.copy()
    try:
        nw_df = nw.from_native(df, eager_only=True)
    except Exception as exc:
        raise DataValidationError(
            f"Unsupported DataFrame type '{type(df).__name__}'. Expected pandas or polars DataFrame."
        ) from exc
    try:
        return cast(pd.DataFrame, nw_df.to_pandas().copy())
    except ImportError:
        # Fallback when pyarrow is not installed alongside polars
        return pd.DataFrame(nw_df.to_dict(as_series=False))


def from_pandas_df(df: pd.DataFrame, backend: str = "pandas") -> Any:
    """Convert a pandas DataFrame to the requested backend ('pandas' or 'polars')."""
    if backend == "pandas":
        return df.copy()
    if backend == "polars":
        pl = require_optional_dependency("polars", extra="polars", purpose="Polars output")
        try:
            return pl.from_pandas(df)
        except ImportError:
            # Polars accepts None for nulls in Python sequences, including missing timestamps.
            values = df.astype(object).where(df.notna(), None)
            return pl.DataFrame(values.to_dict(orient="list"), infer_schema_length=None)
    raise DataValidationError(f"Unknown backend '{backend}'. Expected 'pandas' or 'polars'.")


def detect_dataframe_backend(df: Any) -> str:
    """Detect whether a DataFrame is pandas or polars."""
    if isinstance(df, pd.DataFrame):
        return "pandas"
    module_name = type(df).__module__
    if module_name.startswith("polars"):
        return "polars"
    try:
        nw_df = nw.from_native(df, eager_only=True)
        impl = str(nw_df.implementation).lower()
        if "polars" in impl:
            return "polars"
    except Exception:
        pass
    return "pandas"


def normalize_freq_alias(freq: str | None) -> str | None:
    """Normalize legacy pandas frequency aliases ('H', 'M', 'Q', 'Y') to pandas 2.2+ aliases."""
    if freq is None:
        return None
    mapping = {
        "H": "h",
        "T": "min",
        "S": "s",
        "L": "ms",
        "U": "us",
        "N": "ns",
        "M": "ME",
        "Q": "QE",
        "Y": "YE",
        "A": "YE",
        "BM": "BME",
        "BQ": "BQE",
        "BY": "BYE",
    }
    # Handle multiplier prefixes like "12H" or "2M"
    idx = 0
    while idx < len(freq) and freq[idx].isdigit():
        idx += 1
    prefix = freq[:idx]
    unit = freq[idx:]
    if unit in mapping:
        return f"{prefix}{mapping[unit]}"
    return freq


def infer_seasonality_from_freq(freq: str | None) -> int:
    """Infer sensible default seasonal period from a pandas frequency string."""
    if not freq:
        return 1
    norm = normalize_freq_alias(freq) or freq
    # Extract base unit without leading digits or anchored suffix
    idx = 0
    while idx < len(norm) and norm[idx].isdigit():
        idx += 1
    step = int(norm[:idx]) if idx > 0 else 1
    unit = norm[idx:].split("-")[0]
    base_map = {
        "h": 24,
        "min": 60,
        "s": 60,
        "D": 7,
        "B": 5,
        "W": 52,
        "ME": 12,
        "MS": 12,
        "BME": 12,
        "BMS": 12,
        "QE": 4,
        "QS": 4,
        "YE": 1,
        "YS": 1,
    }
    period = base_map.get(unit, 1)
    if period > 1 and step > 1 and period % step == 0:
        return max(1, period // step)
    return period
