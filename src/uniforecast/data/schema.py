"""Schema specification for unified time-series forecasting datasets."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from uniforecast._compat import normalize_freq_alias
from uniforecast.exceptions import DataValidationError


@dataclass(frozen=True)
class ForecastSchema:
    """Declarative schema describing a panel or single-series forecasting dataset.

    Attributes:
        id_col: Column identifying each time series (default ``"unique_id"``).
        time_col: Timestamp or integer step column (default ``"ds"``).
        target_col: Target column name (univariate) or list of target names (multivariate).
        static_features: Time-invariant feature column names per series.
        past_covariates: Dynamic covariates observed only up to the forecast origin.
        future_covariates: Dynamic covariates known across both history and horizon.
        freq: Optional pandas frequency string (e.g., ``"D"``, ``"h"``, ``"ME"``).
    """

    id_col: str = "unique_id"
    time_col: str = "ds"
    target_col: str | list[str] = "y"
    static_features: list[str] = field(default_factory=list)
    past_covariates: list[str] = field(default_factory=list)
    future_covariates: list[str] = field(default_factory=list)
    freq: str | None = None

    def __post_init__(self) -> None:
        if not self.id_col:
            raise DataValidationError("`id_col` must be a non-empty string.")
        if not self.time_col:
            raise DataValidationError("`time_col` must be a non-empty string.")
        if isinstance(self.target_col, str):
            if not self.target_col:
                raise DataValidationError("`target_col` must be a non-empty string.")
        else:
            targets = list(self.target_col)
            if not targets:
                raise DataValidationError("`target_col` list must not be empty.")
            if len(set(targets)) != len(targets):
                raise DataValidationError("`target_col` contains duplicate target names.")
            object.__setattr__(self, "target_col", targets)

        object.__setattr__(self, "static_features", list(dict.fromkeys(self.static_features)))
        object.__setattr__(self, "past_covariates", list(dict.fromkeys(self.past_covariates)))
        object.__setattr__(self, "future_covariates", list(dict.fromkeys(self.future_covariates)))
        if self.freq is not None:
            object.__setattr__(self, "freq", normalize_freq_alias(self.freq))

        reserved = {self.id_col, self.time_col, *self.target_cols}
        for group_name, cols in [
            ("static_features", self.static_features),
            ("past_covariates", self.past_covariates),
            ("future_covariates", self.future_covariates),
        ]:
            overlap = reserved.intersection(cols)
            if overlap:
                raise DataValidationError(
                    f"`{group_name}` overlaps with reserved id/time/target columns: {sorted(overlap)}"
                )

        past_future_overlap = set(self.past_covariates).intersection(self.future_covariates)
        if past_future_overlap:
            raise DataValidationError(
                "Columns cannot be both `past_covariates` and `future_covariates`: "
                f"{sorted(past_future_overlap)}"
            )

    @property
    def target_cols(self) -> list[str]:
        """Return target columns as a list even for univariate schemas."""
        if isinstance(self.target_col, str):
            return [self.target_col]
        return list(self.target_col)

    @property
    def primary_target(self) -> str:
        """Return the first (or sole) target column name."""
        return self.target_cols[0]

    @property
    def is_multivariate(self) -> bool:
        """Return True if the schema defines multiple target series per entity."""
        return len(self.target_cols) > 1

    @property
    def has_static(self) -> bool:
        """Return True if static features are declared."""
        return bool(self.static_features)

    @property
    def has_past_covariates(self) -> bool:
        """Return True if past-only covariates are declared."""
        return bool(self.past_covariates)

    @property
    def has_future_covariates(self) -> bool:
        """Return True if known future covariates are declared."""
        return bool(self.future_covariates)

    @property
    def has_covariates(self) -> bool:
        """Return True if any static, past, or future covariates are declared."""
        return self.has_static or self.has_past_covariates or self.has_future_covariates

    @property
    def dynamic_covariates(self) -> list[str]:
        """Return all dynamic (past + future) covariate column names."""
        return [*self.past_covariates, *self.future_covariates]

    @property
    def all_covariates(self) -> list[str]:
        """Return all covariate column names (static + past + future)."""
        return [*self.static_features, *self.past_covariates, *self.future_covariates]

    def with_overrides(self, **kwargs: Any) -> ForecastSchema:
        """Return a new ForecastSchema with specified fields replaced."""
        return replace(self, **kwargs)

    def required_main_columns(self) -> list[str]:
        """Columns expected in the main historical DataFrame."""
        return [self.id_col, self.time_col, *self.target_cols]

    def validate_columns(
        self,
        columns: Sequence[str],
        *,
        static_columns: Sequence[str] | None = None,
        future_columns: Sequence[str] | None = None,
    ) -> None:
        """Validate that all declared schema columns exist in provided tables."""
        col_set = set(columns)
        missing_main = [c for c in self.required_main_columns() if c not in col_set]
        if missing_main:
            raise DataValidationError(f"Missing required columns in main data: {missing_main}")

        missing_past = [c for c in self.past_covariates if c not in col_set]
        if missing_past:
            raise DataValidationError(f"Missing `past_covariates` in main data: {missing_past}")

        future_set = set(future_columns) if future_columns is not None else set()
        for col in self.future_covariates:
            if col not in col_set and col not in future_set:
                raise DataValidationError(
                    f"Future covariate '{col}' not found in main data or `future_df`."
                )

        static_set = set(static_columns) if static_columns is not None else set()
        for col in self.static_features:
            if col not in col_set and col not in static_set:
                raise DataValidationError(
                    f"Static feature '{col}' not found in main data or `static_df`."
                )
