"""Leakage-safe chronological train/val/test splitters and rolling-origin CV."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Literal

import pandas as pd

from uniforecast.data.dataset import ForecastDataset
from uniforecast.exceptions import DataValidationError, LeakageError


@dataclass(frozen=True)
class SplitResult:
    """Result of a chronological split into train, optional val, and test ForecastDatasets."""

    train: ForecastDataset
    val: ForecastDataset | None
    test: ForecastDataset


@dataclass(frozen=True)
class CVFold:
    """Single fold yielded by `RollingOriginCV`."""

    fold_id: int
    train: ForecastDataset
    test: ForecastDataset
    cutoffs: dict[Any, Any]


def _build_fold_datasets(
    dataset: ForecastDataset,
    train_frames: list[pd.DataFrame],
    test_frames: list[pd.DataFrame],
) -> tuple[ForecastDataset, ForecastDataset]:
    """Build strictly leakage-safe train & test ForecastDatasets from per-series slices."""
    schema = dataset.schema
    id_col = schema.id_col
    time_col = schema.time_col

    train_df = pd.concat(train_frames, ignore_index=True)
    test_df = pd.concat(test_frames, ignore_index=True)

    # Assert strict chronological ordering (train max < test min per series)
    train_max = train_df.groupby(id_col)[time_col].max()
    test_min = test_df.groupby(id_col)[time_col].min()
    for sid in train_max.index:
        if sid in test_min.index and train_max[sid] >= test_min[sid]:
            raise LeakageError(
                f"Chronological leakage detected for series '{sid}': "
                f"train max ({train_max[sid]}) >= test min ({test_min[sid]})."
            )

    # Train future_df must NOT leak past cutoff if only historical covariates are allowed,
    # while test future_df contains known future covariates across history + test horizon.
    train_future: pd.DataFrame | None = None
    test_future: pd.DataFrame | None = None
    if schema.future_covariates:
        cov_cols = [id_col, time_col, *schema.future_covariates]
        base_futr = dataset.future_df
        if base_futr is not None:
            # Restrict train future_df up to max train timestamp per series
            merged_train = base_futr.merge(
                train_max.rename("_max_t").reset_index(), on=id_col, how="inner"
            )
            train_future = merged_train.loc[
                merged_train[time_col] <= merged_train["_max_t"], cov_cols
            ].copy()

            test_max = test_df.groupby(id_col)[time_col].max()
            merged_test = base_futr.merge(
                test_max.rename("_max_t").reset_index(), on=id_col, how="inner"
            )
            test_future = merged_test.loc[
                merged_test[time_col] <= merged_test["_max_t"], cov_cols
            ].copy()
        else:
            # Build future_df for test horizon directly from the test slice
            train_future = train_df[cov_cols].copy()
            test_future = test_df[cov_cols].copy()

    train_ds = ForecastDataset(
        train_df,
        schema=schema,
        static_df=dataset.static_df,
        future_df=train_future,
        validate=False,
    )
    test_ds = ForecastDataset(
        test_df,
        schema=schema,
        static_df=dataset.static_df,
        future_df=test_future,
        validate=False,
    )
    return train_ds, test_ds


class ChronologicalSplitter:
    """Split each series chronologically into `(train, [val], test)` with optional embargo gap."""

    def __init__(
        self,
        test_size: int | float,
        *,
        val_size: int | float | None = None,
        gap: int = 0,
    ) -> None:
        if gap < 0:
            raise DataValidationError("`gap` must be >= 0.")
        self.test_size = test_size
        self.val_size = val_size
        self.gap = gap

    @staticmethod
    def _resolve_len(n: int, size: int | float, name: str) -> int:
        if isinstance(size, float):
            if not (0.0 < size < 1.0):
                raise DataValidationError(f"Fractional `{name}` must be in (0, 1), got {size}.")
            return max(1, round(n * size))
        if size <= 0:
            raise DataValidationError(f"Integer `{name}` must be > 0, got {size}.")
        return int(size)

    def split(self, dataset: ForecastDataset) -> SplitResult:
        """Perform per-series chronological splitting."""
        raw = dataset.to_pandas()
        id_col = dataset.schema.id_col

        train_parts: list[pd.DataFrame] = []
        val_parts: list[pd.DataFrame] = []
        test_parts: list[pd.DataFrame] = []

        for sid, grp in raw.groupby(id_col, sort=False):
            n = len(grp)
            n_test = self._resolve_len(n, self.test_size, "test_size")
            n_val = (
                self._resolve_len(n, self.val_size, "val_size") if self.val_size is not None else 0
            )
            min_required = n_test + n_val + (2 * self.gap if n_val > 0 else self.gap) + 1
            if n < min_required:
                raise DataValidationError(
                    f"Series '{sid}' has length {n}, insufficient for split requiring >= {min_required}."
                )

            test_start = n - n_test
            test_slice = grp.iloc[test_start:].copy()
            test_parts.append(test_slice)

            if n_val > 0:
                val_end = test_start - self.gap
                val_start = val_end - n_val
                val_parts.append(grp.iloc[val_start:val_end].copy())
                train_end = val_start - self.gap
            else:
                train_end = test_start - self.gap

            train_parts.append(grp.iloc[:train_end].copy())

        train_ds, test_ds = _build_fold_datasets(dataset, train_parts, test_parts)
        val_ds: ForecastDataset | None = None
        if val_parts:
            _, val_ds = _build_fold_datasets(dataset, train_parts, val_parts)
        return SplitResult(train=train_ds, val=val_ds, test=test_ds)


class RollingOriginCV:
    """Expanding or sliding rolling-origin chronological cross-validation."""

    def __init__(
        self,
        horizon: int,
        *,
        n_windows: int = 3,
        step_size: int | None = None,
        mode: Literal["expanding", "sliding"] = "expanding",
        max_train_size: int | None = None,
        min_train_size: int = 5,
        gap: int = 0,
    ) -> None:
        if horizon <= 0:
            raise DataValidationError("`horizon` must be > 0.")
        if n_windows <= 0:
            raise DataValidationError("`n_windows` must be > 0.")
        if mode not in {"expanding", "sliding"}:
            raise DataValidationError("`mode` must be 'expanding' or 'sliding'.")
        if min_train_size <= 0:
            raise DataValidationError("`min_train_size` must be > 0.")
        if gap < 0:
            raise DataValidationError("`gap` must be >= 0.")

        self.horizon = horizon
        self.n_windows = n_windows
        self.step_size = step_size if step_size is not None else horizon
        self.mode = mode
        self.max_train_size = max_train_size
        self.min_train_size = min_train_size
        self.gap = gap

    def split(self, dataset: ForecastDataset) -> Iterator[CVFold]:
        """Yield chronological `CVFold` objects from earliest to latest origin."""
        raw = dataset.to_pandas()
        id_col = dataset.schema.id_col
        time_col = dataset.schema.time_col

        groups = {sid: grp.reset_index(drop=True) for sid, grp in raw.groupby(id_col, sort=False)}
        min_len = min(len(g) for g in groups.values())
        needed = (
            self.min_train_size + self.gap + self.horizon + (self.n_windows - 1) * self.step_size
        )
        if min_len < needed:
            raise DataValidationError(
                f"Shortest series has length {min_len}, but RollingOriginCV requires >= {needed} "
                f"(min_train_size={self.min_train_size}, gap={self.gap}, "
                f"horizon={self.horizon}, n_windows={self.n_windows}, step_size={self.step_size})."
            )

        for fold_idx in range(self.n_windows):
            # Walk forward chronologically: fold 0 is earliest, fold n_windows-1 ends at end of series
            offset_from_end = (self.n_windows - 1 - fold_idx) * self.step_size
            train_parts: list[pd.DataFrame] = []
            test_parts: list[pd.DataFrame] = []
            cutoffs: dict[Any, Any] = {}

            for sid, grp in groups.items():
                n = len(grp)
                test_end = n - offset_from_end
                test_start = test_end - self.horizon
                train_end = test_start - self.gap

                if self.mode == "sliding" and self.max_train_size is not None:
                    train_start = max(0, train_end - self.max_train_size)
                elif self.max_train_size is not None and self.mode == "expanding":
                    train_start = 0
                else:
                    train_start = 0

                tr = grp.iloc[train_start:train_end].copy()
                te = grp.iloc[test_start:test_end].copy()
                cutoffs[sid] = tr[time_col].iloc[-1]
                train_parts.append(tr)
                test_parts.append(te)

            train_ds, test_ds = _build_fold_datasets(dataset, train_parts, test_parts)
            yield CVFold(fold_id=fold_idx, train=train_ds, test=test_ds, cutoffs=cutoffs)

    def get_fold_boundaries(self, dataset: ForecastDataset) -> list[dict[str, Any]]:
        """Return summary boundary metadata for plotting CV windows."""
        rows = []
        id_col = dataset.schema.id_col
        time_col = dataset.schema.time_col
        first_sid = dataset.series_ids[0]
        for fold in self.split(dataset):
            tr_df = fold.train.to_pandas()
            te_df = fold.test.to_pandas()
            tr_s = tr_df[tr_df[id_col] == first_sid][time_col]
            te_s = te_df[te_df[id_col] == first_sid][time_col]
            rows.append(
                {
                    "fold_id": fold.fold_id,
                    "train_start": tr_s.iloc[0],
                    "train_end": tr_s.iloc[-1],
                    "test_start": te_s.iloc[0],
                    "test_end": te_s.iloc[-1],
                }
            )
        return rows
