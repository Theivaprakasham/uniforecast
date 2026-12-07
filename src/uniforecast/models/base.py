"""Unified base forecaster interface and capability descriptors."""

from __future__ import annotations

import copy
import inspect
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from uniforecast.data.dataset import ForecastDataset
from uniforecast.data.result import ForecastResult
from uniforecast.exceptions import IncompatibleModelError, NotFittedError

if TYPE_CHECKING:
    from uniforecast.data.splits import RollingOriginCV


class ModelFamily(str, Enum):
    """Canonical model family taxonomy."""

    STATISTICAL = "statistical"
    ML = "ml"
    DEEP_LEARNING = "deep_learning"
    FOUNDATION = "foundation"
    ENSEMBLE = "ensemble"


@dataclass(frozen=True)
class ModelCapabilities:
    """Declares what data structures and forecast outputs a model supports."""

    univariate: bool = True
    multivariate: bool = False
    panel_global: bool = False
    supports_static: bool = False
    supports_past_covariates: bool = False
    supports_future_covariates: bool = False
    supports_probabilistic: bool = False
    supports_quantiles: bool = False
    zero_shot: bool = False
    requires_fixed_horizon: bool = False


class BaseForecaster(ABC):
    """Abstract base class implemented by all models and adapters in `uniforecast`."""

    family: ModelFamily = ModelFamily.STATISTICAL
    capabilities: ModelCapabilities = ModelCapabilities()

    def __init__(self, *, name: str | None = None) -> None:
        self._custom_name = name
        self._is_fitted: bool = False
        self._train_dataset: ForecastDataset | None = None

    @property
    def name(self) -> str:
        """Human-readable model identifier."""
        return self._custom_name or type(self).__name__

    @property
    def is_fitted(self) -> bool:
        """Return True after `fit()` has completed."""
        return self._is_fitted

    def _validate_dataset(self, dataset: ForecastDataset) -> None:
        schema = dataset.schema
        caps = self.capabilities
        if schema.is_multivariate and not caps.multivariate:
            raise IncompatibleModelError(
                f"{self.name} does not support multivariate targets ({schema.target_cols})."
            )
        if not schema.is_multivariate and not caps.univariate:
            raise IncompatibleModelError(f"{self.name} does not support univariate targets.")

    def _check_fitted(self) -> None:
        if not self._is_fitted or self._train_dataset is None:
            raise NotFittedError(f"{self.name} must be fitted before calling predict().")

    def fit(self, dataset: ForecastDataset) -> BaseForecaster:
        """Fit the forecaster on ``dataset``."""
        self._validate_dataset(dataset)
        self._fit(dataset)
        self._train_dataset = dataset
        self._is_fitted = True
        return self

    def predict(
        self,
        h: int,
        *,
        dataset: ForecastDataset | None = None,
        future_df: pd.DataFrame | None = None,
        levels: Sequence[int | float] | None = None,
        quantiles: Sequence[float] | None = None,
    ) -> ForecastResult:
        """Generate point (and optional quantile/interval) forecasts for ``h`` steps ahead."""
        self._check_fitted()
        context_ds = dataset if dataset is not None else self._train_dataset
        assert context_ds is not None
        return self._predict(
            h=h,
            dataset=context_ds,
            future_df=future_df,
            levels=list(levels) if levels is not None else None,
            quantiles=list(quantiles) if quantiles is not None else None,
        )

    def fit_predict(
        self,
        dataset: ForecastDataset,
        h: int,
        *,
        future_df: pd.DataFrame | None = None,
        levels: Sequence[int | float] | None = None,
        quantiles: Sequence[float] | None = None,
    ) -> ForecastResult:
        """Fit on ``dataset`` and predict ``h`` steps ahead."""
        self.fit(dataset)
        return self.predict(h=h, future_df=future_df, levels=levels, quantiles=quantiles)

    def cross_validate(
        self,
        dataset: ForecastDataset,
        cv: RollingOriginCV,
        *,
        levels: Sequence[int | float] | None = None,
        quantiles: Sequence[float] | None = None,
    ) -> ForecastResult:
        """Run leakage-safe rolling-origin cross-validation by cloning per fold."""
        fold_results: list[ForecastResult] = []
        for fold in cv.split(dataset):
            model = self.clone()
            model.fit(fold.train)
            pred = model.predict(
                h=cv.horizon,
                future_df=fold.test.future_df,
                levels=levels,
                quantiles=quantiles,
            )
            df_pred = pred.to_pandas()
            df_pred["fold_id"] = fold.fold_id
            fold_results.append(
                ForecastResult(
                    df=df_pred,
                    model_name=pred.model_name,
                    horizon=pred.horizon,
                    metadata={**pred.metadata, "fold_id": fold.fold_id},
                )
            )
        return ForecastResult.concat(fold_results)

    def get_params(self) -> dict[str, Any]:
        """Return constructor parameters via inspection (scikit-learn style)."""
        sig = inspect.signature(type(self).__init__)
        params: dict[str, Any] = {}
        for pname, param in sig.parameters.items():
            if pname == "self" or param.kind in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            ):
                continue
            if hasattr(self, pname):
                params[pname] = getattr(self, pname)
            elif pname == "name":
                params["name"] = self._custom_name
        return params

    def clone(self) -> BaseForecaster:
        """Return a fresh, unfitted copy of this forecaster with identical hyperparameters."""
        params = copy.deepcopy(self.get_params())
        try:
            return type(self)(**params)
        except TypeError:
            cloned = copy.deepcopy(self)
            cloned._is_fitted = False
            cloned._train_dataset = None
            return cloned

    @abstractmethod
    def _fit(self, dataset: ForecastDataset) -> None:
        """Subclass-specific fitting implementation."""

    @abstractmethod
    def _predict(
        self,
        h: int,
        dataset: ForecastDataset,
        future_df: pd.DataFrame | None,
        levels: list[int | float] | None,
        quantiles: list[float] | None,
    ) -> ForecastResult:
        """Subclass-specific prediction implementation."""

    def _build_forecast_result(
        self,
        dataset: ForecastDataset,
        h: int,
        point_preds: dict[tuple[Any, str], np.ndarray],
        *,
        std_preds: dict[tuple[Any, str], np.ndarray] | None = None,
        q_preds: dict[tuple[Any, str, float], np.ndarray] | None = None,
        future_df: pd.DataFrame | None = None,
        levels: Sequence[int | float] | None = None,
        quantiles: Sequence[float] | None = None,
    ) -> ForecastResult:
        """Convert prediction dictionaries into a canonical `ForecastResult`."""
        futr_grid = dataset.make_future_dataframe(
            h, future_df=future_df, require_future_covariates=False
        )
        id_col = dataset.schema.id_col
        time_col = dataset.schema.time_col
        raw_df = dataset.to_pandas()
        cutoffs = raw_df.groupby(id_col, sort=False)[time_col].max().to_dict()

        rows: list[dict[str, Any]] = []
        req_levels = list(levels) if levels is not None else []
        req_quantiles = list(quantiles) if quantiles is not None else []

        # Also preserve any q_preds levels already supplied
        if q_preds:
            existing_qs = sorted({k[2] for k in q_preds})
            for q in existing_qs:
                if q not in req_quantiles:
                    req_quantiles.append(q)
            req_quantiles = sorted(req_quantiles)

        for sid, grp in futr_grid.groupby(id_col, sort=False):
            ds_vals = grp[time_col].tolist()
            cutoff = cutoffs.get(sid, pd.NaT)
            for tgt in dataset.schema.target_cols:
                yhat_arr = np.asarray(point_preds[(sid, tgt)], dtype=float)
                std_arr = (
                    np.asarray(std_preds[(sid, tgt)], dtype=float)
                    if std_preds is not None and (sid, tgt) in std_preds
                    else None
                )
                for step_idx in range(h):
                    rec: dict[str, Any] = {
                        "unique_id": sid,
                        "ds": ds_vals[step_idx],
                        "target": tgt,
                        "yhat": float(yhat_arr[step_idx]),
                        "model": self.name,
                        "cutoff": cutoff,
                    }
                    # Add requested quantiles (from explicit q_preds or Gaussian std_arr)
                    for q in req_quantiles:
                        if q_preds is not None and (sid, tgt, q) in q_preds:
                            rec[f"q_{q}"] = float(q_preds[(sid, tgt, q)][step_idx])
                        elif std_arr is not None:
                            z = float(norm.ppf(q))
                            rec[f"q_{q}"] = float(yhat_arr[step_idx] + z * std_arr[step_idx])

                    # Add requested prediction intervals
                    for lvl in req_levels:
                        lvl_key = int(lvl) if float(lvl).is_integer() else lvl
                        alpha = 1.0 - float(lvl) / 100.0
                        q_lo = round(alpha / 2.0, 6)
                        q_hi = round(1.0 - alpha / 2.0, 6)
                        if (
                            q_preds is not None
                            and (sid, tgt, q_lo) in q_preds
                            and (sid, tgt, q_hi) in q_preds
                        ):
                            rec[f"yhat_lo_{lvl_key}"] = float(q_preds[(sid, tgt, q_lo)][step_idx])
                            rec[f"yhat_hi_{lvl_key}"] = float(q_preds[(sid, tgt, q_hi)][step_idx])
                        elif std_arr is not None:
                            z = float(norm.ppf(1.0 - alpha / 2.0))
                            rec[f"yhat_lo_{lvl_key}"] = float(
                                yhat_arr[step_idx] - z * std_arr[step_idx]
                            )
                            rec[f"yhat_hi_{lvl_key}"] = float(
                                yhat_arr[step_idx] + z * std_arr[step_idx]
                            )
                    rows.append(rec)

        return ForecastResult(df=pd.DataFrame(rows), model_name=self.name, horizon=h)
