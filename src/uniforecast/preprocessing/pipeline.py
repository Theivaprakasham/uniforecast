"""Leakage-safe forecasting pipeline combining transformers, forecaster, and calibrator."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from typing import Any

import pandas as pd

from uniforecast.data.dataset import ForecastDataset
from uniforecast.data.result import ForecastResult
from uniforecast.data.splits import RollingOriginCV
from uniforecast.exceptions import NotFittedError
from uniforecast.preprocessing.base import BaseTransformer


class ForecastPipeline:
    """End-to-end leakage-safe pipeline: `[transformers] -> forecaster -> [calibrator]`.

    Transformers are fitted exclusively on training data during ``fit()``. On ``predict()``,
    forecasts are automatically inverse-transformed back to the original target scale before
    optional post-hoc calibration.
    """

    def __init__(
        self,
        forecaster: Any,
        *,
        transformers: Sequence[BaseTransformer] = (),
        calibrator: Any | None = None,
        calibration_cv: RollingOriginCV | None = None,
    ) -> None:
        self.transformers = list(transformers)
        self.forecaster = forecaster
        self.calibrator = calibrator
        self.calibration_cv = calibration_cv
        self._is_fitted: bool = False
        self._train_dataset: ForecastDataset | None = None

    def fit(self, dataset: ForecastDataset) -> ForecastPipeline:
        """Fit transformers strictly on ``dataset``, fit forecaster, and optionally calibrate."""
        cur = dataset
        for tr in self.transformers:
            cur = tr.fit_transform(cur)

        self.forecaster.fit(cur)
        self._train_dataset = dataset

        if self.calibrator is not None and self.calibration_cv is not None:
            cv_actuals: list[pd.DataFrame] = []
            cv_preds: list[ForecastResult] = []
            for fold in self.calibration_cv.split(dataset):
                # Refit transformers + cloned forecaster per fold to prevent leakage
                fold_tr_ds = fold.train
                fold_transformers = deepcopy(self.transformers)
                for tr in fold_transformers:
                    fold_tr_ds = tr.fit_transform(fold_tr_ds)

                fold_model = self.forecaster.clone()
                fold_model.fit(fold_tr_ds)
                fold_future = fold.test.future_df
                if fold_future is not None:
                    for tr in fold_transformers:
                        fold_future = tr.transform_future_df(fold_future, dataset.schema)
                pred = fold_model.predict(
                    h=self.calibration_cv.horizon,
                    future_df=fold_future,
                )
                for tr in reversed(fold_transformers):
                    pred = tr.inverse_transform_result(pred)
                cv_preds.append(pred)
                cv_actuals.append(fold.test.to_pandas())

            # Re-fit transformers on full train after fold loop so pipeline state matches full train
            cur = dataset
            for tr in self.transformers:
                cur = tr.fit_transform(cur)
            self.forecaster.fit(cur)

            if cv_preds:
                combined_actuals = pd.concat(cv_actuals, ignore_index=True)
                combined_preds = ForecastResult.concat(cv_preds)
                self.calibrator.fit(combined_actuals, combined_preds, schema=dataset.schema)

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
        """Generate forecasts in original target units (with optional calibration)."""
        if not self._is_fitted:
            raise NotFittedError("ForecastPipeline must be fitted before calling predict().")

        transformed_input: ForecastDataset | None = None
        if dataset is not None:
            cur = dataset
            for tr in self.transformers:
                cur = tr.transform(cur)
            transformed_input = cur

        cur_future = future_df
        if cur_future is not None and self._train_dataset is not None:
            for tr in self.transformers:
                cur_future = tr.transform_future_df(cur_future, self._train_dataset.schema)

        result: ForecastResult = self.forecaster.predict(
            h=h,
            dataset=transformed_input,
            future_df=cur_future,
            levels=levels,
            quantiles=quantiles,
        )

        for tr in reversed(self.transformers):
            result = tr.inverse_transform_result(result)

        if self.calibrator is not None and getattr(self.calibrator, "is_fitted", False):
            result = self.calibrator.calibrate(result, levels=levels)

        return result
