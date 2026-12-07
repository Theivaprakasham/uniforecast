"""AutoForecaster: capability-aware model selection, calibration, and top-K ensembling."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any, Literal

import pandas as pd

from uniforecast._compat import is_optional_available
from uniforecast.calibration import (
    BaseCalibrator,
    ConformalizedQuantileRegression,
    SplitConformalCalibrator,
)
from uniforecast.data.dataset import ForecastDataset
from uniforecast.data.result import ForecastResult
from uniforecast.data.splits import RollingOriginCV
from uniforecast.exceptions import DataValidationError, NotFittedError
from uniforecast.metrics.base import MetricRegistry, evaluate
from uniforecast.models.base import BaseForecaster
from uniforecast.models.dl import DLinearForecaster, NLinearForecaster
from uniforecast.models.ensemble import EnsembleForecaster
from uniforecast.models.ml import (
    CatBoostForecaster,
    HistGBForecaster,
    LightGBMForecaster,
    RandomForestForecaster,
    RidgeForecaster,
    XGBoostForecaster,
)
from uniforecast.models.statistical import (
    FourierRegressionForecaster,
    HoltWintersForecaster,
    NaiveForecaster,
    SeasonalNaiveForecaster,
    SimpleExponentialSmoothing,
    ThetaForecaster,
    VARForecaster,
)


class AutoForecaster:
    """Automatic time-series model selection, ensembling, and conformal calibration.

    Evaluates a preset (or user-provided) portfolio of heterogeneous models across
    chronological ``RollingOriginCV`` folds, selects the best model (or builds a
    weighted top-K ensemble), calibrates prediction intervals post-hoc, and refits
    on the full training dataset.
    """

    def __init__(
        self,
        horizon: int,
        *,
        preset: Literal["fast", "medium", "best_quality", "zero_shot"] = "medium",
        metric: str = "mae",
        n_windows: int = 2,
        step_size: int | None = None,
        calibrate: bool = True,
        ensemble_top_k: int = 3,
        models: Sequence[BaseForecaster] | None = None,
        extra_metrics: Sequence[str] = ("rmse", "smape", "peak_magnitude_abs_error"),
        random_state: int = 42,
    ) -> None:
        self.horizon = int(horizon)
        self.preset = preset
        self.metric = metric
        self.n_windows = int(n_windows)
        self.step_size = step_size
        self.calibrate = calibrate
        self.ensemble_top_k = int(ensemble_top_k)
        self.models = list(models) if models is not None else None
        self.extra_metrics = list(extra_metrics)
        self.random_state = int(random_state)

        self.leaderboard_: pd.DataFrame = pd.DataFrame()
        self.best_model_: BaseForecaster | None = None
        self.calibrator_: BaseCalibrator | None = None
        self.cv_predictions_: dict[str, ForecastResult] = {}
        self._train_dataset: ForecastDataset | None = None

    def _build_candidates(self, dataset: ForecastDataset) -> list[BaseForecaster]:
        if self.models is not None:
            return [m.clone() for m in self.models]

        seas = max(1, dataset.inferred_seasonality)
        h = self.horizon
        is_mv = dataset.schema.is_multivariate

        fast: list[BaseForecaster] = [
            NaiveForecaster(),
            SeasonalNaiveForecaster(season_length=seas),
            ThetaForecaster(season_length=seas),
            RidgeForecaster(strategy="pooled_direct", horizon=h),
            RidgeForecaster(strategy="recursive", horizon=h),
        ]
        if self.preset == "fast":
            return fast

        medium: list[BaseForecaster] = [
            *fast,
            SimpleExponentialSmoothing(),
            HoltWintersForecaster(season_length=seas),
            FourierRegressionForecaster(periods=(seas,)),
            HistGBForecaster(strategy="pooled_direct", horizon=h, random_state=self.random_state),
            HistGBForecaster(strategy="recursive", horizon=h, random_state=self.random_state),
            RandomForestForecaster(
                strategy="pooled_direct",
                horizon=h,
                n_estimators=60,
                random_state=self.random_state,
                n_jobs=1,
            ),
        ]
        if is_mv:
            medium.append(VARForecaster(maxlags=min(5, seas)))
        if is_optional_available("lightgbm"):
            medium.append(LightGBMForecaster(strategy="pooled_direct", horizon=h))
        if is_optional_available("xgboost"):
            medium.append(XGBoostForecaster(strategy="pooled_direct", horizon=h))
        if is_optional_available("catboost"):
            medium.append(CatBoostForecaster(strategy="pooled_direct", horizon=h, iterations=150))
        if is_optional_available("torch"):
            min_len = min(len(grp) for _, grp in dataset.to_pandas().groupby(dataset.schema.id_col))
            in_sz = min(max(7, 2 * seas), max(4, min_len - h - 2))
            if min_len >= in_sz + h:
                medium.append(NLinearForecaster(input_size=in_sz, horizon=h, epochs=25))

        if self.preset == "medium":
            return medium

        if self.preset == "zero_shot":
            zero_shot: list[BaseForecaster] = [
                NaiveForecaster(),
                SeasonalNaiveForecaster(season_length=seas),
                ThetaForecaster(season_length=seas),
            ]
            if is_optional_available("chronos"):
                from uniforecast.models.foundation import ChronosForecaster

                zero_shot.append(ChronosForecaster())
            if is_optional_available("timesfm"):
                from uniforecast.models.foundation import TimesFMForecaster

                zero_shot.append(TimesFMForecaster())
            return zero_shot

        # best_quality
        best: list[BaseForecaster] = [
            *medium,
            HistGBForecaster(strategy="direct", horizon=h, random_state=self.random_state),
            HistGBForecaster(strategy="multi_output", horizon=h, random_state=self.random_state),
            HistGBForecaster(strategy="dirrec", horizon=h, random_state=self.random_state),
        ]
        if is_optional_available("torch"):
            min_len = min(len(grp) for _, grp in dataset.to_pandas().groupby(dataset.schema.id_col))
            in_sz = min(max(7, 2 * seas), max(4, min_len - h - 2))
            if min_len >= in_sz + h:
                best.append(DLinearForecaster(input_size=in_sz, horizon=h, epochs=30))
        return best

    def _is_compatible(self, model: BaseForecaster, dataset: ForecastDataset) -> bool:
        caps = model.capabilities
        if dataset.schema.is_multivariate and not caps.multivariate:
            return False
        return not (not dataset.schema.is_multivariate and not caps.univariate)

    def fit(self, dataset: ForecastDataset) -> AutoForecaster:
        """Evaluate candidates via RollingOriginCV, select/ensemble best, calibrate, and refit."""
        self._train_dataset = dataset
        spec = MetricRegistry.get(self.metric)
        min_len = min(len(grp) for _, grp in dataset.to_pandas().groupby(dataset.schema.id_col))
        # Adjust n_windows gracefully if series are short
        max_windows = max(1, (min_len - self.horizon - 4) // max(1, self.step_size or self.horizon))
        n_win = min(self.n_windows, max_windows)
        cv = RollingOriginCV(
            horizon=self.horizon,
            n_windows=n_win,
            step_size=self.step_size,
            min_train_size=max(4, min_len - n_win * self.horizon - 2),
        )

        candidates = [c for c in self._build_candidates(dataset) if self._is_compatible(c, dataset)]
        if not candidates:
            raise DataValidationError("No compatible candidate models found for dataset schema.")

        folds = list(cv.split(dataset))
        act_all = pd.concat([f.test.to_pandas() for f in folds], ignore_index=True)
        eval_metrics = list(dict.fromkeys([self.metric, *self.extra_metrics]))

        lb_rows: list[dict[str, Any]] = []
        valid_models: dict[str, BaseForecaster] = {}
        self.cv_predictions_ = {}

        for cand in candidates:
            t0 = time.perf_counter()
            try:
                fold_preds = []
                for f in folds:
                    m_fold = cand.clone()
                    m_fold.fit(f.train)
                    pred = m_fold.predict(
                        h=self.horizon,
                        future_df=f.test.future_df,
                        quantiles=[0.1, 0.5, 0.9] if cand.capabilities.supports_quantiles else None,
                    )
                    p_df = pred.to_pandas()
                    p_df["fold_id"] = f.fold_id
                    fold_preds.append(
                        ForecastResult(df=p_df, model_name=cand.name, horizon=self.horizon)
                    )
                elapsed = time.perf_counter() - t0
                oof = ForecastResult.concat(fold_preds)
                self.cv_predictions_[cand.name] = oof
                valid_models[cand.name] = cand

                ev = evaluate(
                    act_all,
                    oof,
                    metrics=eval_metrics,
                    train_df=dataset,
                    seasonality=dataset.inferred_seasonality,
                    schema=dataset.schema,
                )
                row: dict[str, Any] = {
                    "model": cand.name,
                    "family": cand.family.value,
                    "cv_time_s": elapsed,
                }
                for m_name in eval_metrics:
                    row[m_name] = float(ev[m_name].mean())
                row["status"] = "ok"
                lb_rows.append(row)
            except Exception as exc:
                lb_rows.append(
                    {
                        "model": cand.name,
                        "family": cand.family.value,
                        "cv_time_s": time.perf_counter() - t0,
                        self.metric: float("nan"),
                        "status": f"failed: {type(exc).__name__}",
                    }
                )

        lb = pd.DataFrame(lb_rows)
        ok_lb = lb[lb["status"] == "ok"].sort_values(
            self.metric, ascending=not spec.greater_is_better
        )
        if ok_lb.empty:
            raise DataValidationError(f"All AutoForecaster candidates failed: {lb.to_dict()}")

        fail_lb = lb[lb["status"] != "ok"]
        self.leaderboard_ = pd.concat([ok_lb, fail_lb], ignore_index=True)

        ranked_names = ok_lb["model"].tolist()
        best_name = ranked_names[0]
        best_score = float(ok_lb[self.metric].iloc[0])
        chosen_model: BaseForecaster = valid_models[best_name].clone()
        chosen_oof: ForecastResult = self.cv_predictions_[best_name]

        # Optional top-K inverse-error ensemble on OOF predictions
        if self.ensemble_top_k >= 2 and len(ranked_names) >= 2:
            top_names = ranked_names[: min(self.ensemble_top_k, len(ranked_names))]
            top_models = [valid_models[n].clone() for n in top_names]
            ens = EnsembleForecaster(
                models=top_models,
                method="inverse_error",
                cv=cv,
                horizon=self.horizon,
                name=f"AutoEnsemble(top_{len(top_names)})",
            )
            try:
                ens_oof = ens.cross_validate(dataset, cv)
                ens_ev = evaluate(
                    act_all,
                    ens_oof,
                    metrics=eval_metrics,
                    train_df=dataset,
                    seasonality=dataset.inferred_seasonality,
                    schema=dataset.schema,
                )
                ens_score = float(ens_ev[self.metric].mean())
                improves = (
                    (ens_score > best_score) if spec.greater_is_better else (ens_score < best_score)
                )
                ens_row: dict[str, Any] = {
                    "model": ens.name,
                    "family": ens.family.value,
                    "cv_time_s": float("nan"),
                    "status": "ok",
                }
                for m_name in eval_metrics:
                    ens_row[m_name] = float(ens_ev[m_name].mean())
                self.leaderboard_ = (
                    pd.concat([self.leaderboard_, pd.DataFrame([ens_row])], ignore_index=True)
                    .sort_values(
                        self.metric, ascending=not spec.greater_is_better, na_position="last"
                    )
                    .reset_index(drop=True)
                )
                if improves:
                    chosen_model = ens
                    chosen_oof = ens_oof
            except Exception:
                pass

        # Fit optional conformal calibrator on chosen model's OOF predictions
        if self.calibrate:
            has_quantiles = len(chosen_oof.quantile_cols) >= 2
            calibrator: BaseCalibrator = (
                ConformalizedQuantileRegression(grouping="horizon")
                if has_quantiles
                else SplitConformalCalibrator(grouping="horizon")
            )
            calibrator.fit(act_all, chosen_oof, schema=dataset.schema)
            self.calibrator_ = calibrator
        else:
            self.calibrator_ = None

        # Refit final winning model on full dataset
        chosen_model.fit(dataset)
        self.best_model_ = chosen_model
        return self

    def predict(
        self,
        h: int | None = None,
        *,
        dataset: ForecastDataset | None = None,
        future_df: pd.DataFrame | None = None,
        levels: Sequence[int | float] | None = (80, 95),
        quantiles: Sequence[float] | None = None,
    ) -> ForecastResult:
        """Predict with the selected best model and apply fitted conformal calibration."""
        if self.best_model_ is None:
            raise NotFittedError("AutoForecaster must be fitted before calling predict().")
        eff_h = int(h) if h is not None else self.horizon
        pred = self.best_model_.predict(
            h=eff_h,
            dataset=dataset,
            future_df=future_df,
            levels=levels,
            quantiles=quantiles,
        )
        if self.calibrator_ is not None and self.calibrator_.is_fitted and levels:
            pred = self.calibrator_.calibrate(pred, levels=levels, quantiles=quantiles)
        return pred
