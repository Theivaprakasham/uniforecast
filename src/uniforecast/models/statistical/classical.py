"""Native classical statistical forecasters: SES, Holt-Winters, Theta, Fourier, VAR."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import optimize
from sklearn.linear_model import Ridge

from uniforecast.data.dataset import ForecastDataset
from uniforecast.data.result import ForecastResult
from uniforecast.models.base import BaseForecaster, ModelCapabilities, ModelFamily
from uniforecast.models.registry import register_model


@register_model("ses")
class SimpleExponentialSmoothing(BaseForecaster):
    """Simple Exponential Smoothing (ETS(A,N,N)) fitted via SSE minimization."""

    family = ModelFamily.STATISTICAL
    capabilities = ModelCapabilities(
        univariate=True,
        multivariate=True,
        panel_global=False,
        supports_probabilistic=True,
        supports_quantiles=True,
    )

    def __init__(self, alpha: float | None = None, *, name: str | None = None) -> None:
        super().__init__(name=name)
        self.alpha = alpha
        self._state: dict[tuple[Any, str], tuple[float, float, float]] = {}

    @staticmethod
    def _run_ses(arr: np.ndarray, alpha: float) -> tuple[float, float]:
        level = float(arr[0])
        sse = 0.0
        for y in arr[1:]:
            err = float(y) - level
            sse += err * err
            level = alpha * float(y) + (1.0 - alpha) * level
        sigma = float(np.sqrt(sse / max(len(arr) - 1, 1)))
        return level, max(sigma, 1e-6)

    def _fit(self, dataset: ForecastDataset) -> None:
        df = dataset.to_pandas()
        id_col = dataset.schema.id_col
        self._state = {}
        for sid, grp in df.groupby(id_col, sort=False):
            for tgt in dataset.schema.target_cols:
                arr = grp[tgt].to_numpy(dtype=float)
                if self.alpha is not None:
                    best_alpha = float(np.clip(self.alpha, 0.01, 0.99))
                else:
                    res = optimize.minimize_scalar(
                        lambda a, y=arr: self._run_ses(y, a)[1],
                        bounds=(0.02, 0.98),
                        method="bounded",
                    )
                    best_alpha = float(res.x)
                level, sigma = self._run_ses(arr, best_alpha)
                self._state[(sid, tgt)] = (best_alpha, level, sigma)

    def _predict(
        self,
        h: int,
        dataset: ForecastDataset,
        future_df: pd.DataFrame | None,
        levels: list[int | float] | None,
        quantiles: list[float] | None,
    ) -> ForecastResult:
        point_preds: dict[tuple[Any, str], np.ndarray] = {}
        std_preds: dict[tuple[Any, str], np.ndarray] = {}
        for sid in dataset.series_ids:
            for tgt in dataset.schema.target_cols:
                alpha, level, sigma = self._state[(sid, tgt)]
                point_preds[(sid, tgt)] = np.full(h, level, dtype=float)
                steps = np.arange(h, dtype=float)
                std_preds[(sid, tgt)] = sigma * np.sqrt(1.0 + steps * (alpha**2))
        return self._build_forecast_result(
            dataset,
            h,
            point_preds,
            std_preds=std_preds,
            future_df=future_df,
            levels=levels,
            quantiles=quantiles,
        )


@register_model("holt_winters")
class HoltWintersForecaster(BaseForecaster):
    """Triple Exponential Smoothing (Holt-Winters) supporting additive/multiplicative seasonality."""

    family = ModelFamily.STATISTICAL
    capabilities = ModelCapabilities(
        univariate=True,
        multivariate=True,
        panel_global=False,
        supports_probabilistic=True,
        supports_quantiles=True,
    )

    def __init__(
        self,
        season_length: int = 7,
        *,
        seasonal: Literal["add", "mul", "none"] = "add",
        damped_trend: bool = True,
        name: str | None = None,
    ) -> None:
        super().__init__(name=name)
        self.season_length = max(1, int(season_length))
        self.seasonal = seasonal
        self.damped_trend = damped_trend
        self._state: dict[tuple[Any, str], dict[str, Any]] = {}

    def _fit_one(self, y: np.ndarray) -> dict[str, Any]:
        n = len(y)
        m = self.season_length
        use_seasonal = self.seasonal != "none" and m > 1 and n >= 2 * m
        is_mul = self.seasonal == "mul" and np.all(y > 0)

        def _simulate(params: np.ndarray) -> tuple[float, float, float, np.ndarray, float]:
            alpha, beta, gamma, phi = params
            if use_seasonal:
                init_l = float(np.mean(y[:m]))
                init_b = float((np.mean(y[m : 2 * m]) - init_l) / m)
                if is_mul:
                    season = np.maximum(y[:m] / max(init_l, 1e-6), 1e-3).copy()
                else:
                    season = (y[:m] - init_l).copy()
            else:
                init_l = float(y[0])
                init_b = float(y[1] - y[0]) if n > 1 else 0.0
                season = np.ones(1) if is_mul else np.zeros(1)

            lvl = init_l
            trend = init_b
            phi_eff = phi if self.damped_trend else 1.0
            sse = 0.0
            start = m if use_seasonal else 1
            for t in range(start, n):
                s_idx = t % m if use_seasonal else 0
                s_prev = season[s_idx]
                if use_seasonal:
                    yhat = (
                        (lvl + phi_eff * trend) * s_prev
                        if is_mul
                        else (lvl + phi_eff * trend + s_prev)
                    )
                else:
                    yhat = lvl + phi_eff * trend
                err = float(y[t]) - yhat
                sse += err * err

                if use_seasonal:
                    if is_mul:
                        new_lvl = alpha * (y[t] / max(s_prev, 1e-6)) + (1.0 - alpha) * (
                            lvl + phi_eff * trend
                        )
                        new_trend = beta * (new_lvl - lvl) + (1.0 - beta) * phi_eff * trend
                        season[s_idx] = gamma * (y[t] / max(new_lvl, 1e-6)) + (1.0 - gamma) * s_prev
                    else:
                        new_lvl = alpha * (y[t] - s_prev) + (1.0 - alpha) * (lvl + phi_eff * trend)
                        new_trend = beta * (new_lvl - lvl) + (1.0 - beta) * phi_eff * trend
                        season[s_idx] = gamma * (y[t] - new_lvl) + (1.0 - gamma) * s_prev
                else:
                    new_lvl = alpha * y[t] + (1.0 - alpha) * (lvl + phi_eff * trend)
                    new_trend = beta * (new_lvl - lvl) + (1.0 - beta) * phi_eff * trend
                lvl, trend = new_lvl, new_trend

            dof = max(n - start, 1)
            rmse = float(np.sqrt(sse / dof))
            return lvl, trend, phi_eff, season, max(rmse, 1e-6)

        init_p = np.array([0.3, 0.1, 0.2, 0.92])
        bounds = [(0.02, 0.95), (0.01, 0.5), (0.01, 0.8), (0.8, 0.99)]
        res = optimize.minimize(
            lambda p: _simulate(p)[4],
            x0=init_p,
            bounds=bounds,
            method="L-BFGS-B",
            options={"maxiter": 60},
        )
        lvl, trend, phi_eff, season, sigma = _simulate(res.x)
        return {
            "level": lvl,
            "trend": trend,
            "phi": phi_eff,
            "season": season,
            "use_seasonal": use_seasonal,
            "is_mul": is_mul,
            "m": m,
            "n": n,
            "sigma": sigma,
        }

    def _fit(self, dataset: ForecastDataset) -> None:
        df = dataset.to_pandas()
        id_col = dataset.schema.id_col
        self._state = {}
        for sid, grp in df.groupby(id_col, sort=False):
            for tgt in dataset.schema.target_cols:
                self._state[(sid, tgt)] = self._fit_one(grp[tgt].to_numpy(dtype=float))

    def _predict(
        self,
        h: int,
        dataset: ForecastDataset,
        future_df: pd.DataFrame | None,
        levels: list[int | float] | None,
        quantiles: list[float] | None,
    ) -> ForecastResult:
        point_preds: dict[tuple[Any, str], np.ndarray] = {}
        std_preds: dict[tuple[Any, str], np.ndarray] = {}
        for sid in dataset.series_ids:
            for tgt in dataset.schema.target_cols:
                st = self._state[(sid, tgt)]
                yhat = np.empty(h, dtype=float)
                phi_acc = 0.0
                for step in range(1, h + 1):
                    phi_acc += st["phi"] ** step
                    base = st["level"] + phi_acc * st["trend"]
                    if st["use_seasonal"]:
                        s_val = st["season"][(st["n"] + step - 1) % st["m"]]
                        yhat[step - 1] = base * s_val if st["is_mul"] else base + s_val
                    else:
                        yhat[step - 1] = base
                point_preds[(sid, tgt)] = yhat
                std_preds[(sid, tgt)] = st["sigma"] * np.sqrt(np.arange(1, h + 1, dtype=float))

        return self._build_forecast_result(
            dataset,
            h,
            point_preds,
            std_preds=std_preds,
            future_df=future_df,
            levels=levels,
            quantiles=quantiles,
        )


@register_model("theta")
class ThetaForecaster(BaseForecaster):
    """Standard Theta model (Assimakopoulos & Nikolopoulos 2000) with seasonal decomposition."""

    family = ModelFamily.STATISTICAL
    capabilities = ModelCapabilities(
        univariate=True,
        multivariate=True,
        panel_global=False,
        supports_probabilistic=True,
        supports_quantiles=True,
    )

    def __init__(
        self,
        season_length: int = 7,
        *,
        theta: float = 2.0,
        name: str | None = None,
    ) -> None:
        super().__init__(name=name)
        self.season_length = max(1, int(season_length))
        self.theta = float(theta)
        self._state: dict[tuple[Any, str], dict[str, Any]] = {}

    def _fit_one(self, y: np.ndarray) -> dict[str, Any]:
        n = len(y)
        m = self.season_length
        if m > 1 and n >= 2 * m:
            # Classical additive seasonal extraction over detrended series
            t = np.arange(n, dtype=float)
            slope_t, intercept_t = np.polyfit(t, y, 1)
            detrended = y - (intercept_t + slope_t * t)
            season = np.array([np.mean(detrended[i::m]) for i in range(m)], dtype=float)
            season -= np.mean(season)
            deseas = y - np.resize(season, n)
        else:
            season = np.zeros(1)
            m = 1
            deseas = y.copy()

        t = np.arange(n, dtype=float)
        slope, _intercept = np.polyfit(t, deseas, 1)
        # Theta-2 line blended with SES (theta=0 line)
        res = optimize.minimize_scalar(
            lambda a: SimpleExponentialSmoothing._run_ses(deseas, a)[1],
            bounds=(0.05, 0.95),
            method="bounded",
        )
        alpha = float(res.x)
        ses_level, sigma = SimpleExponentialSmoothing._run_ses(deseas, alpha)
        return {
            "ses_level": ses_level,
            "alpha": alpha,
            "slope": slope,
            "season": season,
            "m": m,
            "n": n,
            "sigma": sigma,
        }

    def _fit(self, dataset: ForecastDataset) -> None:
        df = dataset.to_pandas()
        id_col = dataset.schema.id_col
        self._state = {}
        for sid, grp in df.groupby(id_col, sort=False):
            for tgt in dataset.schema.target_cols:
                self._state[(sid, tgt)] = self._fit_one(grp[tgt].to_numpy(dtype=float))

    def _predict(
        self,
        h: int,
        dataset: ForecastDataset,
        future_df: pd.DataFrame | None,
        levels: list[int | float] | None,
        quantiles: list[float] | None,
    ) -> ForecastResult:
        point_preds: dict[tuple[Any, str], np.ndarray] = {}
        std_preds: dict[tuple[Any, str], np.ndarray] = {}
        for sid in dataset.series_ids:
            for tgt in dataset.schema.target_cols:
                st = self._state[(sid, tgt)]
                steps = np.arange(1, h + 1, dtype=float)
                drift_term = 0.5 * st["slope"] * (steps - 1.0 + 1.0 / max(st["alpha"], 1e-3))
                base = st["ses_level"] + drift_term
                if st["m"] > 1:
                    s_vals = np.array(
                        [st["season"][(st["n"] + k) % st["m"]] for k in range(h)], dtype=float
                    )
                    yhat = base + s_vals
                else:
                    yhat = base
                point_preds[(sid, tgt)] = yhat
                std_preds[(sid, tgt)] = st["sigma"] * np.sqrt(
                    1.0 + (steps - 1.0) * (st["alpha"] ** 2)
                )

        return self._build_forecast_result(
            dataset,
            h,
            point_preds,
            std_preds=std_preds,
            future_df=future_df,
            levels=levels,
            quantiles=quantiles,
        )


@register_model("fourier_ridge")
class FourierRegressionForecaster(BaseForecaster):
    """Harmonic Fourier + linear trend + known future covariate Ridge regression forecaster."""

    family = ModelFamily.STATISTICAL
    capabilities = ModelCapabilities(
        univariate=True,
        multivariate=True,
        panel_global=False,
        supports_future_covariates=True,
        supports_probabilistic=True,
        supports_quantiles=True,
    )

    def __init__(
        self,
        periods: tuple[int, ...] = (7, 30),
        order: int = 3,
        alpha: float = 1.0,
        *,
        name: str | None = None,
    ) -> None:
        super().__init__(name=name)
        self.periods = tuple(periods)
        self.order = int(order)
        self.alpha = float(alpha)
        self._models: dict[tuple[Any, str], tuple[Ridge, int, float, list[str]]] = {}

    def _design_matrix(
        self,
        t_indices: np.ndarray,
        futr_df: pd.DataFrame | None,
        futr_cols: list[str],
    ) -> np.ndarray:
        cols = [t_indices / max(len(t_indices), 1)]
        for p in self.periods:
            if p <= 1:
                continue
            for k in range(1, self.order + 1):
                cols.append(np.sin(2.0 * np.pi * k * t_indices / float(p)))
                cols.append(np.cos(2.0 * np.pi * k * t_indices / float(p)))
        if futr_df is not None and futr_cols:
            for c in futr_cols:
                cols.append(futr_df[c].to_numpy(dtype=float))
        return np.column_stack(cols)

    def _fit(self, dataset: ForecastDataset) -> None:
        df = dataset.to_pandas()
        id_col = dataset.schema.id_col
        futr_cols = list(dataset.schema.future_covariates)
        self._models = {}

        for sid, grp in df.groupby(id_col, sort=False):
            n = len(grp)
            t = np.arange(n, dtype=float)
            X = self._design_matrix(t, grp, futr_cols)
            for tgt in dataset.schema.target_cols:
                y = grp[tgt].to_numpy(dtype=float)
                reg = Ridge(alpha=self.alpha)
                reg.fit(X, y)
                resid = y - reg.predict(X)
                sigma = max(float(np.std(resid)), 1e-6)
                self._models[(sid, tgt)] = (reg, n, sigma, futr_cols)

    def _predict(
        self,
        h: int,
        dataset: ForecastDataset,
        future_df: pd.DataFrame | None,
        levels: list[int | float] | None,
        quantiles: list[float] | None,
    ) -> ForecastResult:
        futr_grid = dataset.make_future_dataframe(h, future_df=future_df)
        id_col = dataset.schema.id_col
        point_preds: dict[tuple[Any, str], np.ndarray] = {}
        std_preds: dict[tuple[Any, str], np.ndarray] = {}

        for sid in dataset.series_ids:
            f_sub = futr_grid[futr_grid[id_col] == sid]
            for tgt in dataset.schema.target_cols:
                reg, n_train, sigma, futr_cols = self._models[(sid, tgt)]
                t_future = np.arange(n_train, n_train + h, dtype=float)
                # Keep trend normalization consistent with training length
                cols = [t_future / max(n_train, 1)]
                for p in self.periods:
                    if p <= 1:
                        continue
                    for k in range(1, self.order + 1):
                        cols.append(np.sin(2.0 * np.pi * k * t_future / float(p)))
                        cols.append(np.cos(2.0 * np.pi * k * t_future / float(p)))
                for c in futr_cols:
                    cols.append(f_sub[c].to_numpy(dtype=float))
                X_fut = np.column_stack(cols)
                point_preds[(sid, tgt)] = np.asarray(reg.predict(X_fut), dtype=float)
                std_preds[(sid, tgt)] = np.full(h, sigma, dtype=float)

        return self._build_forecast_result(
            dataset,
            h,
            point_preds,
            std_preds=std_preds,
            future_df=future_df,
            levels=levels,
            quantiles=quantiles,
        )


@register_model("var")
class VARForecaster(BaseForecaster):
    """Native Vector Autoregression (VAR(p)) with Ridge regularization and exogenous covariates."""

    family = ModelFamily.STATISTICAL
    capabilities = ModelCapabilities(
        univariate=True,
        multivariate=True,
        panel_global=False,
        supports_future_covariates=True,
        supports_probabilistic=True,
        supports_quantiles=True,
    )

    def __init__(
        self,
        maxlags: int = 5,
        *,
        alpha: float = 1e-2,
        name: str | None = None,
    ) -> None:
        super().__init__(name=name)
        self.maxlags = max(1, int(maxlags))
        self.alpha = float(alpha)
        self._state: dict[Any, dict[str, Any]] = {}

    def _fit(self, dataset: ForecastDataset) -> None:
        df = dataset.to_pandas()
        id_col = dataset.schema.id_col
        targets = dataset.schema.target_cols
        futr_cols = list(dataset.schema.future_covariates)
        self._state = {}

        for sid, grp in df.groupby(id_col, sort=False):
            Y = grp[targets].to_numpy(dtype=float)
            n, d = Y.shape
            p = min(self.maxlags, max(1, (n - 2) // 2))
            exog = grp[futr_cols].to_numpy(dtype=float) if futr_cols else None

            X_rows = []
            Y_rows = []
            for t in range(p, n):
                lags_flat = Y[t - p : t][::-1].ravel()
                row = [1.0, *lags_flat]
                if exog is not None:
                    row.extend(exog[t].tolist())
                X_rows.append(row)
                Y_rows.append(Y[t])

            X_mat = np.asarray(X_rows, dtype=float)
            Y_mat = np.asarray(Y_rows, dtype=float)
            # Ridge closed-form: (X^T X + alpha I)^-1 X^T Y
            reg_eye = np.eye(X_mat.shape[1], dtype=float) * self.alpha
            reg_eye[0, 0] = 0.0
            B = np.linalg.solve(X_mat.T @ X_mat + reg_eye, X_mat.T @ Y_mat)
            resid: np.ndarray = Y_mat - X_mat @ B
            sigma_vec = np.maximum(np.std(resid, axis=0), 1e-6)
            self._state[sid] = {
                "B": B,
                "p": p,
                "d": d,
                "tail": Y[-p:].copy(),
                "sigma_vec": sigma_vec,
                "targets": targets,
                "futr_cols": futr_cols,
            }

    def _predict(
        self,
        h: int,
        dataset: ForecastDataset,
        future_df: pd.DataFrame | None,
        levels: list[int | float] | None,
        quantiles: list[float] | None,
    ) -> ForecastResult:
        futr_grid = dataset.make_future_dataframe(h, future_df=future_df)
        id_col = dataset.schema.id_col
        point_preds: dict[tuple[Any, str], np.ndarray] = {}
        std_preds: dict[tuple[Any, str], np.ndarray] = {}

        for sid in dataset.series_ids:
            st = self._state[sid]
            B = st["B"]
            p = st["p"]
            d = st["d"]
            buf = st["tail"].copy()  # shape (p, d)
            targets = st["targets"]
            futr_cols = st["futr_cols"]
            exog_fut = (
                futr_grid.loc[futr_grid[id_col] == sid, futr_cols].to_numpy(dtype=float)
                if futr_cols
                else None
            )

            preds = np.empty((h, d), dtype=float)
            for step in range(h):
                lags_flat = buf[::-1].ravel()
                row = [1.0, *lags_flat]
                if exog_fut is not None:
                    row.extend(exog_fut[step].tolist())
                y_next = np.asarray(row, dtype=float) @ B
                preds[step] = y_next
                if p > 1:
                    buf = np.vstack([buf[1:], y_next.reshape(1, d)])
                else:
                    buf = y_next.reshape(1, d)

            steps_sqrt = np.sqrt(np.arange(1, h + 1, dtype=float))
            for idx_t, tgt in enumerate(targets):
                point_preds[(sid, tgt)] = preds[:, idx_t]
                std_preds[(sid, tgt)] = st["sigma_vec"][idx_t] * steps_sqrt

        return self._build_forecast_result(
            dataset,
            h,
            point_preds,
            std_preds=std_preds,
            future_df=future_df,
            levels=levels,
            quantiles=quantiles,
        )
