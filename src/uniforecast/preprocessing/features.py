"""Strictly causal tabular feature engineering for panel and multivariate time series."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd

from uniforecast.data.dataset import ForecastDataset
from uniforecast.data.schema import ForecastSchema
from uniforecast.exceptions import NotFittedError


class TabularFeatureEngine:
    """Builds leakage-free lag, rolling, expanding, static, and covariate features.

    All origin features at time index ``t`` strictly depend only on observations at
    ``<= t`` (for targets and ``past_covariates``), while ``future_covariates`` are
    aligned at the forecast target time ``t + h``.
    """

    def __init__(
        self,
        *,
        lags: Sequence[int] | None = None,
        rolling_windows: Sequence[int] = (3, 7),
        rolling_stats: Sequence[Literal["mean", "std", "min", "max"]] = ("mean", "std"),
        ewm_alphas: Sequence[float] = (),
        expanding_mean: bool = False,
        past_covariate_lags: Sequence[int] = (0, 1, 2),
        future_covariate_lags: Sequence[int] = (0,),
        encode_static: Literal["onehot", "ordinal"] = "onehot",
        include_series_id: bool = True,
    ) -> None:
        self.lags = list(lags) if lags is not None else [1, 2, 3, 7]
        self.rolling_windows = list(rolling_windows)
        self.rolling_stats = list(rolling_stats)
        self.ewm_alphas = list(ewm_alphas)
        self.expanding_mean = expanding_mean
        self.past_covariate_lags = list(past_covariate_lags)
        self.future_covariate_lags = list(future_covariate_lags)
        self.encode_static = encode_static
        self.include_series_id = include_series_id

        self._is_fitted: bool = False
        self._schema: ForecastSchema | None = None
        self._cat_mappings: dict[str, dict[Any, int]] = {}
        self._onehot_cols: dict[str, list[Any]] = {}
        self._series_mapping: dict[Any, int] = {}
        self.feature_names_: list[str] = []

    @property
    def max_lag(self) -> int:
        """Maximum lookback steps needed to build origin features."""
        candidates = [*self.lags, *self.rolling_windows, *self.past_covariate_lags, 1]
        return max(int(c) for c in candidates)

    def fit(self, dataset: ForecastDataset) -> TabularFeatureEngine:
        """Fit categorical static encoders strictly on training data."""
        schema = dataset.schema
        self._schema = schema
        df = dataset.to_pandas()
        self._series_mapping = {sid: idx for idx, sid in enumerate(dataset.series_ids)}
        self._cat_mappings = {}
        self._onehot_cols = {}

        for col in schema.static_features:
            if col not in df.columns:
                continue
            if not pd.api.types.is_numeric_dtype(df[col]):
                uniques = list(df[col].dropna().drop_duplicates().tolist())
                if self.encode_static == "ordinal":
                    self._cat_mappings[col] = {val: idx for idx, val in enumerate(uniques)}
                else:
                    self._onehot_cols[col] = uniques

        self._is_fitted = True
        return self

    def _encode_static_row(self, row: dict[str, Any], series_id: Any) -> dict[str, float]:
        feats: dict[str, float] = {}
        if self.include_series_id:
            feats["_series_code"] = float(self._series_mapping.get(series_id, -1))
        if self._schema is None:
            return feats

        for col in self._schema.static_features:
            val = row.get(col, np.nan)
            if col in self._cat_mappings:
                feats[f"static_{col}"] = float(self._cat_mappings[col].get(val, -1))
            elif col in self._onehot_cols:
                for cat in self._onehot_cols[col]:
                    feats[f"static_{col}_{cat}"] = 1.0 if val == cat else 0.0
            else:
                try:
                    feats[f"static_{col}"] = float(val) if pd.notna(val) else 0.0
                except (TypeError, ValueError):
                    feats[f"static_{col}"] = 0.0
        return feats

    def compute_causal_history_features(
        self,
        hist_targets: dict[str, np.ndarray],
        past_covs: dict[str, np.ndarray] | None = None,
        static_values: dict[str, Any] | None = None,
        series_id: Any = None,
    ) -> dict[str, float]:
        """Compute strictly causal features using historical arrays ending at origin ``t``.

        Lag 1 refers to ``y[t]`` (the value at origin ``t``, which is lag 1 relative to ``t + 1``).
        More generally, lag ``k`` means ``arr[-k]`` for target lags and ``past_cov[-1 - k]`` for
        past covariates at offset ``k >= 0`` before origin ``t``.
        """
        if not self._is_fitted or self._schema is None:
            raise NotFittedError("TabularFeatureEngine must be fitted first.")

        feats: dict[str, float] = {}
        for tgt in self._schema.target_cols:
            arr = np.asarray(hist_targets[tgt], dtype=float)
            n = len(arr)
            for k in self.lags:
                val = float(arr[-k]) if n >= k else np.nan
                feats[f"{tgt}_lag_{k}"] = val

            for w in self.rolling_windows:
                window = arr[-w:] if n >= w else arr
                finite = window[np.isfinite(window)]
                for stat in self.rolling_stats:
                    if len(finite) == 0:
                        feats[f"{tgt}_roll_{w}_{stat}"] = np.nan
                    elif stat == "mean":
                        feats[f"{tgt}_roll_{w}_mean"] = float(np.mean(finite))
                    elif stat == "std":
                        feats[f"{tgt}_roll_{w}_std"] = float(np.std(finite))
                    elif stat == "min":
                        feats[f"{tgt}_roll_{w}_min"] = float(np.min(finite))
                    elif stat == "max":
                        feats[f"{tgt}_roll_{w}_max"] = float(np.max(finite))

            for alpha in self.ewm_alphas:
                finite = arr[np.isfinite(arr)]
                if len(finite) == 0:
                    feats[f"{tgt}_ewm_{alpha}"] = np.nan
                else:
                    ewm_val = float(
                        pd.Series(finite).ewm(alpha=alpha, adjust=False).mean().iloc[-1]
                    )
                    feats[f"{tgt}_ewm_{alpha}"] = ewm_val

            if self.expanding_mean:
                finite = arr[np.isfinite(arr)]
                feats[f"{tgt}_expanding_mean"] = float(np.mean(finite)) if len(finite) else np.nan

        if past_covs:
            for cov in self._schema.past_covariates:
                if cov not in past_covs:
                    continue
                carr = np.asarray(past_covs[cov], dtype=float)
                cn = len(carr)
                for k in self.past_covariate_lags:
                    idx = -1 - k
                    feats[f"past_{cov}_lag_{k}"] = float(carr[idx]) if cn >= (k + 1) else np.nan

        feats.update(self._encode_static_row(static_values or {}, series_id))
        return feats

    def build_step_feature_row(
        self,
        hist_targets: dict[str, np.ndarray],
        *,
        past_covs: dict[str, np.ndarray] | None = None,
        future_covs_at_target: dict[str, float] | None = None,
        static_values: dict[str, Any] | None = None,
        series_id: Any = None,
        horizon_step: int | None = None,
        max_horizon: int | None = None,
    ) -> dict[str, float]:
        """Build one feature dictionary for predicting target at ``origin + step``."""
        feats = self.compute_causal_history_features(
            hist_targets=hist_targets,
            past_covs=past_covs,
            static_values=static_values,
            series_id=series_id,
        )
        if self._schema is not None and future_covs_at_target is not None:
            for cov in self._schema.future_covariates:
                val = future_covs_at_target.get(cov, np.nan)
                feats[f"futr_{cov}"] = float(val) if pd.notna(val) else 0.0

        if horizon_step is not None:
            feats["horizon_step"] = float(horizon_step)
            if max_horizon and max_horizon > 0:
                feats["horizon_norm"] = float(horizon_step) / float(max_horizon)
        return feats

    def build_training_table(
        self,
        dataset: ForecastDataset,
        *,
        horizon: int = 1,
        pooled: bool = False,
        multi_output: bool = False,
    ) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
        """Vectorized/chronological tabular training matrix builder.

        Modes:
        - ``horizon=1, pooled=False, multi_output=False``: single-step recursive training set.
        - ``horizon=h, pooled=False, multi_output=False``: direct step-`h` training set.
        - ``pooled=True``: stacked `(origin, h in 1..horizon)` pooled direct training matrix
          with `horizon_step` and `horizon_norm` features.
        - ``multi_output=True``: origin matrix paired with `(n_samples, horizon * n_targets)` matrix.
        """
        if not self._is_fitted:
            self.fit(dataset)
        assert self._schema is not None
        schema = self._schema
        df = dataset.to_pandas()
        id_col = schema.id_col
        target_cols = schema.target_cols
        min_history = max(self.lags) if self.lags else 1

        rows: list[dict[str, float]] = []
        y_list: list[np.ndarray] = []

        for sid, grp in df.groupby(id_col, sort=False):
            grp = grp.reset_index(drop=True)
            n = len(grp)
            static_vals = {
                col: grp[col].iloc[0] for col in schema.static_features if col in grp.columns
            }
            target_arrays = {t: grp[t].to_numpy(dtype=float) for t in target_cols}
            past_arrays = {c: grp[c].to_numpy(dtype=float) for c in schema.past_covariates}
            futr_arrays = {c: grp[c].to_numpy(dtype=float) for c in schema.future_covariates}

            # Origin index `t` is inclusive end of observed history (at least `min_history - 1`)
            start_origin = min_history - 1
            max_origin = n - horizon - 1
            if max_origin < start_origin:
                continue

            for t in range(start_origin, max_origin + 1):
                hist_slice = {tgt: target_arrays[tgt][: t + 1] for tgt in target_cols}
                past_slice = {cov: past_arrays[cov][: t + 1] for cov in schema.past_covariates}
                causal_base = self.compute_causal_history_features(
                    hist_targets=hist_slice,
                    past_covs=past_slice,
                    static_values=static_vals,
                    series_id=sid,
                )

                if multi_output:
                    row = dict(causal_base)
                    for h_step in range(1, horizon + 1):
                        for cov in schema.future_covariates:
                            row[f"futr_{cov}_h{h_step}"] = float(futr_arrays[cov][t + h_step])
                    y_vec = np.concatenate(
                        [target_arrays[tgt][t + 1 : t + 1 + horizon] for tgt in target_cols]
                    )
                    if np.isnan(y_vec).any():
                        continue
                    rows.append(row)
                    y_list.append(y_vec)
                elif pooled:
                    for h_step in range(1, horizon + 1):
                        row = dict(causal_base)
                        for cov in schema.future_covariates:
                            row[f"futr_{cov}"] = float(futr_arrays[cov][t + h_step])
                        row["horizon_step"] = float(h_step)
                        row["horizon_norm"] = float(h_step) / float(horizon)
                        y_vec = np.array([target_arrays[tgt][t + h_step] for tgt in target_cols])
                        if np.isnan(y_vec).any():
                            continue
                        rows.append(row)
                        y_list.append(y_vec)
                else:
                    # Direct step `horizon` (or step 1 for recursive)
                    row = dict(causal_base)
                    for cov in schema.future_covariates:
                        row[f"futr_{cov}"] = float(futr_arrays[cov][t + horizon])
                    y_vec = np.array([target_arrays[tgt][t + horizon] for tgt in target_cols])
                    if np.isnan(y_vec).any():
                        continue
                    rows.append(row)
                    y_list.append(y_vec)

        if not rows:
            return pd.DataFrame(), np.empty((0, len(target_cols)), dtype=float), []

        X_df = pd.DataFrame(rows).fillna(0.0)
        self.feature_names_ = list(X_df.columns)
        y_mat = np.vstack(y_list)
        if y_mat.shape[1] == 1 and not multi_output:
            y_out = y_mat.ravel()
        else:
            y_out = y_mat
        return X_df, y_out, self.feature_names_
