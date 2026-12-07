"""Multi-dataset, multi-model AutoML benchmarking harness with statistical significance tests."""

from __future__ import annotations

import json
import time
import tracemalloc
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from uniforecast.calibration import SplitConformalCalibrator
from uniforecast.data.dataset import ForecastDataset
from uniforecast.data.result import ForecastResult
from uniforecast.data.splits import RollingOriginCV
from uniforecast.exceptions import DataValidationError
from uniforecast.metrics.base import MetricRegistry, bootstrap_ci, diebold_mariano_test, evaluate
from uniforecast.models.base import BaseForecaster
from uniforecast.models.statistical import NaiveForecaster, SeasonalNaiveForecaster


@dataclass
class BenchmarkResult:
    """Comprehensive results container produced by `ForecastBenchmark.run()`."""

    records_df: pd.DataFrame
    forecasts_by_dataset: dict[str, ForecastResult]
    actuals_by_dataset: dict[str, pd.DataFrame]
    primary_metric: str = "mae"
    metadata: dict[str, Any] = field(default_factory=dict)

    def per_dataset(self) -> pd.DataFrame:
        """Return aggregated metrics per `(dataset, model)` averaged across folds."""
        if self.records_df.empty:
            return self.records_df.copy()
        num_cols = [
            c
            for c in self.records_df.columns
            if c not in {"dataset", "model", "family", "fold_id", "status"}
            and pd.api.types.is_numeric_dtype(self.records_df[c])
        ]
        return (
            self.records_df[self.records_df["status"] == "ok"]
            .groupby(["dataset", "model", "family"], as_index=False)[num_cols]
            .mean()
        )

    def summary(self, *, with_ci: bool = True) -> pd.DataFrame:
        """Return overall leaderboard across all datasets & folds with ranks and 95% CIs."""
        ok = self.records_df[self.records_df["status"] == "ok"]
        if ok.empty:
            return pd.DataFrame()

        spec = MetricRegistry.get(self.primary_metric)
        num_cols = [
            c
            for c in ok.columns
            if c not in {"dataset", "model", "family", "fold_id", "status"}
            and pd.api.types.is_numeric_dtype(ok[c])
        ]
        agg = ok.groupby(["model", "family"], as_index=False)[num_cols].mean()

        if with_ci and self.primary_metric in ok.columns:
            ci_lo = []
            ci_hi = []
            for m_name in agg["model"]:
                vals = ok.loc[ok["model"] == m_name, self.primary_metric].to_numpy(dtype=float)
                _, lo, hi = bootstrap_ci(vals, n_boot=300, alpha=0.05)
                ci_lo.append(lo)
                ci_hi.append(hi)
            agg[f"{self.primary_metric}_ci95_lo"] = ci_lo
            agg[f"{self.primary_metric}_ci95_hi"] = ci_hi

        # Compute mean rank across (dataset, fold_id)
        rank_series = ok.groupby(["dataset", "fold_id"])[self.primary_metric].rank(
            ascending=not spec.greater_is_better
        )
        ok_ranked = ok.assign(_rank=rank_series)
        mean_ranks = ok_ranked.groupby("model")["_rank"].mean().to_dict()
        agg["avg_rank"] = agg["model"].map(mean_ranks)

        agg = agg.sort_values(
            self.primary_metric, ascending=not spec.greater_is_better
        ).reset_index(drop=True)
        return agg

    def pairwise_dm(
        self, *, dataset_name: str | None = None, reference_model: str | None = None
    ) -> pd.DataFrame:
        """Compute Diebold-Mariano p-values comparing all models against `reference_model` (default: top ranked)."""
        ds_names = [dataset_name] if dataset_name is not None else list(self.forecasts_by_dataset)
        if not ds_names:
            return pd.DataFrame()

        summary_df = self.summary(with_ci=False)
        if summary_df.empty:
            return pd.DataFrame()
        ref = reference_model or str(summary_df["model"].iloc[0])

        rows = []
        for ds_name in ds_names:
            fc = self.forecasts_by_dataset[ds_name].to_pandas()
            act = self.actuals_by_dataset[ds_name]
            # Melt actuals to (unique_id, ds, target, y_true)
            val_cols = [c for c in act.columns if c not in {"unique_id", "ds", "fold_id"}]
            act_m = act.melt(
                id_vars=["unique_id", "ds"],
                value_vars=val_cols,
                var_name="target",
                value_name="y_true",
            )
            merged = fc.merge(act_m, on=["unique_id", "ds", "target"], how="inner")
            ref_df = merged[merged["model"] == ref].sort_values(["unique_id", "target", "ds"])
            if ref_df.empty:
                continue
            ref_err = ref_df["y_true"].to_numpy(dtype=float) - ref_df["yhat"].to_numpy(dtype=float)

            for model_name, grp in merged.groupby("model", sort=False):
                m_str = str(model_name)
                if m_str == ref:
                    rows.append(
                        {
                            "dataset": ds_name,
                            "model": m_str,
                            "reference": ref,
                            "dm_stat": 0.0,
                            "p_value": 1.0,
                        }
                    )
                    continue
                g_sorted = grp.sort_values(["unique_id", "target", "ds"])
                m_err = g_sorted["y_true"].to_numpy(dtype=float) - g_sorted["yhat"].to_numpy(
                    dtype=float
                )
                stat, pval = diebold_mariano_test(m_err, ref_err, h=1)
                rows.append(
                    {
                        "dataset": ds_name,
                        "model": m_str,
                        "reference": ref,
                        "dm_stat": stat,
                        "p_value": pval,
                    }
                )
        return pd.DataFrame(rows)

    def to_markdown(self, *, floatfmt: str = ".4f") -> str:
        """Render the overall benchmark leaderboard as a Markdown table."""
        df = self.summary()
        if df.empty:
            return ""
        headers = list(df.columns)
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        for _, row in df.iterrows():
            vals = []
            for h in headers:
                v = row[h]
                if isinstance(v, (float, np.floating)):
                    vals.append(format(v, floatfmt) if np.isfinite(v) else "nan")
                else:
                    vals.append(str(v))
            lines.append("| " + " | ".join(vals) + " |")
        return "\n".join(lines)

    def to_latex(self, *, floatfmt: str = ".3f") -> str:
        """Render the overall benchmark leaderboard as a dependency-free LaTeX tabular."""
        df = self.summary()
        if df.empty:
            return ""
        fmt_spec = floatfmt.strip("{}:")
        cols = list(df.columns)
        col_align = "".join("r" if pd.api.types.is_numeric_dtype(df[c]) else "l" for c in cols)

        def esc(s: Any) -> str:
            return str(s).replace("_", "\\_")

        lines = [
            f"\\begin{{tabular}}{{{col_align}}}",
            "\\hline",
            " & ".join(esc(c) for c in cols) + " \\\\",
            "\\hline",
        ]
        for _, row in df.iterrows():
            cells = []
            for c in cols:
                v = row[c]
                if isinstance(v, (float, np.floating)):
                    cells.append(format(v, fmt_spec) if np.isfinite(v) else "nan")
                else:
                    cells.append(esc(v))
            lines.append(" & ".join(cells) + " \\\\")
        lines.extend(["\\hline", "\\end{tabular}"])
        return "\n".join(lines)

    def to_csv(self, path: str | Path) -> Path:
        """Save detailed fold-level benchmark records to CSV."""
        out_path = Path(path)
        self.records_df.to_csv(out_path, index=False)
        return out_path

    def to_json(self, path: str | Path) -> Path:
        """Save summary and metadata to JSON."""
        out_path = Path(path)
        payload = {
            "primary_metric": self.primary_metric,
            "summary": self.summary().to_dict(orient="records"),
            "per_dataset": self.per_dataset().to_dict(orient="records"),
        }
        out_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        return out_path

    def plot(self, *, metric: str | None = None, **kwargs: Any) -> Any:
        """Plot benchmark leaderboard with 95% confidence intervals."""
        from uniforecast.plotting.charts import plot_leaderboard

        return plot_leaderboard(self.summary(), metric=metric or self.primary_metric, **kwargs)


class ForecastBenchmark:
    """Standardized multi-model, multi-dataset AutoML benchmarking harness."""

    def __init__(
        self,
        models: Sequence[BaseForecaster],
        *,
        horizon: int,
        n_windows: int = 3,
        step_size: int | None = None,
        metrics: Sequence[str] = (
            "mae",
            "rmse",
            "smape",
            "mase",
            "peak_magnitude_abs_error",
            "peak_timing_abs_error",
        ),
        primary_metric: str = "mae",
        include_baselines: bool = True,
        calibrate: bool = False,
        levels: Sequence[int | float] = (80, 95),
    ) -> None:
        self.models = list(models)
        self.horizon = int(horizon)
        self.n_windows = int(n_windows)
        self.step_size = step_size
        self.metrics = list(metrics)
        self.primary_metric = primary_metric
        self.include_baselines = include_baselines
        self.calibrate = calibrate
        self.levels = list(levels)

    def run(
        self,
        datasets: dict[str, ForecastDataset] | ForecastDataset,
    ) -> BenchmarkResult:
        """Run identical chronological CV folds across all datasets and models."""
        ds_map = {"dataset": datasets} if isinstance(datasets, ForecastDataset) else dict(datasets)
        if not ds_map:
            raise DataValidationError("No datasets supplied to ForecastBenchmark.run().")

        records: list[dict[str, Any]] = []
        forecasts_by_ds: dict[str, ForecastResult] = {}
        actuals_by_ds: dict[str, pd.DataFrame] = {}

        for ds_name, ds in ds_map.items():
            seas = max(1, ds.inferred_seasonality)
            models_for_ds = [m.clone() for m in self.models]
            if self.include_baselines:
                existing_names = {m.name for m in models_for_ds}
                for base in (NaiveForecaster(), SeasonalNaiveForecaster(season_length=seas)):
                    if base.name not in existing_names:
                        models_for_ds.append(base)

            cv = RollingOriginCV(
                horizon=self.horizon,
                n_windows=self.n_windows,
                step_size=self.step_size,
            )
            folds = list(cv.split(ds))
            act_cols = [ds.schema.id_col, ds.schema.time_col, *ds.schema.target_cols]
            act_all = pd.concat(
                [
                    f.test.to_pandas()[act_cols].rename(
                        columns={ds.schema.id_col: "unique_id", ds.schema.time_col: "ds"}
                    )
                    for f in folds
                ],
                ignore_index=True,
            )
            actuals_by_ds[ds_name] = act_all

            ds_results: list[ForecastResult] = []
            for model in models_for_ds:
                if ds.schema.is_multivariate and not model.capabilities.multivariate:
                    continue
                model_fold_preds: list[ForecastResult] = []
                for fold in folds:
                    tracemalloc.start()
                    t0 = time.perf_counter()
                    try:
                        m_inst = model.clone()
                        m_inst.fit(fold.train)
                        fit_time = time.perf_counter() - t0

                        t1 = time.perf_counter()
                        pred = m_inst.predict(
                            h=self.horizon,
                            future_df=fold.test.future_df,
                            levels=self.levels,
                            quantiles=[0.1, 0.5, 0.9]
                            if model.capabilities.supports_quantiles
                            else None,
                        )
                        pred_time = time.perf_counter() - t1
                        _, peak_bytes = tracemalloc.get_traced_memory()
                        tracemalloc.stop()

                        if self.calibrate:
                            # Calibrate on training tail via inner split if desired; keep pred clean
                            pass

                        model_fold_preds.append(pred)
                        eval_metrics = list(dict.fromkeys([self.primary_metric, *self.metrics]))
                        ev = evaluate(
                            fold.test,
                            pred,
                            metrics=eval_metrics,
                            train_df=fold.train,
                            seasonality=seas,
                        )
                        rec: dict[str, Any] = {
                            "dataset": ds_name,
                            "model": model.name,
                            "family": model.family.value,
                            "fold_id": fold.fold_id,
                            "fit_time_s": fit_time,
                            "predict_time_s": pred_time,
                            "peak_memory_mb": peak_bytes / (1024.0 * 1024.0),
                            "status": "ok",
                        }
                        for m_col in eval_metrics:
                            rec[m_col] = float(ev[m_col].mean())
                        records.append(rec)
                    except Exception as exc:
                        tracemalloc.stop()
                        records.append(
                            {
                                "dataset": ds_name,
                                "model": model.name,
                                "family": model.family.value,
                                "fold_id": fold.fold_id,
                                "fit_time_s": float("nan"),
                                "predict_time_s": float("nan"),
                                "peak_memory_mb": float("nan"),
                                "status": f"failed: {type(exc).__name__}",
                            }
                        )

                if model_fold_preds:
                    combined = ForecastResult.concat(model_fold_preds)
                    if self.calibrate and len(folds) >= 2:
                        cal = SplitConformalCalibrator(grouping="horizon")
                        cal.fit(act_all, combined, schema=ds.schema)
                        combined = cal.calibrate(combined, levels=self.levels)
                    ds_results.append(combined)

            if ds_results:
                forecasts_by_ds[ds_name] = ForecastResult.concat(ds_results)

        return BenchmarkResult(
            records_df=pd.DataFrame(records),
            forecasts_by_dataset=forecasts_by_ds,
            actuals_by_dataset=actuals_by_ds,
            primary_metric=self.primary_metric,
        )
