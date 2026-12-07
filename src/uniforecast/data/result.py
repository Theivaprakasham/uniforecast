"""Canonical ForecastResult container for point, quantile, and interval predictions."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from uniforecast._compat import from_pandas_df
from uniforecast.exceptions import DataValidationError

_QUANTILE_RE = re.compile(r"^q_(\d+(?:\.\d+)?)$")
_LO_RE = re.compile(r"^yhat_lo_(\d+(?:\.\d+)?)$")
_HI_RE = re.compile(r"^yhat_hi_(\d+(?:\.\d+)?)$")


@dataclass
class ForecastResult:
    """Canonical container for predictions returned by any `uniforecast` model or pipeline.

    Columns in ``df`` always include:
    ``unique_id``, ``ds``, ``target``, ``yhat``, ``model``, ``cutoff``.
    Optional probabilistic columns follow:
    - ``q_<prob>`` (e.g. ``q_0.1``, ``q_0.5``, ``q_0.9``)
    - ``yhat_lo_<level>`` / ``yhat_hi_<level>`` (e.g. ``yhat_lo_90``, ``yhat_hi_90``)
    """

    df: pd.DataFrame
    model_name: str
    horizon: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        required = {"unique_id", "ds", "target", "yhat"}
        missing = required - set(self.df.columns)
        if missing:
            raise DataValidationError(
                f"ForecastResult DataFrame missing columns: {sorted(missing)}"
            )
        df = self.df.copy()
        if "model" not in df.columns:
            df["model"] = self.model_name
        if "cutoff" not in df.columns:
            df["cutoff"] = pd.NaT
        df = df.sort_values(["model", "target", "unique_id", "ds"], kind="mergesort").reset_index(
            drop=True
        )
        self.df = df

    @property
    def quantile_cols(self) -> list[str]:
        """Return sorted quantile column names (`q_<prob>`)."""
        cols = [c for c in self.df.columns if _QUANTILE_RE.match(c)]
        return sorted(cols, key=lambda c: float(c.split("_", 1)[1]))

    @property
    def quantile_levels(self) -> list[float]:
        """Return sorted quantile probability levels in (0, 1)."""
        return [float(c.split("_", 1)[1]) for c in self.quantile_cols]

    @property
    def interval_levels(self) -> list[int | float]:
        """Return prediction interval levels available as `yhat_lo_<level>` / `yhat_hi_<level>`."""
        levels: list[int | float] = []
        for col in self.df.columns:
            m = _LO_RE.match(col)
            if m:
                lvl_str = m.group(1)
                hi_col = f"yhat_hi_{lvl_str}"
                if hi_col in self.df.columns:
                    val = float(lvl_str)
                    levels.append(int(val) if val.is_integer() else val)
        return sorted(levels)

    @property
    def targets(self) -> list[str]:
        """Return target names contained in this forecast result."""
        return list(self.df["target"].drop_duplicates().tolist())

    @property
    def models(self) -> list[str]:
        """Return model names contained in this forecast result."""
        return list(self.df["model"].drop_duplicates().tolist())

    def __len__(self) -> int:
        return len(self.df)

    def to_pandas(self) -> pd.DataFrame:
        """Return a copy of the canonical tidy forecast DataFrame."""
        return self.df.copy()

    def to_polars(self) -> Any:
        """Convert the forecast DataFrame to Polars (requires `polars`)."""
        return from_pandas_df(self.df, backend="polars")

    def get_quantiles(self) -> pd.DataFrame:
        """Return base ID/time/target/model columns together with quantile columns."""
        base = ["unique_id", "ds", "target", "model", "yhat"]
        return self.df[[*base, *self.quantile_cols]].copy()

    def get_intervals(self, level: int | float | None = None) -> pd.DataFrame:
        """Return interval bounds for one or all available confidence levels."""
        base = ["unique_id", "ds", "target", "model", "yhat"]
        if level is not None:
            lvl_str = str(int(level)) if float(level).is_integer() else str(level)
            lo_col = f"yhat_lo_{lvl_str}"
            hi_col = f"yhat_hi_{lvl_str}"
            if lo_col not in self.df.columns or hi_col not in self.df.columns:
                raise DataValidationError(
                    f"Interval level {level} not found. Available levels: {self.interval_levels}"
                )
            return self.df[[*base, lo_col, hi_col]].copy()
        cols = list(base)
        for lvl in self.interval_levels:
            cols.extend([f"yhat_lo_{lvl}", f"yhat_hi_{lvl}"])
        return self.df[cols].copy()

    def to_wide(self, value_col: str = "yhat") -> pd.DataFrame:
        """Pivot forecasts into wide format indexed by `(unique_id, ds)` with model columns."""
        return self.df.pivot_table(
            index=["unique_id", "ds", "target"],
            columns="model",
            values=value_col,
        ).reset_index()

    def evaluate(
        self,
        actuals: Any,
        *,
        metrics: Sequence[str] | None = None,
        train_df: Any | None = None,
        seasonality: int = 1,
        by_series: bool = False,
        by_horizon: bool = False,
        peak_kwargs: dict[str, Any] | None = None,
    ) -> pd.DataFrame:
        """Evaluate forecast accuracy against actuals using `uniforecast.metrics.evaluate`."""
        from uniforecast.metrics.base import evaluate

        return evaluate(
            actuals=actuals,
            forecasts=self,
            metrics=metrics,
            train_df=train_df,
            seasonality=seasonality,
            by_series=by_series,
            by_horizon=by_horizon,
            peak_kwargs=peak_kwargs,
        )

    def plot(
        self,
        *,
        history: Any | None = None,
        actuals: Any | None = None,
        series_id: Any | None = None,
        target: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Plot forecasts with publication-ready defaults via `uniforecast.plotting.plot_forecast`."""
        from uniforecast.plotting.charts import plot_forecast

        return plot_forecast(
            self,
            history=history,
            actuals=actuals,
            series_id=series_id,
            target=target,
            **kwargs,
        )

    @classmethod
    def concat(cls, results: Sequence[ForecastResult]) -> ForecastResult:
        """Combine multiple ForecastResult objects (e.g. from different models) into one."""
        if not results:
            raise DataValidationError("Cannot concatenate an empty sequence of ForecastResult.")
        combined_df = pd.concat([r.df for r in results], ignore_index=True)
        models = list(dict.fromkeys(r.model_name for r in results))
        return cls(
            df=combined_df,
            model_name=",".join(models),
            horizon=max(r.horizon for r in results),
            metadata={"models": models},
        )
