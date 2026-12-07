"""Publication-grade, color-blind-safe forecasting and diagnostic charts."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from uniforecast.calibration.base import _align_actuals_and_forecasts
from uniforecast.calibration.diagnostics import calibration_summary
from uniforecast.data.dataset import ForecastDataset
from uniforecast.data.result import ForecastResult
from uniforecast.data.splits import RollingOriginCV
from uniforecast.metrics.base import evaluate
from uniforecast.plotting.palettes import PaletteAdapter, get_palette
from uniforecast.plotting.themes import ThemeConfig, apply_axes_style, get_theme, use_theme


def _extract_history_df(
    history: Any,
    series_id: Any,
    target: str,
) -> pd.DataFrame | None:
    if history is None:
        return None
    if isinstance(history, ForecastDataset):
        df = history.to_pandas()
        id_col, time_col = history.schema.id_col, history.schema.time_col
        sub = df[df[id_col] == series_id]
        return pd.DataFrame({"ds": sub[time_col], "y": sub[target]})
    df = history.copy()
    id_col = "unique_id" if "unique_id" in df.columns else df.columns[0]
    time_col = "ds" if "ds" in df.columns else df.columns[1]
    val_col = target if target in df.columns else ("y" if "y" in df.columns else df.columns[2])
    sub = df[df[id_col] == series_id]
    return pd.DataFrame({"ds": sub[time_col], "y": sub[val_col]})


def plot_forecast(
    forecasts: ForecastResult,
    *,
    history: Any | None = None,
    actuals: Any | None = None,
    series_id: Any | None = None,
    target: str | None = None,
    max_history: int | None = 90,
    levels: Sequence[int | float] | None = None,
    annotate_peaks: bool = False,
    redundant_styles: bool = True,
    ax: Any | None = None,
    palette: str | PaletteAdapter = "okabe_ito",
    theme: str | ThemeConfig | None = None,
    figsize: tuple[float, float] | None = None,
    title: str | None = None,
) -> tuple[Any, Any]:
    """Plot historical values, actuals, multi-model forecasts, intervals, and optional peak markers."""
    pal = get_palette(palette)
    thm = get_theme(theme)

    fc_df = forecasts.to_pandas()
    chosen_target = target or forecasts.targets[0]
    sub_fc = fc_df[fc_df["target"] == chosen_target]
    chosen_sid = series_id if series_id is not None else sub_fc["unique_id"].iloc[0]
    sub_fc = sub_fc[sub_fc["unique_id"] == chosen_sid]

    with use_theme(thm):
        created_fig = ax is None
        if ax is None:
            fig, target_ax = plt.subplots(figsize=figsize or thm.figsize, constrained_layout=True)
        else:
            target_ax = ax
            fig = target_ax.figure
        apply_axes_style(target_ax, thm)

        hist_df = _extract_history_df(history, chosen_sid, chosen_target)
        if hist_df is not None and not hist_df.empty:
            if max_history is not None and len(hist_df) > max_history:
                hist_df = hist_df.iloc[-max_history:]
            target_ax.plot(
                hist_df["ds"],
                hist_df["y"],
                color=pal.history_color,
                linewidth=1.5,
                label="History",
            )
            cutoff_x = hist_df["ds"].iloc[-1]
            target_ax.axvline(cutoff_x, color="#888888", linestyle=":", linewidth=1.0, alpha=0.8)

        act_df = _extract_history_df(actuals, chosen_sid, chosen_target)
        if act_df is not None and not act_df.empty:
            target_ax.plot(
                act_df["ds"],
                act_df["y"],
                color=pal.actual_color,
                linewidth=2.0,
                marker="o",
                markersize=3.5,
                label="Actual",
                zorder=5,
            )
            if annotate_peaks:
                pk_idx = int(np.argmax(act_df["y"].to_numpy(dtype=float)))
                pk_x = act_df["ds"].iloc[pk_idx]
                pk_y = float(act_df["y"].iloc[pk_idx])
                target_ax.scatter(
                    [pk_x], [pk_y], color=pal.actual_color, s=55, zorder=6, marker="*"
                )
                target_ax.annotate(
                    f"Actual Peak ({pk_y:.1f})",
                    xy=(pk_x, pk_y),
                    xytext=(0, 8),
                    textcoords="offset points",
                    ha="center",
                    fontsize=thm.tick_fontsize,
                )

        avail_levels = sorted(
            levels if levels is not None else forecasts.interval_levels, reverse=True
        )
        models = list(sub_fc["model"].drop_duplicates().tolist())
        for m_idx, m_name in enumerate(models):
            m_df = sub_fc[sub_fc["model"] == m_name].sort_values("ds")
            st = pal.style_for(m_idx, label=m_name, redundant=redundant_styles)
            target_ax.plot(
                m_df["ds"],
                m_df["yhat"],
                color=st.color,
                linestyle=st.linestyle,
                linewidth=st.linewidth,
                marker=st.marker if len(m_df) <= 32 else None,
                markersize=3.2,
                label=m_name,
                zorder=4,
            )
            for lvl_idx, lvl in enumerate(avail_levels):
                lvl_key = int(lvl) if float(lvl).is_integer() else lvl
                lo_c, hi_c = f"yhat_lo_{lvl_key}", f"yhat_hi_{lvl_key}"
                if lo_c in m_df.columns and hi_c in m_df.columns:
                    alpha = max(
                        0.08, pal.interval_alpha_base - 0.06 * (len(avail_levels) - 1 - lvl_idx)
                    )
                    target_ax.fill_between(
                        m_df["ds"],
                        m_df[lo_c],
                        m_df[hi_c],
                        color=st.color,
                        alpha=alpha,
                        label=f"{m_name} ({lvl_key}% PI)" if len(models) == 1 else None,
                    )

        target_ax.set_title(title or f"Forecast — {chosen_sid} ({chosen_target})")
        target_ax.set_xlabel("Time")
        target_ax.set_ylabel(chosen_target)
        target_ax.legend(loc="best", ncol=2 if len(models) > 3 else 1)
        if created_fig:
            fig.autofmt_xdate()
    return fig, target_ax


def plot_backtest_splits(
    cv: RollingOriginCV,
    dataset: ForecastDataset,
    *,
    ax: Any | None = None,
    palette: str | PaletteAdapter = "okabe_ito",
    theme: str | ThemeConfig | None = None,
    figsize: tuple[float, float] | None = None,
    title: str | None = None,
) -> tuple[Any, Any]:
    """Visualize chronological train and test windows across RollingOriginCV folds."""
    pal = get_palette(palette)
    thm = get_theme(theme)
    bounds = cv.get_fold_boundaries(dataset)

    with use_theme(thm):
        created_fig = ax is None
        if ax is None:
            fig, target_ax = plt.subplots(figsize=figsize or thm.figsize, constrained_layout=True)
        else:
            target_ax = ax
            fig = target_ax.figure
        apply_axes_style(target_ax, thm)

        c_train = pal.color_for(0)
        c_test = pal.color_for(1)
        for b in bounds:
            fid = b["fold_id"]
            target_ax.plot(
                [b["train_start"], b["train_end"]],
                [fid, fid],
                color=c_train,
                linewidth=8,
                solid_capstyle="butt",
                label="Train" if fid == 0 else None,
            )
            target_ax.plot(
                [b["test_start"], b["test_end"]],
                [fid, fid],
                color=c_test,
                linewidth=8,
                solid_capstyle="butt",
                label="Validation/Test" if fid == 0 else None,
            )

        target_ax.set_yticks([b["fold_id"] for b in bounds])
        target_ax.set_yticklabels([f"Fold {b['fold_id']}" for b in bounds])
        target_ax.invert_yaxis()
        target_ax.set_xlabel("Time")
        target_ax.set_title(title or f"Rolling-Origin Cross-Validation ({cv.mode}, h={cv.horizon})")
        target_ax.legend(loc="lower right")
        if created_fig:
            fig.autofmt_xdate()
    return fig, target_ax


def plot_leaderboard(
    leaderboard_df: pd.DataFrame,
    *,
    metric: str = "mae",
    ax: Any | None = None,
    palette: str | PaletteAdapter = "okabe_ito",
    theme: str | ThemeConfig | None = None,
    figsize: tuple[float, float] | None = None,
    title: str | None = None,
) -> tuple[Any, Any]:
    """Plot horizontal ranked model leaderboard with optional 95% confidence intervals."""
    pal = get_palette(palette)
    thm = get_theme(theme)
    df = leaderboard_df.dropna(subset=[metric]).copy()
    df = df.sort_values(metric, ascending=True).reset_index(drop=True)

    with use_theme(thm):
        if ax is None:
            h_fig = max(3.0, 0.42 * len(df) + 1.2)
            fig, ax = plt.subplots(
                figsize=figsize or (thm.figsize[0], h_fig), constrained_layout=True
            )
        else:
            fig = ax.figure
        apply_axes_style(ax, thm)

        y_pos = np.arange(len(df))
        vals = df[metric].to_numpy(dtype=float)
        colors = [pal.color_for(i) for i in range(len(df))]
        ax.barh(y_pos, vals, color=colors, alpha=0.85, height=0.62)

        lo_col = f"{metric}_ci95_lo"
        hi_col = f"{metric}_ci95_hi"
        if lo_col in df.columns and hi_col in df.columns:
            err_lo = np.maximum(0.0, vals - df[lo_col].to_numpy(dtype=float))
            err_hi = np.maximum(0.0, df[hi_col].to_numpy(dtype=float) - vals)
            ax.errorbar(
                vals,
                y_pos,
                xerr=[err_lo, err_hi],
                fmt="none",
                ecolor="#222222",
                elinewidth=1.2,
                capsize=3,
            )

        for idx, v in enumerate(vals):
            ax.text(v, idx, f" {v:.3f}", va="center", ha="left", fontsize=thm.tick_fontsize)

        ax.set_yticks(y_pos)
        ax.set_yticklabels(df["model"])
        ax.invert_yaxis()
        ax.set_xlabel(metric.upper())
        ax.set_title(title or f"Model Leaderboard ({metric.upper()})")
    return fig, ax


def plot_pareto_frontier(
    benchmark_df: pd.DataFrame,
    *,
    metric: str = "mae",
    time_col: str = "fit_time_s",
    ax: Any | None = None,
    palette: str | PaletteAdapter = "okabe_ito",
    theme: str | ThemeConfig | None = None,
    figsize: tuple[float, float] | None = None,
    title: str | None = None,
) -> tuple[Any, Any]:
    """Scatter plot of accuracy vs runtime highlighting the non-dominated Pareto frontier."""
    pal = get_palette(palette)
    thm = get_theme(theme)
    df = benchmark_df.dropna(subset=[metric, time_col]).copy()

    with use_theme(thm):
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize or thm.figsize, constrained_layout=True)
        else:
            fig = ax.figure
        apply_axes_style(ax, thm)

        xs = df[time_col].to_numpy(dtype=float)
        ys = df[metric].to_numpy(dtype=float)
        for i, (_, row) in enumerate(df.iterrows()):
            st = pal.style_for(i)
            ax.scatter(
                row[time_col],
                row[metric],
                color=st.color,
                marker=st.marker,
                s=65,
                zorder=4,
            )
            ax.annotate(
                str(row["model"]),
                xy=(float(row[time_col]), float(row[metric])),
                xytext=(5, 4),
                textcoords="offset points",
                fontsize=thm.tick_fontsize,
            )

        # Compute lower-left Pareto frontier (minimize both time and error)
        order = np.argsort(xs)
        pareto_x: list[float] = []
        pareto_y: list[float] = []
        best_y = np.inf
        for idx in order:
            if ys[idx] <= best_y:
                best_y = float(ys[idx])
                pareto_x.append(float(xs[idx]))
                pareto_y.append(float(ys[idx]))
        if len(pareto_x) >= 2:
            ax.plot(
                pareto_x,
                pareto_y,
                color="#222222",
                linestyle="--",
                linewidth=1.2,
                label="Pareto Frontier",
            )
            ax.legend(loc="best")

        ax.set_xlabel(f"Runtime ({time_col}, seconds)")
        ax.set_ylabel(metric.upper())
        ax.set_title(title or f"Accuracy vs Runtime Pareto Frontier ({metric.upper()})")
    return fig, ax


def plot_horizon_degradation(
    actuals: pd.DataFrame | ForecastDataset,
    forecasts: ForecastResult,
    *,
    metric: str = "mae",
    ax: Any | None = None,
    palette: str | PaletteAdapter = "okabe_ito",
    theme: str | ThemeConfig | None = None,
    figsize: tuple[float, float] | None = None,
    title: str | None = None,
) -> tuple[Any, Any]:
    """Plot error growth as a function of forecast horizon step ``h = 1 .. H``."""
    pal = get_palette(palette)
    thm = get_theme(theme)
    ev = evaluate(actuals, forecasts, metrics=[metric], by_horizon=True)

    with use_theme(thm):
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize or thm.figsize, constrained_layout=True)
        else:
            fig = ax.figure
        apply_axes_style(ax, thm)

        for idx, (m_name, grp) in enumerate(ev.groupby("model", sort=False)):
            grp_s = grp.groupby("horizon_step", as_index=False)[metric].mean()
            st = pal.style_for(idx, label=str(m_name))
            ax.plot(
                grp_s["horizon_step"],
                grp_s[metric],
                color=st.color,
                linestyle=st.linestyle,
                marker=st.marker,
                linewidth=st.linewidth,
                markersize=4.0,
                label=str(m_name),
            )

        ax.set_xlabel("Forecast Horizon Step (h)")
        ax.set_ylabel(metric.upper())
        ax.set_title(title or f"Error Degradation by Horizon ({metric.upper()})")
        ax.legend(loc="best")
    return fig, ax


def plot_calibration(
    actuals: pd.DataFrame | ForecastDataset,
    forecasts: ForecastResult,
    *,
    palette: str | PaletteAdapter = "okabe_ito",
    theme: str | ThemeConfig | None = None,
    figsize: tuple[float, float] | None = None,
    title: str | None = None,
) -> tuple[Any, Any]:
    """Plot reliability diagram (nominal vs empirical coverage) and interval width sharpness."""
    pal = get_palette(palette)
    thm = get_theme(theme)
    cal_df = calibration_summary(actuals, forecasts)

    with use_theme(thm):
        fig, axes = plt.subplots(
            1, 2, figsize=figsize or (thm.figsize[0] * 1.3, thm.figsize[1]), constrained_layout=True
        )
        for ax in axes:
            apply_axes_style(ax, thm)

        ax0, ax1 = axes
        ax0.plot(
            [0, 1],
            [0, 1],
            color="#444444",
            linestyle="--",
            linewidth=1.2,
            label="Ideal Calibration",
        )
        if not cal_df.empty:
            ax0.plot(
                cal_df["nominal_coverage"],
                cal_df["empirical_coverage"],
                color=pal.color_for(0),
                marker="o",
                linewidth=2.0,
                label=forecasts.model_name,
            )
            ax1.bar(
                [f"{v}%" for v in cal_df["level"]],
                cal_df["mpiw"],
                color=pal.color_for(2),
                alpha=0.85,
            )
        ax0.set_xlim(0.0, 1.02)
        ax0.set_ylim(0.0, 1.02)
        ax0.set_xlabel("Nominal Coverage")
        ax0.set_ylabel("Empirical Coverage (PICP)")
        ax0.set_title("Reliability Diagram")
        ax0.legend(loc="lower right")

        ax1.set_xlabel("Prediction Interval Level")
        ax1.set_ylabel("Mean Interval Width (MPIW)")
        ax1.set_title("Interval Sharpness")
        if title:
            fig.suptitle(title, fontsize=thm.title_fontsize, fontweight="semibold")
    return fig, axes


def plot_peak_analysis(
    actuals: pd.DataFrame | ForecastDataset,
    forecasts: ForecastResult,
    *,
    series_id: Any | None = None,
    target: str | None = None,
    model: str | None = None,
    palette: str | PaletteAdapter = "okabe_ito",
    theme: str | ThemeConfig | None = None,
    figsize: tuple[float, float] | None = None,
    title: str | None = None,
) -> tuple[Any, Any]:
    """3-panel peak diagnostics: series peak overlay, peak magnitude parity, and timing error."""
    pal = get_palette(palette)
    thm = get_theme(theme)
    merged = _align_actuals_and_forecasts(actuals, forecasts)
    chosen_model = model or str(merged["model"].iloc[0])
    chosen_target = target or str(merged["target"].iloc[0])
    m_sub = merged[(merged["model"] == chosen_model) & (merged["target"] == chosen_target)]
    chosen_sid = series_id if series_id is not None else m_sub["unique_id"].iloc[0]

    # Collect per-(unique_id, cutoff) peak magnitude & timing errors across all series in model
    true_peaks: list[float] = []
    pred_peaks: list[float] = []
    timing_errs: list[float] = []
    group_keys = ["unique_id"]
    if "cutoff" in m_sub.columns and not m_sub["cutoff"].isna().all():
        group_keys.append("cutoff")
    for _, grp in m_sub.groupby(group_keys, sort=False):
        g_s = grp.sort_values("ds")
        yt = g_s["y_true"].to_numpy(dtype=float)
        yp = g_s["yhat"].to_numpy(dtype=float)
        true_peaks.append(float(np.max(yt)))
        pred_peaks.append(float(np.max(yp)))
        timing_errs.append(float(int(np.argmax(yp)) - int(np.argmax(yt))))

    s_grp = m_sub[m_sub["unique_id"] == chosen_sid].sort_values("ds")

    with use_theme(thm):
        fig, axes = plt.subplots(
            1,
            3,
            figsize=figsize or (thm.figsize[0] * 1.65, thm.figsize[1]),
            constrained_layout=True,
        )
        for ax in axes:
            apply_axes_style(ax, thm)

        # Panel 1: Overlay with peak markers
        ax0, ax1, ax2 = axes
        ax0.plot(
            s_grp["ds"], s_grp["y_true"], color=pal.actual_color, linewidth=1.8, label="Actual"
        )
        ax0.plot(
            s_grp["ds"],
            s_grp["yhat"],
            color=pal.color_for(0),
            linestyle="--",
            linewidth=1.8,
            label=chosen_model,
        )
        if not s_grp.empty:
            t_pk_i = int(np.argmax(s_grp["y_true"].to_numpy(dtype=float)))
            p_pk_i = int(np.argmax(s_grp["yhat"].to_numpy(dtype=float)))
            ax0.scatter(
                [s_grp["ds"].iloc[t_pk_i]],
                [s_grp["y_true"].iloc[t_pk_i]],
                color=pal.actual_color,
                marker="*",
                s=80,
                zorder=6,
            )
            ax0.scatter(
                [s_grp["ds"].iloc[p_pk_i]],
                [s_grp["yhat"].iloc[p_pk_i]],
                color=pal.color_for(1),
                marker="^",
                s=65,
                zorder=6,
            )
        ax0.set_title(f"Peak Overlay ({chosen_sid})")
        ax0.set_xlabel("Time")
        ax0.set_ylabel(chosen_target)
        ax0.legend(loc="best")

        # Panel 2: Peak Magnitude Parity
        tp_arr = np.asarray(true_peaks, dtype=float)
        pp_arr = np.asarray(pred_peaks, dtype=float)
        lo_v = min(float(np.min(tp_arr)), float(np.min(pp_arr)))
        hi_v = max(float(np.max(tp_arr)), float(np.max(pp_arr)))
        ax1.plot([lo_v, hi_v], [lo_v, hi_v], color="#444444", linestyle="--", linewidth=1.1)
        ax1.scatter(tp_arr, pp_arr, color=pal.color_for(0), s=45, alpha=0.85)
        ax1.set_title("Peak Magnitude Parity")
        ax1.set_xlabel("Actual Peak")
        ax1.set_ylabel("Predicted Peak")

        # Panel 3: Peak Timing Error Distribution
        ax2.hist(
            timing_errs,
            bins=max(5, min(15, len(timing_errs) + 1)),
            color=pal.color_for(2),
            alpha=0.85,
            edgecolor="white",
        )
        ax2.axvline(0.0, color="#222222", linestyle="--", linewidth=1.1)
        ax2.set_title("Peak Timing Error (Steps)")
        ax2.set_xlabel("argmax(pred) - argmax(actual)")
        ax2.set_ylabel("Count")

        if title:
            fig.suptitle(title, fontsize=thm.title_fontsize, fontweight="semibold")
    return fig, axes


def plot_residuals(
    actuals: pd.DataFrame | ForecastDataset,
    forecasts: ForecastResult,
    *,
    model: str | None = None,
    target: str | None = None,
    max_lag: int = 15,
    palette: str | PaletteAdapter = "okabe_ito",
    theme: str | ThemeConfig | None = None,
    figsize: tuple[float, float] | None = None,
    title: str | None = None,
) -> tuple[Any, Any]:
    """4-panel residual diagnostic plot: over time, histogram, ACF, and vs fitted."""
    pal = get_palette(palette)
    thm = get_theme(theme)
    merged = _align_actuals_and_forecasts(actuals, forecasts)
    chosen_model = model or str(merged["model"].iloc[0])
    chosen_target = target or str(merged["target"].iloc[0])
    sub = merged[
        (merged["model"] == chosen_model) & (merged["target"] == chosen_target)
    ].sort_values("ds")

    resid = sub["y_true"].to_numpy(dtype=float) - sub["yhat"].to_numpy(dtype=float)
    fitted = sub["yhat"].to_numpy(dtype=float)

    with use_theme(thm):
        fig, axes = plt.subplots(
            2,
            2,
            figsize=figsize or (thm.figsize[0] * 1.25, thm.figsize[1] * 1.35),
            constrained_layout=True,
        )
        for ax in axes.ravel():
            apply_axes_style(ax, thm)

        ax00, ax01, ax10, ax11 = axes.ravel()
        # 1. Residuals over time
        ax00.plot(sub["ds"], resid, color=pal.color_for(0), linewidth=1.2)
        ax00.axhline(0.0, color="#222222", linestyle="--", linewidth=1.0)
        ax00.set_title("Residuals Over Time")
        ax00.set_ylabel("y - yhat")

        # 2. Distribution
        ax01.hist(
            resid,
            bins=min(25, max(6, len(resid) // 4)),
            color=pal.color_for(2),
            alpha=0.85,
            edgecolor="white",
        )
        ax01.axvline(0.0, color="#222222", linestyle="--", linewidth=1.0)
        ax01.set_title("Residual Distribution")
        ax01.set_xlabel("Residual")

        # 3. Autocorrelation
        n = len(resid)
        k_max = min(max_lag, max(1, n - 2))
        centered = resid - np.mean(resid)
        denom = max(float(np.dot(centered, centered)), 1e-12)
        lags = np.arange(1, k_max + 1)
        acfs = [float(np.dot(centered[:-k], centered[k:]) / denom) for k in lags]
        ax10.bar(lags, acfs, color=pal.color_for(1), alpha=0.85, width=0.6)
        bound = 1.96 / np.sqrt(max(n, 1))
        ax10.axhline(bound, color="#444444", linestyle="--", linewidth=0.9)
        ax10.axhline(-bound, color="#444444", linestyle="--", linewidth=0.9)
        ax10.axhline(0.0, color="#222222", linewidth=0.8)
        ax10.set_title("Residual Autocorrelation (ACF)")
        ax10.set_xlabel("Lag")

        # 4. Residuals vs Fitted
        ax11.scatter(fitted, resid, color=pal.color_for(3), s=25, alpha=0.75)
        ax11.axhline(0.0, color="#222222", linestyle="--", linewidth=1.0)
        ax11.set_title("Residuals vs Fitted")
        ax11.set_xlabel("Fitted (yhat)")
        ax11.set_ylabel("Residual")

        if title:
            fig.suptitle(
                title or f"Residual Diagnostics — {chosen_model}",
                fontsize=thm.title_fontsize,
                fontweight="semibold",
            )
    return fig, axes


def plot_series_overview(
    dataset: ForecastDataset,
    *,
    series_ids: Sequence[Any] | None = None,
    target: str | None = None,
    max_series: int = 6,
    rolling_window: int = 7,
    palette: str | PaletteAdapter = "okabe_ito",
    theme: str | ThemeConfig | None = None,
    figsize: tuple[float, float] | None = None,
    title: str | None = None,
) -> tuple[Any, Any]:
    """Small-multiples overview of panel series with rolling mean and observed peak markers."""
    pal = get_palette(palette)
    thm = get_theme(theme)
    sids = (
        list(series_ids)[:max_series] if series_ids is not None else dataset.series_ids[:max_series]
    )
    tgt = target or dataset.schema.primary_target
    df = dataset.to_pandas()
    id_col, time_col = dataset.schema.id_col, dataset.schema.time_col

    n_panels = len(sids)
    n_cols = min(2, n_panels)
    n_rows = int(np.ceil(n_panels / max(1, n_cols)))

    with use_theme(thm):
        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=figsize or (thm.figsize[0] * 1.3, 2.5 * n_rows),
            squeeze=False,
            constrained_layout=True,
        )
        axes_flat = axes.ravel()
        for idx, sid in enumerate(sids):
            ax = axes_flat[idx]
            apply_axes_style(ax, thm)
            grp = df[df[id_col] == sid].sort_values(time_col)
            y_s = grp[tgt]
            ax.plot(grp[time_col], y_s, color=pal.color_for(0), linewidth=1.3, label="Observed")
            if len(y_s) >= rolling_window:
                roll = y_s.rolling(rolling_window, min_periods=1).mean()
                ax.plot(
                    grp[time_col],
                    roll,
                    color=pal.color_for(1),
                    linestyle="--",
                    linewidth=1.4,
                    label=f"MA({rolling_window})",
                )
            pk_i = int(np.argmax(y_s.to_numpy(dtype=float)))
            ax.scatter(
                [grp[time_col].iloc[pk_i]],
                [y_s.iloc[pk_i]],
                color=pal.color_for(2),
                marker="*",
                s=65,
                zorder=5,
            )
            ax.set_title(f"{sid} ({tgt})")
            if idx == 0:
                ax.legend(loc="best", fontsize=thm.tick_fontsize)

        for empty_ax in axes_flat[n_panels:]:
            empty_ax.set_visible(False)

        if title:
            fig.suptitle(title, fontsize=thm.title_fontsize, fontweight="semibold")
    return fig, axes
