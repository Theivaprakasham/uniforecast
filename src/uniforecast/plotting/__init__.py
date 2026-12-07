"""Publication-grade, color-blind-safe visualization exports."""

from uniforecast.plotting.charts import (
    plot_backtest_splits,
    plot_calibration,
    plot_forecast,
    plot_horizon_degradation,
    plot_leaderboard,
    plot_pareto_frontier,
    plot_peak_analysis,
    plot_residuals,
    plot_series_overview,
)
from uniforecast.plotting.palettes import (
    BUILTIN_PALETTES,
    PaletteAdapter,
    SeriesStyle,
    get_palette,
    list_palettes,
    register_palette,
)
from uniforecast.plotting.themes import (
    BUILTIN_THEMES,
    ThemeConfig,
    get_theme,
    save_publication_figure,
    set_theme,
    use_theme,
)

__all__ = [
    "BUILTIN_PALETTES",
    "BUILTIN_THEMES",
    "PaletteAdapter",
    "SeriesStyle",
    "ThemeConfig",
    "get_palette",
    "get_theme",
    "list_palettes",
    "plot_backtest_splits",
    "plot_calibration",
    "plot_forecast",
    "plot_horizon_degradation",
    "plot_leaderboard",
    "plot_pareto_frontier",
    "plot_peak_analysis",
    "plot_residuals",
    "plot_series_overview",
    "register_palette",
    "save_publication_figure",
    "set_theme",
    "use_theme",
]
