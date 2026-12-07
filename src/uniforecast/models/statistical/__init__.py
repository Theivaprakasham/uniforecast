"""Statistical forecasting models exports."""

from uniforecast.models.statistical.baselines import (
    DriftForecaster,
    HistoricAverageForecaster,
    NaiveForecaster,
    SeasonalNaiveForecaster,
    WindowAverageForecaster,
)
from uniforecast.models.statistical.classical import (
    FourierRegressionForecaster,
    HoltWintersForecaster,
    SimpleExponentialSmoothing,
    ThetaForecaster,
    VARForecaster,
)
from uniforecast.models.statistical.nixtla_stats import StatsForecastAdapter

__all__ = [
    "DriftForecaster",
    "FourierRegressionForecaster",
    "HistoricAverageForecaster",
    "HoltWintersForecaster",
    "NaiveForecaster",
    "SeasonalNaiveForecaster",
    "SimpleExponentialSmoothing",
    "StatsForecastAdapter",
    "ThetaForecaster",
    "VARForecaster",
    "WindowAverageForecaster",
]
