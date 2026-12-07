"""Unified models package exporting all model families and registry helpers."""

from uniforecast.models.base import BaseForecaster, ModelCapabilities, ModelFamily
from uniforecast.models.dl import (
    DartsForecasterAdapter,
    DLinearForecaster,
    GRUForecaster,
    NeuralForecastAdapter,
    NLinearForecaster,
    PatchMLPForecaster,
)
from uniforecast.models.ensemble import EnsembleForecaster
from uniforecast.models.foundation import (
    ChronosForecaster,
    MoiraiForecaster,
    TimeGPTForecaster,
    TimesFMForecaster,
)
from uniforecast.models.ml import (
    CatBoostForecaster,
    HistGBForecaster,
    LightGBMForecaster,
    MLForecastAdapter,
    RandomForestForecaster,
    RidgeForecaster,
    TabularForecaster,
    XGBoostForecaster,
)
from uniforecast.models.registry import ModelRegistry, get_model, list_models, register_model
from uniforecast.models.statistical import (
    DriftForecaster,
    FourierRegressionForecaster,
    HistoricAverageForecaster,
    HoltWintersForecaster,
    NaiveForecaster,
    SeasonalNaiveForecaster,
    SimpleExponentialSmoothing,
    StatsForecastAdapter,
    ThetaForecaster,
    VARForecaster,
    WindowAverageForecaster,
)

__all__ = [
    "BaseForecaster",
    "CatBoostForecaster",
    "ChronosForecaster",
    "DLinearForecaster",
    "DartsForecasterAdapter",
    "DriftForecaster",
    "EnsembleForecaster",
    "FourierRegressionForecaster",
    "GRUForecaster",
    "HistGBForecaster",
    "HistoricAverageForecaster",
    "HoltWintersForecaster",
    "LightGBMForecaster",
    "MLForecastAdapter",
    "ModelCapabilities",
    "ModelFamily",
    "ModelRegistry",
    "MoiraiForecaster",
    "NLinearForecaster",
    "NaiveForecaster",
    "NeuralForecastAdapter",
    "PatchMLPForecaster",
    "RandomForestForecaster",
    "RidgeForecaster",
    "SeasonalNaiveForecaster",
    "SimpleExponentialSmoothing",
    "StatsForecastAdapter",
    "TabularForecaster",
    "ThetaForecaster",
    "TimeGPTForecaster",
    "TimesFMForecaster",
    "VARForecaster",
    "WindowAverageForecaster",
    "XGBoostForecaster",
    "get_model",
    "list_models",
    "register_model",
]
