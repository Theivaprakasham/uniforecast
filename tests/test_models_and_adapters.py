"""Tests for statistical, ensemble, registry, and mocked foundation/DL adapters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from uniforecast import (
    ChronologicalSplitter,
    ChronosForecaster,
    DLinearForecaster,
    DriftForecaster,
    EnsembleForecaster,
    FourierRegressionForecaster,
    GRUForecaster,
    HistoricAverageForecaster,
    HoltWintersForecaster,
    MoiraiForecaster,
    NaiveForecaster,
    NLinearForecaster,
    PatchMLPForecaster,
    RidgeForecaster,
    RollingOriginCV,
    SeasonalNaiveForecaster,
    SimpleExponentialSmoothing,
    ThetaForecaster,
    TimeGPTForecaster,
    TimesFMForecaster,
    VARForecaster,
    WindowAverageForecaster,
    get_model,
    list_models,
    make_multivariate_dataset,
    make_panel_dataset,
)


def test_statistical_models_and_registry() -> None:
    assert "theta" in list_models(family="statistical")
    assert "ridge" in list_models(family="ml")
    assert isinstance(get_model("naive"), NaiveForecaster)

    ds, _ = make_panel_dataset(n_series=2, n_steps=60, horizon=7, include_covariates=True)
    split = ChronologicalSplitter(test_size=7).split(ds)

    models = [
        NaiveForecaster(),
        SeasonalNaiveForecaster(season_length=7),
        HistoricAverageForecaster(),
        DriftForecaster(),
        WindowAverageForecaster(window_size=7),
        SimpleExponentialSmoothing(),
        HoltWintersForecaster(season_length=7),
        ThetaForecaster(season_length=7),
        FourierRegressionForecaster(periods=(7, 30)),
    ]
    for m in models:
        m.fit(split.train)
        pred = m.predict(
            h=7, future_df=split.test.future_df, levels=(80, 95), quantiles=[0.1, 0.5, 0.9]
        )
        df_p = pred.to_pandas()
        assert len(df_p) == 14
        assert {"yhat", "q_0.1", "q_0.9", "yhat_lo_95", "yhat_hi_95"}.issubset(df_p.columns)


def test_var_multivariate_and_ensembles() -> None:
    mv_ds = make_multivariate_dataset(n_series=2, n_steps=60)
    split = ChronologicalSplitter(test_size=6).split(mv_ds)
    var = VARForecaster(maxlags=3).fit(split.train)
    pred = var.predict(h=6, future_df=split.test.future_df, levels=(90,))
    assert len(pred) == 24

    ds, _ = make_panel_dataset(n_series=2, n_steps=70, horizon=6, include_covariates=True)
    sp = ChronologicalSplitter(test_size=6).split(ds)
    for method in ("mean", "median", "inverse_error", "nnls"):
        ens = EnsembleForecaster(
            models=[
                SeasonalNaiveForecaster(season_length=7),
                ThetaForecaster(season_length=7),
                RidgeForecaster(strategy="pooled_direct", horizon=6),
            ],
            method=method,  # type: ignore[arg-type]
            cv=RollingOriginCV(horizon=6, n_windows=2),
            horizon=6,
        )
        ens.fit(sp.train)
        e_pred = ens.predict(h=6, future_df=sp.test.future_df, levels=(80,))
        assert len(e_pred) == 12
        assert np.isclose(np.sum(ens.weights_), 1.0, atol=1e-6)


def test_mocked_foundation_adapters() -> None:
    ds, _ = make_panel_dataset(n_series=2, n_steps=40, horizon=5, include_covariates=True)
    split = ChronologicalSplitter(test_size=5).split(ds)

    # 1. Mock Chronos-Bolt (predict_quantiles)
    class _MockBolt:
        def predict_quantiles(
            self, context: Any, prediction_length: int, quantile_levels: list[float]
        ) -> tuple[np.ndarray, np.ndarray]:
            b = len(context)
            med = np.ones((b, prediction_length)) * 55.0
            qs = np.stack([med - 5.0, med, med + 5.0], axis=-1)
            return qs, med

    c_bolt = ChronosForecaster(model_id="amazon/chronos-bolt-small", _pipeline=_MockBolt())
    c_bolt.fit(split.train)
    res_bolt = c_bolt.predict(h=5, quantiles=[0.1, 0.5, 0.9], levels=(80,))
    assert len(res_bolt) == 10
    assert "q_0.1" in res_bolt.quantile_cols

    # 2. Mock Chronos-2 (predict_df with covariates)
    class _MockChronos2:
        def predict_df(
            self,
            df: pd.DataFrame,
            future_df: pd.DataFrame | None,
            prediction_length: int,
            quantile_levels: list[float],
            id_column: str,
            timestamp_column: str,
            target: Any,
        ) -> pd.DataFrame:
            assert future_df is not None
            out = future_df[[id_column, timestamp_column]].copy()
            out["predictions"] = 60.0
            for q in quantile_levels:
                out[str(q)] = 60.0 + (q - 0.5) * 10.0
            return out

    c2 = ChronosForecaster(model_id="amazon/chronos-2", _pipeline=_MockChronos2())
    c2.fit(split.train)
    res_c2 = c2.predict(h=5, future_df=split.test.future_df, quantiles=[0.1, 0.5, 0.9])
    assert len(res_c2) == 10

    # 3. Mock TimesFM 2.5 (forecast_with_covariates)
    class _MockTimesFM:
        def forecast_with_covariates(
            self, inputs: Any, **kwargs: Any
        ) -> tuple[np.ndarray, np.ndarray]:
            b = len(inputs)
            pt = np.full((b, 5), 58.0)
            q = np.zeros((b, 5, 10))
            q[:, :, 0] = 58.0
            for idx_q in range(1, 10):
                q[:, :, idx_q] = 50.0 + idx_q * 1.5
            return pt, q

    tfm = TimesFMForecaster(_model=_MockTimesFM()).fit(split.train)
    res_tfm = tfm.predict(h=5, future_df=split.test.future_df, quantiles=[0.1, 0.5, 0.9])
    assert len(res_tfm) == 10
    assert "q_0.9" in res_tfm.quantile_cols

    # 4. Mock Moirai 2.0
    @dataclass
    class _MockMoiraiFc:
        h: int

        def quantile(self, q: float) -> np.ndarray:
            return np.full(self.h, 52.0 + (q - 0.5) * 8.0)

    class _MockMoiraiPredictor:
        def predict(self, entries: list[dict[str, Any]]) -> list[_MockMoiraiFc]:
            return [_MockMoiraiFc(5) for _ in entries]

    moirai = MoiraiForecaster(prediction_length=5, _predictor=_MockMoiraiPredictor()).fit(
        split.train
    )
    res_moirai = moirai.predict(h=5, future_df=split.test.future_df, levels=(80,))
    assert len(res_moirai) == 10

    # 5. Mock TimeGPT
    class _MockTimeGPTClient:
        def forecast(self, df: pd.DataFrame, h: int, **kwargs: Any) -> pd.DataFrame:
            rows = []
            for sid, grp in df.groupby("unique_id", sort=False):
                fut = pd.date_range(grp["ds"].max(), periods=h + 1, freq="D")[1:]
                for d in fut:
                    rows.append(
                        {
                            "unique_id": sid,
                            "ds": d,
                            "TimeGPT": 57.0,
                            "TimeGPT-lo-80": 52.0,
                            "TimeGPT-hi-80": 62.0,
                        }
                    )
            return pd.DataFrame(rows)

    tgpt = TimeGPTForecaster(_client=_MockTimeGPTClient()).fit(split.train)
    res_tgpt = tgpt.predict(h=5, future_df=split.test.future_df, levels=(80,))
    assert len(res_tgpt) == 10
    assert "yhat_lo_80" in res_tgpt.df.columns


def test_native_pytorch_dl_models_univariate_and_multivariate() -> None:
    ds, _ = make_panel_dataset(n_series=2, n_steps=50, horizon=5, include_covariates=True)
    split = ChronologicalSplitter(test_size=5).split(ds)

    for cls in (DLinearForecaster, NLinearForecaster, PatchMLPForecaster, GRUForecaster):
        m = cls(input_size=14, horizon=5, epochs=5, batch_size=16)
        assert m.clone().get_params() == m.get_params()
        m.fit(split.train)
        pred = m.predict(
            h=5, future_df=split.test.future_df, levels=(80,), quantiles=[0.1, 0.5, 0.9]
        )
        assert len(pred) == 10
        assert {"yhat", "q_0.1", "q_0.9", "yhat_lo_80", "yhat_hi_80"}.issubset(pred.df.columns)

    mv_ds = make_multivariate_dataset(n_series=2, n_steps=50)
    mv_split = ChronologicalSplitter(test_size=5).split(mv_ds)
    nlin_mv = NLinearForecaster(input_size=14, horizon=5, epochs=5).fit(mv_split.train)
    mv_pred = nlin_mv.predict(h=5, future_df=mv_split.test.future_df)
    assert len(mv_pred) == 20
    assert set(mv_pred.targets) == {"load", "price"}
