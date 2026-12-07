"""Tests for all 5 forecasting strategies, multivariate ML, quantiles, and lazy errors."""

from __future__ import annotations

import numpy as np
import pytest

from uniforecast import (
    CatBoostForecaster,
    ChronologicalSplitter,
    HistGBForecaster,
    LightGBMForecaster,
    MissingDependencyError,
    RandomForestForecaster,
    RidgeForecaster,
    XGBoostForecaster,
    evaluate,
    make_multivariate_dataset,
    make_panel_dataset,
)


@pytest.mark.parametrize(
    "strategy",
    ["recursive", "direct", "pooled_direct", "dirrec", "multi_output"],
)
def test_all_five_strategies_with_covariates(strategy: str) -> None:
    horizon = 6
    ds, _ = make_panel_dataset(n_series=2, n_steps=70, horizon=horizon, include_covariates=True)
    split = ChronologicalSplitter(test_size=horizon).split(ds)

    model = RidgeForecaster(strategy=strategy, horizon=horizon, lags=[1, 2, 3, 7])  # type: ignore[arg-type]
    model.fit(split.train)
    pred = model.predict(h=horizon, future_df=split.test.future_df, levels=(80,))

    df_p = pred.to_pandas()
    assert len(df_p) == 2 * horizon
    assert np.all(np.isfinite(df_p["yhat"].to_numpy()))
    assert "yhat_lo_80" in df_p.columns and "yhat_hi_80" in df_p.columns

    ev = evaluate(split.test, pred, metrics=["mae", "rmse"])
    assert float(ev["mae"].iloc[0]) < 15.0


def test_multivariate_ml_and_native_quantiles() -> None:
    horizon = 5
    mv_ds = make_multivariate_dataset(n_series=2, n_steps=75)
    split = ChronologicalSplitter(test_size=horizon).split(mv_ds)

    model = HistGBForecaster(
        strategy="pooled_direct",
        horizon=horizon,
        max_iter=40,
        quantiles=[0.1, 0.5, 0.9],
    )
    model.fit(split.train)
    pred = model.predict(
        h=horizon,
        future_df=split.test.future_df,
        levels=(80,),
        quantiles=[0.1, 0.5, 0.9],
    )
    df_p = pred.to_pandas()
    # 2 series * 2 targets * 5 steps = 20 rows
    assert len(df_p) == 20
    assert set(pred.targets) == {"load", "price"}
    assert {"q_0.1", "q_0.5", "q_0.9", "yhat_lo_80", "yhat_hi_80"}.issubset(df_p.columns)

    rf = RandomForestForecaster(strategy="multi_output", horizon=horizon, n_estimators=20, n_jobs=1)
    rf.fit(split.train)
    rf_pred = rf.predict(h=horizon, future_df=split.test.future_df)
    assert len(rf_pred) == 20


def test_live_gbdt_models_and_quantiles() -> None:
    ds, _ = make_panel_dataset(n_series=2, n_steps=65, horizon=5, include_covariates=True)
    split = ChronologicalSplitter(test_size=5).split(ds)

    for cls, kwargs in [
        (LightGBMForecaster, {"n_estimators": 25}),
        (XGBoostForecaster, {"n_estimators": 25}),
        (CatBoostForecaster, {"iterations": 30}),
    ]:
        m = cls(
            strategy="pooled_direct",
            horizon=5,
            quantiles=[0.1, 0.5, 0.9],
            **kwargs,  # type: ignore[arg-type]
        )
        m_cloned = m.clone()
        assert m_cloned.get_params() == m.get_params()
        m.fit(split.train)
        pred = m.predict(
            h=5, future_df=split.test.future_df, levels=(80,), quantiles=[0.1, 0.5, 0.9]
        )
        df_p = pred.to_pandas()
        assert len(df_p) == 10
        assert {"yhat", "q_0.1", "q_0.5", "q_0.9", "yhat_lo_80", "yhat_hi_80"}.issubset(
            df_p.columns
        )
        assert np.all(np.isfinite(df_p["yhat"].to_numpy()))


def test_optional_gbdt_missing_dependency_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    import uniforecast._compat as compat

    def _raise_missing(*args: object, **kwargs: object) -> None:
        raise MissingDependencyError("lightgbm", extra="ml")

    monkeypatch.setattr(compat, "importlib", type("_Fake", (), {"import_module": _raise_missing})())
    ds, _ = make_panel_dataset(n_series=1, n_steps=40, horizon=5, include_covariates=False)
    m = LightGBMForecaster(horizon=5)
    with pytest.raises(MissingDependencyError) as exc_info:
        m.fit(ds)
    assert "uniforecast[ml]" in str(exc_info.value)
