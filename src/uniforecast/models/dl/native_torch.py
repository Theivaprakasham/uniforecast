"""Lazy-PyTorch native deep learning models: DLinear, NLinear, PatchMLP, and GRU."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from uniforecast._compat import require_optional_dependency
from uniforecast.data.dataset import ForecastDataset
from uniforecast.data.result import ForecastResult
from uniforecast.exceptions import DataValidationError
from uniforecast.models.base import BaseForecaster, ModelCapabilities, ModelFamily
from uniforecast.models.registry import register_model


class _BaseNativeTorchForecaster(BaseForecaster):
    """Shared training loop for lightweight native PyTorch direct multi-horizon models."""

    family = ModelFamily.DEEP_LEARNING
    capabilities = ModelCapabilities(
        univariate=True,
        multivariate=True,
        panel_global=True,
        supports_future_covariates=True,
        supports_probabilistic=True,
        supports_quantiles=True,
        requires_fixed_horizon=True,
    )

    def __init__(
        self,
        *,
        input_size: int = 28,
        horizon: int = 14,
        epochs: int = 50,
        lr: float = 1e-3,
        batch_size: int = 32,
        device: str = "auto",
        seed: int = 42,
        name: str | None = None,
    ) -> None:
        super().__init__(name=name)
        self.input_size = int(input_size)
        self.horizon = int(horizon)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.batch_size = int(batch_size)
        self.device = device
        self.seed = int(seed)
        self._net: Any = None
        self._resolved_device: Any = None
        self._resid_std: dict[str, float] = {}
        self._scales: dict[tuple[Any, str], tuple[float, float]] = {}
        self._futr_mean: np.ndarray = np.empty(0, dtype=np.float32)
        self._futr_std: np.ndarray = np.empty(0, dtype=np.float32)

    def _resolve_device(self, torch: Any) -> Any:
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)

    def _build_network(self, n_targets: int, n_futr: int, torch_nn: Any) -> Any:
        raise NotImplementedError

    def _fit(self, dataset: ForecastDataset) -> None:
        torch = require_optional_dependency("torch", extra="dl", purpose=self.name)
        nn = torch.nn
        torch.manual_seed(self.seed)
        dev = self._resolve_device(torch)
        self._resolved_device = dev

        df = dataset.to_pandas()
        targets = dataset.schema.target_cols
        futr_cols = list(dataset.schema.future_covariates)
        n_targets = len(targets)
        n_futr = len(futr_cols)

        if futr_cols:
            raw_f = df[futr_cols].to_numpy(dtype=np.float32)
            self._futr_mean = raw_f.mean(axis=0)
            self._futr_std = np.maximum(raw_f.std(axis=0), 1e-4)
        else:
            self._futr_mean = np.empty(0, dtype=np.float32)
            self._futr_std = np.empty(0, dtype=np.float32)

        X_wins: list[np.ndarray] = []
        F_wins: list[np.ndarray] = []
        Y_wins: list[np.ndarray] = []
        self._scales = {}

        for sid, grp in df.groupby(dataset.schema.id_col, sort=False):
            mat = grp[targets].to_numpy(dtype=np.float32)
            mean = mat.mean(axis=0)
            std = np.maximum(mat.std(axis=0), 1e-4)
            for idx_t, tgt in enumerate(targets):
                self._scales[(sid, tgt)] = (float(mean[idx_t]), float(std[idx_t]))
            mat_norm = (mat - mean) / std
            if futr_cols:
                f_mat = (
                    grp[futr_cols].to_numpy(dtype=np.float32) - self._futr_mean
                ) / self._futr_std
            else:
                f_mat = np.zeros((len(grp), 0), dtype=np.float32)

            n = len(grp)
            for t in range(self.input_size, n - self.horizon + 1):
                X_wins.append(mat_norm[t - self.input_size : t])
                Y_wins.append(mat_norm[t : t + self.horizon])
                F_wins.append(f_mat[t : t + self.horizon])

        if not X_wins:
            raise DataValidationError(
                f"{self.name} requires series length >= input_size + horizon ({self.input_size + self.horizon})."
            )

        X_t = torch.tensor(np.stack(X_wins), dtype=torch.float32, device=dev)
        Y_t = torch.tensor(np.stack(Y_wins), dtype=torch.float32, device=dev)
        F_t = torch.tensor(np.stack(F_wins), dtype=torch.float32, device=dev)

        self._net = self._build_network(n_targets, n_futr, nn).to(dev)
        opt = torch.optim.Adam(self._net.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()

        n_samples = len(X_t)
        self._net.train()
        for _ in range(self.epochs):
            perm = torch.randperm(n_samples, device=dev)
            for start in range(0, n_samples, self.batch_size):
                idx = perm[start : start + self.batch_size]
                opt.zero_grad()
                pred = self._net(X_t[idx], F_t[idx])
                loss = loss_fn(pred, Y_t[idx])
                loss.backward()
                opt.step()

        self._net.eval()
        with torch.no_grad():
            resid = (Y_t - self._net(X_t, F_t)).detach().cpu().numpy()
        self._resid_std = {
            tgt: max(float(np.std(resid[:, :, idx_t])), 1e-4) for idx_t, tgt in enumerate(targets)
        }

    def _predict(
        self,
        h: int,
        dataset: ForecastDataset,
        future_df: pd.DataFrame | None,
        levels: list[int | float] | None,
        quantiles: list[float] | None,
    ) -> ForecastResult:
        if h > self.horizon:
            raise DataValidationError(
                f"{self.name} was fitted with horizon={self.horizon}, got h={h}."
            )
        torch = require_optional_dependency("torch", extra="dl", purpose=self.name)
        dev = self._resolved_device or self._resolve_device(torch)
        df = dataset.to_pandas()
        targets = dataset.schema.target_cols
        futr_cols = list(dataset.schema.future_covariates)
        futr_grid = dataset.make_future_dataframe(self.horizon, future_df=future_df)

        point_preds: dict[tuple[Any, str], np.ndarray] = {}
        std_preds: dict[tuple[Any, str], np.ndarray] = {}

        self._net.eval()
        for sid, grp in df.groupby(dataset.schema.id_col, sort=False):
            mat = grp[targets].to_numpy(dtype=np.float32)[-self.input_size :]
            means = np.array([self._scales[(sid, t)][0] for t in targets], dtype=np.float32)
            stds = np.array([self._scales[(sid, t)][1] for t in targets], dtype=np.float32)
            mat_norm = (mat - means) / stds
            if futr_cols:
                f_sub = futr_grid[futr_grid[dataset.schema.id_col] == sid]
                f_arr = (
                    f_sub[futr_cols].to_numpy(dtype=np.float32)[: self.horizon] - self._futr_mean
                ) / self._futr_std
            else:
                f_arr = np.zeros((self.horizon, 0), dtype=np.float32)

            with torch.no_grad():
                x_in = torch.tensor(mat_norm[None, :, :], dtype=torch.float32, device=dev)
                f_in = torch.tensor(f_arr[None, :, :], dtype=torch.float32, device=dev)
                pred_norm = self._net(x_in, f_in).squeeze(0).detach().cpu().numpy()

            pred = pred_norm * stds + means
            for idx_t, tgt in enumerate(targets):
                point_preds[(sid, tgt)] = pred[:h, idx_t].astype(float)
                std_preds[(sid, tgt)] = np.full(
                    h, self._resid_std[tgt] * float(stds[idx_t]), dtype=float
                )

        return self._build_forecast_result(
            dataset=dataset,
            h=h,
            point_preds=point_preds,
            std_preds=std_preds,
            future_df=future_df,
            levels=levels,
            quantiles=quantiles,
        )


@register_model("dlinear")
class DLinearForecaster(_BaseNativeTorchForecaster):
    """Native PyTorch DLinear (Zeng et al. 2023) decomposition + linear forecaster."""

    def __init__(
        self,
        *,
        input_size: int = 28,
        horizon: int = 14,
        kernel_size: int = 7,
        epochs: int = 50,
        lr: float = 5e-3,
        batch_size: int = 32,
        device: str = "auto",
        seed: int = 42,
        name: str | None = None,
    ) -> None:
        super().__init__(
            input_size=input_size,
            horizon=horizon,
            epochs=epochs,
            lr=lr,
            batch_size=batch_size,
            device=device,
            seed=seed,
            name=name,
        )
        self.kernel_size = max(3, int(kernel_size) | 1)

    def _build_network(self, n_targets: int, n_futr: int, nn: Any) -> Any:
        input_size = self.input_size
        horizon = self.horizon
        kernel = self.kernel_size

        class _DLinearNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.avg = nn.AvgPool1d(kernel_size=kernel, stride=1, padding=kernel // 2)
                self.trend_lin = nn.Linear(input_size, horizon)
                self.seas_lin = nn.Linear(input_size, horizon)
                self.futr_proj = nn.Linear(n_futr, n_targets) if n_futr > 0 else None

            def forward(self, x: Any, f: Any) -> Any:
                # x: (B, L, C) -> (B, C, L)
                x_t = x.transpose(1, 2)
                trend = self.avg(x_t)[:, :, :input_size]
                seasonal = x_t - trend
                out = self.trend_lin(trend) + self.seas_lin(seasonal)
                out = out.transpose(1, 2)  # (B, H, C)
                if self.futr_proj is not None and f.shape[-1] > 0:
                    out = out + self.futr_proj(f)
                return out

        return _DLinearNet()


@register_model("nlinear")
class NLinearForecaster(_BaseNativeTorchForecaster):
    """Native PyTorch NLinear (Zeng et al. 2023) last-value-anchored linear forecaster."""

    def __init__(
        self,
        *,
        input_size: int = 28,
        horizon: int = 14,
        epochs: int = 60,
        lr: float = 5e-3,
        batch_size: int = 32,
        device: str = "auto",
        seed: int = 42,
        name: str | None = None,
    ) -> None:
        super().__init__(
            input_size=input_size,
            horizon=horizon,
            epochs=epochs,
            lr=lr,
            batch_size=batch_size,
            device=device,
            seed=seed,
            name=name,
        )

    def _build_network(self, n_targets: int, n_futr: int, nn: Any) -> Any:
        input_size = self.input_size
        horizon = self.horizon

        class _NLinearNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = nn.Linear(input_size, horizon)
                self.futr_proj = nn.Linear(n_futr, n_targets) if n_futr > 0 else None

            def forward(self, x: Any, f: Any) -> Any:
                # Subtract last observed step before linear projection, then add back
                seq_last = x[:, -1:, :].detach()
                x_centered = (x - seq_last).transpose(1, 2)
                out = self.linear(x_centered).transpose(1, 2) + seq_last
                if self.futr_proj is not None and f.shape[-1] > 0:
                    out = out + self.futr_proj(f)
                return out

        return _NLinearNet()


@register_model("patch_mlp")
class PatchMLPForecaster(_BaseNativeTorchForecaster):
    """Native PyTorch PatchMLP mixer-style multi-horizon forecaster."""

    def __init__(
        self,
        *,
        input_size: int = 28,
        horizon: int = 14,
        patch_len: int = 7,
        hidden_dim: int = 64,
        epochs: int = 50,
        lr: float = 3e-3,
        batch_size: int = 32,
        device: str = "auto",
        seed: int = 42,
        name: str | None = None,
    ) -> None:
        super().__init__(
            input_size=input_size,
            horizon=horizon,
            epochs=epochs,
            lr=lr,
            batch_size=batch_size,
            device=device,
            seed=seed,
            name=name,
        )
        self.patch_len = max(1, int(patch_len))
        self.hidden_dim = int(hidden_dim)

    def _build_network(self, n_targets: int, n_futr: int, nn: Any) -> Any:
        input_size = self.input_size
        horizon = self.horizon
        hidden_dim = self.hidden_dim

        class _PatchMLPNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                in_dim = input_size * n_targets + horizon * n_futr
                self.net = nn.Sequential(
                    nn.Linear(in_dim, hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, horizon * n_targets),
                )

            def forward(self, x: Any, f: Any) -> Any:
                b = x.shape[0]
                flat = x.reshape(b, -1)
                if f.shape[-1] > 0:
                    import torch

                    flat = torch.cat([flat, f.reshape(b, -1)], dim=-1)
                return self.net(flat).reshape(b, horizon, n_targets)

        return _PatchMLPNet()


@register_model("gru")
class GRUForecaster(_BaseNativeTorchForecaster):
    """Native PyTorch multi-layer GRU encoder with direct multi-horizon projection head."""

    def __init__(
        self,
        *,
        input_size: int = 28,
        horizon: int = 14,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
        epochs: int = 50,
        lr: float = 3e-3,
        batch_size: int = 32,
        device: str = "auto",
        seed: int = 42,
        name: str | None = None,
    ) -> None:
        super().__init__(
            input_size=input_size,
            horizon=horizon,
            epochs=epochs,
            lr=lr,
            batch_size=batch_size,
            device=device,
            seed=seed,
            name=name,
        )
        self.hidden_size = int(hidden_size)
        self.num_layers = max(1, int(num_layers))
        self.dropout = float(dropout)

    def _build_network(self, n_targets: int, n_futr: int, nn: Any) -> Any:
        horizon = self.horizon
        hidden_size = self.hidden_size
        num_layers = self.num_layers
        dropout = self.dropout if num_layers > 1 else 0.0

        class _GRUNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.gru = nn.GRU(
                    input_size=n_targets,
                    hidden_size=hidden_size,
                    num_layers=num_layers,
                    batch_first=True,
                    dropout=dropout,
                )
                in_head = hidden_size + horizon * n_futr
                self.head = nn.Sequential(
                    nn.Linear(in_head, hidden_size),
                    nn.GELU(),
                    nn.Linear(hidden_size, horizon * n_targets),
                )

            def forward(self, x: Any, f: Any) -> Any:
                import torch

                b = x.shape[0]
                _, h_last = self.gru(x)
                ctx = h_last[-1]
                if f.shape[-1] > 0:
                    ctx = torch.cat([ctx, f.reshape(b, -1)], dim=-1)
                return self.head(ctx).reshape(b, horizon, n_targets)

        return _GRUNet()
