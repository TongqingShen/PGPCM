from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn


@dataclass
class PGPCMOutput:
    """PGPCM 单次前向计算的完整物理量。"""

    total_emission: torch.Tensor
    layer_emissions: torch.Tensor
    remaining_stocks: torch.Tensor
    k: torch.Tensor
    q10: torch.Tensor
    thaw_fraction: torch.Tensor
    thawed_carbon: torch.Tensor
    lambda_values: torch.Tensor


def set_seed(seed: int) -> None:
    """统一设置 Python、NumPy 和 PyTorch 随机种子。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def minmax_scale_fixed(x: torch.Tensor, minimum: float, maximum: float) -> torch.Tensor:
    denominator = max(float(maximum) - float(minimum), 1.0e-12)
    return torch.clamp((x - float(minimum)) / denominator, 0.0, 1.0)


def compute_thaw_fraction(alt: torch.Tensor, layer_bounds: torch.Tensor) -> torch.Tensor:
    """按照 ALT 与层界的几何关系计算每层解冻比例。"""
    alt = alt.reshape(-1, 1)
    bounds = layer_bounds.to(device=alt.device, dtype=alt.dtype)
    tops = bounds[:, 0].reshape(1, -1)
    bottoms = bounds[:, 1].reshape(1, -1)
    thickness = bottoms - tops
    thawed = torch.clamp(torch.minimum(alt, bottoms) - tops, min=0.0)
    return torch.clamp(thawed / thickness, 0.0, 1.0)


class MLP(nn.Module):
    def __init__(self, input_size: int, hidden_sizes: Sequence[int]):
        super().__init__()
        if len(hidden_sizes) != 2:
            raise ValueError("当前论文结构要求两个隐藏层。")
        self.network = nn.Sequential(
            nn.Linear(input_size, int(hidden_sizes[0])),
            nn.ReLU(),
            nn.Linear(int(hidden_sizes[0]), int(hidden_sizes[1])),
            nn.ReLU(),
            nn.Linear(int(hidden_sizes[1]), 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class PGPCM(nn.Module):
    """Physics-Guided Permafrost Carbon Model。"""

    input_columns = ["C1", "C2", "C3", "C4", "C5", "ALT", "MAT", "AP", "pH"]

    def __init__(
        self,
        hidden_k: Sequence[int] = (32, 32),
        hidden_q: Sequence[int] = (64, 64),
        k_features: Sequence[str] = ("S", "MAT", "AP"),
        normalization: dict[str, dict[str, float]] | None = None,
        layer_bounds_m: Sequence[Sequence[float]] | None = None,
        epsilon: float = 1.0e-6,
    ):
        super().__init__()
        self.k_features = tuple(k_features)
        self.normalization = normalization or {
            "S": {"min": 0.0, "max": 60.0},
            "MAT": {"min": -20.0, "max": 10.0},
            "AP": {"min": 0.0, "max": 1500.0},
            "pH": {"min": 3.0, "max": 9.0},
        }
        bounds = layer_bounds_m or [[0, 1], [1, 2], [2, 3], [3, 6], [6, 10]]
        self.register_buffer("layer_bounds", torch.tensor(bounds, dtype=torch.float32))
        self.epsilon = float(epsilon)
        self.mlp_k = MLP(len(self.k_features), hidden_k)
        self.mlp_q = MLP(2, hidden_q)
        self.softplus = nn.Softplus()

    @classmethod
    def from_config(cls, model_config: dict[str, Any]) -> "PGPCM":
        return cls(
            hidden_k=model_config["hidden_k"],
            hidden_q=model_config["hidden_q"],
            k_features=model_config["k_features"],
            normalization=model_config["normalization"],
            layer_bounds_m=model_config["layer_bounds_m"],
            epsilon=model_config.get("epsilon", 1.0e-6),
        )

    def _scaled(self, name: str, value: torch.Tensor) -> torch.Tensor:
        limits = self.normalization[name]
        return minmax_scale_fixed(value, limits["min"], limits["max"])

    def estimate_k(self, stocks: torch.Tensor, mat: torch.Tensor, ap: torch.Tensor) -> torch.Tensor:
        surface_stock = stocks[:, 0:1] + stocks[:, 1:2] + stocks[:, 2:3]
        candidates = {
            "S": self._scaled("S", surface_stock),
            "MAT": self._scaled("MAT", mat),
            "AP": self._scaled("AP", ap),
        }
        try:
            features = torch.cat([candidates[name] for name in self.k_features], dim=1)
        except KeyError as exc:
            raise ValueError(f"不支持的 k 输入变量: {exc.args[0]}") from exc
        return self.softplus(self.mlp_k(features)) + self.epsilon

    def estimate_q10(self, ap: torch.Tensor, ph: torch.Tensor) -> torch.Tensor:
        q_input = torch.cat([self._scaled("AP", ap), self._scaled("pH", ph)], dim=1)
        return 1.0 + 4.0 * torch.sigmoid(self.mlp_q(q_input))

    def process_with_parameters(
        self,
        stocks: torch.Tensor,
        alt: torch.Tensor,
        mat: torch.Tensor,
        ap: torch.Tensor,
        ph: torch.Tensor,
        *,
        fixed_k: torch.Tensor | None = None,
        lambda_cap: float | None = None,
    ) -> PGPCMOutput:
        k = fixed_k if fixed_k is not None else self.estimate_k(stocks, mat, ap)
        q10 = self.estimate_q10(ap, ph)
        thaw_fraction = compute_thaw_fraction(alt, self.layer_bounds)
        temperature_response = torch.pow(q10, mat / 10.0).expand_as(stocks)
        lambda_values = thaw_fraction * k.expand_as(stocks) * temperature_response
        if lambda_cap is not None:
            lambda_values = torch.clamp(lambda_values, min=0.0, max=float(lambda_cap))
        layer_emissions = stocks * (1.0 - torch.exp(-lambda_values))
        remaining = stocks * torch.exp(-lambda_values)
        return PGPCMOutput(
            total_emission=layer_emissions.sum(dim=1, keepdim=True),
            layer_emissions=layer_emissions,
            remaining_stocks=remaining,
            k=k,
            q10=q10,
            thaw_fraction=thaw_fraction,
            thawed_carbon=(thaw_fraction * stocks).sum(dim=1, keepdim=True),
            lambda_values=lambda_values,
        )

    def forward(self, inputs: torch.Tensor) -> PGPCMOutput:
        if inputs.ndim != 2 or inputs.shape[1] != 9:
            raise ValueError("PGPCM 输入必须是形状为 (n, 9) 的张量。")
        stocks = inputs[:, :5]
        alt, mat, ap, ph = [inputs[:, index : index + 1] for index in range(5, 9)]
        return self.process_with_parameters(stocks, alt, mat, ap, ph)


def save_checkpoint(path: str, model: PGPCM, config: dict[str, Any], metadata: dict[str, Any]) -> None:
    torch.save({"model_state": model.state_dict(), "config": config, "metadata": metadata}, path)


def load_checkpoint(path: str, device: torch.device) -> tuple[PGPCM, dict[str, Any]]:
    payload = torch.load(path, map_location=device)
    config = payload["config"]
    model = PGPCM.from_config(config["model"]).to(device)
    model.load_state_dict(payload["model_state"], strict=True)
    model.eval()
    return model, payload
