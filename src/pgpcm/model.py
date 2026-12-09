from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")

import numpy as np
import torch
import torch.nn as nn

from .config import EPS_MINMAX, K_FEATURES, LAYER_BOUNDS, LAYER_THICKNESS, MIN_MAX, SEED


def select_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


DEVICE = select_device()
_SCALAR_TENSOR_CACHE: Dict[Tuple[float, torch.device, torch.dtype], torch.Tensor] = {}
_LAYER_TENSOR_CACHE: Dict[Tuple[torch.device, torch.dtype], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except TypeError:
        torch.use_deterministic_algorithms(True)




def minmax_scale_fixed(x: torch.Tensor, vmin: float, vmax: float) -> torch.Tensor:
    vmin_t = cached_scalar_tensor(vmin, x)
    vmax_t = cached_scalar_tensor(vmax, x)
    x_hat = (x - vmin_t) / (vmax_t - vmin_t + EPS_MINMAX)
    return torch.clamp(x_hat, 0.0, 1.0)


def cached_scalar_tensor(value: float, ref: torch.Tensor) -> torch.Tensor:
    key = (float(value), ref.device, ref.dtype)
    tensor = _SCALAR_TENSOR_CACHE.get(key)
    if tensor is None:
        tensor = torch.tensor(value, dtype=ref.dtype, device=ref.device)
        _SCALAR_TENSOR_CACHE[key] = tensor
    return tensor


def layer_tensors(ref: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (ref.device, ref.dtype)
    tensors = _LAYER_TENSOR_CACHE.get(key)
    if tensors is None:
        z_top = torch.tensor([top for top, _ in LAYER_BOUNDS], dtype=ref.dtype, device=ref.device).view(1, -1)
        z_bot = torch.tensor([bottom for _, bottom in LAYER_BOUNDS], dtype=ref.dtype, device=ref.device).view(1, -1)
        thickness = torch.tensor(LAYER_THICKNESS, dtype=ref.dtype, device=ref.device).view(1, -1)
        tensors = (z_top, z_bot, thickness)
        _LAYER_TENSOR_CACHE[key] = tensors
    return tensors


def compute_f_tensor(alt_tensor: torch.Tensor) -> torch.Tensor:
    alt = alt_tensor.unsqueeze(1) if alt_tensor.dim() == 1 else alt_tensor
    z_top, z_bot, thickness = layer_tensors(alt)
    unfrozen = torch.clamp(torch.minimum(alt, z_bot) - z_top, min=0.0)
    return torch.clamp(unfrozen / thickness, 0.0, 1.0)


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: Tuple[int, int], out_dim: int = 1):
        super().__init__()
        h1, h2 = hidden
        self.net = nn.Sequential(
            nn.Linear(in_dim, h1),
            nn.ReLU(inplace=True),
            nn.Linear(h1, h2),
            nn.ReLU(inplace=True),
            nn.Linear(h2, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class KiQ10LayeredModel(nn.Module):
    def __init__(
        self,
        hidden_k: Tuple[int, int] = (16, 16),
        hidden_q: Tuple[int, int] = (16, 16),
        k_features: List[str] | None = None,
        eps: float = 1e-6,
        minmax_cfg: Dict[str, Dict[str, float]] | None = None,
    ):
        super().__init__()
        self.eps = eps
        self.minmax = minmax_cfg if minmax_cfg is not None else MIN_MAX
        self.k_features = k_features if k_features is not None else ["S", "MAT"]
        self.mlp_k = MLP(in_dim=len(self.k_features), hidden=hidden_k, out_dim=1)
        self.mlp_q = MLP(in_dim=2, hidden=hidden_q, out_dim=1)
        self.softplus = nn.Softplus()
        self.sigmoid = nn.Sigmoid()

    def _build_k_input(self, S_hat: torch.Tensor, MAT_hat: torch.Tensor, AP_hat: torch.Tensor) -> torch.Tensor:
        feats = []
        for name in self.k_features:
            if name == "S":
                feats.append(S_hat)
            elif name == "MAT":
                feats.append(MAT_hat)
            elif name == "AP":
                feats.append(AP_hat)
            else:
                raise ValueError(f"Unsupported k feature: {name}")
        return torch.cat(feats, dim=1)

    def forward(self, X: torch.Tensor):
        C1, C2, C3, C4, C5, ALT, MAT, AP, pH = torch.split(X, 1, dim=1)
        S_raw = C1 + C2 + C3
        S_hat = minmax_scale_fixed(S_raw, self.minmax["S"]["min"], self.minmax["S"]["max"])
        MAT_hat = minmax_scale_fixed(MAT, self.minmax["MAT"]["min"], self.minmax["MAT"]["max"])
        AP_hat = minmax_scale_fixed(AP, self.minmax["AP"]["min"], self.minmax["AP"]["max"])
        pH_hat = minmax_scale_fixed(pH, self.minmax["pH"]["min"], self.minmax["pH"]["max"])
        k_in = self._build_k_input(S_hat, MAT_hat, AP_hat)
        k_val = self.softplus(self.mlp_k(k_in)) + self.eps
        q_raw = self.mlp_q(torch.cat([AP_hat, pH_hat], dim=1))
        Q10 = 1.0 + 4.0 * self.sigmoid(q_raw)
        f = compute_f_tensor(ALT)
        C_stack = torch.cat([C1, C2, C3, C4, C5], dim=1)
        temp_factor = torch.pow(Q10, MAT / 10.0).expand_as(C_stack)
        lam = f * k_val.expand_as(C_stack) * temp_factor
        R_i = C_stack * (1.0 - torch.exp(-lam))
        R_hat = torch.sum(R_i, dim=1, keepdim=True)
        M = torch.sum(f * C_stack, dim=1, keepdim=True)
        return R_hat, k_val, Q10, f, M


def _tuple2(value: Any, default: Tuple[int, int]) -> Tuple[int, int]:
    if isinstance(value, tuple):
        return value
    if isinstance(value, list):
        return tuple(value)  # type: ignore[return-value]
    return default


@torch.no_grad()
def load_model_for_inference(checkpoint_path: Path | str | None = None, device: str = "cpu"):
    """Load the published Rh checkpoint or an explicitly supplied model."""
    if checkpoint_path is None:
        checkpoint_path = Path(__file__).parent / "weights" / "pgpcm_rh136.pt"
    ckpt = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
    cfg = ckpt.get("config", {})
    hidden_k = _tuple2(cfg.get("HIDDEN_K"), (16, 16))
    hidden_q = _tuple2(cfg.get("HIDDEN_Q"), (16, 16))
    minmax = cfg.get("MIN_MAX", MIN_MAX)
    k_features = cfg.get("K_FEATURES", K_FEATURES)
    model = KiQ10LayeredModel(hidden_k=hidden_k, hidden_q=hidden_q, k_features=k_features, minmax_cfg=minmax).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    return model, cfg
