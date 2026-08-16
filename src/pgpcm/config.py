from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG: dict[str, Any] = {
    "seed": 42,
    "device": "auto",
    "model": {
        "hidden_k": [32, 32],
        "hidden_q": [64, 64],
        "k_features": ["S", "MAT", "AP"],
        "epsilon": 1.0e-6,
        "layer_bounds_m": [[0.0, 1.0], [1.0, 2.0], [2.0, 3.0], [3.0, 6.0], [6.0, 10.0]],
        "normalization": {
            "S": {"min": 0.0, "max": 60.0},
            "MAT": {"min": -20.0, "max": 10.0},
            "AP": {"min": 0.0, "max": 1500.0},
            "pH": {"min": 3.0, "max": 9.0},
        },
    },
    "training": {
        "data_path": None,
        "sheet": 0,
        "output_dir": "outputs/training",
        "folds": 5,
        "batch_size": 16,
        "epochs": 6000,
        "learning_rate": 0.0013,
        "weight_decay": 1.0e-6,
    },
    "projection": {
        "baseline_path": None,
        "future_manifest": None,
        "checkpoint_path": None,
        "output_dir": "outputs/future",
        "chunk_size": 200000,
        "surface_input_ratio": 0.006,
        "apply_surface_input": True,
        "save_grid_outputs": False,
    },
    "historical": {
        "baseline_path": None,
        "historical_manifest": None,
        "checkpoint_path": None,
        "output_dir": "outputs/history",
        "chunk_size": 200000,
        "lambda_cap": 0.5,
        "surface_input_ratio": 0.01,
        "remove_surface_input": True,
        "save_grid_outputs": False,
    },
}


def _deep_update(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """递归合并配置，同时保留未被覆盖的默认值。"""
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path: str | Path) -> dict[str, Any]:
    """读取 YAML 配置并与安全的通用默认配置合并。"""
    config_path = Path(path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        user_config = yaml.safe_load(handle) or {}
    if not isinstance(user_config, dict):
        raise ValueError("配置文件顶层必须是键值映射。")
    config = _deep_update(deepcopy(DEFAULT_CONFIG), user_config)
    config["_config_path"] = str(config_path)
    config["_config_dir"] = str(config_path.parent)
    return config


def resolve_path(config: dict[str, Any], value: str | Path | None, *, required: bool = True) -> Path | None:
    """相对路径以配置文件所在目录为基准解析。"""
    if value in (None, ""):
        if required:
            raise ValueError("配置中缺少必需的文件路径。")
        return None
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path(config.get("_config_dir", ".")) / path
    return path.resolve()
