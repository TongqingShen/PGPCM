from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
import itertools
import json
from pathlib import Path
import platform
import time
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold, ParameterGrid
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

from .data import TRAIN_COLUMNS, load_training_table
from .evaluation import regression_metrics
from .model import PGPCM, save_checkpoint, select_device, set_seed


class TrainingDataset(Dataset):
    def __init__(self, frame: pd.DataFrame):
        self.inputs = torch.tensor(frame[TRAIN_COLUMNS[:-1]].to_numpy(dtype=np.float32))
        self.targets = torch.tensor(frame["Rs_obs"].to_numpy(dtype=np.float32)).reshape(-1, 1)

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.inputs[index], self.targets[index]


def _loader(dataset: Dataset, indices: np.ndarray, batch_size: int, shuffle: bool, seed: int) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        Subset(dataset, indices.tolist()),
        batch_size=int(batch_size),
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
    )


def _train_model(
    dataset: Dataset,
    train_indices: np.ndarray,
    validation_indices: np.ndarray | None,
    model_config: dict[str, Any],
    hyperparameters: dict[str, Any],
    device: torch.device,
    seed: int,
) -> tuple[PGPCM, dict[str, float], np.ndarray, np.ndarray]:
    set_seed(seed)
    model_cfg = dict(model_config)
    model_cfg["hidden_k"] = list(hyperparameters.get("hidden_k", model_cfg["hidden_k"]))
    model_cfg["hidden_q"] = list(hyperparameters.get("hidden_q", model_cfg["hidden_q"]))
    model = PGPCM.from_config(model_cfg).to(device)
    train_loader = _loader(dataset, train_indices, hyperparameters["batch_size"], True, seed)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(hyperparameters["learning_rate"]),
        weight_decay=float(hyperparameters["weight_decay"]),
    )
    criterion = nn.MSELoss()
    for _ in range(int(hyperparameters["epochs"])):
        model.train()
        for inputs, targets in train_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            loss = criterion(model(inputs).total_emission, targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    if validation_indices is None:
        return model, {}, np.array([], dtype=np.float64), np.array([], dtype=np.float64)

    validation_loader = _loader(dataset, validation_indices, hyperparameters["batch_size"], False, seed)
    observed: list[np.ndarray] = []
    predicted: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for inputs, targets in validation_loader:
            prediction = model(inputs.to(device)).total_emission.cpu().numpy().reshape(-1)
            observed.append(targets.numpy().reshape(-1))
            predicted.append(prediction)
    y_true = np.concatenate(observed)
    y_pred = np.concatenate(predicted)
    return model, regression_metrics(y_true, y_pred), y_true, y_pred


def cross_validate(
    frame: pd.DataFrame,
    model_config: dict[str, Any],
    hyperparameters: dict[str, Any],
    *,
    folds: int,
    seed: int,
    device: torch.device,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """执行 K 折验证并返回折指标、OOF 预测和整体指标。"""
    dataset = TrainingDataset(frame)
    splitter = KFold(n_splits=int(folds), shuffle=True, random_state=int(seed))
    fold_rows: list[dict[str, Any]] = []
    oof_rows: list[dict[str, Any]] = []
    for fold, (train_indices, validation_indices) in enumerate(splitter.split(frame), start=1):
        _, metrics, observed, predicted = _train_model(
            dataset,
            train_indices,
            validation_indices,
            model_config,
            hyperparameters,
            device,
            seed,
        )
        fold_rows.append({"fold": fold, "n_validation": len(validation_indices), **metrics})
        for index, obs, pred in zip(validation_indices, observed, predicted):
            oof_rows.append({"row_index": int(index), "fold": fold, "observed": obs, "predicted": pred})
    oof = pd.DataFrame(oof_rows).sort_values("row_index").reset_index(drop=True)
    overall = regression_metrics(oof["observed"].to_numpy(), oof["predicted"].to_numpy())
    return pd.DataFrame(fold_rows), oof, overall


def _normalise_hyperparameters(values: dict[str, Any]) -> dict[str, Any]:
    return {
        "batch_size": int(values["batch_size"]),
        "epochs": int(values["epochs"]),
        "learning_rate": float(values["learning_rate"]),
        "weight_decay": float(values["weight_decay"]),
        "hidden_k": tuple(int(value) for value in values["hidden_k"]),
        "hidden_q": tuple(int(value) for value in values["hidden_q"]),
    }


def _score_combo(
    frame: pd.DataFrame,
    model_config: dict[str, Any],
    combo: dict[str, Any],
    folds: int,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    fold_metrics, _, overall = cross_validate(
        frame, model_config, combo, folds=folds, seed=seed, device=device
    )
    row: dict[str, Any] = {**combo, **{f"oof_{key}": value for key, value in overall.items()}}
    for metric in ["r2", "r", "rmse", "bias", "mape"]:
        row[f"fold_{metric}_mean"] = float(fold_metrics[metric].mean())
        row[f"fold_{metric}_std"] = float(fold_metrics[metric].std(ddof=1))
    return row


def _jsonable_row(row: dict[str, Any]) -> dict[str, Any]:
    result = dict(row)
    result["hidden_k"] = json.dumps(list(result["hidden_k"]))
    result["hidden_q"] = json.dumps(list(result["hidden_q"]))
    return result


def _combo_key(combo: dict[str, Any]) -> tuple[Any, ...]:
    normalized = _normalise_hyperparameters(combo)
    return (
        normalized["batch_size"],
        normalized["epochs"],
        normalized["learning_rate"],
        normalized["weight_decay"],
        normalized["hidden_k"],
        normalized["hidden_q"],
    )


def _load_partial_search(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    frame = pd.read_csv(path)
    rows: list[dict[str, Any]] = []
    for row in frame.to_dict("records"):
        for name in ["hidden_k", "hidden_q"]:
            value = row[name]
            if isinstance(value, str):
                row[name] = tuple(json.loads(value))
        rows.append(row)
    return rows


def run_two_stage_search(config: dict[str, Any]) -> dict[str, Path]:
    """执行论文采用的两阶段超参数搜索，并完整记录选择过程。"""
    training = config["training"]
    search = training.get("search")
    if not search:
        raise ValueError("配置中缺少 training.search。")
    frame = load_training_table(training["data_path"], sheet=training.get("sheet", 0))
    output_dir = Path(training["output_dir"]).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    device = select_device(config.get("device", "auto"))
    folds = int(training.get("folds", 5))
    seed = int(config.get("seed", 42))

    resume = bool(search.get("resume", True))
    stage1_partial = output_dir / "stage1_results.partial.csv"
    stage1_rows = _load_partial_search(stage1_partial) if resume else []
    completed_stage1 = {_combo_key(row) for row in stage1_rows}
    fixed_architecture = {
        "hidden_k": search["stage1"]["hidden_k"],
        "hidden_q": search["stage1"]["hidden_q"],
    }
    stage1_grid = {key: value for key, value in search["stage1"].items() if key not in fixed_architecture}
    for candidate in ParameterGrid(stage1_grid):
        combo = _normalise_hyperparameters({**candidate, **fixed_architecture})
        if _combo_key(combo) in completed_stage1:
            continue
        stage1_rows.append(_score_combo(frame, config["model"], combo, folds, seed, device))
        pd.DataFrame([_jsonable_row(row) for row in stage1_rows]).to_csv(
            stage1_partial, index=False
        )
    stage1 = pd.DataFrame(stage1_rows).sort_values(["oof_r2", "oof_rmse"], ascending=[False, True])
    stage1_export = stage1.apply(lambda row: pd.Series(_jsonable_row(row.to_dict())), axis=1)
    stage1_export.to_csv(output_dir / "stage1_results.csv", index=False)

    top_n = int(search.get("stage2_top_n", 5))
    stage2_partial = output_dir / "stage2_results.partial.csv"
    stage2_rows = _load_partial_search(stage2_partial) if resume else []
    completed_stage2 = {_combo_key(row) for row in stage2_rows}
    for _, base in stage1.head(top_n).iterrows():
        for hidden_k, hidden_q in itertools.product(search["stage2_hidden_k"], search["stage2_hidden_q"]):
            combo = _normalise_hyperparameters(
                {
                    "batch_size": base["batch_size"],
                    "epochs": base["epochs"],
                    "learning_rate": base["learning_rate"],
                    "weight_decay": base["weight_decay"],
                    "hidden_k": hidden_k,
                    "hidden_q": hidden_q,
                }
            )
            if _combo_key(combo) in completed_stage2:
                continue
            stage2_rows.append(_score_combo(frame, config["model"], combo, folds, seed, device))
            pd.DataFrame([_jsonable_row(row) for row in stage2_rows]).to_csv(
                stage2_partial, index=False
            )
    stage2 = pd.DataFrame(stage2_rows).drop_duplicates(
        ["batch_size", "epochs", "learning_rate", "weight_decay", "hidden_k", "hidden_q"]
    )
    stage2 = stage2.sort_values(["oof_r2", "oof_rmse"], ascending=[False, True])
    stage2.apply(lambda row: pd.Series(_jsonable_row(row.to_dict())), axis=1).to_csv(
        output_dir / "stage2_results.csv", index=False
    )

    combined = pd.concat([stage1.assign(stage="stage1"), stage2.assign(stage="stage2")], ignore_index=True)
    combined = combined.sort_values(["oof_r2", "oof_rmse"], ascending=[False, True]).reset_index(drop=True)
    best = _normalise_hyperparameters(combined.iloc[0].to_dict())
    best_record = {
        "selection_metric": "maximum OOF R2, then minimum OOF RMSE",
        "seed": seed,
        "folds": folds,
        "best_hyperparameters": best,
        "best_metrics": {key: float(combined.iloc[0][key]) for key in combined.columns if key.startswith("oof_")},
    }
    (output_dir / "best_parameters.json").write_text(
        json.dumps(best_record, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    combined.apply(lambda row: pd.Series(_jsonable_row(row.to_dict())), axis=1).to_csv(
        output_dir / "all_search_results.csv", index=False
    )
    return {
        "stage1": output_dir / "stage1_results.csv",
        "stage2": output_dir / "stage2_results.csv",
        "combined": output_dir / "all_search_results.csv",
        "best": output_dir / "best_parameters.json",
    }


def _package_versions() -> dict[str, str]:
    versions: dict[str, str] = {"python": platform.python_version(), "platform": platform.platform()}
    for package in ["numpy", "pandas", "scikit-learn", "torch", "PyYAML"]:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "not-installed"
    return versions


def run_train_cv(config: dict[str, Any]) -> dict[str, Path]:
    training = config["training"]
    frame = load_training_table(training["data_path"], sheet=training.get("sheet", 0))
    output_dir = Path(training["output_dir"]).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    device = select_device(config.get("device", "auto"))
    seed = int(config.get("seed", 42))
    folds = int(training.get("folds", 5))
    hyperparameters = _normalise_hyperparameters(
        {
            "batch_size": training["batch_size"],
            "epochs": training["epochs"],
            "learning_rate": training["learning_rate"],
            "weight_decay": training["weight_decay"],
            "hidden_k": config["model"]["hidden_k"],
            "hidden_q": config["model"]["hidden_q"],
        }
    )
    fold_metrics, oof, overall = cross_validate(
        frame, config["model"], hyperparameters, folds=folds, seed=seed, device=device
    )
    fold_path = output_dir / "fold_metrics.csv"
    oof_path = output_dir / "oof_predictions.csv"
    fold_metrics.to_csv(fold_path, index=False)
    oof.to_csv(oof_path, index=False)

    dataset = TrainingDataset(frame)
    all_indices = np.arange(len(dataset))
    model, _, _, _ = _train_model(
        dataset, all_indices, None, config["model"], hyperparameters, device, seed
    )
    metadata = {
        "model_name": "Physics-Guided Permafrost Carbon Model (PGPCM)",
        "created_unix_time": time.time(),
        "n_samples": len(frame),
        "seed": seed,
        "folds": folds,
        "hyperparameters": hyperparameters,
        "oof_metrics": overall,
        "versions": _package_versions(),
    }
    checkpoint_path = checkpoint_dir / "pgpcm_model.pt"
    # checkpoint 只记录重建模型所需信息，不写入用户的数据路径。
    checkpoint_config = {
        "model": config["model"],
        "seed": seed,
        "training": hyperparameters,
    }
    save_checkpoint(str(checkpoint_path), model, checkpoint_config, metadata)
    metadata_path = output_dir / "training_record.json"
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "checkpoint": checkpoint_path,
        "fold_metrics": fold_path,
        "oof_predictions": oof_path,
        "training_record": metadata_path,
    }
