"""PGPCM calibration routines. Supply a prepared table of model inputs and annual Rh."""
from __future__ import annotations
import ast
from pathlib import Path
from typing import Any, Dict, Iterable, List
import numpy as np
import pandas as pd
import torch
from torch import nn, optim
from sklearn.model_selection import KFold, ParameterGrid
from torch.utils.data import DataLoader, Dataset, Subset
from . import config
from .model import DEVICE, KiQ10LayeredModel, set_seed

class BaselineDataset(Dataset):
    def __init__(self, excel_path: Path | str, sheet=0, shuffle_seed: int | None = config.SEED):
        super().__init__()
        df = pd.read_excel(excel_path, sheet_name=sheet)
        missing = [c for c in config.REQUIRED_COLS if c not in df.columns]
        if missing:
            raise ValueError(f"Excel missing required columns: {missing}; required: {config.REQUIRED_COLS}")
        df = df[config.REQUIRED_COLS].apply(pd.to_numeric, errors="raise").reset_index(drop=True)
        if df.empty or not np.isfinite(df.to_numpy()).all():
            raise ValueError("Every input row must have nine finite predictors and an annual Rh target.")
        df["orig_index"] = np.arange(len(df), dtype=np.int64)
        if shuffle_seed is not None:
            df = df.sample(frac=1.0, random_state=shuffle_seed).reset_index(drop=True)
        self.orig_index = df["orig_index"].to_numpy(dtype=np.int64)
        self.X = torch.tensor(df[config.X_COLS].values, dtype=torch.float32)
        self.y = torch.tensor(df["Rh_obs"].values, dtype=torch.float32).unsqueeze(1)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]


def make_loader(dataset_or_subset, batch_size: int, shuffle: bool, seed: int):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(dataset_or_subset, batch_size=batch_size, shuffle=shuffle, generator=g, num_workers=0, drop_last=False)


@torch.no_grad()
def rmse(y_true, y_pred):
    return torch.sqrt(torch.mean((y_true - y_pred) ** 2)).item()


@torch.no_grad()
def r2_score(y_true, y_pred):
    ss_res = torch.sum((y_true - y_pred) ** 2)
    ss_tot = torch.sum((y_true - torch.mean(y_true)) ** 2)
    return (1.0 - ss_res / (ss_tot + 1e-12)).item()


@torch.no_grad()
def mape(y_true, y_pred):
    return (torch.mean(torch.abs((y_true - y_pred) / (torch.abs(y_true) + 1e-12))) * 100.0).item()


def fit_one_pass(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, epochs: int, lr: float, weight_decay: float) -> Dict[str, Any]:
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(epochs):
        model.train()
        for X, y in train_loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            y_hat, _, _, _, _ = model(X)
            loss = criterion(y_hat, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    model.eval()
    y_true_list, y_pred_list = [], []
    val_loss = 0.0
    with torch.no_grad():
        for X, y in val_loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            y_hat, _, _, _, _ = model(X)
            loss = criterion(y_hat, y)
            val_loss += loss.item() * X.size(0)
            y_true_list.append(y.cpu())
            y_pred_list.append(y_hat.cpu())
    y_true = torch.cat(y_true_list, dim=0)
    y_pred = torch.cat(y_pred_list, dim=0)
    metrics = {
        "val_loss": val_loss / len(val_loader.dataset),
        "val_rmse": rmse(y_true, y_pred),
        "val_r2": r2_score(y_true, y_pred),
        "val_mape": mape(y_true, y_pred),
        "epoch": epochs,
    }
    final_state = {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in model.state_dict().items()}
    return {"final_metrics": metrics, "final_state": final_state}


def loaders_from_indices(dataset: Dataset, train_idx: np.ndarray, val_idx: np.ndarray, batch_size: int, seed: int):
    train_subset = Subset(dataset, train_idx.tolist())
    val_subset = Subset(dataset, val_idx.tolist())
    return (
        make_loader(train_subset, batch_size=batch_size, shuffle=True, seed=seed),
        make_loader(val_subset, batch_size=batch_size, shuffle=False, seed=seed),
    )


def combo_key(combo: Dict[str, Any]) -> str:
    return repr(
        (
            int(combo["BATCH_SIZE"]),
            float(combo["LR"]),
            float(combo["WEIGHT_DECAY"]),
            tuple(combo["HIDDEN_K"]),
            tuple(combo["HIDDEN_Q"]),
            int(combo["EPOCHS"]),
        )
    )


def normalise_combo_types(row: Dict[str, Any]) -> Dict[str, Any]:
    combo = dict(row)
    combo["BATCH_SIZE"] = int(combo["BATCH_SIZE"])
    combo["LR"] = float(combo["LR"])
    combo["WEIGHT_DECAY"] = float(combo["WEIGHT_DECAY"])
    combo["HIDDEN_K"] = tuple(combo["HIDDEN_K"]) if not isinstance(combo["HIDDEN_K"], str) else tuple(ast.literal_eval(combo["HIDDEN_K"]))
    combo["HIDDEN_Q"] = tuple(combo["HIDDEN_Q"]) if not isinstance(combo["HIDDEN_Q"], str) else tuple(ast.literal_eval(combo["HIDDEN_Q"]))
    combo["EPOCHS"] = int(combo["EPOCHS"])
    return combo


def make_grid(param_grid: Dict[str, List[Any]] | Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if isinstance(param_grid, dict):
        return [normalise_combo_types(combo) for combo in ParameterGrid(param_grid)]
    return [normalise_combo_types(combo) for combo in param_grid]


def evaluate_combo_one_split_seed(
    excel_path: Path | str,
    sheet,
    combo: Dict[str, Any],
    split_seed: int,
    train_seed: int,
    combo_rank: int | None = None,
) -> tuple[List[Dict[str, Any]], pd.DataFrame]:
    combo = normalise_combo_types(combo)
    dataset = BaselineDataset(excel_path, sheet=sheet, shuffle_seed=split_seed)
    kf = KFold(n_splits=config.KFOLDS, shuffle=True, random_state=split_seed)
    seed_fold_rows: List[Dict[str, Any]] = []
    seed_oof_rows: List[pd.DataFrame] = []
    for fi, (tr_idx, va_idx) in enumerate(kf.split(range(len(dataset))), 1):
        set_seed(train_seed)
        train_loader, val_loader = loaders_from_indices(dataset, tr_idx, va_idx, combo["BATCH_SIZE"], train_seed)
        model = KiQ10LayeredModel(hidden_k=combo["HIDDEN_K"], hidden_q=combo["HIDDEN_Q"], k_features=config.K_FEATURES, minmax_cfg=config.MIN_MAX).to(DEVICE)
        out = fit_one_pass(model, train_loader, val_loader, int(combo["EPOCHS"]), combo["LR"], combo["WEIGHT_DECAY"])
        model.load_state_dict(out["final_state"])
        model.eval()
        y_true_all, y_pred_all = [], []
        with torch.no_grad():
            for X, y in val_loader:
                y_hat, _, _, _, _ = model(X.to(DEVICE))
                y_true_all.append(y.cpu().numpy().reshape(-1))
                y_pred_all.append(y_hat.cpu().numpy().reshape(-1))
        y_true_all = np.concatenate(y_true_all, axis=0)
        y_pred_all = np.concatenate(y_pred_all, axis=0)
        y_true_t = torch.tensor(y_true_all).view(-1, 1)
        y_pred_t = torch.tensor(y_pred_all).view(-1, 1)
        fold_row = {
            "split_seed": split_seed,
            "train_seed": train_seed,
            "fold": fi,
            "n_train": int(len(tr_idx)),
            "n_val": int(len(va_idx)),
            "val_loss": out["final_metrics"]["val_loss"],
            "MAE": float(np.abs(y_true_all - y_pred_all).mean()),
            "RMSE": rmse(y_true_t, y_pred_t),
            "R2": r2_score(y_true_t, y_pred_t),
            "MAPE": mape(y_true_t, y_pred_t),
            **combo,
        }
        if combo_rank is not None:
            fold_row = {"combo_rank": combo_rank, **fold_row}
        seed_fold_rows.append(fold_row)
        true_indices = dataset.orig_index[va_idx] if hasattr(dataset, "orig_index") else va_idx
        oof_data = {
            "split_seed": split_seed,
            "train_seed": train_seed,
            "index": true_indices,
            "fold": fi,
            "Rh_obs": y_true_all,
            "Rh_pred": y_pred_all,
        }
        if combo_rank is not None:
            oof_data = {"combo_rank": combo_rank, **oof_data}
        seed_oof_rows.append(pd.DataFrame(oof_data))
        rank_text = f"combo {combo_rank:02d} | " if combo_rank is not None else ""
        print(f"  {rank_text}fold {fi:02d} | ValLoss={fold_row['val_loss']:.6f}, RMSE={fold_row['RMSE']:.6f}, R2={fold_row['R2']:.4f}, MAPE={fold_row['MAPE']:.2f}%")
    return seed_fold_rows, pd.concat(seed_oof_rows, axis=0)


def summarise_seed_fold_rows(seed_fold_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "cv_val_loss_mean": float(np.mean([row["val_loss"] for row in seed_fold_rows])),
        "cv_rmse_mean": float(np.mean([row["RMSE"] for row in seed_fold_rows])),
        "cv_r2_mean": float(np.mean([row["R2"] for row in seed_fold_rows])),
        "cv_mape_mean": float(np.mean([row["MAPE"] for row in seed_fold_rows])),
        "min_fold_r2": float(np.min([row["R2"] for row in seed_fold_rows])),
        "min_r2_fold": int(seed_fold_rows[int(np.argmin([row["R2"] for row in seed_fold_rows]))]["fold"]),
    }


def refit_on_full_data(dataset: Dataset, best_combo: Dict[str, Any], checkpoint_dir: Path | str):
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    loader = make_loader(dataset, batch_size=best_combo["BATCH_SIZE"], shuffle=True, seed=config.SEED)
    model = KiQ10LayeredModel(hidden_k=best_combo["HIDDEN_K"], hidden_q=best_combo["HIDDEN_Q"], k_features=config.K_FEATURES, minmax_cfg=config.MIN_MAX).to(DEVICE)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=best_combo["LR"], weight_decay=best_combo["WEIGHT_DECAY"])
    epochs = int(best_combo["EPOCHS"])
    model.train()
    for ep in range(1, epochs + 1):
        epoch_loss = 0.0
        for X, y in loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            y_hat, _, _, _, _ = model(X)
            loss = criterion(y_hat, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * X.size(0)
        if ep % 10 == 0 or ep == 1 or ep == epochs:
            print(f"[Refit Epoch {ep:03d}] TrainLoss={epoch_loss / len(loader.dataset):.6f}")
    save_path = checkpoint_dir / "best_k_shared_q10_model_cv.pt"
    torch.save({"model": model.state_dict(), "config": {"HIDDEN_K": best_combo["HIDDEN_K"], "HIDDEN_Q": best_combo["HIDDEN_Q"], "EPOCHS": epochs, "SEED": config.SEED, "MIN_MAX": config.MIN_MAX, "k_shared": True, "K_FEATURES": config.K_FEATURES}}, save_path)
    return save_path


def build_hparam2_stage2_grid(stage1_table: pd.DataFrame, top_n: int = config.HPARAM2_STAGE2_TOP_N) -> List[Dict[str, Any]]:
    stage2_grid: List[Dict[str, Any]] = []
    top_rows = stage1_table.sort_values("cv_val_loss_mean").head(top_n).to_dict("records")
    for row in top_rows:
        base = normalise_combo_types(row)
        for hidden_k in config.HPARAM2_STAGE2_HIDDEN_K:
            for hidden_q in config.HPARAM2_STAGE2_HIDDEN_Q:
                stage2_grid.append(
                    {
                        "BATCH_SIZE": base["BATCH_SIZE"],
                        "LR": base["LR"],
                        "WEIGHT_DECAY": base["WEIGHT_DECAY"],
                        "EPOCHS": base["EPOCHS"],
                        "HIDDEN_K": hidden_k,
                        "HIDDEN_Q": hidden_q,
                    }
                )
    deduped = {combo_key(normalise_combo_types(combo)): normalise_combo_types(combo) for combo in stage2_grid}
    return list(deduped.values())


def choose_best_hparam2_combo(stage1_table: pd.DataFrame, stage2_table: pd.DataFrame) -> Dict[str, Any]:
    combined = pd.concat([stage1_table, stage2_table], axis=0, ignore_index=True)
    combined["_complexity"] = combined["HIDDEN_K"].apply(lambda x: sum(ast.literal_eval(x) if isinstance(x, str) else x)) + combined["HIDDEN_Q"].apply(lambda x: sum(ast.literal_eval(x) if isinstance(x, str) else x))
    combined = combined.sort_values(["cv_val_loss_mean", "cv_r2_mean", "_complexity"], ascending=[True, False, True]).reset_index(drop=True)
    best = combined.iloc[0].drop(labels=["_complexity"]).to_dict()
    return normalise_combo_types(best)
