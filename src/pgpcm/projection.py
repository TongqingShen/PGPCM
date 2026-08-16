from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch

from .data import load_baseline_table, load_driver_table, load_manifest, read_table, require_columns
from .model import PGPCM, load_checkpoint, select_device


STOCK_COLUMNS = [f"C{i}" for i in range(1, 6)]
EMISSION_COLUMNS = [f"emissions_L{i}" for i in range(1, 6)]
REMAINING_COLUMNS = [f"stocks_L{i}" for i in range(1, 6)]


def _to_column(values: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float32, device=device).reshape(-1, 1)


@torch.no_grad()
def compute_baseline_parameters(
    model: PGPCM,
    baseline: pd.DataFrame,
    device: torch.device,
    chunk_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """从基线状态计算固定 k*，并返回碳库、pH 和格点编号。"""
    stocks = baseline[STOCK_COLUMNS].to_numpy(dtype=np.float32)
    mat = baseline["MAT"].to_numpy(dtype=np.float32)
    ap = baseline["AP"].to_numpy(dtype=np.float32)
    k_star = np.empty(len(baseline), dtype=np.float32)
    model.eval()
    for start in range(0, len(baseline), int(chunk_size)):
        end = min(start + int(chunk_size), len(baseline))
        stock_tensor = torch.tensor(stocks[start:end], dtype=torch.float32, device=device)
        k_star[start:end] = (
            model.estimate_k(stock_tensor, _to_column(mat[start:end], device), _to_column(ap[start:end], device))
            .cpu()
            .numpy()
            .reshape(-1)
        )
    return (
        stocks,
        k_star,
        baseline["pH"].to_numpy(dtype=np.float32),
        baseline["grid_id"].to_numpy(),
    )


@torch.no_grad()
def forward_year(
    model: PGPCM,
    stocks: np.ndarray,
    alt: np.ndarray,
    mat: np.ndarray,
    ap: np.ndarray,
    k_star: np.ndarray,
    ph0: np.ndarray,
    *,
    device: torch.device,
    chunk_size: int,
    surface_input_ratio: float = 0.0,
    apply_surface_input: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """执行一年正向递推；碳输入在分解完成后加入第一层。"""
    next_stocks = np.empty_like(stocks, dtype=np.float32)
    emissions = np.empty_like(stocks, dtype=np.float32)
    model.eval()
    for start in range(0, len(stocks), int(chunk_size)):
        end = min(start + int(chunk_size), len(stocks))
        output = model.process_with_parameters(
            torch.tensor(stocks[start:end], dtype=torch.float32, device=device),
            _to_column(alt[start:end], device),
            _to_column(mat[start:end], device),
            _to_column(ap[start:end], device),
            _to_column(ph0[start:end], device),
            fixed_k=_to_column(k_star[start:end], device),
        )
        chunk_stocks = output.remaining_stocks.cpu().numpy()
        if apply_surface_input and surface_input_ratio > 0:
            chunk_stocks[:, 0] *= 1.0 + float(surface_input_ratio)
        next_stocks[start:end] = chunk_stocks
        emissions[start:end] = output.layer_emissions.cpu().numpy()
    return next_stocks, emissions


def summarize_year(stocks: np.ndarray, emissions: np.ndarray) -> dict[str, float]:
    row: dict[str, float] = {}
    for index in range(5):
        row[EMISSION_COLUMNS[index]] = float(emissions[:, index].sum(dtype=np.float64))
        row[REMAINING_COLUMNS[index]] = float(stocks[:, index].sum(dtype=np.float64))
    row["emissions_total"] = float(emissions.sum(dtype=np.float64))
    row["stocks_total"] = float(stocks.sum(dtype=np.float64))
    row["emissions_mean"] = float(emissions.sum(axis=1).mean(dtype=np.float64))
    row["stocks_mean"] = float(stocks.sum(axis=1).mean(dtype=np.float64))
    return row


def _add_area_units(row: dict[str, Any], cell_area_m2: float | None) -> dict[str, Any]:
    if cell_area_m2 is None:
        return row
    factor = float(cell_area_m2) / 1.0e12
    for column in EMISSION_COLUMNS + ["emissions_total"] + REMAINING_COLUMNS + ["stocks_total"]:
        row[f"{column}_pg"] = float(row[column]) * factor
    return row


def save_grid_state(
    output_dir: Path,
    prefix: str,
    grid_ids: np.ndarray,
    stocks: np.ndarray,
    emissions: np.ndarray,
) -> Path:
    grid_dir = output_dir / "grid_outputs"
    grid_dir.mkdir(parents=True, exist_ok=True)
    path = grid_dir / f"{prefix}.npz"
    np.savez_compressed(path, grid_id=grid_ids, stocks=stocks, emissions=emissions)
    return path


def run_prediction(config: dict[str, Any]) -> Path:
    """对普通表格执行一次 PGPCM 推理。"""
    section = config.get("inference", {})
    checkpoint = section.get("checkpoint_path")
    input_path = section.get("input_path")
    if not checkpoint or not input_path:
        raise ValueError("inference.checkpoint_path 和 inference.input_path 为必填项。")
    device = select_device(config.get("device", "auto"))
    model, _ = load_checkpoint(str(Path(checkpoint).expanduser()), device)
    frame = read_table(input_path)
    required = PGPCM.input_columns
    require_columns(frame, required, "推理输入")
    numeric = frame[required].apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any():
        raise ValueError("推理输入包含缺失值或非数值。")
    inputs = torch.tensor(numeric.to_numpy(dtype=np.float32), device=device)
    with torch.no_grad():
        output = model(inputs)
    result = frame.copy()
    result["emissions_total"] = output.total_emission.cpu().numpy().reshape(-1)
    for index in range(5):
        result[f"emissions_L{index + 1}"] = output.layer_emissions[:, index].cpu().numpy()
        result[f"stocks_L{index + 1}"] = output.remaining_stocks[:, index].cpu().numpy()
        result[f"thaw_fraction_L{index + 1}"] = output.thaw_fraction[:, index].cpu().numpy()
    result["k"] = output.k.cpu().numpy().reshape(-1)
    result["Q10"] = output.q10.cpu().numpy().reshape(-1)
    result["thawed_carbon"] = output.thawed_carbon.cpu().numpy().reshape(-1)
    output_path = Path(section.get("output_path", "outputs/predictions.csv")).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return output_path


def run_future_projection(config: dict[str, Any]) -> dict[str, Path]:
    section = config["projection"]
    device = select_device(config.get("device", "auto"))
    model, _ = load_checkpoint(str(Path(section["checkpoint_path"]).expanduser()), device)
    baseline = load_baseline_table(section["baseline_path"])
    manifest = load_manifest(section["future_manifest"], future=True)
    output_dir = Path(section["output_dir"]).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    chunk_size = int(section.get("chunk_size", 200000))
    baseline_stocks, k_star, ph0, grid_ids = compute_baseline_parameters(
        model, baseline, device, chunk_size
    )

    annual_path = output_dir / "annual_projection.csv"
    partial_path = output_dir / "annual_projection.partial.csv"
    manifest_path = output_dir / "run_manifest.csv"
    resume = bool(section.get("resume", True))
    if resume and manifest_path.exists() and not partial_path.exists():
        raise FileNotFoundError("检测到运行清单但缺少未来预测 partial 文件，请关闭 resume 后重跑。")
    rows = pd.read_csv(partial_path).to_dict("records") if resume and partial_path.exists() else []
    manifest_rows = pd.read_csv(manifest_path).to_dict("records") if resume and manifest_path.exists() else []
    group_columns = ["scheme", "scenario", "climate_model"]
    completed = {
        tuple(row[column] for column in group_columns)
        for row in manifest_rows
        if row.get("status") == "completed"
    }
    for group_key, group in manifest.groupby(group_columns, sort=True):
        if tuple(group_key) in completed:
            continue
        stocks = baseline_stocks.copy()
        years = group.sort_values("year")
        started = pd.Timestamp.utcnow()
        for item in years.itertuples(index=False):
            alt = load_driver_table(item.alt_path, grid_ids)
            mat = load_driver_table(item.mat_path, grid_ids)
            ap = load_driver_table(item.ap_path, grid_ids)
            stocks, emissions = forward_year(
                model,
                stocks,
                alt,
                mat,
                ap,
                k_star,
                ph0,
                device=device,
                chunk_size=chunk_size,
                surface_input_ratio=float(section.get("surface_input_ratio", 0.0)),
                apply_surface_input=bool(section.get("apply_surface_input", False)),
            )
            row = dict(zip(group_columns, group_key))
            row["year"] = int(item.year)
            row.update(summarize_year(stocks, emissions))
            rows.append(_add_area_units(row, section.get("cell_area_m2")))
            if section.get("save_grid_outputs", False):
                label = "_".join([str(value) for value in group_key] + [str(item.year)])
                save_grid_state(output_dir, label, grid_ids, stocks, emissions)
        manifest_rows.append(
            {
                **dict(zip(group_columns, group_key)),
                "status": "completed",
                "start_year": int(years["year"].min()),
                "end_year": int(years["year"].max()),
                "years_done": len(years),
                "elapsed_seconds": (pd.Timestamp.utcnow() - started).total_seconds(),
            }
        )
        # 每完成一个气候模式组合就保存，重启时无需重算已完成组合。
        pd.DataFrame(rows).to_csv(partial_path, index=False)
        pd.DataFrame(manifest_rows).to_csv(manifest_path, index=False)

    pd.DataFrame(rows).to_csv(annual_path, index=False)
    pd.DataFrame(manifest_rows).to_csv(manifest_path, index=False)
    return {"annual_projection": annual_path, "run_manifest": manifest_path}
