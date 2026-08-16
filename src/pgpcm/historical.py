from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from .data import load_baseline_table, load_driver_table, load_manifest
from .model import PGPCM, load_checkpoint, select_device
from .projection import (
    _add_area_units,
    _to_column,
    compute_baseline_parameters,
    save_grid_state,
    summarize_year,
)


@torch.no_grad()
def invert_year(
    model: PGPCM,
    next_stocks: np.ndarray,
    alt: np.ndarray,
    mat: np.ndarray,
    ap: np.ndarray,
    k_star: np.ndarray,
    ph0: np.ndarray,
    *,
    device: torch.device,
    chunk_size: int,
    lambda_cap: float | None,
    surface_input_ratio: float = 0.0,
    remove_surface_input: bool = False,
) -> tuple[np.ndarray, np.ndarray, int]:
    """从年末碳库反推出年初碳库，并返回被 λ 上限约束的元素数。"""
    previous = np.empty_like(next_stocks, dtype=np.float32)
    emissions = np.empty_like(next_stocks, dtype=np.float32)
    capped_count = 0
    model.eval()
    for start in range(0, len(next_stocks), int(chunk_size)):
        end = min(start + int(chunk_size), len(next_stocks))
        adjusted_next = next_stocks[start:end].copy()
        if remove_surface_input and surface_input_ratio > 0:
            adjusted_next[:, 0] /= 1.0 + float(surface_input_ratio)
        stocks_tensor = torch.tensor(adjusted_next, dtype=torch.float32, device=device)
        alt_tensor = _to_column(alt[start:end], device)
        mat_tensor = _to_column(mat[start:end], device)
        ap_tensor = _to_column(ap[start:end], device)
        ph_tensor = _to_column(ph0[start:end], device)
        k_tensor = _to_column(k_star[start:end], device)
        q10 = model.estimate_q10(ap_tensor, ph_tensor)
        thaw = model.layer_bounds.to(device)
        from .model import compute_thaw_fraction

        fraction = compute_thaw_fraction(alt_tensor, thaw)
        raw_lambda = fraction * k_tensor.expand_as(stocks_tensor) * torch.pow(
            q10, mat_tensor / 10.0
        ).expand_as(stocks_tensor)
        if lambda_cap is not None:
            capped_count += int((raw_lambda > float(lambda_cap)).sum().item())
            lambda_values = torch.clamp(raw_lambda, min=0.0, max=float(lambda_cap))
        else:
            lambda_values = torch.clamp(raw_lambda, min=0.0)
        prior = stocks_tensor * torch.exp(lambda_values)
        emission = prior * (1.0 - torch.exp(-lambda_values))
        previous[start:end] = prior.cpu().numpy()
        emissions[start:end] = emission.cpu().numpy()
    return previous, emissions, capped_count


def run_historical_inversion(config: dict[str, Any]) -> dict[str, Path]:
    section = config["historical"]
    device = select_device(config.get("device", "auto"))
    model, _ = load_checkpoint(str(Path(section["checkpoint_path"]).expanduser()), device)
    baseline = load_baseline_table(section["baseline_path"])
    manifest = load_manifest(section["historical_manifest"], future=False)
    output_dir = Path(section["output_dir"]).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    chunk_size = int(section.get("chunk_size", 200000))
    stocks, k_star, ph0, grid_ids = compute_baseline_parameters(model, baseline, device, chunk_size)

    summary_path = output_dir / "historical_inversion.csv"
    partial_path = output_dir / "historical_inversion.partial.csv"
    manifest_path = output_dir / "run_manifest.csv"
    resume_dir = output_dir / ".resume"
    resume_dir.mkdir(parents=True, exist_ok=True)
    resume = bool(section.get("resume", True))
    summary_rows = pd.read_csv(partial_path).to_dict("records") if resume and partial_path.exists() else []
    run_rows = pd.read_csv(manifest_path).to_dict("records") if resume and manifest_path.exists() else []
    completed_years = {
        int(row["year"]) for row in run_rows if row.get("status") == "completed"
    }
    ordered_years = manifest.sort_values("year", ascending=False)
    if completed_years:
        ordered_values = ordered_years["year"].astype(int).tolist()
        prefix: list[int] = []
        for year in ordered_values:
            if year in completed_years:
                prefix.append(year)
            else:
                break
        if set(prefix) != completed_years:
            raise ValueError("历史反算的已完成年份不是连续倒序前缀，不能安全续跑。")
        last_completed = prefix[-1]
        state_path = resume_dir / f"stocks_{last_completed}.npy"
        if not state_path.exists():
            raise FileNotFoundError("历史反算续跑状态缺失，请关闭 resume 后重新运行。")
        stocks = np.load(state_path)
    for item in ordered_years.itertuples(index=False):
        if int(item.year) in completed_years:
            continue
        alt = load_driver_table(item.alt_path, grid_ids)
        mat = load_driver_table(item.mat_path, grid_ids)
        ap = load_driver_table(item.ap_path, grid_ids)
        stocks, emissions, capped_count = invert_year(
            model,
            stocks,
            alt,
            mat,
            ap,
            k_star,
            ph0,
            device=device,
            chunk_size=chunk_size,
            lambda_cap=section.get("lambda_cap"),
            surface_input_ratio=float(section.get("surface_input_ratio", 0.0)),
            remove_surface_input=bool(section.get("remove_surface_input", False)),
        )
        row: dict[str, Any] = {"year": int(item.year), "lambda_capped_elements": capped_count}
        row.update(summarize_year(stocks, emissions))
        summary_rows.append(_add_area_units(row, section.get("cell_area_m2")))
        run_rows.append({"year": int(item.year), "status": "completed", "lambda_capped_elements": capped_count})
        np.save(resume_dir / f"stocks_{item.year}.npy", stocks)
        pd.DataFrame(summary_rows).to_csv(partial_path, index=False)
        pd.DataFrame(run_rows).to_csv(manifest_path, index=False)
        if section.get("save_grid_outputs", False):
            save_grid_state(output_dir, f"historical_{item.year}", grid_ids, stocks, emissions)

    pd.DataFrame(summary_rows).sort_values("year").to_csv(summary_path, index=False)
    pd.DataFrame(run_rows).sort_values("year").to_csv(manifest_path, index=False)
    return {"historical_inversion": summary_path, "run_manifest": manifest_path}
