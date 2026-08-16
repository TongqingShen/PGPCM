from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .data import load_baseline_table, load_driver_table, load_manifest
from .model import load_checkpoint, select_device
from .projection import (
    EMISSION_COLUMNS,
    _add_area_units,
    compute_baseline_parameters,
    forward_year,
    summarize_year,
)


CASES: dict[str, tuple[bool, bool, bool]] = {
    "E000": (False, False, False),
    "E100": (True, False, False),
    "E010": (False, True, False),
    "E001": (False, False, True),
    "E110": (True, True, False),
    "E101": (True, False, True),
    "E011": (False, True, True),
    "E111": (True, True, True),
}

EFFECT_FORMULAS: dict[str, dict[str, float]] = {
    "MAT": {"E100": 1, "E000": -1},
    "AP": {"E010": 1, "E000": -1},
    "ALT": {"E001": 1, "E000": -1},
    "MAT_AP": {"E110": 1, "E100": -1, "E010": -1, "E000": 1},
    "MAT_ALT": {"E101": 1, "E100": -1, "E001": -1, "E000": 1},
    "AP_ALT": {"E011": 1, "E010": -1, "E001": -1, "E000": 1},
    "MAT_AP_ALT": {
        "E111": 1,
        "E110": -1,
        "E101": -1,
        "E011": -1,
        "E100": 1,
        "E010": 1,
        "E001": 1,
        "E000": -1,
    },
    "total_change": {"E111": 1, "E000": -1},
}


def run_counterfactual(config: dict[str, Any]) -> dict[str, Path]:
    section = config["projection"]
    counterfactual = config.get("counterfactual", {})
    fixed_year = int(counterfactual.get("fixed_year", 2020))
    output_dir = Path(counterfactual.get("output_dir", "outputs/counterfactual")).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    device = select_device(config.get("device", "auto"))
    model, _ = load_checkpoint(str(Path(section["checkpoint_path"]).expanduser()), device)
    baseline = load_baseline_table(section["baseline_path"])
    manifest = load_manifest(section["future_manifest"], future=True)
    chunk_size = int(section.get("chunk_size", 200000))
    baseline_stocks, k_star, ph0, grid_ids = compute_baseline_parameters(model, baseline, device, chunk_size)
    path = output_dir / "counterfactual_annual.csv"
    partial_path = output_dir / "counterfactual_annual.partial.csv"
    manifest_path = output_dir / "run_manifest.csv"
    resume = bool(counterfactual.get("resume", True))
    if resume and manifest_path.exists() and not partial_path.exists():
        raise FileNotFoundError("检测到运行清单但缺少反事实 partial 文件，请关闭 resume 后重跑。")
    rows = pd.read_csv(partial_path).to_dict("records") if resume and partial_path.exists() else []
    run_rows = pd.read_csv(manifest_path).to_dict("records") if resume and manifest_path.exists() else []
    group_columns = ["scheme", "scenario", "climate_model"]
    completed = {
        tuple([row[column] for column in group_columns] + [row["case"]])
        for row in run_rows
        if row.get("status") == "completed"
    }

    for group_key, group in manifest.groupby(group_columns, sort=True):
        group = group.sort_values("year")
        fixed_rows = group[group["year"] == fixed_year]
        if len(fixed_rows) != 1:
            raise ValueError(f"{group_key} 必须恰好包含一个固定基准年 {fixed_year}。")
        fixed = fixed_rows.iloc[0]
        fixed_alt = load_driver_table(fixed["alt_path"], grid_ids)
        fixed_mat = load_driver_table(fixed["mat_path"], grid_ids)
        fixed_ap = load_driver_table(fixed["ap_path"], grid_ids)
        for case, (vary_mat, vary_ap, vary_alt) in CASES.items():
            completed_key = tuple(list(group_key) + [case])
            if completed_key in completed:
                continue
            stocks = baseline_stocks.copy()
            for item in group.itertuples(index=False):
                alt = load_driver_table(item.alt_path, grid_ids) if vary_alt else fixed_alt
                mat = load_driver_table(item.mat_path, grid_ids) if vary_mat else fixed_mat
                ap = load_driver_table(item.ap_path, grid_ids) if vary_ap else fixed_ap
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
                row = {**dict(zip(group_columns, group_key)), "case": case, "year": int(item.year)}
                row.update(summarize_year(stocks, emissions))
                rows.append(_add_area_units(row, section.get("cell_area_m2")))
            run_rows.append(
                {
                    **dict(zip(group_columns, group_key)),
                    "case": case,
                    "status": "completed",
                    "years_done": len(group),
                }
            )
            pd.DataFrame(rows).to_csv(partial_path, index=False)
            pd.DataFrame(run_rows).to_csv(manifest_path, index=False)
    pd.DataFrame(rows).to_csv(path, index=False)
    return {"counterfactual": path, "run_manifest": manifest_path}


def _linear_combination(wide: pd.DataFrame, formula: dict[str, float]) -> np.ndarray:
    result = np.zeros(len(wide), dtype=np.float64)
    for case, coefficient in formula.items():
        result += float(coefficient) * wide[case].to_numpy(dtype=np.float64)
    return result


def run_decomposition(input_csv: str | Path, output_dir: str | Path) -> dict[str, Path]:
    """对八种反事实结果执行三因子析因分解。"""
    frame = pd.read_csv(input_csv)
    identifiers = ["scheme", "scenario", "climate_model", "year"]
    variables = ["emissions_total"] + EMISSION_COLUMNS
    required = identifiers + ["case"] + variables
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"反事实结果缺少字段: {missing}")
    counts = frame.groupby(identifiers)["case"].nunique()
    if (counts != len(CASES)).any():
        raise ValueError("每个 scheme/scenario/climate_model/year 必须包含完整八种情景。")

    rows: list[pd.DataFrame] = []
    for variable in variables:
        wide = frame.pivot(index=identifiers, columns="case", values=variable).sort_index()
        if any(case not in wide.columns for case in CASES):
            raise ValueError(f"{variable} 缺少反事实情景。")
        base = wide.index.to_frame(index=False)
        for effect, formula in EFFECT_FORMULAS.items():
            part = base.copy()
            part["variable"] = variable
            part["effect"] = effect
            part["value"] = _linear_combination(wide, formula)
            rows.append(part)
    annual = pd.concat(rows, ignore_index=True)
    annual = annual.sort_values(identifiers + ["variable", "effect"]).reset_index(drop=True)
    cumulative = annual.copy()
    cumulative["value"] = cumulative.groupby(
        ["scheme", "scenario", "climate_model", "variable", "effect"], sort=False
    )["value"].cumsum()

    component_names = [name for name in EFFECT_FORMULAS if name != "total_change"]
    checks: list[dict[str, Any]] = []
    for label, table in [("annual", annual), ("cumulative", cumulative)]:
        check_wide = table.pivot(index=identifiers + ["variable"], columns="effect", values="value")
        error = check_wide["total_change"] - check_wide[component_names].sum(axis=1)
        checks.append(
            {
                "table": label,
                "n_rows": len(error),
                "max_abs_error": float(error.abs().max()),
                "mean_abs_error": float(error.abs().mean()),
            }
        )

    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    annual_path = output_dir / "driver_effects_annual.csv"
    cumulative_path = output_dir / "driver_effects_cumulative.csv"
    check_path = output_dir / "decomposition_check.csv"
    annual.to_csv(annual_path, index=False)
    cumulative.to_csv(cumulative_path, index=False)
    pd.DataFrame(checks).to_csv(check_path, index=False)
    return {"annual": annual_path, "cumulative": cumulative_path, "check": check_path}
