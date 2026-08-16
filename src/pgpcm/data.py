from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


TRAIN_COLUMNS = ["C1", "C2", "C3", "C4", "C5", "ALT", "MAT", "AP", "pH", "Rs_obs"]
BASELINE_COLUMNS = ["grid_id", "C1", "C2", "C3", "C4", "C5", "MAT", "AP", "pH"]
HISTORICAL_MANIFEST_COLUMNS = ["year", "alt_path", "mat_path", "ap_path"]
FUTURE_MANIFEST_COLUMNS = [
    "scheme", "scenario", "climate_model", "year", "alt_path", "mat_path", "ap_path"
]


def read_table(path: str | Path, sheet: str | int = 0) -> pd.DataFrame:
    """读取 CSV 或 Excel 表格，不对目录结构作任何假设。"""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".xlsx":
        return pd.read_excel(path, sheet_name=sheet)
    raise ValueError(f"不支持的表格格式: {suffix}; 请使用 CSV 或 Excel。")


def require_columns(frame: pd.DataFrame, columns: Iterable[str], label: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{label} 缺少字段: {missing}")


def _numeric_clean(frame: pd.DataFrame, columns: list[str], label: str) -> pd.DataFrame:
    result = frame.copy()
    for column in columns:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    if result[columns].isna().any().any():
        bad = result[columns].isna().any(axis=1)
        raise ValueError(f"{label} 含有缺失值或非数值，共 {int(bad.sum())} 行。")
    if not np.isfinite(result[columns].to_numpy(dtype=np.float64)).all():
        raise ValueError(f"{label} 含有无穷值。")
    return result


def load_training_table(path: str | Path, sheet: str | int = 0) -> pd.DataFrame:
    frame = read_table(path, sheet=sheet)
    require_columns(frame, TRAIN_COLUMNS, "训练数据")
    return _numeric_clean(frame[TRAIN_COLUMNS], TRAIN_COLUMNS, "训练数据").reset_index(drop=True)


def load_baseline_table(path: str | Path, sheet: str | int = 0) -> pd.DataFrame:
    frame = read_table(path, sheet=sheet)
    require_columns(frame, BASELINE_COLUMNS, "基线数据")
    numeric = [column for column in BASELINE_COLUMNS if column != "grid_id"]
    frame = _numeric_clean(frame[BASELINE_COLUMNS], numeric, "基线数据")
    if frame["grid_id"].isna().any() or frame["grid_id"].duplicated().any():
        raise ValueError("基线数据的 grid_id 必须非空且唯一。")
    return frame.reset_index(drop=True)


def _resolve_manifest_paths(frame: pd.DataFrame, manifest_path: Path) -> pd.DataFrame:
    result = frame.copy()
    for column in ["alt_path", "mat_path", "ap_path"]:
        result[column] = result[column].map(
            lambda value: str((manifest_path.parent / str(value)).resolve())
            if not Path(str(value)).expanduser().is_absolute()
            else str(Path(str(value)).expanduser().resolve())
        )
    return result


def load_manifest(path: str | Path, *, future: bool) -> pd.DataFrame:
    manifest_path = Path(path).expanduser().resolve()
    frame = pd.read_csv(manifest_path)
    required = FUTURE_MANIFEST_COLUMNS if future else HISTORICAL_MANIFEST_COLUMNS
    require_columns(frame, required, "未来 manifest" if future else "历史 manifest")
    frame = frame[required].copy()
    frame["year"] = pd.to_numeric(frame["year"], errors="raise").astype(int)
    if future:
        keys = ["scheme", "scenario", "climate_model", "year"]
        if frame.duplicated(keys).any():
            raise ValueError(f"未来 manifest 的 {keys} 组合必须唯一。")
        for _, group in frame.groupby(keys[:-1], sort=False):
            validate_years(group["year"])
    elif frame["year"].duplicated().any():
        raise ValueError("历史 manifest 每个年份只能出现一次。")
    else:
        validate_years(frame["year"])
    frame = _resolve_manifest_paths(frame, manifest_path)
    for column in ["alt_path", "mat_path", "ap_path"]:
        missing = [value for value in frame[column] if not Path(value).exists()]
        if missing:
            raise FileNotFoundError(f"manifest 中有 {len(missing)} 个不存在的 {column} 文件。")
    return frame.sort_values("year").reset_index(drop=True)


def load_driver_table(path: str | Path, expected_grid_ids: np.ndarray) -> np.ndarray:
    """读取逐格点驱动文件；公开接口统一要求 grid_id,value 两列。"""
    frame = read_table(path)
    require_columns(frame, ["grid_id", "value"], f"驱动文件 {path}")
    if frame["grid_id"].duplicated().any():
        raise ValueError(f"驱动文件 {path} 的 grid_id 不能重复。")
    indexed = frame.set_index("grid_id")
    missing = pd.Index(expected_grid_ids).difference(indexed.index)
    extra = indexed.index.difference(pd.Index(expected_grid_ids))
    if len(missing) or len(extra):
        raise ValueError(f"驱动文件 {path} 与基线格点不一致: missing={len(missing)}, extra={len(extra)}")
    values = pd.to_numeric(indexed.loc[expected_grid_ids, "value"], errors="coerce").to_numpy(dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError(f"驱动文件 {path} 含有缺失值或无穷值。")
    return values


def validate_years(years: Iterable[int]) -> None:
    ordered = sorted({int(year) for year in years})
    if not ordered:
        raise ValueError("年份列表不能为空。")
    expected = list(range(ordered[0], ordered[-1] + 1))
    if ordered != expected:
        raise ValueError("年份必须连续。")
