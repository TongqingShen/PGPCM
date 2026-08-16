from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from .config import load_config, resolve_path
from .counterfactual import run_counterfactual, run_decomposition
from .data import load_baseline_table, load_manifest, load_training_table
from .historical import run_historical_inversion
from .projection import run_future_projection, run_prediction
from .training import run_train_cv, run_two_stage_search


def _resolve_section_paths(config: dict[str, Any]) -> dict[str, Any]:
    """统一解析配置中的路径，防止运行逻辑依赖当前工作目录。"""
    fields = {
        "training": ["data_path", "output_dir"],
        "inference": ["checkpoint_path", "input_path", "output_path"],
        "projection": ["baseline_path", "future_manifest", "checkpoint_path", "output_dir"],
        "historical": ["baseline_path", "historical_manifest", "checkpoint_path", "output_dir"],
        "counterfactual": ["output_dir"],
    }
    for section_name, names in fields.items():
        section = config.get(section_name)
        if not isinstance(section, dict):
            continue
        for name in names:
            if section.get(name) not in (None, ""):
                section[name] = str(resolve_path(config, section[name]))
    return config


def _print_outputs(outputs: dict[str, Path] | Path) -> None:
    if isinstance(outputs, Path):
        print(outputs)
        return
    for name, path in outputs.items():
        print(f"{name}: {path}")


def command_validate(config: dict[str, Any]) -> None:
    checked: list[str] = []
    training = config.get("training", {})
    if training.get("data_path"):
        frame = load_training_table(training["data_path"], sheet=training.get("sheet", 0))
        checked.append(f"training: {len(frame)} rows")
    projection = config.get("projection", {})
    if projection.get("baseline_path"):
        frame = load_baseline_table(projection["baseline_path"])
        checked.append(f"baseline: {len(frame)} rows")
    if projection.get("future_manifest"):
        frame = load_manifest(projection["future_manifest"], future=True)
        checked.append(f"future manifest: {len(frame)} rows")
    historical = config.get("historical", {})
    if historical.get("historical_manifest"):
        frame = load_manifest(historical["historical_manifest"], future=False)
        checked.append(f"historical manifest: {len(frame)} rows")
    if not checked:
        raise ValueError("配置中没有可校验的数据路径。")
    print("Data validation passed")
    for item in checked:
        print(f"- {item}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pgpcm",
        description="Physics-Guided Permafrost Carbon Model",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in [
        "validate-data",
        "tune",
        "train-cv",
        "predict",
        "invert-history",
        "project-future",
        "counterfactual",
    ]:
        subparser = subparsers.add_parser(command)
        subparser.add_argument("--config", type=Path, required=True)
    decompose = subparsers.add_parser("decompose")
    decompose.add_argument("--input", type=Path, required=True)
    decompose.add_argument("--output-dir", type=Path, default=Path("outputs/decomposition"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "decompose":
        _print_outputs(run_decomposition(args.input, args.output_dir))
        return 0
    config = _resolve_section_paths(load_config(args.config))
    commands = {
        "validate-data": command_validate,
        "tune": run_two_stage_search,
        "train-cv": run_train_cv,
        "predict": run_prediction,
        "invert-history": run_historical_inversion,
        "project-future": run_future_projection,
        "counterfactual": run_counterfactual,
    }
    result = commands[args.command](config)
    if result is not None:
        _print_outputs(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
