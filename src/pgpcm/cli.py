"""Command line entry points operating on already prepared model inputs."""
import argparse
import json
from itertools import chain
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import config
from .attribution import CASES, case_drivers
from .model import load_model_for_inference, set_seed
from .projection import baseline_parameters, simulate_years

DEFAULT_PARAMETERS = Path(__file__).with_name("parameters.json")


def load_inputs(path):
    frame = pd.read_csv(path, dtype={"id": str})
    required = ["id", *config.X_COLS]
    missing = sorted(set(required).difference(frame))
    if missing:
        raise ValueError(f"Missing input columns {missing}")
    if frame.empty or frame.id.isna().any() or not frame.id.is_unique:
        raise ValueError("Provide a nonempty table with unique pixel or record IDs.")
    values = frame[config.X_COLS].to_numpy(dtype="float32")
    if not np.isfinite(values).all() or (values[:, :6] < 0).any() or (values[:, 7] < 0).any():
        raise ValueError("Invalid model input. Check SOC, ALT, MAT, AP and pH.")
    return frame


def predict(args):
    frame = load_inputs(args.input)
    model, _ = load_model_for_inference(args.weights)
    with torch.inference_mode():
        x = torch.tensor(frame[config.X_COLS].to_numpy(dtype="float32"))
        rh, k, q10, _, _ = model(x)
    result = pd.DataFrame({"id": frame.id, "annual_Rh": rh.flatten().tolist(),
                           "k": k.flatten().tolist(), "Q10": q10.flatten().tolist()})
    result.to_csv(args.output, index=False, mode="x")


def read_years(manifest, ids):
    index = pd.read_csv(manifest)
    if index.empty or not {"year", "path"}.issubset(index):
        raise ValueError("Expected a year,path manifest in chronological order.")
    years = index["year"].to_numpy()
    if not np.isfinite(years).all() or not np.equal(years, years.astype(int)).all():
        raise ValueError("Non-integer year in manifest.")
    if not np.all(np.diff(years) == 1):
        raise ValueError("Years must be consecutive and unique.")
    for year, path in zip(years, index["path"]):
        frame = pd.read_csv(manifest.parent / path, dtype={"id": str}).set_index("id", verify_integrity=True)
        if set(frame.index) != set(ids):
            raise ValueError(f"Pixel IDs differ in {year}.")
        fields = frame.loc[ids, ["MAT","AP","ALT","NPP"]]
        if (fields[["AP","ALT","NPP"]] < 0).any().any() or np.isinf(fields.to_numpy()).any():
            raise ValueError(f"Invalid forcing in {year}. Use blank cells for missing data.")
        yield int(year), {k: fields[k].to_numpy(dtype=float) for k in fields}


def project(args):
    baseline = load_inputs(args.input)
    model, _ = load_model_for_inference(args.weights)
    stocks, k, ph = baseline_parameters(model, baseline)
    drivers = case_drivers(args.case, read_years(args.manifest, baseline.id.tolist()),
                           baseline["ALT"].to_numpy())
    first = next(drivers)
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        try:
            for year, result, _, _, _ in (
                simulate_years(model, stocks, k, ph, chain([first], drivers), args.alpha, first[0])
            ):
                frame = pd.DataFrame({"id": baseline.id, "year": year, "input": result.input_mass,
                                      "Rh": result.rh_total, "net_loss": result.net_loss, "delta_SOC": result.delta_soc})
                for j in range(5):
                    frame[f"Rh{j+1}"] = result.respiration[:, j]
                    frame[f"SOC{j+1}_end"] = result.end[:, j]
                frame.to_csv(stream, index=False, header=(year == first[0]))
        except BaseException:
            args.output.unlink(missing_ok=True)
            raise


def calibrate(args):
    from . import training as t
    hp = json.loads(args.parameters.read_text())
    if args.command == "fit":
        if (args.output/"best_k_shared_q10_model_cv.pt").exists():
            raise FileExistsError("Choose a fresh checkpoint directory.")
        set_seed(config.SEED)
        t.refit_on_full_data(t.BaselineDataset(args.input), hp, args.output)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    if args.command == "cv":
        rows, predictions = t.evaluate_combo_one_split_seed(args.input, 0, hp, args.seed, config.SEED)
        pd.DataFrame(rows).to_csv(args.output/"folds.csv", index=False)
        predictions.to_csv(args.output/"out_of_fold.csv", index=False)
        return
    tables = []
    for stage in (1, 2):
        grid = (t.make_grid(config.HPARAM2_STAGE1_GRID) if stage == 1
                else t.build_hparam2_stage2_grid(tables[0]))
        scores = []
        for i, combo in enumerate(grid, 1):
            rows, _ = t.evaluate_combo_one_split_seed(args.input, 0, combo, config.SEED, config.SEED)
            summary = t.summarise_seed_fold_rows(rows)
            scores.append({**combo, **summary})
            pd.DataFrame(rows).to_csv(args.output/f"stage{stage}_{i:03d}_folds.csv", index=False)
            pd.DataFrame(scores).to_csv(args.output/f"stage{stage}.csv", index=False)
        tables.append(pd.DataFrame(scores))
    selection = t.choose_best_hparam2_combo(*tables)
    best = {key: selection[key] for key in hp}
    (args.output/"best_parameters.json").write_text(json.dumps(best, indent=2)+"\n")


def main():
    parser = argparse.ArgumentParser(description="Physics-Guided Permafrost Carbon Model")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ["predict", "project", "fit", "cv", "tune"]:
        item = commands.add_parser(name)
        item.add_argument("input", type=Path)
        item.add_argument("output", type=Path)
        if name in {"predict", "project"}:
            item.add_argument("--weights", type=Path)
        else:
            item.add_argument("--parameters", type=Path, default=DEFAULT_PARAMETERS)
        if name == "project":
            item.add_argument("--manifest", type=Path, required=True)
            item.add_argument("--alpha", type=float, default=None)
            item.add_argument("--case", choices=CASES, default="E111")
        if name == "cv":
            item.add_argument("--seed", type=int, default=config.SEED)
    args = parser.parse_args()
    if args.command == "predict":
        predict(args)
    elif args.command == "project":
        project(args)
    else:
        calibrate(args)


if __name__ == "__main__":
    main()

