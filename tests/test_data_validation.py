from pathlib import Path

import pandas as pd
import pytest

from pgpcm.data import load_baseline_table, load_manifest, load_training_table


def test_training_and_baseline_validation(tmp_path: Path):
    training = pd.DataFrame(
        {
            "C1": [1.0], "C2": [1.0], "C3": [1.0], "C4": [1.0], "C5": [1.0],
            "ALT": [1.5], "MAT": [-2.0], "AP": [500.0], "pH": [6.0], "Rs_obs": [0.1],
        }
    )
    training_path = tmp_path / "training.csv"
    training.to_csv(training_path, index=False)
    assert len(load_training_table(training_path)) == 1

    baseline = training.drop(columns=["ALT", "Rs_obs"]).copy()
    baseline.insert(0, "grid_id", [1])
    baseline_path = tmp_path / "baseline.csv"
    baseline.to_csv(baseline_path, index=False)
    assert len(load_baseline_table(baseline_path)) == 1


def test_manifest_resolves_relative_driver_paths(tmp_path: Path):
    driver = pd.DataFrame({"grid_id": [1], "value": [2.0]})
    for name in ["alt.csv", "mat.csv", "ap.csv"]:
        driver.to_csv(tmp_path / name, index=False)
    manifest = pd.DataFrame(
        {
            "year": [2000],
            "alt_path": ["alt.csv"],
            "mat_path": ["mat.csv"],
            "ap_path": ["ap.csv"],
        }
    )
    path = tmp_path / "history.csv"
    manifest.to_csv(path, index=False)
    loaded = load_manifest(path, future=False)
    assert Path(loaded.loc[0, "alt_path"]).is_absolute()


def test_missing_training_column_is_rejected(tmp_path: Path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"C1": [1]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="缺少字段"):
        load_training_table(path)
