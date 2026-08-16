from pathlib import Path

import pandas as pd

from pgpcm.counterfactual import CASES, run_decomposition


def test_factorial_decomposition_closes(tmp_path: Path):
    rows = []
    values = {
        "E000": 10.0,
        "E100": 12.0,
        "E010": 11.0,
        "E001": 13.0,
        "E110": 14.5,
        "E101": 16.0,
        "E011": 15.0,
        "E111": 19.0,
    }
    for case in CASES:
        row = {
            "scheme": "scheme-a",
            "scenario": "scenario-a",
            "climate_model": "model-a",
            "year": 2020,
            "case": case,
            "emissions_total": values[case],
        }
        for layer in range(1, 6):
            row[f"emissions_L{layer}"] = values[case] / 5.0
        rows.append(row)
    input_path = tmp_path / "counterfactual.csv"
    pd.DataFrame(rows).to_csv(input_path, index=False)
    outputs = run_decomposition(input_path, tmp_path / "out")
    check = pd.read_csv(outputs["check"])
    assert check["max_abs_error"].max() < 1e-12
    annual = pd.read_csv(outputs["annual"])
    assert set(annual["effect"]) == {
        "MAT", "AP", "ALT", "MAT_AP", "MAT_ALT", "AP_ALT", "MAT_AP_ALT", "total_change"
    }
