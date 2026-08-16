# Output description

## Training

- `fold_metrics.csv`: fold-level validation metrics.
- `oof_predictions.csv`: one out-of-fold prediction per training row.
- `training_record.json`: seeds, hyperparameters, OOF metrics, and package versions.
- `checkpoints/pgpcm_model.pt`: locally fitted weights; ignored by Git.

## Hyperparameter search

- `stage1_results.csv`, `stage2_results.csv`: complete two-stage search records.
- `all_search_results.csv`: combined ranking.
- `best_parameters.json`: selected configuration and selection rule.

## Historical and future runs

- Annual CSV files contain layer and total emissions/stocks.
- `run_manifest.csv` records completed years and numerical limits.
- Optional `grid_outputs/*.npz` stores grid identifiers, five-layer stocks, and emissions.

## Counterfactual decomposition

- `counterfactual_annual.csv`: eight controlled-driver simulations.
- `driver_effects_annual.csv`: annual main and interaction effects.
- `driver_effects_cumulative.csv`: cumulative effects.
- `decomposition_check.csv`: numerical closure of component effects against total change.
