# Physics-Guided Permafrost Carbon Model (PGPCM)

PGPCM estimates annual heterotrophic respiration (Rh) and changes in five soil carbon pools on the Tibetan Plateau. This version includes the Rh-calibrated model, its fitted weights and the 136 annual Rh values used for calibration.

## Annual Rh data

[PGPCM_Annual_Rh.xlsx](data/PGPCM_Annual_Rh.xlsx) contains two sheets. **Annual Rh** gives one record per row in kg C m⁻² yr⁻¹. **References** gives the full citations for the short references in column B.

| Record numbers | Source of annual Rh |
|---|---|
| 1–129 | Calculated using the paper’s seasonal Rh/Rs method. The original compilation provides soil respiration (Rs) for 49 records and Rs estimated from ecosystem respiration (Re) for 80. |
| 130–133 | Annual Rh reported by Liu et al. (2015) for four Miyaluo forest stands. Coordinates locate the research station. |
| 134–136 | Annual Rh reconstructed from the published field Rh time series at Haibei for 2010, 2011 and 2012 (Wang et al., 2014b). |

The Time column uses the reported observation window when available and otherwise gives the year label from the compilation. Where a paper covers a longer interval than its annual record, both are shown. The three Haibei years also occur among the converted records from the same study. One row is one calibration record; multiple rows can share a site and observation source. The references identify the original flux sources. The earlier [GBC compilation](https://doi.org/10.1029/2026GB009376) and [Q10Net archive](https://doi.org/10.5281/zenodo.21482790) document the respiration data underlying part of this collection. For Leiwuqi (No. 129), column B follows the calibration source table’s Global and Planetary Change reference. The daily series is also identified as “This Study” in the public Q10Net workbook.

## Run the fitted model

From this directory, install with `python -m pip install .`. The commands below accept prepared inputs. File names in the examples refer to files supplied by the model user. One CPU is sufficient for inference.

```bash
pgpcm predict sites.csv predicted_rh.csv
pgpcm project baseline.csv annual_balance.csv --manifest years.csv --alpha 0.7
```

Both input tables require a unique `id` and the columns `C1,C2,C3,C4,C5,ALT,MAT,AP,pH`. The stock variables are kg C m⁻² in the 0–1, 1–2, 2–3, 3–6 and 6–10 m layers. ALT is in metres, MAT in °C and AP in mm yr⁻¹. The `predict` command evaluates each supplied stock profile and returns annual Rh, k and Q10.

For projections, `years.csv` has columns `year,path` in consecutive yearly order. Each path points to a CSV with `id,MAT,AP,ALT,NPP` for the same baseline pixels. Paths are relative to the manifest or absolute. NPP is kg C m⁻² yr⁻¹. Supply the appropriate annual ALT series for the fixed or changing permafrost scheme. Missing drivers use blank cells. Zero NPP is a valid input.

The model evaluates k once from the baseline 0–3 m stock, MAT and AP. Annual AP and baseline pH determine Q10. Temperature and the thawed fraction of each layer determine its annual decomposition rate. A fraction α of annual NPP enters the top metre continuously. The annual output includes layer Rh and end-of-year stocks, plant input, total Rh, net soil carbon loss (Rh minus input) and stock change. The stock supplied in the baseline file is the opening stock of the first year in the manifest. The paper uses 2020–2100 and α = 0.7. `--case` selects one of the eight temperature, precipitation and thaw driver combinations (default E111). Fixed MAT and AP use the first year; fixed thaw uses baseline ALT. All combinations use the same annual NPP series.

## Calibration

The fitted checkpoint is [pgpcm_rh136.pt](src/pgpcm/weights/pgpcm_rh136.pt); the selected hyperparameters are in [parameters.json](src/pgpcm/parameters.json). The paper’s training uses Adam, MSE, batch size 8, learning rate 0.0016, weight decay 0.000001 and 4,000 epochs. The k and Q10 networks have hidden widths (32, 32) and (96, 64). The trained weights use the original fixed predictor scaling.

To fit or evaluate a model, supply a separate prepared Excel sheet with the nine predictors above and an annual target named `Rh_obs`. The shared annual Rh workbook supplies the targets and their source metadata.

```bash
pgpcm cv training.xlsx cv_output
pgpcm tune training.xlsx search_output
pgpcm fit training.xlsx fit_output
```

The two-stage search uses shuffled fivefold validation with seed 42. It selects by lowest mean fold MSE, then highest mean fold R², then fewest hidden units. `cv --seed` changes the split seed while retaining the original initialization seed. The fitted checkpoint was produced with PyTorch 2.10.0. The earlier [PGPCM code archive](https://doi.org/10.5281/zenodo.22055385) documents the preceding model release.

