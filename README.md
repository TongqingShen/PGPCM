# Physics-Guided Permafrost Carbon Model (PGPCM)

PGPCM simulates carbon release from thawing permafrost soils on the Tibetan Plateau. It combines neural-network estimates of the decomposition rate constant (k) and its temperature sensitivity (Q₁₀) with physical equations for five soil layers spanning 0–10 m. Each year, active-layer thickness determines how much of each layer is thawed and available for decomposition.

In future projections, a fraction of annual net primary production (NPP) enters the upper metre of soil continuously throughout the year. The model tracks heterotrophic respiration (Rh), plant carbon input and remaining carbon stocks, allowing net soil carbon loss to be calculated as Rh minus input.

The [calibration dataset](data/PGPCM_Annual_Rh.xlsx) contains 136 annual Rh estimates and their references.

## Model capabilities

- Select [training hyperparameters](src/pgpcm/parameters.json) by two-stage grid search and fivefold cross-validation.
- Predict annual Rh, k and Q₁₀ from site inputs using the [fitted weights](src/pgpcm/weights/pgpcm_rh136.pt).
- Project annual carbon release and remaining stocks by soil layer under fixed or changing permafrost extent.
- Quantify the individual and interacting effects of temperature, precipitation and thaw using eight driver combinations.

## Installation

Install PGPCM from the repository root.

```bash
python -m pip install .
pgpcm --help
```

## Common commands

```bash
pgpcm predict sites.csv predicted_rh.csv
pgpcm project baseline.csv annual_balance.csv --manifest years.csv --alpha 0.7
pgpcm tune training.xlsx search_output
pgpcm cv training.xlsx cv_output
pgpcm fit training.xlsx fit_output
```

For prediction, each input row contains a unique `id`, five layer stocks (`C1`–`C5`, kg C m⁻²), active-layer thickness (`ALT`, m), mean annual air temperature (`MAT`, °C), annual precipitation (`AP`, mm yr⁻¹) and soil `pH`. The five depth intervals are 0–1, 1–2, 2–3, 3–6 and 6–10 m. Calibration uses the same nine predictors and the annual target `Rh_obs` (kg C m⁻² yr⁻¹).

For projections, `baseline.csv` supplies the opening stocks and baseline environment. `years.csv` lists consecutive years and file paths in columns `year,path`. Each annual file supplies `id,MAT,AP,ALT,NPP` for the baseline pixels. The main projection uses 70% of annual NPP (kg C m⁻² yr⁻¹) as plant carbon input.
