# Physics-Guided Permafrost Carbon Model (PGPCM)

PGPCM simulates carbon release from thawing permafrost soils on the Tibetan Plateau. It combines neural-network estimates of the decomposition rate constant (*k*) and its temperature sensitivity (Q₁₀) with physical equations for five soil layers spanning 0–10 m. For each grid cell, the model uses an annual effective thaw depth (*Dₙ*) derived from active-layer thickness and permafrost status. The position of *Dₙ* relative to the layer boundaries determines the fraction of each layer available for decomposition.

In future projections, a fraction of annual net primary production (NPP) enters the upper metre of soil continuously throughout the year. The model tracks annual heterotrophic respiration (Rh), plant carbon input and remaining carbon stocks. Net soil carbon loss equals total Rh minus plant carbon input.

The [calibration dataset](data/PGPCM_Annual_Rh.xlsx) contains 136 annual Rh estimates and their references.

## Model capabilities

- Select [training hyperparameters](src/pgpcm/parameters.json) by two-stage grid search and fivefold cross-validation.
- Estimate *k*, Q₁₀ and annual Rh from site inputs using the [fitted model weights](src/pgpcm/weights/pgpcm_rh136.pt).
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

For site prediction, each input row contains a unique `id`, five soil carbon stocks (`C1`–`C5`, kg C m⁻²), a depth input (`ALT`, m), mean annual air temperature (`MAT`, °C), annual precipitation (`AP`, mm yr⁻¹) and soil `pH`. The five depth intervals are 0–1, 1–2, 2–3, 3–6 and 6–10 m. Calibration uses these nine predictors and the annual target `Rh_obs` (kg C m⁻² yr⁻¹).

For regional projections, `baseline.csv` supplies the initial stocks and baseline environment. The manifest `years.csv` lists each simulation year and its driver file. Each annual file contains `id,MAT,AP,ALT,NPP` for the baseline pixels. In these files, the `ALT` column carries the effective thaw depth for the selected permafrost-extent scenario. The main simulation uses 70% of annual NPP as plant carbon input to the 0–1 m layer.
