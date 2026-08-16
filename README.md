# Physics-Guided Permafrost Carbon Model (PGPCM)

PGPCM combines neural parameterization with explicit, layer-resolved carbon decomposition equations. The neural networks estimate a positive decomposition parameter (`k`) and a bounded temperature sensitivity (`Q10`), while active-layer thickness directly determines the thawed fraction of five soil layers. Carbon emissions and remaining stocks are then calculated by physical equations rather than by an unconstrained output layer.

This private repository accompanies the unpublished manuscript *Warming, Wetting, and Thawing Compound to Increase Permafrost Carbon Release Risk on the Tibetan Plateau*. The code is being shared for reproducibility and remains under development until the manuscript is published.

The repository contains code for model training, two-stage hyperparameter search, cross-validation, inference, historical inversion, future recursive projection, eight controlled-driver simulations, and factorial decomposition of main and interaction effects.

No observations, gridded forcing data, fitted weights, checkpoints, paper results, or figures are distributed with the code.

## Model equations

```text
S = C1 + C2 + C3
k = Softplus[MLP_k(S, MAT, AP)] + epsilon
Q10 = 1 + 4 sigmoid[MLP_Q(AP, pH)]
lambda_i = f_i(ALT) k Q10^(MAT/10)
R_i = C_i [1 - exp(-lambda_i)]
C_i,t+1 = C_i,t exp(-lambda_i,t)
```

The five layers are 0-1, 1-2, 2-3, 3-6, and 6-10 m.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[test]"
pgpcm --help
```

## Commands

```bash
pgpcm validate-data --config configs/example_config.yaml
pgpcm tune --config configs/paper_config.yaml
pgpcm train-cv --config configs/paper_config.yaml
pgpcm predict --config configs/example_config.yaml
pgpcm invert-history --config configs/example_config.yaml
pgpcm project-future --config configs/example_config.yaml
pgpcm counterfactual --config configs/example_config.yaml
pgpcm decompose --input outputs/counterfactual/counterfactual_annual.csv
```

All paths are supplied by the user through YAML files or command-line options. See `docs/data_format.md` before preparing inputs.

## Reproducibility

Training writes fold metrics, out-of-fold predictions, selected hyperparameters, random seeds, package versions, and a local checkpoint. Checkpoints and outputs are ignored by Git and must not be committed.

## Citation and license

The manuscript is not yet published, so citation metadata and a DOI are not currently available. No software license is granted at this stage. A license, versioned release, and citation information will be added before the repository is made public.

Chinese documentation is available in [README_zh.md](README_zh.md).
