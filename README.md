# Physics-Guided Permafrost Carbon Model (PGPCM)

The Physics-Guided Permafrost Carbon Model (PGPCM) combines neural-network parameterization with explicit layer-resolved carbon decomposition equations. The neural networks are used only to estimate a positive decomposition parameter `k` and a bounded temperature sensitivity `Q10`. Active-layer thickness directly determines the thawed fraction of five soil layers, while carbon emissions and remaining carbon stocks are calculated using physical equations.

This private repository accompanies the unpublished manuscript *Warming, Wetting, and Thawing Compound to Increase Permafrost Carbon Release Risk on the Tibetan Plateau* and provides the model implementation for reproducibility. The code remains under development and verification until the manuscript is published.

The repository includes:

* two-stage hyperparameter search;
* 5-fold cross-validation and out-of-fold (OOF) prediction;
* full-data training and single-run inference;
* annual historical reconstruction of carbon stocks;
* recursive projection of future carbon emissions and carbon stocks;
* eight combinations of fixed and changing drivers;
* decomposition of the main and interaction effects of MAT, AP, and ALT.

The repository does not include observational data, fitted model weights, checkpoints, manuscript results, or figures.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[test]"
pgpcm --help
```

## Common commands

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

Please read `docs/data_format.md` before running the model. All file paths must be specified by the user through configuration files; the code does not depend on any fixed local directory.

## Citation and license

The manuscript has not yet been published, so no DOI or formal citation information is currently available. No software license is granted at this stage. A license, versioned release, and citation information will be added before the repository is made public.
