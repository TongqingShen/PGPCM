# Physics-Guided Permafrost Carbon Model (PGPCM)

PGPCM is a physics-guided, layer-resolved model for simulating permafrost soil carbon release under changing climate and thaw conditions. It combines neural parameterization with explicit carbon decomposition equations.

The neural networks are used only to estimate two physically constrained parameters: a positive decomposition parameter \(k\) and a bounded temperature sensitivity \(Q_{10}\). Active-layer thickness (ALT) explicitly determines the thawed fraction of each soil layer. Carbon emissions and remaining carbon stocks are then calculated from physical decomposition equations rather than from an unconstrained neural-network output layer.

This private repository accompanies the unpublished manuscript *Warming, Wetting, and Thawing Compound to Increase Permafrost Carbon Release Risk on the Tibetan Plateau*. The code is shared for reproducibility and remains under development until the manuscript is published.

The repository includes workflows for model training, two-stage hyperparameter optimization, cross-validation, inference, historical inversion, recursive future projection, controlled-driver simulations, and factorial decomposition of main and interaction effects.

No observations, gridded forcing data, fitted model weights, checkpoints, manuscript results, or figures are distributed with this repository.

## Model formulation

### 1. Neural parameterization

For each time step \(t\), the carbon-state variable used by the decomposition network is

$$
S_t = C_{1,t} + C_{2,t} + C_{3,t}.
$$

The decomposition parameter \(k_t\) is estimated as

$$
k_t
=
\operatorname{Softplus}
\left[
\operatorname{MLP}_k
\left(
S_t,\mathrm{MAT}_t,\mathrm{AP}_t
\right)
\right]
+
\varepsilon,
$$

where \(\varepsilon > 0\) ensures that the decomposition parameter remains strictly positive.

Temperature sensitivity is estimated independently from annual precipitation and soil pH:

$$
Q_{10,t}
=
1
+
4\,\sigma
\left[
\operatorname{MLP}_{Q}
\left(
\mathrm{AP}_t,\mathrm{pH}
\right)
\right],
$$

where \(\sigma(\cdot)\) is the sigmoid function. This transformation constrains

$$
1 < Q_{10,t} < 5.
$$

Thus, the neural networks estimate physically interpretable model parameters rather than carbon emissions directly.

### 2. Soil-layer structure and thaw constraint

The soil carbon pool is divided into five depth intervals:

| Layer | Depth interval |
|---|---|
| 1 | 0–1 m |
| 2 | 1–2 m |
| 3 | 2–3 m |
| 4 | 3–6 m |
| 5 | 6–10 m |

For layer \(i\), let \(z_i^{-}\) and \(z_i^{+}\) denote its upper and lower depth boundaries. The thawed fraction is determined directly from active-layer thickness:

$$
f_i(\mathrm{ALT}_t)
=
\operatorname{clip}
\left(
\frac{\mathrm{ALT}_t-z_i^{-}}
{z_i^{+}-z_i^{-}},
0,
1
\right).
$$

Equivalently,

$$
f_i(\mathrm{ALT}_t)
=
\begin{cases}
0,
& \mathrm{ALT}_t \le z_i^{-}, \\[6pt]
\dfrac{\mathrm{ALT}_t-z_i^{-}}
{z_i^{+}-z_i^{-}},
& z_i^{-}<\mathrm{ALT}_t<z_i^{+}, \\[10pt]
1,
& \mathrm{ALT}_t \ge z_i^{+}.
\end{cases}
$$

A completely frozen layer therefore contributes no decomposable carbon, a partially thawed layer contributes in proportion to its thawed thickness, and a fully thawed layer contributes its entire carbon pool.

### 3. Layer-resolved carbon decomposition

For each layer \(i=1,\ldots,5\), the effective decomposition intensity is

$$
\lambda_{i,t}
=
f_i(\mathrm{ALT}_t)\,
k_t\,
Q_{10,t}^{\mathrm{MAT}_t/10}.
$$

Annual carbon release from layer \(i\) is

$$
R_{i,t}
=
C_{i,t}
\left[
1-\exp\left(-\lambda_{i,t}\right)
\right].
$$

The remaining carbon stock is updated recursively as

$$
C_{i,t+1}
=
C_{i,t}
\exp\left(-\lambda_{i,t}\right).
$$

Total carbon release at time \(t\) is

$$
R_t
=
\sum_{i=1}^{5}R_{i,t}.
$$

This architecture explicitly separates parameter learning from process simulation. The neural networks estimate \(k\) and \(Q_{10}\), whereas thaw exposure, carbon release, and carbon-stock evolution are governed by the physical equations above.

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

All input and output paths are supplied by the user through YAML configuration files or command-line options. See [`docs/data_format.md`](docs/data_format.md) before preparing model inputs.

## Reproducibility

Training records the information required to reproduce individual model runs, including fold-level metrics, out-of-fold predictions, selected hyperparameters, random seeds, package versions, and local model checkpoints.

Checkpoints, model outputs, forcing data, and manuscript results are excluded from version control and must not be committed to the repository.

## Citation and license

The accompanying manuscript has not yet been published; therefore, formal citation metadata and a DOI are not currently available.

No software license is granted at this stage. A license, versioned software release, and citation information will be added before the repository is made public.

Chinese documentation is available in [`README_zh.md`](README_zh.md).
