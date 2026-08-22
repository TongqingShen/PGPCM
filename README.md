## Model formulation

### 1. Neural parameterization

For each time step t, the carbon-state variable used by the decomposition network is defined as:

```text
S_t = C_1,t + C_2,t + C_3,t
```

The neural network first produces an unconstrained output:

```text
u_k,t = MLP_k(S_t, MAT_t, AP_t)
```

The decomposition parameter is constrained to be positive using the Softplus transformation:

```text
k_t = log[1 + exp(u_k,t)] + epsilon
```

where `epsilon > 0` ensures that the decomposition parameter remains strictly positive.

The second neural network produces:

```text
u_Q,t = MLP_Q(AP_t, pH)
```

Temperature sensitivity is then constrained using a sigmoid transformation:

```text
Q10_t = 1 + 4 / [1 + exp(-u_Q,t)]
```

which ensures:

```text
1 < Q10_t < 5
```

The neural networks therefore estimate physically constrained model parameters rather than predicting carbon emissions directly.

### 2. Soil-layer structure and thaw constraint

The soil carbon pool is divided into five depth intervals:

| Layer | Depth interval |
| --- | --- |
| 1 | 0-1 m |
| 2 | 1-2 m |
| 3 | 2-3 m |
| 4 | 3-6 m |
| 5 | 6-10 m |

For layer `i`, `z_i^-` and `z_i^+` denote the upper and lower depth boundaries of the layer.

The thawed fraction is determined directly from active-layer thickness (ALT):

```text
                 0,                              ALT_t <= z_i^-

f_i(ALT_t) =     (ALT_t - z_i^-) /
                 (z_i^+ - z_i^-),                z_i^- < ALT_t < z_i^+

                 1,                              ALT_t >= z_i^+
```

A completely frozen layer therefore has a thawed fraction of zero. A partially thawed layer contributes in proportion to its thawed thickness, whereas a fully thawed layer has a thawed fraction of one.

### 3. Layer-resolved carbon decomposition

For each layer `i = 1, ..., 5`, the effective decomposition intensity is:

```text
lambda_i,t = f_i(ALT_t) * k_t * Q10_t^(MAT_t / 10)
```

Annual carbon release from layer `i` is:

```text
R_i,t = C_i,t * [1 - exp(-lambda_i,t)]
```

The remaining carbon stock is updated recursively as:

```text
C_i,t+1 = C_i,t * exp(-lambda_i,t)
```

Total carbon release at time `t` is:

```text
R_t = sum(R_i,t),  i = 1, ..., 5
```

This architecture explicitly separates parameter learning from process simulation. The neural networks estimate `k` and `Q10`, whereas thaw exposure, carbon release, and carbon-stock evolution are governed by the physical equations above.
