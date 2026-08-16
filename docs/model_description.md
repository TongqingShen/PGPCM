# PGPCM model description

## Inputs and layers

PGPCM accepts five carbon stocks (`C1-C5`), active-layer thickness (`ALT`), mean annual temperature (`MAT`), annual precipitation (`AP`), and soil pH. The carbon pools represent 0-1, 1-2, 2-3, 3-6, and 6-10 m.

## Neural parameterization

`MLP_k` receives fixed-range normalized `S=C1+C2+C3`, `MAT`, and `AP`. Softplus plus a small epsilon guarantees a positive `k`. `MLP_Q` receives normalized `AP` and `pH`; a sigmoid transform constrains `Q10` to `(1, 5)`.

## Physics-guided decomposition

ALT is not an MLP input. It determines each layer's thawed fraction from layer geometry. The common process equations are:

```text
lambda_i = f_i k Q10^(MAT/10)
R_i = C_i [1 - exp(-lambda_i)]
C_i,t+1 = C_i,t exp(-lambda_i,t)
```

Without an external carbon input, each layer satisfies `R_i + C_i,t+1 = C_i,t`.

## Recursive applications

For future projection, baseline `k*` and pH remain fixed, while annual AP, MAT, and ALT update `Q10`, temperature response, and thaw fraction. Historical inversion applies the inverse stock equation and processes years in descending order.
