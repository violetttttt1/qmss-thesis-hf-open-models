| model | family | coef (log_cum_prev) | clustered SE | p | 95% CI | IRR | IRR 95% CI |
|---|---|---|---|---|---|---|---|
| M1 | NegativeBinomial | 0.5499 | 0.0193 | 6.94e-178 | [0.5120, 0.5877] | 1.7330 | [1.6685, 1.7999] |
| M2 | Poisson(PPML) | 0.7655 | 0.0601 | 4.02e-37 | [0.6476, 0.8834] | 2.1501 | [1.9110, 2.4190] |
| M3 | Poisson(PPML) | -0.0069 | 0.0412 | 0.868 | [-0.0877, 0.0740] | 0.9932 | [0.9160, 1.0768] |

NB alpha (M1) = 4.599 >> 0: strong overdispersion (Poisson rejected).
M2/M3: NB with fixed effects failed to converge (M2: maxiter exceeded; M3: NaN) -> Poisson PML with clustered SEs, per pre-registered fallback.
n = 21,917, bases = 932.
