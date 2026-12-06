| variant | model | coef | clustered SE | p | IRR | n | bases | note |
|---|---|---|---|---|---|---|---|---|
| FU2_nobulk | M1 (NegativeBinomial) | 0.7361 | 0.0397 | 7.32e-77 | 2.088 | 21,870 | 930 |  |
| FU2_nobulk | M2 (Poisson(PPML)) | 0.7644 | 0.0626 | 2.5e-34 | 2.148 | 21,870 | 930 |  |
| FU2_nobulk | M3 (Poisson(PPML)) | -0.0116 | 0.0380 | 0.76 | 0.988 | 21,870 | 930 |  |
| FU3_allbases | M1 (Poisson(PPML)) | 0.9496 | 0.0116 | 0 | 2.585 | 211,799 | 18,371 | NB-MLE unstable; PPML substituted for M1. |
| FU3_allbases | M2 (Poisson(PPML)) | 0.9645 | 0.0153 | 0 | 2.624 | 211,799 | 18,371 |  |
| FU3_allbases | M3 (Poisson(PPML)) | -0.0454 | 0.0406 | 0.263 | 0.956 | 211,799 | 18,371 | M3 via exact two-way FE Poisson (corrected 2026-12-06; the earlier L-BFGS fit gave -0.0211 before converging). |
| FU4_postbreak | M3 (Poisson(PPML)) | -0.0256 | 0.0429 | 0.551 | 0.975 | 11,611 | 932 |  |
| FU5_firstdiff | FD-OLS (OLS) | -9.1824 | 0.7556 | 5.52e-34 | -- | 20,985 | 923 | First differences with month FE; SEs clustered by base. |

Main-spec results for comparison: M1 NB 0.550 (0.019), M2 PPML 0.766 (0.060), M3 PPML -0.007 (0.041), p=0.87.
