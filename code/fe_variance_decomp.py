#!/usr/bin/env python3
"""How much variation in log past fine-tunes is left for M3 (Section 4.4).

Regresses log_cum_prev on base and month fixed effects (OLS) in the main
panel and reports R-squared and the residual standard deviation.
Writes output/tables/fe_variance_decomp.csv.
Expected: R^2 = 0.86, residual SD = 0.67, raw SD = 1.81.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

OUT = Path(os.environ.get("HF_PANEL_OUT", "output"))


def main():
    p = pd.read_parquet(OUT / "panel_main.parquet")
    X = pd.get_dummies(p[["base_id", "month"]], drop_first=True, dtype=np.float32)
    X = sm.add_constant(X)
    fit = sm.OLS(p["log_cum_prev"].to_numpy(), X).fit()
    resid = fit.resid
    n, k = X.shape
    row = {
        "n_obs": n,
        "n_bases": p["base_id"].nunique(),
        "n_months": p["month"].nunique(),
        "r_squared": fit.rsquared,
        "adj_r_squared": fit.rsquared_adj,
        "sd_log_cum_prev_raw": p["log_cum_prev"].std(ddof=1),
        "sd_residual_ddof1": np.std(resid, ddof=1),
        "sd_residual_dof_adjusted": np.sqrt((resid ** 2).sum() / (n - k)),
    }
    row["ratio_resid_sd_to_raw_sd"] = row["sd_residual_ddof1"] / row["sd_log_cum_prev_raw"]
    out = OUT / "tables" if (OUT / "tables").exists() else OUT
    pd.DataFrame([row]).to_csv(out / "fe_variance_decomp.csv", index=False)
    print(pd.DataFrame([row]).T)


if __name__ == "__main__":
    main()
