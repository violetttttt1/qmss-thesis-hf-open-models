#!/usr/bin/env python3
"""FU5: First differences.

d_new_deriv_t = new_deriv_t - new_deriv_{t-1} on d_log_cum_prev_t, with month FE.
OLS with SEs clustered by base. Reported next to M3.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).parent))
from fu_common import OUT, log, month_dummies


def main():
    panel = pd.read_parquet(OUT / "panel_main.parquet").sort_values(["base_id", "month"])
    g = panel.groupby("base_id")
    panel["d_new"] = g["new_deriv"].diff()
    panel["d_logcum"] = g["log_cum_prev"].diff()
    fd = panel.dropna(subset=["d_new", "d_logcum"]).copy()
    log(f"FU5: FD sample: obs={len(fd):,} (dropped {len(panel) - len(fd):,} first-month rows), "
        f"bases={fd['base_id'].nunique():,}")
    log(f"FU5: share of d_new == 0: {(fd['d_new'] == 0).mean():.2%}, "
        f"share of d_logcum == 0: {(fd['d_logcum'] == 0).mean():.2%}")

    y = fd["d_new"].to_numpy(float)
    groups = fd["base_id"].astype("category").cat.codes.to_numpy()
    # month dummies from the ORIGINAL panel (zero-total months dropped there)
    Xm_full = month_dummies(panel)
    Xm = Xm_full.loc[fd.index].reset_index(drop=True)
    X = sm.add_constant(pd.concat([fd[["d_logcum"]].astype(np.float32).reset_index(drop=True),
                                   Xm], axis=1))
    m = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": groups})
    b, se = float(m.params["d_logcum"]), float(m.bse["d_logcum"])
    lo, hi = b - 1.96 * se, b + 1.96 * se
    log(f"FU5: FD-OLS: d_new on d_logcum + month FE: coef={b:.4f} se={se:.4f} "
        f"p={2 * norm.sf(abs(b / se)):.3g}")
    row = {"variant": "FU5_firstdiff", "model": "FD-OLS", "family": "OLS",
           "variable": "d_log_cum_prev", "coef": b, "se_clustered_by_base": se,
           "p_value": float(2 * norm.sf(abs(b / se))), "ci95_low": lo, "ci95_high": hi,
           "IRR": np.nan, "IRR_ci95_low": np.nan, "IRR_ci95_high": np.nan,
           "converged": True, "n_obs": len(fd), "n_bases": fd["base_id"].nunique(),
           "extra_controls": "", "note": "First differences with month FE; SEs clustered by base."}
    out = OUT / "followup_regression_table.csv"
    pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)
    log(f"FU5: appended 1 row to {out.name}")


if __name__ == "__main__":
    main()
