#!/usr/bin/env python3
"""Step 6b: main M3 (Poisson PML + base FE + month FE) on the main panel.

Writes output/m3_coef_se.npy = [coef, cluster_se] for log_cum_prev, which
step6_models.py reads to fill the M3 row of regression_table.csv.
Run this BEFORE step6_models.py.

Same two-step estimator as step7b_m3.py: a plain GLM Poisson fit, then a
cluster-robust (by base) sandwich from statsmodels' cov_cluster, because a
combined fit(cov_type='cluster') does not complete on ~990 regressors.
Expected result: coef -0.0069, se 0.0412 (Table 8, M3).
"""
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.sandwich_covariance import cov_cluster

warnings.filterwarnings("ignore")

SEED = 20261007
OUT = Path(os.environ.get("HF_PANEL_OUT", "output"))
LOG = OUT / "filter_audit_log.txt"
np.random.seed(SEED)


def log(msg: str):
    with LOG.open("a") as f:
        f.write(msg + "\n")
    print(msg, flush=True)


def month_dummies(panel: pd.DataFrame):
    """Month dummies, dropping months with zero total new_deriv (unidentified FE)."""
    tot = panel.groupby("month")["new_deriv"].sum()
    good = tot[tot > 0].index
    return pd.get_dummies(panel["month"].where(panel["month"].isin(good), "0000-00"),
                          prefix="m", drop_first=True, dtype=np.float32
                          ).drop(columns=["m_0000-00"], errors="ignore")


def main():
    panel = pd.read_parquet(OUT / "panel_main.parquet")
    y = panel["new_deriv"].to_numpy(dtype=np.float64)
    groups = panel["base_id"].astype("category").cat.codes.to_numpy()
    log(f"M3 main: n={len(panel):,} bases={panel['base_id'].nunique():,}")

    Xb = pd.get_dummies(panel["base_id"], prefix="b", drop_first=True, dtype=np.float32)
    X3 = sm.add_constant(pd.concat([panel[["log_cum_prev"]].astype(np.float32), Xb,
                                    month_dummies(panel)], axis=1))
    del Xb
    log(f"M3 main: design {X3.shape}, fitting...")
    m3 = sm.GLM(y, X3, family=sm.families.Poisson()).fit(disp=0, maxiter=200)
    cc = cov_cluster(m3, groups)
    i = list(X3.columns).index("log_cum_prev")
    b, se = float(m3.params["log_cum_prev"]), float(np.sqrt(np.diag(cc))[i])
    np.save(OUT / "m3_coef_se.npy", np.array([b, se]))
    log(f"M3 main: coef={b:.4f} se={se:.4f} llf={m3.llf:.1f} -> m3_coef_se.npy")


if __name__ == "__main__":
    main()
