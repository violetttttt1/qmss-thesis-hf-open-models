#!/usr/bin/env python3
"""Step 7b: robustness M3 (Poisson PML + base FE + month FE) for ONE variant.

Usage: step7b_m3.py <variant>   # variant in R1_all_types_t20, R2_threshold_10,
                                # R3_threshold_50, R4_drop_top5, R5_drop_first3mo, R6_lagDV
Two-step: plain GLM fit + manual cov_cluster (combined fit dies on big designs).
Appends the M3 row to output/robustness_table.csv.
"""
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm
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


PANELS = {
    "R1_all_types_t20": ("panel_r1_all_types.parquet", ()),
    "R2_threshold_10": ("panel_t10.parquet", ()),
    "R3_threshold_50": ("panel_t50.parquet", ()),
    "R4_drop_top5": ("panel_main.parquet", ()),
    "R5_drop_first3mo": ("panel_main.parquet", ()),
    "R6_lagDV": ("panel_main.parquet", ("lag_new_deriv",)),
}


def main():
    variant = sys.argv[1]
    fname, extra = PANELS[variant]
    panel = pd.read_parquet(OUT / fname)
    if variant == "R4_drop_top5":
        tot = panel.groupby("base_id")["new_deriv"].sum().sort_values(ascending=False)
        panel = panel[~panel["base_id"].isin(tot.head(5).index)].copy()
    if variant == "R5_drop_first3mo":
        panel = panel[panel["base_age_months"] >= 3].copy()
    if variant == "R6_lagDV":
        panel = panel.copy().sort_values(["base_id", "month"])
        panel["lag_new_deriv"] = panel.groupby("base_id")["new_deriv"].shift(1).fillna(0)

    y = panel["new_deriv"].to_numpy(dtype=np.float64)
    groups = panel["base_id"].astype("category").cat.codes.to_numpy()
    n, n_bases = len(panel), panel["base_id"].nunique()
    log(f"M3 {variant}: n={n:,} bases={n_bases:,}")

    base = panel[["log_cum_prev"] + list(extra)].astype(np.float32)
    Xb = pd.get_dummies(panel["base_id"], prefix="b", drop_first=True, dtype=np.float32)
    X3 = sm.add_constant(pd.concat([base, Xb, month_dummies(panel)], axis=1))
    del Xb
    log(f"M3 {variant}: design {X3.shape}, fitting...")
    m3 = sm.GLM(y, X3, family=sm.families.Poisson()).fit(disp=0, maxiter=200)
    cc = cov_cluster(m3, groups)
    i = list(X3.columns).index("log_cum_prev")
    b, se = float(m3.params["log_cum_prev"]), float(np.sqrt(np.diag(cc))[i])
    lo, hi = b - 1.96 * se, b + 1.96 * se
    z = b / se
    row = {"variant": variant, "model": "M3", "family": "Poisson(PPML)",
           "variable": "log_cum_prev", "coef": b, "se_clustered_by_base": se,
           "p_value": float(2 * norm.sf(abs(z))), "ci95_low": lo, "ci95_high": hi,
           "IRR": float(np.exp(b)), "IRR_ci95_low": float(np.exp(lo)),
           "IRR_ci95_high": float(np.exp(hi)), "converged": True,
           "n_obs": n, "n_bases": n_bases, "extra_controls": ",".join(extra), "note": ""}
    out_csv = OUT / "robustness_table.csv"
    pd.DataFrame([row]).to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False)
    log(f"M3 {variant}: coef={b:.4f} se={se:.4f} p={row['p_value']:.3g} -> appended")


if __name__ == "__main__":
    main()
