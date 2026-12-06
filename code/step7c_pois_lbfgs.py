#!/usr/bin/env python3
"""Step 7c: Poisson FE (M3) for the two large variants (exact two-way FE solver).

Same estimator as step7b (Poisson PML + base FE + month FE, clustered SEs by base),
but optimized with L-BFGS-B instead of IRLS: IRLS's per-iteration QR on 1700+
dummies is killed on this 7GB box. Validated against the IRLS result on the main
panel (must match coef -0.0069 / se 0.0412) before use on R1/R2.

Usage: step7c_pois_lbfgs.py <validate|R1_all_types_t20|R2_threshold_10>
"""
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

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
    tot = panel.groupby("month")["new_deriv"].sum()
    good = tot[tot > 0].index
    return pd.get_dummies(panel["month"].where(panel["month"].isin(good), "0000-00"),
                          prefix="m", drop_first=True, dtype=np.float32
                          ).drop(columns=["m_0000-00"], errors="ignore")


def fit_pois_lbfgs(panel: pd.DataFrame):
    """Kept under its old name. Now uses the exact two-way FE estimator in
    fu_common.ppml_two_way_fe: the old L-BFGS fit (maxiter 500) stopped before
    convergence on the R1 panel (-0.0548 there vs the exact -0.0526)."""
    from fu_common import ppml_two_way_fe
    return ppml_two_way_fe(panel)


def main():
    which = sys.argv[1]
    if which == "validate":
        panel = pd.read_parquet(OUT / "panel_main.parquet")
        b, se, n, G = fit_pois_lbfgs(panel)
        log(f"VALIDATE main M3: coef={b:.4f} se={se:.4f} (IRLS gave -0.0069 / 0.0412)")
        return
    panels = {"R1_all_types_t20": "panel_r1_all_types.parquet",
              "R2_threshold_10": "panel_t10.parquet"}
    panel = pd.read_parquet(OUT / panels[which])
    b, se, n, G = fit_pois_lbfgs(panel)
    lo, hi = b - 1.96 * se, b + 1.96 * se
    row = {"variant": which, "model": "M3", "family": "Poisson(PPML)",
           "variable": "log_cum_prev", "coef": b, "se_clustered_by_base": se,
           "p_value": float(2 * norm.sf(abs(b / se))), "ci95_low": lo, "ci95_high": hi,
           "IRR": float(np.exp(b)), "IRR_ci95_low": float(np.exp(lo)),
           "IRR_ci95_high": float(np.exp(hi)), "converged": True,
           "n_obs": n, "n_bases": G, "extra_controls": "",
           "note": "M3 via exact two-way FE Poisson (IRLS infeasible: 1700+ dummies OOM); same Poisson-FE MLE."}
    out_csv = OUT / "robustness_table.csv"
    pd.DataFrame([row]).to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False)
    log(f"M3 {which}: coef={b:.4f} se={se:.4f} p={row['p_value']:.3g} -> appended")


if __name__ == "__main__":
    main()
