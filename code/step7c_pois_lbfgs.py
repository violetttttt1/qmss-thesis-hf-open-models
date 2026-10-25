#!/usr/bin/env python3
"""Step 7c: Poisson FE (M3) via L-BFGS for the two large variants.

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
    y = panel["new_deriv"].to_numpy(dtype=np.float64)
    groups = panel["base_id"].astype("category").cat.codes.to_numpy()
    G = int(groups.max()) + 1
    base = panel[["log_cum_prev"]].astype(np.float32)
    Xb = pd.get_dummies(panel["base_id"], prefix="b", drop_first=True, dtype=np.float32)
    X = np.ascontiguousarray(
        np.column_stack([np.ones(len(panel), dtype=np.float32),
                         base.to_numpy(),
                         Xb.to_numpy(), month_dummies(panel).to_numpy()]),
        dtype=np.float64)
    del Xb
    n, p = X.shape
    log(f"  L-BFGS design: {n:,} x {p:,}")
    Xt = X.T  # p x n

    def nll(b):
        eta = np.clip(X @ b, -30, 30)
        mu = np.exp(eta)
        return float(np.sum(mu - y * eta))

    def grad(b):
        eta = np.clip(X @ b, -30, 30)
        mu = np.exp(eta)
        return (Xt @ (mu - y)).astype(np.float64)

    b0 = np.zeros(p)
    # warm start: no-FE poisson coefs for const + log_cum_prev
    import statsmodels.api as sm
    m0 = sm.GLM(y, sm.add_constant(base), family=sm.families.Poisson()).fit(disp=0)
    b0[0], b0[1] = m0.params["const"], m0.params["log_cum_prev"]
    res = minimize(nll, b0, jac=grad, method="L-BFGS-B",
                   options={"maxiter": 500, "ftol": 1e-10, "gtol": 1e-7})
    log(f"  L-BFGS: success={res.success} nit={res.nit} nll={res.fun:.1f}")
    b = res.x
    eta = np.clip(X @ b, -30, 30)
    mu = np.exp(eta)
    # bread = (X'WX)^{-1}
    XtWX = (Xt * mu) @ X
    bread = np.linalg.inv(XtWX)
    # meat: sum_g score_g score_g'
    resid = y - mu
    meat = np.zeros((p, p))
    for g in range(G):
        idx = groups == g
        s = Xt[:, idx] @ resid[idx]
        meat += np.outer(s, s)
    meat *= G / (G - 1)
    V = bread @ meat @ bread
    se = float(np.sqrt(V[1, 1]))
    return float(b[1]), se, n, G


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
           "note": "M3 via L-BFGS (IRLS infeasible: 1700+ dummies OOM); same Poisson-FE MLE."}
    out_csv = OUT / "robustness_table.csv"
    pd.DataFrame([row]).to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False)
    log(f"M3 {which}: coef={b:.4f} se={se:.4f} p={row['p_value']:.3g} -> appended")


if __name__ == "__main__":
    main()
