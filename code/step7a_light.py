#!/usr/bin/env python3
"""Step 7a: robustness M1 (NB) + M2 (PPML+month FE) only — cheap fits.

M3 (base+month FE) runs separately in step7b (heavy, one variant at a time).
Appends rows to output/robustness_table.csv; skips variants already present.
"""
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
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
    """Month dummies, dropping months with zero total new_deriv (unidentified FE)."""
    tot = panel.groupby("month")["new_deriv"].sum()
    good = tot[tot > 0].index
    n_drop = panel["month"].nunique() - len(good)
    if n_drop:
        log(f"    dropping {n_drop} month dummies with zero total new_deriv: "
            f"{sorted(set(panel['month'].unique()) - set(good))}")
    return pd.get_dummies(panel["month"].where(panel["month"].isin(good), "0000-00"),
                          prefix="m", drop_first=True, dtype=np.float32
                          ).drop(columns=["m_0000-00"], errors="ignore")


def fit_m1_m2(panel, extra_cols, variant):
    y = panel["new_deriv"].to_numpy(dtype=np.float64)
    groups = panel["base_id"].astype("category").cat.codes.to_numpy()
    n, n_bases = len(panel), panel["base_id"].nunique()
    rows = []

    def add_row(model, b, se, family, converged=True):
        lo, hi = b - 1.96 * se, b + 1.96 * se
        z = b / se if se else np.nan
        rows.append({"variant": variant, "model": model, "family": family,
                     "variable": "log_cum_prev", "coef": b,
                     "se_clustered_by_base": se, "p_value": float(2 * norm.sf(abs(z))),
                     "ci95_low": lo, "ci95_high": hi, "IRR": float(np.exp(b)),
                     "IRR_ci95_low": float(np.exp(lo)), "IRR_ci95_high": float(np.exp(hi)),
                     "converged": converged, "n_obs": n, "n_bases": n_bases,
                     "extra_controls": ",".join(extra_cols), "note": ""})

    base = panel[["log_cum_prev"] + list(extra_cols)].astype(np.float32)
    X1 = sm.add_constant(base)
    m1 = sm.NegativeBinomial(y, X1).fit(disp=0, maxiter=300,
                                       cov_type="cluster", cov_kwds={"groups": groups})
    add_row("M1", float(m1.params["log_cum_prev"]), float(m1.bse["log_cum_prev"]),
            "NegativeBinomial", bool(m1.mle_retvals.get("converged", False)))
    X2 = sm.add_constant(pd.concat([base, month_dummies(panel)], axis=1))
    m2 = sm.GLM(y, X2, family=sm.families.Poisson()).fit(
        disp=0, maxiter=200, cov_type="cluster", cov_kwds={"groups": groups})
    add_row("M2", float(m2.params["log_cum_prev"]), float(m2.bse["log_cum_prev"]),
            "Poisson(PPML)")
    log(f"  {variant}: M1={rows[0]['coef']:.4f} M2={rows[1]['coef']:.4f}")
    return rows


def main():
    out_csv = OUT / "robustness_table.csv"
    done = set(pd.read_csv(out_csv)["variant"].unique()) if out_csv.exists() else set()

    def run(panel, variant, extra_cols=()):
        if variant in done:
            log(f"skip {variant}")
            return
        rows = fit_m1_m2(panel, extra_cols, variant)
        pd.DataFrame(rows).to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False)

    mp = pd.read_parquet(OUT / "panel_main.parquet")
    run(pd.read_parquet(OUT / "panel_r1_all_types.parquet"), "R1_all_types_t20")
    run(pd.read_parquet(OUT / "panel_t10.parquet"), "R2_threshold_10")
    run(pd.read_parquet(OUT / "panel_t50.parquet"), "R3_threshold_50")
    tot = mp.groupby("base_id")["new_deriv"].sum().sort_values(ascending=False)
    log(f"R4 dropping top-5: {list(tot.head(5).index)}")
    run(mp[~mp["base_id"].isin(tot.head(5).index)].copy(), "R4_drop_top5")
    run(mp[mp["base_age_months"] >= 3].copy(), "R5_drop_first3mo")
    p6 = mp.copy().sort_values(["base_id", "month"])
    p6["lag_new_deriv"] = p6.groupby("base_id")["new_deriv"].shift(1).fillna(0)
    run(p6, "R6_lagDV", extra_cols=("lag_new_deriv",))
    log("Step 7a done")


if __name__ == "__main__":
    main()
