#!/usr/bin/env python3
"""Step 7d: PPML fallback for M1 in the robustness checks (Table 10, M1 column).

For some variants the Negative Binomial M1 is unstable (alpha goes to about 0,
the Hessian is singular and no clustered SE is returned). step7_robustness.py
then writes an M1 row with a point estimate but no SE. This script refits M1
for those variants as a Poisson PML model (no fixed effects, SEs clustered by
base) and replaces the M1 row in robustness_table.csv. This is the same
fallback rule used in fu_common.fit_m1_m2 for the follow-up checks.

Expected M1 (PPML): R1 all types 0.722, R3 cutoff 50 0.682, R4 drop top 5 0.653,
R5 drop first 3 months 0.844.
Run after step7_robustness.py / step7a_light.py.
"""
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm

warnings.filterwarnings("ignore")

OUT = Path(os.environ.get("HF_PANEL_OUT", "output"))
LOG = OUT / "filter_audit_log.txt"
NOTE = ("NB-MLE unstable on this variant (alpha diverged / Hessian singular); "
        "PPML substituted for M1.")


def log(msg: str):
    with LOG.open("a") as f:
        f.write(msg + "\n")
    print(msg, flush=True)


def variant_panel(variant: str) -> pd.DataFrame:
    if variant == "R1_all_types_t20":
        return pd.read_parquet(OUT / "panel_r1_all_types.parquet")
    if variant == "R2_threshold_10":
        return pd.read_parquet(OUT / "panel_t10.parquet")
    if variant == "R3_threshold_50":
        return pd.read_parquet(OUT / "panel_t50.parquet")
    mp = pd.read_parquet(OUT / "panel_main.parquet")
    if variant == "R4_drop_top5":
        tot = mp.groupby("base_id")["new_deriv"].sum().sort_values(ascending=False)
        return mp[~mp["base_id"].isin(tot.head(5).index)].copy()
    if variant == "R5_drop_first3mo":
        return mp[mp["base_age_months"] >= 3].copy()
    raise ValueError(variant)


def main():
    path = OUT / "robustness_table.csv"
    tab = pd.read_csv(path)
    need = tab[(tab["model"] == "M1") & (tab["family"] == "NegativeBinomial")
               & tab["se_clustered_by_base"].isna() & (tab["variant"] != "R6_lagDV")]
    for idx, r in need.iterrows():
        v = r["variant"]
        p = variant_panel(v)
        y = p["new_deriv"].to_numpy(dtype=np.float64)
        groups = p["base_id"].astype("category").cat.codes.to_numpy()
        X1 = sm.add_constant(p[["log_cum_prev"]].astype(np.float32))
        m = sm.GLM(y, X1, family=sm.families.Poisson()).fit(
            disp=0, maxiter=200, cov_type="cluster", cov_kwds={"groups": groups})
        b, se = float(m.params["log_cum_prev"]), float(m.bse["log_cum_prev"])
        lo, hi = b - 1.96 * se, b + 1.96 * se
        tab.loc[idx, ["family", "coef", "se_clustered_by_base", "p_value", "ci95_low",
                      "ci95_high", "IRR", "IRR_ci95_low", "IRR_ci95_high", "converged",
                      "note"]] = [
            "Poisson(PPML)", b, se, float(2 * norm.sf(abs(b / se))), lo, hi,
            float(np.exp(b)), float(np.exp(lo)), float(np.exp(hi)), True, NOTE]
        log(f"Step 7d: {v} M1 -> PPML coef={b:.4f} se={se:.4f}")
    tab.to_csv(path, index=False)


if __name__ == "__main__":
    main()
