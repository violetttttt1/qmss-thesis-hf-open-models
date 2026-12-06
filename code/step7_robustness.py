#!/usr/bin/env python3
"""Step 7: Robustness.

Variants (all on base x month panel, finetune+? relations):
 R1: include quantized + adapter + merge derivatives (threshold >=20)
 R2: threshold >=10 finetune derivatives (panel_t10)
 R3: threshold >=50 finetune derivatives (panel_t50)
 R4: drop top 5 bases by total finetune derivatives (main panel)
 R5: drop first 3 months of each base (main panel, base_age_months >= 3)
 R6: add lagged new_deriv (t-1) as control (main panel)
Each variant: M1 (NB), M2 (PPML+month FE), M3 (PPML+base+month FE), clustered SEs.
M3 uses two-step (plain GLM fit + manual cov_cluster) for stability.
"""
import os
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
END_MONTH = "2026-09"
np.random.seed(SEED)


def log(msg: str):
    with LOG.open("a") as f:
        f.write(msg + "\n")
    print(msg, flush=True)


def fit_all(panel: pd.DataFrame, extra_cols=(), variant: str = "") -> list:
    """Fit M1/M2/M3 on a panel; return rows for log_cum_prev (and extra controls).

    Memory: dummies in float32 (OOM-killed at float64 on 7GB box for large panels).
    """
    y = panel["new_deriv"].to_numpy(dtype=np.float64)
    groups = panel["base_id"].astype("category").cat.codes.to_numpy()
    n, n_bases = len(panel), panel["base_id"].nunique()
    rows = []

    def add_row(model, b, se, family, converged=True):
        lo, hi = b - 1.96 * se, b + 1.96 * se
        z = b / se if se else np.nan
        rows.append({
            "variant": variant, "model": model, "family": family,
            "variable": "log_cum_prev", "coef": b,
            "se_clustered_by_base": se, "p_value": float(2 * norm.sf(abs(z))),
            "ci95_low": lo, "ci95_high": hi,
            "IRR": float(np.exp(b)), "IRR_ci95_low": float(np.exp(lo)),
            "IRR_ci95_high": float(np.exp(hi)),
            "converged": converged, "n_obs": n, "n_bases": n_bases,
            "extra_controls": ",".join(extra_cols), "note": "",
        })

    base = panel[["log_cum_prev"] + list(extra_cols)].astype(np.float32)

    # M1: NB
    X1 = sm.add_constant(base)
    m1 = sm.NegativeBinomial(y, X1).fit(disp=0, maxiter=300,
                                       cov_type="cluster", cov_kwds={"groups": groups})
    i = list(X1.columns).index("log_cum_prev")
    add_row("M1", float(m1.params["log_cum_prev"]), float(m1.bse["log_cum_prev"]),
            "NegativeBinomial", bool(m1.mle_retvals.get("converged", False)))
    del m1, X1

    # M2: PPML + month FE
    Xm = pd.get_dummies(panel["month"], prefix="m", drop_first=True, dtype=np.float32)
    X2 = sm.add_constant(pd.concat([base, Xm], axis=1))
    m2 = sm.GLM(y, X2, family=sm.families.Poisson()).fit(
        disp=0, maxiter=200, cov_type="cluster", cov_kwds={"groups": groups})
    add_row("M2", float(m2.params["log_cum_prev"]), float(m2.bse["log_cum_prev"]),
            "Poisson(PPML)")
    del m2, X2, Xm

    # M3: PPML + base FE + month FE, two-step (plain fit + manual sandwich)
    Xm = pd.get_dummies(panel["month"], prefix="m", drop_first=True, dtype=np.float32)
    Xb = pd.get_dummies(panel["base_id"], prefix="b", drop_first=True, dtype=np.float32)
    X3 = sm.add_constant(pd.concat([base, Xb, Xm], axis=1))
    del Xb, Xm
    m3 = sm.GLM(y, X3, family=sm.families.Poisson()).fit(disp=0, maxiter=200)
    cc = cov_cluster(m3, groups)
    se = float(np.sqrt(np.diag(cc))[list(X3.columns).index("log_cum_prev")])
    add_row("M3", float(m3.params["log_cum_prev"]), se, "Poisson(PPML)")
    del m3, X3, cc

    log(f"  {variant}: M1 coef={rows[-3]['coef']:.4f} | M2 coef={rows[-2]['coef']:.4f} | "
        f"M3 coef={rows[-1]['coef']:.4f}")
    return rows


def build_panel(rel_types, threshold, label) -> pd.DataFrame:
    """Rebuild base x month panel for given relation types and threshold."""
    models = pd.read_parquet(OUT / "models_lean.parquet")
    base_created = (
        models.drop_duplicates("modelId").set_index("modelId")["created_dt"].dt.to_period("M")
    )
    rel = pd.read_csv(OUT / "relations.csv")
    fin = rel[rel["relation_type"].isin(rel_types)].copy()
    m = models[["modelId", "month"]].rename(
        columns={"modelId": "derivative_id", "month": "deriv_month"})
    fin = fin.merge(m, on="derivative_id", how="left").dropna(subset=["deriv_month"])
    fin = fin.sort_values(["base_id", "deriv_month"]).reset_index(drop=True)
    totals = fin.groupby("base_id")["derivative_id"].nunique()
    keep = totals[totals >= threshold].index
    sub = fin[fin["base_id"].isin(keep)].copy()
    log(f"Step 7 [{label}]: types={rel_types}, threshold={threshold}: "
        f"{len(keep):,} bases, {len(sub):,} relation rows")
    counts = (sub.groupby(["base_id", "deriv_month"])["derivative_id"].nunique()
              .rename("new_deriv").reset_index().rename(columns={"deriv_month": "month"}))
    first_deriv = sub.groupby("base_id")["deriv_month"].min()
    end_p = pd.Period(END_MONTH, freq="M")
    panels = []
    for base in keep:
        b_created = base_created.get(base)
        missing = b_created is None or (isinstance(b_created, float) and np.isnan(b_created))
        start_p = pd.Period(first_deriv[base], freq="M") if missing else min(
            b_created, pd.Period(first_deriv[base], freq="M"))
        months = pd.period_range(start_p, end_p, freq="M").astype(str)
        p = pd.DataFrame({"month": months, "base_id": base,
                          "base_not_in_data": int(missing)})
        c = counts[(counts["base_id"] == base) & (counts["month"] >= str(start_p))]
        p = p.merge(c[["month", "new_deriv"]], on="month", how="left")
        p["new_deriv"] = p["new_deriv"].fillna(0).astype(int)
        panels.append(p)
    panel = pd.concat(panels, ignore_index=True)
    panel["month_p"] = pd.PeriodIndex(panel["month"], freq="M")
    panel = panel.sort_values(["base_id", "month_p"]).reset_index(drop=True)
    panel["cum_prev"] = panel.groupby("base_id")["new_deriv"].cumsum() - panel["new_deriv"]
    panel["log_cum_prev"] = np.log1p(panel["cum_prev"])
    panel["base_age_months"] = (panel["month_p"] -
        panel.groupby("base_id")["month_p"].transform("min")).apply(lambda x: x.n)
    panel = panel.drop(columns=["month_p"])
    panel["month"] = panel["month"].astype(str)
    return panel


def main():
    # incremental: append each variant's rows so a crash loses nothing
    out_csv = OUT / "robustness_table.csv"
    done = set()
    if out_csv.exists():
        done = set(pd.read_csv(out_csv)["variant"].unique())
        log(f"Step 7: resuming; already done: {sorted(done)}")

    def run_variant(panel, variant, extra_cols=()):
        if variant in done:
            log(f"Step 7: skipping {variant} (already in {out_csv.name})")
            return
        rows = fit_all(panel, extra_cols=extra_cols, variant=variant)
        pd.DataFrame(rows).to_csv(
            out_csv, mode="a", header=not out_csv.exists(), index=False)
        log(f"Step 7: appended {variant}")

    main_panel = pd.read_parquet(OUT / "panel_main.parquet")

    # R1: all relation types
    r1_path = OUT / "panel_r1_all_types.parquet"
    if r1_path.exists():
        p1 = pd.read_parquet(r1_path)
    else:
        p1 = build_panel(["finetune", "quantized", "adapter", "merge"], 20, "R1_all_types")
        p1.to_parquet(r1_path, index=False)
    run_variant(p1, "R1_all_types_t20")
    del p1

    # R2 / R3: thresholds 10 / 50 (already built)
    run_variant(pd.read_parquet(OUT / "panel_t10.parquet"), "R2_threshold_10")
    run_variant(pd.read_parquet(OUT / "panel_t50.parquet"), "R3_threshold_50")

    # R4: drop top 5 bases by total finetune derivatives
    tot = main_panel.groupby("base_id")["new_deriv"].sum().sort_values(ascending=False)
    top5 = list(tot.head(5).index)
    log(f"Step 7 [R4]: dropping top-5 bases: {top5}")
    run_variant(main_panel[~main_panel["base_id"].isin(top5)].copy(), "R4_drop_top5")

    # R5: drop first 3 months of each base
    p5 = main_panel[main_panel["base_age_months"] >= 3].copy()
    log(f"Step 7 [R5]: rows after dropping first 3 months per base = {len(p5):,}")
    run_variant(p5, "R5_drop_first3mo")

    # R6: lagged new_deriv control (dynamic panel; Nickell-bias caveat in README)
    p6 = main_panel.copy().sort_values(["base_id", "month"])
    p6["lag_new_deriv"] = p6.groupby("base_id")["new_deriv"].shift(1).fillna(0)
    run_variant(p6, "R6_lagDV", extra_cols=("lag_new_deriv",))

    log(f"Step 7: done; {out_csv} has {len(pd.read_csv(out_csv))} rows")


if __name__ == "__main__":
    main()
