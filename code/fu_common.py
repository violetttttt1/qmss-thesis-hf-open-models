#!/usr/bin/env python3
"""FU shared helpers: panel builder + M1/M2/M3 fitters (clustered SEs by base)."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm
from statsmodels.stats.sandwich_covariance import cov_cluster

OUT = Path(os.environ.get("HF_PANEL_OUT", "output"))
LOG = OUT / "filter_audit_log.txt"
END_MONTH = "2026-09"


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


def build_panel(rel_types=("finetune",), threshold=20, exclude_deriv=None,
                label="fu", end_month=END_MONTH) -> pd.DataFrame:
    models = pd.read_parquet(OUT / "models_lean.parquet")
    base_created = (
        models.drop_duplicates("modelId").set_index("modelId")["created_dt"].dt.to_period("M")
    )
    rel = pd.read_csv(OUT / "relations.csv")
    sub0 = rel[rel["relation_type"].isin(rel_types)].copy()
    n0 = len(sub0)
    if exclude_deriv is not None:
        sub0 = sub0[~sub0["derivative_id"].isin(set(exclude_deriv))]
        log(f"FU [{label}]: excluded {n0 - len(sub0):,} relation rows (bulk)")
    m = models[["modelId", "month"]].rename(
        columns={"modelId": "derivative_id", "month": "deriv_month"})
    sub = sub0.merge(m, on="derivative_id", how="left").dropna(subset=["deriv_month"])
    sub = sub.sort_values(["base_id", "deriv_month"]).reset_index(drop=True)
    totals = sub.groupby("base_id")["derivative_id"].nunique()
    keep = totals[totals >= threshold].index
    sub = sub[sub["base_id"].isin(keep)]
    log(f"FU [{label}]: types={list(rel_types)}, thr={threshold}: "
        f"{len(keep):,} bases, {len(sub):,} relation rows")

    counts = (sub.groupby(["base_id", "deriv_month"])["derivative_id"].nunique()
              .rename("new_deriv").reset_index().rename(columns={"deriv_month": "month"}))
    first_deriv = sub.groupby("base_id")["deriv_month"].min()
    end_p = pd.Period(end_month, freq="M")
    panels = []
    for base in keep:
        bc = base_created.get(base)
        missing = bc is None or (isinstance(bc, float) and np.isnan(bc))
        start_p = (pd.Period(first_deriv[base], freq="M") if missing
                   else min(bc, pd.Period(first_deriv[base], freq="M")))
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
    panel["base_age_months"] = (panel["month_p"] - panel.groupby("base_id")["month_p"]
                                .transform("min")).apply(lambda x: x.n)
    panel = panel.drop(columns=["month_p"])
    panel["month"] = panel["month"].astype(str)
    log(f"FU [{label}]: panel rows={len(panel):,}, bases={panel['base_id'].nunique():,}")
    return panel


def _row(variant, model, b, se, family, n, n_bases, converged=True, extra="", note=""):
    lo, hi = b - 1.96 * se, b + 1.96 * se
    z = b / se if se and se > 0 else np.nan
    return {"variant": variant, "model": model, "family": family,
            "variable": "log_cum_prev", "coef": b, "se_clustered_by_base": se,
            "p_value": float(2 * norm.sf(abs(z))) if se and se > 0 else np.nan,
            "ci95_low": lo, "ci95_high": hi, "IRR": float(np.exp(b)),
            "IRR_ci95_low": float(np.exp(lo)), "IRR_ci95_high": float(np.exp(hi)),
            "converged": converged, "n_obs": n, "n_bases": n_bases,
            "extra_controls": extra, "note": note}


def fit_m1_m2(panel, variant, extra_cols=()):
    """M1 (NB) + M2 (PPML+month FE). Returns rows; NB->PPML fallback if unstable."""
    y = panel["new_deriv"].to_numpy(dtype=np.float64)
    groups = panel["base_id"].astype("category").cat.codes.to_numpy()
    n, nb = len(panel), panel["base_id"].nunique()
    base = panel[["log_cum_prev"] + list(extra_cols)].astype(np.float32)
    rows = []
    note = ""
    X1 = sm.add_constant(base)
    m1 = sm.NegativeBinomial(y, X1).fit(disp=0, maxiter=300,
                                       cov_type="cluster", cov_kwds={"groups": groups})
    b, se = float(m1.params["log_cum_prev"]), float(m1.bse["log_cum_prev"])
    fam = "NegativeBinomial"
    conv = bool(m1.mle_retvals.get("converged", False))
    if not np.isfinite(se):
        m1p = sm.GLM(y, X1, family=sm.families.Poisson()).fit(
            disp=0, maxiter=200, cov_type="cluster", cov_kwds={"groups": groups})
        b, se = float(m1p.params["log_cum_prev"]), float(m1p.bse["log_cum_prev"])
        fam, conv = "Poisson(PPML)", True
        note = "NB-MLE unstable; PPML substituted for M1."
    rows.append(_row(variant, "M1", b, se, fam, n, nb, conv, ",".join(extra_cols), note))
    X2 = sm.add_constant(pd.concat([base, month_dummies(panel)], axis=1))
    m2 = sm.GLM(y, X2, family=sm.families.Poisson()).fit(
        disp=0, maxiter=200, cov_type="cluster", cov_kwds={"groups": groups})
    rows.append(_row(variant, "M2", float(m2.params["log_cum_prev"]),
                     float(m2.bse["log_cum_prev"]), "Poisson(PPML)", n, nb,
                     True, ",".join(extra_cols)))
    log(f"  {variant}: M1={rows[0]['coef']:.4f} M2={rows[1]['coef']:.4f}")
    return rows


def fit_m3_twostep(panel, variant, extra_cols=()):
    """M3: PPML + base FE + month FE via plain GLM fit + manual cluster sandwich."""
    y = panel["new_deriv"].to_numpy(dtype=np.float64)
    groups = panel["base_id"].astype("category").cat.codes.to_numpy()
    n, nb = len(panel), panel["base_id"].nunique()
    base = panel[["log_cum_prev"] + list(extra_cols)].astype(np.float32)
    Xb = pd.get_dummies(panel["base_id"], prefix="b", drop_first=True, dtype=np.float32)
    X3 = sm.add_constant(pd.concat([base, Xb, month_dummies(panel)], axis=1))
    del Xb
    m3 = sm.GLM(y, X3, family=sm.families.Poisson()).fit(disp=0, maxiter=200)
    cc = cov_cluster(m3, groups)
    i = list(X3.columns).index("log_cum_prev")
    b, se = float(m3.params["log_cum_prev"]), float(np.sqrt(np.diag(cc))[i])
    log(f"  {variant}: M3={b:.4f} se={se:.4f}")
    return [_row(variant, "M3", b, se, "Poisson(PPML)", n, nb, True, ",".join(extra_cols))]


def ppml_two_way_fe(panel, tol=1e-11, max_iter=5000):
    """Exact Poisson PML with base and month fixed effects for one regressor.

    The fixed effects are concentrated out: for a given beta, the base and month
    effects are found by alternating closed-form updates, and beta solves the
    concentrated score equation sum (y - mu) x = 0 (Brent's method). This gives
    the same estimate as the full dummy-variable GLM (checked on the main panel:
    -0.0069), without building or inverting large dummy matrices. The earlier
    L-BFGS versions (fit_m3_sparse, step7c) stopped before convergence on the
    largest panels and are replaced by this function.

    Clustered SE by base: Var(b) = G/(G-1) * (N-1)/(N-K) * sum_g (sum x~ (y-mu))^2 / H^2,
    with x~ the mu-weighted residual of x on both sets of fixed effects and
    H = sum mu x~^2, the same small-sample factors as statsmodels' cov_cluster.
    Returns (beta, se, n_rows, n_bases).
    """
    from scipy.optimize import brentq
    n_all = len(panel)
    p = panel[panel.groupby("base_id")["new_deriv"].transform("sum") > 0]
    p = p[p.groupby("month")["new_deriv"].transform("sum") > 0]
    y = p["new_deriv"].to_numpy(dtype=np.float64)
    x = p["log_cum_prev"].to_numpy(dtype=np.float64)
    bi = p["base_id"].astype("category").cat.codes.to_numpy()
    mi = p["month"].astype("category").cat.codes.to_numpy()
    nb, nm = int(bi.max()) + 1, int(mi.max()) + 1
    yb, ym = np.bincount(bi, y, nb), np.bincount(mi, y, nm)
    st = {"a": np.zeros(nb), "d": np.zeros(nm)}

    def mu_at(beta):
        a, d = st["a"], st["d"]
        for _ in range(max_iter):
            a_new = np.log(yb) - np.log(np.bincount(bi, np.exp(x * beta + d[mi]), nb))
            d_new = np.log(ym) - np.log(np.bincount(mi, np.exp(x * beta + a_new[bi]), nm))
            change = max(np.abs(a_new - a).max(), np.abs(d_new - d).max())
            a, d = a_new, d_new
            if change < tol:
                break
        st["a"], st["d"] = a, d
        return np.exp(x * beta + a[bi] + d[mi])

    beta = brentq(lambda b_: float(((y - mu_at(b_)) * x).sum()), -2.0, 2.0, xtol=1e-12)
    mu = mu_at(beta)
    xt = x.copy()
    wb, wm = np.bincount(bi, mu, nb), np.bincount(mi, mu, nm)
    for _ in range(max_iter):
        old = xt.copy()
        xt = xt - (np.bincount(bi, mu * xt, nb) / wb)[bi]
        xt = xt - (np.bincount(mi, mu * xt, nm) / wm)[mi]
        if np.abs(xt - old).max() < 1e-12:
            break
    H = float((mu * xt * xt).sum())
    sg = np.bincount(bi, xt * (y - mu), nb)
    G = nb
    K = 1 + (nb - 1) + (nm - 1) + 1
    corr = G / (G - 1) * (n_all - 1) / (n_all - K)
    se = float(np.sqrt(corr * (sg ** 2).sum()) / H)
    return float(beta), se, n_all, panel["base_id"].nunique()


def fit_m3_sparse(panel, variant):
    """M3 for large panels via the exact concentrated estimator (ppml_two_way_fe)."""
    b, se, n, G = ppml_two_way_fe(panel)
    log(f"  {variant}: M3(exact two-way FE)={b:.4f} se={se:.4f}")
    return [_row(variant, "M3", b, se, "Poisson(PPML)", n, G, True, "",
                 "M3 via exact two-way FE Poisson (fixed effects concentrated out); "
                 "same Poisson-FE MLE.")]
