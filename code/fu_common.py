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


def fit_m3_sparse(panel, variant):
    """M3 via sparse L-BFGS + partitioned sandwich (only SE for log_cum_prev).

    Never materializes dense FE dummies. Same Poisson-FE MLE; clustered SEs by base
    via one sparse CG solve of (X'WX)v = e_1 and the meat quadratic form.
    """
    import scipy.sparse as sp
    from scipy.optimize import minimize
    from scipy.sparse.linalg import cg
    y = panel["new_deriv"].to_numpy(dtype=np.float64)
    groups = panel["base_id"].astype("category").cat.codes.to_numpy()
    G = int(groups.max()) + 1
    n = len(panel)
    logcum = panel["log_cum_prev"].to_numpy(dtype=np.float64)
    Xb = pd.get_dummies(panel["base_id"], prefix="b", drop_first=True,
                        sparse=True).sparse.to_coo()
    Xm = month_dummies(panel)
    Xm_sp = sp.coo_matrix(Xm.to_numpy(dtype=np.float32))
    X = sp.hstack([sp.csc_matrix(np.ones((n, 1))),
                   sp.csc_matrix(logcum.reshape(-1, 1)),
                   Xb.tocsc(), Xm_sp.tocsc()], format="csr")
    p = X.shape[1]
    log(f"  {variant}: sparse L-BFGS design {n:,} x {p:,}, nnz={X.nnz:,}")
    Xt = X.T.tocsr()

    def nll(b):
        eta = np.clip(X @ b, -30, 30)
        return float(np.sum(np.exp(eta) - y * eta))

    def grad(b):
        eta = np.clip(X @ b, -30, 30)
        return np.asarray(Xt @ (np.exp(eta) - y)).ravel()

    b0 = np.zeros(p)
    res = minimize(nll, b0, jac=grad, method="L-BFGS-B",
                   options={"maxiter": 300, "ftol": 1e-9, "gtol": 1e-6})
    b = res.x
    log(f"  sparse L-BFGS: success={res.success} nit={res.nit}")
    mu = np.exp(np.clip(X @ b, -30, 30))
    # A v = e1, A = X' diag(mu) X (sparse SPD)
    A = (Xt @ sp.diags(mu) @ X).tocsc()
    e1 = np.zeros(p)
    e1[1] = 1.0
    v, info = cg(A, e1, maxiter=2000, rtol=1e-8)
    if info != 0:
        log(f"  WARNING: cg info={info}")
    # V11 = (G/(G-1)) * sum_g ((X_g v)'(y_g - mu_g))^2
    Xv = np.asarray(X @ v).ravel()
    resid = y - mu
    tsum = 0.0
    for g in range(G):
        idx = groups == g
        tsum += float(np.dot(Xv[idx], resid[idx])) ** 2
    V11 = G / (G - 1) * tsum
    se = float(np.sqrt(V11))
    log(f"  {variant}: M3(sparse)={float(b[1]):.4f} se={se:.4f}")
    return [_row(variant, "M3", float(b[1]), se, "Poisson(PPML)", n, G, True, "",
                 "M3 via sparse L-BFGS + partitioned sandwich; same Poisson-FE MLE.")]
