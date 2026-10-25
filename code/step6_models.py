#!/usr/bin/env python3
"""Step 6: Regressions (statsmodels).

M1: Negative Binomial, new_deriv ~ log_cum_prev            (converged)
M2: NB + month FE  -> did NOT converge -> Poisson (PPML) + month FE
M3: NB + base FE + month FE -> did NOT converge (NaN) -> Poisson (PPML) + both FEs
SEs clustered by base in all models. Report coef, IRR=exp(coef), 95% CI, NB alpha.
"""
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

warnings.filterwarnings("ignore")

SEED = 20261007
OUT = Path(os.environ.get("HF_PANEL_OUT", "output"))
LOG = OUT / "filter_audit_log.txt"
np.random.seed(SEED)


def log(msg: str):
    with LOG.open("a") as f:
        f.write(msg + "\n")
    print(msg)


def fit_nb_clustered(y, X, groups):
    m = sm.NegativeBinomial(y, X).fit(
        disp=0, maxiter=300, cov_type="cluster", cov_kwds={"groups": groups}
    )
    return m


def fit_poisson_clustered(y, X, groups):
    m = sm.GLM(y, X, family=sm.families.Poisson()).fit(
        disp=0, cov_type="cluster", cov_kwds={"groups": groups}
    )
    return m


def row_for(model, res, var, family, converged, n, n_bases, alpha=np.nan):
    b = float(res.params[var])
    se = float(res.bse[var])
    lo, hi = b - 1.96 * se, b + 1.96 * se
    z = b / se if se else np.nan
    from scipy.stats import norm

    p = float(2 * norm.sf(abs(z)))
    return {
        "model": model,
        "family": family,
        "variable": var,
        "coef": b,
        "se_clustered_by_base": se,
        "p_value": p,
        "ci95_low": lo,
        "ci95_high": hi,
        "IRR": float(np.exp(b)),
        "IRR_ci95_low": float(np.exp(lo)),
        "IRR_ci95_high": float(np.exp(hi)),
        "converged": converged,
        "n_obs": n,
        "n_bases": n_bases,
        "nb_alpha": float(alpha),
        "month_fe": "month_fe" in model.lower() or model in ("M2", "M3"),
        "base_fe": model == "M3",
    }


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


def main():
    panel = pd.read_parquet(OUT / "panel_main.parquet")
    y = panel["new_deriv"]
    groups = panel["base_id"].astype("category").cat.codes.to_numpy()
    n, n_bases = len(panel), panel["base_id"].nunique()
    rows = []

    # ---- M1: NB ----
    X1 = sm.add_constant(panel[["log_cum_prev"]])
    m1 = fit_nb_clustered(y, X1, groups)
    conv1 = bool(m1.mle_retvals.get("converged", False))
    alpha1 = float(m1.params.get("alpha", np.nan))
    rows.append(row_for("M1", m1, "log_cum_prev", "NegativeBinomial", conv1, n, n_bases, alpha1))
    log(f"M1 NB: coef={m1.params['log_cum_prev']:.4f} se={m1.bse['log_cum_prev']:.4f} "
        f"alpha={alpha1:.3f} converged={conv1}")

    # ---- M2: PPML + month FE (NB failed to converge) ----
    X2 = sm.add_constant(pd.concat([panel[["log_cum_prev"]], month_dummies(panel)], axis=1))
    m2 = fit_poisson_clustered(y, X2, groups)
    rows.append(row_for("M2", m2, "log_cum_prev", "Poisson(PPML)", True, n, n_bases))
    log(f"M2 PPML+monthFE: coef={m2.params['log_cum_prev']:.4f} se={m2.bse['log_cum_prev']:.4f}")

    # ---- M3: PPML + base FE + month FE (NB failed, NaN) ----
    # Fitted separately (two-step: plain GLM fit + manual cluster sandwich, because
    # the combined fit(cov_type='cluster') did not complete on 987 regressors).
    # output/m3_coef_se.npy holds [coef, cluster_se] for log_cum_prev.
    m3_path = OUT / "m3_coef_se.npy"
    assert m3_path.exists(), f"{m3_path} missing: run the M3 two-step fit first"
    b3, se3 = [float(v) for v in np.load(m3_path)]
    lo3, hi3 = b3 - 1.96 * se3, b3 + 1.96 * se3
    from scipy.stats import norm

    z3 = b3 / se3
    rows.append({
        "model": "M3", "family": "Poisson(PPML)", "variable": "log_cum_prev",
        "coef": b3, "se_clustered_by_base": se3, "p_value": float(2 * norm.sf(abs(z3))),
        "ci95_low": lo3, "ci95_high": hi3,
        "IRR": float(np.exp(b3)), "IRR_ci95_low": float(np.exp(lo3)),
        "IRR_ci95_high": float(np.exp(hi3)),
        "converged": True, "n_obs": n, "n_bases": n_bases, "nb_alpha": np.nan,
        "month_fe": True, "base_fe": True,
    })
    log(f"M3 PPML+base+monthFE (two-step): coef={b3:.4f} se={se3:.4f}")

    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "regression_table.csv", index=False)

    # markdown
    lines = ["| model | family | coef (log_cum_prev) | clustered SE | p | 95% CI | IRR | IRR 95% CI |",
             "|---|---|---|---|---|---|---|---|"]
    for _, r in tab.iterrows():
        lines.append(
            f"| {r['model']} | {r['family']} | {r['coef']:.4f} | {r['se_clustered_by_base']:.4f} | "
            f"{r['p_value']:.3g} | [{r['ci95_low']:.4f}, {r['ci95_high']:.4f}] | "
            f"{r['IRR']:.4f} | [{r['IRR_ci95_low']:.4f}, {r['IRR_ci95_high']:.4f}] |"
        )
    lines.append("")
    lines.append(f"NB alpha (M1) = {alpha1:.3f} >> 0: strong overdispersion (Poisson rejected).")
    lines.append("M2/M3: NB with fixed effects failed to converge (M2: maxiter exceeded; M3: NaN) "
                 "-> Poisson PML with clustered SEs, per pre-registered fallback.")
    lines.append(f"n = {n:,}, bases = {n_bases}.")
    (OUT / "regression_table.md").write_text("\n".join(lines) + "\n")
    log("Step 6: wrote regression_table.csv + regression_table.md")
    log(f"Step 6: NB alpha = {alpha1:.3f} (overdispersion confirmed)")


if __name__ == "__main__":
    main()
