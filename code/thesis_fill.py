#!/usr/bin/env python3
"""Thesis fill-in batch (2026-10-22): Tables 4, 5, 9, concentration, figures, E1.

Uses the SAME panel as before: output/panel_main.parquet (932 bases, 21,917 rows).
No numbers are invented: everything is computed from panel_main / relations /
models files produced by step0-step7 + fu0. All figures are plain black & white.
Original spec note: M1/M2 as pre-registered contain NO base_age_months control.
Per the 2026-10-22 request, age-augmented M1/M2 are ALSO fit and saved separately
(table9_with_age.csv) - the original-spec Table 9 is left untouched in definition.
"""
import os, sys, platform, warnings
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import scipy
from scipy import stats
import statsmodels
import statsmodels.api as sm
from statsmodels.stats.sandwich_covariance import cov_cluster
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 20261007
np.random.seed(SEED)
OUT = Path(os.environ.get("HF_PANEL_OUT", "output"))
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
LOG = OUT / "filter_audit_log.txt"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": "black", "text.color": "black",
    "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black",
    "lines.color": "black", "savefig.facecolor": "white",
})

def log(msg):
    with LOG.open("a") as f:
        f.write(msg + "\n")
    print(msg, flush=True)

def month_dummies(panel, yvar="new_deriv"):
    """Month dummies; months whose total y == 0 get no dummy (FE unidentified).
    Returns (dummies_df, dropped_months_list). Rows are never dropped."""
    tot = panel.groupby("month")[yvar].sum()
    good = tot[tot > 0].index
    dropped = sorted(set(panel["month"].unique()) - set(good))
    d = pd.get_dummies(panel["month"].where(panel["month"].isin(good), "0000-00"),
                       prefix="m", drop_first=True, dtype=np.float32
                       ).drop(columns=["m_0000-00"], errors="ignore")
    return d, dropped

def ci_p(b, se):
    lo, hi = b - 1.96 * se, b + 1.96 * se
    p = float(2 * stats.norm.sf(abs(b / se))) if se and np.isfinite(se) else np.nan
    return lo, hi, p

def wald_eq1(b, se):
    z = (b - 1.0) / se
    chi2 = float(z ** 2)
    return chi2, float(stats.chi2.sf(chi2, 1))

# ---------------------------------------------------------------- versions
def write_versions():
    import pyarrow, matplotlib as mpl, yaml
    lines = [
        "Software and package versions (thesis fill-in batch, 2026-10-22)",
        f"OS: {platform.platform()}",
        f"Python: {sys.version.split()[0]} ({sys.executable})",
        f"pandas: {pd.__version__}",
        f"numpy: {np.__version__}",
        f"scipy: {scipy.__version__}",
        f"statsmodels: {statsmodels.__version__}",
        f"matplotlib: {mpl.__version__}",
        f"pyarrow: {pyarrow.__version__}",
        f"pyyaml: {yaml.__version__}",
        "huggingface_hub: see extensions output (live Hub check)",
        f"Random seed: {SEED}",
    ]
    (OUT / "software_versions.txt").write_text("\n".join(lines) + "\n")
    log("VERSIONS: " + "; ".join(lines[2:9]))

# ---------------------------------------------------------------- load
panel = pd.read_parquet(OUT / "panel_main.parquet")
log(f"FILL: panel_main rows={len(panel):,}, bases={panel['base_id'].nunique():,}")
assert len(panel) == 21917 and panel["base_id"].nunique() == 932

write_versions()

# ---------------------------------------------------------------- Table 4
vars4 = ["new_deriv", "cum_prev", "log_cum_prev", "base_age_months"]
t4 = pd.DataFrame({
    "variable": vars4,
    "mean": [panel[v].mean() for v in vars4],
    "sd": [panel[v].std(ddof=1) for v in vars4],
    "min": [panel[v].min() for v in vars4],
    "max": [panel[v].max() for v in vars4],
    "n": [panel[v].notna().sum() for v in vars4],
})
t4.to_csv(OUT / "table4_descriptives.csv", index=False)
log("Table 4: " + t4.to_string(index=False))

# months per base
mpb = panel.groupby("base_id").size()
mpb_row = pd.DataFrame([{
    "statistic": "months_per_base", "mean": mpb.mean(), "min": mpb.min(),
    "max": mpb.max(), "n_bases": len(mpb)}])
mpb_row.to_csv(OUT / "months_per_base.csv", index=False)
log(f"Months per base: mean={mpb.mean():.3f} min={mpb.min()} max={mpb.max()} (n_bases={len(mpb)})")

# ---------------------------------------------------------------- Table 5
vars5 = ["new_deriv", "log_cum_prev", "base_age_months"]
rows5 = []
for i, a in enumerate(vars5):
    for b in vars5[i + 1:]:
        r, p = stats.pearsonr(panel[a], panel[b])
        rows5.append({"var1": a, "var2": b, "pearson_r": r, "p_value": p,
                      "n": len(panel)})
t5 = pd.DataFrame(rows5)
t5.to_csv(OUT / "table5_correlations.csv", index=False)
log("Table 5:\n" + t5.to_string(index=False))

# ---------------------------------------------------------------- Table 9
y = panel["new_deriv"].to_numpy(dtype=np.float64)
groups = panel["base_id"].astype("category").cat.codes.to_numpy()
n, nb_ = len(panel), panel["base_id"].nunique()
full_txt = ["Full regression output - Table 9 models (main spec, finetune only, >=20)",
            "SEs clustered by base throughout. CI = coef +/- 1.96*clustered SE.", ""]

# M1: NB, log_cum_prev only (original spec)
X1 = sm.add_constant(panel[["log_cum_prev"]].astype(np.float64))
m1 = sm.NegativeBinomial(y, X1).fit(disp=0, maxiter=300, cov_type="cluster",
                                    cov_kwds={"groups": groups})
b1, se1 = float(m1.params["log_cum_prev"]), float(m1.bse["log_cum_prev"])
lo1, hi1, p1 = ci_p(b1, se1)
w1, wp1 = wald_eq1(b1, se1)
full_txt += ["=" * 70, "M1: Negative Binomial, new_deriv ~ log_cum_prev", "=" * 70,
             str(m1.summary()), ""]
log(f"FILL M1 NB: coef={b1:.4f} se={se1:.4f} llf={m1.llf:.2f} alpha={float(m1.params['alpha']):.4f} "
    f"wald_eq1 chi2={w1:.2f} p={wp1:.3g} converged={bool(m1.mle_retvals.get('converged', False))}")

# M2: PPML + month FE (original spec)
md2, dropped2 = month_dummies(panel)
X2 = sm.add_constant(pd.concat([panel[["log_cum_prev"]].astype(np.float32), md2], axis=1))
m2 = sm.GLM(y, X2, family=sm.families.Poisson()).fit(
    disp=0, maxiter=200, cov_type="cluster", cov_kwds={"groups": groups})
b2, se2 = float(m2.params["log_cum_prev"]), float(m2.bse["log_cum_prev"])
lo2, hi2, p2 = ci_p(b2, se2)
w2, wp2 = wald_eq1(b2, se2)
full_txt += ["=" * 70, "M2: Poisson PML + month FE (month FE coefficients included)",
             "=" * 70, str(m2.summary()), ""]
log(f"FILL M2 PPML+monthFE: coef={b2:.4f} se={se2:.4f} llf={m2.llf:.2f} "
    f"wald_eq1 chi2={w2:.2f} p={wp2:.3g} dropped month dummies={dropped2}")

# M3: PPML + base FE + month FE, two-step (plain fit + cluster sandwich)
md3, dropped3 = month_dummies(panel)
Xb = pd.get_dummies(panel["base_id"], prefix="b", drop_first=True, dtype=np.float32)
X3 = sm.add_constant(pd.concat([panel[["log_cum_prev"]].astype(np.float32), Xb, md3], axis=1))
del Xb
m3 = sm.GLM(y, X3, family=sm.families.Poisson()).fit(disp=0, maxiter=200)
cc3 = cov_cluster(m3, groups)
i3 = list(X3.columns).index("log_cum_prev")
b3 = float(m3.params["log_cum_prev"])
se3 = float(np.sqrt(np.diag(cc3))[i3])
lo3, hi3, p3 = ci_p(b3, se3)
full_txt += ["=" * 70, "M3: Poisson PML + base FE + month FE",
             "Two-step fit: plain GLM + cluster sandwich (cov_cluster), as in step 6/7b.",
             f"n_obs={n}, n_bases={nb_}, log-likelihood (Poisson, plain fit)={m3.llf:.4f}",
             f"log_cum_prev: coef={b3:.6f}, clustered SE={se3:.6f}, 95% CI=[{lo3:.6f}, {hi3:.6f}], p={p3:.4g}",
             f"Base FE: {nb_ - 1} dummies + constant (not printed). Month FE dummies dropped: {dropped3}.",
             "All other FE coefficients are nuisance parameters and are not printed.", ""]
log(f"FILL M3 PPML+base+monthFE: coef={b3:.4f} se={se3:.4f} llf={m3.llf:.2f} dropped={dropped3}")
del X3, m3, cc3

t9 = pd.DataFrame([
    {"model": "M1", "family": "NegativeBinomial", "coef_log_cum_prev": b1,
     "se_clustered": se1, "ci95_low": lo1, "ci95_high": hi1, "p_value": p1,
     "n_obs": n, "n_bases": nb_, "log_likelihood": float(m1.llf),
     "nb_alpha": float(m1.params["alpha"]),
     "wald_chi2_coef_eq_1": w1, "wald_p_coef_eq_1": wp1,
     "dropped_months": "", "note": "original spec: no base_age control"},
    {"model": "M2", "family": "Poisson(PPML)+monthFE", "coef_log_cum_prev": b2,
     "se_clustered": se2, "ci95_low": lo2, "ci95_high": hi2, "p_value": p2,
     "n_obs": n, "n_bases": nb_, "log_likelihood": float(m2.llf),
     "nb_alpha": np.nan,
     "wald_chi2_coef_eq_1": w2, "wald_p_coef_eq_1": wp2,
     "dropped_months": ";".join(dropped2),
     "note": "pseudo log-likelihood = Poisson log-likelihood; original spec: no base_age control"},
    {"model": "M3", "family": "Poisson(PPML)+baseFE+monthFE", "coef_log_cum_prev": b3,
     "se_clustered": se3, "ci95_low": lo3, "ci95_high": hi3, "p_value": p3,
     "n_obs": n, "n_bases": nb_, "log_likelihood": np.nan,  # filled below from full_txt run
     "nb_alpha": np.nan, "wald_chi2_coef_eq_1": np.nan, "wald_p_coef_eq_1": np.nan,
     "dropped_months": ";".join(dropped3),
     "note": "Wald test of coef=1 not requested for M3; log-likelihood in table9_full_output.txt"},
])
# recover M3 llf from the text block (it was printed above) -> recompute cheaply is
# expensive; instead parse it back from full_txt line
for line in full_txt:
    if line.startswith("n_obs=") and "log-likelihood" in line:
        t9.loc[t9["model"] == "M3", "log_likelihood"] = float(line.split("=")[-1])
t9.to_csv(OUT / "table9_main_models.csv", index=False)
(OUT / "table9_full_output.txt").write_text("\n".join(full_txt) + "\n")
log("Table 9 written: table9_main_models.csv + table9_full_output.txt")

# ---- Age-augmented M1/M2 (NEW, per 2026-10-22 request; NOT the original spec)
X1a = sm.add_constant(panel[["log_cum_prev", "base_age_months"]].astype(np.float64))
m1a = sm.NegativeBinomial(y, X1a).fit(disp=0, maxiter=300, cov_type="cluster",
                                      cov_kwds={"groups": groups})
md2b, dropped2b = month_dummies(panel)
X2a = sm.add_constant(pd.concat(
    [panel[["log_cum_prev", "base_age_months"]].astype(np.float32), md2b], axis=1))
m2a = sm.GLM(y, X2a, family=sm.families.Poisson()).fit(
    disp=0, maxiter=200, cov_type="cluster", cov_kwds={"groups": groups})
age_rows = []
for mdl, res, fam, llf in [("M1+age", m1a, "NegativeBinomial", float(m1a.llf)),
                           ("M2+age", m2a, "Poisson(PPML)+monthFE", float(m2a.llf))]:
    for v in ["log_cum_prev", "base_age_months"]:
        b, se = float(res.params[v]), float(res.bse[v])
        lo, hi, p = ci_p(b, se)
        age_rows.append({"model": mdl, "family": fam, "variable": v, "coef": b,
                         "se_clustered": se, "ci95_low": lo, "ci95_high": hi,
                         "p_value": p, "n_obs": n, "n_bases": nb_,
                         "log_likelihood": llf})
t9age = pd.DataFrame(age_rows)
t9age.to_csv(OUT / "table9_with_age.csv", index=False)
with (OUT / "table9_full_output.txt").open("a") as f:
    f.write("\n" + "=" * 70 + "\nAGE-AUGMENTED VARIANTS (added 2026-10-22 at user's request;\n"
            "NOT part of the original pre-registered spec)\n" + "=" * 70 + "\n")
    f.write("\nM1+age: Negative Binomial, new_deriv ~ log_cum_prev + base_age_months\n")
    f.write(str(m1a.summary()) + "\n\nM2+age: Poisson PML + month FE + base_age_months\n")
    f.write(str(m2a.summary()) + "\n")
log("Table 9+age:\n" + t9age.to_string(index=False))

# ---------------------------------------------------------------- Concentration
models_lean = pd.read_parquet(OUT / "models_lean.parquet")  # Oct-2026 dropped
rel = pd.read_csv(OUT / "relations.csv")
fin = rel[rel["relation_type"] == "finetune"].merge(
    models_lean[["modelId", "month"]].rename(
        columns={"modelId": "derivative_id", "month": "deriv_month"}),
    on="derivative_id", how="left")
n_fin_nodate = int(fin["deriv_month"].isna().sum())
fin = fin.dropna(subset=["deriv_month"])
log(f"FILL concentration: finetune relations with month={len(fin):,} "
    f"(dropped {n_fin_nodate:,} created in dropped Oct-2026)")
totals_all = fin.groupby("base_id")["derivative_id"].nunique().sort_values(ascending=False)
log(f"FILL concentration: all bases={len(totals_all):,}, total finetunes={int(totals_all.sum()):,}")
main_ids = set(panel["base_id"].unique())
totals_main = totals_all[totals_all.index.isin(main_ids)]
log(f"FILL concentration: main bases in totals={len(totals_main):,}, "
    f"total finetunes={int(totals_main.sum()):,}; panel sum new_deriv={int(panel['new_deriv'].sum()):,}")

def gini(x):
    x = np.sort(np.asarray(x, dtype=np.float64))
    n_ = len(x)
    cum = np.cumsum(x)
    return float((n_ + 1 - 2 * (cum.sum() / cum[-1])) / n_)

def conc(totals, label):
    tot = float(totals.sum())
    k1 = int(np.ceil(0.01 * len(totals)))
    return {"sample": label, "n_bases": len(totals), "total_finetunes": int(tot),
            "top10_share": float(totals.head(10).sum() / tot),
            "top1pct_n_bases": k1,
            "top1pct_share": float(totals.head(k1).sum() / tot),
            "gini_total_finetunes": gini(totals.values)}

conc_df = pd.DataFrame([conc(totals_main, "main_932"), conc(totals_all, "all_18371")])
conc_df.to_csv(OUT / "concentration.csv", index=False)
log("Concentration:\n" + conc_df.to_string(index=False))
totals_all.rename("total_finetunes").to_csv(OUT / "total_finetunes_per_base_all.csv")
totals_main.rename("total_finetunes").to_csv(OUT / "total_finetunes_per_base_main.csv")

# ---------------------------------------------------------------- Figures
months_full = pd.period_range("2022-03", "2026-09", freq="M").astype(str)
monthly_main = panel.groupby("month")["new_deriv"].sum().reindex(months_full, fill_value=0)
cov = pd.read_csv(OUT / "fu1_coverage_by_month.csv")  # month, share, n_models
cov = cov[cov["month"].isin(months_full)].sort_values("month")
log(f"FILL Fig1: months={len(monthly_main)}, coverage months={len(cov)}")
fig1_data = pd.DataFrame({"month": months_full,
                          "total_new_finetunes_main_panel": monthly_main.values})
fig1_data = fig1_data.merge(cov[["month", "share", "n_models"]], on="month", how="left")
fig1_data.to_csv(OUT / "fig1_data.csv", index=False)

x = pd.to_datetime(months_full)
fig, ax1 = plt.subplots(figsize=(10, 5))
ax1.bar(x, monthly_main.values, width=24, color="black")
ax1.set_ylabel("Total new fine-tunes (main panel)")
ax1.set_xlabel("Month")
ax2 = ax1.twinx()
ax2.plot(pd.to_datetime(fig1_data["month"]), fig1_data["share"], color="black",
         marker="o", ms=3, lw=1.2, ls="--")
ax2.set_ylabel("Share of new models listing a parent")
ax2.set_ylim(0, 1)
ax1.set_title("Figure 1. New fine-tunes per month and share of new models with a parent")
plt.tight_layout()
plt.savefig(FIG / "fig1_new_finetunes_and_parent_share.png", dpi=200)
plt.close()

# Fig 2: CCDF, all bases
vals = np.sort(totals_all.values)[::-1]
ccdf = np.arange(1, len(vals) + 1) / len(vals)
fig2_data = pd.DataFrame({"total_finetunes": vals, "ccdf": ccdf})
fig2_data.to_csv(OUT / "fig2_ccdf_data.csv", index=False)
plt.figure(figsize=(7, 6))
plt.loglog(vals, ccdf, color="black", lw=1.2)
plt.xlabel("Total fine-tunes per base (log scale)")
plt.ylabel("P(X >= x)  (log scale)")
plt.title("Figure 2. CCDF of total fine-tunes per base (all 18,371 bases)")
plt.grid(True, which="both", color="0.8", lw=0.5)
plt.tight_layout()
plt.savefig(FIG / "fig2_ccdf_total_finetunes.png", dpi=200)
plt.close()

# Fig 3: coefficient plot
plt.figure(figsize=(7, 4.5))
models3 = ["M1", "M2", "M3"]
coefs = [b1, b2, b3]; ses = [se1, se2, se3]
for i, (b, se) in enumerate(zip(coefs, ses)):
    lo, hi = b - 1.96 * se, b + 1.96 * se
    plt.errorbar(b, i, xerr=[[b - lo], [hi - b]], fmt="o", color="black",
                 ecolor="black", capsize=4)
plt.axvline(0, color="black", lw=0.8)
plt.axvline(1, color="black", lw=0.8, ls="--")
plt.yticks(range(3), models3)
plt.gca().invert_yaxis()
plt.xlabel("Coefficient on log_cum_prev (95% CI, SEs clustered by base)")
plt.title("Figure 3. Coefficient on log_cum_prev by model")
plt.tight_layout()
plt.savefig(FIG / "fig3_coef_plot.png", dpi=200)
plt.close()
pd.DataFrame({"model": models3, "coef": coefs, "se_clustered": ses,
              "ci95_low": [b - 1.96 * s for b, s in zip(coefs, ses)],
              "ci95_high": [b + 1.96 * s for b, s in zip(coefs, ses)]}
             ).to_csv(OUT / "fig3_data.csv", index=False)

# Fig E1: share with parent tag by month (same series as Fig 1 line, standalone)
plt.figure(figsize=(10, 4.5))
plt.plot(pd.to_datetime(fig1_data["month"]), fig1_data["share"], color="black",
         marker="o", ms=3, lw=1.2)
plt.ylim(0, 1)
plt.xlabel("Creation month")
plt.ylabel("Share of new models with a parent (any base_model info)")
plt.title("Figure E1. Share of new models with a parent tag, by month")
plt.grid(True, color="0.85", lw=0.5)
plt.tight_layout()
plt.savefig(FIG / "figE1_parent_share_by_month.png", dpi=200)
plt.close()
fig1_data[["month", "share", "n_models"]].to_csv(OUT / "figE1_data.csv", index=False)

# Fig E2: histogram of new_deriv, log-scale count axis, fixed bins
bins = [0, 1, 2, 3, 4, 5, 7, 10, 15, 20, 30, 50, 100, 200, 500, 2000]
counts_e2, edges = np.histogram(panel["new_deriv"], bins=bins)
e2 = pd.DataFrame({"bin_low": edges[:-1], "bin_high_exclusive": edges[1:],
                   "count": counts_e2})
e2.to_csv(OUT / "figE2_data.csv", index=False)
plt.figure(figsize=(9, 4.5))
plt.bar(range(len(counts_e2)), counts_e2, color="black", width=0.8)
plt.yscale("log")
plt.xticks(range(len(counts_e2)),
           [f"{int(edges[i])}-{int(edges[i+1]) - 1}" for i in range(len(counts_e2))],
           rotation=45, ha="right", fontsize=8)
plt.xlabel("new_deriv per base-month (bins)")
plt.ylabel("Number of base-months (log scale)")
plt.title("Figure E2. Histogram of new_deriv (log-scale count axis)")
plt.tight_layout()
plt.savefig(FIG / "figE2_hist_new_deriv_log.png", dpi=200)
plt.close()
log("Figures written: fig1, fig2, fig3, figE1, figE2 (+ data CSVs)")

# ---------------------------------------------------------------- Table E1
raw_files = sorted(Path(os.environ.get("HF_PANEL_DATA", "data/raw")).glob("train-*.parquet"))
meta = pd.concat([pd.read_parquet(f, columns=["modelId", "author", "createdAt"])
                  for f in raw_files], ignore_index=True).drop_duplicates("modelId")
meta["creation_month"] = pd.to_datetime(meta["createdAt"], utc=True, errors="coerce")\
    .dt.tz_convert(None).dt.to_period("M").astype(str)
meta = meta.set_index("modelId")
top20 = totals_all.head(20)
rows_e1 = []
for base, tot in top20.items():
    if base in meta.index:
        r = meta.loc[base]
        rows_e1.append({"base_id": base, "publisher": r["author"],
                        "publisher_source": "author field in snapshot",
                        "creation_month": r["creation_month"],
                        "creation_month_source": "base model's own createdAt",
                        "total_finetunes": int(tot)})
    else:
        rows_e1.append({"base_id": base, "publisher": str(base).split("/")[0],
                        "publisher_source": "org prefix of base_id (base not in snapshot)",
                        "creation_month": "",
                        "creation_month_source": "base not in snapshot",
                        "total_finetunes": int(tot)})
e1 = pd.DataFrame(rows_e1)
e1.to_csv(OUT / "tableE1_top20_bases.csv", index=False)
log("Table E1:\n" + e1.to_string(index=False))
log("FILL batch done (Tables 4/5/9, concentration, figures, E1).")
