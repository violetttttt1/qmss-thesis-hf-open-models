#!/usr/bin/env python3
"""Thesis fill-in batch, Section 6 extensions (2026-10-22). Run if time allows.

Each extension is computed from the same snapshot/panels; every sample change is
logged with row counts. Estimators mirror the main spec (M1 NB / M2 PPML+month FE /
M3 PPML+base+month FE, SEs clustered by base) unless the outcome forces OLS.
"""
import os, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.sandwich_covariance import cov_cluster

SEED = 20261007
np.random.seed(SEED)
OUT = Path(os.environ.get("HF_PANEL_OUT", "output"))
LOG = OUT / "filter_audit_log.txt"
EXT = OUT / "extensions"
EXT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(Path(__file__).parent))
from fu_common import build_panel, fit_m1_m2, fit_m3_twostep  # noqa: E402

def log(msg):
    with LOG.open("a") as f:
        f.write(msg + "\n")
    print(msg, flush=True)

def month_dummies(panel, yvar="new_deriv"):
    tot = panel.groupby("month")[yvar].sum()
    good = tot[tot > 0].index
    dropped = sorted(set(panel["month"].unique()) - set(good))
    d = pd.get_dummies(panel["month"].where(panel["month"].isin(good), "0000-00"),
                       prefix="m", drop_first=True, dtype=np.float32
                       ).drop(columns=["m_0000-00"], errors="ignore")
    return d, dropped

def ols_cluster(panel, yvar, fe):
    """OLS of yvar on log_cum_prev (+ FE), clustered by base. Returns row dict."""
    y = panel[yvar].to_numpy(dtype=np.float64)
    groups = panel["base_id"].astype("category").cat.codes.to_numpy()
    parts = [panel[["log_cum_prev"]].astype(np.float32)]
    if fe in ("month", "both"):
        parts.append(pd.get_dummies(panel["month"], prefix="m", drop_first=True,
                                    dtype=np.float32))
    if fe in ("base", "both"):
        parts.append(pd.get_dummies(panel["base_id"], prefix="b", drop_first=True,
                                    dtype=np.float32))
    X = sm.add_constant(pd.concat(parts, axis=1))
    res = sm.OLS(y, X).fit()
    cc = cov_cluster(res, groups)
    i = list(X.columns).index("log_cum_prev")
    b = float(res.params["log_cum_prev"])
    se = float(np.sqrt(np.diag(cc))[i])
    llf = float(res.llf)
    lo, hi = b - 1.96 * se, b + 1.96 * se
    p = float(2 * stats.norm.sf(abs(b / se))) if se > 0 else np.nan
    return {"coef": b, "se_clustered": se, "ci95_low": lo, "ci95_high": hi,
            "p_value": p, "n_obs": len(panel), "n_bases": panel["base_id"].nunique(),
            "log_likelihood": llf}

panel = pd.read_parquet(OUT / "panel_main.parquet")
log(f"EXT: main panel rows={len(panel):,}, bases={panel['base_id'].nunique():,}")

# ---------------------------------------------------------- 6a growth outcome
g = panel[panel["cum_prev"] >= 1].copy()
g["growth"] = g["new_deriv"] / g["cum_prev"]
log(f"EXT growth: rows with cum_prev>=1 = {len(g):,} of {len(panel):,}; "
    f"bases={g['base_id'].nunique():,}")
rows = []
for mdl, fe in [("G1_noFE", "none"), ("G2_monthFE", "month"), ("G3_base+monthFE", "both")]:
    r = ols_cluster(g, "growth", fe)
    r.update({"extension": "growth_pct", "model": mdl,
              "outcome": "new_deriv/cum_prev", "family": "OLS"})
    rows.append(r)
    log(f"EXT growth {mdl}: coef={r['coef']:.4f} se={r['se_clustered']:.4f} p={r['p_value']:.3g}")
g[["base_id", "month", "new_deriv", "cum_prev", "growth"]].to_csv(
    EXT / "growth_panel_subset.csv", index=False)

# ---------------------------------------------------------- 6b LPM any new
p2 = panel.copy()
p2["any_new"] = (p2["new_deriv"] > 0).astype(int)
log(f"EXT LPM: share any_new=1 = {p2['any_new'].mean():.4f}; rows={len(p2):,}")
r = ols_cluster(p2, "any_new", "both")
r.update({"extension": "lpm_any", "model": "LPM_base+monthFE",
          "outcome": "1[new_deriv>0]", "family": "OLS"})
rows.append(r)
log(f"EXT LPM: coef={r['coef']:.4f} se={r['se_clustered']:.4f} p={r['p_value']:.3g}")
pd.DataFrame(rows).to_csv(EXT / "ext_growth_lpm.csv", index=False)

# ---------------------------------------------------------- 6c adapter / quantized
all_rows = []
for rtype in ["adapter", "quantized"]:
    pan = build_panel(rel_types=(rtype,), threshold=20, label=f"ext_{rtype}")
    pan.to_parquet(EXT / f"panel_{rtype}_t20.parquet", index=False)
    rs = fit_m1_m2(pan, f"EXT_{rtype}")
    if pan["base_id"].nunique() <= 1600:
        rs += fit_m3_twostep(pan, f"EXT_{rtype}")
    else:
        from fu_common import fit_m3_sparse
        rs += fit_m3_sparse(pan, f"EXT_{rtype}")
    all_rows += rs
    log(f"EXT {rtype}: bases={pan['base_id'].nunique():,}, rows={len(pan):,}")
pd.DataFrame(all_rows).to_csv(EXT / "ext_adapter_quantized.csv", index=False)

# ---------------------------------------------------------- 6d text-generation bases
raw_files = sorted(Path(os.environ.get("HF_PANEL_DATA", "data/raw")).glob("train-*.parquet"))
meta = pd.concat([pd.read_parquet(f, columns=["modelId", "author", "pipeline_tag",
                                             "downloads", "createdAt"])
                  for f in raw_files], ignore_index=True).drop_duplicates("modelId")
meta.to_parquet(OUT / "base_meta.parquet", index=False)
log(f"EXT meta: snapshot models with meta rows={len(meta):,}")
meta_idx = meta.set_index("modelId")
main_bases = sorted(panel["base_id"].unique())
in_data = [b for b in main_bases if b in meta_idx.index]
log(f"EXT textgen: main bases in snapshot={len(in_data):,} of {len(main_bases):,} "
    f"(not-in-data excluded={len(main_bases) - len(in_data):,})")
tg = [b for b in in_data if meta_idx.loc[b, "pipeline_tag"] == "text-generation"]
log(f"EXT textgen: bases with pipeline_tag=='text-generation' = {len(tg):,}")
pan_tg = panel[panel["base_id"].isin(tg)].copy()
log(f"EXT textgen: panel rows={len(pan_tg):,}, bases={pan_tg['base_id'].nunique():,}")
rs = fit_m1_m2(pan_tg, "EXT_textgen") + fit_m3_twostep(pan_tg, "EXT_textgen")
pd.DataFrame(rs).to_csv(EXT / "ext_text_generation.csv", index=False)

# ---------------------------------------------------------- 6e top-quartile downloads
dl = meta_idx.loc[in_data, "downloads"].astype(float)
q3 = float(dl.quantile(0.75))
topq = [b for b in in_data if float(meta_idx.loc[b, "downloads"]) >= q3]
log(f"EXT downloads: Q3 threshold among in-data main bases = {q3:,.0f}; "
    f"bases >= Q3 = {len(topq):,}")
pan_dl = panel[panel["base_id"].isin(topq)].copy()
log(f"EXT downloads: panel rows={len(pan_dl):,}, bases={pan_dl['base_id'].nunique():,}")
rs = fit_m1_m2(pan_dl, "EXT_topq_downloads") + fit_m3_twostep(pan_dl, "EXT_topq_downloads")
pd.DataFrame(rs).to_csv(EXT / "ext_top_quartile_downloads.csv", index=False)

log("EXT batch part 1 done (growth, LPM, adapter/quantized, textgen, downloads).")
