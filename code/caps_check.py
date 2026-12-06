#!/usr/bin/env python3
"""Checks for the capped August 2025 month (2026-10-22).

1) M1/M2/M3 dropping 2025-08 as an OUTCOME month. cum_prev / log_cum_prev are
   taken as precomputed in panel_main, so August fine-tunes stay in the past
   stock of September+ rows exactly as requested.
2) M3 on months >= 2025-09 only.
3) Was the cap random across bases? Per main base: share of all main-panel new
   fine-tunes in 2025-08 vs the average of its 2025-09 and 2025-10 shares.
   Pearson + Spearman correlations and a B/W scatter.
"""
import os, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 20261007
np.random.seed(SEED)
OUT = Path(os.environ.get("HF_PANEL_OUT", "output"))
CAP = OUT / "cap_checks"
CAP.mkdir(parents=True, exist_ok=True)
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
LOG = OUT / "filter_audit_log.txt"
sys.path.insert(0, str(Path(__file__).parent))
from fu_common import fit_m1_m2, fit_m3_twostep  # noqa: E402

plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white",
                     "text.color": "black", "axes.labelcolor": "black",
                     "xtick.color": "black", "ytick.color": "black"})

def log(msg):
    with LOG.open("a") as f:
        f.write(msg + "\n")
    print(msg, flush=True)

panel = pd.read_parquet(OUT / "panel_main.parquet")
log(f"CAP: panel rows={len(panel):,}, bases={panel['base_id'].nunique():,}")

# ---------------------------------------------------------------- task 1
p1 = panel[panel["month"] != "2025-08"].copy()
log(f"CAP task1 drop-Aug-outcome: rows={len(p1):,} (dropped {len(panel)-len(p1):,}), "
    f"bases={p1['base_id'].nunique():,}")
rows = fit_m1_m2(p1, "CAP_dropAug2025") + fit_m3_twostep(p1, "CAP_dropAug2025")
t1 = pd.DataFrame(rows)
t1.to_csv(CAP / "drop_aug2025_models.csv", index=False)
log("CAP task1:\n" + t1[["model", "coef", "se_clustered_by_base", "p_value",
                        "ci95_low", "ci95_high", "n_obs", "n_bases"]].to_string(index=False))

# ---------------------------------------------------------------- task 2
p2 = panel[panel["month"] >= "2025-09"].copy()
log(f"CAP task2 M3 months>=2025-09: rows={len(p2):,}, bases={p2['base_id'].nunique():,}, "
    f"months={p2['month'].nunique()}")
rows2 = fit_m3_twostep(p2, "CAP_fromSep2025")
t2 = pd.DataFrame(rows2)
t2.to_csv(CAP / "m3_from_sep2025.csv", index=False)
log("CAP task2:\n" + t2[["model", "coef", "se_clustered_by_base", "p_value",
                        "ci95_low", "ci95_high", "n_obs", "n_bases"]].to_string(index=False))

# ---------------------------------------------------------------- task 3
piv = (panel[panel["month"].isin(["2025-08", "2025-09", "2025-10"])]
       .pivot_table(index="base_id", columns="month", values="new_deriv",
                    aggfunc="sum", fill_value=0))
in_aug = panel.loc[panel["month"] == "2025-08", "base_id"].unique()
piv = piv[piv.index.isin(in_aug)].copy()
for m in ["2025-08", "2025-09", "2025-10"]:
    if m not in piv.columns:
        piv[m] = 0
tot = {m: float(piv[m].sum()) for m in piv.columns}
log(f"CAP task3: bases with a 2025-08 panel row = {len(piv):,}; "
    f"month totals (main panel): Aug={tot['2025-08']:,.0f}, Sep={tot['2025-09']:,.0f}, "
    f"Oct={tot['2025-10']:,.0f}")
sh = pd.DataFrame({
    "share_2025_08": piv["2025-08"] / tot["2025-08"],
    "share_2025_09": piv["2025-09"] / tot["2025-09"],
    "share_2025_10": piv["2025-10"] / tot["2025-10"],
})
sh["share_avg_sep_oct"] = (sh["share_2025_09"] + sh["share_2025_10"]) / 2
sh.to_csv(CAP / "cap_shares_by_base.csv")
r_p, p_p = stats.pearsonr(sh["share_2025_08"], sh["share_avg_sep_oct"])
r_s, p_s = stats.spearmanr(sh["share_2025_08"], sh["share_avg_sep_oct"])
active = sh[(sh["share_2025_08"] > 0) | (sh["share_avg_sep_oct"] > 0)]
r_pa, p_pa = stats.pearsonr(active["share_2025_08"], active["share_avg_sep_oct"])
corr = pd.DataFrame([
    {"sample": "all_bases_with_aug_row", "n": len(sh), "pearson_r": r_p, "pearson_p": p_p,
     "spearman_r": r_s, "spearman_p": p_s},
    {"sample": "bases_active_in_aug_or_sep_oct", "n": len(active), "pearson_r": r_pa,
     "pearson_p": p_pa, "spearman_r": np.nan, "spearman_p": np.nan},
])
corr.to_csv(CAP / "cap_share_correlations.csv", index=False)
log(f"CAP task3: Pearson r (all {len(sh)}) = {r_p:.4f} (p={p_p:.3g}); "
    f"Spearman = {r_s:.4f} (p={p_s:.3g}); active-only Pearson ({len(active)}) = {r_pa:.4f}")

plt.figure(figsize=(6.5, 6))
plt.scatter(sh["share_avg_sep_oct"] * 100, sh["share_2025_08"] * 100,
            s=10, color="black", marker="o")
lim = max(sh["share_avg_sep_oct"].max(), sh["share_2025_08"].max()) * 100 * 1.05
plt.plot([0, lim], [0, lim], color="black", lw=0.8, ls="--")
plt.xlim(0, lim); plt.ylim(0, lim)
plt.xlabel("Average share of new fine-tunes, 2025-09 and 2025-10 (%)")
plt.ylabel("Share of new fine-tunes, 2025-08 (%)")
plt.title(f"Cap randomness across bases: August share vs Sep-Oct share\n"
          f"Pearson r = {r_p:.3f} (n = {len(sh)} bases)")
plt.tight_layout()
plt.savefig(FIG / "fig_cap_aug_share_scatter.png", dpi=200)
plt.close()
log("CAP tasks 1-3 done.")
