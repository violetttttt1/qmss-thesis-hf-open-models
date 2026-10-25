#!/usr/bin/env python3
"""Cap sizing via the live Hub (2026-10-22).

For the SAME 30 bases sampled in the live Hub check (seed 20261007, from
output/extensions/ext_live_hub_check30.csv): count live fine-tunes whose
createdAt falls in 2025-08 and in 2025-09, and compare with the snapshot
counts for those two months (finetune relations, derivative createdAt month).
If the live/snapshot ratio is much larger for August than for September,
August is undercounted more — evidence about the size of the cap.
NO_PROXY is cleared in-process for the known httpx/no_proxy bug (see ext2).
"""
import os, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
os.environ["NO_PROXY"] = ""
os.environ["no_proxy"] = ""

import numpy as np
import pandas as pd

OUT = Path(os.environ.get("HF_PANEL_OUT", "output"))
CAP = OUT / "cap_checks"
CAP.mkdir(parents=True, exist_ok=True)
LOG = OUT / "filter_audit_log.txt"

def log(msg):
    with LOG.open("a") as f:
        f.write(msg + "\n")
    print(msg, flush=True)

sample = pd.read_csv(OUT / "extensions" / "ext_live_hub_check30.csv")["base_id"].tolist()
log(f"CAP hub: {len(sample)} sampled bases (same sample as live check)")

# snapshot counts by month for these bases
models = pd.read_parquet(OUT / "models_full.parquet")[["modelId", "month"]]
rel = pd.read_csv(OUT / "relations.csv")
fin = rel[(rel["relation_type"] == "finetune") & (rel["base_id"].isin(sample))].merge(
    models.rename(columns={"modelId": "derivative_id"}), on="derivative_id", how="left")
snap = (fin[fin["month"].isin(["2025-08", "2025-09"])]
        .groupby(["base_id", "month"]).size().unstack(fill_value=0))
log(f"CAP hub: snapshot rows for sample/months = {int(snap.values.sum())}")

from huggingface_hub import HfApi
api = HfApi()
rows = []
for base in sample:
    live = {"2025-08": 0, "2025-09": 0}
    n_all = 0
    for m in api.list_models(filter=f"base_model:finetune:{base}"):
        n_all += 1
        ca = getattr(m, "created_at", None)
        if ca is not None:
            k = str(ca)[:7]
            if k in live:
                live[k] += 1
    s_aug = int(snap.loc[base, "2025-08"]) if base in snap.index else 0
    s_sep = int(snap.loc[base, "2025-09"]) if base in snap.index else 0
    rows.append({"base_id": base, "snapshot_2025_08": s_aug, "live_2025_08": live["2025-08"],
                 "snapshot_2025_09": s_sep, "live_2025_09": live["2025-09"],
                 "live_total_finetunes": n_all})
    log(f"CAP hub: {base}: snap Aug={s_aug} live Aug={live['2025-08']} | "
        f"snap Sep={s_sep} live Sep={live['2025-09']}")
df = pd.DataFrame(rows)
df.to_csv(CAP / "hub_cap_sizing_30.csv", index=False)

sa, la = df["snapshot_2025_08"].sum(), df["live_2025_08"].sum()
ss, ls = df["snapshot_2025_09"].sum(), df["live_2025_09"].sum()
summary = pd.DataFrame([{
    "month": "2025-08", "snapshot_total_30bases": int(sa), "live_total_30bases": int(la),
    "live_over_snapshot": float(la / sa) if sa else np.nan},
    {"month": "2025-09", "snapshot_total_30bases": int(ss), "live_total_30bases": int(ls),
     "live_over_snapshot": float(ls / ss) if ss else np.nan}])
summary.to_csv(CAP / "hub_cap_sizing_summary.csv", index=False)
r_aug = float(la / sa) if sa else np.nan
r_sep = float(ls / ss) if ss else np.nan
log(f"CAP hub totals: Aug snap={sa} live={la} ratio={r_aug:.3f}; "
    f"Sep snap={ss} live={ls} ratio={r_sep:.3f}; "
    f"ratio of ratios (Aug/Sep) = {r_aug / r_sep:.3f}")
log("CAP hub done.")
