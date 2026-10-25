#!/usr/bin/env python3
"""FU2: Bulk uploaders.

Flag (author, base) pairs with >100 finetune derivatives of the same base
within any 7-day window. Report them, then rebuild the panel excluding those
derivatives and rerun M1-M3.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from fu_common import OUT, log, build_panel, fit_m1_m2, fit_m3_twostep


def flag_bulk(df: pd.DataFrame) -> pd.DataFrame:
    """df: derivative_id, base_id, author, created_dt (finetune only).
    Returns df with bulk_pair flag."""
    df = df.sort_values(["author", "base_id", "created_dt"]).reset_index(drop=True)
    flags = np.zeros(len(df), dtype=bool)
    for (author, base), g in df.groupby(["author", "base_id"], sort=False):
        if len(g) <= 100:
            continue
        t = g["created_dt"].to_numpy()  # datetime64
        idx = g.index.to_numpy()
        # two-pointer sliding 7-day window
        j = 0
        hit = np.zeros(len(g), dtype=bool)
        for i in range(len(g)):
            while t[i] - t[j] > np.timedelta64(7, "D"):
                j += 1
            if i - j + 1 > 100:
                hit[j:i + 1] = True
        if hit.any():
            flags[idx[hit]] = True
    df["bulk"] = flags
    return df


def main():
    models = pd.read_parquet(OUT / "models_full.parquet")
    rel = pd.read_csv(OUT / "relations.csv")
    fin = rel[rel["relation_type"] == "finetune"][["derivative_id", "base_id"]].copy()
    log(f"FU2: finetune relations = {len(fin):,}")
    fin = fin.merge(models[["modelId", "author", "created_dt"]].rename(
        columns={"modelId": "derivative_id"}), on="derivative_id", how="left")
    log(f"FU2: finetune relations w/o author/dt = {int(fin['author'].isna().sum()):,}")
    fin = fin.dropna(subset=["author", "created_dt"])

    fin = flag_bulk(fin)
    bulk = fin[fin["bulk"]]
    log(f"FU2: bulk-flagged derivatives = {len(bulk):,} "
        f"({len(bulk) / len(fin):.2%} of finetune relations)")
    pairs = (bulk.groupby(["author", "base_id"]).size().rename("n_bulk")
             .sort_values(ascending=False))
    pairs.to_csv(OUT / "fu2_bulk_pairs.csv")
    log(f"FU2: flagged (author, base) pairs = {len(pairs)}")
    print("\n--- top 20 bulk pairs ---")
    print(pairs.head(20).to_string())
    aff = (bulk.groupby("base_id")["derivative_id"].nunique().rename("n_bulk_deriv")
           .sort_values(ascending=False))
    print("\n--- bases affected (top 20) ---")
    print(aff.head(20).to_string())
    aff.to_csv(OUT / "fu2_bulk_bases.csv")

    panel = build_panel(("finetune",), 20,
                        exclude_deriv=bulk["derivative_id"].unique(), label="FU2_nobulk")
    panel.to_parquet(OUT / "panel_fu2_nobulk.parquet", index=False)

    rows = fit_m1_m2(panel, "FU2_nobulk")
    rows += fit_m3_twostep(panel, "FU2_nobulk")
    out = OUT / "followup_regression_table.csv"
    pd.DataFrame(rows).to_csv(out, mode="a", header=not out.exists(), index=False)
    log(f"FU2: appended {len(rows)} rows to {out.name}")


if __name__ == "__main__":
    main()
