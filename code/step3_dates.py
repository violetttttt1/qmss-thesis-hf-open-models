#!/usr/bin/env python3
"""Step 3: Parse createdAt to UTC datetime, month variable.

- Report date range and number of models created per month.
- Drop the current incomplete month (max month in the snapshot).
"""
import os
from pathlib import Path

import pandas as pd

OUT = Path(os.environ.get("HF_PANEL_OUT", "output"))
LOG = OUT / "filter_audit_log.txt"


def log(msg: str):
    with LOG.open("a") as f:
        f.write(msg + "\n")
    print(msg)


def main():
    models = pd.read_parquet(OUT / "models_lean.parquet")
    n0 = len(models)
    log(f"Step 3: starting rows = {n0:,}")

    dt = pd.to_datetime(models["createdAt"], utc=True, errors="coerce")
    n_bad = int(dt.isna().sum())
    log(f"Step 3: createdAt unparseable = {n_bad:,}")
    models = models.assign(created_dt=dt).dropna(subset=["created_dt"])
    log(f"Step 3: after dropping unparseable = {len(models):,}")

    models["month"] = models["created_dt"].dt.to_period("M").astype(str)

    mn, mx = models["created_dt"].min(), models["created_dt"].max()
    log(f"Step 3: createdAt range (UTC) = {mn} .. {mx}")
    per_month = models["month"].value_counts().sort_index()
    per_month.to_csv(OUT / "models_per_month.csv", header=["n_models"])
    log(f"Step 3: months spanned = {per_month.shape[0]}")

    cur_month = str(models["created_dt"].max().to_period("M"))
    n_drop = int((models["month"] == cur_month).sum())
    models = models[models["month"] != cur_month]
    log(f"Step 3: dropped incomplete current month {cur_month}: {n_drop:,} rows")
    log(f"Step 3: rows after dropping current month = {len(models):,}")

    models.to_parquet(OUT / "models_lean.parquet", index=False)
    log("Step 3: wrote models_lean.parquet (with created_dt, month) + models_per_month.csv")


if __name__ == "__main__":
    main()
