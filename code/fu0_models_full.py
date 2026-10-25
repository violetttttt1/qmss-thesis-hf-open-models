#!/usr/bin/env python3
"""FU0 (shared): build models_full.parquet = modelId, author, created_dt, month
for the FULL snapshot (including Oct 2026; no month is dropped here).
Used by all follow-up diagnostics.
"""
import os
from pathlib import Path

import pandas as pd

DATA = Path(os.environ.get("HF_PANEL_DATA", "data/raw"))
OUT = Path(os.environ.get("HF_PANEL_OUT", "output"))
LOG = OUT / "filter_audit_log.txt"


def log(msg: str):
    with LOG.open("a") as f:
        f.write(msg + "\n")
    print(msg, flush=True)


def main():
    files = sorted(DATA.glob("train-*.parquet"))
    df = pd.concat(
        [pd.read_parquet(f, columns=["modelId", "author", "createdAt"]) for f in files],
        ignore_index=True,
    )
    log(f"FU0: loaded {len(df):,} rows (full snapshot)")
    df["created_dt"] = pd.to_datetime(df["createdAt"], utc=True, errors="coerce")
    log(f"FU0: unparseable createdAt = {int(df['created_dt'].isna().sum()):,}")
    df = df.dropna(subset=["created_dt"])
    df["month"] = df["created_dt"].dt.tz_convert(None).dt.to_period("M").astype(str)
    df[["modelId", "author", "created_dt", "month"]].to_parquet(
        OUT / "models_full.parquet", index=False)
    log(f"FU0: wrote models_full.parquet ({len(df):,} rows), "
        f"range {df['created_dt'].min()} .. {df['created_dt'].max()}")


if __name__ == "__main__":
    main()
