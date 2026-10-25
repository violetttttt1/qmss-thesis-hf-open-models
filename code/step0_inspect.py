#!/usr/bin/env python3
"""Step 0: Load and inspect librarian-bots/model_cards_with_metadata parquet.

Reads all parquet shards (skips the heavy `card` column at first), then prints:
columns, dtypes, row count, missing share per column, 5 sample rows.
Also writes a JSON summary + log row counts to the audit log.
"""
import json
import os
from pathlib import Path

import pandas as pd

SEED = 20261007
DATA = Path(os.environ.get("HF_PANEL_DATA", "data/raw"))
OUT = Path(os.environ.get("HF_PANEL_OUT", "output"))
LOG = OUT / "filter_audit_log.txt"


def log(msg: str):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as f:
        f.write(msg + "\n")
    print(msg)


def main():
    files = sorted(DATA.glob("train-*.parquet"))
    assert len(files) == 5, f"expected 5 parquet files, found {len(files)}: {files}"
    log(f"Step 0: parquet files found = {len(files)}")
    for f in files:
        log(f"  {f.name}  {f.stat().st_size:,} bytes")

    # Inspect schema of the first shard (card included) just for the record
    schema0 = pd.read_parquet(files[0]).dtypes
    log(f"Step 0: full schema has {len(schema0)} columns (incl. 'card')")

    cols = [c for c in schema0.index if c != "card"]
    df = pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)
    n = len(df)
    log(f"Step 0: loaded rows (card column skipped) = {n:,}")

    print("\n--- columns ---")
    print(list(df.columns))
    print("\n--- dtypes ---")
    print(df.dtypes)

    miss = df.isna().mean().sort_values(ascending=False)
    print("\n--- missing share per column ---")
    with pd.option_context("display.max_rows", 50):
        print(miss.to_string())

    print("\n--- 5 sample rows (id-like fields only) ---")
    sample_cols = [c for c in ["id", "createdAt", "lastModified", "downloads", "likes", "tags"] if c in df.columns]
    print(df[sample_cols].head(5).to_string())

    summary = {
        "n_rows": n,
        "columns": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing_share": {c: float(v) for c, v in miss.items()},
        "skipped_column": "card",
        "sample_ids": df["id"].head(5).tolist() if "id" in df.columns else [],
        "seed": SEED,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "step0_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    log(f"Step 0: wrote step0_summary.json; rows = {n:,}")


if __name__ == "__main__":
    main()
