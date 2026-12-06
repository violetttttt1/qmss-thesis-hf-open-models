#!/usr/bin/env python3
"""August 2025 checks (Section 3.7, Figure E1; notes in output/notes/AUG2025_CHECK.md).

Rebuilds three tables that were first computed inline on 2026-10-22:
  aug2025_daily_counts.csv       new models per day, 2025-07-01 .. 2025-09-30
  monthly_totals_pow2_check.csv  new models per month and whether the total is a power of 2
  aug2025_file_rowgroup.csv      August 2025 rows per raw parquet file and row group

Inputs: models_full.parquet (from fu0_models_full.py) and the raw parquet shards.
Expected: July 2025 = 1,505 models (18-79 per day); 2025-08-04 = 1,477;
August 2025 = 65,536 = 2^16, the only power-of-2 month.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

DATA = Path(os.environ.get("HF_PANEL_DATA", "data/raw"))
OUT = Path(os.environ.get("HF_PANEL_OUT", "output"))
LOG = OUT / "filter_audit_log.txt"


def log(msg: str):
    with LOG.open("a") as f:
        f.write(msg + "\n")
    print(msg, flush=True)


def is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def main():
    m = pd.read_parquet(OUT / "models_full.parquet", columns=["created_dt", "month"])

    # 1. daily counts, July to September 2025
    day = m["created_dt"].dt.strftime("%Y-%m-%d")
    daily = day[(day >= "2025-07-01") & (day <= "2025-09-30")].value_counts().sort_index()
    daily.rename_axis("date").rename("n_models").to_csv(OUT / "aug2025_daily_counts.csv")
    jul = daily[daily.index.str.startswith("2025-07")]
    log(f"AUG: July 2025 = {jul.sum():,} models ({jul.min()}-{jul.max()} per day); "
        f"2025-08-04 = {daily.get('2025-08-04', 0):,}")

    # 2. monthly totals and power-of-2 check
    mon = m["month"].astype(str).value_counts().sort_index()
    tab = pd.DataFrame({"month": mon.index, "n_models": mon.values})
    tab["is_power_of_2"] = tab["n_models"].map(is_pow2)
    tab["log2"] = np.log2(tab["n_models"])
    tab.to_csv(OUT / "monthly_totals_pow2_check.csv", index=False)
    log(f"AUG: months that are an exact power of 2: "
        f"{tab.loc[tab.is_power_of_2, ['month', 'n_models']].values.tolist()}")

    # 3. where the August 2025 rows sit in the raw shards
    rows = []
    for f in sorted(DATA.rglob("*.parquet")):
        pf = pq.ParquetFile(f)
        detail = []
        for g in range(pf.num_row_groups):
            ts = pf.read_row_group(g, columns=["createdAt"]).column(0).to_pandas()
            ts = pd.to_datetime(ts, utc=True, errors="coerce")
            n_aug = int(((ts >= "2025-08-01") & (ts < "2025-09-01")).sum())
            detail.append((g, len(ts), n_aug))
        rows.append({"file": f.name, "total_rows": sum(d[1] for d in detail),
                     "aug_rows": sum(d[2] for d in detail), "row_groups": len(detail),
                     "rg_detail": str(detail)})
    rg = pd.DataFrame(rows)
    rg.to_csv(OUT / "aug2025_file_rowgroup.csv", index=False)
    log(f"AUG: Aug-2025 rows per file: {rg['aug_rows'].tolist()}")


if __name__ == "__main__":
    main()
