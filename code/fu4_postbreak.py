#!/usr/bin/env python3
"""FU4: M3 on post-break months only (>= 2025-07).

- Report # months, # bases, # observations in the estimation sample.
- Report remaining within-base variation in log_cum_prev.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from fu_common import OUT, log, fit_m3_twostep

BREAK = "2025-07"


def main():
    panel = pd.read_parquet(OUT / "panel_main.parquet")
    sub = panel[panel["month"] >= BREAK].copy()
    log(f"FU4: post-break estimation sample: months={sub['month'].nunique()} "
        f"({sub['month'].min()}..{sub['month'].max()}), "
        f"bases={sub['base_id'].nunique():,}, obs={len(sub):,}")
    # within-base variation in log_cum_prev (on the estimation sample)
    wsd = sub.groupby("base_id")["log_cum_prev"].std(ddof=1)
    log(f"FU4: within-base SD of log_cum_prev: mean={wsd.mean():.4f}, "
        f"median={wsd.median():.4f}, share of bases with SD==0: {(wsd == 0).mean():.2%}")
    log(f"FU4: overall SD of log_cum_prev (post-break sample) = {sub['log_cum_prev'].std():.4f}")
    sub.to_parquet(OUT / "panel_fu4_postbreak.parquet", index=False)

    rows = fit_m3_twostep(sub, "FU4_postbreak")
    out = OUT / "followup_regression_table.csv"
    pd.DataFrame(rows).to_csv(out, mode="a", header=not out.exists(), index=False)
    log(f"FU4: appended {len(rows)} rows to {out.name}")


if __name__ == "__main__":
    main()
