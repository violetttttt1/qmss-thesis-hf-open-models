#!/usr/bin/env python3
"""FU3: replace >=20 rule with >=1 derivative. Rerun M1-M3, compare with main."""
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from fu_common import OUT, log, build_panel, fit_m1_m2, fit_m3_sparse


def main():
    out = OUT / "followup_regression_table.csv"
    panel = build_panel(("finetune",), 1, label="FU3_allbases")
    panel.to_parquet(OUT / "panel_fu3_allbases.parquet", index=False)
    rows = fit_m1_m2(panel, "FU3_allbases")
    pd.DataFrame(rows).to_csv(out, mode="a", header=not out.exists(), index=False)
    log("FU3: M1/M2 written")
    rows3 = fit_m3_sparse(panel, "FU3_allbases")
    pd.DataFrame(rows3).to_csv(out, mode="a", header=False, index=False)
    log("FU3: M3 written")


if __name__ == "__main__":
    main()
