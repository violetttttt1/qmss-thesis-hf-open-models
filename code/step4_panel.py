#!/usr/bin/env python3
"""Step 4: Build base x month panel (finetune relations only, direct only).

- Panel unit: base model x month, months with zero new derivatives included.
- Panel starts at the base's own createdAt month if the base is in the data;
  otherwise at its first finetune-derivative month (flag `base_not_in_data`=1).
- Variables: new_deriv (# new finetune derivatives in month t),
  cum_prev (cumulative through t-1), log_cum_prev=log1p(cum_prev),
  base_age_months, base_id, month (+ month_idx, flags).
- Keep bases with >= 20 total finetune derivatives (main); also save 10 and 50.
- Direct relations only: one-hop tags/card rows as-is (no transitive expansion).
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(os.environ.get("HF_PANEL_OUT", "output"))
LOG = OUT / "filter_audit_log.txt"


def log(msg: str):
    with LOG.open("a") as f:
        f.write(msg + "\n")
    print(msg)


END_MONTH = "2026-09"  # last complete month


def main():
    models = pd.read_parquet(OUT / "models_lean.parquet")  # modelId, created_dt, month
    n0 = len(models)
    n_dup = int(models["modelId"].duplicated().sum())
    log(f"Step 4: model rows = {n0:,}, duplicate modelId = {n_dup:,}")
    base_created = (
        models.drop_duplicates("modelId").set_index("modelId")["created_dt"].dt.to_period("M")
    )

    rel = pd.read_csv(OUT / "relations.csv")
    log(f"Step 4: relation rows total = {len(rel):,}")
    fin = rel[rel["relation_type"] == "finetune"].copy()
    log(f"Step 4: finetune relation rows = {len(fin):,}")

    # attach derivative creation month; drop derivatives whose createdAt is missing
    m = models[["modelId", "month"]].rename(columns={"modelId": "derivative_id", "month": "deriv_month"})
    fin = fin.merge(m, on="derivative_id", how="left")
    n_nomonth = int(fin["deriv_month"].isna().sum())
    fin = fin.dropna(subset=["deriv_month"])
    log(f"Step 4: finetune rows after dropping derivatives w/o month = {len(fin):,} "
        f"(dropped {n_nomonth:,})")

    fin = fin.sort_values(["base_id", "deriv_month"]).reset_index(drop=True)

    totals = fin.groupby("base_id")["derivative_id"].nunique()
    log(f"Step 4: unique finetune bases = {len(totals):,}")

    end_p = pd.Period(END_MONTH, freq="M")

    def build(threshold: int, label: str):
        keep = totals[totals >= threshold].index
        sub = fin[fin["base_id"].isin(keep)].copy()
        log(f"Step 4 [{label}]: bases with >= {threshold} total finetune derivatives = {len(keep):,}")

        counts = (
            sub.groupby(["base_id", "deriv_month"])["derivative_id"].nunique()
            .rename("new_deriv").reset_index()
            .rename(columns={"deriv_month": "month"})
        )
        first_deriv = sub.groupby("base_id")["deriv_month"].min()

        panels = []
        n_predate = 0
        n_missing_base = 0
        for base in keep:
            b_created = base_created.get(base)
            missing = b_created is None or (isinstance(b_created, float) and np.isnan(b_created))
            if missing:
                start_p = pd.Period(first_deriv[base], freq="M")
                n_missing_base += 1
            else:
                start_p = b_created
                if pd.Period(first_deriv[base], freq="M") < start_p:
                    start_p = pd.Period(first_deriv[base], freq="M")
                    n_predate += 1
            months = pd.period_range(start_p, end_p, freq="M").astype(str)
            p = pd.DataFrame({"month": months})
            p["base_id"] = base
            p["base_not_in_data"] = int(missing)
            c = counts[counts["base_id"] == base][["month", "new_deriv"]]
            c = c[c["month"] >= str(start_p)]  # anomaly: deriv before panel start
            p = p.merge(c, on="month", how="left")
            p["new_deriv"] = p["new_deriv"].fillna(0).astype(int)
            panels.append(p)
        panel = pd.concat(panels, ignore_index=True)
        log(f"Step 4 [{label}]: bases not in data (flagged) = {n_missing_base:,}, "
            f"derivative-predates-base anomalies = {n_predate:,}")

        panel["month_p"] = pd.PeriodIndex(panel["month"], freq="M")
        panel = panel.sort_values(["base_id", "month_p"]).reset_index(drop=True)
        panel["cum_prev"] = panel.groupby("base_id")["new_deriv"].cumsum() - panel["new_deriv"]
        panel["log_cum_prev"] = np.log1p(panel["cum_prev"])
        panel["month_idx"] = (panel["month_p"] - panel.groupby("base_id")["month_p"].transform("min")).apply(lambda x: x.n)
        # base_age_months: months since base createdAt (or since first deriv month if base missing)
        panel["base_age_months"] = panel["month_idx"]
        panel = panel.drop(columns=["month_p"])
        panel["month"] = panel["month"].astype(str)

        panel.to_csv(OUT / f"panel_{label}.csv", index=False)
        panel.to_parquet(OUT / f"panel_{label}.parquet", index=False)
        log(f"Step 4 [{label}]: panel rows = {len(panel):,}, bases = {panel['base_id'].nunique():,}, "
            f"months span up to {END_MONTH}")

    build(20, "main")
    build(10, "t10")
    build(50, "t50")


if __name__ == "__main__":
    main()
