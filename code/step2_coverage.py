#!/usr/bin/env python3
"""Step 2: Coverage report (CHECKPOINT).

- Share of all models with any base_model; share by relation_type.
- Top 30 base models by number of finetune derivatives.
- STOP rule: if share of models with any base_model < 10%, halt and report.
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
    n_all = len(models)
    log(f"Step 2: total models in snapshot = {n_all:,}")

    rel = pd.read_csv(OUT / "relations.csv")
    log(f"Step 2: relation rows = {len(rel):,}")

    n_with = rel["derivative_id"].nunique()
    share = n_with / n_all
    log(f"Step 2: models with any base_model = {n_with:,} ({share:.2%})")

    by_type = (
        rel.drop_duplicates("derivative_id").groupby("relation_type")["derivative_id"]
        .nunique()
    )
    print("\n--- unique derivatives by relation_type (deduped, typed preferred) ---")
    print((by_type / n_all).apply(lambda x: f"{x:.2%}").to_string())

    # note: 'plain' from card fallback may coincide with typed; dedupe per pair done in step1
    top30 = (
        rel[rel["relation_type"] == "finetune"]
        .groupby("base_id")["derivative_id"]
        .nunique()
        .sort_values(ascending=False)
        .head(30)
    )
    print("\n--- top 30 base models by finetune derivatives ---")
    print(top30.to_string())

    cov = pd.DataFrame(
        {
            "metric": [
                "n_models_total",
                "n_models_with_any_base",
                "share_with_any_base",
            ]
            + [f"share_derivative_{t}" for t in by_type.index],
            "value": [n_all, n_with, share]
            + list(by_type / n_all),
        }
    )
    cov.to_csv(OUT / "coverage_report.csv", index=False)
    top30.to_csv(OUT / "top30_finetune_bases.csv", header=["n_finetune_derivatives"])

    log("Step 2: wrote coverage_report.csv + top30_finetune_bases.csv")
    if share < 0.10:
        log(f"Step 2 CHECKPOINT: coverage {share:.2%} < 10% -> STOPPING per spec.")
        raise SystemExit(42)
    log(f"Step 2 CHECKPOINT passed: coverage {share:.2%} >= 10%, continuing.")


if __name__ == "__main__":
    main()
