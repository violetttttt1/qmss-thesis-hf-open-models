#!/usr/bin/env python3
"""FU1: Diagnose the 2025-07 break.

- Do base_model:finetune tags exist for models created before 2025-07?
- Pre-2025-07 derivatives: how many via card YAML vs tags?
- Plot share of models with any base_model info, by creation month.
- Verdict: measurement artifact or real change?
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(os.environ.get("HF_PANEL_OUT", "output"))
LOG = OUT / "filter_audit_log.txt"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def log(msg: str):
    with LOG.open("a") as f:
        f.write(msg + "\n")
    print(msg, flush=True)


BREAK = "2025-07"


def main():
    models = pd.read_parquet(OUT / "models_full.parquet")
    rel = pd.read_csv(OUT / "relations.csv")
    log(f"FU1: models={len(models):,}, relations={len(rel):,}")

    # attach derivative creation month to relations
    m = models[["modelId", "month"]].rename(
        columns={"modelId": "derivative_id", "month": "deriv_month"})
    rel = rel.merge(m, on="derivative_id", how="left")
    log(f"FU1: relations w/o deriv month = {int(rel['deriv_month'].isna().sum()):,}")

    fin = rel[rel["relation_type"] == "finetune"].copy()
    fin["pre"] = fin["deriv_month"] < BREAK
    tab = pd.crosstab(fin["pre"], fin["source"])
    print("\n--- finetune relations: pre/post 2025-07 x source (tags/card) ---")
    print(tab.to_string())
    log(f"FU1: finetune relations pre-2025-07 = {int(fin['pre'].sum()):,} "
        f"({fin['pre'].mean():.2%} of {len(fin):,})")
    pre = fin[fin["pre"]]
    log(f"FU1: pre-break finetune via tags = {(pre['source'] == 'tags').sum():,}, "
        f"via card = {(pre['source'] == 'card').sum():,}")

    # finetune-tagged models by creation month (do tags exist pre-break at all?)
    ft_by_month = (fin[fin["source"] == "tags"].groupby("deriv_month")
                   .size().rename("n_finetune_tagged"))
    print("\n--- finetune-tagged derivatives, earliest months ---")
    print(ft_by_month.head(12).to_string())
    print("... latest months:")
    print(ft_by_month.tail(6).to_string())

    # coverage share by creation month: any base_model info / all models
    has = set(rel["derivative_id"].unique())
    models["has_base"] = models["modelId"].isin(has)
    cov = (models.groupby("month")["has_base"]
           .agg(["mean", "size"]).rename(columns={"mean": "share", "size": "n_models"}))
    cov.to_csv(OUT / "fu1_coverage_by_month.csv")
    print("\n--- coverage share by creation month (head/tail) ---")
    print(cov.head(8).to_string())
    print(cov.tail(8).to_string())

    # finetune-only coverage by month
    has_ft = set(fin["derivative_id"].unique())
    models["has_ft"] = models["modelId"].isin(has_ft)
    cov_ft = (models.groupby("month")["has_ft"]
              .agg(["mean", "size"]).rename(columns={"mean": "share_ft", "size": "n"}))

    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    x = pd.to_datetime(cov.index)
    axes[0].plot(x, cov["share"], label="any base_model")
    axes[0].plot(x, cov_ft["share_ft"], label="finetune relation")
    axes[0].axvline(pd.to_datetime(BREAK), color="red", ls="--", label="2025-07")
    axes[0].set_ylabel("share of models")
    axes[0].set_title("Share of models with base_model info, by creation month")
    axes[0].legend()
    axes[1].bar(x, cov["n_models"], width=20, color="gray")
    axes[1].axvline(pd.to_datetime(BREAK), color="red", ls="--")
    axes[1].set_ylabel("models created")
    axes[1].set_xlabel("creation month")
    plt.tight_layout()
    plt.savefig(FIG / "fu1_coverage_by_month.png", dpi=150)
    plt.close()

    # monthly new-finetune counts pre/post (from panel universe, finetune only)
    monthly = fin.groupby("deriv_month").size()
    pre_m = monthly[monthly.index < BREAK]
    post_m = monthly[monthly.index >= BREAK]
    log(f"FU1: avg new finetune derivatives/month pre-break = {pre_m.mean():.1f} "
        f"(months={len(pre_m)}), post-break = {post_m.mean():.1f} (months={len(post_m)})")
    log(f"FU1: pre-break months with >100 new finetunes = {(pre_m > 100).sum()}")
    log("FU1: wrote fu1_coverage_by_month.csv + figures/fu1_coverage_by_month.png")


if __name__ == "__main__":
    main()
