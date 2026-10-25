#!/usr/bin/env python3
"""Step 5: Descriptives on the main panel.

Tables (csv): descriptives_summary, new_deriv distribution, totals per month.
Figures (png): histogram of new_deriv, line chart of total new derivatives per
month, scatter log_cum_prev vs log1p(new_deriv).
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


def log(msg: str):
    with LOG.open("a") as f:
        f.write(msg + "\n")
    print(msg)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet(OUT / "panel_main.parquet")
    y = panel["new_deriv"]

    summary = pd.DataFrame(
        {
            "metric": [
                "panel_rows", "n_bases", "months_span",
                "share_zero_new_deriv", "mean_new_deriv", "var_new_deriv",
                "var_over_mean", "max_new_deriv",
                "mean_log_cum_prev", "share_base_not_in_data",
            ],
            "value": [
                len(panel), panel["base_id"].nunique(),
                f"{panel['month'].min()}..{panel['month'].max()}",
                float((y == 0).mean()), float(y.mean()), float(y.var()),
                float(y.var() / y.mean()) if y.mean() else np.nan, int(y.max()),
                float(panel["log_cum_prev"].mean()),
                float(panel["base_not_in_data"].mean()),
            ],
        }
    )
    summary.to_csv(OUT / "descriptives_summary.csv", index=False)
    log("Step 5: descriptives_summary")
    for _, r in summary.iterrows():
        log(f"    {r['metric']}: {r['value']}")

    dist = y.value_counts().sort_index().rename_axis("new_deriv").reset_index(name="n_months")
    dist["share"] = dist["n_months"] / dist["n_months"].sum()
    dist.to_csv(OUT / "new_deriv_distribution.csv", index=False)
    print("\n--- new_deriv distribution (first 15) ---")
    print(dist.head(15).to_string(index=False))

    monthly = (
        panel.groupby("month")["new_deriv"].sum().rename("total_new_derivatives")
        .reset_index()
    )
    monthly.to_csv(OUT / "total_new_derivatives_per_month.csv", index=False)

    # --- figures ---
    # 1. histogram of new_deriv (cap x at 99th pct for readability; note in title)
    cap = int(y.quantile(0.99))
    plt.figure(figsize=(8, 5))
    plt.hist(y.clip(upper=cap), bins=40, edgecolor="white")
    plt.xlabel(f"new_deriv (capped at 99th pct = {cap})")
    plt.ylabel("base x month count")
    plt.title("Histogram of new finetune derivatives per base-month (main panel)")
    plt.tight_layout()
    plt.savefig(FIG / "hist_new_deriv.png", dpi=150)
    plt.close()

    # 2. line chart of total new derivatives per month
    plt.figure(figsize=(10, 5))
    plt.plot(pd.to_datetime(monthly["month"]), monthly["total_new_derivatives"])
    plt.xlabel("month")
    plt.ylabel("total new finetune derivatives")
    plt.title("Total new finetune derivatives per month (panel bases only)")
    plt.tight_layout()
    plt.savefig(FIG / "line_total_new_deriv.png", dpi=150)
    plt.close()

    # 3. scatter log_cum_prev vs log1p(new_deriv), subsample for speed
    rng = np.random.default_rng(20261007)
    sub = panel.sample(n=min(20000, len(panel)), random_state=rng)
    plt.figure(figsize=(7, 6))
    plt.scatter(sub["log_cum_prev"], np.log1p(sub["new_deriv"]), s=6, alpha=0.15)
    plt.xlabel("log_cum_prev = log(1 + cum_prev)")
    plt.ylabel("log(1 + new_deriv)")
    plt.title("log_cum_prev vs log(1+new_deriv) (20k random base-months)")
    plt.tight_layout()
    plt.savefig(FIG / "scatter_logcum_vs_lognew.png", dpi=150)
    plt.close()

    log("Step 5: wrote 3 csv tables + 3 png figures")


if __name__ == "__main__":
    main()
