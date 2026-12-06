#!/usr/bin/env python3
"""Final thesis figures (Figures 1, 2, E1, E2, E3, E4), plain black and white.

Reads only CSV tables already in output/tables, so it runs without the raw data:
  Figure 1   fig1_data.csv                      (a) new fine-tunes per month, (b) parent-tag share
  Figure 2   fig3_data.csv                      coefficient on log past fine-tunes, M1-M3
  Figure E1  models_per_month.csv               new models in the snapshot per month
  Figure E2  figE2_data.csv                     histogram of new fine-tunes per base-month
  Figure E3  cap_checks/cap_shares_by_base.csv  (a) Aug vs Sep-Oct share, (b) placebo Sep vs Oct
  Figure E4  fig2_ccdf_data.csv                 CCDF of total fine-tunes per base
Also writes cap_checks/cap_placebo_sep_oct.csv (the placebo correlation in
Section 5.4 and the Figure E3 note: Pearson r = 0.67, Spearman rho = 0.60).

Usage: python code/thesis_figures.py   (env THESIS_TABLES, THESIS_FIGS to override paths)
"""
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

TAB = Path(os.environ.get("THESIS_TABLES", "output/tables"))
FIG = Path(os.environ.get("THESIS_FIGS", "output/figures/thesis"))
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.size": 10, "axes.spines.top": False,
    "axes.spines.right": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})
BREAK = pd.Timestamp("2025-08-01")


def months(s):
    return pd.to_datetime(s.astype(str) + "-01")


def figure1():
    d = pd.read_csv(TAB / "fig1_data.csv")
    x = months(d["month"])
    fig, (a, b) = plt.subplots(2, 1, figsize=(7, 5.6), sharex=True,
                               gridspec_kw={"height_ratios": [1.3, 1]})
    y = d["total_new_finetunes_main_panel"].where(lambda v: v > 0)
    a.bar(x, y, width=25, color="black")
    a.set_yscale("log")
    a.set_ylabel("New fine-tunes\n(log scale)")
    a.set_title("(a) New fine-tunes per month, main panel", loc="left", fontsize=10)
    b.plot(x, d["share"] * 100, color="black", marker="o", markersize=3, linewidth=1)
    b.set_ylim(0, 100)
    b.set_ylabel("Percent")
    b.set_xlabel("Month")
    b.set_title("(b) Share of all new models that list a parent model", loc="left", fontsize=10)
    for ax in (a, b):
        ax.axvline(BREAK, color="black", linestyle=":", linewidth=0.8)
    a.text(BREAK, a.get_ylim()[1] * 0.5, "Aug 2025 ", ha="right", color="dimgray", fontsize=9)
    b.xaxis.set_major_locator(mdates.YearLocator())
    b.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.savefig(FIG / "figure1_finetunes_and_parent_share.png")
    plt.close(fig)


def figure2():
    d = pd.read_csv(TAB / "fig3_data.csv").set_index("model").loc[["M1", "M2", "M3"]]
    labels = {"M1": "M1: Negative Binomial,\nno fixed effects",
              "M2": "M2: PPML,\nmonth fixed effects",
              "M3": "M3: PPML, base and\nmonth fixed effects"}
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ys = np.arange(len(d))[::-1]
    for yv, (m, r) in zip(ys, d.iterrows()):
        ax.errorbar(r["coef"], yv, xerr=[[r["coef"] - r["ci95_low"]], [r["ci95_high"] - r["coef"]]],
                    fmt="o", color="black", capsize=3)
        ax.text(r["coef"], yv + 0.18, f"{r['coef']:.2f}", ha="center", fontsize=9)
    ax.axvline(0, color="black", linewidth=1)
    ax.axvline(1, color="black", linestyle="--", linewidth=1)
    ax.text(0.01, len(d) - 0.55, "No effect", fontsize=9)
    ax.text(1.01, len(d) - 0.55, "Linear attachment", fontsize=9)
    ax.set_yticks(ys)
    ax.set_yticklabels([labels[m] for m in d.index])
    ax.set_xlim(-0.2, 1.15)
    ax.set_ylim(-0.5, len(d) - 0.3)
    ax.set_xlabel("Coefficient on log past fine-tunes (estimated α)")
    fig.savefig(FIG / "figure2_coefficients.png")
    plt.close(fig)


def figure_e1():
    d = pd.read_csv(TAB / "models_per_month.csv")
    d = d[d["month"].astype(str) <= "2026-09"]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.bar(months(d["month"]), d["n_models"], width=25, color="black")
    ax.set_ylabel("New models in snapshot")
    ax.set_xlabel("Month")
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.savefig(FIG / "figureE1_models_per_month.png")
    plt.close(fig)


def figure_e2():
    d = pd.read_csv(TAB / "figE2_data.csv")

    def lab(lo, hi):
        if not np.isfinite(hi) or hi > 1e6:
            return f"{int(lo)}+"
        return str(int(lo)) if hi - lo == 1 else f"{int(lo)}–{int(hi) - 1}"

    labels = [lab(lo, hi) for lo, hi in zip(d["bin_low"], d["bin_high_exclusive"].astype(float))]
    labels[-1] = f"{int(d['bin_low'].iloc[-1])}+"  # last bin is open-ended (max = 1,332)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.bar(range(len(d)), d["count"], color="black")
    ax.set_yscale("log")
    ax.set_xticks(range(len(d)))
    ax.set_xticklabels(labels, rotation=45)
    ax.set_ylabel("Base-months (log scale)")
    ax.set_xlabel("New fine-tunes in a base-month")
    fig.savefig(FIG / "figureE2_histogram.png")
    plt.close(fig)


def figure_e3():
    d = pd.read_csv(TAB / "cap_checks" / "cap_shares_by_base.csv")
    pct = d[["share_2025_08", "share_2025_09", "share_2025_10", "share_avg_sep_oct"]] * 100
    r_a, p_a = pearsonr(pct["share_avg_sep_oct"], pct["share_2025_08"])
    s_a, sp_a = spearmanr(pct["share_avg_sep_oct"], pct["share_2025_08"])
    r_b, p_b = pearsonr(pct["share_2025_09"], pct["share_2025_10"])
    s_b, sp_b = spearmanr(pct["share_2025_09"], pct["share_2025_10"])
    pd.DataFrame([
        {"panel": "a_aug_vs_avg_sep_oct", "n": len(d), "pearson_r": r_a, "pearson_p": p_a,
         "spearman_r": s_a, "spearman_p": sp_a},
        {"panel": "b_placebo_sep_vs_oct", "n": len(d), "pearson_r": r_b, "pearson_p": p_b,
         "spearman_r": s_b, "spearman_p": sp_b},
    ]).to_csv(TAB / "cap_checks" / "cap_placebo_sep_oct.csv", index=False)

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.5, 3.4))
    for ax, x, y, t, xl, yl in [
        (a, "share_avg_sep_oct", "share_2025_08", "(a) Capped month: August 2025",
         "Average share, Sep and Oct 2025 (%)", "Share, Aug 2025 (%)"),
        (b, "share_2025_09", "share_2025_10", "(b) Placebo: two uncapped months",
         "Share, Sep 2025 (%)", "Share, Oct 2025 (%)"),
    ]:
        ax.scatter(pct[x], pct[y], s=4, color="black")
        hi = max(pct[x].max(), pct[y].max()) * 1.05
        ax.plot([0, hi], [0, hi], "k--", linewidth=0.7)
        ax.set_xlim(0, hi)
        ax.set_ylim(0, hi)
        ax.set_title(t, loc="left", fontsize=9)
        ax.set_xlabel(xl, fontsize=9)
        ax.set_ylabel(yl, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "figureE3_cap_share_scatter.png")
    plt.close(fig)
    print(f"E3: (a) r={r_a:.2f} rho={s_a:.2f}; (b) r={r_b:.2f} rho={s_b:.2f}; n={len(d)}")


def figure_e4():
    d = pd.read_csv(TAB / "fig2_ccdf_data.csv")
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.scatter(d["total_finetunes"], d["ccdf"], s=6, color="black")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Total fine-tunes per base model (log scale)")
    ax.set_ylabel("Share of bases with at least x fine-tunes (log scale)")
    fig.savefig(FIG / "figureE4_ccdf.png")
    plt.close(fig)


if __name__ == "__main__":
    figure1()
    figure2()
    figure_e1()
    figure_e2()
    figure_e3()
    figure_e4()
    print(f"wrote 6 figures to {FIG}")
