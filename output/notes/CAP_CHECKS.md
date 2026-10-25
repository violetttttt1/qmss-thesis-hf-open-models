# Checks for the capped August 2025 month (2026-10-22)

Files: `cap_checks/drop_aug2025_models.csv`, `cap_checks/m3_from_sep2025.csv`,
`cap_checks/cap_shares_by_base.csv`, `cap_checks/cap_share_correlations.csv`,
`figures/fig_cap_aug_share_scatter.png`, `cap_checks/hub_cap_sizing_30.csv`,
`cap_checks/hub_cap_sizing_summary.csv`. Scripts: `scripts/caps_check.py`,
`scripts/caps_hub.py`. Same main panel throughout (932 bases, 21,917 rows);
SEs clustered by base everywhere.

## 1. Drop 2025-08 as an outcome month (stock unchanged)
Dropping the 619 base-month rows with month = 2025-08 leaves 21,298 rows /
932 bases. `cum_prev` is taken as precomputed, so August fine-tunes remain in
the past stock of every later month, as specified.
- M1 (NB): coef 0.607 (SE 0.020), 95% CI [0.567, 0.647], p ≈ 0 — full sample: 0.550.
- M2 (PPML + month FE): 0.781 (0.060), CI [0.663, 0.899], p ≈ 0 — full: 0.766.
- M3 (PPML + base + month FE): 0.006 (0.044), CI [−0.081, 0.093], p = 0.893 — full: −0.007.
Removing the capped month changes nothing: M1/M2 if anything slightly
stronger, M3 still exactly null.

## 2. M3 on months ≥ 2025-09 only
13 months (2025-09…2026-09), 10,449 rows, 932 bases:
M3 = −0.024 (SE 0.048), CI [−0.118, 0.070], p = 0.616. Null again
(compare FU4, post-break from 2025-07: −0.026, p = 0.55).

## 3. Was the cap random across bases?
619 main bases have a 2025-08 panel row. Monthly totals of new fine-tunes
(main panel): Aug 8,118; Sep 6,712; Oct 7,538. For each base: share of the
month's new fine-tunes in Aug vs the average of its Sep and Oct shares.
- Pearson r = **0.680** (p ≈ 3e-85); Spearman = 0.574. Bases active in Aug or
  Sep–Oct only (n = 568): Pearson 0.675.
- A correlation of 1 is NOT the right benchmark for "removed evenly": monthly
  arrivals are bursty, so even two ordinary months only correlate at this
  level. Placebo check, Sep share vs Oct share (two adjacent uncapped
  months, same 619 bases): Pearson **0.668**, Spearman 0.598 — statistically
  indistinguishable from the August figure (0.680 / 0.574).
Verdict: August's cross-base distribution of fine-tunes looks exactly like
any other month's. Whatever the 65,536 cap removed, within the fine-tune
slice it removed proportionally across bases — there is no sign that
particular bases were selectively dropped in August.

## 4. Sizing the cap with the live Hub
Same 30 sampled bases as the earlier live check. For each: live fine-tunes
with createdAt in 2025-08 / 2025-09 (`HfApi().list_models(filter=
"base_model:finetune:<id>")`, created_at read per model) vs snapshot counts
for the same months.
- 2025-08 totals (30 bases): snapshot **439**, live **455** → live/snapshot = 1.036.
- 2025-09 totals: snapshot **555**, live **557** → 1.004.
- Ratio of ratios (Aug vs Sep): **1.033**.
So for these bases' fine-tunes, August is undercounted by ~4% relative to the
live Hub — essentially the same as September's ~0%. There is no sign of a
large August-specific shortfall in the fine-tune slice: the 65,536 cap, if it
binds, binds on total model records (the bulk of Aug-2025 records are models
with no finetune relation to these bases — e.g. card-less or parent-less bulk
uploads, which the card-based dataset would not retain anyway). Caveats: 30
bases, all from the main (≥20 finetunes) sample; live counts are as of
2026-10-22 and net of deletions since.

## Bottom line for the thesis
The capped August does not drive any headline result: M3 is null with August
dropped as an outcome month and null from September onward; M1/M2 barely
move; and both the share-correlation test (with its placebo) and the live-Hub
sizing say the August fine-tune data are distributed like any other month's.
The cap matters for statements about *total model creation levels* in
Aug 2025, not for the panel estimates.
