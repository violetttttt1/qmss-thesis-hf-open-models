# Checking the August 2025 jump (2026-10-22)

Data: the same snapshot as the thesis (`models_full.parquet`, 842,310 models).
Files: `aug2025_daily_counts.csv`, `monthly_totals_pow2_check.csv`,
`aug2025_file_rowgroup.csv`, plus live-repo evidence saved as
`dataset_card_README_live_2026-10-22.md`, `dataset_commits_live_2026-10-22.json`,
`dataset_info_live_2026-10-22.json`.

## 1. Daily counts, 2025-07-01 … 2025-09-30 — spread, with a step on Aug 4
- July 2025: 1,505 models over 31 days (18–79/day, mean 49).
- August 2025: 65,536 models. The first three days still look like the old
  regime (Aug 1: 62; Aug 2: 35; Aug 3: 312). From **Aug 4 (1,477)** the level
  steps up and stays high all month — 1,236–3,637/day, drifting upward
  (peak Aug 25: 3,637; Aug 31: 1,893). It is NOT a one-day dump.
- September 2025: 50,704 (1,108–2,577/day) — the new level persists.
So within the snapshot, whatever changed, changed on ~2025-08-04 in the
*recorded creation dates*, and the elevated flow is spread across the month.

## 2. Is 65,536 an exact cap?
- August 2025 = **65,536 = 2^16 exactly**, and it is the **only** month in the
  whole snapshot (2022-03…2026-10) whose total is an exact power of 2
  (`monthly_totals_pow2_check.csv`). Neighbouring post-jump months are 44,916–
  71,905 — none is a power of 2.
- The Aug-2025 rows are NOT concentrated: they are spread roughly evenly over
  all 5 parquet files (13,437 / 12,498 / 13,174 / 13,106 / 13,321) and over all
  40 row groups (~1,250–2,232 per full row group). The files themselves are
  equal shards (168,462 rows each) — i.e. a shuffled export, so file/row-group
  placement carries no information about collection order.
- Reading: an exact 2^16 monthly total, unique in 56 months, is not plausibly
  chance. It looks like a collection-side limit of 65,536 records binding on
  the August-2025 slice of the backfill (see §3: the whole history was
  backfilled in one initial upload in 2026). Note the cap cannot have bound
  *within* August as a running total of true creations — daily counts rise
  through Aug 31 and September continues at the new level — so if a cap binds,
  it binds on how many Aug-2025 models the collection retained/sampled, meaning
  the snapshot's Aug-2025 count is a censored/sampled figure, not the true
  number of models created that month. Practical consequence: the post-Aug-2025
  *levels* in this dataset should not be read as exact Hub creation counts;
  the panel's within/between comparisons are unaffected in design, but the
  "2025-07 break = real regime change" interpretation from FU1 gets weaker for
  total model creation (it remains supported for finetunes per se only insofar
  as the retained sample is representative).

## 3. Dataset card and commit history — nothing documents collection rules
Checked live on 2026-10-22 (API info + commits + README at current HEAD):
- The dataset card is auto-generated YAML only (674 bytes). Its entire text
  beyond the schema is:
  > "configs: - config_name: default / data_files: - split: train / path: data/train-*"
  There is no prose description, no collection methodology, and no mention of
  August 2025 or of any change in collection rules — nothing to quote beyond
  the schema itself.
- Commit history: 77 commits total. The first is "initial commit" on
  **2026-08-09T03:18:30Z**; the other 76 are all titled "Upload dataset",
  roughly daily at ~03:18 UTC, through 2026-10-22. There are NO commits from
  2025 — the repository did not exist in August 2025. The initial commit
  already contains the complete historical backfill (6 parquet shards,
  ~1.51 GB) — i.e. every model "created" before 2026-08-09, including the
  whole Aug-2025 spike, entered the dataset in that single 2026 upload.
- Current live state (for orientation): 883,040 examples, 6 shards
  (our thesis snapshot: 842,310 examples, 5 shards, downloaded 2026-10-07 —
  byte sizes verified against the user's own download at the time).
