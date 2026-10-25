# Rich get richer? Panel evidence from Hugging Face model metadata

Master's-thesis analysis: **"Do popular open-weight models get more popular?"**
Test for a rich-get-richer effect: do base models with more *cumulative* derivative
models get more *new* derivatives next month?

## Data

- Source: `librarian-bots/model_cards_with_metadata` (Hugging Face datasets), one row per model, a single snapshot.
- **Data download date: 2026-10-07.** The 5 parquet shards
  (`train-00000-of-00005.parquet` … `train-00004-of-00005.parquet`, ~1.4 GB total)
  were pulled from Hugging Face on 2026-10-07 ~10:25–10:30 EDT by curl from
  `https://huggingface.co/datasets/librarian-bots/model_cards_with_metadata/resolve/main/…`.
  Byte sizes match the user's own download in her Mac's Downloads folder
  (284,054,631 / 278,073,451 / 277,876,036 / 277,917,579 / 279,727,946 bytes),
  made minutes earlier the same day — i.e. the same snapshot. The `hf` CLI could not
  be used because it crashes on this machine's proxy config; direct HTTPS download
  was used instead.
- Snapshot max `createdAt`: 2026-10-06 21:36 UTC. Range: 2022-03-02 → 2026-10-06.

## Reproducibility

- One script per step, `scripts/step0_inspect.py` … `scripts/step7_robustness.py`.
- Python venv: `pandas`, `pyarrow`, `numpy`, `statsmodels 0.15.0`, `scipy`, `pyyaml`, `matplotlib`.
- Seed `20261007` set in every script (`numpy` RNG; estimators are deterministic).
- Run order: `step0 → step1 → step2 → step3 → step4 → step5 → step6 → step7`,
  with env `HF_PANEL_DATA=data/raw`, `HF_PANEL_OUT=output` from the project root.

## Filter audit trail (row counts after every filter)

| Step | Action | Rows in | Rows out |
|---|---|---|---|
| 0 | Load 5 shards, skip `card` column | — | **842,310** models |
| 1 | base_model tag entries extracted | 770,514 tag entries | — |
| 1 | Drop plain duplicates of typed relations (keep typed) | — | −381,906 |
| 1 | Drop self-loops (derivative == base) | — | −1,143 |
| 1 | Card YAML fallback: 466,645 models w/o tags parsed; 25,671 had `base_model` (2,292 YAML failures, 438,682 no field) | — | +≈22,850 |
| 1 | **relations.csv**: 410,315 rows; 398,399 unique derivatives; 50,856 unique bases | — | **410,315** |
| 2 | Coverage checkpoint: 47.30% of models have any base_model (≥10% → continue) | 842,310 | — |
| 3 | Drop unparseable `createdAt` | 842,310 | 842,310 (0 dropped) |
| 3 | Drop incomplete current month 2026-10 | 842,310 | **828,052** (−14,258) |
| 4 | Keep finetune relations only | 410,315 | 177,637 |
| 4 | Drop derivatives w/o month (created in dropped Oct-2026) | 177,637 | **174,649** (−2,988) |
| 4 | Bases with ≥20 total finetune derivatives → **panel_main** | 18,371 bases | **932 bases / 21,917 rows** |
| 4 | Threshold variants | — | t10: 1,532 bases / 33,030 rows; t50: 447 bases / 11,379 rows |

## Decisions and definitions

- **Relation parsing (Step 1).** Tags matched `base_model:finetune:|quantized:|adapter:|merge:<id>`
  and plain `base_model:<id>`. If a (derivative, base) pair appeared both plain and
  typed, the typed row was kept (`relation_type` = plain only when no typed tag exists).
  Card YAML fallback (`base_model` string or list) recorded `relation_type="plain"`,
  `source="card"`; merges keep one row per base. No transitive expansion — only
  direct (one-hop) relations enter the panel.
- **Unit of analysis.** Base model × calendar month, including zero months.
  Panel for base *b* runs from `max(b.createdAt month, first-derivative month)` … 2026-09.
  Bases absent from the snapshot (223 of 932 in main; e.g. renamed/deleted orgs) start at
  their first derivative month with `base_not_in_data=1`.
- **Variables.** `new_deriv` = # new finetune derivatives created in month *t*;
  `cum_prev` = cumulative through *t−1*; `log_cum_prev = log(1+cum_prev)`;
  `base_age_months` = months since panel start (0 at start).
- **Estimation.** M1: Negative Binomial MLE (alpha estimated), SEs clustered by base.
  M2/M3: NB with fixed effects **failed to converge** (M2: maxiter exceeded with finite
  but unstable estimates; M3: NaN) → **Poisson PML with clustered SEs** (pre-registered
  fallback). M3 was fit in two steps (plain GLM + manual cluster sandwich) because the
  combined `fit(cov_type='cluster')` did not complete on 987 regressors; identical estimator.
- **Interpretation.** Coef on `log_cum_prev` is a semi-elasticity on the log(1+cum) scale:
  IRR = exp(coef) is the multiplicative change in E[new_deriv] per +1 in log(1+cum_prev).

## Results (main spec, finetune only, ≥20 derivatives)

| Model | Family | coef | clustered SE | p | IRR | 95% CI (IRR) |
|---|---|---|---|---|---|---|
| M1 | NegativeBinomial | 0.550 | 0.019 | ~0 | 1.73 | [1.67, 1.80] |
| M2 (+month FE) | Poisson PML | 0.766 | 0.060 | ~0 | 2.15 | [1.91, 2.42] |
| M3 (+base FE +month FE) | Poisson PML | −0.007 | 0.041 | 0.87 | 0.99 | [0.92, 1.08] |

- NB alpha = 4.60 ≫ 0: extreme overdispersion (mean 6.2, variance 804; 56.9% zeros).
- Reading: strong rich-get-richer **between** bases (M1/M2), but it **vanishes once base
  fixed effects are added** (M3): within a given base over time, a larger accumulated
  stock does not predict more new derivatives next month. The cross-sectional pattern is
  driven by persistent base-level heterogeneity (which models are "the kind" that attract
  derivatives), not by cumulative advantage dynamics.
- Structural break: new finetune derivatives/month were near zero until ~2025-07, then
  jumped to ~7–12k/month (see `figures/line_total_new_deriv.png`) — driven by a few
  hyper-prolific bases (e.g. `lerobot/smolvla_base`, 8,194 finetunes). Month FEs absorb
  this level shift.

## Robustness (see `robustness_table.csv`)

| Variant | M1 coef | M2 coef | M3 coef (p) |
|---|---|---|---|
| R1: all types (finetune+quantized+adapter+merge), ≥20 | 0.72*** | 0.74*** | −0.05 (0.13) |
| R2: threshold ≥10 | 0.56*** | 0.81*** | −0.03 (0.47) |
| R3: threshold ≥50 | 0.68*** | 0.71*** | 0.05 (0.28) |
| R4: drop top-5 bases | 0.65*** | 0.62*** | −0.06 (0.17) |
| R5: drop each base's first 3 months | 0.84*** | 0.92*** | 0.06 (0.44) |
| R6: + lagged new_deriv | — (unidentified, see below) | — | — |

Consistent story: M1/M2 positive everywhere; M3 null everywhere.
- **R6 failed to identify**: with `log_cum_prev` in the model, `lag_new_deriv` carries no
  independent variation — the estimator's weighted Hessian is singular in the lag
  direction (NB ML also fails to converge). Point estimates only (M1 0.38, M2 0.61),
  no SEs; M3 not run. This is reported, not silently re-specified.
  (Dynamic-panel caveat would have applied anyway: Nickell bias with base FE.)
- **M1 family substitutions**: NB-MLE is unstable on R1/R3/R4/R5 (alpha diverges to
  ~1e175 / Hessian singular — extreme counts from merges/quantized uploads); PPML
  substituted for M1 there, flagged in the table's `note` column. R2's M1 NB converged.
- **M3 optimizer**: R1/R2 have 1,700+/1,500+ FE dummies; IRLS is OOM-killed on this box,
  so M3 was fit by L-BFGS-B on the Poisson log-likelihood (same MLE; validated against
  IRLS on the main panel: −0.0058/0.0403 vs −0.0069/0.0412). Clustered SEs via manual
  sandwich, same as elsewhere.
- **Degenerate month FEs**: 2022-06 and 2022-08 have zero total new derivatives across
  panel bases (perfect separation → FE = −∞); their dummies are dropped in all M2/M3
  fits. This does not move the reported coefficients (verified on main spec).

## Known data limits

- **Snapshot only**: `downloads`/`likes` are a single cross-section, not a historical
  series — never used as a time series here.
- **Survivorship bias**: deleted models are missing; early bases that were removed are
  under-counted, and their derivatives may point at dead `base_id`s.
- **Self-reported `base_model`**: coverage is author-dependent (47.3%); unsloth-style
  uploaders tag diligently, others don't — measurement error is likely correlated with
  uploader type.
- `createdAt` is upload time, not training time; `base_not_in_data` bases have
  imputed panel starts.

## Follow-up (2026-10-07)

### FU1: Diagnosing the 2025-07 break — real regime change, not a measurement artifact
- `base_model:finetune` tags exist throughout the pre-break era: 4,223 finetune
  relations (2.4% of all) come from models created before 2025-07, spread across
  2022-03…2025-06 — tagging did not "start" at the break.
- Card-YAML fallback contributed **0** pre-break derivatives (all pre-break
  relations came from tags).
- Coverage share by creation month rises *smoothly* from ~5% (2022) to ~65%
  (2025-01…2025-07), then *falls* at 2025-08 (~34%) as the model flood dilutes it
  (`figures/fu1_coverage_by_month.png`). No coverage jump at the break.
- What does jump: model creation itself — ~1.5k models/month before 2025-08 vs
  ~55k/month after; new finetune derivatives average 108/month pre-break vs
  10,838/month post-break.
- **Verdict: real change.** Starting ~2025-07/08 the Hub entered an automated
  bulk-finetuning regime (e.g. `lerobot/smolvla_base`). Caveat: the pre-break era
  rests on thin data (~20k of 842k models).

### FU2: Bulk uploaders
- 49 (author, base) pairs with >100 finetunes of the same base in a 7-day window;
  11,799 derivatives (6.6% of finetune relations) removed (`fu2_bulk_pairs.csv`,
  `fu2_bulk_bases.csv`). Top offenders: jegan2, daanvdweijden, GMorgulis on
  `unsloth/Qwen2.5-7B-Instruct` / `Qwen/Qwen2.5-7B-Instruct`; several bulk runs
  under an empty author string. Most-affected base: `unsloth/Qwen2.5-7B-Instruct`
  (2,172 bulk derivatives).
- Without bulk: M1 0.736***, M2 0.764***, **M3 −0.012 (p=0.76)** — null survives;
  M1/M2 slightly *stronger* than main spec.

### FU3: All bases (≥1 derivative instead of ≥20)
- 18,371 bases / 211,799 rows. M1 0.950***, M2 0.965*** (cross-sectional
  association even stronger with tiny bases included), **M3 −0.021 (p=0.58)** —
  null survives. M3 fit by sparse L-BFGS + partitioned sandwich (dense 18k×18k
  dummies = 14.5 GiB, infeasible); validated against IRLS on the main panel
  (−0.0051/0.0403 vs −0.0069/0.0412).

### FU4: Post-break months only (≥2025-07)
- Estimation sample: 15 months, 932 bases, 11,611 obs. Within-base SD of
  log_cum_prev: mean 1.25, median 1.23; only 0.32% of bases have zero within
  variation — the null is not for lack of identifying variation.
- **M3 −0.026 (p=0.55)** — null survives.

### FU5: First differences
- Δnew_deriv on Δlog_cum_prev + month FE, OLS, clustered SEs: **−9.18 (0.76),
  p≈0** (n=20,985, 923 bases; 9 single-month bases drop out).
- Caution: the negative sign is largely mechanical — Δlog_cum_prev is a monotone
  transform of lagged new_deriv, which enters the DV (Δnew = new_t − new_{t−1})
  with a negative sign, so bursty months mechanically revert. Read as
  mean-reversion in monthly arrivals, not as evidence for/against rich-get-richer.

### One-paragraph verdict
The M3 null result survives every follow-up: removing bulk uploaders (M3 −0.012,
p=0.76), dropping the ≥20-derivative screen to include all 18,371 bases
(M3 −0.021, p=0.58), restricting to the 15 post-break months where ample
within-base variation in log_cum_prev remains (M3 −0.026, p=0.55). The
cross-sectional rich-get-richer pattern (M1/M2 positive everywhere, IRRs
1.9–2.6) is not driven by bulk uploaders or by the 2025-07 regime break — the
break itself is a real change in upload behavior, not a tagging artifact — but
within a given base over time, accumulated derivatives do not predict next
month's arrivals. The first-difference estimate is sharply negative (−9.18),
consistent with bursty, mean-reverting monthly arrivals rather than cumulative
advantage. Bottom line for the thesis: popularity predicts popularity *between*
models, not *within* a model's life cycle.

## Files (follow-up additions)

- `followup_regression_table.csv` / `.md` — FU2–FU5 results (main `regression_table.*` unchanged)
- `models_full.parquet` — modelId/author/created_dt/month, full snapshot incl. Oct 2026
- `fu1_coverage_by_month.csv`, `figures/fu1_coverage_by_month.png`
- `fu2_bulk_pairs.csv`, `fu2_bulk_bases.csv`, `panel_fu2_nobulk.parquet`
- `panel_fu3_allbases.parquet`, `panel_fu4_postbreak.parquet`
- Scripts: `fu0_models_full.py`, `fu1_break.py`, `fu2_bulk.py`, `fu3_allbases.py`,
  `fu4_postbreak.py`, `fu5_firstdiff.py`, `fu_common.py`, `step7c_pois_lbfgs.py`
- `panel_t10.*`, `panel_t50.*`, `panel_r1_all_types.parquet` — variants
- `relations.csv` — derivative_id, base_id, relation_type, source
- `coverage_report.csv`, `top30_finetune_bases.csv`, `models_per_month.csv`
- `descriptives_summary.csv`, `new_deriv_distribution.csv`, `total_new_derivatives_per_month.csv`
- `figures/` — hist_new_deriv.png, line_total_new_deriv.png, scatter_logcum_vs_lognew.png
- `regression_table.csv` / `.md`, `robustness_table.csv`
- `filter_audit_log.txt` — every filter step with row counts
- `models_lean.parquet`, `m3_coef_se.npy` — intermediates

## Thesis fill-in batch (2026-10-22)

Tables 4/5/9 (with full regression text output), concentration (top-10 / top-1%
shares, Gini), B/W Figures 1/2/3/E1/E2, Table E1, and Section-6 extensions
(growth outcome, LPM, adapter/quantized panels, text-generation and
top-download-quartile subsamples, power-law tail test, live Hub check of 30
bases; PAFit attempted but not completed — see notes). Full write-up with every
number and all caveats: `THESIS_FILL_NOTES.md`. New files: `table4_*.csv`,
`table5_*.csv`, `months_per_base.csv`, `table9_*.csv/.txt`,
`table9_with_age.csv` (age-augmented variants — NOT the original spec),
`concentration.csv`, `total_finetunes_per_base_*.csv`, `fig*_data.csv`,
`tableE1_top20_bases.csv`, `software_versions.txt`, `extensions/` (incl.
`pafit_edgelist.csv`), `base_meta.parquet`. Scripts: `thesis_fill.py`,
`thesis_ext.py`, `thesis_ext2.py`, `thesis_pafit.R`.

## August-2025 cap checks (2026-10-22, later same day)
Daily counts show the jump starts 2025-08-04 and is spread across the month;
August's total (65,536 = 2^16) is the only exact power of 2 among all 56
months, while Aug rows are evenly spread over files/row groups. The dataset
card is auto-generated YAML with no collection documentation, and the repo's
77 commits all date from 2026-08-09 onward (the history was backfilled in the
initial upload) — no Aug-2025 collection record exists. Details:
`AUG2025_CHECK.md`. Follow-up robustness: M1/M2/M3 without Aug-2025 outcome
rows and M3 from 2025-09 give unchanged conclusions (M3 null); the Aug
cross-base share distribution is indistinguishable from an ordinary month
pair (placebo-checked), and live-Hub sizing on 30 bases puts the Aug
undercount at ~4% vs ~0% for Sep. Details: `CAP_CHECKS.md`, `cap_checks/`.
PAFit was completed with PAFit_oneshot: alpha = 1.034, 95% CI [0.982, 1.086].
