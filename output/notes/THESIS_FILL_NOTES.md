# Thesis fill-in batch (2026-10-22)

Same panel and code as before: `panel_main.parquet` — 932 bases, 21,917 base-months,
finetune relations only, derivatives created 2022-03…2026-09. All figures are plain
black and white. Software versions: `software_versions.txt` (Python 3.12.3,
pandas 3.0.6, numpy 2.5.3, scipy 1.18.1, statsmodels 0.15.0, matplotlib 3.11.2,
pyarrow 25.0.1; seed 20261007). Scripts: `scripts/thesis_fill.py`,
`scripts/thesis_ext.py`, `scripts/thesis_ext2.py`.

## 1. Descriptive tables
- `table4_descriptives.csv` — new_deriv mean 6.207 (SD 28.360, min 0, max 1,332);
  cum_prev mean 38.638 (SD 165.558, 0–7,594); log_cum_prev mean 1.860 (SD 1.808, 0–8.935);
  base_age_months mean 17.361 (SD 14.384, 0–54). SD is the sample SD (ddof=1), n=21,917.
- `table5_correlations.csv` — Pearson r: new_deriv~log_cum_prev 0.328 (p≈0);
  new_deriv~base_age 0.015 (p=0.022); log_cum_prev~base_age 0.249 (p≈0).
- `months_per_base.csv` — months per base: mean 23.52, min 1, max 55.

## 2. Main models (Table 9) — `table9_main_models.csv`, full text in `table9_full_output.txt`
Refits reproduce the original Table 9 exactly (M1 0.5499/0.0193; M2 0.7655/0.0602;
M3 −0.0069/0.0412). All three models use all 21,917 rows / 932 bases; no rows are
dropped — the only FE loss is two month dummies (2022-06, 2022-08, months with zero
total new derivatives across panel bases), in both M2 and M3.
- M1 (NB): log-lik = −43,042.31, alpha = 4.599. Wald test of coef = 1: chi2 = 542.01, p ≈ 7e-120 (reject =1).
- M2 (PPML + month FE): pseudo log-lik (Poisson log-lik) = −137,066.79. Wald coef = 1: chi2 = 15.19, p = 9.7e-05 (reject =1).
- M3 (PPML + base + month FE): Poisson log-lik = −81,653.74 (plain fit; clustered SEs via two-step sandwich, as before).
- **base_age — spec flag (important):** the pre-registered M1/M2 contain **no**
  base_age_months control, so there is no age coefficient in the original Table 9.
  Age-augmented variants were fit at your request and saved separately in
  `table9_with_age.csv` (clearly labelled, not a silent spec change):
  M1+age: base_age = −0.0163 (SE 0.0036, p ≈ 7e-06); log_cum_prev = 0.7587 (0.0353).
  M2+age: base_age = −0.0144 (SE 0.0033, p ≈ 1e-05); log_cum_prev = 0.7742 (0.0550).
  Caveat on M1+age: the NB-MLE itself was unstable there (alpha → ~0, log-lik NaN,
  Hessian inversion failed); the NB point estimates (0.7587 / −0.0163) coincide with
  the PPML estimates reported, and SEs are the PPML clustered SEs, per the step-7
  precedent for unstable NB fits.

## 3. Concentration — `concentration.csv`
Totals are finetune derivatives created ≤2026-09 (panel window; 2,988 Oct-2026
relations excluded). Top-1% base count uses ceil(0.01 × n_bases).
- Main 932 bases (136,028 finetunes): top-10 share 21.14%; top-1% (=10 bases, so the
  same set as top-10) share 21.14%; Gini 0.666.
- All 18,371 bases (174,649 finetunes): top-10 share 16.47%; top-1% (184 bases)
  share 56.81%; Gini 0.847.

## 4. Figures (all B/W, PNG in `figures/`, data CSV next to each)
- `fig1_new_finetunes_and_parent_share.png` (+ `fig1_data.csv`): bars = monthly total
  new finetunes in the main panel; dashed line = share of all new models listing a
  parent (any base_model info, from `fu1_coverage_by_month.csv`), second axis,
  2022-03…2026-09 (55 months).
- `fig2_ccdf_total_finetunes.png` (+ `fig2_ccdf_data.csv`): CCDF of total finetunes
  per base, log-log, all 18,371 bases.
- `fig3_coef_plot.png` (+ `fig3_data.csv`): log_cum_prev coefficients for M1/M2/M3
  with 95% CI; reference lines at 0 (solid) and 1 (dashed).
- `figE1_parent_share_by_month.png` (+ `figE1_data.csv`): standalone share series.
- `figE2_hist_new_deriv_log.png` (+ `figE2_data.csv`): histogram of new_deriv with
  log-scale count axis; bins 0,1,2,3,4,5–6,7–9,10–14,15–19,20–29,30–49,50–99,
  100–199,200–499,500–1,999 (last bin holds the max, 1,332).
- `tableE1_top20_bases.csv`: top-20 bases with publisher (the snapshot `author`
  field; for the 3 bases absent from the snapshot — the two meta-llama Instruct
  models and google/gemma-3-270m-it — the org prefix of the base_id, flagged in the
  file) and creation month (base's own createdAt; blank/flagged when not in the
  snapshot). Note: totals here are ≤2026-09, so they are slightly below the earlier
  `top30_finetune_bases.csv`, which counted October 2026 derivatives too
  (e.g. smolvla_base 8,146 here vs 8,194 there).

## 5. Plain `base_model:<id>` tags — how they were classified (from `scripts/step1_relations.py`)
- A tag `base_model:<id>` whose first segment after `base_model:` is NOT one of
  finetune/quantized/adapter/merge is stored with `relation_type = "plain"`.
- Card-YAML fallback relations (models with no base_model tags at all) are also
  stored as `relation_type = "plain"` with `source = "card"`.
- If the same (derivative, base) pair appears both plain and typed in tags, the
  typed row wins and the plain duplicate is dropped (381,906 dropped). Plain is
  therefore "a base was declared, type unknown", never a finetune: plain relations
  do NOT enter the main panel (finetune only). Relations file: 22,907 plain rows
  out of 410,315.
- Caution for the thesis text: an unknown share of plain relations are probably
  finetunes whose authors used the untyped tag — the finetune counts are a lower
  bound in that sense. (Robustness R1, all types pooled, gave the same M3 null.)

## 6. Extensions — `output/extensions/`
- Growth outcome (`ext_growth_lpm.csv`): DV = new_deriv/cum_prev, rows with
  cum_prev ≥ 1 only (14,621 rows, 920 bases; 12 bases drop entirely). OLS,
  clustered SEs: no FE −0.265 (0.025); month FE −0.563 (0.058); base+month FE
  −1.928 (0.223), all p ≈ 0. Negative is expected mechanically once cum_prev is
  the denominator (and, within base, high cum_prev follows high past arrivals);
  report as a ratio-outcome result, not as a level effect.
- LPM (`ext_growth_lpm.csv`): DV = 1[new_deriv > 0] (share = 0.431), OLS with
  base + month FE: log_cum_prev = 0.0083 (SE 0.0060, p = 0.167) — no within-base
  effect on the extensive margin either; consistent with the M3 null.
- Adapters (`ext_adapter_quantized.csv`; panel: 479 bases ≥20 adapter derivatives,
  8,927 rows): M1 0.647*** (PPML — NB unstable, flagged), M2 0.687***,
  M3 −0.095 (SE 0.083, p = 0.256). Same pattern as finetunes.
- Quantized (`ext_adapter_quantized.csv`; 512 bases, 6,676 rows): M1 0.127*
  (NB, converged flag = False, estimates/SEs finite — flag kept), M2 −0.196**
  (p = 0.0014), M3 −0.240*** (SE 0.031, p ≈ 4e-15). Quantized copies behave
  differently: even the between-base association is weak, and within-base it is
  significantly negative.
- Text-generation bases (`ext_text_generation.csv`): of the 932 main bases, 709 are
  in the snapshot; 273 have pipeline_tag == "text-generation" (5,612 rows):
  M1 0.720*** (PPML — NB unstable, flagged), M2 0.816***, M3 −0.071 (SE 0.072,
  p = 0.325). Main story unchanged for LLM bases.
- Top-quartile downloads (`ext_top_quartile_downloads.csv`): downloads quartile
  computed among the 709 in-snapshot main bases (Q3 = 887,612); 178 bases at or
  above Q3, 5,598 rows: M1 0.738*** (NB, converged flag = False), M2 0.740***,
  M3 0.083 (SE 0.049, p = 0.087) — the only subsample where M3 is even marginally
  positive; still not significant at 5%.
- Power-law tail test (`ext_powerlaw.csv`; python `powerlaw` 2.0.0, discrete fit):
  all 18,371 bases — xmin = 1 (so the "tail" is the whole distribution),
  alpha = 1.921 (sigma 0.007), KS D = 0.019, n_tail = 18,371. Likelihood-ratio
  tests: vs lognormal R = −1.12 (p = 0.262, indistinguishable; sign mildly
  favours lognormal); vs exponential R = 20.68 (p ≈ 6e-95, power law strongly
  preferred). Main 932 bases — xmin = 22, alpha = 1.852 (sigma 0.029), KS
  D = 0.032, n_tail = 882: vs lognormal R = −2.44 (p = 0.015, lognormal
  significantly preferred); vs exponential R = 6.16 (p ≈ 7e-10).
  Technical note: `powerlaw` 2.0.0's `.KS()` method is broken upstream
  (NameError); the KS values above are the fitted `D` attribute from the Fit
  object (same quantity, computed during fitting).
- PAFit: **completed via PAFit_oneshot** (`extensions/ext_pafit_oneshot_summary.csv`;
  script `code/thesis_pafit_oneshot.R`). History: the full `joint_estimate`
  (alpha + per-node fitness) ran 35 min and was killed by a runtime restart
  (which also wiped the first R install); per the follow-up instruction, the
  one-snapshot estimator was used instead. Input: the same dated edgelist
  (`extensions/pafit_edgelist.csv`: 177,637 finetune links, 190,128 nodes,
  full snapshot; edge direction derivative → base). PAFit_oneshot ignores
  timestamps and estimates the attachment function nonparametrically from the
  final snapshot (defaults M=10, S=5, loop=5, G=1000; runtime 6,886 s).
  First run (October 2026): alpha = 1.034, 95% CI [0.982, 1.086] —
  statistically indistinguishable from linear preferential attachment
  (alpha = 1). (The package's no-s.d.-correction variant gave 1.30
  [1.22, 1.38].) Reading: the cross-sectional attachment kernel is ~linear in
  current degree — consistent with the strong between-base pattern (M1/M2)
  and the power-law-ish degree distribution; it is a snapshot-level statement
  and does not speak to within-base dynamics, so it complements rather than
  contradicts the M3 null. Housekeeping note: in the October run the estimation completed but the
  wrapper failed while building the summary CSV, so the RDS was not saved and
  those values exist only in pafit_oneshot_stdout.log. The fixed script was
  rerun on 2026-12-07 (R 4.3.3, PAFit 1.2.11, 8,498 s) and saved its output
  directly: alpha = 1.023, 95% CI [0.971, 1.075]; no-s.d. variant 1.321
  [1.241, 1.401]. PAFit_oneshot uses simulated networks, so reruns differ
  slightly even with the same seed. The thesis reports the December run.
- Live Hub check (`ext_live_hub_check30.csv`): 30 main bases sampled with seed
  20261007; counts taken 2026-10-22 via exactly the requested call,
  `HfApi().list_models(filter="base_model:finetune:<id>")`, iterated to
  completion (30/30 succeeded). Result: live counts are usually HIGHER than the
  snapshot counts — median ratio 1.47, mean difference +158. Two forces: (i) 15
  days of new uploads since the 2026-10-07 snapshot; (ii) the snapshot dataset
  only contains models that have model cards, while the live filter counts all
  models. Largest gaps: google-bert/bert-base-multilingual-uncased 97 → 1,836;
  answerdotai/ModernBERT-base 901 → 1,566; unsloth/gemma-3-4b-it-unsloth-bnb-4bit
  489 → 1,122. Three bases went DOWN (deletions/re-tagging dominate):
  facebook/mbart-large-50-one-to-many-mmt 40 → 6; LiquidAI/LFM2-8B-A1B 28 → 25;
  moonshotai/Kimi-K2.6 23 → 19.
  Environment note: the hub client initially failed on every call with
  `InvalidURL: Invalid port ':1]'` — this VM's `no_proxy` contains `[::1]`
  entries that the httpx stack misparses; clearing `NO_PROXY` in the script
  fixed it (same root cause as the earlier `hf` CLI failure).
