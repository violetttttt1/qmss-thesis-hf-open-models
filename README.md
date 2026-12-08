# Do Popular Open-Weight Models Get More Popular?

**Rich-get-richer (Matthew-effect) dynamics among open-weight base models on
Hugging Face — a monthly panel study.**

This repository contains the code and results of a master's thesis project
(QMSS). Using a snapshot of every model card on the Hugging Face Hub
(`librarian-bots/model_cards_with_metadata`, 842,310 models, downloaded
2026-10-07 at a pinned revision — see `data/README.md`), the project parses
declared `base_model` relations from model tags (410,315 relations;
398,399 derivatives of 50,856 bases), builds a monthly base-model panel
(2022-03…2026-09; main sample: 932 bases with ≥ 20 direct fine-tunes,
21,917 base-months), and asks whether a base model's accumulated stock of
fine-tunes predicts its inflow of new fine-tunes the next month. Headline
finding: a strong **between-base** Matthew pattern (Negative Binomial
coefficient on log cumulative stock ≈ 0.55, IRR ≈ 1.73; PPML with month
fixed effects ≈ 0.77) that **disappears within base over time** (PPML with
base and month fixed effects ≈ −0.01, n.s.) — the pattern is driven by
persistent heterogeneity between bases, not by cumulative advantage within
a base. A one-snapshot PAFit estimate of the attachment kernel gives an
exponent of 1.034 (95% CI [0.982, 1.086]), indistinguishable from linear
preferential attachment.

## Repository layout

```
code/            all analysis scripts (Python + R)
output/tables/   CSV tables (incl. extensions/ and cap_checks/ subfolders)
output/figures/  PNG figures, plain black and white
output/notes/    analysis notes (.md) written during the project
output/logs/     run logs, the filter audit log, software_versions.txt
data/README.md   how to obtain the raw data (pinned revision + checksums)
```

## Reproducing

Software versions are pinned in `output/logs/software_versions.txt`
(Python 3.12.3; pandas 3.0.6, numpy 2.5.3, scipy 1.18.1, statsmodels 0.15.0,
matplotlib 3.11.2, pyarrow 25.0.1, huggingface_hub 2.1.1, powerlaw 2.0.0;
R 4.3.3 with PAFit 1.2.11 for the attachment-function estimate).
Random seed throughout: `20261007`.

```bash
pip install -r requirements.txt
# 1. raw data -> data/raw/  (see data/README.md), then point the scripts at it:
export HF_PANEL_DATA=data/raw HF_PANEL_OUT=output_work
# 2. main pipeline, in order:
python code/step0_inspect.py        # snapshot sanity checks
python code/step1_relations.py      # parse base_model relations -> relations.csv
python code/step2_coverage.py       # tag coverage report
python code/step3_dates.py          # createdAt / month checks
python code/step4_panel.py          # build the monthly panels
python code/step5_descriptives.py   # descriptive figures/tables
python code/step6b_m3_main.py       # main M3 fit -> m3_coef_se.npy (must run before step 6)
python code/step6_models.py         # M1 (NB), M2 (PPML + month FE), M3 (PPML + base + month FE)
python code/fe_variance_decomp.py   # variation left in log past fine-tunes after base + month FE (Section 4.4)
python code/step7_robustness.py     # robustness M1/M2; with 8 GB RAM it stops at M3, then run:
python code/step7a_light.py         # M1/M2 for any variant step 7 did not reach
python code/step7b_m3.py R3_threshold_50 && python code/step7b_m3.py R4_drop_top5 && python code/step7b_m3.py R5_drop_first3mo
python code/step7c_pois_lbfgs.py R1_all_types_t20 && python code/step7c_pois_lbfgs.py R2_threshold_10
python code/step7d_m1_fallback.py   # PPML for M1 where the Negative Binomial is unstable
# 3. follow-ups (shared helpers in fu_common.py):
python code/fu0_models_full.py && python code/aug2025_checks.py && python code/fu1_break.py && python code/fu2_bulk.py \
  && python code/fu3_allbases.py && python code/fu4_postbreak.py && python code/fu5_firstdiff.py
# 4. thesis fill-in batch and extensions:
python code/thesis_fill.py          # Tables 4/5/9, concentration, Figures 1-3/E1/E2
python code/thesis_ext.py && python code/thesis_ext2.py   # extensions, power-law, live-Hub check
python code/caps_check.py && python code/caps_hub.py      # August-2025 cap checks (caps_hub calls the live Hub API)
Rscript code/thesis_pafit_oneshot.R # PAFit_oneshot attachment exponent (needs R + PAFit, about 2 hours)
# 5. final thesis figures (reads only output/tables, no raw data needed):
python code/thesis_figures.py       # Figures 1, 2, E1-E4 as they appear in the thesis -> output/figures/thesis/
```

Note: the scripts in steps 1 to 4 write every output into one flat folder
(`HF_PANEL_OUT`). In this repository the same files were sorted into
`output/tables/`, `output/figures/` and `output/logs/` for easier browsing.

Row counts after every filter step are logged in
`output/logs/filter_audit_log.txt`. Three items that were first computed
inline now have their own scripts: the August 2025 checks
(`code/aug2025_checks.py`), the fixed-effects variance decomposition
(`code/fe_variance_decomp.py`) and the placebo correlation for Figure E3
(`code/thesis_figures.py`).

### Reproduction check (2026-12-06)

The pipeline was rerun from the five raw shards of release
`raw-data-2026-10-07` (all SHA-256 checksums match `data/README.md`) with the
pinned package versions in `requirements.txt`. `relations.csv` and
`panel_main.csv` were rebuilt identically, the main models M1 to M3 matched
`regression_table.csv`, and the August 2025 tables and the fixed-effects
variance decomposition matched byte for byte. Three M3 estimates on the
largest panels had been fitted with an L-BFGS optimizer that stopped early.
They were refitted with an exact solver (`fu_common.ppml_two_way_fe`) and
corrected in the tables: all 18,371 bases −0.045 (p = .26, was −0.021),
all derivative types −0.053 (p = .16, was −0.055), cutoff 10 −0.029
(p = .47, unchanged). None is significant, so no conclusion changes. See
`output/logs/reproduction_check_2026-12-06.txt` for the full comparison.

## Which script makes which table / figure

Numbers follow the final thesis.

| Thesis output | File(s) | Script |
|---|---|---|
| Table 2 (snapshot to panel steps) | `output/logs/filter_audit_log.txt` | `code/step1_relations.py` … `step4_panel.py` |
| Table 4 (descriptives) | `output/tables/table4_descriptives.csv` | `code/thesis_fill.py` |
| Table 5 (correlations) | `output/tables/table5_correlations.csv` | `code/thesis_fill.py` |
| Table 8 (main models M1–M3) | `output/tables/regression_table.csv`, `table9_main_models.csv`, `output/logs/table9_full_output.txt` | `code/step6b_m3_main.py`, `code/step6_models.py`, `code/thesis_fill.py` (fit statistics) |
| Table 9 (M1, M2 with base age) | `output/tables/table9_with_age.csv` | `code/thesis_fill.py` |
| Table 10 (robustness): bulk uploads, all bases, post-break | `output/tables/followup_regression_table.csv` | `code/fu2_bulk.py`, `fu3_allbases.py`, `fu4_postbreak.py` |
| Table 10 (robustness): cutoffs 10 / 50, drop top 5, drop first 3 months, all derivative types | `output/tables/robustness_table.csv` | `code/step7_robustness.py`, `step7a_light.py`, `step7b_m3.py`, `step7c_pois_lbfgs.py`, `step7d_m1_fallback.py` |
| Table 10 (robustness): drop August 2025, from September 2025 | `output/tables/cap_checks/drop_aug2025_models.csv`, `m3_from_sep2025.csv` | `code/caps_check.py` |
| Table 11 (further analyses) | `output/tables/extensions/ext_*.csv` | `code/thesis_ext.py`, `code/thesis_ext2.py` |
| Concentration (top 10, top 1%, Gini; Section 5.1) | `output/tables/concentration.csv` | `code/thesis_fill.py` |
| Power-law fit (Section 5.1) | `output/tables/extensions/ext_powerlaw.csv` | `code/thesis_ext2.py` |
| Variation left for M3 (R² = 0.86; Section 4.4) | `output/tables/fe_variance_decomp.csv` | `code/fe_variance_decomp.py` |
| PAFit exponent (Section 5.5) | `output/tables/extensions/ext_pafit_oneshot_summary.csv`, `output/logs/pafit_oneshot_stdout.log` | `code/thesis_pafit_oneshot.R` |
| August 2025 checks (Section 3.7) | `output/tables/aug2025_daily_counts.csv`, `monthly_totals_pow2_check.csv`, `aug2025_file_rowgroup.csv` | `code/aug2025_checks.py` |
| August 2025 cap: share correlations and placebo (Section 5.4) | `output/tables/cap_checks/cap_share_correlations.csv`, `cap_placebo_sep_oct.csv` | `code/caps_check.py`, `code/thesis_figures.py` |
| August 2025 cap: live-Hub sizing (Section 5.4) | `output/tables/cap_checks/hub_cap_sizing_*.csv` | `code/caps_hub.py` (calls the live Hub API) |
| Table E1 (top 20 bases) | `output/tables/tableE1_top20_bases.csv` | `code/thesis_fill.py` |
| Table E2 (live-Hub check, 30 bases) | `output/tables/extensions/ext_live_hub_check30.csv` | `code/thesis_ext2.py` (calls the live Hub API) |
| Figure 1 | `output/figures/thesis/figure1_finetunes_and_parent_share.png` | `code/thesis_figures.py` |
| Figure 2 | `output/figures/thesis/figure2_coefficients.png` | `code/thesis_figures.py` |
| Figure E1 | `output/figures/thesis/figureE1_models_per_month.png` | `code/thesis_figures.py` |
| Figure E2 | `output/figures/thesis/figureE2_histogram.png` | `code/thesis_figures.py` |
| Figure E3 | `output/figures/thesis/figureE3_cap_share_scatter.png` | `code/thesis_figures.py` |
| Figure E4 | `output/figures/thesis/figureE4_ccdf.png` | `code/thesis_figures.py` |
| Parsed relations (all types) | `output/tables/relations.csv` | `code/step1_relations.py` |
| Main panel | `output/tables/panel_main.csv` | `code/step4_panel.py` |

The PNGs directly under `output/figures/` are earlier working versions with
the old figure numbers. The versions used in the thesis are in
`output/figures/thesis/`.

Figure data CSVs sit next to the tables with matching names
(`fig1_data.csv`, `fig2_ccdf_data.csv`, …). The full narrative is in
`output/notes/` (`original_output_readme.md`, `THESIS_FILL_NOTES.md`,
`AUG2025_CHECK.md`, `CAP_CHECKS.md`).

## Known data issues

1. **August 2025 looks capped in the snapshot.** The snapshot's total model
   count for 2025-08 is exactly 65,536 = 2^16 — the only exact power of two
   among all 56 months — and the daily counts jump to a new level on
   2025-08-04. Follow-up checks (`output/notes/CAP_CHECKS.md`) show the cap
   does not drive any result: excluding August 2025 as an outcome month and
   re-running M1–M3 leaves every conclusion unchanged, the cross-base
   distribution of August fine-tunes is indistinguishable from an ordinary
   month pair (placebo-checked), and live-Hub counts put the August
   fine-tune shortfall at ~4% vs ~0% for September. Treat *total creation
   levels* for August 2025 as censored; panel estimates are unaffected.
2. **"Plain" links are excluded, so fine-tune counts are a lower bound.**
   Relations whose type could not be determined (a `base_model:` tag with no
   finetune/quantized/adapter/merge qualifier, or a card-YAML declaration
   only) are stored as `relation_type = "plain"` (22,907 links) and never
   enter the fine-tune panel.
3. **PAFit was run with `PAFit_oneshot` only** — the nonparametric
   attachment-function estimator for a single snapshot (alpha = 1.023, 95%
   CI [0.971, 1.076]). It does **not** estimate node fitness; the joint
   temporal estimator did not complete at this network size (190,128 nodes).
   The script was rerun on 2026-12-07 with R 4.3.3 and PAFit 1.2.11 (8,498 s) and
   saved its output directly: alpha = 1.023 (95% CI 0.971, 1.076); no-SD variant
   1.321 (1.24, 1.40). PAFit_oneshot uses simulated networks, so reruns differ
   slightly even with the same seed; the October 2026 run (log only) gave 1.034
   (0.982, 1.086). The thesis reports the December run.
4. **The snapshot only contains models with model cards** (that is what the
   source dataset collects). Live-Hub fine-tune counts for the same bases
   are typically higher (median ratio 1.47 in a 30-base check).

## What is not in this repository

- **Raw parquet shards** — distributed via the GitHub Release
  `raw-data-2026-10-07` (see `data/README.md`); GitHub also blocks files
  over 100 MB in git.
- **Derived parquet intermediates** (`models_full.parquet`,
  `models_lean.parquet`, `base_meta.parquet`, `panel_*.parquet`,
  `extensions/panel_*.parquet`) and `m3_coef_se.npy` — regenerable from the
  code above; the panels are additionally included as CSV in
  `output/tables/`.
- Virtual environments, caches (`__pycache__`), and the packaged `.zip`
  archives of the outputs.
- Three uploader-chosen model names in the data contain strings shaped
  like Hugging Face tokens (`<author>/hf_…` — third parties' public repo
  names in the snapshot, not credentials of this project). The pre-commit
  secret scan flagged them on 2026-10-23; they were **kept as-is** by the
  author's decision on 2026-10-25 (public data). The repository was made
  public on 2026-12-06; these strings are public Hugging Face model names,
  not credentials of this project.
  See `output/logs/secret_scan_note.txt`.

## License

Code: MIT (see `LICENSE`). The raw data come from
`librarian-bots/model_cards_with_metadata` on Hugging Face, whose dataset
card states no license; see `data/README.md`.
