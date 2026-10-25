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
python code/step6_models.py         # M1 (NB), M2 (PPML + month FE), M3 (PPML + base + month FE)
python code/step7_robustness.py     # robustness (helpers: step7a_light.py, step7b_m3.py, step7c_pois_lbfgs.py)
# 3. follow-ups (shared helpers in fu_common.py):
python code/fu0_models_full.py && python code/fu1_break.py && python code/fu2_bulk.py \
  && python code/fu3_allbases.py && python code/fu4_postbreak.py && python code/fu5_firstdiff.py
# 4. thesis fill-in batch and extensions:
python code/thesis_fill.py          # Tables 4/5/9, concentration, Figures 1-3/E1/E2
python code/thesis_ext.py && python code/thesis_ext2.py   # extensions, power-law, live-Hub check
python code/caps_check.py && python code/caps_hub.py      # August-2025 cap checks
Rscript code/thesis_pafit_oneshot.R # PAFit_oneshot attachment exponent (needs R + PAFit)
```

Row counts after every filter step are logged in
`output/logs/filter_audit_log.txt`. Two small items were computed inline
rather than by a saved script and are documented in their notes: the
August-2025 daily-count checks (`output/notes/AUG2025_CHECK.md`) and the
fixed-effects variance decomposition (`output/tables/fe_variance_decomp.csv`,
2026-10-23).

## Which script makes which table / figure

| Thesis output | File(s) | Script |
|---|---|---|
| Main models M1–M3 | `output/tables/regression_table.csv` (`.md`) | `code/step6_models.py` |
| Robustness (thresholds, all relation types) | `output/tables/robustness_table.csv` | `code/step7_robustness.py` |
| Follow-up checks FU1–FU5 | `output/tables/followup_regression_table.csv` (`.md`) | `code/fu1_break.py` … `fu5_firstdiff.py` |
| Table 4 (descriptives) | `output/tables/table4_descriptives.csv` | `code/thesis_fill.py` |
| Table 5 (correlations) | `output/tables/table5_correlations.csv` | `code/thesis_fill.py` |
| Table 9 (model fit statistics) | `output/tables/table9_main_models.csv`, `output/logs/table9_full_output.txt` | `code/thesis_fill.py` |
| Table 9 + age-augmented variants | `output/tables/table9_with_age.csv` | `code/thesis_fill.py` |
| Concentration (top-10 / top-1% / Gini) | `output/tables/concentration.csv` | `code/thesis_fill.py` |
| Table E1 (top-20 bases) | `output/tables/tableE1_top20_bases.csv` | `code/thesis_fill.py` |
| Figure 1 (new fine-tunes + parent share) | `output/figures/fig1_new_finetunes_and_parent_share.png` | `code/thesis_fill.py` |
| Figure 2 (CCDF of total fine-tunes) | `output/figures/fig2_ccdf_total_finetunes.png` | `code/thesis_fill.py` |
| Figure 3 (coefficient plot M1–M3) | `output/figures/fig3_coef_plot.png` | `code/thesis_fill.py` |
| Figures E1 / E2 (parent share; histogram) | `output/figures/figE1_parent_share_by_month.png`, `figE2_hist_new_deriv_log.png` | `code/thesis_fill.py` |
| Extensions (growth DV, LPM, adapters, quantized, text-generation, top-download quartile) | `output/tables/extensions/ext_*.csv` | `code/thesis_ext.py`, `code/thesis_ext2.py` |
| Power-law fit | `output/tables/extensions/ext_powerlaw.csv` | `code/thesis_ext2.py` |
| Live-Hub check (30 bases) | `output/tables/extensions/ext_live_hub_check30.csv` | `code/thesis_ext2.py` |
| PAFit attachment exponent | `output/tables/extensions/ext_pafit_oneshot_summary.csv` | `code/thesis_pafit_oneshot.R` |
| August-2025 cap: regressions | `output/tables/cap_checks/drop_aug2025_models.csv`, `m3_from_sep2025.csv` | `code/caps_check.py` |
| August-2025 cap: share correlation + scatter | `output/tables/cap_checks/cap_share_correlations.csv`, `output/figures/fig_cap_aug_share_scatter.png` | `code/caps_check.py` |
| August-2025 cap: live-Hub sizing | `output/tables/cap_checks/hub_cap_sizing_*.csv` | `code/caps_hub.py` |
| Parsed relations (all types) | `output/tables/relations.csv` | `code/step1_relations.py` |
| Main panel | `output/tables/panel_main.csv` | `code/step4_panel.py` |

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
   attachment-function estimator for a single snapshot (alpha = 1.034, 95%
   CI [0.982, 1.086]). It does **not** estimate node fitness; the joint
   temporal estimator did not complete at this network size (190,128 nodes).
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
  author's decision on 2026-10-25 (public data; repository is private).
  See `output/logs/secret_scan_note.txt`.

## License

Code: MIT (see `LICENSE`). The raw data come from
`librarian-bots/model_cards_with_metadata` on Hugging Face, whose dataset
card states no license; see `data/README.md`.
