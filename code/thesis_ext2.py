#!/usr/bin/env python3
"""Thesis fill-in, Section 6 (part 2): power-law tail test + live Hub check.

- powerlaw package (Alstott et al.) fit on total fine-tunes per base.
- Live check: 30 random main-panel bases (seed 20261007); for each, count current
  Hub models tagged base_model:finetune:<id> via HfApi().list_models(filter=...)
  and compare with our snapshot count.
"""
import os, warnings
from pathlib import Path
warnings.filterwarnings("ignore")

# Workaround (logged): this VM's no_proxy contains [::1] entries that the
# httpx stack inside huggingface_hub misparses (InvalidURL: Invalid port ':1]').
# Clearing NO_PROXY lets HfApi work through the regular proxy. Verified manually.
os.environ["NO_PROXY"] = ""
os.environ["no_proxy"] = ""

import numpy as np
import pandas as pd

SEED = 20261007
rng = np.random.default_rng(SEED)
OUT = Path(os.environ.get("HF_PANEL_OUT", "output"))
LOG = OUT / "filter_audit_log.txt"
EXT = OUT / "extensions"
EXT.mkdir(parents=True, exist_ok=True)

def log(msg):
    with LOG.open("a") as f:
        f.write(msg + "\n")
    print(msg, flush=True)

# ---------------------------------------------------------------- powerlaw
totals_all = pd.read_csv(OUT / "total_finetunes_per_base_all.csv", index_col=0)["total_finetunes"]
totals_main = pd.read_csv(OUT / "total_finetunes_per_base_main.csv", index_col=0)["total_finetunes"]
log(f"EXT powerlaw: all bases n={len(totals_all):,}; main n={len(totals_main):,}")

rows = []
try:
    import powerlaw
    log(f"EXT powerlaw: package version={powerlaw.__version__ if hasattr(powerlaw, '__version__') else 'n/a'}")
    for label, series in [("all_18371", totals_all), ("main_932", totals_main)]:
        fit = powerlaw.Fit(series.values.astype(float), discrete=True, verbose=False)
        r_ln, p_ln = fit.distribution_compare("power_law", "lognormal",
                                              normalized_ratio=True)
        r_ex, p_ex = fit.distribution_compare("power_law", "exponential",
                                               normalized_ratio=True)
        # NOTE: powerlaw 2.0.0's .KS() method is broken upstream (bare-name call
        # to compute_distance_metrics -> NameError). Use the fitted D attribute
        # (KS distance at the fitted xmin, set during Fit) instead.
        ks_d = getattr(fit.power_law, "D", np.nan)
        rows.append({
            "sample": label, "n": len(series),
            "xmin": fit.power_law.xmin, "alpha": fit.power_law.alpha,
            "sigma": fit.power_law.sigma if hasattr(fit.power_law, "sigma") else np.nan,
            "ks_distance": ks_d,
            "n_tail": int((series.values >= fit.power_law.xmin).sum()),
            "loglik_ratio_vs_lognormal": r_ln, "p_vs_lognormal": p_ln,
            "loglik_ratio_vs_exponential": r_ex, "p_vs_exponential": p_ex,
        })
        log(f"EXT powerlaw {label}: xmin={fit.power_law.xmin} alpha={fit.power_law.alpha:.4f} "
            f"R_lognormal={r_ln:.3f} (p={p_ln:.3g}), R_exp={r_ex:.3f} (p={p_ex:.3g})")
except Exception as e:
    log(f"EXT powerlaw FAILED: {type(e).__name__}: {e}")
pd.DataFrame(rows).to_csv(EXT / "ext_powerlaw.csv", index=False)

# ---------------------------------------------------------------- live Hub check
import huggingface_hub
log(f"EXT hub: huggingface_hub version={huggingface_hub.__version__}")
from huggingface_hub import HfApi
api = HfApi()
main_bases = sorted(totals_main.index.tolist())
sample = sorted(rng.choice(main_bases, size=30, replace=False).tolist())
log(f"EXT hub: sampled 30 bases (seed {SEED})")
out_rows = []
for base in sample:
    ours = int(totals_main.loc[base])
    try:
        live = len(list(api.list_models(filter=f"base_model:finetune:{base}")))
        err = ""
    except Exception as e:
        live, err = np.nan, f"{type(e).__name__}: {e}"
    out_rows.append({"base_id": base, "snapshot_finetune_count": ours,
                     "live_hub_finetune_count": live,
                     "difference_live_minus_snapshot":
                         (live - ours) if live == live else np.nan,
                     "ratio_live_over_snapshot":
                         (live / ours) if live == live and ours else np.nan,
                     "error": err})
    log(f"EXT hub: {base}: snapshot={ours}, live={live}")
hub = pd.DataFrame(out_rows)
hub.to_csv(EXT / "ext_live_hub_check30.csv", index=False)
ok = hub[hub["error"] == ""]
if len(ok):
    log(f"EXT hub: completed {len(ok)}/30; mean diff={ok['difference_live_minus_snapshot'].mean():.2f}, "
        f"median ratio={ok['ratio_live_over_snapshot'].median():.3f}")
log("EXT batch part 2 done (powerlaw, live Hub check).")
