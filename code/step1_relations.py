#!/usr/bin/env python3
"""Step 1: Parse base-model relations from `tags`, with YAML fallback from `card`.

Rules:
- tags patterns: base_model:finetune:<id>, base_model:quantized:<id>,
  base_model:adapter:<id>, base_model:merge:<id>, and plain base_model:<id>.
- If a model's tags contain no base_model entries at all, fall back to the
  YAML front matter of `card` (field `base_model`, string or list).
- Merge relations may list multiple bases -> one row per base.
- If the same (derivative, base) pair appears both plain and typed in tags,
  keep the typed row (drop the plain duplicate). Logged.
- Drop self-loops (derivative_id == base_id). Logged.
Output: output/relations.csv (derivative_id, base_id, relation_type, source)
"""
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20261007
DATA = Path(os.environ.get("HF_PANEL_DATA", "data/raw"))
OUT = Path(os.environ.get("HF_PANEL_OUT", "output"))
LOG = OUT / "filter_audit_log.txt"
np.random.seed(SEED)

TYPED = {"finetune", "quantized", "adapter", "merge"}


def log(msg: str):
    with LOG.open("a") as f:
        f.write(msg + "\n")
    print(msg)


def load_frame() -> pd.DataFrame:
    files = sorted(DATA.glob("train-*.parquet"))
    df = pd.concat(
        [pd.read_parquet(f, columns=["modelId", "tags", "createdAt"]) for f in files],
        ignore_index=True,
    )
    log(f"Step 1: loaded {len(df):,} rows (modelId, tags, createdAt)")
    return df


def parse_tags(df: pd.DataFrame) -> pd.DataFrame:
    """Vectorized parse of tags -> long relation rows."""
    df = df.reset_index(drop=True)
    df["_row"] = np.arange(len(df))
    tags = df["tags"]
    # normalize tags to list-of-str
    expl = tags.explode()
    expl = expl[expl.notna()]
    mask = expl.str.startswith("base_model:", na=False)
    bm = expl[mask]
    log(f"Step 1: base_model tag entries found = {len(bm):,}")
    if len(bm) == 0:
        return pd.DataFrame(columns=["derivative_id", "base_id", "relation_type"])

    rest = bm.str[len("base_model:"):]
    # typed if prefix before first ':' is a known type
    head = rest.str.split(":", n=1).str[0]
    is_typed = head.isin(TYPED)
    relation_type = np.where(is_typed, head, "plain")
    base_id = np.where(
        is_typed,
        rest.str.split(":", n=1).str[1],
        rest,
    )
    rows = df.loc[bm.index]
    rel = pd.DataFrame(
        {
            "derivative_id": rows["modelId"].to_numpy(),
            "base_id": pd.Series(base_id, index=bm.index).str.strip(),
            "relation_type": relation_type,
        },
        index=bm.index,
    )
    rel = rel[rel["base_id"].ne("") & rel["base_id"].notna()]
    return rel.reset_index(drop=True)


def dedupe_tags(rel: pd.DataFrame) -> pd.DataFrame:
    """Same (derivative, base) in plain and typed -> keep typed."""
    rank = rel["relation_type"].map(lambda t: 1 if t == "plain" else 0)
    rel = rel.assign(_rank=rank).sort_values(["derivative_id", "base_id", "_rank"])
    before = len(rel)
    rel = rel.drop_duplicates(["derivative_id", "base_id"], keep="first")
    log(f"Step 1: dropped {before - len(rel):,} plain duplicates of typed relations")
    n_self = int((rel["derivative_id"] == rel["base_id"]).sum())
    if n_self:
        rel = rel[rel["derivative_id"] != rel["base_id"]]
        log(f"Step 1: dropped {n_self:,} self-loops")
    return rel.drop(columns=["_rank"]).reset_index(drop=True)


def yaml_fallback(df: pd.DataFrame, covered: set) -> pd.DataFrame:
    """For models with no base_model tags, parse `base_model` from card YAML."""
    need = df.loc[~df["modelId"].isin(covered), ["modelId"]].copy()
    log(f"Step 1: models needing card fallback = {len(need):,}")
    if len(need) == 0:
        return pd.DataFrame(columns=["derivative_id", "base_id", "relation_type"])

    import yaml  # pyyaml; available via statsmodels dep? import lazily

    files = sorted(DATA.glob("train-*.parquet"))
    need_set = set(need["modelId"])
    out_rows = []
    n_ok = n_fail = n_none = 0
    fm_re = re.compile(r"^---\s*\n(.*?)\n---\s*$", re.S | re.M)
    n_cards_loaded = 0
    for f in files:  # shard by shard, keep memory flat
        cards = pd.read_parquet(f, columns=["modelId", "card"])
        cards = cards[cards["modelId"].isin(need_set)]
        n_cards_loaded += len(cards)
        for mid, card in cards.itertuples(index=False):
            if not isinstance(card, str):
                n_none += 1
                continue
            m = fm_re.search(card)
            if not m:
                n_none += 1
                continue
            try:
                meta = yaml.safe_load(m.group(1)) or {}
            except Exception:
                n_fail += 1
                continue
            if not isinstance(meta, dict):
                n_fail += 1
                continue
            bv = meta.get("base_model")
            if bv is None:
                n_none += 1
                continue
            n_ok += 1
            vals = bv if isinstance(bv, list) else [bv]
            for v in vals:
                if isinstance(v, str) and v.strip():
                    out_rows.append((mid, v.strip(), "plain"))
    log(
        f"Step 1: card fallback -> models with base_model={n_ok:,}, "
        f"no base_model={n_none:,}, yaml parse failures={n_fail:,}"
    )
    rel = pd.DataFrame(out_rows, columns=["derivative_id", "base_id", "relation_type"])
    if len(rel):
        rel = rel[rel["derivative_id"] != rel["base_id"]]
    return rel.reset_index(drop=True)


def main():
    df = load_frame()
    rel_tags = dedupe_tags(parse_tags(df))
    rel_tags["source"] = "tags"

    covered = set(rel_tags["derivative_id"].unique())
    rel_card = yaml_fallback(df, covered)
    if len(rel_card):
        rel_card["source"] = "card"
        rel = pd.concat([rel_tags, rel_card], ignore_index=True)
        # final dedupe across sources (prefer tags)
        rel["_s"] = rel["source"].map({"tags": 0, "card": 1})
        rel = rel.sort_values(["derivative_id", "base_id", "_s"]).drop_duplicates(
            ["derivative_id", "base_id"], keep="first"
        ).drop(columns=["_s"])
    else:
        rel = rel_tags
    rel = rel.sort_values(["derivative_id", "base_id", "relation_type"]).reset_index(drop=True)

    OUT.mkdir(parents=True, exist_ok=True)
    rel.to_csv(OUT / "relations.csv", index=False)
    log(f"Step 1: relations rows = {len(rel):,}")
    log(f"Step 1: unique derivatives = {rel['derivative_id'].nunique():,}, "
        f"unique bases = {rel['base_id'].nunique():,}")
    log("Step 1: rows by relation_type:")
    for t, c in rel["relation_type"].value_counts().items():
        log(f"    {t}: {c:,}")
    # save lean model frame for later steps
    df[["modelId", "createdAt"]].to_parquet(OUT / "models_lean.parquet", index=False)
    log("Step 1: wrote relations.csv + models_lean.parquet")


if __name__ == "__main__":
    main()
