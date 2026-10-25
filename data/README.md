# Raw data

The raw data are the model-card snapshot published on Hugging Face as
[**librarian-bots/model_cards_with_metadata**](https://huggingface.co/datasets/librarian-bots/model_cards_with_metadata)
(one row per model repository: model card text plus Hub metadata such as
`createdAt`, `downloads`, `likes`, `tags`, `pipeline_tag`, `library_name`).

## Exact version used

- Downloaded: **2026-10-07**
- Dataset revision (commit): **`97d2bdca598244788c29f31b22c8e01cf99c61cd`**
  (committed 2026-10-07T03:18:53Z, title "Upload dataset")
- Identification: this is the revision whose five parquet shards match the
  downloaded files **exactly in name, byte size, and SHA-256** (the LFS object
  ids at this revision equal the local checksums below). The neighbouring
  daily revisions do not match.
- Rows in this snapshot: 842,310 models; 5 shards, 1,397,649,643 bytes total.

## Getting the data

Option A — this repository's GitHub Release
[`raw-data-2026-10-07`](https://github.com/violetttttt1/qmss-thesis-hf-open-models/releases/tag/raw-data-2026-10-07)
attaches the five parquet files exactly as downloaded.

Option B — download the same revision from Hugging Face:

```python
from huggingface_hub import snapshot_download

path = snapshot_download(
    repo_id="librarian-bots/model_cards_with_metadata",
    repo_type="dataset",
    revision="97d2bdca598244788c29f31b22c8e01cf99c61cd",  # 2026-10-07 snapshot
    local_dir="data/raw",
)
# shards land in data/raw/data/train-0000X-of-00005.parquet
```

Place the shards where the analysis scripts expect them (see the main
README's reproduction steps; the scripts read `HF_PANEL_DATA`, default
`data/raw`).

## SHA-256 checksums of the shards

```
5e897948df1fc97d09cdbec53fe69f90f50b141c280fc3638f47423364189b60  train-00000-of-00005.parquet  (284,054,631 bytes)
9ec1e5a43d0a386f208dc19cf3a8ec36e85a1cf1a64f45af508b983f778230ed  train-00001-of-00005.parquet  (278,073,451 bytes)
127bc45a0869604bb538fae730b372d33e37a030ac64b6b027fa5d084ae9eef7  train-00002-of-00005.parquet  (277,876,036 bytes)
73a45eeb05a584a142bd59a758139142a24243fdaa9f9e724ff0169e54937fc1  train-00003-of-00005.parquet  (277,917,579 bytes)
e5f7cf7a69f8c496561cd0a0b003415bfb055b84bf9775209ceaf5b31bc0c765  train-00004-of-00005.parquet  (279,727,946 bytes)
```

## License

The dataset's Hugging Face page and dataset card state **no license** (the
card is auto-generated YAML with the feature schema and download configs
only; checked at the revision above and again on 2026-10-22 — the card copy
from that check is in `output/notes/dataset_card_README_live_2026-10-22.md`).
The data are redistributed here for research reproducibility; all rights in
the underlying model cards remain with their respective authors. The MIT
license in this repository covers this project's **code only**.
