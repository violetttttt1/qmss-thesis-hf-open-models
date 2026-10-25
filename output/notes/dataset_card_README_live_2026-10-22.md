---
dataset_info:
  features:
  - name: modelId
    dtype: large_string
  - name: author
    dtype: large_string
  - name: last_modified
    dtype: large_string
  - name: downloads
    dtype: int64
  - name: likes
    dtype: int64
  - name: library_name
    dtype: large_string
  - name: tags
    large_list: large_string
  - name: pipeline_tag
    dtype: large_string
  - name: createdAt
    dtype: large_string
  - name: card
    dtype: large_string
  splits:
  - name: train
    num_bytes: 3864718325
    num_examples: 883040
  download_size: 1507510464
  dataset_size: 3864718325
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*
---
