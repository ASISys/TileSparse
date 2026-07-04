# Vendored from THUDM/LongBench

The files in this directory are vendored from the official LongBench benchmark:

- Source: https://github.com/THUDM/LongBench
- License: MIT

Only the pieces the TileSparse evaluation actually uses are kept:

- `metrics.py` — the official per-task scoring functions (imported by
  `evaluations/longbench/utils/post_processor.py`).
- `config/dataset2prompt.json`, `config/dataset2maxlen.json` — the per-dataset
  prompt templates and max generation lengths.

The upstream `pred.py`, `eval.py`, `longbench.sh`, and the `model2*.json`
configs were removed because they are unused here.
