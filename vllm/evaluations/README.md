# TileSparse Evaluations

This directory reproduces the experiments in *TileSparse: Arithmetic-Intensity-Aware
Sparse Attention for Compute-Bound LLM Decoding*. Each evaluation drives
DeepSeek-V3-0324 through the `TILESPARSE_MLA` attention backend and
compares Full Attention, K-only sparsity (ArkVale/Quest-style), and TileSparse's
Tiered QK 2D Sparsity.

> Two attention implementations, by design (see the root README):
> the vLLM serving backend used here is the **accuracy path** — it computes the
> full QK matrix and masks unselected entries, so it reproduces the paper's
> accuracy numbers but does not itself speed up serving. The **performance path**
> — the true per-head page-list Flash-decode kernel behind the paper's latency
> numbers — lives in [`attention_latency/`](attention_latency/).

## Directory ↔ paper figure map

| Directory | Paper figures | What it runs |
|---|---|---|
| [`llm_generator/`](llm_generator/) | — | Shared core: wraps vLLM `AsyncLLM`, sets the backend env vars, and writes the sparse-config JSON that the backend hot-reloads. Every pipeline builds on this. |
| [`attention_dump/`](attention_dump/) | Fig. 3 (attention-weight heatmaps) | `dump_v3.py` collects per-layer attention scores with `ATTENTION_DUMP=1`. |
| [`attention_latency/`](attention_latency/) | Fig. 4 (roofline validation), Fig. 9 (end-to-end latency) | `run_benchmark.py` (dense MLA roofline); `run_benchmark_sparse_{ruler,longbench}.py` (dense vs K-only vs QK-sparse). Uses the standalone efficient kernel under `utils/attention_ops/`. |
| [`ruler/`](ruler/) | Fig. 5 (NIAH), Fig. 6 (CWE/FWE/VT), Fig. 10 (Tiered ablation) | `final.py` (NIAH), `cwe.py` (global-stat tasks), `ablate.py` (critical×ambient grid at fixed budget). |
| [`longbench/`](longbench/) | Fig. 7 (LongBench accuracy), Fig. 8 (budget efficiency) | `final.py` (21 datasets, Full + K-sparse + dynamic QK-sparse). |
| [`dynamic_latency/`](dynamic_latency/) | Fig. 9 (AutoTuner overhead) | `test_dynamic_sparse_latency.py` times candidate generation/evaluation. |

Baselines (paper appendix, StreamingLLM / Quest) are the `supplementary_quest.py`
and `supplementary_streaming.py` entrypoints in `ruler/` and `longbench/`.

The single-model `dsv3.py` files are exploratory debug harnesses superseded by
`final.py`; they are handy for quick validation but are not the paper's data
source.

## Reproduction

All commands run from the repository root. Model weights are fetched by HF id and
cached in `HF_HOME`.

```bash
# 1. Environment (uv + Python 3.12 + VLLM_USE_PRECOMPILED)
bash scripts/environment/init_venv.sh
source .venv/bin/activate

# 2. Data + weights
bash scripts/environment/download_dsv3.sh
bash scripts/environment/download_longbench.sh  # -> $HOME/dataset/longbench
bash scripts/environment/download_ruler.sh      # -> $HOME/dataset/ruler

# 3. Main accuracy experiments
bash scripts/evaluations/all.sh         # Fig. 5, 7, 8, 10 (longbench+ruler final, ruler ablate)
bash scripts/evaluations/ruler_cwe.sh   # Fig. 6 (CWE/FWE/VT), run separately

# 4. Baselines (Fig. appendix)
bash scripts/evaluations/supplementary.sh

# 5. Latency (Fig. 4, 9) and AutoTuner overhead
python evaluations/attention_latency/run_benchmark.py
python evaluations/attention_latency/run_benchmark_sparse_longbench.py
python evaluations/attention_latency/run_benchmark_sparse_ruler.py
python evaluations/dynamic_latency/test_dynamic_sparse_latency.py

# 6. Attention heatmap data (Fig. 3)
ATTENTION_DUMP=1 python evaluations/attention_dump/dump_v3.py
```

### Hardware

- Reference GPU is the **NVIDIA A100** (ridge point `τ_hw = 156`); the AutoTuner's
  Ambient-Tier head budgets `{80, 96, 112}` satisfy the A100 MLA efficiency
  constraint `h ≥ τ_hw·m_kv/2 = 78` (paper Eq. (3)).
- **DeepSeek-V3-0324** runs need 8×141 GB with `data_parallel_size=8`. Accuracy is
  GPU-independent, so it can be evaluated on a single H200 node; latency is
  reported on A100 with vLLM v0.13.0.

## Configuration knobs

The sparse method is parameterized (see `llm_generator/generation_config.py`):

| Field | Paper symbol | Meaning |
|---|---|---|
| `token_budget` | compute budget `B` | total compute-entry budget |
| `key_top_count` | page budget `N_p` | pages kept overall |
| `critical_top_count` | Critical Tier (α pages) | pages computed with **all** query heads |
| `ambient_head_count` | Ambient Tier heads `h` | query heads used for the remaining pages |
| `dynamic_sparse_*` | Tiered QK 2D Sparsity + AutoTuner | online tier/head search |

K-only baselines (ArkVale/Quest) are expressed as configs with
`critical_top_count == key_top_count` (all kept pages use all heads).
