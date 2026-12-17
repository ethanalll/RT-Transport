# RT-Transport (`RT-Transport/`)

RT-Transport uses full attention with stage-specific SO(4) key rotations for relational data. The experiment runner supports RelRel pretraining, distributed training, checkpoint resume and RelBench forecasting.

## Scope & Repository Boundaries

- **This repo owns**: RT-Transport preprocessing (`DATA/synthetic/pre/`, `DATA/relbench/pre/forecast-v1/`), model training/resume, evaluation, and run summaries (`DATA/runs/`).
- **Synthetic corpus generation** lives in the sibling `../relrel/` repo (`DATA/synthetic/raw/` and `DATA/synthetic/rt/`). Pass the **same absolute `DATA` root** to both repos.
- **Active vs. legacy entrypoints**: Use `rt/experiment.py`, `rt/experiment_data.py`, and the `Makefile` targets for all RelRel–RT-Transport experiments. `rt/main.py`, `rt/embed.py`, and `scripts/example_*.py` are upstream `rt-v1` reference scripts.

## Module Map

| Path | Responsibility |
| --- | --- |
| `rt/pooling.py` | Optional attention-weighted pooling within rows, preserving target-column cells, masked cells and FK metadata. |
| `rt/model.py` | `RelationalTransformer`, cell embeddings, `TransportBlock`, SwiGLU FFN and masked losses. |
| `rt/transport.py` | Pair categories, four SO(4) key rotations per head and block, expanded-key FlexAttention and chunked reference attention, independent projections. |
| `rt/masked_control.py` | Isolated comparison model using the original structural visibility rules and exactly the same backbone as unrotated full attention. |
| `rt/comparison.py` | Hash backbone initialization and samples, check paired final evaluations and report per-seed task differences. |
| `rt/data.py` | `RelationalDataset` wraps the native sampler, resolves table and column metadata, reinterprets `bfloat16` arrays, shapes `f2p_nbr_idxs` to `(B, S, FK_SLOTS)` and attaches RelBench forecast rules. |
| `rt/experiment_data.py` | `python -m rt.experiment_data`: `download` (RelBench datasets/tasks via `RELBENCH_CACHE_DIR`) and `preprocess` (invokes `rustler pre`, encodes `text.json` with `all-MiniLM-L12-v2` into `bfloat16` `.bin`, validates targets/splits, writes `source.json` and manifests). |
| `rt/experiment.py` | `python -m rt.experiment`: `train` (1-GPU or multi-GPU DDP via `torch.distributed.run`, exact `resume.pt`), `evaluate` (RelBench `amazon`/`all` with `forecast-v1` or `synthetic` holdout), `summarize` (`summary-*.csv`), and `check-model`. |
| `rt/tasks.py` | Canonical RelBench task tuples `(db, table, target_col, leakage_cols)`. `rt/experiment_data.py::REL_BENCH_TASKS` uses the 18 forecasting tasks excluding `rel-event`; `EVAL=amazon` selects the 4 `rel-amazon` tasks. |
| `rustler/src/common.rs` | Shared `rkyv` structs: `TableInfo`, `TableType` (`Db`, `Train`, `Val`, `Test`), `Edge`, `Adj`, `SemType` (`Number=0`, `Text=1`, `DateTime=2`, `Boolean=3`), `Node`, `Offsets`. |
| `rustler/src/pre.rs` | Native Parquet preprocessor CLI (`rustler pre`). Applies RelBench schema/type fixups, computes column normalization (optionally filtered by `--stats-cutoff`), and writes `nodes.rkyv`, `offsets.rkyv`, timestamp-sorted `p2f_adj.rkyv`, `text.json`, `text_map.json`, `column_index.json`, `table_info.json`. |
| `rustler/src/fly.rs` | PyO3 `Sampler` (`import rustler`). Mmaps `rkyv` caches and `bfloat16` text embeddings, shuffles target items per epoch, collects BFS contexts (`f2p_ftr` stack + breadth-first `p2f_ftr` with `max_bfs_width` subsampling), enforces `ForecastPolicy`, and packs column-sorted cell sequences. |
| `rustler/src/lib.rs`, `rustler/src/main.rs` | PyO3 module export (`rustler.Sampler`) and standalone `rustler` CLI entrypoint (`pre` / `fly`). |
| `scripts/bench_flex.py` | Single-GPU forward/backward comparison on one resident batch with matching outer compilation. |
| `test/test_flex.py`, `test/test_transport.py`, `test/test_model.py` | Dense reference gradients, uniform and identity controls, FK predicates, pooling, padding and ablations. |
| `test/test_comparison.py` | Matched initialization, sibling masked RT equivalence, strict control checkpoints and comparison rejection tests. |
| `test/test_relbench_forecast.py` | End-to-end leakage test exercising real `rustler pre`, `rustler.Sampler`, `RelationalTransformer`, and `score()` on a multi-table fixture. |

## Core Architecture & Invariants

### 1. Directed transport

- `rt/experiment.py::DIMS` defines 12 blocks with `d_model=256`, `d_text=384`, `num_heads=8` and `d_ff=1024`. The model has **19,208,067 parameters** with rotations enabled and pooling disabled.
- Each block has three independent pre-norm residual full-attention stages followed by one SwiGLU. Give each stage its own Q/K/V/output projections and Q/K RMSNorm. Initialize rotation parameters after all backbone weights to match the original RT at the same seed. Compute pair categories once per resolution and rebuild them after optional pooling.
- Give every valid key exactly one logit per query. Only padding may be excluded. Keep values unrotated and omit structural biases. Any matching non-null FK suffices. Duplicate matches share a single category.
- Column uses identity for the same table and column. Feature uses identity for the same row, including self-links, and separate rotations for referenced parents and other rows. Neighbor uses identity for referencing children. Column and neighbor each learn one rotation for remaining pairs. A query without children retains full attention.
- Default to `FLEX=1` (`--flex 1`, `use_flex=True`). Build one mask per stage and resolution. Select exactly one expanded key per valid pair and repeat unrotated values in bank order. Use `FLEX=0` for the chunked reference and for old metadata missing `use_flex`.
- CUDA training defaults to `COMPILE=1` and CPU to `COMPILE=0`. This controls outer training compilation. CUDA FlexAttention compiles its kernels independently. Match compilation in throughput comparisons. Use a fresh run when changing backend, compilation mode or source. Preserve the original checkout for existing runs.
- Keep `FLEX`, `FK_SLOTS`, `MASKED_CONTROL`, `ROTATIONS`, `ROW_POOL` and `POOL_AFTER` consistent across training, resume, evaluation and summary. Full attention requires `_full_attention_v2` and the isolated control requires `_masked_control_v2`.
- Keep structural exclusion confined to the explicit `MASKED_CONTROL=1` experiment. It uses the original RT parameter layout and gives zero update for an empty neighborhood. Keep all three models on the same score kernel. Never load a control as a full-attention model.
- Existing packed FK caches remain readable. New preprocessing preserves null slots as `-1` and records column order in `table_info.json`. FK width affects sampler capacity only.
- Losses: Huber loss on `number`/`datetime`, BCE-with-logits on `boolean` (`(y > 0).float()`), and masked `text` raises `ValueError`. Sequence loss averages over masked cells per non-empty context.

### 2. Native Rustler & Build Synchronization
- Rust toolchain is pinned to **`1.88.0`** in `rust-toolchain.toml` (edition 2024, `pyo3` `abi3-py312`).
- **`make native` builds two separate artifacts** that must remain in sync whenever `rustler/src/` changes:
  1. Python extension (`maturin develop --uv --release --locked`) loaded by `rt/data.py`.
  2. Standalone CLI binary (`cargo build --release --locked --bin rustler` -> `rustler/target/release/rustler`) invoked by `rt/experiment_data.py`.
- `FK_SLOTS=5` is the default sampler and model width. Wider schemas require a width covering all training and evaluation tables.
- `SemType` discriminants (`Number=0`, `Text=1`, `DateTime=2`, `Boolean=3`) must stay identical across `common.rs`, `rt/model.py`, and `rt/experiment.py::score()`.
- Text embeddings are stored as raw `bfloat16` (`uint16` bytes) of shape `(len(text.json), 384)` at `text_emb_all-MiniLM-L12-v2.bin`. `rt/experiment_data.py::write_text_embeddings` streams embeddings in 65,536-string chunks (`batch_size=2048` on CUDA, `256` on CPU) directly to disk to prevent GPU VRAM OOM on large RelBench DBs (`rel-amazon`).
- Datetime normalization in `pre.rs` uses Chan's parallel online `(dt_cnt, dt_mean, dt_m2)` variance accumulator to avoid catastrophic floating-point cancellation on nanosecond epoch timestamps.
- In `fly.rs`, `bfs_collect_nodes` always retains the seed node (`!result.is_empty()`), `seq()` prioritizes the focal target cell on wide seed rows, and undated non-forecast seeds (e.g. synthetic Entity tables) can traverse `p2f` edges into dated child tables (`cutoff.or(start_time).is_none_or(...)`).

### 3. RelBench Forecasting Leakage Protocol (`forecast-v1`)
All RelBench preprocessing, sampling, and scoring follow `FORECAST_PROTOCOL = "forecast-v1"`:
- **Normalization (`pre.rs` + `experiment_data.py`)**: `--stats-cutoff` is set to the earliest task validation cutoff for the DB, and `--task-horizon <table=seconds>` is passed per task. Timed `Db` table stats use only rows with `timestamp <= cutoff`; `Train` task tables use only rows with `timestamp + horizon <= cutoff`; `Val` and `Test` task tables inherit `Train` column statistics; rows with null timestamps in dated tables map to `i32::MAX` under forecast mode so they cannot leak across the cutoff.
- **Context traversal (`fly.rs::ForecastPolicy`)**: `cutoff = min(split_cutoff, start_time)`. Applied to **both** `f2p` and `p2f` edges:
  - `Db`: allowed if undated or `timestamp <= cutoff`.
  - `Train`: allowed only if `timestamp + horizon_seconds <= cutoff`.
  - `Val`: allowed only during `test` evaluation (`allow_validation_labels=True`) when `timestamp + horizon_seconds <= cutoff`.
  - `Test`: never traversed into context (no peer test rows).
- **Focal label masking (`experiment.py::score`)** applies to synthetic and forecast evaluation. Extract ground-truth `y` for scoring, require `batch["masks"][focal].all()`, and zero focal values in `batch[f"{channel}_values"]` before calling `model(batch)`.
- **Cache & result isolation**: RelBench caches live under `DATA/relbench/pre/forecast-v1/<db>/`, and evaluation/summary/contrast filenames include `-forecast-v1`. Always rebuild native code (`make native`) and re-run `make preprocess-relbench` if `pre.rs` or `fly.rs` policy logic changes.
- **Fixed-size batch wrapping**: `fly.rs` wraps the final batch modulo `items.len()`; `score()` slices `[:true_batch_size]` so every real evaluation row is scored once.

### 4. Training, Multi-GPU DDP, Resume & Summarization
- **Environment**: Experiments use `.venv` provisioned by `make setup` from `requirements-experiments.txt` (`torch==2.8.0`, Python 3.12). Do not mix `.venv` with the legacy `pyproject.toml` Pixi env (`torch==2.6.0`).
- **Optimization**: `AdamW(lr=5e-4, weight_decay=0.1, fused=cuda)`, `OneCycleLR(max_lr=5e-4, pct_start=0.2, anneal_strategy="linear")`, `clip_grad_norm_(..., 1.0, error_if_nonfinite=True)`, `bfloat16` on CUDA / `float32` on CPU. Minimum `STEPS >= 6`. Default budget: `STEPS=7629`, global `BATCH=128`, `CONTEXT=1024`, `WIDTH=128` (pilot read: `STEPS=1908`).
- **DDP & GPU selection**:
  - `GPUS` is the per-node worker count; global `BATCH` must divide evenly by `GPUS`.
  - Under Slurm: launch one task (`--ntasks=1 --gres=gpu:<N>`) and leave `GPU_IDS` unset.
  - On standalone machines: set `GPU_IDS=0,2` (maps to `CUDA_VISIBLE_DEVICES`); do not pass non-zero `DEVICE` indices when `GPUS > 1`.
  - DDP scales each rank's loss by `valid * (world_size / global_valid)` so rank-averaged gradients match exact global averaging over non-empty contexts.
- **Step checkpoints (`SAVE_EVERY`, `SAVE_STEPS`, `SAVE_DIR`, `STEP`)**:
  - Separate from rolling `resume.pt` (`CHECKPOINT_EVERY=250`), rank 0 atomically saves persistent weights-only `state_dict` files named `step-<NNNNNN>.pt` every `SAVE_EVERY` steps (default `2000`, `0` disables) and at any steps in `SAVE_STEPS` (comma-separated) into `checkpoints/` (or `SAVE_DIR`), updating `checkpoints/index.json` (preserving prior entries across `RESUME=1`).
  - `SAVE_EVERY`, `SAVE_STEPS`, and `SAVE_DIR` are intentionally excluded from `resume.pt`'s strict `config` hash check so snapshot cadence can be changed on resume.
  - `make evaluate ... STEP=<N>` evaluates `<save_dir>/step-<N:06d>.pt` and writes `eval-<eval>-step-<N:06d>.json` (keeping final `eval-<eval>.json` untouched; mutually exclusive with `CHECKPOINT=`).
- **Exact resume (`RESUME=1`)**:
  - Acquires an exclusive flock on `.seed-<seed>.lock`.
  - `resume.pt` stores `config` (including `steps`, `source_sha256` of `rt/*.py` + `rustler/Cargo.lock`, `train_corpus_sha256`, git `revision`, hyperparams), `model`, `optimizer`, `scheduler`, `step`, `epoch`, `cursor`, `tokens`, and `slots`.
  - Any mismatch in settings (including `STEPS`, because `OneCycleLR` depends on `total_steps`), code hash, or preprocessed corpus raises `ValueError`. Changing `GPUS` on resume is allowed if `BATCH % GPUS == 0`.
- **Holdout & summarization (`summarize`)**:
  - Flat corpus layout: `DATA/synthetic/pre/<CORPUS>/` and `DATA/runs/<RUN>/<CORPUS>/seed-<SEED>/` (no `SUITE`/`ARM`/`SPLIT` indirection).
  - Synthetic holdout evaluation (`EVAL=synthetic HOLDOUT=<holdout_corpus>`) rejects overlapping train/holdout database seeds.
  - `summarize` collects all `*/seed-*/eval-<eval>.json` under `DATA/runs/<RUN>/` (optionally filtered by `CORPORA="c1,c2,..."`), verifies matching `corpus_sha256`, `batch_limit`, sampling settings, and `forecast_protocol`, and writes `summary-<eval>.csv`.
  - Use [the paired protocol](EXPERIMENTS.md#paired-comparison-with-masked-rt) for mask and rotation ablations. `make train-paired` and `make evaluate-paired` use `-masked`, `-full` and `-rotated` suffixes. `make compare` verifies initialization, actual per-worker sample histories, settings, checkpoint provenance, tasks and evaluation coverage. The original independent-projection model in the sibling checkout is a separate reference.

## Setup, Commands & Verification

### One-Time Setup
```sh
make setup
make native
make check-model DEVICE=cpu
# Optional strict check for a matching transport checkpoint
make check-model DEVICE=cpu CHECKPOINT=/path/to/model.pt
```
Set `CARGO_BUILD_JOBS` if Cargo memory/CPU usage must be capped.

### Data, Training, Evaluation & Summary
```sh
export DATA=/shared/scratch/relrel-rt
make download-relbench EVAL=amazon
make preprocess-relbench EVAL=amazon
make preprocess-synthetic CORPUS=local-orig
make preprocess-synthetic CORPUS=global-quant
make preprocess-synthetic CORPUS=holdout-val

make train CORPUS=global-quant SEED=0 RUN=pilot GPUS=4 BATCH=128 STEPS=1908
make evaluate CORPUS=global-quant SEED=0 RUN=pilot EVAL=amazon
make evaluate CORPUS=global-quant SEED=0 RUN=pilot EVAL=synthetic HOLDOUT=holdout-val
make summarize RUN=pilot EVAL=amazon CORPORA=global-quant
```
Use `EMBED_DEVICE=cpu` for CPU preprocessing and `MODEL_PATH=/path/to/all-MiniLM-L12-v2` on offline cluster nodes.

### Verification Checklist
1. **Model & checkpoint parity**:
   ```sh
   make check-model DEVICE=cpu
   make check-model DEVICE=cpu FLEX=0
   make check-model DEVICE=cpu MASKED_CONTROL=1
   make check-model DEVICE=cpu ROTATIONS=0
   ```
   For backend changes, run `.venv/bin/python -m unittest test.test_flex`. On an allocated GPU use `make bench-flex CORPUS=global-quantile COMPILE=1 BATCH=128 CONTEXT=1024` with a preprocessed corpus and the intended per-worker batch. Report the benchmark separately from end-to-end throughput.

2. **RelBench forecast leakage tests** (requires `make native` first; override binary path via `RT_TEST_NATIVE_BIN`):
   ```sh
   .venv/bin/python -m unittest discover -s test
   ```
3. **End-to-end tiny smoke test** (separate `DATA` root; keep CPU smoke runs distinct from cluster runs):
   ```sh
   make preprocess-synthetic DATA=/tmp/relrel-smoke CORPUS=smoke-global EMBED_DEVICE=cpu
   make train DATA=/tmp/relrel-smoke CORPUS=smoke-global SEED=0 RUN=smoke DEVICE=cpu STEPS=10 BATCH=8 CONTEXT=128 CHECKPOINT_EVERY=2
   # Re-run with the exact same STEPS and RESUME=1 (interrupt after step >= CHECKPOINT_EVERY to exercise mid-run resume)
   make train DATA=/tmp/relrel-smoke CORPUS=smoke-global SEED=0 RUN=smoke DEVICE=cpu STEPS=10 BATCH=8 CONTEXT=128 CHECKPOINT_EVERY=2 RESUME=1
   ```
