# RelRel experiments on RT-Transport

Every synthetic corpus is named directly by `CORPUS` (no `SUITE`/`ARM`/`SPLIT` indirection). Generate corpora in `../relrel/` by specifying hyperparameters directly (`DAG=local|global`, `DECODING=original|quantile`, `SAMPLER=family|direct`, `MAX_HOPS=1|2`, etc.), then preprocess, train, evaluate, and summarize here using the same `DATA` root. Start with Amazon's four tasks and a disjoint synthetic holdout corpus; use `EVAL=all` for the paper's 18 RelBench tasks.

The default training configuration starts from a fresh seed, uses 7,629 updates with 128 contexts per batch and 1,024 cells per context, and records actual nonpadding tokens separately from context slots. For a cheaper first read, set `STEPS=1908` for every corpus, yielding about 250M context slots. Use the same steps, batch, context, data seed, and model seeds for every corpus in a comparison.

## Shared storage layout

Set `DATA` to the same absolute path in both repositories (defaults to `/local/eb/$USER/relrel-rt` when `/local/eb` exists, otherwise `~/scratch/relrel-rt`). Every stage has a fixed location.

| Location under `DATA` | Contents |
|---|---|
| `synthetic/raw/<corpus>/` | Generator output, causal diagnostics, hyperparameters, and seed manifest |
| `synthetic/rt/<corpus>/` | RT-ready Parquet and `corpus.json` listing databases and targets |
| `synthetic/pre/<corpus>/` | Native Rust caches, MiniLM embeddings, and preprocessed manifest |
| `relbench/raw/<db>/db/` | Raw RelBench database Parquet |
| `relbench/raw/<db>/tasks/<task>/` | Official `train.parquet`, `val.parquet`, and `test.parquet` |
| `relbench/pre/forecast-v1/<db>/` | RelBench native caches and embeddings, shared by every run |
| `runs/<run>/<corpus>/seed-<seed>/` | Config, final `model.pt`, `checkpoints/step-NNNNNN.pt`, `resume.pt`, token totals, and evaluation JSON |

## One-time setup

On the cluster, make `uv` and `rustup` available. From this RT repository:

```sh
make setup
make native
make check-model DEVICE=cpu
```

The repository pins the Rust toolchain to 1.88.0 for the archived dependency lock. Set `CARGO_BUILD_JOBS` to limit the build's CPU and memory use. `make setup` installs the experiment dependencies into `.venv`. The native build installs the sampler extension and produces the preprocessing executable. Use `NATIVE_BIN=/path/to/rustler` if your Cargo build writes elsewhere. Check weights with `make check-model DEVICE=cpu CHECKPOINT=/path/to/model.pt` and the matching model flags. For published PluRel weights use the sibling `../relational-transformer/` checkout.

## Directed transport

The default model has 12 blocks and **19,208,067 parameters** at any supported FK width. Each block runs three sequential pre-normalized residual stages with independent Q/K/V/output projections and head-level Q/K RMSNorm, followed by one SwiGLU. All three stages use full attention within each sampled context.

| Stage | Identity | Learned rotation |
| --- | --- | --- |
| Column | Same table and column | One rotation for every other pair |
| Feature | Same row, including self-links | One rotation when the query row references the key row, a second for all remaining pairs |
| Neighbor | Key row references query row | One rotation for every other pair |

For each head, select the key transform `Rᵢⱼ` from the table above and compute `sᵢⱼ = qᵢᵀ Rᵢⱼ kⱼ / √d_head`. The output is `Σⱼ softmaxⱼ(sᵢⱼ) vⱼ` over all valid keys, including unrelated cells. Values are unrotated. There is no structural logit bias. Four learned block-diagonal SO(4) transforms are independent per head and block. The predicates are exact, but a rotation can raise or lower a score and cannot force exclusion. With zero queries the distribution is uniform over valid keys.

A foreign key matches if any non-null slot points to the other row. Multiple matches produce one entry. Same-row identity takes precedence at the feature stage. In the neighbor stage a query with no children uses the learned rotation for every key. The native sampler still collects a bounded BFS context and enforces forecast visibility before the model runs.

Keep `FLEX`, `FK_SLOTS`, `MASKED_CONTROL`, `ROTATIONS`, `ROW_POOL` and `POOL_AFTER` consistent across training, resume, checkpoint checks, evaluation and summary. For the rotation-only comparison, use separate run names with `ROTATIONS=1` and `ROTATIONS=0`, identical seeds and `ROW_POOL=0`. Common weights initialize identically. The control uses ordinary full attention. Optional `ROW_POOL=1 POOL_AFTER=2` compresses non-target cells after two blocks and recomputes categories for the remaining tokens.

**Example** after generating and preprocessing `global-quant` and `holdout-val` with the shared `DATA` root below, run from `RT-Transport/` in a GPU allocation.

```sh
export FK_SLOTS=5
make train RUN=transport-pilot CORPUS=global-quant SEED=0 GPUS=4 BATCH=128 STEPS=1908
make evaluate RUN=transport-pilot CORPUS=global-quant SEED=0 EVAL=synthetic HOLDOUT=holdout-val BATCH=32
make summarize RUN=transport-pilot EVAL=synthetic
```

## Attention backends

New experiments default to `FLEX=1` (`--flex 1`, Python `use_flex=True`). The rotated model concatenates identity and rotated key banks and repeats the unrotated values. The column, feature and neighbor stages use 2, 3 and 2 banks respectively. Each mask admits exactly one copy per valid pair, preserving one softmax over the original keys. Masks are shared across blocks and rebuilt after pooling. Unrotated and masked controls use a single bank. `FLEX=0` selects the reference implementation with 128-query chunks and activation recomputation for longer contexts.

`COMPILE=1` (`--compile`) compiles the outer training model on CUDA by default. CPU defaults to `COMPILE=0` (`--no-compile`). CUDA FlexAttention and block mask construction still use compiled kernels when outer compilation is off, including evaluation. Expect compilation overhead during warmup. For a matched comparison, keep `COMPILE` fixed and vary only `FLEX` in separate runs.

```sh
# One CUDA device, one resident batch, both backends
make bench-flex CORPUS=global-quantile-text BATCH=128 CONTEXT=1024 WIDTH=128 COMPILE=1

# New experiments on a preprocessed corpus
make train CORPUS=global-quantile-text RUN=flex-pilot FLEX=1 COMPILE=1
make train CORPUS=global-quantile-text RUN=chunked-pilot FLEX=0 COMPILE=1
```

The benchmark uses one GPU and the rotated model with pooling disabled. Set `BATCH` to the intended **per-worker** batch. It reuses the same initial weights and sampled batch in four rounds (chunked, FlexAttention, FlexAttention, chunked). Each round has two warmups and five synchronized forward/backward measurements including mask construction. It checks loss and gradient similarity. Timings exclude initial compilation, data loading, optimizer updates and distributed communication.

On one H100 80 GB with PyTorch 2.8.0+cu128 and BF16, the command above gave the following measurements.

| Backend | Median forward + backward | Peak allocated memory |
| --- | ---: | ---: |
| Compiled chunked | 1,163 ms | 49.5 GiB |
| Compiled FlexAttention | 762 ms | 40.0 GiB |

This was a **1.53×** speedup for the measured computation. Gradient cosine similarity was 0.99997. The earlier 5.31× result used `COMPILE=0` for the outer models and does not estimate the benefit over compiled chunked training. Remeasure for other shapes and hardware.

Keep `FLEX` fixed through evaluation, summary and comparison. Older metadata without `use_flex` is treated as `FLEX=0`. Raw weights alone do not record the backend. Exact resume also requires the same `COMPILE`, source and revision. Leave existing runs in their original checkout and start a fresh `RUN` for these defaults.

### CPU smoke test

For a full CPU smoke run use `TINY=1 COUNT=4` during generation, `EMBED_DEVICE=cpu` during preprocessing and the following commands.

```sh
export DEVICE=cpu BATCH=4 CONTEXT=64
make train RUN=transport-smoke CORPUS=global-quant STEPS=6 CHECKPOINT_EVERY=2 SAVE_EVERY=3
make evaluate RUN=transport-smoke CORPUS=global-quant EVAL=synthetic HOLDOUT=holdout-val EVAL_BATCHES=1
make summarize RUN=transport-smoke EVAL=synthetic
```

## Paired comparison with masked RT

All three models use the original 12-block RT backbone. Each block contains three independent pre-norm residual attention stages and one SwiGLU. Each stage has its own Q/K/V/O and Q/K RMSNorm. All use the same `FLEX` setting and training compilation mode. Pooling stays off. Only the experimental control uses hard structural exclusion.

| Run suffix | Settings for individual commands | Parameters | What changes |
| --- | --- | ---: | --- |
| `-masked` | `MASKED_CONTROL=1 ROTATIONS=0` | 19,189,635 | Original column, feature and neighbor visibility |
| `-full` | `ROTATIONS=0` | 19,189,635 | Remove structural exclusion and keep all valid cells visible |
| `-rotated` | `ROTATIONS=1` | 19,208,067 | Add four SO(4) transforms per block and head |

The masked control permits same-table, same-column keys at the column stage. Feature permits the same row and referenced parents. Neighbor permits referencing children, with zero update for an empty neighborhood. All three models initialize the backbone in the original RT order. The rotated model initializes its SO(4) parameters last. The sibling equivalence test checks the initial weights, masks, outputs, loss and gradients against unmodified RT. Kernel and reduction order differences can cause small rounding differences.

After preprocessing once, run the following from RT-Transport with a shared absolute `DATA` root. This example uses one GPU allocation with four workers for training and one GPU for evaluation. Each paired target runs its three jobs in sequence. Choose the same training budget and seeds in advance for every model.

```sh
export CORPUS=global-quant RUN=paired DATA_SEED=0 CONTEXT=1024 WIDTH=128 FK_SLOTS=5
export EVAL=synthetic HOLDOUT=holdout-val
for seed in 0 1 2; do
    make train-paired SEED="$seed" GPUS=4 STEPS=1908 BATCH=128 || exit 1
    make evaluate-paired SEED="$seed" BATCH=32 || exit 1
    make compare SEED="$seed" || exit 1
done
```

For local verification use `DEVICE=cpu GPUS=1 STEPS=6 BATCH=4 CONTEXT=64` and tiny disjoint corpora. For RelBench, repeat evaluation and comparison with `EVAL=amazon` or `EVAL=all` after forecast preprocessing. Keep the worker layout fixed across runs. For a partial launch, resume an individual run with its suffix, settings from the table and `RESUME=1`. Paired targets use per-run checkpoint directories.

To cross-check the masked control with the original attention kernel for a seed, use the same exported variables and budgets in the sibling checkout. This requires a shared compatible cache with at most five FK slots. Use a distinct run name and compare these results separately.

```sh
make -C ../relational-transformer train RUN="$RUN-original" SEED=0 GPUS=4 STEPS=1908 BATCH=128
make -C ../relational-transformer evaluate RUN="$RUN-original" SEED=0 BATCH=32
```

`make compare` writes `runs/<RUN>-comparison/<CORPUS>/seed-<SEED>/comparison-<eval>.json`. It requires fresh runs from this version and checks the initial backbone weights, training settings, sampler binary, code and corpus hashes, per-worker sample order, consumed tokens, evaluation protocol, final checkpoint hash, tasks and example counts. Sample hashes cover IDs, FK slots, masks and scalar values. Dense text embeddings rely on the shared preprocessed cache. Step snapshots and limited evaluations are excluded.

Read the per-seed task averages within each split and metric. **Full minus masked** isolates removing the masks. **Rotated minus full** measures adding the relation encoding. **Rotated minus masked** measures the whole replacement. Higher AUROC and R² and lower loss are better. Constant targets count only toward loss. Report paired differences across all planned seeds, keep validation separate from test, and avoid selecting a different checkpoint for each model.

This matches examples and optimizer steps. Rotations add 18,432 parameters (0.096%) and extra key dot products. Report peak memory, throughput and wall time separately on identical hardware for any efficiency claim. Tiny CPU runs verify correctness only.

## 1. Generate and export in RelRel

From the RelRel repo after `pixi install`:

```sh
# Optional override (defaults to /local/eb/$USER/relrel-rt if /local/eb exists, else ~/scratch/relrel-rt)
export DATA=/local/eb/$USER/relrel-rt
make generate NAME=local-orig        DAG=local  DECODING=original COUNT=128 WORKERS=8
make generate NAME=local-quant       DAG=local  DECODING=quantile COUNT=128 WORKERS=8
make generate NAME=global-orig       DAG=global DECODING=original MAX_HOPS=2 COUNT=128 WORKERS=8
make generate NAME=global-quant      DAG=global DECODING=quantile MAX_HOPS=2 COUNT=128 WORKERS=8
make generate NAME=global-quant-text DAG=global DECODING=quantile MAX_HOPS=2 EXPORT_CAT=text COUNT=128 WORKERS=8
make generate NAME=global-direct     DAG=global DECODING=quantile SAMPLER=direct MATCH_EDGES_FROM=global-quant WORKERS=8
make generate NAME=holdout-val       DAG=global DECODING=quantile COUNT=16 SEED_START=100000 WORKERS=8
```

`EXPORT_CAT` is orthogonal to `DECODING`: `plurel_bool` (default) matches PluRel v1.0.0 binarization, `text` exports binary `[0, 1]` as `bool` and multiclass categoricals as distinct whole-word `all-MiniLM-L12-v2` tokens (`SemType::Text` context in RT), and `raw_int` keeps multiclass integer codes as `int64`. Use a different `DATA` root and add `TINY=1 COUNT=4` for a smoke test. Keep training and holdout seed ranges disjoint.

All generator settings use the same exported Parquet and task manifest. RelRel's `ROW_POOLING=mean|sum` governs data generation independently of RT's `ROW_POOL`. For custom schemas with `MAX_FKS>5` or `MAX_FKS=0` (uncapped), set `FK_SLOTS` to at least the largest FK count in any table across training and evaluation, with a minimum of five. For example, use `FK_SLOTS=7` throughout for a seven-FK schema. No generator changes are needed.

## 2. Prepare RT and RelBench caches

From this RT repository, with the same exported `DATA` variable:

```sh
make download-relbench EVAL=amazon
make preprocess-relbench EVAL=amazon
make preprocess-synthetic CORPUS=local-orig
make preprocess-synthetic CORPUS=local-quant
make preprocess-synthetic CORPUS=global-orig
make preprocess-synthetic CORPUS=global-quant
make preprocess-synthetic CORPUS=global-direct
make preprocess-synthetic CORPUS=global-quant-text
make preprocess-synthetic CORPUS=holdout-val
```

**Nullable foreign keys.** The native preprocessor records FK column order in `table_info.json` and leaves a `-1` hole for each null. Older packed caches also work with the binary FK predicate. Use a fresh `DATA` root when rebuilding caches with a changed native binary.

If your cluster already has the Parquet files, place or link them at the documented `relbench/raw` paths and start with preprocessing. Preprocessing defaults to `cuda:0` for MiniLM. Use `EMBED_DEVICE=cpu` on a CPU allocation or `MODEL_PATH=/shared/models/all-MiniLM-L12-v2` with a local copy of the model. Each ready database cache can be reused on retry.

RelBench forecasting uses the official validation and test cutoffs. The sampler traverses only rows available at the earlier of the split cutoff and the query time. Validation uses completed training labels as historical context. Test can also use completed validation labels. The query's own outcome goes to the scorer, and peer rows from the evaluated split are excluded from context. Normalization for timed database features uses rows through the validation cutoff (and `--task-horizon` for `Train` tables).

The `forecast-v1` cache and result names allow archived evaluations to coexist with corrected ones. Rebuild the native extension and run `make preprocess-relbench` before scoring an existing checkpoint with this policy.

After `make native`, run `.venv/bin/python -m unittest discover -s test` to exercise the forecast policy on a local fixture. Set `RT_TEST_NATIVE_BIN` if the native binary lives outside the default build path.

## 3. Train, evaluate, and summarize in RT-Transport

Run each corpus in its own GPU allocation using the same seed. Example:

```sh
make train CORPUS=local-orig SEED=0 RUN=pilot STEPS=1908
make evaluate CORPUS=local-orig SEED=0 RUN=pilot EVAL=amazon
make evaluate CORPUS=local-orig SEED=0 RUN=pilot EVAL=synthetic HOLDOUT=holdout-val
```

For an external RT-Transport checkpoint, match the original FK width and ablation settings. The run name keeps its results separate from other summaries.

```sh
make evaluate CORPUS=global-quant RUN=external-transport EVAL=amazon \
  CHECKPOINT=/path/to/model.pt BATCH=32 CONTEXT=1024 WIDTH=128
```

### GPU controls

`GPUS` defaults to 1. Larger values launch one distributed worker per GPU on the same node. `BATCH` is the global batch size and must divide evenly across the workers. For example, `GPUS=4 BATCH=128` gives each GPU 32 contexts per update. Workers share the training schedule. The lead worker writes checkpoints and global metrics.

```sh
# Four GPUs in a Slurm allocation
srun --ntasks=1 --gres=gpu:4 --cpus-per-task=16 \
  make train CORPUS=global-quant SEED=0 RUN=pilot GPUS=4 BATCH=128 STEPS=1908

# Submit the same run from the RT repo
sbatch --nodes=1 --ntasks=1 --gres=gpu:4 --cpus-per-task=16 --time=08:00:00 \
  --wrap='make train CORPUS=global-quant SEED=0 RUN=pilot GPUS=4 BATCH=128 STEPS=1908'

# Select two specific GPUs on a standalone machine
make train CORPUS=global-quant RUN=pilot GPUS=2 GPU_IDS=0,2 BATCH=128 STEPS=1908
```

In Slurm, leave `GPU_IDS` unset to use the scheduler's visible GPUs, and add the account and partition flags required by your cluster. On a standalone machine, `GPU_IDS` sets `CUDA_VISIBLE_DEVICES` and the workers use the listed devices in order. For single-GPU runs and evaluation, `DEVICE=cuda:0` selects the first visible GPU. `EMBED_DEVICE` controls preprocessing.

Resume with the same run identifiers, global batch size, `STEPS`, and training settings plus `RESUME=1`. `resume.pt` is updated every `CHECKPOINT_EVERY` steps (default `250`) and preserves model, optimizer, scheduler, and the position in the global sampler. You can change `GPUS` on resume if the global batch divides evenly. GPU count changes can affect floating-point rounding. Run metadata records the latest worker count and batch per worker.

Use fresh run names for all three models. Earlier checkpoints with tied attention weights are incompatible, including those trained with rotations disabled. Full attention uses a `_full_attention_v2` marker and the masked control uses `_masked_control_v2`. Exact resume checks the source and sampler hashes. Resume older runs in their original checkout and environment.

### Checkpoint saving

Training also saves persistent weights-only step checkpoints every `SAVE_EVERY` steps (default `2000`, set `SAVE_EVERY=0` to disable) to `runs/<run>/<corpus>/seed-<seed>/checkpoints/step-<NNNNNN>.pt` along with `checkpoints/index.json` (step, loss, tokens, slots, SHA-256). Use `SAVE_STEPS=500,1000,1908` to save additional explicit steps, or `SAVE_DIR=/path/to/dir` to write step checkpoints elsewhere. Changing `SAVE_EVERY`, `SAVE_STEPS`, or `SAVE_DIR` does not invalidate `RESUME=1`.

To evaluate a saved step checkpoint without overwriting the final `model.pt` evaluation JSON, pass `STEP`:

```sh
make train CORPUS=global-quant SEED=0 RUN=pilot STEPS=7629 SAVE_EVERY=2000
make evaluate CORPUS=global-quant SEED=0 RUN=pilot EVAL=amazon STEP=2000
```

This loads `checkpoints/step-002000.pt` (or `SAVE_DIR/step-002000.pt`) and writes `eval-<eval>-step-002000.json`.

Give smoke runs a distinct name such as `RUN=smoke STEPS=10 BATCH=8 CONTEXT=128 CHECKPOINT_EVERY=2 SAVE_EVERY=5`. Evaluation uses one GPU. Pass the same `CONTEXT` and `WIDTH` as training, and set `EVAL_BATCHES=2` for a short check or leave it unset for the full splits.

Once all corpora have been evaluated for a seed:

```sh
make summarize RUN=pilot EVAL=amazon
make summarize RUN=pilot EVAL=synthetic CORPORA="local-orig,local-quant,global-orig,global-quant"
```

The summary CSV is written to `runs/<run>/summary-<eval>.csv` (RelBench filenames end in `-forecast-v1` before `.csv`). Each evaluation JSON also records per-task validation/test metrics and masked loss.
