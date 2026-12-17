# RT-Transport

RT-Transport trains a relational transformer on [RelRel](../relrel/) databases and evaluates it on disjoint synthetic data or RelBench forecasting tasks. The default model has **12 blocks and 19,208,067 parameters**. The Python import path remains `rt`.

## How a block reads a database

Each cell starts as one token. Each of the three attention stages has its own query, key, value and output projections, Q/K RMSNorm, pre-normalization and residual connection. One SwiGLU feed-forward network follows the three updates.

**Every valid query attends to every valid key in each stage.** The relationship between two cells selects a transformation of the key before the dot product. Only padding is excluded from attention. Label masking and forecast cutoffs remain in force.

| Stage | Identity | Learned rotation |
| --- | --- | --- |
| Column | Same table and column | One rotation for every other pair |
| Feature | Same row, including self-links | One rotation when the query row references the key row, a second for all remaining pairs |
| Neighbor | Key row references query row | One rotation for every other pair |

Each head in each block learns four block-diagonal SO(4) rotations. Values pass through unchanged by the rotations. A single softmax gives each key one entry, with no structural bias. If an order references one person as both buyer and seller, each of that person’s cells still appears once. A row without children still attends to the whole context.

**Checkpoint change.** Start a fresh run. Checkpoints from the previous weight-sharing architecture are incompatible.

## Attention backend

New CUDA training runs use **FlexAttention and outer model compilation** by default. The rotated stages concatenate two, three and two key banks respectively. A block mask selects one copy per valid query–key pair, preserving a single softmax. CPU runs use FlexAttention without outer compilation.

For an existing pre-Flex run, keep its original checkout and environment for exact resume. Start a new `RUN` to switch backends. Use `FLEX=0` to evaluate older chunked runs. See [backend selection and the H100 benchmark](EXPERIMENTS.md#attention-backends) before sizing a job.

## Comparing against masked RT

The [paired experiment](EXPERIMENTS.md#paired-comparison-with-masked-rt) runs a masked control with the original RT architecture, unrotated full attention, and full attention with rotations. The first two models each have 19,189,635 parameters. Rotations add 18,432 learned scalars. All three use the same initial backbone weights, attention implementation, optimizer and data budget. The default model always uses full attention.

Use `make train-paired`, `make evaluate-paired` and `make compare` with the same `RUN`, `CORPUS`, `SEED`, `DATA_SEED` and `FLEX`. The comparison checks the actual sample order, final weights and task coverage. The masked control is tested directly against the original [PluRel-compatible RT](../relational-transformer/) with the same initialization.

## Quick start

Run from `RT-Transport/` with `uv`, `rustup` and `pixi` available. Use a fresh absolute `DATA` path shared with the sibling RelRel checkout. The following commands run a tiny CPU experiment. The first preprocessing pass downloads MiniLM unless you provide `MODEL_PATH`.

```sh
make setup
make native
make check-model DEVICE=cpu
.venv/bin/python -m unittest discover -s test

export DATA="$HOME/scratch/rt-transport-smoke"
(cd ../relrel && pixi install)
make -C ../relrel generate NAME=global-quant DAG=global DECODING=quantile TINY=1 COUNT=4
make -C ../relrel generate NAME=holdout-val DAG=global DECODING=quantile TINY=1 COUNT=4 SEED_START=100000

make preprocess-synthetic CORPUS=global-quant EMBED_DEVICE=cpu
make preprocess-synthetic CORPUS=holdout-val EMBED_DEVICE=cpu
make train CORPUS=global-quant RUN=smoke DEVICE=cpu BATCH=4 CONTEXT=64 STEPS=6 CHECKPOINT_EVERY=2
make evaluate CORPUS=global-quant RUN=smoke DEVICE=cpu BATCH=4 CONTEXT=64 EVAL=synthetic HOLDOUT=holdout-val
make summarize RUN=smoke EVAL=synthetic
```

The summary is written to `$DATA/runs/smoke/summary-synthetic.csv`. Use a new `RUN` name for a fresh experiment. For GPU and Slurm jobs, checkpointing, ablations, and RelBench evaluation, see [EXPERIMENTS.md](EXPERIMENTS.md).

## Model settings

| Make option | Default | Effect |
| --- | --- | --- |
| `FLEX` | `1` | Use FlexAttention. Set to `0` for the chunked reference backend. |
| `COMPILE` | `1` on CUDA, `0` on CPU | Compile the outer model for training and both arms of `make bench-flex`. Keep this fixed on resume. |
| `FK_SLOTS` | `5` | Set to at least the maximum number of foreign keys in any training or evaluation table. |
| `ROTATIONS` | `1` | Set to `0` to run ordinary full attention with independent projections in each stage. |
| `MASKED_CONTROL` | `0` | Set to `1` only for the isolated masked control. This defaults to `ROTATIONS=0` and requires `ROW_POOL=0`. |
| `ROW_POOL` | `0` | Set to `1` to pool non-target cells within each row. |
| `POOL_AFTER` | `2` | Number of full cell-level blocks before pooling. |

Keep model flags consistent across training, evaluation and summary. Evaluation does not compile the outer model. The model checks all non-null FK slots. Slot order and duplicate references have no effect on the pair categories.

## Upstream work

RT-Transport builds on [Relational Transformer](https://arxiv.org/abs/2510.06377) and [PluRel](https://github.com/snap-stanford/plurel). Use the sibling `../relational-transformer/` checkout for published PluRel weights.

```bibtex
@inproceedings{ranjan2025relationaltransformer,
    title={{Relational Transformer:} Toward Zero-Shot Foundation Models for Relational Data},
    author={Rishabh Ranjan and Valter Hudovernik and Mark Znidar and Charilaos Kanatsoulis and Roshan Upendra and Mahmoud Mohammadi and Joe Meyer and Tom Palczewski and Carlos Guestrin and Jure Leskovec},
    booktitle={The Fourteenth International Conference on Learning Representations},
    year={2026}
}
```
