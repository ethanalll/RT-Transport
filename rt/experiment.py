"""Train, resume, and evaluate RT-Transport for RelRel corpora."""

import argparse
import csv
import fcntl
import hashlib
import os
import subprocess
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from sklearn.metrics import r2_score, roc_auc_score
from torch.nn.parallel import DistributedDataParallel

from . import DEFAULT_FK_SLOTS
from .comparison import compare, sample_digest, backbone_init_digest
from .experiment_data import (
    FORECAST_PROTOCOL,
    MINILM,
    ROOT,
    digest,
    forecast_cache,
    read_json,
    write_json,
)
from .masked_control import MaskedControl
from .model import RelationalTransformer

DIMS = {"num_blocks": 12, "d_model": 256, "d_text": 384, "num_heads": 8, "d_ff": 1024}
EXPECTED_PARAMS = 19_208_067


def _git_revision() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "nogit"


def runtime(device):
    from rustler import rustler

    source = hashlib.sha256()
    for path in sorted((ROOT / "rt").glob("*.py")):
        source.update(path.read_bytes())
    source.update((ROOT / "rustler/Cargo.lock").read_bytes())
    return dict(
        source_sha256=source.hexdigest(),
        sampler_sha256=digest(Path(rustler.__file__)),
        torch=str(torch.__version__),
        device_type=device.type,
    )


def model_dims(args=None) -> dict:
    control = bool(getattr(args, "masked_control", False))
    dims = dict(
        DIMS,
        attention_layout="independent",
        max_f2p_nbrs=getattr(args, "fk_slots", DEFAULT_FK_SLOTS),
        use_flex=bool(getattr(args, "flex", True)),
        use_rotations=bool(getattr(args, "rotations", not control)),
        row_pool=bool(getattr(args, "row_pool", False)),
        pool_after=getattr(args, "pool_after", 2),
    )
    if control:
        dims["masked_control"] = True
    return dims


def check_model_config(recorded, expected, source):
    # Older experiments always used chunked attention.
    if recorded is not None and "use_flex" not in recorded:
        recorded = dict(recorded, use_flex=False)
    if recorded != expected:
        raise ValueError(
            f"Model settings mismatch in {source}. Check FLEX, MASKED_CONTROL, FK_SLOTS, ROTATIONS, "
            "ROW_POOL and POOL_AFTER, or choose a separate RUN and SAVE_DIR."
        )


def build_model(device, args=None):
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    dims = model_dims(args)
    dims.pop("attention_layout")
    cls = MaskedControl if dims.pop("masked_control", False) else RelationalTransformer
    return cls(**dims).to(device=device, dtype=dtype)


def load_weights(model, state, *, dims=None):
    if "model" in state:
        if dims is not None and "config" in state:
            check_model_config(state["config"].get("model"), dims, "checkpoint")
        state = state["model"]
    for _ in range(2):
        for prefix in ("module.", "_orig_mod."):
            if state and all(name.startswith(prefix) for name in state):
                state = {name[len(prefix) :]: value for name, value in state.items()}
    if (
        isinstance(model, RelationalTransformer)
        and model.checkpoint_marker not in state
    ):
        raise ValueError(
            f"Incompatible checkpoint. Expected {model.checkpoint_marker}."
        )
    model.load_state_dict(state, strict=True)


def batch_for(model, batch):
    batch.pop("true_batch_size")
    parameter = next(model.parameters())
    return {
        name: tensor.to(
            device=parameter.device,
            dtype=parameter.dtype if tensor.is_floating_point() else tensor.dtype,
        )
        for name, tensor in batch.items()
    }


def dataset(
    path,
    tasks,
    split,
    config,
    *,
    shuffle_seed,
    rank=0,
    world_size=1,
    forecast_policies=None,
):
    from .data import RelationalDataset

    converted = [(db, table, col, split, drops) for db, table, col, drops, _ in tasks]
    data = RelationalDataset(
        tasks=converted,
        batch_size=config["batch"] // world_size,
        seq_len=config["context"],
        rank=rank,
        world_size=world_size,
        max_bfs_width=config["width"],
        embedding_model=MINILM,
        d_text=384,
        seed=shuffle_seed,
        pre_dir=path,
        forecast_policies=forecast_policies,
        max_f2p_nbrs=config.get("fk_slots", DEFAULT_FK_SLOTS),
    )
    if not len(data):
        raise ValueError(f"No eligible target rows in {path}")
    return data


def run_dir(root, corpus, seed, run):
    for label, value in (("RUN", run), ("CORPUS", corpus)):
        if Path(value).name != value or value in (".", "..", ""):
            raise ValueError(f"{label} must be a single directory name")
    return root / "runs" / run / corpus / f"seed-{seed}"


def checkpoint_filename(step):
    return f"step-{step:06d}.pt"


def checkpoint_dir(out, save_dir):
    return (
        save_dir.expanduser().resolve() if save_dir is not None else out / "checkpoints"
    )


def parse_save_steps(raw):
    if not raw or not raw.strip():
        return set()
    steps = set()
    for token in raw.split(","):
        part = token.strip()
        if not part:
            continue
        try:
            value = int(part)
        except ValueError as exc:
            raise ValueError(f"Invalid step in --save-steps: {part!r}") from exc
        if value < 1:
            raise ValueError(f"Steps in --save-steps must be positive, got {value}")
        steps.add(value)
    return steps


def should_save_checkpoint(step, save_every, save_steps):
    return (save_every > 0 and step % save_every == 0) or step in save_steps


def save_state(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def save_step_checkpoint(ckpt_dir, step, model, *, loss, tokens, slots, dims=None):
    path = ckpt_dir / checkpoint_filename(step)
    index_path = ckpt_dir / "index.json"
    entries = {}
    if index_path.is_file():
        for entry in read_json(index_path):
            if dims is not None:
                check_model_config(entry.get("model"), dims, index_path)
            entries[int(entry["step"])] = entry
    save_state(path, model.state_dict())
    entries[step] = {
        "step": step,
        "file": path.name,
        **({"model": dims} if dims is not None else {}),
        "loss": float(loss),
        "tokens": int(tokens),
        "slots": int(slots),
        "sha256": digest(path),
    }
    write_json(index_path, [entries[key] for key in sorted(entries)])
    print(f"saved checkpoint {path}", flush=True)
    return path


def train(args, root, out, device, rank, world_size):
    primary = rank == 0
    layout = {"workers": world_size, "batch_per_worker": args.batch // world_size}
    pre = root / "synthetic/pre" / args.corpus
    corpus = pre / "corpus.json"
    manifest = read_json(corpus)
    torch.manual_seed(args.seed)
    data = dataset(
        pre,
        manifest["tasks"],
        "train",
        vars(args),
        shuffle_seed=args.data_seed,
        rank=rank,
        world_size=world_size,
    )
    model = build_model(device, args)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=5e-4, weight_decay=0.1, fused=device.type == "cuda"
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=5e-4,
        total_steps=args.steps,
        pct_start=0.2,
        anneal_strategy="linear",
    )
    config = {
        key: getattr(args, key)
        for key in (
            "corpus",
            "steps",
            "seed",
            "data_seed",
            "batch",
            "context",
            "width",
            "compile",
        )
    }
    config.update(
        **runtime(device),
        backbone_init_sha256=backbone_init_digest(model),
        train_corpus_sha256=digest(corpus),
        revision=_git_revision(),
        model=model_dims(args),
        peak_lr=5e-4,
        weight_decay=0.1,
        warmup_fraction=0.2,
    )
    state_path = out / "resume.pt"
    step, epoch, cursor, tokens, slots = 0, 0, 0, 0, 0
    trace = ""
    traces = [""] * world_size
    if args.resume and state_path.is_file():
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        if config != state["config"]:
            raise ValueError(
                "Run settings or preprocessing changed since the checkpoint"
            )
        load_weights(model, state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        step, epoch, cursor, tokens, slots = (
            state[key] for key in ("step", "epoch", "cursor", "tokens", "slots")
        )
        traces = state["samples_sha256"]
        if len(traces) != world_size:
            # Preserve the old history when resuming with a new worker count.
            history = hashlib.sha256("".join(traces).encode()).hexdigest()
            traces = [history] * world_size
        trace = traces[rank]
        data.sampler.shuffle_py(epoch)
        del state
    elif args.resume:
        previous = read_json(out / "config.json")
        previous.pop("last_launch", None)
        if config != previous:
            raise ValueError("Run settings or preprocessing changed")
        if primary:
            print("No checkpoint yet. Restarting from its recorded seed.", flush=True)
    if primary:
        if not args.resume:
            out.mkdir(parents=True, exist_ok=False)
        write_json(out / "config.json", {**config, "last_launch": layout})
        print(
            f"Training RT-Transport on {world_size} {device.type.upper()} worker(s), global batch {args.batch}, "
            f"batch per worker {layout['batch_per_worker']}, "
            f"flex={args.flex} compile={int(args.compile)}",
            flush=True,
        )
    save_steps = parse_save_steps(args.save_steps)
    ckpt_dir = checkpoint_dir(out, args.save_dir)
    forward = model
    if world_size > 1:
        forward = DistributedDataParallel(
            model, device_ids=[device.index] if device.type == "cuda" else None
        )
    if args.compile:
        forward = torch.compile(forward, dynamic=False)
    while step < args.steps:
        if cursor >= len(data):
            epoch += 1
            cursor = 0
            data.sampler.shuffle_py(epoch)
        raw = data[cursor]
        trace = sample_digest(trace, raw)
        batch = batch_for(model, raw)
        del raw
        optimizer.zero_grad(set_to_none=True)
        loss, _ = forward(batch)
        valid = batch["masks"].any(dim=1).sum()
        stats = torch.stack(
            (
                loss.detach().double() * valid,
                valid,
                (~batch["is_padding"]).sum(),
            )
        )
        if world_size > 1:
            dist.all_reduce(stats)
        loss_sum, global_valid, batch_tokens = stats.tolist()
        if not np.isfinite(loss_sum) or not global_valid:
            raise FloatingPointError(
                f"Invalid loss or empty target batch at step {step + 1}"
            )
        # DDP averages gradients, so weight ranks by their number of valid contexts.
        if world_size > 1:
            loss = loss * (valid * (world_size / global_valid))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        step, cursor = step + 1, cursor + 1
        tokens += int(batch_tokens)
        slots += batch["is_padding"].numel() * world_size
        mean_loss = loss_sum / global_valid
        if primary and (step == 1 or step % 50 == 0 or step == args.steps):
            print(
                f"step {step}/{args.steps} loss={mean_loss:.5f} tokens={tokens} slots={slots}",
                flush=True,
            )
        if primary and should_save_checkpoint(step, args.save_every, save_steps):
            save_step_checkpoint(
                ckpt_dir,
                step,
                model,
                loss=mean_loss,
                tokens=tokens,
                slots=slots,
                dims=config["model"],
            )
        save_resume = step % args.checkpoint_every == 0 or step == args.steps
        if save_resume:
            if world_size > 1:
                dist.all_gather_object(traces, trace)
            else:
                traces = [trace]
        if primary and save_resume:
            save_state(
                state_path,
                {
                    "config": config,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "step": step,
                    "launch": layout,
                    "samples_sha256": traces,
                    "epoch": epoch,
                    "cursor": cursor,
                    "tokens": tokens,
                    "slots": slots,
                },
            )
    if primary:
        save_state(out / "model.pt", model.state_dict())
        write_json(
            out / "training.json",
            {
                "steps": step,
                "nonpadding_tokens": tokens,
                "context_slots": slots,
                "samples_sha256": traces,
                "checkpoint_sha256": digest(out / "model.pt"),
                **layout,
            },
        )
    if world_size > 1:
        dist.barrier()


def launch_training(args, root, out, device):
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if args.batch % world_size:
        raise ValueError(
            f"Global BATCH={args.batch} must be divisible by {world_size} workers"
        )

    rank = int(os.environ["RANK"]) if world_size > 1 else 0
    if device.type == "cuda":
        if world_size > 1:
            if device.index not in (None, 0):
                raise ValueError(
                    "Select GPUs with GPU_IDS when running multiple workers"
                )
            local_workers = int(os.environ["LOCAL_WORLD_SIZE"])
            visible = torch.cuda.device_count()
            if local_workers > visible:
                raise ValueError(
                    f"{local_workers} workers requested but only {visible} GPUs are visible. "
                    "Check GPUS, GPU_IDS, or the Slurm GPU allocation."
                )
            device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        if device.index is not None:
            torch.cuda.set_device(device)

    with ExitStack() as resources:
        if world_size > 1:
            dist.init_process_group(
                backend="nccl" if device.type == "cuda" else "gloo",
                device_id=device if device.type == "cuda" else None,
            )
            resources.callback(dist.destroy_process_group)

        error = None
        if rank == 0:
            try:
                out.parent.mkdir(parents=True, exist_ok=True)
                lock = resources.enter_context(
                    (out.parent / f".{out.name}.lock").open("a")
                )
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                error = f"A training process is already using {out}"
            except OSError as exc:
                error = str(exc)
            if error is None and out.exists() != args.resume:
                error = (
                    f"No run to resume at {out}"
                    if args.resume
                    else f"Run already exists at {out}. Set RESUME=1 or choose another RUN."
                )
        if world_size > 1:
            status = [error]
            dist.broadcast_object_list(status, src=0, device=device)
            error = status[0]
        if error is not None:
            raise RuntimeError(error)
        train(args, root, out, device, rank, world_size)


@torch.inference_mode()
def score(model, data, kind, limit, *, forecast=False):
    preds, targets = [], []
    trace = ""
    weighted_loss = 0.0
    channel = "boolean" if kind == "clf" else "number"
    for index in range(min(len(data), limit) if limit else len(data)):
        raw_batch = data[index]
        trace = sample_digest(trace, raw_batch)
        actual = raw_batch["true_batch_size"]
        batch = batch_for(model, raw_batch)
        # The paper sampler wraps the last batch. Evaluate each real row once.
        mask = batch["is_targets"][:actual]
        if not (mask.sum(dim=1) == 1).all():
            raise ValueError("Evaluation batch has a missing or duplicated target")
        expected_type = 3 if kind == "clf" else 0
        if not (batch["sem_types"][:actual][mask] == expected_type).all():
            raise ValueError(f"Sampler target type disagrees with manifest ({kind})")
        y = batch[f"{channel}_values"][:actual][mask].flatten().float()
        # Keep labels exclusively in the scorer for both evaluation protocols.
        focal = batch["is_targets"]
        if not batch["masks"][focal].all():
            protocol = "Forecast" if forecast else "Synthetic"
            raise ValueError(f"{protocol} query is missing its target mask")
        field = f"{channel}_values"
        batch[field] = batch[field].masked_fill(focal[..., None], 0)
        _, output = model(batch)
        predictions = output[channel][:actual][mask].flatten().float()
        if not torch.isfinite(predictions).all() or not torch.isfinite(y).all():
            raise ValueError("Nonfinite prediction or target")
        if kind == "clf":
            y = (y > 0).float()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                predictions, y, reduction="sum"
            )
        else:
            loss = torch.nn.functional.huber_loss(predictions, y, reduction="sum")
        preds.extend(predictions.cpu().tolist())
        targets.extend(y.cpu().tolist())
        weighted_loss += float(loss)
    metric = None
    if len(set(targets)) > 1:
        metric = float(
            roc_auc_score(targets, preds) if kind == "clf" else r2_score(targets, preds)
        )
    return {
        "kind": kind,
        "metric": "auroc" if kind == "clf" else "r2",
        "score": metric,
        "loss": weighted_loss / len(targets),
        "examples": len(targets),
        "samples_sha256": trace,
    }


def evaluate(args, root, out, device):
    forecast = args.eval != "synthetic"
    if not forecast:
        if Path(args.holdout).name != args.holdout or args.holdout in (".", "..", ""):
            raise ValueError("HOLDOUT must be a single directory name")
        pre = root / "synthetic/pre" / args.holdout
        corpus, splits = pre / "corpus.json", ("val",)
        train_path = root / "synthetic/pre" / args.corpus / "corpus.json"
        if not args.checkpoint or train_path.is_file():
            train_manifest = read_json(train_path)
            tunable = {item["seed"] for item in train_manifest["databases"]}
            if tunable & {item["seed"] for item in read_json(corpus)["databases"]}:
                raise ValueError("Training and holdout seeds intersect")
    else:
        pre = forecast_cache(root)
        corpus, splits = pre / f"{args.eval}.json", ("val", "test")
        if not corpus.is_file():
            raise FileNotFoundError(
                f"Missing {corpus}. Run make preprocess-relbench for this DATA and EVAL."
            )
    manifest = read_json(corpus)
    if args.step is not None:
        checkpoint = checkpoint_dir(out, args.save_dir) / checkpoint_filename(args.step)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Missing saved checkpoint {checkpoint}")
        eval_path = out / f"eval-{evaluation_name(args.eval)}-step-{args.step:06d}.json"
    else:
        checkpoint = args.checkpoint or out / "model.pt"
        eval_path = out / f"eval-{evaluation_name(args.eval)}.json"
    dims = model_dims(args)
    for path in (out / "config.json", eval_path):
        if path.is_file():
            check_model_config(read_json(path).get("model"), dims, path)
    model = build_model(device, args).eval()
    load_weights(
        model, torch.load(checkpoint, weights_only=True, map_location="cpu"), dims=dims
    )
    records = []
    for split in splits:
        for task in manifest["tasks"]:
            data = dataset(
                pre,
                [task],
                split,
                vars(args),
                shuffle_seed=0,
                forecast_policies=manifest["forecast_policies"] if forecast else None,
            )
            record = score(model, data, task[-1], args.eval_batches, forecast=forecast)
            record.update(database=task[0], table=task[1], target=task[2], split=split)
            records.append(record)
            print(
                f"{split} {'/'.join(task[:3])} {record['metric']}={record['score']}",
                flush=True,
            )
    write_json(
        eval_path,
        {
            "model": dims,
            "runtime": runtime(device),
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": digest(checkpoint),
            **({"step": args.step} if args.step is not None else {}),
            "corpus_sha256": digest(corpus),
            "batch_limit": args.eval_batches,
            **({"holdout": args.holdout} if not forecast else {}),
            **({"forecast_protocol": FORECAST_PROTOCOL} if forecast else {}),
            "sampling": {
                key: getattr(args, key) for key in ("batch", "context", "width")
            },
            "results": records,
        },
    )


def evaluation_name(selection):
    return selection if selection == "synthetic" else f"{selection}-{FORECAST_PROTOCOL}"


def summarize(root, args):
    base = root / "runs" / args.run
    name = evaluation_name(args.eval)
    requested = (
        [item.strip() for item in args.corpora.split(",") if item.strip()]
        if args.corpora
        else None
    )
    paths = sorted(base.glob(f"*/seed-*/eval-{name}.json"))
    if requested is not None:
        allowed = set(requested)
        paths = [path for path in paths if path.parents[1].name in allowed]
    if not paths:
        raise FileNotFoundError(f"No evaluations for {args.eval} under {base}")
    details = {}
    protocols = set()
    dims = model_dims(args)
    for path in paths:
        result = read_json(path)
        recorded = result.get("model")
        if recorded is None and (path.parent / "config.json").is_file():
            recorded = read_json(path.parent / "config.json").get("model")
        check_model_config(recorded, dims, path)
        if (
            args.eval != "synthetic"
            and result.get("forecast_protocol") != FORECAST_PROTOCOL
        ):
            raise ValueError(f"{path} does not use the {FORECAST_PROTOCOL} policy")
        protocols.add(
            (
                result["corpus_sha256"],
                result["batch_limit"],
                tuple(result["sampling"].values()),
            )
        )
        groups = {}
        for row in result["results"]:
            key = row["split"], row["metric"]
            group = groups.setdefault(key, {"scores": [], "losses": []})
            group["losses"].append(row["loss"])
            if row["score"] is not None:
                group["scores"].append(row["score"])
        details[(path.parents[1].name, path.parent.name)] = {
            key: (
                float(np.mean(group["scores"])) if group["scores"] else None,
                float(np.mean(group["losses"])),
                len(group["scores"]),
            )
            for key, group in groups.items()
        }
    if len(protocols) != 1:
        raise ValueError("Evaluations use different corpora or batch limits")
    if requested is not None:
        seeds = sorted({seed for _, seed in details})
        missing = [
            (corpus, seed)
            for seed in seeds
            for corpus in requested
            if (corpus, seed) not in details
        ]
        if missing:
            raise ValueError(f"Missing evaluation files for {missing}")
    target = base / f"summary-{name}.csv"
    model_fields = (
        "flex", "rotations", "row_pool", "pool_after", "fk_slots", "masked_control"
    )
    model_values = [
        int(dims["use_flex"]), int(dims["use_rotations"]), int(dims["row_pool"]),
        dims["pool_after"], dims["max_f2p_nbrs"], int(dims.get("masked_control", False)),
    ]
    with target.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "corpus",
                "seed",
                "split",
                "metric",
                "mean_score",
                "mean_loss",
                "scored_tasks",
                *model_fields,
            ]
        )
        for (corpus, seed), groups in sorted(details.items()):
            for (split, metric), values in sorted(groups.items()):
                writer.writerow([corpus, seed, split, metric, *values, *model_values])
    print(target)


def default_data_root() -> Path:
    local_eb = Path("/local/eb")
    if local_eb.is_dir():
        user = os.environ.get("USER") or Path.home().name
        return local_eb / user / "relrel-rt"
    return Path.home() / "scratch/relrel-rt"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("train", "evaluate", "summarize", "check-model", "compare")
    )
    parser.add_argument("--data-root", type=Path, default=default_data_root())
    parser.add_argument("--corpus", default="global-quantile")
    parser.add_argument("--holdout", default="holdout-val")
    parser.add_argument("--corpora", default="")
    parser.add_argument("--run", default="pilot")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=7629)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--checkpoint-every", type=int, default=250)
    parser.add_argument("--save-every", type=int, default=2000)
    parser.add_argument("--save-steps", default="")
    parser.add_argument("--save-dir", type=Path)
    parser.add_argument("--step", type=int)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--fk-slots", type=int, default=DEFAULT_FK_SLOTS)
    parser.add_argument("--masked-control", type=int, choices=(0, 1), default=0)
    parser.add_argument(
        "--flex", type=int, choices=(0, 1), default=1,
        help="Use bank-masked FlexAttention (1, default) or chunked attention (0)",
    )
    parser.add_argument("--rotations", type=int, choices=(0, 1))
    parser.add_argument("--row-pool", type=int, choices=(0, 1), default=0)
    parser.add_argument("--pool-after", type=int, default=2)
    parser.add_argument(
        "--compile", action=argparse.BooleanOptionalAction,
        help="Compile the outer training model (default on CUDA)",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--eval", choices=("amazon", "all", "synthetic"), default="amazon"
    )
    parser.add_argument("--eval-batches", type=int)
    args = parser.parse_args()
    if args.compile is None:
        args.compile = args.device.startswith("cuda")
    if args.rotations is None:
        args.rotations = int(not args.masked_control)
    if args.masked_control and (args.rotations or args.row_pool):
        parser.error("The masked control requires ROTATIONS=0 and ROW_POOL=0")
    root = args.data_root.expanduser().resolve()
    if min(args.steps, args.batch, args.context, args.width, args.checkpoint_every) < 1:
        parser.error("Training and sampling sizes must be positive")
    if args.save_every < 0:
        parser.error(
            "--save-every must be nonnegative (0 disables periodic step saves)"
        )
    try:
        parse_save_steps(args.save_steps)
    except ValueError as exc:
        parser.error(str(exc))
    if args.step is not None:
        if args.step < 1:
            parser.error("--step must be positive")
        if args.checkpoint is not None:
            parser.error("Specify either --step or --checkpoint, not both")
    if args.fk_slots < DEFAULT_FK_SLOTS:
        parser.error(f"--fk-slots must be at least {DEFAULT_FK_SLOTS}")
    dims = model_dims(args)
    if args.row_pool and not (1 <= args.pool_after < dims["num_blocks"]):
        parser.error(
            f"--pool-after must satisfy 1 <= pool_after < {dims['num_blocks']} when --row-pool=1"
        )
    if args.eval_batches is not None and args.eval_batches < 1:
        parser.error("Evaluation batch limit must be positive")
    if not 0 <= args.data_seed < 2**32 or args.seed < 0:
        parser.error("Seeds must be nonnegative and data seed must fit in 32 bits")
    if args.command == "summarize":
        summarize(root, args)
        return
    if args.command == "compare":
        if args.checkpoint or args.step or args.eval_batches:
            parser.error("Comparison requires complete evaluation of final weights")
        run_dir(root, args.corpus, args.seed, args.run)
        compare(root, args, evaluation_name(args.eval), run_dir)
        return
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(2)
    if args.command == "check-model":
        model = build_model(device, args)
        total_params = sum(p.numel() for p in model.parameters())
        expected = EXPECTED_PARAMS if dims["use_rotations"] else 19_189_635
        expected += dims["d_model"] if dims["row_pool"] else 0
        assert total_params == expected, (
            f"Expected {expected:,} parameters, got {total_params:,}"
        )
        if args.checkpoint:
            load_weights(
                model,
                torch.load(args.checkpoint, weights_only=True, map_location="cpu"),
                dims=dims,
            )
        flags = (
            f"blocks={dims['num_blocks']} fk_slots={args.fk_slots} masked_control={args.masked_control} "
            f"flex={args.flex} rotations={int(dims['use_rotations'])} "
            f"row_pool={int(dims['row_pool'])}"
            + (f" pool_after={dims['pool_after']}" if dims["row_pool"] else "")
        )
        print(
            f"RT-Transport ({flags}), {total_params:,} parameters"
            + ("; strict checkpoint loaded" if args.checkpoint else "")
        )
        return
    out = run_dir(root, args.corpus, args.seed, args.run)
    if args.command == "train":
        if args.steps < 6:
            parser.error("Use at least six steps with the paper's warmup schedule")
        launch_training(args, root, out, device)
    else:
        evaluate(args, root, out, device)


if __name__ == "__main__":
    main()
