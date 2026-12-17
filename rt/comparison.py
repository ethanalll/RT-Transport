"""Paired, final-checkpoint comparison of the three independent-stage experiments."""

import hashlib
import math
from pathlib import Path
from statistics import fmean

import torch

from .experiment_data import (
    FORECAST_PROTOCOL,
    digest,
    forecast_cache,
    read_json,
    write_json,
)


def _update(h, name, tensor):
    h.update(f"{name} {tensor.dtype} {tuple(tensor.shape)}".encode())
    h.update(tensor.detach().contiguous().cpu().view(torch.uint8).numpy())


def backbone_init_digest(model):
    h = hashlib.sha256()
    for name, tensor in model.named_parameters():
        if not name.endswith(".angles"):
            _update(h, name, tensor)
    return h.hexdigest()


def sample_digest(previous, batch):
    """Chain sampler IDs, masks and scalar values without copying dense text embeddings."""
    h = hashlib.sha256(previous.encode())
    h.update(str(batch["true_batch_size"]).encode())
    for key in sorted(batch):
        if key not in ("true_batch_size", "text_values", "col_name_values"):
            _update(h, key, batch[key])
    return h.hexdigest()


def _require(condition, path, reason):
    if not condition:
        raise ValueError(f"{path} is unsuitable for a paired comparison. {reason}")


def _read_arm(path, arm, args, name, train_hash, eval_hash, tasks):
    config = read_json(path / "config.json")
    training = read_json(path / "training.json")
    evaluation = read_json(path / f"eval-{name}.json")
    dims = config["model"]
    _require(
        evaluation.pop("model") == dims, path, "Evaluation model differs from training"
    )
    _require(
        dims.get("use_flex", False) == bool(getattr(args, "flex", True)),
        path,
        "Attention backend differs from FLEX",
    )
    _require(
        dims.get("attention_layout") == "independent"
        and dims.pop("masked_control", False) == (arm == "masked")
        and dims.pop("use_rotations") == (arm == "rotated")
        and not dims["row_pool"],
        path,
        f"Wrong model for {arm}",
    )
    _require(
        config["seed"] == args.seed
        and config["data_seed"] == args.data_seed
        and config["corpus"] == args.corpus
        and config["train_corpus_sha256"] == train_hash
        and config.get("backbone_init_sha256")
        and config.get("sampler_sha256"),
        path,
        "Wrong seed, training corpus, or missing initialization/sampler hash",
    )
    _require(
        training["steps"] == config["steps"]
        and training["context_slots"]
        == config["steps"] * config["batch"] * config["context"]
        and len(training.get("samples_sha256", [])) == training["workers"],
        path,
        "Incomplete training or missing sample history",
    )
    weights = training.pop("checkpoint_sha256")
    _require(
        "step" not in evaluation
        and evaluation.pop("checkpoint_sha256") == weights
        and digest(path / "model.pt") == weights,
        path,
        "Evaluation must use this run's final weights",
    )
    evaluation.pop("checkpoint")
    _require(
        evaluation["batch_limit"] is None
        and evaluation["corpus_sha256"] == eval_hash
        and evaluation["runtime"]["source_sha256"] == config["source_sha256"]
        and evaluation["runtime"]["sampler_sha256"] == config["sampler_sha256"],
        path,
        "Incomplete evaluation or changed source, sampler or evaluation corpus",
    )
    if args.eval == "synthetic":
        _require(evaluation["holdout"] == args.holdout, path, "Wrong holdout")
    else:
        _require(
            evaluation["forecast_protocol"] == FORECAST_PROTOCOL,
            path,
            "Wrong forecast policy",
        )

    scores, metadata = {}, {}
    for row in evaluation.pop("results"):
        key = (row["split"], row["database"], row["table"], row["target"], row["kind"])
        score, loss = row.pop("score"), row.pop("loss")
        _require(
            key not in scores
            and row["examples"] > 0
            and row.get("samples_sha256")
            and row["metric"] == ("auroc" if row["kind"] == "clf" else "r2")
            and math.isfinite(loss)
            and (score is None or math.isfinite(score)),
            path,
            f"Duplicate or invalid result for {key}",
        )
        metadata[key] = (row, score is None)
        scores[key] = (score, loss)
    _require(
        scores and scores.keys() == tasks,
        path,
        "Task coverage differs from the manifest",
    )
    return (
        dict(config=config, training=training, evaluation=evaluation, tasks=metadata),
        scores,
        weights,
    )


def _paired_means(scores):
    groups = {}
    for key in sorted(scores["masked"]):
        split, *_, kind = key
        groups.setdefault((split, "auroc" if kind == "clf" else "r2"), []).append(key)
    for (split, metric), keys in sorted(groups.items()):
        scored = [k for k in keys if scores["masked"][k][0] is not None]
        group = dict(
            split=split, metric=metric, tasks=len(keys), scored_tasks=len(scored)
        )
        for index, subset, field in ((0, scored, "score"), (1, keys, "loss")):
            values = {
                arm: [rows[k][index] for k in subset] for arm, rows in scores.items()
            }
            means = {arm: fmean(v) if v else None for arm, v in values.items()}
            for a, b in (
                ("full", "masked"),
                ("rotated", "full"),
                ("rotated", "masked"),
            ):
                means[f"{a}_minus_{b}"] = (
                    fmean(x - y for x, y in zip(values[a], values[b]))
                    if subset
                    else None
                )
            group[field] = means
        yield group


def compare(root, args, name, run_dir):
    """Reject unpaired data, models, budgets and evaluation protocols before averaging."""
    train = root / "synthetic/pre" / args.corpus / "corpus.json"
    if args.eval == "synthetic":
        if Path(args.holdout).name != args.holdout or args.holdout in (".", "..", ""):
            raise ValueError("HOLDOUT must be a single directory name")
        corpus = root / "synthetic/pre" / args.holdout / "corpus.json"
        splits = ("val",)
        seeds = {db["seed"] for db in read_json(train)["databases"]}
        if seeds.intersection(db["seed"] for db in read_json(corpus)["databases"]):
            raise ValueError("Training and holdout seeds intersect")
    else:
        corpus = forecast_cache(root) / f"{args.eval}.json"
        splits = ("val", "test")
    manifest = read_json(corpus)
    tasks = {
        (s, db, table, col, kind)
        for s in splits
        for db, table, col, _, kind in manifest["tasks"]
    }
    train_hash, eval_hash = digest(train), digest(corpus)
    scores, weights = {}, {}
    reference = None
    for arm in ("masked", "full", "rotated"):
        path = run_dir(root, args.corpus, args.seed, f"{args.run}-{arm}")
        signature, scores[arm], weights[arm] = _read_arm(
            path, arm, args, name, train_hash, eval_hash, tasks
        )
        if reference is None:
            reference = signature
        else:
            for key in reference:
                _require(
                    signature[key] == reference[key],
                    path,
                    f"Unmatched {key} versus masked",
                )
    target = (
        run_dir(root, args.corpus, args.seed, f"{args.run}-comparison")
        / f"comparison-{name}.json"
    )
    groups = list(_paired_means(scores))
    write_json(
        target,
        dict(
            config=reference["config"],
            training=reference["training"],
            evaluation=reference["evaluation"],
            checkpoint_sha256=weights,
            groups=groups,
        ),
    )
    print(target)
    for group in groups:
        print(group["split"], group["metric"], group["scored_tasks"], group["score"])
    return groups
