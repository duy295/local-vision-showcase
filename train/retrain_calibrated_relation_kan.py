"""Retrain RelationKAN from random initialization using each session's selected configuration."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch

from Model.RelationKAN import RelationKAN
from Model.kan_model import image_identity
from train.kan_session_data import load_session_data, session_lineage, save_session_support
from train.relation_kan_features import ResNetFeatureCache
from train.relation_kan_robust_training import evaluate_robust, finetune
from train.retrain_relation_kan_sessions import ExemplarBank
from train.retrain_kan_sessions import write_json, verify_or_write
from train.tune_relation_kan import ROOT, ORIGINAL_WEIGHTS, ORIGINAL_RUN, CLIP_SOURCE, batches_for, load_original


CALIBRATED_RUN = ROOT / "artifacts/relation_kan_fusion_calibrated_20261219"
CALIBRATED_WEIGHTS = ROOT / "weights/kan_cub200_relation_calibrated_20261219"
TUNING_RUN = ROOT / "artifacts/relation_kan_robust_tuning_20261219"
METRICS = ("clean", "ec_drop30", "feature_noise10", "combined", "robust_mean", "selection_score", "candidate_recall")


def state_digest(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("utf-8"))
        digest.update(str(tuple(value.shape)).encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def training_options(args):
    search = json.loads((args.tuning_run / "validation_search.json").read_text(encoding="utf-8"))
    protocol = json.loads((args.tuning_run / "run_config.json").read_text(encoding="utf-8"))
    selected = next(row for row in protocol["configs"] if row["name"] == search["selected"])
    if (args.evaluation_seed != selected["train"]["evaluation_seed"] or
            args.eval_batch_size != selected["train"]["eval_batch_size"]):
        raise ValueError("Use the original perturbation seed and evaluation batch size for matched comparison")
    # Keep the selected robustness recipe; use the previous scratch optimizer
    # learning rate and training budget instead of the warm-start learning rate.
    return dict(selected["train"], lr=args.lr, epochs=args.epochs, patience=args.patience,
                train_batch_size=args.train_batch_size, eval_batch_size=args.eval_batch_size,
                seed=args.seed, evaluation_seed=args.evaluation_seed)


def load_calibrated(args, view, original):
    path = args.calibrated_weights / f"relation_kan_s{view.session:02d}.pth"
    selected = torch.load(path, map_location="cpu", weights_only=True)
    if (selected["architecture"] != "RelationKAN" or selected["session"] != view.session or
            selected["lineage"] != original["lineage"] or selected["support"] != view.support or
            selected["backbone_sha256"] != args.backbone_sha256 or
            selected["clip_k"] != args.clip_k or selected["candidate_k"] != args.candidate_k or
            selected["metadata"]["train_indices"] != original["metadata"]["train_indices"] or
            selected["metadata"]["val_indices"] != original["metadata"]["val_indices"]):
        raise ValueError(f"Calibrated checkpoint protocol differs: {path}")
    return selected, path


def fit_and_test(args, cache, data, options, session):
    view = data.view(session)
    original = load_original(args, data, view)
    selected, source_path = load_calibrated(args, view, original)
    model_config = selected["model_config"]
    directory = args.run_dir / f"s{session:02d}"
    checkpoint_path = args.checkpoint_dir / f"relation_kan_s{session:02d}.pth"
    source_hash = image_identity(source_path)
    lineage = session_lineage(view, data.identities)
    save_session_support(data, session, directory)
    verify_or_write(directory / "protocol.json", dict(session=session, model_config=model_config,
                    training_config=options, lineage=lineage, source_config_checkpoint=str(source_path),
                    source_config_sha256=source_hash, train_from_random_initialization=True))
    print(f"SCRATCH SESSION {session}: {len(view.seen_classes)} classes, "
          f"train {len(view.train_samples)}, test {len(view.test_samples)}; model={model_config}", flush=True)
    bank = ExemplarBank(view.support, data.identities, cache, args.device)
    if not checkpoint_path.exists():
        train_batches = batches_for(args, cache, data, view, bank, "train")
        torch.manual_seed(args.seed)
        # Load only the configuration from the calibrated checkpoint. The head
        # projection, relation, attention and KAN all start from new weights.
        model = RelationKAN(**model_config).to(args.device)
        initial_hash = state_digest(model.state_dict())
        source_state_hash = state_digest(selected["model_state"])
        if initial_hash == source_state_hash:
            raise RuntimeError("Scratch model unexpectedly matches pretrained head weights")
        state, report = finetune(model, train_batches, original["metadata"]["train_indices"],
                                original["metadata"]["val_indices"], options, device=args.device)
        trained_hash = state_digest(state)
        if report["best_epoch"] <= 0 or trained_hash in (initial_hash, source_state_hash):
            raise RuntimeError("Scratch training did not select a newly learned checkpoint")
        report.update(train_from_random_initialization=True, initial_head_sha256=initial_hash,
                      trained_head_sha256=trained_hash, calibrated_head_sha256=source_state_hash)
        checkpoint = dict(format_version=1, architecture="RelationKAN", session=session,
                          model_config=model_config, model_state=state, metadata=report,
                          backbone_path=original["backbone_path"], backbone_sha256=args.backbone_sha256,
                          clip_k=original["clip_k"], ec_k=original["ec_k"], candidate_k=original["candidate_k"],
                          support=view.support, lineage=lineage, source_config_sha256=source_hash)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        temp = checkpoint_path.with_suffix(".pth.tmp")
        torch.save(checkpoint, temp)
        temp.replace(checkpoint_path)
        write_json(directory / "training.json", report)
        del model, train_batches, state
        if args.device == "cuda":
            torch.cuda.empty_cache()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if (checkpoint["lineage"] != lineage or checkpoint["support"] != view.support or
            checkpoint["model_config"] != model_config or checkpoint["source_config_sha256"] != source_hash or
            not checkpoint["metadata"]["train_from_random_initialization"]):
        raise ValueError(f"Scratch checkpoint protocol differs: {checkpoint_path}")
    result_path = directory / "robustness.json"
    if result_path.exists():
        return json.loads(result_path.read_text(encoding="utf-8"))

    # Held-out test images and logits are evaluated only after the training checkpoint is selected.
    print(f"SCRATCH SESSION {session}: checkpoint selected, evaluating test", flush=True)
    test_batches = batches_for(args, cache, data, view, bank, "test")
    model = RelationKAN(**model_config).to(args.device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    test_ids = list(range(len(view.test_samples)))
    metrics = evaluate_robust(model, test_batches, test_ids, args.eval_batch_size, seed=args.evaluation_seed)
    # Reuse already verified baseline and calibrated metrics with identical perturbation seeds.
    benchmark = json.loads((args.calibrated_run / f"s{session:02d}" / "robustness.json").read_text(encoding="utf-8"))
    if (benchmark["test_queries"] != len(test_ids) or
            abs(metrics["candidate_recall"] - benchmark["tuned"]["candidate_recall"]) > 1e-8):
        raise ValueError("Test candidate coverage or query count changed")
    report = checkpoint["metadata"]
    result = dict(session=session, seen_classes=len(view.seen_classes), train_queries=len(view.train_samples),
                  test_queries=len(test_ids), model_config=model_config, best_epoch=report["best_epoch"],
                  epochs=len(report["history"]) - 1, validation=report["best_validation"],
                  original=benchmark["original"], calibrated=benchmark["tuned"], scratch=metrics,
                  checkpoint=str(checkpoint_path))
    write_json(result_path, result)
    print(f"SCRATCH SESSION {session} COMPLETE | clean original={result['original']['clean']:.2f}% "
          f"calibrated={result['calibrated']['clean']:.2f}% scratch={metrics['clean']:.2f}% | "
          f"robust calibrated={result['calibrated']['robust_mean']:.2f}% scratch={metrics['robust_mean']:.2f}%", flush=True)
    return result


def summarize(directory, rows):
    variants = ("original", "calibrated", "scratch")
    averages = {name: {key: sum(row[name][key] for row in rows) / len(rows) for key in METRICS}
                for name in variants}
    write_json(directory / "summary.json", dict(completed_sessions=len(rows), averages=averages, sessions=rows))
    file = directory / "sessions.csv"
    temporary = file.with_suffix(".csv.tmp")
    metadata = ["session", "seen_classes", "train_queries", "test_queries", "best_epoch", "epochs"]
    parameters = ["relation_logit_weight", "clip_logit_weight", "attention_temperature", "uniform_attention_mix",
                  "projection_dropout", "dropout"]
    fields = metadata + parameters + [f"{name}_{key}" for name in variants for key in METRICS]
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            config = row["model_config"]
            writer.writerow({**{key: row[key] for key in metadata},
                             **{key: config.get(key, 1. if key == "attention_temperature" else 0.) for key in parameters},
                             **{f"{name}_{key}": row[name][key] for name in variants for key in METRICS}})
    temporary.replace(file)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_root", type=Path, required=True)
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--checkpoint_dir", type=Path, required=True)
    parser.add_argument("--original_weights", type=Path, default=ORIGINAL_WEIGHTS)
    parser.add_argument("--calibrated_weights", type=Path, default=CALIBRATED_WEIGHTS)
    parser.add_argument("--calibrated_run", type=Path, default=CALIBRATED_RUN)
    parser.add_argument("--tuning_run", type=Path, default=TUNING_RUN)
    parser.add_argument("--clip_source", type=Path, default=CLIP_SOURCE)
    parser.add_argument("--feature_cache", type=Path, default=ORIGINAL_RUN / "frozen_resnet_features")
    parser.add_argument("--clip_k", type=int, default=50)
    parser.add_argument("--candidate_k", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--train_batch_size", type=int, default=32)
    parser.add_argument("--eval_batch_size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--evaluation_seed", type=int, default=20261219)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.set_num_threads(4)
    for key in ("dataset_root", "run_dir", "checkpoint_dir", "original_weights", "calibrated_weights",
                "calibrated_run", "tuning_run", "clip_source", "feature_cache"):
        setattr(args, key, getattr(args, key).resolve())
    args.backbone_sha256 = image_identity(ROOT / "weights/backbone_full.pth")
    options = training_options(args)
    verify_or_write(args.run_dir / "run_config.json", {"arguments": {
        key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items() if key != "device"},
        "scratch_training_config": options})
    data = load_session_data(args.dataset_root, novel_support_policy="all")
    cache = ResNetFeatureCache(ROOT / "weights", device=args.device, cache_dir=args.feature_cache)
    rows = []
    for session in range(11):
        rows.append(fit_and_test(args, cache, data, options, session))
        summarize(args.run_dir, rows)


if __name__ == "__main__":
    main()
