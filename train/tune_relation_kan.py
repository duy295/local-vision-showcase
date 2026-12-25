"""Validation-only fine-tuning and matched robustness evaluation for RelationKAN."""

import argparse
import csv
import json
from pathlib import Path

import torch

from Model.RelationKAN import RelationKAN
from Model.kan_model import image_identity
from train.kan_session_data import load_session_data, session_lineage
from train.relation_kan_features import ResNetFeatureCache
from train.relation_kan_robust_training import evaluate_robust, finetune
from train.retrain_relation_kan_sessions import ExemplarBank, QueryBatches
from train.retrain_kan_sessions import verify_or_write, write_json


ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_RUN = ROOT / "artifacts/kan_cub200_joint_relation_sessions_20261219"
ORIGINAL_WEIGHTS = ROOT / "weights/kan_cub200_joint_relation_sessions_20261219"
CLIP_SOURCE = ROOT / "artifacts/kan_cub200_sessions_clip50_ec20_20261219"
SCENARIOS = ("clean", "ec_drop30", "feature_noise10", "combined")


def tuning_configs(args):
    common = dict(epochs=args.epochs, patience=args.patience, train_batch_size=args.train_batch_size,
                  eval_batch_size=args.eval_batch_size, seed=args.seed, evaluation_seed=args.evaluation_seed,
                  balance_power=.5, ema_decay=.95)
    return [
        dict(name="mild", model=dict(dropout=.15, projection_dropout=.08,
                                     attention_temperature=1.15, uniform_attention_mix=.05),
             train=dict(common, lr=1.5e-4, weight_decay=5e-4, exemplar_dropout=.15,
                        feature_noise=.03, relation_weight=.15, label_smoothing=.05, consistency_weight=0.0)),
        dict(name="balanced", model=dict(dropout=.20, projection_dropout=.12,
                                         attention_temperature=1.30, uniform_attention_mix=.10),
             train=dict(common, lr=2e-4, weight_decay=1e-3, exemplar_dropout=.25,
                        feature_noise=.06, relation_weight=.20, label_smoothing=.08, consistency_weight=0.0)),
        dict(name="consistency", model=dict(dropout=.15, projection_dropout=.10,
                                            attention_temperature=1.25, uniform_attention_mix=.10),
             train=dict(common, lr=1e-4, weight_decay=1e-3, exemplar_dropout=.30,
                        feature_noise=.08, relation_weight=.15, label_smoothing=.05, consistency_weight=.30)),
    ]


def load_original(args, data, view):
    path = args.original_weights / f"relation_kan_s{view.session:02d}.pth"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (checkpoint["architecture"] != "RelationKAN" or checkpoint["session"] != view.session or
            checkpoint["support"] != view.support or checkpoint["lineage"] != session_lineage(view, data.identities) or
            checkpoint["backbone_sha256"] != args.backbone_sha256 or
            checkpoint["clip_k"] != args.clip_k or checkpoint["candidate_k"] != args.candidate_k):
        raise ValueError(f"Original checkpoint protocol differs: {path}")
    return checkpoint


def model_from_checkpoint(checkpoint, device, overrides=None):
    config = dict(checkpoint["model_config"], **(overrides or {}))
    model = RelationKAN(**config).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    return model, config


def batches_for(args, cache, data, view, bank, phase):
    path = args.clip_source / f"s{view.session:02d}" / f"{phase}_signals.json"
    samples = view.train_samples if phase == "train" else view.test_samples
    return QueryBatches(samples, path, bank, data.identities, cache, args)


def validation(args, model, batches, val_ids):
    return evaluate_robust(model, batches, val_ids, args.eval_batch_size, seed=args.evaluation_seed)


def try_config(args, checkpoint, batches, config, epochs, reference):
    model, model_config = model_from_checkpoint(checkpoint, args.device, config["model"])
    options = dict(config["train"], epochs=epochs, min_clean_accuracy=reference["clean"] - .5,
                   min_robust_mean=reference["robust_mean"] - .5)
    state, report = finetune(model, batches, checkpoint["metadata"]["train_indices"],
                            checkpoint["metadata"]["val_indices"], options, device=args.device)
    return model_config, state, report


def search(args, cache, data, configs):
    search_file = args.run_dir / "validation_search.json"
    if search_file.exists():
        saved = json.loads(search_file.read_text(encoding="utf-8"))
        return next(config for config in configs if config["name"] == saved["selected"])
    trials = {config["name"]: [] for config in configs}
    baseline = []
    # Freeze the global configuration using only base validation, before later
    # classes are observed. Each later session still selects its own epoch.
    for session in (0,):
        view = data.view(session)
        checkpoint = load_original(args, data, view)
        bank = ExemplarBank(view.support, data.identities, cache, args.device)
        batches = batches_for(args, cache, data, view, bank, "train")
        base_model, _ = model_from_checkpoint(checkpoint, args.device)
        base_metrics = validation(args, base_model, batches, checkpoint["metadata"]["val_indices"])
        baseline.append(dict(session=session, **base_metrics))
        print(f"SEARCH session {session} original validation: {base_metrics}", flush=True)
        del base_model
        for config in configs:
            print(f"SEARCH session {session}, configuration {config['name']}", flush=True)
            _, _, report = try_config(args, checkpoint, batches, config, args.search_epochs, base_metrics)
            trials[config["name"]].append(dict(session=session, report=report))
            write_json(args.run_dir / "validation_search_progress.json", {"baseline": baseline, "trials": trials})
        del batches, bank
        if args.device == "cuda":
            torch.cuda.empty_cache()
    ranking = []
    for config in configs:
        metrics = [trial["report"]["best_validation"] for trial in trials[config["name"]]]
        ranking.append(dict(name=config["name"], clean=sum(x["clean"] for x in metrics) / len(metrics),
                            robust_mean=sum(x["robust_mean"] for x in metrics) / len(metrics),
                            selection_score=sum(x["selection_score"] for x in metrics) / len(metrics)))
    clean_floor = baseline[0]["clean"] - .5
    robust_floor = baseline[0]["robust_mean"] - .5
    ranking.sort(key=lambda x: (x["clean"] >= clean_floor and x["robust_mean"] >= robust_floor,
                                x["selection_score"]), reverse=True)
    selected = ranking[0]["name"]
    write_json(search_file, dict(selected=selected, ranking=ranking, baseline=baseline, trials=trials))
    print(f"Validation-selected configuration: {selected}, ranking={ranking}", flush=True)
    return next(config for config in configs if config["name"] == selected)


def fit_session(args, cache, data, config, session):
    view = data.view(session)
    checkpoint = load_original(args, data, view)
    path = args.checkpoint_dir / f"relation_kan_s{session:02d}.pth"
    directory = args.run_dir / f"s{session:02d}"
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["session"] != session or saved["lineage"] != checkpoint["lineage"]:
            raise ValueError(f"Fitted checkpoint protocol differs: {path}")
        return
    bank = ExemplarBank(view.support, data.identities, cache, args.device)
    train_batches = batches_for(args, cache, data, view, bank, "train")
    original, _ = model_from_checkpoint(checkpoint, args.device)
    original_val = validation(args, original, train_batches, checkpoint["metadata"]["val_indices"])
    del original
    print(f"FINETUNE session {session}: {config['name']}; reference val {original_val}", flush=True)
    model_config, state, report = try_config(args, checkpoint, train_batches, config, args.epochs, original_val)
    tuned = report["best_validation"]
    # Keep the original when the combined validation objective does not improve.
    chosen = config["name"]
    if (tuned["selection_score"] <= original_val["selection_score"] or
            tuned["clean"] < original_val["clean"] - .5 or
            tuned["robust_mean"] < original_val["robust_mean"] - .5):
        chosen = "original"
        model_config, state = checkpoint["model_config"], checkpoint["model_state"]
    selection = dict(configuration=chosen, original_validation=original_val,
                     tuned_validation=tuned, report=report, attempted_configuration=config)
    checkpoint.update(model_state=state, model_config=model_config, robust_tuning=selection)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".pth.tmp")
    torch.save(checkpoint, temp)
    temp.replace(path)
    write_json(directory / "validation.json", selection)
    print(f"Session {session} selected {chosen} on validation", flush=True)
    del train_batches, bank
    if args.device == "cuda":
        torch.cuda.empty_cache()


def test_session(args, cache, data, session):
    directory = args.run_dir / f"s{session:02d}"
    result_path = directory / "robustness.json"
    if result_path.exists():
        return json.loads(result_path.read_text(encoding="utf-8"))
    view = data.view(session)
    old_checkpoint = load_original(args, data, view)
    path = args.checkpoint_dir / f"relation_kan_s{session:02d}.pth"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["lineage"] != old_checkpoint["lineage"] or checkpoint["support"] != view.support:
        raise ValueError(f"Mismatch in selected checkpoint: {path}")
    bank = ExemplarBank(view.support, data.identities, cache, args.device)
    batches = batches_for(args, cache, data, view, bank, "test")
    test_ids = list(range(len(view.test_samples)))
    original, _ = model_from_checkpoint(old_checkpoint, args.device)
    before = evaluate_robust(original, batches, test_ids, args.eval_batch_size, seed=args.evaluation_seed)
    del original
    if checkpoint["robust_tuning"]["configuration"] == "original":
        after = before.copy()
    else:
        model, _ = model_from_checkpoint(checkpoint, args.device)
        after = evaluate_robust(model, batches, test_ids, args.eval_batch_size, seed=args.evaluation_seed)
        del model
    result = dict(session=session, seen_classes=len(view.seen_classes), test_queries=len(test_ids),
                  selected=checkpoint["robust_tuning"]["configuration"], original=before, tuned=after,
                  checkpoint=str(path))
    write_json(result_path, result)
    print(f"TEST session {session}: clean {before['clean']:.2f} -> {after['clean']:.2f}; "
          f"robust mean {before['robust_mean']:.2f} -> {after['robust_mean']:.2f}", flush=True)
    del batches, bank
    if args.device == "cuda":
        torch.cuda.empty_cache()
    return result


def summarize(directory, results):
    keys = (*SCENARIOS, "robust_mean", "selection_score")
    averages = {kind: {key: sum(row[kind][key] for row in results) / len(results) for key in keys}
                for kind in ("original", "tuned")}
    write_json(directory / "summary.json", dict(completed_sessions=len(results), averages=averages, sessions=results))
    path = directory / "sessions.csv"
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as stream:
        fields = ["session", "seen_classes", "test_queries", "selected"] + [
            f"{kind}_{key}" for kind in ("original", "tuned") for key in keys]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in results:
            writer.writerow({**{key: row[key] for key in fields[:4]}, **{
                f"{kind}_{key}": row[kind][key] for kind in ("original", "tuned") for key in keys}})
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_root", type=Path, required=True)
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--checkpoint_dir", type=Path, required=True)
    parser.add_argument("--original_weights", type=Path, default=ORIGINAL_WEIGHTS)
    parser.add_argument("--clip_source", type=Path, default=CLIP_SOURCE)
    parser.add_argument("--feature_cache", type=Path, default=ORIGINAL_RUN / "frozen_resnet_features")
    parser.add_argument("--clip_k", type=int, default=50)
    parser.add_argument("--candidate_k", type=int, default=100)
    parser.add_argument("--search_epochs", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--train_batch_size", type=int, default=32)
    parser.add_argument("--eval_batch_size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--evaluation_seed", type=int, default=20261219)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.set_num_threads(4)
    for key in ("dataset_root", "run_dir", "checkpoint_dir", "original_weights", "clip_source", "feature_cache"):
        setattr(args, key, getattr(args, key).resolve())
    args.backbone_sha256 = image_identity(ROOT / "weights/backbone_full.pth")
    configs = tuning_configs(args)
    verify_or_write(args.run_dir / "run_config.json", {"arguments": {
        k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "device"}, "configs": configs})
    data = load_session_data(args.dataset_root, novel_support_policy="all")
    cache = ResNetFeatureCache(ROOT / "weights", device=args.device, cache_dir=args.feature_cache)
    selected = search(args, cache, data, configs)
    results = []
    for session in range(11):
        fit_session(args, cache, data, selected, session)
        results.append(test_session(args, cache, data, session))
        summarize(args.run_dir, results)


if __name__ == "__main__":
    main()
