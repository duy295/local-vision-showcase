"""Run the full CIFAR-100 RelationKAN, robust calibration and scratch comparison."""

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from Model.RelationKAN import RelationKAN
from Model.kan_model import image_identity
from train.calibrate_relation_kan import validate_grid
from train.cifar_relation_batches import CifarQueryBatches
from train.cifar_relation_cache import CifarCLIPCache, CifarResNetCache
from train.cifar_session_data import load_cifar_session_data
from train.kan_session_data import save_session_support, session_lineage
from train.relation_kan_robust_training import evaluate_robust, finetune
from train.retrain_calibrated_relation_kan import state_digest
from train.retrain_kan_sessions import verify_or_write, write_json
from train.retrain_relation_kan_sessions import ExemplarBank, train as train_joint
from train.tune_relation_kan import model_from_checkpoint, tuning_configs


ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights/cifar100"
EMBEDDINGS = ROOT / "my_fscil_data/output_json/output_json/cifar100"
METHODS = ("joint", "fine_tuned", "calibrated", "scratch")
METRICS = ("clean", "ec_drop30", "feature_noise10", "combined", "robust_mean", "selection_score", "candidate_recall")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checkpoint_path(args, session, method):
    return args.checkpoint_dir / method / f"relation_kan_s{session:02d}.pth"


def save_checkpoint(path, checkpoint):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".pth.tmp")
    torch.save(checkpoint, temp)
    temp.replace(path)


def load_checkpoint(path, view, lineage, args):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (checkpoint["architecture"] != "RelationKAN" or checkpoint["session"] != view.session or
            checkpoint["dataset"] != "cifar100" or checkpoint["support"] != view.support or
            checkpoint["lineage"] != lineage or checkpoint["clip_k"] != args.clip_k or
            checkpoint["candidate_k"] != args.candidate_k or
            checkpoint["backbone_sha256"] != args.backbone_sha256):
        raise ValueError(f"Checkpoint protocol differs: {path}")
    return checkpoint


def make_batches(args, raw_cache, clip_cache, data, view, bank, phase):
    samples = view.train_samples if phase == "train" else view.test_samples
    print(f"Preparing {phase} features: {len(samples)} images", flush=True)
    items = clip_cache.candidates(samples, view.seen_classes, candidate_k=args.candidate_k,
                                  clip_k=args.clip_k, identities=data.identities)
    clip_cache.release_model()
    return CifarQueryBatches(samples, items, bank, data.identities, raw_cache, args)


def release_cuda(device):
    if device == "cuda":
        torch.cuda.empty_cache()


def cpu_state(model):
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def initial_joint(args, view, lineage, batches, directory):
    path = checkpoint_path(args, view.session, "joint")
    if path.exists():
        return load_checkpoint(path, view, lineage, args)
    config = dict(feature_dim=2048, projection_dim=64, relation_dim=64, hidden_dim=64,
                  grid_size=16, dropout=.1, ec_k=args.ec_k, clip_k=args.clip_k)
    torch.manual_seed(args.seed)
    model = RelationKAN(**config).to(args.device)
    print(f"CIFAR S{view.session} JOINT train from initial weights", flush=True)
    metadata = train_joint(model, batches, args)
    checkpoint = dict(format_version=1, architecture="RelationKAN", dataset="cifar100", session=view.session,
                      model_config=config, model_state=cpu_state(model), metadata=metadata,
                      backbone_path=str(WEIGHTS / "backbone_full.pth"), backbone_sha256=args.backbone_sha256,
                      embeddings_dir=str(EMBEDDINGS), clip_k=args.clip_k, ec_k=args.ec_k,
                      candidate_k=args.candidate_k, support=view.support, lineage=lineage)
    save_checkpoint(path, checkpoint)
    write_json(directory / "joint_training.json", metadata)
    del model
    release_cuda(args.device)
    return checkpoint


def validation(args, model, batches, checkpoint):
    return evaluate_robust(model, batches, checkpoint["metadata"]["val_indices"],
                           args.eval_batch_size, seed=args.evaluation_seed)


def trial(args, checkpoint, batches, configuration, reference, epochs):
    model, config = model_from_checkpoint(checkpoint, args.device, configuration["model"])
    settings = dict(configuration["train"], epochs=epochs,
                    min_clean_accuracy=reference["clean"] - .5,
                    min_robust_mean=reference["robust_mean"] - .5)
    state, report = finetune(model, batches, checkpoint["metadata"]["train_indices"],
                            checkpoint["metadata"]["val_indices"], settings, device=args.device)
    del model
    release_cuda(args.device)
    return config, state, report


def search_configuration(args, checkpoint, batches, configs, original_validation):
    path = args.run_dir / "validation_search.json"
    if path.exists():
        selected = load_json(path)["selected"]
        return next(config for config in configs if config["name"] == selected)
    trials = []
    for config in configs:
        print(f"CIFAR S0 validation search: {config['name']}", flush=True)
        _, _, report = trial(args, checkpoint, batches, config, original_validation, args.search_epochs)
        trials.append(dict(name=config["name"], report=report))
        write_json(args.run_dir / "validation_search_progress.json", {"trials": trials})
    ranking = [dict(name=row["name"], **row["report"]["best_validation"]) for row in trials]
    ranking.sort(key=lambda record: (record["clean"] >= original_validation["clean"] - .5 and
                                    record["robust_mean"] >= original_validation["robust_mean"] - .5,
                                    record["selection_score"]), reverse=True)
    selected = ranking[0]["name"]
    write_json(path, dict(selected=selected, baseline=original_validation, ranking=ranking, trials=trials))
    print(f"CIFAR validation-selected configuration: {selected}", flush=True)
    return next(config for config in configs if config["name"] == selected)


def fit_tuned(args, view, lineage, checkpoint, batches, configuration, reference, directory):
    path = checkpoint_path(args, view.session, "fine_tuned")
    if path.exists():
        return load_checkpoint(path, view, lineage, args)
    print(f"CIFAR S{view.session} robust fine-tuning", flush=True)
    model_config, state, report = trial(args, checkpoint, batches, configuration, reference, args.tune_epochs)
    tuned_val = report["best_validation"]
    chosen = configuration["name"]
    if (tuned_val["selection_score"] <= reference["selection_score"] or
            tuned_val["clean"] < reference["clean"] - .5 or tuned_val["robust_mean"] < reference["robust_mean"] - .5):
        chosen = "original"
        model_config, state = checkpoint["model_config"], checkpoint["model_state"]
    metadata = dict(configuration=chosen, original_validation=reference, tuned_validation=tuned_val,
                    report=report, attempted_configuration=configuration)
    result = dict(checkpoint, model_config=model_config, model_state=state, robust_tuning=metadata)
    save_checkpoint(path, result)
    write_json(directory / "fine_tune_validation.json", metadata)
    return result


def calibrate(args, view, lineage, original, tuned, batches, directory):
    # Use exactly the same validation-only fusion search as the CUB experiment.
    from train.calibrate_relation_kan import validate_grid

    path = checkpoint_path(args, view.session, "calibrated")
    if path.exists():
        return load_checkpoint(path, view, lineage, args)
    models = {"original": (original, {}),
              "attention_mild": (original, {"attention_temperature": 1.15, "uniform_attention_mix": .05}),
              "attention_uniform": (original, {"attention_temperature": 1.5, "uniform_attention_mix": .2})}
    if tuned["robust_tuning"]["configuration"] != "original":
        models["tuned"] = (tuned, {})
    all_records = []
    for name, (checkpoint, overrides) in models.items():
        model, _ = model_from_checkpoint(checkpoint, args.device,
                                         dict(overrides, relation_logit_weight=0., clip_logit_weight=0.))
        grid = validate_grid(model, batches, original["metadata"]["val_indices"], args)
        all_records.extend(dict(source=name, relation_logit_weight=relation, clip_logit_weight=clip, **metrics)
                           for (relation, clip), metrics in grid.items())
        del model
    reference = next(row for row in all_records if row["source"] == "original" and
                     row["relation_logit_weight"] == 0. and row["clip_logit_weight"] == 0.)
    eligible = [row for row in all_records if row["clean"] >= reference["clean"] - .5 and
                row["robust_mean"] >= reference["robust_mean"] - .5]
    best = max(eligible, key=lambda record: (record["selection_score"], record["clean"],
                                            -record["relation_logit_weight"] - record["clip_logit_weight"]))
    checkpoint, overrides = models[best["source"]]
    config = dict(checkpoint["model_config"], **dict(overrides, relation_logit_weight=best["relation_logit_weight"],
                                                    clip_logit_weight=best["clip_logit_weight"]))
    metadata = dict(selected=best, reference=reference, validation_grid=all_records)
    result = dict(checkpoint, model_config=config, fusion_tuning=metadata)
    save_checkpoint(path, result)
    write_json(directory / "fusion_validation.json", metadata)
    print(f"CIFAR S{view.session} calibrated: {best}", flush=True)
    release_cuda(args.device)
    return result


def scratch(args, view, lineage, original, calibrated, batches, configuration, directory):
    path = checkpoint_path(args, view.session, "scratch")
    if path.exists():
        return load_checkpoint(path, view, lineage, args)
    torch.manual_seed(args.seed)
    model = RelationKAN(**calibrated["model_config"]).to(args.device)
    initial_hash = state_digest(model.state_dict())
    source_hash = state_digest(calibrated["model_state"])
    if initial_hash == source_hash:
        raise RuntimeError("Fresh model matches calibrated parameters")
    settings = dict(configuration["train"], epochs=args.epochs, patience=args.patience, lr=args.lr)
    print(f"CIFAR S{view.session} scratch train with selected model configuration", flush=True)
    state, report = finetune(model, batches, original["metadata"]["train_indices"],
                            original["metadata"]["val_indices"], settings, device=args.device)
    final_hash = state_digest(state)
    if report["best_epoch"] <= 0 or final_hash in (initial_hash, source_hash):
        raise RuntimeError("No learned scratch checkpoint")
    report.update(train_from_random_initialization=True, initial_head_sha256=initial_hash,
                  calibrated_head_sha256=source_hash, trained_head_sha256=final_hash)
    result = dict(calibrated, model_state=state, metadata=report)
    save_checkpoint(path, result)
    write_json(directory / "scratch_training.json", report)
    del model
    release_cuda(args.device)
    return result


def test_all(args, data, view, raw_cache, clip_cache, bank, checkpoints, directory):
    test_batches = make_batches(args, raw_cache, clip_cache, data, view, bank, "test")
    test_ids = list(range(len(view.test_samples)))
    metrics = {}
    completed = {}
    # Reuse measurements only when both the architecture configuration and weight
    # bytes agree, so the four methods use identical inputs/perturbation masks.
    for method in METHODS:
        checkpoint = checkpoints[method]
        key = (json.dumps(checkpoint["model_config"], sort_keys=True), state_digest(checkpoint["model_state"]))
        if key in completed:
            metrics[method] = completed[key]
        else:
            print(f"CIFAR S{view.session} test {method}", flush=True)
            model, _ = model_from_checkpoint(checkpoint, args.device)
            metrics[method] = evaluate_robust(model, test_batches, test_ids, args.eval_batch_size,
                                              seed=args.evaluation_seed)
            completed[key] = metrics[method]
            del model
        write_json(directory / f"{method}_test.json", metrics[method])
        print(f"CIFAR S{view.session} {method}: clean={metrics[method]['clean']:.2f}% "
              f"robust={metrics[method]['robust_mean']:.2f}%", flush=True)
    if len({metrics[method]["candidate_recall"] for method in METHODS}) != 1:
        raise RuntimeError("Candidate retrieval changed between models")
    return metrics


def run_session(args, raw_cache, clip_cache, data, session, configs):
    view = data.view(session)
    directory = args.run_dir / f"s{session:02d}"
    result_path = directory / "summary.json"
    lineage = session_lineage(view, data.identities)
    if result_path.exists():
        for method in METHODS:
            load_checkpoint(checkpoint_path(args, session, method), view, lineage, args)
        return load_json(result_path)
    save_session_support(data, session, directory)
    verify_or_write(directory / "protocol.json", dict(seen_classes=view.seen_classes,
                    lineage=lineage, test_samples=view.test_samples,
                    support_counts={name: len(paths) for name, paths in view.support.items()}))
    print(f"CIFAR SESSION {session}: {len(view.seen_classes)} classes, train={len(view.train_samples)}, "
          f"test={len(view.test_samples)}, EC={sum(map(len, view.support.values()))}", flush=True)
    bank = ExemplarBank(view.support, data.identities, raw_cache, args.device)
    raw_cache.release_model()
    batches = make_batches(args, raw_cache, clip_cache, data, view, bank, "train")
    original = initial_joint(args, view, lineage, batches, directory)
    original_model, _ = model_from_checkpoint(original, args.device)
    reference = validation(args, original_model, batches, original)
    del original_model
    if session == 0:
        configuration = search_configuration(args, original, batches, configs, reference)
    else:
        selected = load_json(args.run_dir / "validation_search.json")["selected"]
        configuration = next(item for item in configs if item["name"] == selected)
    tuned = fit_tuned(args, view, lineage, original, batches, configuration, reference, directory)
    calibrated = calibrate(args, view, lineage, original, tuned, batches, directory)
    retrained = scratch(args, view, lineage, original, calibrated, batches, configuration, directory)
    del batches
    release_cuda(args.device)
    checkpoints = dict(joint=original, fine_tuned=tuned, calibrated=calibrated, scratch=retrained)
    metrics = test_all(args, data, view, raw_cache, clip_cache, bank, checkpoints, directory)
    summary = dict(session=session, seen_classes=len(view.seen_classes), train_queries=len(view.train_samples),
                   test_queries=len(view.test_samples), fusion=calibrated["fusion_tuning"]["selected"],
                   joint_epoch=original["metadata"]["best_epoch"], scratch_epoch=retrained["metadata"]["best_epoch"],
                   metrics=metrics, checkpoints={method: str(checkpoint_path(args, session, method)) for method in METHODS})
    write_json(result_path, summary)
    print(f"CIFAR SESSION {session} COMPLETE", flush=True)
    return summary


def summarize(directory, rows):
    averages = {method: {key: sum(row["metrics"][method][key] for row in rows) / len(rows) for key in METRICS}
                for method in METHODS}
    drop = {method: rows[0]["metrics"][method]["clean"] - rows[-1]["metrics"][method]["clean"]
            for method in METHODS}
    write_json(directory / "summary.json", dict(dataset="CIFAR-100", completed_sessions=len(rows), averages=averages,
                                               performance_drop=drop, sessions=rows))
    path = directory / "sessions.csv"
    temp = path.with_suffix(".csv.tmp")
    columns = ["session", "seen_classes", "train_queries", "test_queries", "joint_epoch", "scratch_epoch"]
    weights = ["relation_logit_weight", "clip_logit_weight"]
    fields = columns + weights + [f"{method}_{key}" for method in METHODS for key in METRICS]
    with temp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({**{key: row[key] for key in columns}, **{key: row["fusion"][key] for key in weights},
                             **{f"{method}_{key}": row["metrics"][method][key] for method in METHODS for key in METRICS}})
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_root", type=Path, required=True)
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--checkpoint_dir", type=Path, required=True)
    parser.add_argument("--clip_k", type=int, default=50)
    parser.add_argument("--ec_k", type=int, default=20)
    parser.add_argument("--candidate_k", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--relation_weight", type=float, default=.2)
    parser.add_argument("--search_epochs", type=int, default=6)
    parser.add_argument("--tune_epochs", type=int, default=8)
    parser.add_argument("--tune_patience", type=int, default=3)
    parser.add_argument("--train_batch_size", type=int, default=128)
    parser.add_argument("--eval_batch_size", type=int, default=256)
    parser.add_argument("--feature_batch_size", type=int, default=32)
    parser.add_argument("--clip_batch_size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--evaluation_seed", type=int, default=20261219)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.set_num_threads(4)
    for key in ("dataset_root", "run_dir", "checkpoint_dir"):
        setattr(args, key, getattr(args, key).resolve())
    args.backbone_sha256 = image_identity(WEIGHTS / "backbone_full.pth")
    configs = tuning_configs(SimpleNamespace(**dict(vars(args), epochs=args.tune_epochs, patience=args.tune_patience)))
    verify_or_write(args.run_dir / "run_config.json", dict(arguments={
        key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items() if key != "device"}, configs=configs))
    data = load_cifar_session_data(args.dataset_root)
    excluded_ec = {name: meta["excluded_test_overlap_paths"] for name, meta in data.ec_metadata.items()
                   if meta.get("excluded_test_overlap_paths")}
    verify_or_write(args.run_dir / "dataset_audit.json", dict(
        base_queries=len(data.base_samples),
        novel_queries=sum(map(len, data.novel_samples_by_class.values())),
        test_queries=sum(map(len, data.test_samples_by_class.values())),
        base_query_exclusions=data.base_query_exclusions,
        recovered_test_paths=data.recovered_test_paths,
        test_duplicate_count=data.test_duplicate_count,
        ec_test_overlap_exclusions=excluded_ec,
        remapped_paths=data.remapped_paths,
    ))
    print(f"CIFAR data audit: base_queries={len(data.base_samples)}, "
          f"exclusions={data.base_query_exclusions}, recovered_test={len(data.recovered_test_paths)}, "
          f"ec_test_overlap_excluded={sum(map(len, excluded_ec.values()))}", flush=True)
    raw_cache = CifarResNetCache(WEIGHTS, device=args.device, batch_size=args.feature_batch_size,
                                 cache_dir=args.run_dir / "frozen_resnet_features")
    clip_cache = CifarCLIPCache(EMBEDDINGS, device=args.device, batch_size=args.clip_batch_size,
                               cache_dir=args.run_dir / "clip_features")
    rows = []
    for session in range(9):
        rows.append(run_session(args, raw_cache, clip_cache, data, session, configs))
        summarize(args.run_dir, rows)


if __name__ == "__main__":
    main()
