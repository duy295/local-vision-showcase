"""Train and evaluate a separate KAN checkpoint at every CUB-200 FSCIL session."""

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

import torch

from Model.kan_model import CLIPExemplarPipelineConfig, load_checkpoint, save_checkpoint
from train.kan_fusion_ranker import normalize_name
from train.kan_session_data import load_session_data, save_session_support, session_lineage
from train.kan_session_signals import SessionSignalCache
from train.kan_topk_training import evaluate_batched, make_groups, train_batched


ROOT = Path(__file__).resolve().parents[1]
PREVIOUS_BASE = ROOT / "artifacts/kan_cub200_clip50_ec20_20261219"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False)
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify_or_write(path, value):
    if path.exists() and read_json(path) != value:
        raise ValueError(f"Existing experiment has a different protocol: {path}")
    if not path.exists():
        write_json(path, value)


def validate_signals(rows, samples, support, clip_k, ec_k):
    if len(rows) != len(samples):
        raise ValueError("Score cache does not contain every requested query")
    allowed = {normalize_name(name) for name in support}
    for row, sample in zip(rows, samples):
        if Path(row["image_path"]).resolve() != Path(sample["image_path"]).resolve():
            raise ValueError("Signal cache query order differs")
        if normalize_name(row["true_class"]) != normalize_name(sample["true_class"]):
            raise ValueError("Signal cache query label differs")
        for name in ("final_topk", "global_topk"):
            section = row[name]
            clip_keys = {normalize_name(x["class_name"]) for x in section["clip_topk"]}
            ec_keys = {normalize_name(x["class_raw"]) for x in section["top_k"]}
            if len(clip_keys) != min(clip_k, len(allowed)) or clip_keys - allowed:
                raise ValueError(f"Invalid CLIP candidates for {sample['image_path']}")
            if len(ec_keys) != min(ec_k, len(clip_keys)) or ec_keys - clip_keys:
                raise ValueError(f"Invalid Exemplar candidates for {sample['image_path']}")


def previous_base_signals(view, config):
    protocol_path = PREVIOUS_BASE / "protocol.json"
    scores_path = PREVIOUS_BASE / "train_signals.json"
    if not protocol_path.exists() or not scores_path.exists():
        return None
    protocol = read_json(protocol_path)
    if (protocol["base_support"] != view.support or
            protocol["train"] != [row["image_path"] for row in view.train_samples] or
            protocol["clip_k"] != config.top_k or protocol["ec_k"] != config.ec_top_k):
        return None
    rows = read_json(scores_path)["results"]
    validate_signals(rows, view.train_samples, view.support, config.top_k, config.ec_top_k)
    return rows


def signals_for(cache, data, view, config, phase, directory):
    path = directory / f"{phase}_signals.json"
    samples = view.train_samples if phase == "train" else view.test_samples
    if path.exists():
        rows = read_json(path)["results"]
    else:
        rows = previous_base_signals(view, config) if view.session == 0 and phase == "train" else None
        if rows is not None:
            print("Session 0: reusing verified base CLIP/EC scores", flush=True)
        else:
            rows = cache.generate(samples, view.support, clip_k=config.top_k,
                                  ec_k=config.ec_top_k, support_identities=data.identities)
        validate_signals(rows, samples, view.support, config.top_k, config.ec_top_k)
        write_json(path, {"clip_top_k": config.top_k, "ec_top_k": config.ec_top_k,
                          "selected_ec_classes": view.seen_classes, "results": rows})
        return rows
    validate_signals(rows, samples, view.support, config.top_k, config.ec_top_k)
    return rows


def class_accuracy(results, lower, upper):
    rows = [row for row in results if lower <= int(row["true_class"].split(".", 1)[0]) <= upper]
    return 100 * sum(row["is_correct"] for row in rows) / len(rows) if rows else None


def summarize_session(view, metadata, evaluation, checkpoint_path):
    best = next(row for row in metadata["history"] if row["epoch"] == metadata["best_epoch"])
    results = evaluation["results"]
    count = len(view.seen_classes)
    return dict(
        session=view.session, seen_classes=count, train_queries=len(view.train_samples),
        train_split=len(metadata["train_indices"]), val_split=len(metadata["val_indices"]),
        test_queries=evaluation["total_images"], epochs=len(metadata["history"]),
        best_epoch=metadata["best_epoch"], skipped_train=len(metadata["skipped_train_indices"]),
        first_train_loss=metadata["history"][0]["train_loss"], best_train_loss=best["train_loss"],
        train_candidate_recall=metadata["train_candidate_recall"],
        validation_accuracy=100 * metadata["best_val_acc"],
        accuracy=evaluation["accuracy"], candidate_recall=evaluation["candidate_recall"],
        conditional_accuracy=evaluation["conditional_accuracy"],
        base_accuracy=class_accuracy(results, 1, 100),
        novel_accuracy=class_accuracy(results, 101, count),
        new_class_accuracy=class_accuracy(results, count - 9, count) if view.session else None,
        conditional_nll=evaluation["conditional_nll"], conditional_brier=evaluation["conditional_brier"],
        checkpoint=str(checkpoint_path),
    )


def update_summary(run_dir, summaries):
    csv_path = run_dir / "sessions.csv"
    temp = csv_path.with_suffix(".csv.tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    temp.replace(csv_path)
    write_json(run_dir / "summary.json", {
        "completed_sessions": len(summaries), "sessions": summaries,
        "average_accuracy": sum(s["accuracy"] for s in summaries) / len(summaries),
        "performance_drop": summaries[0]["accuracy"] - summaries[-1]["accuracy"],
    })


def run_session(args, cache, data, session_id):
    view = data.view(session_id)
    directory = args.run_dir / f"s{session_id:02d}"
    checkpoint_path = args.checkpoint_dir / f"kan_s{session_id:02d}.pth"
    ec_dir = save_session_support(data, session_id, directory)
    lineage = session_lineage(view, data.identities)
    config = CLIPExemplarPipelineConfig(
        weights=str(ROOT / "weights"), ec_json_dir=str(ec_dir),
        embeddings_dir=str(ROOT / "my_fscil_data/output_json/output_json/CUB200"),
        top_k=args.clip_k, ec_top_k=args.ec_k, candidate_pool_k=args.candidate_k,
        num_segments=0, image_per_ec=0,
    )
    verify_or_write(directory / "protocol.json", {
        "session": session_id, "seen_classes": view.seen_classes,
        "support_counts": {name: len(paths) for name, paths in view.support.items()},
        "pipeline_config": asdict(config), "lineage": lineage,
        "test_samples": view.test_samples, "novel_support_policy": data.novel_support_policy,
        "training_score_support_exclusion": "exclude every exemplar with the query SHA-256",
    })
    print(f"SESSION {session_id} | classes={len(view.seen_classes)} | "
          f"train={len(view.train_samples)} | test={len(view.test_samples)} | "
          f"EC memberships={sum(map(len, view.support.values()))}", flush=True)
    if not checkpoint_path.exists():
        train_signals = signals_for(cache, data, view, config, "train", directory)
        train_groups = make_groups(train_signals, config.candidate_pool_k)
        model, mean, std, metadata = train_batched(
            train_groups, epochs=args.epochs, patience=args.patience, device=args.device,
            batch_size=args.train_batch_size, lr=args.lr, seed=args.seed, stratified=True,
        )
        metadata.update(session=session_id, training_support_self_matches_excluded=True,
                        novel_support_policy=data.novel_support_policy)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = checkpoint_path.with_suffix(".pth.tmp")
        save_checkpoint(temporary, model, mean, std, metadata, config, lineage)
        temporary.replace(checkpoint_path)
        write_json(directory / "training.json", metadata)
        del train_signals, train_groups, model
        print(f"Session {session_id} checkpoint saved: {checkpoint_path}", flush=True)
    model, checkpoint = load_checkpoint(checkpoint_path, args.device)
    metadata = checkpoint["metadata"]
    if checkpoint["pipeline_config"] != asdict(config) or checkpoint["lineage"] != lineage:
        raise ValueError(f"Checkpoint does not match session {session_id}")
    if metadata.get("session") != session_id or not metadata.get("training_support_self_matches_excluded"):
        raise ValueError(f"Checkpoint training protocol differs for session {session_id}")

    # Held-out scores and predictions are computed only after fitting this session's KAN.
    evaluation_path = directory / "evaluation.json"
    if evaluation_path.exists():
        evaluation = read_json(evaluation_path)
    else:
        test_signals = signals_for(cache, data, view, config, "test", directory)
        test_groups = make_groups(test_signals, config.candidate_pool_k)
        evaluation = evaluate_batched(model, test_groups, checkpoint["X_mean"].cpu().numpy(),
                                      checkpoint["X_std"].cpu().numpy(), device=args.device)
        write_json(evaluation_path, evaluation)
    if evaluation["labeled_images"] != len(view.test_samples):
        raise ValueError(f"Evaluation missed queries in session {session_id}")
    summary = summarize_session(view, metadata, evaluation, checkpoint_path)
    write_json(directory / "summary.json", summary)
    print(f"SESSION {session_id} COMPLETE | accuracy={summary['accuracy']:.2f}% | "
          f"candidate recall={summary['candidate_recall']:.2f}%", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_root", type=Path, required=True)
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--checkpoint_dir", type=Path, required=True)
    parser.add_argument("--novel_support_policy", choices=("all", "representatives", "top10"), default="all")
    parser.add_argument("--clip_k", type=int, default=50)
    parser.add_argument("--ec_k", type=int, default=20)
    parser.add_argument("--candidate_k", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--score_batch_size", type=int, default=16)
    parser.add_argument("--train_batch_size", type=int, default=16)
    parser.add_argument("--cpu_threads", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--end_session", type=int, choices=range(11), default=10)
    args = parser.parse_args()
    args.run_dir = args.run_dir.resolve()
    args.checkpoint_dir = args.checkpoint_dir.resolve()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.set_num_threads(args.cpu_threads)
    protocol = {key: value for key, value in vars(args).items() if key not in ("device", "end_session", "cpu_threads")}
    protocol = {key: str(value.resolve()) if isinstance(value, Path) else value for key, value in protocol.items()}
    verify_or_write(args.run_dir / "run_config.json", protocol)
    data = load_session_data(args.dataset_root, novel_support_policy=args.novel_support_policy)
    cache = SessionSignalCache(ROOT / "weights", ROOT / "my_fscil_data/output_json/output_json/CUB200",
                               device=args.device, batch_size=args.score_batch_size,
                               cache_dir=args.run_dir / "feature_cache")
    summaries = []
    for session_id in range(args.end_session + 1):
        summaries.append(run_session(args, cache, data, session_id))
        update_summary(args.run_dir, summaries)


if __name__ == "__main__":
    main()
