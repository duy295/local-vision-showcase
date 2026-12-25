"""Retrain the CUB KAN on base queries and evaluate the expanded CLIP/EC pool."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from Model.kan_model import (
    CLIPExemplarPipelineConfig, image_identity, sample_lineage,
    ensure_disjoint, save_checkpoint, load_checkpoint,
)
from train.kan_fusion_ranker import normalize_name
from train.predict_all import _select_segment_representatives
from train.kan_topk_signals import generate_signals
from train.kan_topk_training import make_groups, train_batched, evaluate_batched


ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def selected_support(ec_dir, train_dir, seen_count):
    """Keep the original ranked EC subset, using numeric session class IDs."""
    class_dirs = {int(p.name.split(".", 1)[0]): p for p in train_dir.iterdir()
                  if p.is_dir() and p.name.split(".", 1)[0].isdigit()}
    ec_files = {int(p.name.split(".", 1)[0]): p for p in ec_dir.glob("*_Ec.json")}
    support = {}
    remapped = 0
    for index in range(1, seen_count + 1):
        class_name = class_dirs[index].name
        data = json.loads(ec_files[index].read_text(encoding="utf-8-sig"))
        if normalize_name(class_name) != normalize_name(data.get("class_folder", data["class_name"])):
            raise ValueError(f"EC class identity differs from training folder: {class_name}")
        entries = sorted(data["Ec"], key=lambda row: row["rank"])[:10]
        paths = []
        if len(entries) < 10:
            raise ValueError(f"Fewer than 10 original EC entries for {class_name}")
        for entry in entries:
            old = Path(entry["path"])
            path = train_dir / old.parent.name / old.name
            if not path.is_file():
                raise FileNotFoundError(path)
            remapped += int(old.resolve() != path.resolve())
            paths.append(str(path.resolve()))
        support[class_name] = _select_segment_representatives(paths, num_segments=3)
    return support, remapped


def collect_queries(directory, class_names, excluded_hashes=()):
    rows = []
    seen_hashes = set(excluded_hashes)
    skipped = 0
    for name in class_names:
        folder = directory / name
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                continue
            identity = image_identity(path)
            if identity in seen_hashes:
                skipped += 1
                continue
            seen_hashes.add(identity)
            rows.append({"image_path": str(path.resolve()), "true_class": name})
    return rows, skipped


def prepare(args):
    dataset = args.dataset_root.resolve()
    base_count = 100
    seen_count = base_count + 10 * args.session
    all_support, remapped = selected_support(ROOT / "Ec_result", dataset / "train", seen_count)
    base = {name: paths for name, paths in all_support.items() if int(name[:3]) <= base_count}
    all_support_hashes = {image_identity(path) for paths in all_support.values() for path in paths}
    train, excluded = collect_queries(dataset / "train", base, all_support_hashes)
    test, duplicate_test = collect_queries(dataset / "test", all_support)
    if duplicate_test:
        raise ValueError(f"Test contains {duplicate_test} repeated image identities")
    if not train or not test:
        raise ValueError("Empty train/test query split")
    lineage = sample_lineage(train, [path for paths in base.values() for path in paths])
    ensure_disjoint(test, lineage, [path for paths in all_support.values() for path in paths],
                    check_support_training=True)

    base_dir = args.run_dir / "ec_base"
    novel_dir = args.run_dir / "ec_novel"
    config = CLIPExemplarPipelineConfig(
        weights=str(ROOT / "weights"), ec_json_dir=str(base_dir),
        embeddings_dir=str(ROOT / "my_fscil_data/output_json/output_json/CUB200"),
        top_k=args.clip_k, ec_top_k=args.ec_k, candidate_pool_k=args.candidate_k,
        num_segments=0, image_per_ec=0,
    )
    summary = dict(dataset=str(dataset), session=args.session, base_classes=list(base),
                   seen_classes=list(all_support), support_counts={name: len(paths) for name, paths in all_support.items()},
                   train_queries=len(train), test_queries=len(test), excluded_train_images=excluded,
                   remapped_ec_paths=remapped, clip_k=args.clip_k, ec_k=args.ec_k,
                   candidate_k=args.candidate_k, base_support=base, all_support=all_support,
                   train=query_paths(train), test=query_paths(test))
    manifest = args.run_dir / "protocol.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != summary:
        raise ValueError("Existing run directory has a different dataset or Top-K protocol")
    write_json(base_dir / "Ec_all_classes.json", base)
    for name, paths in all_support.items():
        if name not in base:
            write_json(novel_dir / f"{name}_Ec.json",
                       {"class_name": name, "class_folder": name,
                        "Ec": [{"path": path, "rank": i + 1} for i, path in enumerate(paths)]})
    write_json(manifest, summary)
    write_json(args.run_dir / "train_manifest.json", train)
    write_json(args.run_dir / "test_manifest.json", test)
    print(json.dumps({key: summary[key] for key in ("session", "train_queries", "test_queries",
                       "excluded_train_images", "remapped_ec_paths", "clip_k", "ec_k", "candidate_k")}), flush=True)
    return base, all_support, train, test, config, lineage


def query_paths(samples):
    return [row["image_path"] for row in samples]


def signals_for(samples, support, config, path, args):
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
        if (payload["clip_top_k"] != config.top_k or payload["ec_top_k"] != config.ec_top_k or
                set(payload["selected_ec_classes"]) != set(support)):
            raise ValueError(f"Cached Top-K configuration differs: {path}")
        rows = payload["results"]
        if [Path(row["image_path"]).resolve() for row in rows] != [Path(p).resolve() for p in query_paths(samples)]:
            raise ValueError(f"Cached query identities differ: {path}")
        if [row["true_class"] for row in rows] != [row["true_class"] for row in samples]:
            raise ValueError(f"Cached query labels differ: {path}")
        return rows
    return generate_signals(samples, support, config.embeddings_dir, config.weights,
                            clip_k=config.top_k, ec_k=config.ec_top_k, device=args.device,
                            batch_size=args.score_batch_size, output_path=path)


def run(args):
    torch.set_num_threads(args.cpu_threads)
    base, all_support, train, test, config, lineage = prepare(args)
    if args.stage == "prepare":
        return
    if args.stage in ("train", "all"):
        signals = signals_for(train, base, config, args.run_dir / "train_signals.json", args)
        groups = make_groups(signals, config.candidate_pool_k)
        model, mean, std, metadata = train_batched(
            groups, epochs=args.epochs, patience=args.patience, device=args.device,
            batch_size=args.train_batch_size, lr=args.lr, seed=args.seed,
        )
        save_checkpoint(args.checkpoint, model, mean, std, metadata, config, lineage)
        write_json(args.run_dir / "training.json", metadata)
        print(f"Saved new KAN checkpoint: {args.checkpoint}", flush=True)
    if args.stage in ("test", "all"):
        model, checkpoint = load_checkpoint(args.checkpoint, args.device)
        if checkpoint["pipeline_config"] != asdict(config) or checkpoint["lineage"] != lineage:
            raise ValueError("Checkpoint protocol or training identities differ from this run")
        ensure_disjoint(test, checkpoint["lineage"], [p for paths in all_support.values() for p in paths],
                        check_support_training=True)
        signals = signals_for(test, all_support, config, args.run_dir / "test_signals.json", args)
        groups = make_groups(signals, config.candidate_pool_k)
        evaluation = evaluate_batched(model, groups, checkpoint["X_mean"].cpu().numpy(),
                                      checkpoint["X_std"].cpu().numpy(), device=args.device)
        write_json(args.run_dir / "evaluation.json", evaluation)
        print(json.dumps({key: value for key, value in evaluation.items() if key != "results"}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_root", type=Path, required=True)
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--stage", choices=("prepare", "train", "test", "all"), default="all")
    parser.add_argument("--session", type=int, default=9, choices=range(11))
    parser.add_argument("--clip_k", type=int, default=50)
    parser.add_argument("--ec_k", type=int, default=20)
    parser.add_argument("--candidate_k", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--score_batch_size", type=int, default=8)
    parser.add_argument("--train_batch_size", type=int, default=16)
    parser.add_argument("--cpu_threads", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    args.run_dir = args.run_dir.resolve()
    args.checkpoint = args.checkpoint.resolve()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    run(args)


if __name__ == "__main__":
    main()
