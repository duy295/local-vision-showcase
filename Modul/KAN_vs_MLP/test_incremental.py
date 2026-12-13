"""Compare a frozen Session-0 KAN/MLP pair with cumulative class memory."""

import argparse
from dataclasses import replace
from pathlib import Path
import re
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from Model.kan_model import (
    ImageScorePipeline, PipelineConfig, build_group_sample, canonical_path,
    collect_samples, ensure_disjoint, image_identity, predict_group, write_json,
)
from Modul.KAN_vs_MLP.compare import load_comparison_pair, validate_reference_support
from train import clip_topk_from_json_fixed as clip_api
from train.kan_fusion_ranker import normalize_name
from train.predict_all import _load_exemplars, get_class_exemplars_from_ec_json


def class_number(name):
    prefix = re.match(r"^(\d+)\.", name)
    if not prefix:
        raise ValueError(f"Expected a CUB class name with a numeric prefix: {name!r}")
    return int(prefix.group(1))


def require_classes(names, start, stop, source):
    ids = sorted(class_number(name) for name in names)
    if ids != list(range(start, stop + 1)):
        raise ValueError(f"Expected classes {start}–{stop} in {source}; found {ids}")


def subset_banks(pipeline, seen_classes):
    """Restrict before retrieval, preserving the stock ordering and top-k math."""
    allowed = {normalize_name(name) for name in seen_classes}
    banks = {}
    for name, bank in pipeline.banks.items():
        indices = [i for i, key in enumerate(bank["names"]) if key in allowed]
        banks[name] = dict(names=[bank["names"][i] for i in indices],
                           paths=[bank["paths"][i] for i in indices],
                           matrix=bank["matrix"][indices])
    return banks


class IncrementalSignals:
    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.features = {}
        self.fuzzy_scores = {}

    @torch.no_grad()
    def score(self, image_path, banks):
        pipeline = self.pipeline
        if image_path not in self.features:
            clip_feature = clip_api._encode_image_with_clip(
                image_path, pipeline.clip, pipeline.clip_preprocess, pipeline.device)
            fuzzy = pipeline.fuzzy.extract(pipeline._read_image(image_path).unsqueeze(0))
            self.features[image_path] = (clip_feature, fuzzy)
            self.fuzzy_scores[image_path] = {}
        clip_feature, fuzzy = self.features[image_path]
        cached = self.fuzzy_scores[image_path]
        output = {"image_path": image_path}
        clip_rankings = {name: clip_api._rank_with_bank(clip_feature, bank, pipeline.config.top_k)
                         for name, bank in banks.items()}
        classes = {name: [pipeline.class_by_key[normalize_name(item["class_name"])]
                          for item in ranking] for name, ranking in clip_rankings.items()}
        missing = [cls for cls in dict.fromkeys(cls for names in classes.values() for cls in names)
                   if cls not in cached]
        if missing:
            class_supports = [pipeline.support_cache[cls] for cls in missing]
            support_batch = tuple(torch.cat(branch) for branch in zip(*class_supports))
            counts = [support[0].shape[0] for support in class_supports]
            scored = pipeline.fuzzy.score_features(fuzzy, support_batch).split(counts)
            stats = torch.stack([torch.stack((scores.mean(), scores.sum()))
                                 for scores in scored]).tolist()
            cached.update((cls, (mean, total, count))
                          for cls, (mean, total), count in zip(missing, stats, counts))

        for name, clip_rows in clip_rankings.items():
            rows = []
            for cls in classes[name]:
                mean, total, count = cached[cls]
                rows.append(dict(class_raw=cls, mean_score=mean, total_score=total, reps_used=count))
            rows.sort(key=lambda row: row["mean_score"], reverse=True)
            for rank, row in enumerate(rows, 1):
                row["rank"] = rank
            output[name] = dict(top_k=rows, clip_topk=clip_rows)
        return output


def evaluate_session(session, seen_classes, samples, scorer, models, checkpoints, base_classes):
    pipeline = scorer.pipeline
    banks = subset_banks(pipeline, seen_classes)
    normalizations = {name: (checkpoint["X_mean"].cpu().numpy(), checkpoint["X_std"].cpu().numpy())
                      for name, checkpoint in checkpoints.items()}
    correct = dict.fromkeys(models, 0)
    base_correct = dict.fromkeys(models, 0)
    misses = base_count = 0
    for i, row in enumerate(samples, 1):
        label = row["true_class"]
        group = build_group_sample(scorer.score(row["image_path"], banks),
                                   pipeline.config.candidate_pool_k, label=label)
        misses += group.y_idx < 0
        is_base = class_number(label) <= base_classes
        base_count += is_base
        for name, model in models.items():
            result = predict_group(model, group, *normalizations[name], device=pipeline.device, top_k_out=1)
            matches = result["pred_key"] == group.true_key
            correct[name] += matches
            base_correct[name] += is_base and matches
        if i % 500 == 0:
            print(f"Session {session}: scored {i}/{len(samples)} queries", flush=True)
    total, novel_count = len(samples), len(samples) - base_count
    return dict(session=session, seen_classes=len(seen_classes), total_images=total,
                base_images=base_count, novel_images=novel_count, candidate_misses=misses,
                results={name: dict(correct=correct[name], accuracy=100 * correct[name] / total,
                                    base_top1=100 * base_correct[name] / base_count,
                                    novel_top1=(100 * (correct[name] - base_correct[name]) / novel_count
                                                if novel_count else None))
                         for name in models})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint_dir", required=True, type=Path)
    parser.add_argument("--novel_ec_dir", type=Path)
    parser.add_argument("--test_dir", required=True, type=Path)
    parser.add_argument("--output_dir", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--first_session", type=int, default=0)
    parser.add_argument("--last_session", type=int, default=10)
    parser.add_argument("--base_classes", type=int, default=100)
    parser.add_argument("--classes_per_session", type=int, default=10)
    parser.add_argument("--images_per_class", type=int, default=0)
    parser.add_argument("--cpu_threads", type=int, default=2)
    args = parser.parse_args(argv)
    if (not 0 <= args.first_session <= args.last_session or args.images_per_class < 0
            or min(args.base_classes, args.classes_per_session, args.cpu_threads) < 1):
        parser.error("Invalid session range or class/image/thread limits")
    if args.last_session and args.novel_ec_dir is None:
        parser.error("--novel_ec_dir is required for sessions above 0")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    torch.set_num_threads(args.cpu_threads)

    sessions = range(args.first_session, args.last_session + 1)
    summary_file = args.output_dir / f"summary_s{args.first_session}_to_s{args.last_session}.json"
    files = {s: args.output_dir / f"session_{s}.json" for s in sessions}
    for p in [summary_file, *files.values()]:
        if p.exists() or p.is_symlink():
            raise FileExistsError(f"Output already exists: {p}")

    models, checkpoints = load_comparison_pair(args.checkpoint_dir, args.device)
    config = PipelineConfig(**checkpoints["kan"]["pipeline_config"])
    if config.novel_ec_dir:
        raise ValueError("Incremental evaluation requires a base-only Session-0 comparison checkpoint")
    lineage = checkpoints["mlp"]["lineage"]
    base_ec = _load_exemplars(SimpleNamespace(**vars(config), support_dir="", ec_classes=None))
    require_classes(base_ec, 1, args.base_classes, "the recorded base EC")
    base_paths = {canonical_path(path) for paths in base_ec.values() for path in paths}
    validate_reference_support(base_paths, lineage)
    limit = args.base_classes + args.last_session * args.classes_per_session
    config = replace(config, ec_class_limit=limit,
                     novel_ec_dir=str(args.novel_ec_dir) if args.last_session else "")
    added_paths = set()
    novel_ec = {}
    if args.last_session:
        novel_ec = get_class_exemplars_from_ec_json(config.novel_ec_dir, config.num_segments,
                                                   config.image_per_ec, novel=True, strict=True)
        novel_ec = {name: paths for name, paths in novel_ec.items() if class_number(name) <= limit}
        require_classes(novel_ec, args.base_classes + 1, limit, "the cumulative novel EC")
        added_paths = {canonical_path(path) for paths in novel_ec.values() for path in paths} - base_paths
        if (added_paths.intersection(map(canonical_path, lineage["query_paths"])) or
                {image_identity(path) for path in added_paths}.intersection(lineage["query_sha256"])):
            raise ValueError("Novel EC support overlaps MLP training/validation queries by path or content")
    samples = collect_samples(directory=args.test_dir, labeled=True, class_limit=limit,
                              images_per_class=args.images_per_class)
    require_classes({s["true_class"] for s in samples}, 1, limit, "the test split")
    ensure_disjoint(samples, lineage, added_paths)
    pipeline = ImageScorePipeline(config, args.device)
    if pipeline.exemplars != {**base_ec, **novel_ec}:
        raise ValueError("Loaded EC class/support membership differs from the validated input")

    scorer = IncrementalSignals(pipeline)
    known_legacy = checkpoints["kan"].get("format_version") == 0
    report = dict(checkpoint_dir=canonical_path(args.checkpoint_dir),
                  base_ec_dir=config.ec_json_dir, novel_ec_dir=config.novel_ec_dir,
                  test_dir=canonical_path(args.test_dir), images_per_class=args.images_per_class,
                  shared_inputs_verified=True, shared_protocol_verified=not known_legacy,
                  kan_training_provenance_verified=not known_legacy, mask_future_classes=True,
                  requested_sessions=list(sessions), sessions=[])
    for session in sessions:
        stop = args.base_classes + session * args.classes_per_session
        seen = {name for name in pipeline.exemplars if class_number(name) <= stop}
        current = [row for row in samples if class_number(row["true_class"]) <= stop]
        result = evaluate_session(session, seen, current, scorer, models, checkpoints, args.base_classes)
        write_json(files[session], result)
        report["sessions"].append(result)
        write_json(summary_file, report)
        print(result, flush=True)


if __name__ == "__main__":
    main()
