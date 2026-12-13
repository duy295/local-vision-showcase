"""Rank/select EC with cosine and predict query classes using cosine only."""
import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from Model.kan_model import canonical_path, collect_samples, image_identity, write_json
from Modul.Cosine.Ec_synthesizer_cosine import CosineECScorer, rank_cosine_exemplars, SCORE_FORMULA
from train.predict_all import _select_segment_representatives
from train.kan_fusion_ranker import normalize_name


def _class_order(name):
    match = re.match(r"^(\d+)\.", name)
    return (0, int(match.group(1)), name) if match else (1, 0, name.lower())


def load_cosine_entries(source, class_limit=0):
    """Select class files before validating image paths, preserving numeric IDs."""
    if class_limit < 0:
        raise ValueError("class_limit must be nonnegative")
    source = Path(source).resolve()
    if source.is_dir():
        files = sorted((p for p in source.iterdir() if p.is_file() and p.name.lower().endswith("_ec.json")),
                       key=lambda p: _class_order(p.name))
        if class_limit:
            files = files[:class_limit]
        if not files:
            files = [source / "Ec_all_classes.json"]
    else:
        files = [source]
    documents = []
    for file in files:
        payload = json.loads(file.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"Expected EC object in {file}")
        if "Ec" in payload:
            name = payload.get("class_folder") or payload.get("class_name") or file.stem
            documents.append((name, payload["Ec"], file))
        else:
            pairs = sorted(payload.items(), key=lambda pair: _class_order(pair[0]))
            if class_limit:
                pairs = pairs[:class_limit]
            documents.extend((name, value.get("Ec", []) if isinstance(value, dict) else value, file)
                             for name, value in pairs)
    result = {}
    for name, entries, file in documents:
        key = normalize_name(name)
        if key in result:
            raise ValueError(f"Duplicate EC class: {key}")
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"Expected nonempty EC list for {name}")
        selected = []
        for item in entries:
            row = dict(item) if isinstance(item, dict) else {"path": item}
            if not row.get("path"):
                raise ValueError(f"Missing EC image path for {name}")
            path = Path(row["path"])
            if not path.is_absolute():
                local = file.parent / path
                path = local if local.is_file() else ROOT / path
            if not path.is_file():
                raise FileNotFoundError(f"EC image not found: {path}")
            row.update(path=canonical_path(path), source=row.get("source", "unspecified"), source_json=str(file))
            selected.append(row)
        result[key] = dict(class_name=name, entries=selected)
    if not result:
        raise ValueError("No EC classes found")
    return result


def select_cosine_support(classes, scorer, *, image_per_ec=0, num_segments=5):
    if min(image_per_ec, num_segments) < 0:
        raise ValueError("image_per_ec/num_segments must be nonnegative")
    cache, selected = {}, {}
    for key, group in classes.items():
        entries = group["entries"]
        paths = [entry["path"] for entry in entries]
        triplet = scorer.extract_batch(paths)
        order, priorities = rank_cosine_exemplars(paths, triplet)
        if image_per_ec:
            order = order[:image_per_ec]
        ranked_paths = [paths[i] for i in order]
        representatives = _select_segment_representatives(ranked_paths, num_segments)
        indices = [paths.index(path) for path in representatives]
        cache[key] = tuple(part[indices] for part in triplet)
        selected[key] = dict(class_name=group["class_name"], entries=[dict(
            entries[i], cosine_rank=order.index(i) + 1, mean_cosine_score=priorities[i]) for i in indices])
    return cache, selected


def reject_support_queries(samples, classes):
    # Include every EC candidate, not merely the post-selection representatives.
    paths = {canonical_path(entry["path"]) for group in classes.values() for entry in group["entries"]}
    identities = {image_identity(path) for path in paths}
    for row in samples:
        path = canonical_path(row["image_path"])
        if path in paths or image_identity(path) in identities:
            raise ValueError(f"Cosine test query overlaps EC support (path/content): {path}")


@torch.no_grad()
def predict_samples(samples, classes, scorer, *, image_per_ec=0, num_segments=5, top_k=5):
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    reject_support_queries(samples, classes)
    cache, selected = select_cosine_support(classes, scorer, image_per_ec=image_per_ec,
                                             num_segments=num_segments)
    results, total, correct = [], 0, 0
    for sample in samples:
        query = scorer.extract_features(sample["image_path"])
        scores = []
        for key, support in cache.items():
            mean, summed, per_pair = scorer.score_query_vs_support(*query, *support)
            scores.append(dict(class_key=key, **{"class": classes[key]["class_name"]},
                               mean_score=mean, total_score=summed, reps_used=per_pair.numel()))
        scores.sort(key=lambda row: (-row["mean_score"], row["class_key"]))
        for rank, row in enumerate(scores, 1):
            row["rank"] = rank
        result = dict(image_path=sample["image_path"], pred_class=scores[0]["class"],
                      pred_key=scores[0]["class_key"], top_k=scores[:top_k])
        label = sample.get("true_class_raw") or sample.get("true_class") or ""
        if label:
            result.update(true_class=label, is_correct=normalize_name(label) == result["pred_key"])
            total += 1
            correct += int(result["is_correct"])
        results.append(result)
    return dict(selection="cosine", query_score="cosine", score_formula=SCORE_FORMULA,
                score_range=[0, 1], backbone=scorer.backbone_pth,
                selection_protocol="intra-class mean cosine excluding self -> top image_per_ec -> ranked segment representatives",
                image_per_ec=image_per_ec, num_segments=num_segments,
                selected_ec=selected, total_images=len(results), labeled_images=total,
                correct=correct, accuracy=100 * correct / total if total else None, results=results)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ec_json_dir", required=True, help="Candidate EC input; old rankings are ignored")
    parser.add_argument("--novel_ec_dir", default="")
    parser.add_argument("--ec_class_limit", type=int, default=0)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--test_image")
    source.add_argument("--test_dir")
    source.add_argument("--test_manifest")
    parser.add_argument("--labeled", action="store_true")
    parser.add_argument("--backbone_pth", default="weights/backbone_full.pth")
    parser.add_argument("--image_per_ec", type=int, default=0)
    parser.add_argument("--num_segments", type=int, default=5)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--class_limit", type=int, default=0)
    parser.add_argument("--images_per_class", type=int, default=0)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--cpu_threads", type=int, default=2)
    parser.add_argument("--output_json", default="output_json/cosine_predictions.json")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.cpu_threads <= 0 or args.ec_class_limit < 0:
        raise ValueError("cpu_threads positive; ec_class_limit nonnegative")
    torch.set_num_threads(args.cpu_threads)
    classes = load_cosine_entries(args.ec_json_dir, class_limit=args.ec_class_limit)
    if args.novel_ec_dir:
        novel = load_cosine_entries(args.novel_ec_dir)
        if set(classes).intersection(novel):
            raise ValueError("Base and novel EC class sets overlap")
        classes.update(novel)
    samples = collect_samples(directory=args.test_dir, manifest=args.test_manifest,
                              image=args.test_image, labeled=args.labeled,
                              class_limit=args.class_limit, images_per_class=args.images_per_class)
    scorer = CosineECScorer(args.backbone_pth, args.device)
    payload = predict_samples(samples, classes, scorer, image_per_ec=args.image_per_ec,
                               num_segments=args.num_segments, top_k=args.top_k)
    write_json(args.output_json, payload)
    print({key: payload[key] for key in ("total_images", "labeled_images", "correct", "accuracy")})


if __name__ == "__main__":
    main()
