"""Build VietForest exemplar sets from a trained fuzzy run."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from Model.FuzzyModel import FuzzyModel
from src.bioclip_plants import (
    PROJECT_ROOT, encode_class_text, encode_image_batch, exemplar_taxonomy_prompt,
    load_bioclip, positive_int, read_classes,
)
from train.Ec_generate import compute_class_rankings
from train.Ec_synthesizer import BaseClassEC, score_segments, segment_base_ec, select_exemplars
from train.vietforest_fuzzy import DEFAULT_CLASSES, NORMALIZE, extract_support
from utils.vietforest import PlantImages, load_splits, natural_path_key, scan_split, unique_rows, write_json


CLEAN_TRANSFORM = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(), NORMALIZE,
])


def class_metadata(class_id, catalog):
    return {
        "class_id": class_id,
        "class_name": class_id,
        "scientific_name": catalog[class_id]["scientific_name"],
        "family": catalog[class_id]["family"],
    }


def fuzzy_features(fuzzy, root, rows, class_ids, batch_size):
    images = PlantImages(root, rows, class_ids, CLEAN_TRANSFORM)
    features, _ = extract_support(fuzzy, DataLoader(images, batch_size=batch_size))
    return tuple(branch.cpu() for branch in features)


def save_sets(output_dir, records, config):
    output_dir.mkdir(parents=True, exist_ok=False)
    for class_id, record in records.items():
        write_json(output_dir / f"{class_id}_Ec.json", record)
    write_json(output_dir / "Ec_all_classes.json", {
        class_id: record["Ec"] for class_id, record in records.items()
    })
    write_json(output_dir / "ec_config.json", config)
    print(f"Saved {len(records)} exemplar sets to {output_dir}")


def base_sets(fuzzy, root, splits, catalog, batch_size, ec_size):
    class_ids = splits["class_ids"]
    rows = splits["splits"]["train"]
    indices = defaultdict(list)
    for idx, row in enumerate(rows):
        indices[row["class_id"]].append(idx)
    paths = [str(root / row["path"]) for row in rows]
    relative = {path: row["path"] for path, row in zip(paths, rows)}
    features = fuzzy_features(fuzzy, root, rows, class_ids, batch_size)
    records = {}
    for label, class_id in enumerate(class_ids):
        picked = compute_class_rankings(
            indices[class_id], *features, paths, fuzzy.relation, fuzzy.combiner, fuzzy.device,
        )[:ec_size]
        for exemplar in picked:
            exemplar["relative_path"] = relative[exemplar["path"]]
        records[class_id] = {
            **class_metadata(class_id, catalog),
            "class_idx": label,
            "num_images_in_class": len(indices[class_id]),
            "ec_size_requested": ec_size,
            "ec_size_actual": len(picked),
            "Ec": picked,
        }
    return records


def read_base_rows(base_ec_dir, splits):
    train_rows = {row["path"]: row for row in splits["splits"]["train"]}
    base_rows = {}
    for class_id in splits["class_ids"]:
        path = base_ec_dir / f"{class_id}_Ec.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        exemplars = record.get("Ec")
        if record.get("class_id") != class_id or not exemplars:
            raise ValueError(f"Invalid base exemplar set in {path}")
        paths = [item.get("relative_path") for item in exemplars]
        if len(set(paths)) != len(paths):
            raise ValueError(f"Duplicate exemplar paths in {path}")
        rows = [train_rows.get(relative) for relative in paths]
        if any(row is None or row["class_id"] != class_id for row in rows):
            raise ValueError(f"Base exemplar outside its training class in {path}")
        base_rows[class_id] = rows
    return base_rows


def read_fewshots(root, requested, shots, catalog, split):
    ids = sorted({value.zfill(5) for value in requested})
    if not set(ids) <= catalog.keys() or set(ids) & set(split["class_ids"]):
        raise ValueError("Few-shot IDs must be known VietForest classes outside the fuzzy training split.")
    by_id = scan_split(root, root, catalog, set(ids))
    unique_rows({"fewshot": by_id}, keep_split=True)
    reserved = {row["sha256"] for rows in split["splits"].values() for row in rows}
    selected = {}
    for class_id in ids:
        rows = sorted(by_id.get(class_id, []), key=natural_path_key)
        if len(rows) < shots:
            raise ValueError(f"Class {class_id} needs {shots} distinct few-shot images under {root}")
        rows = rows[:shots]
        if any(row["sha256"] in reserved for row in rows):
            raise ValueError(f"A few-shot image for {class_id} duplicates an image in the base split.")
        selected[class_id] = rows
    return selected


def bioclip_images(paths, model, preprocess, device, batch_size):
    return torch.cat([
        encode_image_batch(paths[start:start + batch_size], model, preprocess, device)
        for start in range(0, len(paths), batch_size)
    ])


class FuzzySegmentScorer:
    def __init__(self, fuzzy):
        self.fuzzy = fuzzy

    def score_query_vs_support(self, q_final, q_global, q_patch, s_final, s_global, s_patch):
        scores = self.fuzzy.score_features((q_final, q_global, q_patch), (s_final, s_global, s_patch))
        return scores.mean().item(), scores.sum().item(), scores


@torch.inference_mode()
def novel_sets(fuzzy, root, base_rows, fewshot_root, fewshots, catalog, args):
    model, preprocess, tokenizer, device = load_bioclip(args.bioclip_model_dir.resolve(), str(fuzzy.device))
    prompts = {class_id: exemplar_taxonomy_prompt(catalog[class_id]) for class_id in base_rows}
    class_ids, text = encode_class_text(
        {class_id: {"prompts": [prompt]} for class_id, prompt in prompts.items()},
        model, tokenizer, device, args.batch_size,
    )
    scorer = FuzzySegmentScorer(fuzzy)
    donors = {}
    donor_segments = {}
    donor_features = {}
    records = {}
    for class_id, rows in fewshots.items():
        fewshot_paths = [fewshot_root / row["path"] for row in rows]
        fewshot_bioclip = bioclip_images(fewshot_paths, model, preprocess, device, args.batch_size)
        mean_cosines = (fewshot_bioclip @ text.T).mean(dim=0)
        top = mean_cosines.argsort(descending=True, stable=True)[:args.donor_classes].tolist()
        shortlist = [class_ids[index] for index in top]
        fewshot_feats = fuzzy_features(fuzzy, fewshot_root, rows, [class_id], args.batch_size)
        for text_index, donor_id in zip(top, shortlist):
            if donor_id in donors:
                continue
            samples = base_rows[donor_id]
            paths = [root / row["path"] for row in samples]
            features = fuzzy_features(fuzzy, root, samples, [donor_id], args.batch_size)
            ec = BaseClassEC(
                donor_id, donor_id, list(map(str, paths)),
                bioclip_images(paths, model, preprocess, device, args.batch_size).cpu(),
                text[text_index:text_index + 1].cpu(),
                *features,
            )
            donors[donor_id] = ec
            donor_segments[donor_id] = segment_base_ec(ec)
            for index, path in enumerate(paths):
                donor_features[str(path)] = (donor_id, tuple(branch[index:index + 1] for branch in features))

        segments = [segment for donor in shortlist for segment in donor_segments[donor]]
        segment_scores = score_segments(
            list(map(str, fewshot_paths)), fewshot_bioclip.cpu(), segments, donors, scorer, fewshot_feats,
        )
        cache = {path: donor_features[path][1] for score in segment_scores for path in score.top_exemplar_paths}
        chosen, _, debug = select_exemplars(
            segment_scores, donors, scorer, cache, max_exemplars=args.donor_exemplars,
        )

        ec_items = []
        for index, path in enumerate(fewshot_paths):
            support = tuple(branch[index:index + 1] for branch in fewshot_feats)
            score = fuzzy.score_features(fewshot_feats, support).mean().item()
            ec_items.append({
                "path": str(path), "rank": len(ec_items) + 1, "mean_similarity": score,
                "mean_similarity_to_fewshot_backbone": score, "source": "fewshot", "weight": 3.0,
            })
        for path in chosen:
            donor_id, support = donor_features[path]
            score = fuzzy.score_features(fewshot_feats, support).mean().item()
            ec_items.append({
                "path": path, "rank": len(ec_items) + 1, "mean_similarity": score,
                "mean_similarity_to_fewshot_backbone": score, "source": "synthesized",
                "weight": 1.0, "donor_class_id": donor_id,
            })
        records[class_id] = {
            **class_metadata(class_id, catalog),
            "class_idx": int(class_id),
            "class_folder": class_id,
            "num_images_in_class": len(rows),
            "ec_size_requested": len(rows) + args.donor_exemplars,
            "ec_size_actual": len(ec_items),
            "num_fewshot": len(rows),
            "num_synthesized": len(chosen),
            "construction_clip": True,
            "related_base_classes": [
                {
                    **class_metadata(class_ids[index], catalog),
                    "class_key": class_ids[index],
                    "prompt": prompts[class_ids[index]],
                    "cosine_similarity": mean_cosines[index].item(),
                }
                for index in top
            ],
            "Ec": ec_items,
            "debug": debug,
        }
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for mode in ("base", "novel"):
        cmd = commands.add_parser(mode)
        cmd.add_argument("--dataset-root", type=Path, required=True)
        cmd.add_argument("--run-dir", type=Path, required=True, help="Completed fuzzy training run.")
        cmd.add_argument("--output-dir", type=Path, required=True)
        cmd.add_argument("--classes", type=Path, default=DEFAULT_CLASSES)
        cmd.add_argument("--batch-size", type=positive_int, default=16)
        cmd.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
        if mode == "base":
            cmd.add_argument("--ec-size", type=positive_int, default=20)
        else:
            cmd.add_argument("--base-ec-dir", type=Path, required=True)
            cmd.add_argument("--fewshot-root", type=Path, required=True)
            cmd.add_argument("--novel-ids", nargs="+", required=True)
            cmd.add_argument("--shots", type=positive_int, default=5)
            cmd.add_argument("--donor-classes", type=positive_int, default=10)
            cmd.add_argument("--donor-exemplars", type=positive_int, default=30)
            cmd.add_argument("--bioclip-model-dir", type=Path, default=PROJECT_ROOT / "weights" / "bioclip")
    args = parser.parse_args()

    try:
        if args.output_dir.exists():
            raise FileExistsError(f"Choose a new output directory: {args.output_dir}")
        root = args.dataset_root.resolve(strict=True)
        catalog = read_classes(args.classes)
        splits = load_splits(root, args.run_dir / "splits.json", catalog)
        device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        fuzzy = FuzzyModel.load(args.run_dir, device=device, profile="ec_generate")
        if args.command == "base":
            records = base_sets(fuzzy, root, splits, catalog, args.batch_size, args.ec_size)
            config = {"selection": "fuzzy", "ec_size": args.ec_size}
        else:
            fewshot_root = args.fewshot_root.resolve(strict=True)
            base_rows = read_base_rows(args.base_ec_dir, splits)
            fewshots = read_fewshots(fewshot_root, args.novel_ids, args.shots, catalog, splits)
            records = novel_sets(fuzzy, root, base_rows, fewshot_root, fewshots, catalog, args)
            config = {
                "selection": "bioclip_cosine_then_fuzzy", "shots": args.shots,
                "donor_classes": args.donor_classes, "donor_exemplars": args.donor_exemplars,
            }
        save_sets(args.output_dir, records, config)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
