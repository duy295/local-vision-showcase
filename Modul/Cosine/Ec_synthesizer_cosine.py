"""Cosine-only counterpart of train/Ec_synthesizer.py; no CLIP/relation weights."""
import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from backbone.feature_extract import HybridResNetBackbone
from backbone.calculate_score import cosine_triplet
from Model.FuzzyModel import load_checkpoint
from Model.kan_model import canonical_path, collect_samples, image_identity, write_json
from train import Ec_synthesizer as original

SCORE_FORMULA = "(mean(cos(final_q,final_s), cos(global_q,global_s), cos(patch_q,patch_s)) + 1) / 2"


class CosineECScorer(original.ECScorer):
    """Reuse original preprocessing/feature extraction, load only backbone.

    Disk feature caching is deliberately disabled; duplicate stems and changing
    checkpoint files cannot reuse another image's cached features.
    """
    def __init__(self, backbone_pth, device="cpu"):
        self.backbone_pth = canonical_path(backbone_pth)
        super().__init__(str(Path(self.backbone_pth).parent), device=device, feat_cache_dir=None)

    def load(self):
        if self._loaded:
            return
        self.backbone = HybridResNetBackbone(pretrained=False).to(self.device)
        load_checkpoint(self.backbone, self.backbone_pth, device=self.device)
        self.backbone.eval().requires_grad_(False)
        self._loaded = True

    @torch.no_grad()
    def score_query_vs_support(self, q_feat, q_global, q_patch,
                               s_feat, s_global, s_patch):
        query = (q_feat, q_global, q_patch)
        support = (s_feat, s_global, s_patch)
        scores = cosine_triplet(query, support)
        return float(scores.mean()), float(scores.sum()), scores


@torch.no_grad()
def rank_cosine_exemplars(paths, triplet):
    """Intra-class mean pair score, excluding self, independent of old EC rank."""
    n = len(paths)
    if not n or any(part.shape[0] != n for part in triplet):
        raise ValueError("Expected nonempty paths and matching feature triples")
    priorities = []
    for i in range(n):
        query = tuple(part[i:i + 1] for part in triplet)
        scores = cosine_triplet(query, triplet)
        if n > 1:
            mask = torch.arange(n, device=scores.device) != i
            mean = float(scores[mask].mean())
        else:
            mean = float(scores[0])
        priorities.append(mean)
    order = sorted(range(n), key=lambda i: (-priorities[i], canonical_path(paths[i])))
    return order, priorities


class CosineECSynthesizer(original.ECSynthesizer):
    def __init__(self, base_ec_dir, base_classes, backbone_pth, device="cpu",
                 n_segments=5, n_repr_per_seg=4, top_n_classes=10,
                 top_k_per_img=20, consensus_threshold=3, visual_dedup_thresh=.9,
                 max_exemplars=30, top_exemplars_per_seg=5,
                 fewshot_emphasis_weight=3., hybrid_lambda=.6):
        if min(n_segments, n_repr_per_seg, top_n_classes, top_k_per_img,
               consensus_threshold, top_exemplars_per_seg) <= 0 or max_exemplars < 0:
            raise ValueError("Segment/vote/top-k counts must be positive; max_exemplars nonnegative")
        if not 0 <= hybrid_lambda <= 1 or not -1 <= visual_dedup_thresh <= 1:
            raise ValueError("hybrid_lambda must be [0,1] and dedup cosine threshold [-1,1]")
        self.top_n_classes = top_n_classes
        self.top_k_per_img = top_k_per_img
        self.consensus_threshold = consensus_threshold
        self.visual_dedup_thresh = visual_dedup_thresh
        self.max_exemplars = max_exemplars
        self.top_exemplars_per_seg = top_exemplars_per_seg
        self.fewshot_emphasis_weight = fewshot_emphasis_weight
        self.hybrid_lambda = hybrid_lambda
        self.device = device
        self.clip_topk_map = None
        self.clip_topk_field = "final_topk"
        self.clip = None
        self.ec_scorer = CosineECScorer(backbone_pth, device)
        self.ec_dict = original.load_base_ec(base_ec_dir, base_classes, None, self.ec_scorer)
        if not self.ec_dict:
            raise ValueError("No valid base EC images loaded")
        if len(self.ec_dict) != len(base_classes):
            raise ValueError("Some selected base EC classes are missing images or have duplicate normalized names")
        self.base_selection = {}
        self.segments = {}
        for key, ec in self.ec_dict.items():
            triplet = (ec.ec_feat, ec.ec_global, ec.ec_patch)
            order, priorities = rank_cosine_exemplars(ec.image_paths, triplet)
            self.base_selection[key] = [dict(path=canonical_path(ec.image_paths[i]),
                                             rank=rank, mean_cosine_score=priorities[i])
                                        for rank, i in enumerate(order, 1)]
            ec.image_paths = [ec.image_paths[i] for i in order]
            ec.image_feats = ec.image_feats[order]
            ec.ec_feat, ec.ec_global, ec.ec_patch = (part[order] for part in triplet)
            self.segments[key] = original.segment_base_ec(ec, n_segments, n_repr_per_seg)

    def synthesize(self, class_folder_name, class_idx, few_shot_paths,
                   ec_size_requested=30, output_dir=None):
        if not few_shot_paths:
            raise ValueError("Novel class requires training few-shot images")
        donor_paths = [path for ec in self.ec_dict.values() for path in ec.image_paths]
        donor_hashes = {image_identity(path) for path in donor_paths}
        if any(image_identity(path) in donor_hashes for path in few_shot_paths):
            raise ValueError("Novel few-shot images overlap base EC donor content")
        payload = super().synthesize(class_folder_name, class_idx, few_shot_paths,
                                     ec_size_requested, output_dir=None)
        if not payload:
            raise ValueError(f"No cosine EC could be synthesized for {class_folder_name}")
        payload.update(selection="cosine", score_formula=SCORE_FORMULA, score_range=[0, 1],
                       related_class_metric="signed cosine of final feature to base-class final-feature centroid",
                       ec_metric="cosine_triplet, averaged over three backbone feature branches",
                       backbone=self.ec_scorer.backbone_pth, construction_clip=False,
                       base_selection=self.base_selection,
                       input_fewshot_paths=[canonical_path(path) for path in few_shot_paths],
                       input_fewshot_sha256=[image_identity(path) for path in few_shot_paths],
                       donor_paths=[canonical_path(path) for path in donor_paths],
                       donor_sha256=[image_identity(path) for path in donor_paths])
        # Keep legacy fields for compatibility; add a plainly named cosine value.
        for entry in payload["Ec"]:
            entry["mean_cosine_similarity_to_fewshot"] = entry.get("mean_similarity_to_fewshot_backbone")
        if output_dir:
            filename = f"{class_idx:03d}.{original.normalize_name(payload['class_name'])}_Ec.json"
            write_json(Path(output_dir) / filename, payload)
        return payload


def discover_base_classes(base_ec_dir, limit=100):
    root = Path(base_ec_dir)
    files = sorted(root.glob("*_Ec.json"))
    if files:
        names = [file.stem[:-3] for file in files]
    else:
        names = sorted(folder.name for folder in root.iterdir() if folder.is_dir()
                       and any(p.suffix.lower() in original.IMG_EXTS for p in folder.iterdir()))
    return names[:limit] if limit else names


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base_ec_dir", required=True)
    parser.add_argument("--base_class_limit", type=int, default=100)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--fewshot_dir", help="Training-only novel class image directories")
    source.add_argument("--fewshot_manifest", help="Training-only JSON {image_path,true_class} records")
    parser.add_argument("--n_shots", type=int, default=10)
    parser.add_argument("--class_limit", type=int, default=0)
    parser.add_argument("--backbone_pth", default="weights/backbone_full.pth")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--n_segments", type=int, default=5)
    parser.add_argument("--n_repr_per_seg", type=int, default=4)
    parser.add_argument("--top_n_classes", type=int, default=10)
    parser.add_argument("--top_k_per_img", type=int, default=20)
    parser.add_argument("--consensus_t", type=int, default=3)
    parser.add_argument("--dedup_thresh", type=float, default=.9)
    parser.add_argument("--max_exemplars", type=int, default=30)
    parser.add_argument("--top_per_seg", type=int, default=5)
    parser.add_argument("--emphasis", type=float, default=3.)
    parser.add_argument("--hybrid_lambda", type=float, default=.6)
    parser.add_argument("--first_class_idx", type=int, default=101)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--cpu_threads", type=int, default=2)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.n_shots <= 0 or args.cpu_threads <= 0 or min(args.base_class_limit, args.class_limit) < 0:
        raise ValueError("n_shots/cpu_threads positive; class limits nonnegative")
    torch.set_num_threads(args.cpu_threads)
    rows = collect_samples(directory=args.fewshot_dir, manifest=args.fewshot_manifest,
                           labeled=True, class_limit=args.class_limit, images_per_class=args.n_shots)
    by_class = {}
    for row in rows:
        name = row.get("true_class_raw") or row["true_class"]
        by_class.setdefault(name, []).append(row["image_path"])
    for name in by_class:
        by_class[name] = by_class[name][:args.n_shots]
        if len(by_class[name]) != args.n_shots:
            raise ValueError(f"{name} needs {args.n_shots} distinct few-shot images")
    base_classes = discover_base_classes(args.base_ec_dir, args.base_class_limit)
    synth = CosineECSynthesizer(
        args.base_ec_dir, base_classes, args.backbone_pth, args.device,
        args.n_segments, args.n_repr_per_seg, args.top_n_classes, args.top_k_per_img,
        args.consensus_t, args.dedup_thresh, args.max_exemplars, args.top_per_seg,
        args.emphasis, args.hybrid_lambda)
    results = {}
    for position, (name, paths) in enumerate(sorted(by_class.items())):
        prefix = re.match(r"^(\d+)\.", name)
        index = int(prefix.group(1)) if prefix else args.first_class_idx + position
        if original.normalize_name(name) in synth.ec_dict:
            raise ValueError(f"Novel class overlaps a base donor class: {name}")
        results[name] = synth.synthesize(name, index, paths, len(paths) + args.max_exemplars,
                                         args.output_dir)
    write_json(Path(args.output_dir) / "cosine_synthesis_summary.json",
               dict(selection="cosine", score_formula=SCORE_FORMULA,
                    backbone=canonical_path(args.backbone_pth), classes={name: dict(
                        num_fewshot=p["num_fewshot"], num_synthesized=p["num_synthesized"],
                        ec_size_actual=p["ec_size_actual"]) for name, p in results.items()}))
    print(f"Saved cosine EC for {len(results)} novel classes in {args.output_dir}")


if __name__ == "__main__":
    main()
