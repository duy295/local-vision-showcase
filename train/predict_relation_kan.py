"""Predict a new image with a jointly trained relation-guided KAN checkpoint."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from Model.RelationKAN import RelationKAN
from Model.kan_model import canonical_path, image_identity
from train.relation_kan_features import ResNetFeatureCache, clip_items_for_samples
from train.retrain_kan_sessions import write_json
from train.retrain_relation_kan_sessions import ExemplarBank, QueryBatches


ROOT = Path(__file__).resolve().parents[1]


@torch.no_grad()
def predict(checkpoint_path, image_path, device="cpu", cache_dir=None, top_k=5):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("architecture") != "RelationKAN":
        raise ValueError("Expected a joint RelationKAN checkpoint")
    backbone_path = Path(checkpoint["backbone_path"])
    if image_identity(backbone_path) != checkpoint["backbone_sha256"]:
        raise ValueError("Frozen ResNet checkpoint does not match the training backbone")
    support = checkpoint["support"]
    lineage = checkpoint["lineage"]
    expected = dict(zip(lineage["support_paths"], lineage["support_sha256"]))
    identities = {}
    for path in {path for members in support.values() for path in members}:
        identity = image_identity(path)
        if identity != expected.get(canonical_path(path)):
            raise ValueError(f"Exemplar content differs from checkpoint memory: {path}")
        identities[path] = identity
    image = str(Path(image_path).resolve())
    identities[image] = image_identity(image)
    samples = [{"image_path": image}]
    embeddings_dir = checkpoint.get("embeddings_dir", str(ROOT / "my_fscil_data/output_json/output_json/CUB200"))
    items = clip_items_for_samples(samples, list(support), embeddings_dir,
                                  device=device, top_k=checkpoint["clip_k"])
    cache = ResNetFeatureCache(backbone_path.parent, device=device, cache_dir=cache_dir)
    bank = ExemplarBank(support, identities, cache, device)
    options = SimpleNamespace(device=device, clip_k=checkpoint["clip_k"], candidate_k=checkpoint["candidate_k"])
    batches = QueryBatches(samples, items, bank, identities, cache, options)
    model = RelationKAN(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    output = batches.forward(model, [0])
    candidates = batches.candidate_ids[0]
    probabilities = output["probabilities"][0]
    order = probabilities.argsort(descending=True)
    order = order[candidates[order] >= 0][:top_k].tolist()
    rows = []
    for position in order:
        class_id = int(candidates[position])
        weights = output["exemplar_weights"][0, position]
        memberships = output["exemplar_membership"][0, position]
        valid = output["member_mask"][0, position]
        exemplar_rows = [{"image_path": bank.class_paths[class_id][i], "weight": float(weights[i]),
                          "fuzzy_membership": float(memberships[i])}
                         for i in weights.argsort(descending=True).tolist() if valid[i]]
        rows.append(dict(class_name=bank.names[class_id], probability=float(probabilities[position]),
                         class_fuzzy_membership=float(output["class_membership"][0, position]),
                         exemplar_weights=exemplar_rows))
    return dict(image_path=image, session=checkpoint["session"], predicted_class=rows[0]["class_name"],
                candidate_probability_sum=float(probabilities.sum()), top_k=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--cache_dir", type=Path)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--output_json", type=Path)
    args = parser.parse_args()
    if args.top_k < 1:
        raise ValueError("top_k must be positive")
    result = predict(args.checkpoint, args.image, args.device, args.cache_dir, args.top_k)
    if args.output_json:
        write_json(args.output_json, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
