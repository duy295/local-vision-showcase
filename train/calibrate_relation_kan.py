"""Choose a relation-logit fusion weight on each session's validation set."""

import argparse
import json
from pathlib import Path

import torch

from Model.kan_model import image_identity
from train.kan_session_data import load_session_data
from train.relation_kan_features import ResNetFeatureCache
from train.relation_kan_robust_training import EVALUATION_SCENARIOS, _forward, _generator, evaluate_robust
from train.retrain_relation_kan_sessions import ExemplarBank
from train.retrain_kan_sessions import verify_or_write, write_json
from train.tune_relation_kan import (ROOT, ORIGINAL_WEIGHTS, CLIP_SOURCE, ORIGINAL_RUN, batches_for,
                                    load_original, model_from_checkpoint, summarize)


WEIGHTS = (0., .125, .25, .5, .75, 1., 1.5, 2.)
CLIP_WEIGHTS = (0., .25, .5, 1., 2.)
GRID = tuple((relation, clip) for relation in WEIGHTS for clip in CLIP_WEIGHTS)


@torch.no_grad()
def validate_grid(model, batches, indices, args):
    model.eval()
    projected = model.encode_features(batches.bank.features)
    device = batches.features.device
    weights = torch.tensor(GRID, device=device)
    relation_weights = weights[:, 0, None, None]
    clip_weights = weights[:, 1, None, None]
    results = {weight: {} for weight in GRID}
    for scenario, (drop, noise) in EVALUATION_SCENARIOS.items():
        mask_rng = _generator(device, args.evaluation_seed)
        noise_rng = _generator(device, args.evaluation_seed + 1)
        correct = torch.zeros(len(GRID), device=device, dtype=torch.long)
        for start in range(0, len(indices), args.eval_batch_size):
            rows = indices[start:start + args.eval_batch_size]
            out = _forward(model, batches, rows, drop_rate=drop, noise_rate=noise,
                           mask_rng=mask_rng, noise_rng=noise_rng, projected_support=projected)
            valid = batches.candidate_ids[rows] >= 0
            fuzzy = out["class_fuzzy_logits"].masked_fill(~valid, 0.)
            logits = (out["logits"].unsqueeze(0) + relation_weights * fuzzy.unsqueeze(0) +
                      clip_weights * out["clip_prior_logits"].unsqueeze(0))
            predictions = logits.argmax(dim=-1)
            correct += (predictions == batches.targets[rows][None, :]).sum(dim=1)
        for weight, count in zip(GRID, correct.tolist()):
            results[weight][scenario] = 100 * count / len(indices)
    for metrics in results.values():
        metrics["robust_mean"] = sum(metrics[name] for name in EVALUATION_SCENARIOS if name != "clean") / 3
        metrics["selection_score"] = (metrics["clean"] + metrics["robust_mean"]) / 2
    return results


def select_session(args, cache, data, session):
    view = data.view(session)
    original = load_original(args, data, view)
    tuned_path = args.tuned_weights / f"relation_kan_s{session:02d}.pth"
    tuned = torch.load(tuned_path, map_location="cpu", weights_only=True)
    if tuned["lineage"] != original["lineage"] or tuned["support"] != original["support"]:
        raise ValueError("Fine-tuned checkpoint does not use the original protocol")
    bank = ExemplarBank(view.support, data.identities, cache, args.device)
    batches = batches_for(args, cache, data, view, bank, "train")
    val_ids = original["metadata"]["val_indices"]
    models = {"original": (original, {}),
              "attention_mild": (original, {"attention_temperature": 1.15, "uniform_attention_mix": .05}),
              "attention_uniform": (original, {"attention_temperature": 1.5, "uniform_attention_mix": .2})}
    if tuned["robust_tuning"]["configuration"] != "original":
        models["tuned"] = (tuned, {})
    records = []
    for name, (checkpoint, overrides) in models.items():
        model, _ = model_from_checkpoint(checkpoint, args.device,
                                         dict(overrides, relation_logit_weight=0., clip_logit_weight=0.))
        grid = validate_grid(model, batches, val_ids, args)
        records.extend(dict(source=name, relation_logit_weight=relation, clip_logit_weight=clip, **metrics)
                       for (relation, clip), metrics in grid.items())
        del model
    reference = next(row for row in records if row["source"] == "original" and
                     row["relation_logit_weight"] == 0. and row["clip_logit_weight"] == 0.)
    eligible = [row for row in records if row["clean"] >= reference["clean"] - .5 and
                row["robust_mean"] >= reference["robust_mean"] - .5]
    best = max(eligible, key=lambda row: (row["selection_score"], row["clean"],
                                         -row["relation_logit_weight"]-row["clip_logit_weight"]))
    checkpoint, overrides = models[best["source"]]
    checkpoint["model_config"] = dict(checkpoint["model_config"], **dict(overrides,
                                      relation_logit_weight=best["relation_logit_weight"],
                                      clip_logit_weight=best["clip_logit_weight"]))
    checkpoint["fusion_tuning"] = dict(selected=best, reference=reference, validation_grid=records)
    path = args.checkpoint_dir / f"relation_kan_s{session:02d}.pth"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".pth.tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)
    write_json(args.run_dir / f"s{session:02d}" / "validation_fusion.json", checkpoint["fusion_tuning"])
    print(f"Session {session}: selected {best['source']} relation weight {best['relation_logit_weight']}, "
          f"CLIP weight {best['clip_logit_weight']}, "
          f"val clean={best['clean']:.2f} robust={best['robust_mean']:.2f}", flush=True)
    del batches, bank
    if args.device == "cuda":
        torch.cuda.empty_cache()
    return path


def test_session(args, cache, data, session, path):
    result_path = args.run_dir / f"s{session:02d}" / "robustness.json"
    if result_path.exists():
        return json.loads(result_path.read_text(encoding="utf-8"))
    view = data.view(session)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    previous_path = args.tuned_run / f"s{session:02d}" / "robustness.json"
    previous = json.loads(previous_path.read_text(encoding="utf-8"))
    before = previous["original"]
    best = checkpoint["fusion_tuning"]["selected"]
    if (best["relation_logit_weight"] == 0. and best["clip_logit_weight"] == 0. and
            best["source"] in ("original", "tuned")):
        after = previous["tuned"] if best["source"] == "tuned" else before
    else:
        bank = ExemplarBank(view.support, data.identities, cache, args.device)
        batches = batches_for(args, cache, data, view, bank, "test")
        model, _ = model_from_checkpoint(checkpoint, args.device)
        after = evaluate_robust(model, batches, list(range(len(view.test_samples))), args.eval_batch_size,
                                seed=args.evaluation_seed)
        del model, batches, bank
        if args.device == "cuda":
            torch.cuda.empty_cache()
    result = dict(session=session, seen_classes=len(view.seen_classes), test_queries=len(view.test_samples),
                  selected=f"{best['source']}, relation={best['relation_logit_weight']}, CLIP={best['clip_logit_weight']}",
                  original=before, tuned=after, checkpoint=str(path))
    write_json(result_path, result)
    print(f"TEST session {session}: clean {before['clean']:.2f} -> {after['clean']:.2f}, "
          f"robust {before['robust_mean']:.2f} -> {after['robust_mean']:.2f}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_root", type=Path, required=True)
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--checkpoint_dir", type=Path, required=True)
    parser.add_argument("--tuned_run", type=Path, required=True)
    parser.add_argument("--tuned_weights", type=Path, required=True)
    parser.add_argument("--original_weights", type=Path, default=ORIGINAL_WEIGHTS)
    parser.add_argument("--clip_source", type=Path, default=CLIP_SOURCE)
    parser.add_argument("--feature_cache", type=Path, default=ORIGINAL_RUN / "frozen_resnet_features")
    parser.add_argument("--clip_k", type=int, default=50)
    parser.add_argument("--candidate_k", type=int, default=100)
    parser.add_argument("--eval_batch_size", type=int, default=64)
    parser.add_argument("--evaluation_seed", type=int, default=20261219)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(4)
    for key in ("dataset_root", "run_dir", "checkpoint_dir", "tuned_run", "tuned_weights",
                "original_weights", "clip_source", "feature_cache"):
        setattr(args, key, getattr(args, key).resolve())
    args.backbone_sha256 = image_identity(ROOT / "weights/backbone_full.pth")
    verify_or_write(args.run_dir / "run_config.json", {"arguments": {
        k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "device"},
        "relation_weight_grid": list(WEIGHTS), "clip_weight_grid": list(CLIP_WEIGHTS)})
    data = load_session_data(args.dataset_root, novel_support_policy="all")
    cache = ResNetFeatureCache(ROOT / "weights", device=args.device, cache_dir=args.feature_cache)
    results = []
    for session in range(11):
        path = args.checkpoint_dir / f"relation_kan_s{session:02d}.pth"
        if not path.exists():
            path = select_session(args, cache, data, session)
        results.append(test_session(args, cache, data, session, path))
        summarize(args.run_dir, results)


if __name__ == "__main__":
    main()
