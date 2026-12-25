"""Train and run the repo's fuzzy/exemplar/KAN classifier on WaRP-C object crops."""

import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import open_clip
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from Model.FuzzyModel import FuzzyModel
from Model.kan_model import build_group_sample, predict_group
from backbone.loss import StructureAwareClipLoss
from train.Ec_generate import compute_class_rankings
from train.Ec_synthesizer import BaseClassEC, score_segments, segment_base_ec, select_exemplars
from train.kan_fusion_ranker import KANRanker, compute_auxiliary_loss, compute_sample_loss_weight
from train.vietforest_exemplars import FuzzySegmentScorer
from train.vietforest_fuzzy import LOSS_PARAMETERS, NORMALIZE, save_checkpoint


ROOT = Path(__file__).resolve().parents[1]
SEED = 42
CLIP_ARCH = "ViT-B-32"
CLIP_FILE = "open_clip_model.safetensors"
FUZZY_PREPROCESS = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), NORMALIZE])


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def labels(manifest):
    return manifest["base_classes"] + manifest["novel_classes"]


def phrase(name):
    words = name.lower().replace("_", " ").replace("-", " ").split()
    descriptions = {"transp": "transparent", "blue5l": "blue five-liter", "multicolorv": "multicolored",
                    "multicolor": "multicolored", "full": "unflattened air-filled", "color": "colored"}
    words = [descriptions.get(word, word) for word in words]
    if words[0] in {"bottle", "glass"}:
        material = "plastic bottle" if words[0] == "bottle" else "glass bottle"
        return " ".join(words[1:] + [material])
    if words[0] == "detergent" and words[-1] != "box":
        return " ".join(words[1:] + ["detergent container"])
    if words[-1] == "cardboard":
        return " ".join(words[:-1] + ["carton"])
    if words == ["cans"]:
        return "metal beverage can"
    return " ".join(words)


def clip_assets(bundle, device, prepare=False):
    path = bundle / CLIP_FILE
    if not path.is_file():
        from huggingface_hub import hf_hub_download
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            source = hf_hub_download("laion/CLIP-ViT-B-32-laion2B-s34B-b79K", CLIP_FILE,
                                     revision="1a25a446712ba5ee05982a381eed697ef9b435cf", local_files_only=True)
        except Exception:
            source = hf_hub_download("laion/CLIP-ViT-B-32-laion2B-s34B-b79K", CLIP_FILE,
                                     revision="1a25a446712ba5ee05982a381eed697ef9b435cf")
        shutil.copyfile(source, path)
    model, _, preprocess = open_clip.create_model_and_transforms(CLIP_ARCH, pretrained=str(path), device=device)
    return model.eval(), preprocess


@torch.no_grad()
def encode(paths, fuzzy, clip, preprocess, device):
    result = [[], [], [], []]
    for start in range(0, len(paths), 24):
        fuzzy_pixels, clip_pixels = [], []
        for path in paths[start:start + 24]:
            with Image.open(path) as src:
                img = src.convert("RGB")
                fuzzy_pixels.append(FUZZY_PREPROCESS(img))
                clip_pixels.append(preprocess(img))
        triplet = fuzzy.extract(torch.stack(fuzzy_pixels).to(device))
        clip_images = F.normalize(clip.encode_image(torch.stack(clip_pixels).to(device)).float(), dim=1)
        for accum, features in zip(result, (*triplet, clip_images)):
            accum.append(features.cpu())
        if (start // 24 + 1) % 30 == 0:
            print(f"Encoded {start + len(fuzzy_pixels)}/{len(paths)}", flush=True)
    return tuple(torch.cat(part) for part in result)


@torch.no_grad()
def text_features(clip, names, device):
    prompts = [f"a photo of a {phrase(name)} on a recycling conveyor belt" for name in names]
    tokens = open_clip.get_tokenizer(CLIP_ARCH)(prompts).to(device)
    return F.normalize(clip.encode_text(tokens).float(), dim=1).cpu()


def feature_rows(manifest):
    return [row for split in ["base_train", "base_val", "novel_support"] for row in manifest["splits"][split]]


def prepare(args, manifest):
    args.bundle.mkdir(parents=True, exist_ok=True)
    fuzzy = FuzzyModel.load(ROOT / "weights", profile="train", device=args.device)
    clip, preprocess = clip_assets(args.bundle, args.device, prepare=True)
    rows = feature_rows(manifest)
    features = encode([args.root / "data" / x["path"] for x in rows], fuzzy, clip, preprocess, args.device)
    torch.save(dict(paths=[r["path"] for r in rows], features=features,
                    text=text_features(clip, labels(manifest), args.device),
                    labels=labels(manifest)), args.root / "training_features.pth")
    save_checkpoint(fuzzy.backbone, args.bundle / "backbone_full.pth")


def read_features(args, manifest):
    cache = torch.load(args.root / "training_features.pth", map_location="cpu", weights_only=True)
    if cache["paths"] != [r["path"] for r in feature_rows(manifest)] or cache["labels"] != labels(manifest):
        raise ValueError("Feature cache differs from manifest. Run prepare again.")
    return cache


def group_indices(rows, names):
    return [[i for i, row in enumerate(rows) if row["class_id"] == name] for name in names]


def make_pairs(pools, rng, size):
    left, right, a, b = [], [], [], []
    for k in range(size):
        cls = rng.randrange(len(pools))
        other = cls if k % 2 else (cls + rng.randrange(1, len(pools))) % len(pools)
        if cls == other:
            i, j = rng.sample(pools[cls], 2)
        else:
            i, j = rng.choice(pools[cls]), rng.choice(pools[other])
        left.append(i)
        right.append(j)
        a.append(cls)
        b.append(other)
    return [torch.tensor(v) for v in (left, right, a, b)]


def fit_fuzzy(args, manifest):
    cache = read_features(args, manifest)
    fuzzy = FuzzyModel.load(ROOT / "weights", profile="train", device=args.device)
    fuzzy.backbone.requires_grad_(False)
    classes = manifest["base_classes"]
    train = manifest["splits"]["base_train"]
    val = manifest["splits"]["base_val"]
    pools = group_indices(train, classes)
    validation = [[i + len(train) for i in pool] for pool in group_indices(val, classes)]
    bank = [x.to(args.device) for x in cache["features"][:3]]
    ranks = torch.zeros(bank[0].shape[0], device=args.device)
    for pool in pools + validation:
        v = bank[1][pool]
        order = (v - v.mean(0)).norm(dim=1).argsort(stable=True)
        ranks[torch.tensor(pool, device=args.device)[order]] = torch.arange(len(pool), device=args.device).float()
    loss_fn = StructureAwareClipLoss("", label_to_classname=classes, device=args.device, **LOSS_PARAMETERS)
    loss_fn.embedding_cache = {(i, "final"): x.to(args.device) for i, x in enumerate(cache["text"][:len(classes)])}
    opt = torch.optim.AdamW([*fuzzy.relation.parameters(), *fuzzy.combiner.parameters()], lr=.001)
    rng = random.Random(SEED)
    fixed = [make_pairs(validation, random.Random(SEED + 100 + k), 128) for k in range(8)]

    def pair_loss(batch):
        i, j, a, b = (x.to(args.device) for x in batch)
        left, right = [x[i] for x in bank], [x[j] for x in bank]
        scores = fuzzy.score_features(left, right)
        return loss_fn(scores, left[0], right[0], ranks[i], ranks[j], a, b)

    best, history = float("inf"), []
    for epoch in range(1, 16):
        fuzzy.relation.train()
        fuzzy.combiner.train()
        losses = []
        for _ in range(45):
            opt.zero_grad(set_to_none=True)
            loss = pair_loss(make_pairs(pools, rng, 128))
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        fuzzy.eval()
        with torch.no_grad():
            validation_loss = torch.stack([pair_loss(x) for x in fixed]).mean().item()
        history.append(dict(epoch=epoch, train_loss=torch.stack(losses).mean().item(), val_loss=validation_loss))
        if validation_loss < best:
            best, best_epoch = validation_loss, epoch
            save_checkpoint(fuzzy.relation, args.bundle / "relation_full.pth")
            save_checkpoint(fuzzy.combiner, args.bundle / "score_combiner_full.pth")
        print("Fuzzy", history[-1], flush=True)
    write_json(args.root / "fuzzy_fit.json", dict(seed=SEED, best_epoch=best_epoch, history=history,
        base_train=len(train), base_val=len(val), frozen_backbone=True, initialization="repo weights/*_full.pth",
        loss="StructureAwareClipLoss", epochs=15, balanced_pairs_per_epoch=45*128))


@torch.no_grad()
def build_memory(args, manifest):
    cache = read_features(args, manifest)
    base = manifest["base_classes"]
    names = labels(manifest)
    rows = feature_rows(manifest)
    paths = cache["paths"]
    by_path = {p: i for i, p in enumerate(paths)}
    branches, clip = cache["features"][:3], cache["features"][3]
    fuzzy = FuzzyModel.load(args.bundle, profile="ec_generate", device=args.device)
    scorer = FuzzySegmentScorer(fuzzy)
    records, donors, segments, donor_features = {}, {}, {}, {}
    rng = random.Random(SEED)
    for name, pool in zip(base, group_indices(manifest["splits"]["base_train"], base)):
        # Reserve non-candidate training crops for supervised KAN queries.
        rng.shuffle(pool)
        eligible = pool[:min(128, max(2, len(pool) * 2 // 3))]
        selected = compute_class_rankings(eligible, *branches, paths, fuzzy, None, args.device)[:20]
        for item in selected:
            item.update(source="base", source_class=name, weight=1.)
        records[name] = dict(class_id=name, role="base", candidate_count=len(eligible), Ec=selected)
        indices = [by_path[item["path"]] for item in selected]
        selected_paths = [paths[i] for i in indices]
        triplet = [v[indices] for v in branches]
        ec = BaseClassEC(name, name, selected_paths, clip[indices], cache["text"][base.index(name)][None], *triplet)
        donors[name] = ec
        segments[name] = segment_base_ec(ec)
        donor_features.update({p: tuple(v[k:k + 1] for v in triplet) for k, p in enumerate(selected_paths)})
    for name in manifest["novel_classes"]:
        indices = [by_path[r["path"]] for r in manifest["splits"]["novel_support"] if r["class_id"] == name]
        if len(indices) != 5:
            raise ValueError(f"Expected 5-shot novel support for {name}")
        shots = [paths[i] for i in indices]
        triplet = [v[indices] for v in branches]
        affinity = (clip[indices] @ cache["text"][:len(base)].T).mean(0)
        shortlist = [base[i] for i in affinity.argsort(descending=True, stable=True)[:5]]
        scored = score_segments(shots, clip[indices], [s for c in shortlist for s in segments[c]], donors,
                                scorer, triplet)
        chosen, _, debug = select_exemplars(scored, donors, scorer, donor_features, max_exemplars=10)
        items = []
        for p in shots + chosen:
            i = by_path[p]
            is_shot = p in shots
            score = fuzzy.score_features(triplet, tuple(v[i:i+1] for v in branches)).mean().item()
            items.append(dict(path=p, rank=len(items)+1, mean_similarity=score, source_class=rows[i]["class_id"],
                              source="fewshot" if is_shot else "synthesized", weight=3. if is_shot else 1.))
        records[name] = dict(class_id=name, role="novel", related_base_classes=shortlist, debug=debug, Ec=items)
    for name, record in records.items():
        view = args.root / "exemplar_images" / record["role"] / name
        view.mkdir(parents=True, exist_ok=True)
        expected = set()
        for item in record["Ec"]:
            src = args.root / "data" / item["path"]
            target = view / f"{item['rank']:02d}_{item['source']}_{src.name}"
            expected.add(target.name)
            item["exemplar_image"] = target.relative_to(args.root).as_posix()
            shutil.copyfile(src, target)
        if set(p.name for p in view.iterdir()) != expected:
            raise ValueError(f"Unexpected previous files in {view}. Use a fresh output directory.")
    for role in ("base", "novel"):
        write_json(args.root / f"exemplars_{role}.json", {c: r for c, r in records.items() if r["role"] == role})
    all_indices, owners, weights, visual = [], [], [], []
    for cls, name in enumerate(names):
        items = records[name]["Ec"]
        idx = [by_path[e["path"]] for e in items]
        all_indices.extend(idx)
        owners.extend([cls] * len(items))
        weights.extend(e["weight"] for e in items)
        true_examples = [i for e, i in zip(items, idx) if e["source"] != "synthesized"]
        visual.append(F.normalize(clip[true_examples].mean(0), dim=0))
    torch.save(dict(classes=names, base_count=len(base), fuzzy=[x[all_indices] for x in branches],
                    visual_prototypes=torch.stack(visual), text=cache["text"], owners=torch.tensor(owners),
                    weights=torch.tensor(weights), paths=[paths[i] for i in all_indices]), args.bundle / "memory.pth")
    print(f"Built {len(base)} base and {len(names) - len(base)} novel exemplar sets.", flush=True)


def score_rows(values, names, is_clip):
    return [{("class_name" if is_clip else "class_raw"): names[i],
             ("similarity" if is_clip else "mean_score"): float(values[i]), "rank": rank}
            for rank, i in enumerate(np.argsort(-values, kind="stable"), 1)]


@torch.no_grad()
def groups_for(features, rows, fuzzy, memory, class_count):
    device = fuzzy.device
    classes = memory["classes"][:class_count]
    mask = memory["owners"] < class_count
    supports = [v[mask].to(device) for v in memory["fuzzy"]]
    owners = memory["owners"][mask]
    weights = memory["weights"][mask]
    # Each column computes the weighted mean against one class's exemplar set.
    pooling = F.one_hot(owners, num_classes=class_count).float() * weights[:, None]
    pooling = (pooling / pooling.sum(0)).to(device)
    groups = []
    for start in range(0, len(rows), 8):
        batch = rows[start:start + 8]
        count, ns = len(batch), len(owners)
        query = [v[start:start+count].to(device) for v in features[:3]]
        left = [v.repeat_interleave(ns, dim=0) for v in query]
        right = [v.repeat(count, 1) for v in supports]
        branches = [fuzzy.relation(q, s) for q, s in zip(left, right)]
        final_scores = (fuzzy.combiner(*branches).view(count, ns) @ pooling).cpu().numpy()
        global_scores = (branches[1].view(count, ns) @ pooling).cpu().numpy()
        clip = features[3][start:start+count]
        visual = (clip @ memory["visual_prototypes"][:class_count].T).numpy()
        text = (clip @ memory["text"][:class_count].T).numpy()
        for i, row in enumerate(batch):
            signal = dict(image_path=row["path"],
                final_topk=dict(top_k=score_rows(final_scores[i], classes, False),
                                clip_topk=score_rows(visual[i], classes, True)),
                global_topk=dict(top_k=score_rows(global_scores[i], classes, False),
                                 clip_topk=score_rows(text[i], classes, True)))
            groups.append(build_group_sample(signal, class_count, label=row.get("class_id")))
    return groups


def fit_kan(args, manifest):
    cache = read_features(args, manifest)
    fuzzy = FuzzyModel.load(args.bundle, profile="ec_generate", device=args.device)
    memory = torch.load(args.bundle / "memory.pth", weights_only=True)
    by_path = {path: i for i, path in enumerate(cache["paths"])}
    excluded = set(memory["paths"])
    train_rows = [r for r in manifest["splits"]["base_train"] if r["path"] not in excluded]
    val_rows = manifest["splits"]["base_val"]
    def make_groups(rows):
        idx = [by_path[r["path"]] for r in rows]
        return groups_for([x[idx] for x in cache["features"]], rows, fuzzy, memory, len(manifest["base_classes"]))
    train, val = make_groups(train_rows), make_groups(val_rows)

    def tensors(groups):
        x = torch.from_numpy(np.stack([g.X for g in groups])).to(args.device)
        y = torch.tensor([g.y_idx for g in groups], device=args.device)
        if not torch.isfinite(x).all() or (y < 0).any():
            raise ValueError("Invalid KAN training signal")
        return x, y

    x, y = tensors(train)
    vx, vy = tensors(val)
    mean = x.flatten(0, 1).mean(0)
    std = x.flatten(0, 1).std(0, unbiased=False).clamp_min(1e-5)
    x, vx = (x - mean) / std, (vx - mean) / std
    sample_weights = torch.tensor([compute_sample_loss_weight(g) for g in train], device=args.device)
    train_classes = Counter(r["class_id"] for r in train_rows)
    sampling_weights = torch.tensor([1 / train_classes[r["class_id"]] for r in train_rows])
    config = dict(in_dim=x.shape[-1], hidden_dim=64, grid_size=16, dropout=.1)
    model = KANRanker(**config).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=.0007, weight_decay=.0001)
    best, best_epoch, history = -1., 0, []
    for epoch in range(1, 26):
        model.train()
        indices = torch.multinomial(sampling_weights, len(train), replacement=True)
        for batch in indices.split(32):
            logits, emb = model(x[batch].flatten(0, 1), return_embeddings=True)
            loss = F.cross_entropy(logits.view(len(batch), -1), y[batch], label_smoothing=.1, reduction="none")
            loss = (loss * sample_weights[batch]).mean() + compute_auxiliary_loss(emb, lambda_aux=.1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
        model.eval()
        with torch.no_grad():
            pred = torch.cat([model(b.flatten(0, 1)).view(len(b), -1).argmax(1) for b in vx.split(48)])
        correct = (pred == vy).float().cpu()
        per_class = [correct[pool].mean().item() for pool in group_indices(val_rows, manifest["base_classes"])]
        macro = float(np.mean(per_class))
        history.append(dict(epoch=epoch, validation_macro=macro, validation_top1=correct.mean().item()))
        print("KAN", history[-1], flush=True)
        if macro > best:
            best, best_epoch = macro, epoch
            torch.save(dict(config=config, state_dict=model.state_dict(), mean=mean.cpu(), std=std.cpu(),
                            selection="base_val macro top-1", epoch=epoch), args.bundle / "kan.pth")
        elif epoch - best_epoch >= 6:
            break
    write_json(args.root / "kan_fit.json", dict(best_epoch=best_epoch, history=history, train_rows=train_rows,
               val_rows=val_rows, seed=SEED, classes=manifest["base_classes"], sampling="class-balanced"))


@torch.no_grad()
def classify(args, rows):
    model = FuzzyModel.load(args.bundle, profile="ec_generate", device=args.device)
    clip, preprocess = clip_assets(args.bundle, args.device)
    bank = torch.load(args.bundle / "memory.pth", weights_only=True)
    checkpoint = torch.load(args.bundle / "kan.pth", map_location=args.device, weights_only=True)
    ranker = KANRanker(**checkpoint["config"]).to(args.device).eval()
    ranker.load_state_dict(checkpoint["state_dict"])
    mean, std = checkpoint["mean"].cpu().numpy(), checkpoint["std"].cpu().numpy()
    if args.stage == "predict":
        files = [args.image]
    else:
        files = [args.root / "data" / row["path"] for row in rows]
    feats = encode(files, model, clip, preprocess, args.device)
    # Labels attach only to evaluation records after prediction.
    groups = groups_for(feats, [dict(path=r["path"]) for r in rows], model, bank, len(bank["classes"]))
    return [predict_group(ranker, g, mean, std, device=args.device, top_k_out=5) for g in groups]


def evaluate(args, manifest):
    rows = manifest["splits"]["test"]
    predictions = classify(args, rows)
    results = []
    for row, pred in zip(rows, predictions):
        name = row["class_id"]
        results.append(dict(path=row["path"], target=name, pred=pred["pred_class"], top5=pred["top_k"],
                            role="base" if name in manifest["base_classes"] else "novel"))
    metrics = {}
    for role in ["all", "base", "novel"]:
        subset = [r for r in results if role == "all" or r["role"] == role]
        correct = sum(r["target"] == r["pred"] for r in subset)
        hits = sum(any(p["class"] == r["target"] for p in r["top5"]) for r in subset)
        class_scores = []
        for name in sorted({r["target"] for r in subset}):
            subset_class = [r for r in subset if r["target"] == name]
            class_scores.append(sum(r["target"] == r["pred"] for r in subset_class) / len(subset_class))
        metrics[role] = dict(n=len(subset), correct=correct, top1=correct / len(subset), top5=hits / len(subset),
                             macro_top1=float(np.mean(class_scores)))
    write_json(args.root / "test_predictions.json", results)
    write_json(args.root / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "fuzzy", "exemplars", "kan", "evaluate", "predict"])
    parser.add_argument("--root", type=Path, default=ROOT / "artifacts" / "warp_c")
    parser.add_argument("--bundle", type=Path, default=ROOT / "weights" / "warp_c")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--image", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    if args.stage == "predict":
        if args.image is None:
            parser.error("predict requires --image")
        pred = classify(args, [dict(path=str(args.image))])[0]
        print(json.dumps({"image": str(args.image), "class": pred["pred_class"], "top5": pred["top_k"]}, indent=2))
        return
    manifest = json.loads((args.root / "manifest.json").read_text(encoding="utf-8"))
    stages = dict(prepare=prepare, fuzzy=fit_fuzzy, exemplars=build_memory, kan=fit_kan, evaluate=evaluate)
    stages[args.stage](args, manifest)


if __name__ == "__main__":
    main()
