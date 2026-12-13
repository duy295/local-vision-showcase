"""Prepare VietForest splits and train the fuzzy relation model on plant images."""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from Model.FuzzyModel import FuzzyModel
from backbone.loss import StructureAwareClipLoss
from src.bioclip_plants import PROJECT_ROOT, positive_int, read_classes
from utils.samplers import HybridHardRelationSampler
from utils.vietforest import (
    TRAIN_IMAGES_PER_CLASS, PlantImages, load_splits, merge_validation_into_train, prepare_splits, write_json,
)


DEFAULT_CLASSES = PROJECT_ROOT / "LLM-description" / "plants_by_class"
DEFAULT_EMBEDDINGS = PROJECT_ROOT / "artifacts" / "vietforest" / "clip"
NORMALIZE = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
LOSS_PARAMETERS = {
    "alpha": 0.05, "alpha_soft": 0.2, "beta": 0.9, "max_rank_diff": 60,
    "use_margin": True, "negative_margin": "alpha",
}


def semantic_neighbors(embedding_root, class_ids, catalog):
    metadata = json.loads((embedding_root / "metadata.json").read_text(encoding="utf-8"))
    vectors = []
    for class_id in class_ids:
        if metadata["labels"].get(class_id) != catalog[class_id]["bioclip_name"]:
            raise ValueError(f"BioCLIP vector for {class_id} uses a different class prompt.")
        path = embedding_root / "VietForest" / f"{class_id}_final.json"
        vector = torch.tensor(json.loads(path.read_text(encoding="utf-8")), dtype=torch.float32)
        if vector.shape != (512,) or not vector.isfinite().all() or not torch.isclose(vector.norm(), torch.tensor(1.0), atol=1e-4):
            raise ValueError(f"Invalid normalized BioCLIP vector in {path}")
        vectors.append(vector)
    vectors = torch.stack(vectors)
    similarities = vectors @ vectors.T
    similarities.fill_diagonal_(-torch.inf)
    neighbors = similarities.topk(min(5, len(vectors) - 1), dim=1).indices.tolist()
    return dict(enumerate(neighbors))


@torch.inference_mode()
def rank_training_images(model, loader, images):
    model.eval()
    by_class = defaultdict(list)
    for pixels, labels, indices in loader:
        features = model.backbone.backbone(pixels.to(model.device)).flatten(1).cpu()
        for idx, label, feature in zip(indices.tolist(), labels.tolist(), features):
            by_class[label].append((idx, feature))
    ranks = torch.zeros(len(images))
    ranked = {}
    for label, samples in by_class.items():
        indices, vectors = zip(*samples)
        vectors = torch.stack(vectors)
        distances = (vectors - vectors.mean(dim=0)).norm(dim=1)
        records = []
        for rank, position in enumerate(distances.argsort(stable=True).tolist()):
            idx = indices[position]
            ranks[idx] = rank
            records.append({"path": images.rows[idx]["path"], "distance": distances[position].item(), "rank": rank})
        ranked[images.classes[label]] = records
    return ranks, ranked


def choose_support(images, ranks, per_class):
    by_class = defaultdict(list)
    for index, label in enumerate(images.targets):
        by_class[label].append(index)
    selected = []
    for label in range(len(images.classes)):
        indices = sorted(by_class[label], key=lambda index: ranks[index].item())
        selected.extend(indices[:per_class])
    return Subset(images, selected)


@torch.inference_mode()
def extract_support(model, support_loader):
    features = [[], [], []]
    labels = []
    for pixels, batch_labels, _ in support_loader:
        for target, values in zip(features, model.extract(pixels)):
            target.append(values)
        labels.append(batch_labels.to(model.device))
    return tuple(torch.cat(branch) for branch in features), torch.cat(labels)


@torch.inference_mode()
def evaluate(model, support_loader, queries, class_count):
    model.eval()
    supports, support_labels = extract_support(model, support_loader)
    support_count = len(support_labels)
    class_sizes = support_labels.bincount(minlength=class_count)
    totals = torch.zeros(class_count, dtype=torch.long, device=model.device)
    top1 = totals.clone()
    top5 = totals.clone()
    for pixels, labels, _ in queries:
        labels = labels.to(model.device)
        features = model.extract(pixels)
        batch_count = len(labels)
        pairs = tuple(branch.repeat_interleave(support_count, dim=0) for branch in features)
        repeated = tuple(branch.repeat(batch_count, 1) for branch in supports)
        scores = model.score_features(pairs, repeated).view(batch_count, support_count)
        class_scores = scores.new_zeros(batch_count, class_count)
        class_scores.scatter_add_(1, support_labels.expand(batch_count, -1), scores)
        candidates = (class_scores / class_sizes).topk(min(5, class_count), dim=1).indices
        hits = candidates.eq(labels[:, None])
        totals.scatter_add_(0, labels, torch.ones_like(labels))
        top1.scatter_add_(0, labels, hits[:, 0].long())
        top5.scatter_add_(0, labels, hits.any(dim=1).long())
    return {
        "images": totals.sum().item(),
        "top1": (top1.sum() / totals.sum()).item(),
        "macro_top1": (top1 / totals).mean().item(),
        "top5": (top5.sum() / totals.sum()).item(),
        "k": min(5, class_count),
    }


def fit_epoch(model, loader, loss_fn, optimizer, scaler, ranks, frozen):
    model.train()
    if frozen:
        model.backbone.eval()
    total_loss = 0.0
    use_amp = model.device.type == "cuda"
    for images, labels, indices in loader:
        optimizer.zero_grad(set_to_none=True)
        images = images.to(model.device)
        labels = labels.to(model.device)
        batch_ranks = ranks[indices].to(model.device)
        with torch.autocast(device_type=model.device.type, enabled=use_amp):
            feat_a = model.extract(images[0::2])
            feat_b = model.extract(images[1::2])
            scores = model.score_features(feat_a, feat_b)
        loss = loss_fn(
            scores.float(), feat_a[0].float(), feat_b[0].float(),
            batch_ranks[0::2], batch_ranks[1::2], labels[0::2], labels[1::2],
        )
        if not torch.isfinite(loss):
            raise ValueError("Fuzzy training produced a non-finite loss.")
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item()
    return total_loss / len(loader)


def save_checkpoint(model, path):
    tmp = path.with_suffix(".tmp")
    torch.save(model.state_dict(), tmp)
    tmp.replace(path)


def train(args):
    if args.batch_size < 4 or args.batch_size % 2:
        raise ValueError("Training batch size must be even and at least 4.")
    if args.workers < 0 or args.warmup_epochs < 0 or args.phase2_epochs < 0:
        raise ValueError("Worker and phase lengths cannot be negative.")
    if args.epochs <= args.warmup_epochs:
        raise ValueError("Include at least one epoch of mixed positive and negative pairs.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )

    print(f"Preparing training data on {device}.", flush=True)
    root = args.dataset_root.resolve(strict=True)
    catalog = read_classes(args.classes)
    splits = merge_validation_into_train(load_splits(root, args.manifest, catalog))
    class_ids = splits["class_ids"]
    neighbors = semantic_neighbors(args.embeddings, class_ids, catalog) if args.target_mode == "soft" else {}
    clean = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(), NORMALIZE])
    augment = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.ToTensor(), NORMALIZE,
    ])
    sets = {name: PlantImages(root, rows, class_ids, clean) for name, rows in splits["splits"].items()}
    train_images = PlantImages(root, splits["splits"]["train"], class_ids, augment)
    loader_options = {"num_workers": args.workers, "pin_memory": device.type == "cuda"}

    print("Loading the pretrained ResNet50 backbone.", flush=True)
    model = FuzzyModel(profile="train", pretrained=True).to(device)
    if args.freeze_backbone:
        model.backbone.requires_grad_(False)
    optimizer = torch.optim.Adam([
        {"params": filter(lambda p: p.requires_grad, model.backbone.parameters()), "lr": args.lr * 0.1},
        {"params": model.relation.parameters()},
        {"params": model.combiner.parameters()},
    ], lr=args.lr, weight_decay=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    loss_fn = StructureAwareClipLoss(
        args.embeddings, label_to_classname=class_ids, device=device,
        target_mode=args.target_mode, **LOSS_PARAMETERS,
    )
    loss_fn.dataset_path = args.embeddings / "VietForest"

    args.run_dir.mkdir(parents=True, exist_ok=False)
    write_json(args.run_dir / "splits.json", splits)
    ranks = torch.zeros(len(train_images))
    if args.target_mode == "soft":
        print(f"Computing rank within class from {len(train_images)} training images.", flush=True)
        rank_loader = DataLoader(sets["train"], batch_size=args.batch_size, **loader_options)
        ranks, ranked = rank_training_images(model, rank_loader, sets["train"])
        write_json(args.run_dir / "ranks.json", ranked)

    support = choose_support(sets["train"], ranks, args.support_per_class)
    write_json(args.run_dir / "support.json", [sets["train"].rows[i] for i in support.indices])
    support_loader = DataLoader(support, batch_size=args.batch_size, **loader_options)
    report = {
        "device": str(device), "seed": args.seed, "target_mode": args.target_mode,
        "class_ids": class_ids, "history": [], "split_sizes": {key: len(ds) for key, ds in sets.items()},
        "train_images_per_class": splits["train_images_per_class"],
        "loss": {"name": type(loss_fn).__name__, "target_mode": args.target_mode, **LOSS_PARAMETERS},
        "settings": {name: getattr(args, name) for name in (
            "epochs", "warmup_epochs", "phase2_epochs", "steps_per_epoch",
            "batch_size", "support_per_class", "lr", "freeze_backbone",
        )},
    }
    if "train_fraction" in splits:
        report["train_fraction"] = splits["train_fraction"]
    for epoch in range(args.epochs):
        print(f"Epoch {epoch + 1}/{args.epochs} | training {args.steps_per_epoch} batches", flush=True)
        if epoch < args.warmup_epochs:
            pos_fraction, hard_fraction = 1.0, 0.0
        elif epoch < args.warmup_epochs + args.phase2_epochs:
            pos_fraction, hard_fraction = 0.65, 0.7
        else:
            pos_fraction, hard_fraction = 0.5, 0.5
        sampler = HybridHardRelationSampler(
            train_images, args.batch_size, pos_fraction=pos_fraction, hard_neg_fraction=hard_fraction,
            sim_matrix=neighbors, num_batches=args.steps_per_epoch,
        )
        train_loader = DataLoader(train_images, batch_sampler=sampler, **loader_options)
        loss = fit_epoch(model, train_loader, loss_fn, optimizer, scaler, ranks, args.freeze_backbone)
        print(f"Epoch {epoch + 1}/{args.epochs} | train loss {loss:.6f}", flush=True)
        report["history"].append({"epoch": epoch + 1, "train_loss": loss})
        write_json(args.run_dir / "metrics.json", report)

    checkpoint = args.run_dir / "last.pth"
    save_checkpoint(model, checkpoint)
    for filename, component in (
        ("backbone_full.pth", model.backbone), ("relation_full.pth", model.relation),
        ("score_combiner_full.pth", model.combiner),
    ):
        save_checkpoint(component, args.run_dir / filename)
    report["checkpoint_epoch"] = args.epochs
    print(f"Evaluating the test split with {checkpoint.name} from epoch {args.epochs}.", flush=True)
    test_loader = DataLoader(sets["test"], batch_size=min(args.batch_size, 16), **loader_options)
    report["test"] = evaluate(model, support_loader, test_loader, len(class_ids))
    write_json(args.run_dir / "metrics.json", report)
    print(json.dumps(report["test"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("prepare", "train"):
        cmd = commands.add_parser(command)
        cmd.add_argument("--dataset-root", type=Path, required=True)
        cmd.add_argument("--manifest", type=Path, required=True)
        cmd.add_argument("--classes", type=Path, default=DEFAULT_CLASSES)
        cmd.add_argument("--seed", type=int, default=42)
        if command == "prepare":
            cmd.add_argument("--class-ids", type=Path, help="Optional base ID list instead of the first 100 VietForest IDs.")
            cmd.add_argument(
                "--drop-cross-label-duplicates", action="store_true",
                help="Exclude every copy of identical images assigned to different classes.",
            )
            split_mode = cmd.add_mutually_exclusive_group()
            split_mode.add_argument(
                "--train-images-per-class", type=positive_int, default=TRAIN_IMAGES_PER_CLASS,
                help="Select the first N training images per class before merging validation (default: 50).",
            )
            split_mode.add_argument(
                "--train-fraction", type=float,
                help="Split each class by this fraction, using the remaining images for test (e.g. 0.6).",
            )
        else:
            cmd.add_argument("--run-dir", type=Path, required=True)
            cmd.add_argument("--embeddings", type=Path, default=DEFAULT_EMBEDDINGS)
            cmd.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
            cmd.add_argument("--target-mode", choices=("soft", "hard"), default="soft")
            cmd.add_argument("--epochs", type=positive_int, default=30)
            cmd.add_argument("--warmup-epochs", type=int, default=5)
            cmd.add_argument("--phase2-epochs", type=int, default=20)
            cmd.add_argument("--steps-per-epoch", type=positive_int, default=200)
            cmd.add_argument("--batch-size", type=positive_int, default=16)
            cmd.add_argument("--support-per-class", type=positive_int, default=3)
            cmd.add_argument("--workers", type=int, default=2)
            cmd.add_argument("--lr", type=float, default=1e-4)
            cmd.add_argument("--freeze-backbone", action="store_true")
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            manifest = prepare_splits(
                args.dataset_root, args.classes, args.class_ids, args.seed, args.train_images_per_class,
                drop_cross_label_duplicates=args.drop_cross_label_duplicates, train_fraction=args.train_fraction,
            )
            args.manifest.parent.mkdir(parents=True, exist_ok=True)
            write_json(args.manifest, manifest)
            counts = {name: len(rows) for name, rows in manifest["splits"].items()}
            if args.drop_cross_label_duplicates:
                counts["cross_label_images_excluded"] = len(manifest["cross_label_duplicates_excluded"])
            print(json.dumps({"class_count": len(manifest["class_ids"]), **counts}, indent=2))
        else:
            train(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
