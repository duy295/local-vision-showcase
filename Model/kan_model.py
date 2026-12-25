"""Images -> CLIP/fuzzy top-k -> original 41-feature probabilistic KAN.

The original KAN architecture and loss are reused. Labels attach to targets
after candidate selection and feature construction; inference needs no label.
Probabilities are softmax over the selected candidate pool (not calibration).
"""
import argparse
import hashlib
import json
import math
import os
import random
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torchvision import transforms

from Model.FuzzyModel import FuzzyModel
from src.bioclip_plants import encode_image_batch, load_bioclip
from train import clip_topk_from_json_fixed as clip_api
from train import kan_fusion_ranker as legacy
from train.predict_all import _load_exemplars, get_class_exemplars_from_ec_json

KANRanker = legacy.KANRanker
SUPPORTED_IMAGE_EXTS = clip_api.SUPPORTED_IMAGE_EXTS


def canonical_path(path):
    return os.path.normcase(str(Path(path).resolve()))


def image_identity(path):
    """Content identity also detects copies under another dataset directory."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, payload):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def collect_samples(*, directory=None, manifest=None, image=None, labeled=False,
                    class_limit=0, images_per_class=0):
    """Limits select queries only. They never define the candidate universe."""
    if sum(bool(x) for x in (directory, manifest, image)) != 1:
        raise ValueError("Choose exactly one directory, manifest, or image")
    if class_limit < 0 or images_per_class < 0:
        raise ValueError("Sample limits must be nonnegative")
    if image:
        rows = [{"image_path": str(image)}]
    elif manifest:
        payload = json.loads(Path(manifest).read_text(encoding="utf-8"))
        rows = payload if isinstance(payload, list) else payload.get("samples", [])
        rows = [dict(row) for row in rows]
        for row in rows:
            p = Path(row["image_path"])
            if not p.is_absolute():
                row["image_path"] = str(Path(manifest).resolve().parent / p)
    else:
        root = Path(directory)
        if not root.is_dir():
            raise FileNotFoundError(f"Image directory not found: {root}")
        rows = []
        classes = sorted(p for p in root.iterdir() if p.is_dir())
        if class_limit:
            classes = classes[:class_limit]
        if classes:
            for folder in classes:
                paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in SUPPORTED_IMAGE_EXTS)
                if images_per_class:
                    paths = paths[:images_per_class]
                rows.extend({"image_path": str(p), **({"true_class": folder.name} if labeled else {})}
                            for p in paths)
        elif not labeled:
            paths = sorted(p for p in root.iterdir() if p.suffix.lower() in SUPPORTED_IMAGE_EXTS)
            if images_per_class:
                paths = paths[:images_per_class]
            rows = [{"image_path": str(p)} for p in paths]
    if not rows:
        raise ValueError("No image samples found")
    seen = set()
    for row in rows:
        row["image_path"] = canonical_path(row["image_path"])
        if not Path(row["image_path"]).is_file():
            raise FileNotFoundError(row["image_path"])
        if row["image_path"] in seen:
            raise ValueError(f"Duplicate query path: {row['image_path']}")
        seen.add(row["image_path"])
        if labeled and not (row.get("true_class_raw") or row.get("true_class")):
            raise ValueError(f"Training/labeled input needs true_class: {row['image_path']}")
    return rows


def build_group_sample(item, candidate_pool_k=20, *, label=None):
    """Build exactly the legacy 41 features using a label-independent pool.

    The legacy builder force-includes a truth label. Its feature calculations
    can safely be reused by supplying the first *already selected* candidate
    as a placeholder. Real labels are never passed into that builder.
    """
    if candidate_pool_k <= 0:
        raise ValueError("candidate_pool_k must be positive")
    sources = legacy._extract_all_sources(item)
    keys = legacy._build_candidate_keys(*sources, candidate_pool_k=candidate_pool_k)
    if not keys:
        raise ValueError(f"No candidates for {item.get('image_path', '')}")
    neutral = {"image_path": item.get("image_path", ""),
               "final_topk": item.get("final_topk", {}),
               "global_topk": item.get("global_topk", {}),
               "true_class_raw": keys[0]}
    group = legacy._build_group_sample(neutral, candidate_pool_k)
    if group.candidate_keys != keys:
        raise RuntimeError("Legacy feature helper changed the independent candidate pool")
    true_key = legacy.normalize_name(label) if label else ""
    ranks = [legacy._find_rank_score(source, true_key)[0] for source in sources]
    hard_weight = 1.0 + sum(w for rank, w in zip(ranks, (.2, .2, .15, .15)) if rank > 1)
    return replace(group, true_class_raw=label or "", true_key=true_key,
                   y_idx=keys.index(true_key) if true_key in keys else -1,
                   true_ecf_rank=ranks[0], true_ecg_rank=ranks[1],
                   true_cf_rank=ranks[2], true_cg_rank=ranks[3], hard_weight=hard_weight)


@dataclass
class PipelineConfig:
    weights: str
    ec_json_dir: str
    embeddings_dir: str
    novel_ec_dir: str = ""
    clip_model: str = "ViT-B-32"
    clip_pretrained: str = "laion2b_s34b_b79k"
    top_k: int = 20
    candidate_pool_k: int = 20
    num_segments: int = 5
    image_per_ec: int = 0
    ec_class_limit: int = 0

    def __post_init__(self):
        if self.top_k <= 0 or self.candidate_pool_k <= 0:
            raise ValueError("top_k and candidate_pool_k must be positive")
        if min(self.num_segments, self.image_per_ec, self.ec_class_limit) < 0:
            raise ValueError("EC limits must be nonnegative")
        for name in ("weights", "ec_json_dir", "embeddings_dir", "novel_ec_dir"):
            if getattr(self, name):
                setattr(self, name, canonical_path(getattr(self, name)))


@dataclass
class CLIPExemplarPipelineConfig(PipelineConfig):
    ec_top_k: int = 20

    def __post_init__(self):
        super().__post_init__()
        if not 0 < self.ec_top_k <= self.top_k:
            raise ValueError("ec_top_k must be positive and at most top_k")


@dataclass
class BioCLIPPipelineConfig(PipelineConfig):
    bioclip_model_dir: str = ""

    def __post_init__(self):
        super().__post_init__()
        if not self.bioclip_model_dir:
            raise ValueError("BioCLIP requires a local model directory")
        self.bioclip_model_dir = canonical_path(self.bioclip_model_dir)


def load_vietforest_exemplars(config):
    def read(directory, novel=False):
        result = get_class_exemplars_from_ec_json(
            directory, config.num_segments, config.image_per_ec, novel=novel, strict=True,
        )
        if not result or any(len(key) != 5 or not key.isascii() or not key.isdecimal() for key in result):
            raise ValueError(f"Expected five-digit VietForest EC classes in {directory}")
        return result

    base = read(config.ec_json_dir)
    if config.novel_ec_dir:
        novel = read(config.novel_ec_dir, novel=True)
        if base.keys() & novel.keys():
            raise ValueError("Base and novel EC contain overlapping VietForest IDs")
        base.update(novel)
    classes = sorted(base)
    if config.ec_class_limit:
        classes = classes[:config.ec_class_limit]
    return {class_id: base[class_id] for class_id in classes}


def load_bioclip_bank(embeddings_dir, model_dir, class_ids, device):
    root = Path(embeddings_dir)
    meta = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    if (meta.get("model") != "imageomics/bioclip"
            or meta.get("templates") != "OPENAI_IMAGENET_TEMPLATES"
            or type(meta.get("dimensions")) is not int or meta["dimensions"] <= 0):
        raise ValueError("Expected metadata for the exported VietForest BioCLIP bank")
    checksum = image_identity(Path(model_dir) / "open_clip_pytorch_model.bin")
    if checksum != meta.get("checkpoint_sha256"):
        raise ValueError("Local BioCLIP checkpoint does not match the embedding metadata SHA-256")
    labels = meta["labels"]
    if any(class_id not in labels or not labels[class_id] for class_id in class_ids):
        raise ValueError("BioCLIP metadata does not cover the configured VietForest EC classes")

    vectors, paths = [], []
    for class_id in class_ids:
        path = root / "VietForest" / f"{class_id}_final.json"
        vec = clip_api._load_embedding_vector(path, device)
        if vec.shape != (meta["dimensions"],) or not torch.isfinite(vec).all() or not vec.any():
            raise ValueError(f"Invalid BioCLIP embedding for VietForest class {class_id}: {path}")
        vectors.append(vec)
        paths.append(str(path))
    return {"names": list(class_ids), "paths": paths, "matrix": torch.stack(vectors)}


class ImageScorePipeline:
    """Loads each model once; all fuzzy scoring passes through FuzzyModel."""
    def __init__(self, config, device="cpu"):
        self.config = config
        self.device = torch.device(device)
        self.bioclip = isinstance(config, BioCLIPPipelineConfig)
        self.fuzzy = FuzzyModel.load(config.weights, device=self.device, profile="predict")
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)), transforms.ToTensor(),
            transforms.Normalize([.485, .456, .406], [.229, .224, .225])])
        if self.bioclip:
            self.exemplars = load_vietforest_exemplars(config)
        else:
            args = SimpleNamespace(**asdict(config), support_dir="", ec_classes=None)
            self.exemplars = _load_exemplars(args)
        if not self.exemplars or any(not paths for paths in self.exemplars.values()):
            raise ValueError("Every configured EC class needs valid support images")
        self.class_by_key = {legacy.normalize_name(name): name for name in self.exemplars}
        if len(self.class_by_key) != len(self.exemplars):
            raise ValueError("EC classes have duplicate normalized names")
        self.support_paths = sorted({canonical_path(p) for paths in self.exemplars.values() for p in paths})
        if self.bioclip:
            self._setup_bioclip()
        else:
            self._setup_legacy_clip()

    def _setup_legacy_clip(self):
        config = self.config
        self.clip, self.clip_preprocess = clip_api._load_clip_model(
            config.clip_model, config.clip_pretrained, self.device)
        self.support_cache = {}
        with torch.no_grad():
            for name, paths in self.exemplars.items():
                pieces = []
                for start in range(0, len(paths), 4):
                    batch = torch.stack([self._read_image(p) for p in paths[start:start + 4]])
                    pieces.append(self.fuzzy.extract(batch))
                self.support_cache[name] = tuple(torch.cat([piece[i] for piece in pieces]) for i in range(3))
        final_files, global_files = clip_api._find_embedding_files(config.embeddings_dir)
        # Dimension comes from the actual configured CLIP model, not a guessed 512.
        with torch.no_grad():
            probe = clip_api._encode_image_with_clip(self.support_paths[0], self.clip,
                                                     self.clip_preprocess, self.device)
        allowed = sorted(self.class_by_key)
        self.banks = {}
        for name, files in (("final_topk", final_files), ("global_topk", global_files)):
            bank, summary = clip_api._prepare_embedding_bank_from_allowed_keys(
                files, probe.shape[0], self.device, allowed)
            if summary["files_loaded"] != len(allowed):
                raise ValueError(f"{name}: missing/invalid CLIP embeddings for configured EC classes: {summary}")
            self.banks[name] = bank

    @torch.inference_mode()
    def _setup_bioclip(self):
        config = self.config
        model_dir = Path(config.bioclip_model_dir)
        bank = load_bioclip_bank(config.embeddings_dir, model_dir, self.exemplars, self.device)
        self.clip, self.clip_preprocess, _, _ = load_bioclip(model_dir, str(self.device))
        probe = encode_image_batch(self.support_paths[:1], self.clip, self.clip_preprocess, self.device)
        if probe.shape[1] != bank["matrix"].shape[1]:
            raise ValueError("BioCLIP image and text embedding dimensions differ")
        self.banks = {"final_topk": bank}

        path_indices = {path: i for i, path in enumerate(self.support_paths)}
        self.bioclip_class_indices = {class_id: i for i, class_id in enumerate(self.exemplars)}
        self.support_counts = torch.tensor([len(paths) for paths in self.exemplars.values()], device=self.device)
        self.support_classes = torch.repeat_interleave(
            torch.arange(len(self.exemplars), device=self.device), self.support_counts,
        )
        self.support_indices = torch.tensor([
            path_indices[canonical_path(path)] for paths in self.exemplars.values() for path in paths
        ], device=self.device)
        total = len(self.support_paths)
        print(f"Extracting {total} unique fuzzy support images for {len(self.exemplars)} VietForest classes",
              flush=True)
        pieces = []
        for start in range(0, total, 8):
            paths = self.support_paths[start:start + 8]
            pieces.append(self.fuzzy.extract(torch.stack([self._read_image(path) for path in paths])))
            if (start + 8) % 128 == 0 or start + 8 >= total:
                print(f"Fuzzy support: {min(start + 8, total)}/{total}", flush=True)
        self.bioclip_support = tuple(torch.cat([piece[i] for piece in pieces]) for i in range(3))

    def _score_bioclip(self, image_path, query):
        image_embedding = encode_image_batch([image_path], self.clip, self.clip_preprocess, self.device)[0]
        clip_rows = clip_api._rank_with_bank(image_embedding, self.banks["final_topk"], self.config.top_k)
        image_scores = self.fuzzy.score_features(query, self.bioclip_support)
        sums = image_scores.new_zeros(len(self.exemplars)).scatter_add_(
            0, self.support_classes, image_scores[self.support_indices],
        )
        totals = sums.tolist()
        counts = self.support_counts.tolist()
        rows = []
        for clip_row in clip_rows:
            class_id = clip_row["class_name"]
            index = self.bioclip_class_indices[class_id]
            total, count = totals[index], counts[index]
            rows.append({"class_raw": class_id, "mean_score": total / count,
                         "total_score": total, "reps_used": count})
        rows.sort(key=lambda row: row["mean_score"], reverse=True)
        for rank, row in enumerate(rows, 1):
            row["rank"] = rank
        return {"image_path": canonical_path(image_path),
                "final_topk": {"top_k": rows, "clip_topk": clip_rows}}

    def _read_image(self, path):
        with Image.open(path) as image:
            return self.transform(image.convert("RGB"))

    @torch.no_grad()
    def score_image(self, image_path):
        """Return legacy-compatible score sections, with no truth field."""
        if self.bioclip:
            query = self.fuzzy.extract(self._read_image(image_path).unsqueeze(0))
            return self._score_bioclip(image_path, query)
        clip_feature = clip_api._encode_image_with_clip(
            image_path, self.clip, self.clip_preprocess, self.device)
        q = self.fuzzy.extract(self._read_image(image_path).unsqueeze(0))
        fuzzy_scores = {}
        output = {"image_path": canonical_path(image_path)}
        for name, bank in self.banks.items():
            clip_rows = clip_api._rank_with_bank(clip_feature, bank, self.config.top_k)
            names = [self.class_by_key[legacy.normalize_name(row["class_name"])] for row in clip_rows]
            rows = []
            for cls in names:
                if cls not in fuzzy_scores:
                    values = self.fuzzy.score_features(q, self.support_cache[cls])
                    fuzzy_scores[cls] = (float(values.mean()), float(values.sum()), values.numel())
                mean, total, count = fuzzy_scores[cls]
                rows.append({"class_raw": cls, "mean_score": mean,
                             "total_score": total, "reps_used": count})
            rows.sort(key=lambda row: row["mean_score"], reverse=True)
            for rank, row in enumerate(rows, 1):
                row["rank"] = rank
            if isinstance(self.config, CLIPExemplarPipelineConfig):
                rows = rows[:self.config.ec_top_k]
            output[name] = {"top_k": rows, "clip_topk": clip_rows}
        return output

    def groups(self, samples, *, require_targets=False):
        groups, signals = [], []
        for index, sample in enumerate(samples, 1):
            signal = self.score_image(sample["image_path"])
            label = sample.get("true_class_raw") or sample.get("true_class") or ""
            group = build_group_sample(signal, self.config.candidate_pool_k, label=label)
            if require_targets and group.y_idx < 0:
                raise ValueError(f"Train target {label!r} absent from independent candidates for {group.image_path}; "
                                 "increase top_k/candidate_pool_k using training data only")
            groups.append(group)
            signals.append(signal)
            if self.bioclip and (index % 100 == 0 or index == len(samples)):
                print(f"Scored VietForest queries: {index}/{len(samples)}", flush=True)
        return groups, signals


def build_ranker(model_type="kan", **config):
    if model_type != "kan":
        raise ValueError(f"Model entry point supports kan, got {model_type!r}")
    return KANRanker(**config)


def validate_reference_protocol(reference, sample_count, feature_dim):
    """Validate immutable split/normalization from an existing Model checkpoint."""
    try:
        metadata = reference["metadata"]
        config = metadata["model_config"]
        train_idx, val_idx = metadata["train_indices"], metadata["val_indices"]
        mean = reference["X_mean"]
        std = reference["X_std"]
        mean = mean.detach().cpu().numpy() if torch.is_tensor(mean) else np.asarray(mean)
        std = std.detach().cpu().numpy() if torch.is_tensor(std) else np.asarray(std)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Reference checkpoint lacks model, split or normalization metadata") from exc
    if not isinstance(config, dict) or not isinstance(metadata.get("training_config"), dict):
        raise ValueError("Reference model/training configuration must be objects")
    if config.get("in_dim") != feature_dim:
        raise ValueError("Reference feature dimension does not match query features")
    for name, indices in (("train_indices", train_idx), ("val_indices", val_idx)):
        if not isinstance(indices, list) or not indices or any(type(i) is not int for i in indices):
            raise ValueError(f"Reference {name} must be a nonempty list of integer indices")
        if len(set(indices)) != len(indices) or any(i < 0 or i >= sample_count for i in indices):
            raise ValueError(f"Reference {name} contains duplicate or out-of-range indices")
    if set(train_idx).intersection(val_idx) or set(train_idx + val_idx) != set(range(sample_count)):
        raise ValueError("Reference train/validation indices must form a disjoint complete partition")
    if mean.shape != (1, feature_dim) or std.shape != (1, feature_dim):
        raise ValueError("Reference normalization must have shape (1, feature_dim)")
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or not (std > 0).all():
        raise ValueError("Reference normalization must be finite with strictly positive standard deviations")
    if type(metadata.get("seed")) is not int or not 0 <= metadata["seed"] < 2**32:
        raise ValueError("Reference seed must be a valid nonnegative integer")
    return list(train_idx), list(val_idx), mean.copy(), std.copy()


def train_ranker(groups, *, epochs=None, val_ratio=None, lr=None, weight_decay=None,
                 hidden_dim=None, grid_size=None, dropout=None, patience=None, seed=None,
                 device="cpu", use_feature_encoder=None, lambda_aux=None,
                 loss_alpha=None, loss_beta=None, loss_gamma=None, loss_rank_power=None,
                 model_type="kan", model_factory=None, reference_protocol=None):
    """Original optimizer/loss/schedule; optionally reuse a frozen KAN protocol.

    Without a reference, defaults and calculations are unchanged. With a reference,
    normalization and splits are used verbatim, and only the training budget
    (epochs, learning rate, weight decay and patience) may be overridden.
    """
    if len(groups) < 5:
        raise ValueError("Training requires >= 5 labeled query images; inference has no minimum")
    if any(g.X.ndim != 2 or g.X.shape[0] == 0 or g.X.shape[1] != groups[0].X.shape[1]
           or not np.isfinite(g.X).all() for g in groups):
        raise ValueError("All query feature matrices must be nonempty, finite and have the same dimension")
    if any(g.y_idx < 0 or g.y_idx >= len(g.X) for g in groups):
        raise ValueError("Every training target must occur in the independently selected pool")
    defaults = dict(epochs=50, val_ratio=.2, lr=1e-3, weight_decay=1e-4,
                    hidden_dim=64, grid_size=16, dropout=.1, patience=10, seed=42,
                    use_feature_encoder=True, lambda_aux=.1, loss_alpha=.15,
                    loss_beta=.15, loss_gamma=.25, loss_rank_power=1.)
    supplied = dict(epochs=epochs, val_ratio=val_ratio, lr=lr, weight_decay=weight_decay,
                    hidden_dim=hidden_dim, grid_size=grid_size, dropout=dropout,
                    patience=patience, seed=seed, use_feature_encoder=use_feature_encoder,
                    lambda_aux=lambda_aux, loss_alpha=loss_alpha, loss_beta=loss_beta,
                    loss_gamma=loss_gamma, loss_rank_power=loss_rank_power)
    if reference_protocol is not None:
        train_idx, val_idx, mean, std = validate_reference_protocol(
            reference_protocol, len(groups), groups[0].X.shape[1])
        metadata_ref = reference_protocol["metadata"]
        model_config = dict(metadata_ref["model_config"])
        ref_options = dict(metadata_ref["training_config"], seed=metadata_ref["seed"])
        for key in ("hidden_dim", "grid_size", "dropout", "use_feature_encoder"):
            if key not in model_config:
                raise ValueError(f"Reference model_config lacks {key}")
            ref_options[key] = model_config[key]
        if set(defaults).difference(ref_options):
            raise ValueError("Reference training configuration is incomplete")
        budget_options = {"epochs", "lr", "weight_decay", "patience"}
        for key, value in supplied.items():
            if value is not None and key not in budget_options and value != ref_options[key]:
                raise ValueError(f"Cannot change reference protocol setting {key}")
        resolved = {key: supplied[key] if supplied[key] is not None else ref_options[key] for key in defaults}
    else:
        resolved = {key: supplied[key] if supplied[key] is not None else value for key, value in defaults.items()}
        model_config = dict(in_dim=groups[0].X.shape[1], **{
            key: resolved[key] for key in ("hidden_dim", "grid_size", "dropout", "use_feature_encoder")})
    epochs, val_ratio, lr, weight_decay, patience, seed = (
        resolved[key] for key in ("epochs", "val_ratio", "lr", "weight_decay", "patience", "seed"))
    use_feature_encoder, lambda_aux, loss_alpha, loss_beta, loss_gamma, loss_rank_power = (
        resolved[key] for key in ("use_feature_encoder", "lambda_aux", "loss_alpha", "loss_beta", "loss_gamma", "loss_rank_power"))
    if type(epochs) is not int or type(patience) is not int or epochs <= 0 or patience <= 0 or not 0 < val_ratio < 1:
        raise ValueError("epochs/patience must be positive integers and 0 < val_ratio < 1")
    if not np.isfinite([lr, weight_decay, lambda_aux, loss_alpha, loss_beta, loss_gamma, loss_rank_power]).all() or lr <= 0 or weight_decay < 0:
        raise ValueError("Training settings must be finite; lr positive and weight_decay nonnegative")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if reference_protocol is None:
        train_idx, val_idx = legacy._split_train_val(len(groups), val_ratio, seed)
        mean, std = legacy._compute_norm_stats(groups, train_idx)
    model = (model_factory or build_ranker)(model_type=model_type, **model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    def schedule(ep):
        if ep < 5:
            return (ep + 1) / 5
        progress = (ep - 5) / max(1, epochs - 5)
        return .01 + .99 * .5 * (1 + math.cos(math.pi * progress))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    best_acc, best_state, bad = -1., None, 0
    history = []
    fixed_train_idx = list(train_idx)
    for epoch in range(1, epochs + 1):
        model.train()
        random.shuffle(train_idx)
        optimizer.zero_grad()
        total_loss, correct = 0., 0
        for step, i in enumerate(train_idx):
            group = groups[i]
            x = torch.tensor((group.X - mean) / std, dtype=torch.float32, device=device)
            target = torch.tensor([group.y_idx], dtype=torch.long, device=device)
            if use_feature_encoder:
                logits, embeddings = model(x, return_embeddings=True)
                aux = legacy.compute_auxiliary_loss(embeddings, lambda_aux)
            else:
                logits, aux = model(x), torch.tensor(0., device=device)
            ce = F.cross_entropy(logits.unsqueeze(0), target, label_smoothing=.1)
            weight = legacy.compute_sample_loss_weight(group, loss_alpha, loss_beta, loss_gamma, loss_rank_power)
            loss = (weight * ce + aux) / 2
            loss.backward()
            if (step + 1) % 2 == 0 or step + 1 == len(train_idx):
                nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
                optimizer.zero_grad()
            total_loss += float(loss.detach()) * 2
            correct += int(int(logits.argmax()) == group.y_idx)
        scheduler.step()
        val_loss, val_acc = legacy._evaluate_groups(
            model, groups, val_idx, mean, std, device,
            loss_alpha, loss_beta, loss_gamma, loss_rank_power)
        record = dict(epoch=epoch, train_loss=total_loss / len(train_idx),
                      train_acc=correct / len(train_idx), val_loss=val_loss, val_acc=val_acc)
        history.append(record)
        print(json.dumps(record))
        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        if bad >= patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    metadata = dict(model_type=model_type, model_config=model_config,
                    train_indices=fixed_train_idx, val_indices=val_idx, seed=seed,
                    best_val_acc=best_acc, history=history,
                    training_config=dict(epochs=epochs, val_ratio=val_ratio, lr=lr,
                        weight_decay=weight_decay, patience=patience, lambda_aux=lambda_aux,
                        loss_alpha=loss_alpha, loss_beta=loss_beta, loss_gamma=loss_gamma,
                        loss_rank_power=loss_rank_power))
    return model, mean, std, metadata


def sample_lineage(samples, support_paths):
    queries = [canonical_path(row["image_path"]) for row in samples]
    hashes = [image_identity(path) for path in queries]
    if len(set(hashes)) != len(hashes):
        raise ValueError("Duplicate query image content would contaminate the train/validation split")
    supports = sorted({canonical_path(path) for path in support_paths})
    support_hashes = [image_identity(path) for path in supports]
    if set(queries).intersection(supports) or set(hashes).intersection(support_hashes):
        raise ValueError("Training/validation queries must be disjoint from EC support (path/content)")
    return dict(query_paths=queries, query_sha256=hashes,
                support_paths=supports, support_sha256=support_hashes)


def ensure_disjoint(samples, lineage, support_paths=(), *, check_support_training=False):
    banned_paths = set(lineage["query_paths"]) | set(lineage["support_paths"])
    banned_hashes = set(lineage["query_sha256"]) | set(lineage["support_sha256"])
    current_support = {canonical_path(p) for p in support_paths}
    current_hashes = {image_identity(p) for p in current_support}
    if check_support_training and (current_support.intersection(map(canonical_path, lineage["query_paths"]))
                                   or current_hashes.intersection(lineage["query_sha256"])):
        raise ValueError("Prediction EC support overlaps KAN training/validation queries (path/content)")
    banned_paths.update(current_support)
    banned_hashes.update(current_hashes)
    for sample in samples:
        path = canonical_path(sample["image_path"])
        if path in banned_paths or image_identity(path) in banned_hashes:
            raise ValueError(f"Test query overlaps training/validation or EC support (path/content): {path}")


def save_checkpoint(path, model, mean, std, metadata, pipeline_config, lineage):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(format_version=1, model_state=model.state_dict(),
                    X_mean=torch.as_tensor(mean), X_std=torch.as_tensor(std),
                    metadata=metadata, pipeline_config=asdict(pipeline_config), lineage=lineage), path)


def load_checkpoint(path, device="cpu", model_factory=None):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("format_version") != 1:
        raise ValueError("Use a checkpoint created by Model/Kan-model.py or the comparison module")
    metadata = checkpoint["metadata"]
    model = (model_factory or build_ranker)(model_type=metadata["model_type"], **metadata["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    return model.eval(), checkpoint


@torch.no_grad()
def predict_group(model, group, mean, std, *, device="cpu", top_k_out=5):
    model.eval()
    mean, std = np.asarray(mean), np.asarray(std)
    x = torch.as_tensor((group.X - mean) / std, dtype=torch.float32, device=device)
    logits = model(x)
    probs = torch.softmax(logits, dim=0)
    if not torch.isfinite(probs).all():
        raise ValueError("Non-finite candidate probabilities")
    order = probs.argsort(descending=True).tolist()
    candidates = [dict(rank=rank, class_key=group.candidate_keys[i],
                       **{"class": group.candidate_raw[i]}, prob=float(probs[i]), logit=float(logits[i]))
                  for rank, i in enumerate(order, 1)]
    return dict(image_path=group.image_path, pred_class=candidates[0]["class"],
                pred_key=candidates[0]["class_key"], candidate_keys=group.candidate_keys,
                probabilities=probs.cpu().tolist(), top_k=candidates[:top_k_out])


def evaluate_samples(model, pipeline, samples, checkpoint, *, top_k_out=5):
    check_support_training = bool(getattr(pipeline.config, "novel_ec_dir", ""))
    ensure_disjoint(samples, checkpoint["lineage"], pipeline.support_paths,
                    check_support_training=check_support_training)
    groups, signals = pipeline.groups(samples)
    mean, std = checkpoint["X_mean"].cpu().numpy(), checkpoint["X_std"].cpu().numpy()
    results, total, correct, misses = [], 0, 0, 0
    for group, signal in zip(groups, signals):
        row = predict_group(model, group, mean, std, device=pipeline.device, top_k_out=top_k_out)
        row["signals"] = signal
        if group.true_key:
            total += 1
            row.update(true_class=group.true_class_raw, target_in_candidates=group.y_idx >= 0,
                       is_correct=row["pred_key"] == group.true_key)
            correct += int(row["is_correct"])
            misses += int(group.y_idx < 0)
        results.append(row)
    return dict(total_images=len(results), labeled_images=total, correct=correct,
                accuracy=100 * correct / total if total else None,
                candidate_misses=misses, results=results)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Train using labeled training images only")
    source = train.add_mutually_exclusive_group(required=True)
    source.add_argument("--train_dir")
    source.add_argument("--train_manifest", help="JSON list of {image_path, true_class}")
    train.add_argument("--weights", default="weights")
    train.add_argument("--ec_json_dir", required=True)
    train.add_argument("--novel_ec_dir", default="")
    train.add_argument("--embeddings_dir", required=True)
    train.add_argument("--bioclip_model_dir", default="", help="Local BioCLIP checkpoint for VietForest")
    train.add_argument("--clip_model", default="ViT-B-32")
    train.add_argument("--clip_pretrained", default="laion2b_s34b_b79k")
    train.add_argument("--top_k", type=int, default=20)
    train.add_argument("--ec_top_k", type=int, default=None,
                       help="Keep this many EC-ranked classes per CLIP list")
    train.add_argument("--candidate_pool_k", type=int, default=20)
    train.add_argument("--num_segments", type=int, default=5)
    train.add_argument("--image_per_ec", type=int, default=0)
    train.add_argument("--ec_class_limit", type=int, default=0)
    train.add_argument("--epochs", type=int, default=50)
    train.add_argument("--val_ratio", type=float, default=.2)
    train.add_argument("--lr", type=float, default=1e-3)
    train.add_argument("--weight_decay", type=float, default=1e-4)
    train.add_argument("--hidden_dim", type=int, default=64)
    train.add_argument("--grid_size", type=int, default=16)
    train.add_argument("--dropout", type=float, default=.1)
    train.add_argument("--patience", type=int, default=10)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--no_feature_encoder", action="store_true")
    train.add_argument("--checkpoint", required=True)
    train.add_argument("--report", default="output_json/kan_model_train.json")
    test = commands.add_parser("test", help="Predict one or more images using saved configuration")
    source = test.add_mutually_exclusive_group(required=True)
    source.add_argument("--test_image")
    source.add_argument("--test_dir")
    source.add_argument("--test_manifest", help="JSON list; true_class is optional")
    test.add_argument("--checkpoint", required=True)
    test.add_argument("--novel_ec_dir", help="Add novel EC classes at prediction time")
    test.add_argument("--labeled", action="store_true", help="Read test subfolder names as metrics labels only")
    test.add_argument("--top_k_out", type=int, default=5)
    test.add_argument("--output_json", default="output_json/kan_model_test.json")
    for command in (train, test):
        command.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
        command.add_argument("--class_limit", type=int, default=0, help="Query sampling only")
        command.add_argument("--images_per_class", type=int, default=0)
        command.add_argument("--cpu_threads", type=int, default=2)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    if args.cpu_threads <= 0:
        raise ValueError("cpu_threads must be positive")
    torch.set_num_threads(args.cpu_threads)
    if args.command == "train":
        samples = collect_samples(directory=args.train_dir, manifest=args.train_manifest,
                                  labeled=True, class_limit=args.class_limit,
                                  images_per_class=args.images_per_class)
        if args.bioclip_model_dir and args.ec_top_k is not None:
            raise ValueError("ec_top_k is intended for the CLIP/exemplar pipeline")
        config_class = (BioCLIPPipelineConfig if args.bioclip_model_dir else
                        CLIPExemplarPipelineConfig if args.ec_top_k is not None else PipelineConfig)
        config = config_class(**{key: getattr(args, key) for key in config_class.__dataclass_fields__})
        pipeline = ImageScorePipeline(config, args.device)
        lineage = sample_lineage(samples, pipeline.support_paths)
        groups, signals = pipeline.groups(samples, require_targets=True)
        options = {key: getattr(args, key) for key in (
            "epochs", "val_ratio", "lr", "weight_decay", "hidden_dim", "grid_size",
            "dropout", "patience", "seed", "device")}
        model, mean, std, metadata = train_ranker(groups, **options,
                                                 use_feature_encoder=not args.no_feature_encoder)
        save_checkpoint(args.checkpoint, model, mean, std, metadata, config, lineage)
        write_json(args.report, dict(checkpoint=canonical_path(args.checkpoint),
                                     metadata=metadata, pipeline_config=asdict(config),
                                     lineage=lineage, training_signals=signals))
        print(f"Saved KAN checkpoint: {args.checkpoint}")
    else:
        if args.top_k_out <= 0:
            raise ValueError("top_k_out must be positive")
        samples = collect_samples(directory=args.test_dir, manifest=args.test_manifest,
                                  image=args.test_image, labeled=args.labeled,
                                  class_limit=args.class_limit, images_per_class=args.images_per_class)
        model, checkpoint = load_checkpoint(args.checkpoint, args.device)
        ensure_disjoint(samples, checkpoint["lineage"])
        settings = checkpoint["pipeline_config"]
        config_class = (BioCLIPPipelineConfig if settings.get("bioclip_model_dir") else
                        CLIPExemplarPipelineConfig if "ec_top_k" in settings else PipelineConfig)
        config = config_class(**settings)
        if args.novel_ec_dir is not None:
            config = replace(config, novel_ec_dir=args.novel_ec_dir)
        pipeline = ImageScorePipeline(config, args.device)
        payload = evaluate_samples(model, pipeline, samples, checkpoint, top_k_out=args.top_k_out)
        write_json(args.output_json, payload)
        print(json.dumps({key: value for key, value in payload.items() if key != "results"}))


if __name__ == "__main__":
    main()
