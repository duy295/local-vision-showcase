"""Frozen ResNet raw views and label-independent CLIP candidates for Relation KAN."""

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from Model.FuzzyModel import load_checkpoint
from backbone.feature_extract import HybridResNetBackbone
from train import clip_topk_from_json_fixed as clip_api
from train.kan_fusion_ranker import normalize_name
from train.kan_topk_signals import _clip_rank_batch, _prepare_banks, _read_batch


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _path_key(path):
    return os.path.normcase(str(Path(path).resolve()))


def _identity(path, supplied, known):
    raw = str(path)
    resolved = str(Path(path).resolve())
    key = os.path.normcase(resolved)
    identity = (supplied.get(raw) or supplied.get(resolved) or supplied.get(key)) if supplied else None
    if identity:
        identity = str(identity).lower()
        if key in known and known[key] != identity:
            raise ValueError(f"Conflicting image identities for {path}")
        known[key] = identity
    if key not in known:
        known[key] = _sha256(path)
    return known[key]


@torch.inference_mode(False)
def make_identity_ids(query_paths, support_paths, identities=None):
    """Encode both groups in one content-ID space for self-exclusion masks."""
    known, vocabulary = {}, {}

    def encode(paths):
        result = []
        for path in paths:
            identity = _identity(path, identities, known)
            result.append(vocabulary.setdefault(identity, len(vocabulary)))
        return torch.tensor(result, dtype=torch.long)

    return encode(query_paths), encode(support_paths)


@torch.no_grad()
def _pooled_views(backbone, images):
    """Return global then nine row-major patch vectors, before any projection."""
    batch_size = images.shape[0]
    global_view = backbone(images).flatten(1)
    k = images.shape[2] // 3
    patches = images.unfold(2, k, k).unfold(3, k, k)
    patches = patches.contiguous().view(batch_size, 3, 9, k, k)
    patches_flat = patches.permute(0, 2, 1, 3, 4).reshape(-1, 3, k, k)
    patch_views = backbone(patches_flat).flatten(1).view(batch_size, 9, -1)
    return torch.cat((global_view.unsqueeze(1), patch_views), dim=1)


class ResNetFeatureCache:
    """CPU cache of FP32 pooled ResNet50 views, keyed by content SHA-256.

    Only the convolutional feature extractor is used here. The projection and
    patch aggregation belong to the trainable relation-guided KAN model.
    """

    CACHE_VERSION = 1

    def __init__(self, weights_dir, device="cuda", batch_size=16, cache_dir=None):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.backbone_path = Path(weights_dir) / "backbone_full.pth"
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self._signature = (self.CACHE_VERSION, "resnet50-224-global-plus-nine-patches", _sha256(self.backbone_path))
        self._known_identities, self._features = {}, {}
        self._backbone = None
        self._next_shard = 0
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            for path in sorted(self.cache_dir.glob("raw_features_*.pt")):
                shard = torch.load(path, map_location="cpu", weights_only=True)
                if shard.get("signature") != self._signature:
                    raise ValueError(f"Raw feature cache does not match the frozen ResNet: {path}")
                self._add_features(shard["identities"], shard["features"])
                self._next_shard = max(self._next_shard, int(path.stem.rsplit("_", 1)[1]) + 1)
            print(f"Frozen ResNet cache: {len(self._features)} images", flush=True)

    def _add_features(self, identities, features):
        if (features.shape != (len(identities), 10, 2048) or features.dtype != torch.float32 or
                features.device.type != "cpu" or len(set(identities)) != len(identities)):
            raise ValueError("Expected distinct CPU FP32 global/patch views [N, 10, 2048]")
        if self._features.keys() & set(identities):
            raise ValueError("Duplicate image identities in frozen ResNet feature cache")
        for i, identity in enumerate(identities):
            self._features[identity] = features[i]

    def _save_shard(self, identities, features):
        self._add_features(identities, features)
        if self.cache_dir is None:
            return
        path = self.cache_dir / f"raw_features_{self._next_shard:05d}.pt"
        temporary = path.with_name(path.name + ".tmp")
        torch.save({"signature": self._signature, "identities": identities,
                    "features": features}, temporary)
        temporary.replace(path)
        self._next_shard += 1

    def _load_model(self):
        if self._backbone is None:
            model = HybridResNetBackbone(pretrained=False)
            load_checkpoint(model, self.backbone_path, device="cpu")
            self._backbone = model.backbone.requires_grad_(False).to(self.device).eval()

    def release_model(self):
        self._backbone = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    @torch.inference_mode(False)
    @torch.no_grad()
    def get(self, paths, identities=None):
        """Return ordinary CPU tensor [N,10,2048] in requested path order."""
        refs = [(path, _identity(path, identities, self._known_identities)) for path in paths]
        missing = {identity: path for path, identity in refs if identity not in self._features}
        if missing:
            print(f"Frozen ResNet extracting {len(missing)} new images ({len(self._features)} cached)", flush=True)
            self._load_model()
            rows = list(missing.items())
            done = 0
            for start in range(0, len(rows), 256):
                block = rows[start:start + 256]
                pieces = []
                for batch_start in range(0, len(block), self.batch_size):
                    batch = block[batch_start:batch_start + self.batch_size]
                    images, _ = _read_batch([path for _, path in batch])
                    views = _pooled_views(self._backbone, images.to(self.device)).float().cpu()
                    if not torch.isfinite(views).all():
                        raise ValueError("Frozen ResNet produced nonfinite features")
                    pieces.append(views)
                    previous = done
                    done += len(batch)
                    if previous == 0 or done == len(rows) or done // 64 != previous // 64:
                        print(f"Frozen ResNet features: {done}/{len(rows)}", flush=True)
                self._save_shard([identity for identity, _ in block], torch.cat(pieces))
        if not refs:
            return torch.empty((0, 10, 2048), dtype=torch.float32)
        return torch.stack([self._features[identity] for _, identity in refs])


def _clip_class_ids(seen_classes):
    keys = [normalize_name(name) for name in seen_classes]
    if not keys or len(set(keys)) != len(keys) or not all(keys):
        raise ValueError("Seen classes must have distinct nonempty canonical names")
    return {key: i for i, key in enumerate(keys)}


@torch.inference_mode(False)
def make_clip_candidates(items, samples, seen_classes, candidate_k=100, clip_k=50):
    """Read cached CLIP rows (or JSON path) into padded candidate tensors.

    Class IDs are indices into ``seen_classes``. Candidate selection uses only
    the CLIP rankings. ``target_indices`` are computed from sample labels after
    the selection, and are -1 whenever the labelled class falls outside it.
    """
    if min(candidate_k, clip_k) < 1:
        raise ValueError("Candidate and CLIP K must be positive")
    class_ids = _clip_class_ids(seen_classes)
    if isinstance(items, (str, Path)):
        with open(items, encoding="utf-8-sig") as stream:
            items = json.load(stream)
    if isinstance(items, dict):
        if "clip_top_k" in items and items["clip_top_k"] != clip_k:
            raise ValueError("Cached CLIP Top-K differs from requested clip_k")
        if "selected_ec_classes" in items:
            cached_keys = {normalize_name(name) for name in items["selected_ec_classes"]}
            if cached_keys != set(class_ids):
                raise ValueError("Cached CLIP seen-class set differs from current session")
        items = items["results"]
    by_path = {_path_key(item["image_path"]): item for item in items}
    sample_paths = [_path_key(sample["image_path"]) for sample in samples]
    if (len(by_path) != len(items) or len(set(sample_paths)) != len(samples) or
            set(by_path) != set(sample_paths)):
        raise ValueError("Cached CLIP signal paths must match the query set exactly, without duplicates")

    n = len(samples)
    ids = np.full((n, candidate_k), -1, dtype=np.int64)
    scores = np.zeros((n, candidate_k, 2), dtype=np.float32)
    ranks = np.zeros((n, candidate_k, 2), dtype=np.int64)
    targets = np.full(n, -1, dtype=np.int64)
    true_ids = np.full(n, -1, dtype=np.int64)
    expected = min(clip_k, len(class_ids))
    for i, (sample, path) in enumerate(zip(samples, sample_paths)):
        item = by_path[path]
        row_scores, row_ranks = {}, {}
        for bank, section in enumerate(("final_topk", "global_topk")):
            clip_rows = item[section]["clip_topk"]
            if len(clip_rows) != expected:
                raise ValueError(f"Expected {expected} CLIP candidates in {section} for {sample['image_path']}")
            bank_ids = set()
            for rank, row in enumerate(clip_rows, 1):
                key = normalize_name(row["class_name"])
                if key not in class_ids:
                    raise ValueError(f"CLIP candidate belongs to an unseen class: {key}")
                class_id = class_ids[key]
                score = float(row["similarity"])
                if class_id in bank_ids or row["rank"] != rank or not math.isfinite(score):
                    raise ValueError(f"Invalid CLIP ranking in {section} for {sample['image_path']}")
                bank_ids.add(class_id)
                row_scores.setdefault(class_id, [0.0, 0.0])[bank] = score
                row_ranks.setdefault(class_id, [0, 0])[bank] = rank

        def sort_key(class_id):
            sranks, sscores = row_ranks[class_id], row_scores[class_id]
            valid = [bank for bank, rank in enumerate(sranks) if rank]
            return min(sranks[bank] for bank in valid), -max(sscores[bank] for bank in valid), class_id

        selected = sorted(row_ranks, key=sort_key)[:candidate_k]
        count = len(selected)
        ids[i, :count] = selected
        scores[i, :count] = [row_scores[class_id] for class_id in selected]
        ranks[i, :count] = [row_ranks[class_id] for class_id in selected]
        label = sample.get("true_class_raw") or sample.get("true_class")
        if label:
            key = normalize_name(label)
            if key not in class_ids:
                raise ValueError(f"Label belongs to an unseen class: {label}")
            true_ids[i] = class_ids[key]
            if true_ids[i] in selected:
                targets[i] = selected.index(true_ids[i])
    return dict(candidate_ids=torch.from_numpy(ids), clip_scores=torch.from_numpy(scores),
                clip_ranks=torch.from_numpy(ranks), target_indices=torch.from_numpy(targets),
                true_class_ids=torch.from_numpy(true_ids))


@torch.no_grad()
def clip_items_for_samples(samples, seen_classes, embeddings_dir, device="cpu", batch_size=16, top_k=50):
    """Generate the same Final/Global CLIP lists for fresh labelled/unlabelled images."""
    if not samples or min(batch_size, top_k) < 1:
        raise ValueError("Need at least one query and positive CLIP K/batch size")
    _clip_class_ids(seen_classes)
    keys = [clip_api._canonical_class_name(name) for name in seen_classes]
    device = torch.device(device)
    model, preprocess = clip_api._load_clip_model("ViT-B-32", "laion2b_s34b_b79k", device)
    banks, results = None, []
    for start in range(0, len(samples), batch_size):
        batch = samples[start:start + batch_size]
        images = []
        for sample in batch:
            with Image.open(sample["image_path"]) as image:
                images.append(preprocess(image.convert("RGB")))
        embeddings = F.normalize(model.encode_image(torch.stack(images).to(device)), p=2, dim=1)
        if not torch.isfinite(embeddings).all():
            raise ValueError("CLIP produced nonfinite image embeddings")
        if banks is None:
            banks = _prepare_banks(embeddings_dir, keys, embeddings.shape[1], device)
        clip_rows = {name: _clip_rank_batch(embeddings, bank, top_k) for name, bank in banks.items()}
        for i, sample in enumerate(batch):
            row = {"image_path": str(sample["image_path"])}
            row.update({name: {"clip_topk": values[i]} for name, values in clip_rows.items()})
            label = sample.get("true_class_raw") or sample.get("true_class")
            if label:
                row.update(true_class_raw=label, true_class=label)
            results.append(row)
    return results
