"""Disk-backed ResNet views and compact CLIP candidates for full CIFAR-100."""

from pathlib import Path

from PIL import Image
import torch
import torch.nn.functional as F

from Model.FuzzyModel import load_checkpoint
from backbone.feature_extract import HybridResNetBackbone
from train import clip_topk_from_json_fixed as clip_api
from train.kan_fusion_ranker import normalize_name
from train.kan_topk_signals import _prepare_banks, _read_batch
from train.relation_kan_features import _identity, _sha256, _pooled_views, _clip_class_ids


class _MappedFeatureCache:
    """Map immutable FP32 shards on disk; gather only the requested batch."""

    def __init__(self, device, batch_size, cache_dir, signature, feature_shape, name):
        if batch_size < 1 or cache_dir is None:
            raise ValueError("Need positive batch size and a disk cache directory")
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.signature = signature
        self.feature_shape = tuple(feature_shape)
        self.name = name
        self._known_identities = {}
        self._features = {}
        self._next_shard = 0
        for path in sorted(self.cache_dir.glob("features_*.pt")):
            self._load_shard(path)
            self._next_shard = max(self._next_shard, int(path.stem.rsplit("_", 1)[1]) + 1)
        print(f"{self.name} disk cache: {len(self._features)} images", flush=True)

    def _load_shard(self, path):
        payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if payload.get("signature") != self.signature:
            raise ValueError(f"Cache model or preprocessing mismatch: {path}")
        identities = payload["identities"]
        features = payload["features"]
        if (features.shape != (len(identities), *self.feature_shape)
                or features.dtype != torch.float32 or features.device.type != "cpu"
                or len(set(identities)) != len(identities)):
            raise ValueError(f"Invalid feature shard: {path}")
        if self._features.keys() & set(identities):
            raise ValueError(f"Duplicate image identities in cache: {path}")
        # Each tensor is a view into mapped storage, so reopening the cache
        # does not materialize all images into resident memory.
        self._features.update((identity, features[i]) for i, identity in enumerate(identities))

    def _save_shard(self, identities, features):
        path = self.cache_dir / f"features_{self._next_shard:05d}.pt"
        temporary = path.with_suffix(".pt.tmp")
        torch.save({"signature": self.signature, "identities": identities, "features": features}, temporary)
        temporary.replace(path)
        self._load_shard(path)
        self._next_shard += 1

    @torch.inference_mode(False)
    @torch.no_grad()
    def ensure(self, paths, identities=None):
        """Extract only missing images and return ordered image identity references."""
        refs = [(_identity(path, identities, self._known_identities), path) for path in paths]
        missing = {identity: path for identity, path in refs if identity not in self._features}
        if missing:
            print(f"{self.name} extracting {len(missing)} new images ({len(self._features)} cached)", flush=True)
            rows = list(missing.items())
            for start in range(0, len(rows), 256):
                block = rows[start:start + 256]
                pieces = []
                for offset in range(0, len(block), self.batch_size):
                    batch = block[offset:offset + self.batch_size]
                    features = self._extract([path for _, path in batch]).float().cpu()
                    if features.shape != (len(batch), *self.feature_shape) or not torch.isfinite(features).all():
                        raise ValueError(f"{self.name} produced invalid features")
                    pieces.append(features)
                self._save_shard([identity for identity, _ in block], torch.cat(pieces))
                done = min(start + 256, len(rows))
                print(f"{self.name} features: {done}/{len(rows)}", flush=True)
        return [identity for identity, _ in refs]

    @torch.inference_mode(False)
    @torch.no_grad()
    def get_by_identity(self, refs):
        """Return an ordinary CPU tensor for the requested image identities only."""
        if not refs:
            return torch.empty((0, *self.feature_shape), dtype=torch.float32)
        return torch.stack([self._features[identity] for identity in refs])

    @torch.inference_mode(False)
    @torch.no_grad()
    def get(self, paths, identities=None):
        return self.get_by_identity(self.ensure(paths, identities))


class CifarResNetCache(_MappedFeatureCache):
    """Cache the same frozen global plus nine row-major patch views as CUB."""

    def __init__(self, weights_dir, device="cuda", batch_size=32, cache_dir=None):
        self.backbone_path = Path(weights_dir) / "backbone_full.pth"
        self._backbone = None
        super().__init__(device, batch_size, cache_dir,
                         (1, "resnet50-224-global-plus-nine-patches", _sha256(self.backbone_path)),
                         (10, 2048), "Frozen CIFAR ResNet")

    def _extract(self, paths):
        if self._backbone is None:
            model = HybridResNetBackbone(pretrained=False)
            load_checkpoint(model, self.backbone_path, device="cpu")
            self._backbone = model.backbone.requires_grad_(False).to(self.device).eval()
        images, _ = _read_batch(paths)
        return _pooled_views(self._backbone, images.to(self.device))

    def release_model(self):
        self._backbone = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()


def _candidate_union(embeddings, banks, seen_classes, label_ids, candidate_k, clip_k):
    """Compute exact Final/Global Top-K and legacy union ordering in tensors."""
    n = len(embeddings)
    c = len(seen_classes)
    width = min(candidate_k, c)
    top_k = min(clip_k, c)
    class_ids = _clip_class_ids(seen_classes)
    scores = torch.zeros((n, c, 2), device=embeddings.device, dtype=torch.float32)
    ranks = torch.zeros((n, c, 2), device=embeddings.device, dtype=torch.long)
    positions = torch.arange(1, top_k + 1, device=embeddings.device).expand(n, -1)
    for bank_index, section in enumerate(("final_topk", "global_topk")):
        bank = banks[section]
        # The bank may use a different order than the numeric session classes.
        order_ids = torch.tensor([class_ids[normalize_name(name)] for name in bank["names"]],
                                 dtype=torch.long, device=embeddings.device)
        values, indices = torch.topk(embeddings @ bank["matrix"].T, top_k, dim=1)
        if not torch.isfinite(values).all():
            raise ValueError("CLIP produced nonfinite candidate scores")
        ids = order_ids[indices]
        scores[:, :, bank_index].scatter_(1, ids, values.float())
        ranks[:, :, bank_index].scatter_(1, ids, positions)

    present = ranks > 0
    best_rank = ranks.masked_fill(~present, top_k + 1).min(dim=2).values
    best_score = scores.masked_fill(~present, -torch.inf).max(dim=2).values
    # Legacy prefers min(rank), then max available score, then class ID.
    # Stable sorting of naturally ordered class IDs reproduces that ordering.
    sorted_by_score = best_score.argsort(dim=1, descending=True, stable=True)
    rank_order = best_rank.gather(1, sorted_by_score).argsort(dim=1, stable=True)
    selected = sorted_by_score.gather(1, rank_order)[:, :width]
    valid = present.any(dim=2).gather(1, selected)
    gathered = selected.unsqueeze(-1).expand(-1, -1, 2)
    result = dict(candidate_ids=selected.masked_fill(~valid, -1),
                  clip_scores=scores.gather(1, gathered).masked_fill(~valid.unsqueeze(-1), 0.),
                  clip_ranks=ranks.gather(1, gathered).masked_fill(~valid.unsqueeze(-1), 0))
    matches = (result["candidate_ids"] == label_ids[:, None]) & (label_ids[:, None] >= 0)
    result["target_indices"] = matches.long().argmax(1).masked_fill(~matches.any(1), -1)
    result["true_class_ids"] = label_ids
    return result


class CifarCLIPCache(_MappedFeatureCache):
    """Cache normalized CLIP image embeddings once across all nine sessions."""

    def __init__(self, embeddings_dir, device="cuda", batch_size=64, cache_dir=None):
        self.embeddings_dir = Path(embeddings_dir)
        self._model = None
        self._preprocess = None
        super().__init__(device, batch_size, cache_dir,
                         (1, "ViT-B-32", "laion2b_s34b_b79k", "normalized-fp32"),
                         (512,), "CIFAR CLIP")

    def _extract(self, paths):
        if self._model is None:
            self._model, self._preprocess = clip_api._load_clip_model(
                "ViT-B-32", "laion2b_s34b_b79k", self.device)
        images = []
        for path in paths:
            with Image.open(path) as image:
                images.append(self._preprocess(image.convert("RGB")))
        return F.normalize(self._model.encode_image(torch.stack(images).to(self.device)), p=2, dim=1)

    def release_model(self):
        self._model = self._preprocess = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    @torch.inference_mode(False)
    @torch.no_grad()
    def candidates(self, samples, seen_classes, candidate_k=100, clip_k=50, identities=None):
        """Build label-independent candidate IDs/ranks and attach targets afterwards."""
        if not samples or min(candidate_k, clip_k) < 1:
            raise ValueError("Need queries and positive candidate/CLIP K")
        classes = _clip_class_ids(seen_classes)
        keys = [clip_api._canonical_class_name(name) for name in seen_classes]
        if len(set(keys)) != len(seen_classes):
            raise ValueError("CLIP canonical classes must be unique")
        paths = [sample["image_path"] for sample in samples]
        if identities is None:
            identities = {sample["image_path"]: sample["image_sha256"] for sample in samples
                          if sample.get("image_sha256")}
        refs = self.ensure(paths, identities)
        self.release_model()
        banks = _prepare_banks(self.embeddings_dir, keys, 512, self.device)
        # Allocate the final compact output only, with no per-image dictionaries.
        n = len(samples)
        width = min(candidate_k, len(seen_classes))
        result = dict(candidate_ids=torch.empty((n, width), dtype=torch.long),
                      clip_scores=torch.empty((n, width, 2), dtype=torch.float32),
                      clip_ranks=torch.empty((n, width, 2), dtype=torch.long),
                      target_indices=torch.empty(n, dtype=torch.long),
                      true_class_ids=torch.empty(n, dtype=torch.long))
        # Label IDs are attached as targets after candidate ranking; they do not
        # influence the bank, score, rank, valid candidate or ordering.
        for start in range(0, n, 1024):
            end = min(start + 1024, n)
            labels = []
            for sample in samples[start:end]:
                label = sample.get("true_class_raw") or sample.get("true_class")
                key = normalize_name(label)
                if label and key not in classes:
                    raise ValueError(f"Label belongs to an unseen class: {label}")
                labels.append(classes[key] if label else -1)
            batch = _candidate_union(self.get_by_identity(refs[start:end]).to(self.device),
                                     banks, seen_classes, torch.tensor(labels, device=self.device),
                                     candidate_k, clip_k)
            for key, value in batch.items():
                result[key][start:end] = value.cpu()
        print(f"CIFAR CLIP candidates: {n} queries, {len(seen_classes)} seen classes", flush=True)
        return result
