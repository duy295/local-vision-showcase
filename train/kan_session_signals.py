"""Incremental CLIP/EC scoring with per-image feature and class-score caches."""

import hashlib
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from Model.FuzzyModel import FuzzyModel
from train import clip_topk_from_json_fixed as clip_api
from train.kan_topk_signals import _clip_rank_batch, _prepare_banks, _read_batch


def _path_key(path):
    return os.path.normcase(str(Path(path).resolve()))


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _projected_pair_scores(fuzzy, query, support):
    """Evaluate the original relation network after its shared projection."""
    relation = fuzzy.relation
    branches = []
    for q, s in zip(query, support):
        cosine = (F.cosine_similarity(q, s, dim=1) + 1.0) / 2.0
        combined = torch.cat((q * s, (q - s).abs(), q + s), dim=1)
        learned = torch.sigmoid(relation.bilinear_refiner(combined).view(-1))
        branches.append(torch.sigmoid((relation.alpha * cosine + relation.beta * learned) * 2) * 0.98)
    if fuzzy.combiner is None:
        return torch.clamp(sum(branches) / 3.0, 0.0, 1.0)
    return fuzzy.combiner(*branches)


class SessionSignalCache:
    """Reuse immutable image features and eligible class scores across sessions.

    The support map supplied to `generate` is the only class universe for its
    current session. Labels are attached to the result after scoring. Every
    support with matching image content is excluded from a query's EC mean.
    """

    CACHE_VERSION = 2

    def __init__(self, weights_dir, embeddings_dir, device="cuda", batch_size=8, cache_dir=None):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.weights_dir = Path(weights_dir)
        self.embeddings_dir = Path(embeddings_dir)
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self._identities = {}
        self._features = {}
        self._scores = {}
        self._fuzzy = self._clip = self._clip_transform = None
        self._feature_dirty = self._score_dirty = False
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            self._signature = (
                self.CACHE_VERSION, "ViT-B-32", "laion2b_s34b_b79k",
                tuple(_sha256(self.weights_dir / name) for name in
                      ("backbone_full.pth", "relation_full.pth", "score_combiner_full.pth")),
            )
            packed = self._load_cache("image_features.pt")
            if packed:
                clips = dict(zip(packed["clip_ids"], packed["clip"]))
                self._features = {
                    identity: (clips.get(identity), tuple(branch[i] for branch in packed["projected"]))
                    for i, identity in enumerate(packed["ids"])
                }
            self._scores = self._load_cache("class_scores.pt")
            print(f"Session cache: {len(self._features)} images, "
                  f"{sum(len(rows) for rows in self._scores.values())} class scores", flush=True)

    def _load_cache(self, filename):
        path = self.cache_dir / filename
        if not path.is_file():
            return {}
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved.get("signature") != self._signature:
            raise ValueError(f"Cache uses different model weights: {path}")
        return saved["data"]

    def _save_cache(self, filename, data):
        if self.cache_dir is None:
            return
        path = self.cache_dir / filename
        temporary = path.with_name(path.name + ".tmp")
        torch.save({"signature": self._signature, "data": data}, temporary)
        temporary.replace(path)

    def _save_features(self):
        if self.cache_dir is None:
            return
        clip_ids = [identity for identity, (clip, _) in self._features.items() if clip is not None]
        self._save_cache("image_features.pt", {
            "ids": list(self._features), "clip_ids": clip_ids,
            "clip": torch.stack([self._features[identity][0] for identity in clip_ids]),
            "projected": tuple(torch.stack([feature[1][i] for feature in self._features.values()])
                               for i in range(3)),
        })

    def _identity(self, path, supplied=None):
        key = _path_key(path)
        if supplied is not None:
            identity = str(supplied).lower()
            if key in self._identities and self._identities[key] != identity:
                raise ValueError(f"Conflicting image identities for {path}")
            self._identities[key] = identity
        if key not in self._identities:
            self._identities[key] = _sha256(path)
        return self._identities[key]

    def _load_models(self):
        if self._fuzzy is None:
            self._fuzzy = FuzzyModel.load(self.weights_dir, device="cpu", profile="predict").to(self.device)
        if self._clip is None:
            self._clip, self._clip_transform = clip_api._load_clip_model(
                "ViT-B-32", "laion2b_s34b_b79k", self.device)

    def release_models(self):
        """Release model VRAM if the caller needs it for KAN training."""
        self._fuzzy = self._clip = self._clip_transform = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _ensure_features(self, query_refs, support_refs):
        query_paths = {identity: path for path, identity in query_refs}
        all_paths = {identity: path for path, identity in support_refs}
        all_paths.update(query_paths)
        required = {}
        for identity, path in all_paths.items():
            old_clip, old_fuzzy = self._features.get(identity, (None, None))
            need_clip = identity in query_paths and old_clip is None
            need_fuzzy = old_fuzzy is None
            if need_clip or need_fuzzy:
                required.setdefault((need_clip, need_fuzzy), []).append((identity, path))
        total = sum(len(rows) for rows in required.values())
        if not total:
            return
        done = 0
        print(f"Extracting {total} new image feature entries ({len(self._features)} cached)", flush=True)
        for (need_clip, need_fuzzy), rows in required.items():
            for start in range(0, len(rows), self.batch_size):
                batch = rows[start:start + self.batch_size]
                fuzzy_images, clip_images = _read_batch([path for _, path in batch],
                                                        self._clip_transform if need_clip else None)
                clip_features = fuzzy_projected = None
                if need_clip:
                    clip_features = F.normalize(self._clip.encode_image(clip_images.to(self.device)),
                                                p=2, dim=1).float().cpu()
                if need_fuzzy:
                    fuzzy_projected = tuple(self._fuzzy.relation.proj(branch).float().cpu()
                                            for branch in self._fuzzy.extract(fuzzy_images))
                for i, (identity, _) in enumerate(batch):
                    old_clip, old_fuzzy = self._features.get(identity, (None, None))
                    if clip_features is not None:
                        old_clip = clip_features[i].clone()
                    if fuzzy_projected is not None:
                        old_fuzzy = tuple(branch[i].clone() for branch in fuzzy_projected)
                    self._features[identity] = (old_clip, old_fuzzy)
                previous = done
                done += len(batch)
                if previous == 0 or done == total or done // 64 != previous // 64:
                    print(f"New image features: {done}/{total}", flush=True)
        self._save_features()

    def _score_missing(self, qids, queries, signatures, members, support_features, clip_rows):
        qindices, sindices, membership_indices, identities, lengths = [], [], [], [], []
        for qidx, identity in enumerate(qids):
            pair_by_support = {}
            candidates = dict.fromkeys(row["class_name"] for section in clip_rows.values()
                                       for row in section[qidx])
            for key in candidates:
                signature = signatures[key]
                cached = self._scores.setdefault(signature, {})
                if identity in cached:
                    continue
                # Support entries are matched by SHA-256, including copied paths
                # and exemplars stored under a different class's EC memory.
                indices = [idx for idx, support_id in members[key] if support_id != identity]
                if not indices:
                    cached[identity] = None
                    self._score_dirty = True
                    continue
                identities.append((signature, identity))
                lengths.append(len(indices))
                for idx in indices:
                    if idx not in pair_by_support:
                        pair_by_support[idx] = len(qindices)
                        qindices.append(qidx)
                        sindices.append(idx)
                    membership_indices.append(pair_by_support[idx])
        if not lengths:
            return 0
        qi = torch.tensor(qindices, dtype=torch.long, device=self.device)
        si = torch.tensor(sindices, dtype=torch.long, device=self.device)
        parts = []
        for qpart, spart in zip(qi.split(4096), si.split(4096)):
            parts.append(_projected_pair_scores(
                self._fuzzy, tuple(branch.index_select(0, qpart) for branch in queries),
                tuple(branch.index_select(0, spart) for branch in support_features)))
        values = torch.cat(parts).index_select(
            0, torch.tensor(membership_indices, dtype=torch.long, device=self.device))
        counts = torch.tensor(lengths, dtype=torch.long, device=self.device)
        totals = torch.segment_reduce(values, "sum", lengths=counts)
        means = totals / counts
        if not torch.isfinite(means).all():
            raise ValueError("Fuzzy EC scoring produced nonfinite scores")
        for (signature, identity), mean, total, count in zip(identities, means.tolist(),
                                                              totals.tolist(), lengths):
            self._scores[signature][identity] = (mean, total, count)
        self._score_dirty = True
        return len(identities)

    @torch.inference_mode()
    def generate(self, samples, support, *, clip_k, ec_k, support_identities=None):
        """Generate CLIP/EC rankings for a supplied session's seen classes.

        `support_identities` is an optional absolute-path→SHA-256 mapping. A
        query may carry `sha256` or `identity`. Missing hashes are computed from
        the image bytes; labels never enter the scoring or candidate selection.
        """
        if not samples or min(clip_k, ec_k) < 1 or ec_k > clip_k:
            raise ValueError("Need queries and 0 < ec_k <= clip_k")
        self._load_models()
        raw_names = {clip_api._canonical_class_name(name): name for name in support}
        if not raw_names or len(raw_names) != len(support) or not all(raw_names):
            raise ValueError("Support class names must have distinct nonempty canonical keys")
        supplied = {_path_key(path): identity for path, identity in (support_identities or {}).items()}
        support_refs, members, signatures, indices = [], {}, {}, {}
        for key, raw_name in raw_names.items():
            paths = list(support[raw_name])
            if not paths:
                raise ValueError(f"No support images for {raw_name}")
            refs = [(path, self._identity(path, supplied.get(_path_key(path)))) for path in paths]
            support_refs.extend(refs)
            signatures[key] = (key, tuple(identity for _, identity in refs))
            members[key] = [(indices.setdefault(identity, len(indices)), identity) for _, identity in refs]
        query_refs = [(row["image_path"], self._identity(row["image_path"],
                        row.get("image_sha256") or row.get("sha256") or row.get("identity")))
                      for row in samples]
        self._ensure_features(query_refs, support_refs)
        support_features = tuple(torch.stack([self._features[identity][1][i] for identity in indices]).to(self.device)
                                 for i in range(3))
        embedding_dim = self._features[query_refs[0][1]][0].numel()
        banks = _prepare_banks(self.embeddings_dir, list(raw_names), embedding_dim, self.device)

        output, new_pairs = [], 0
        for start in range(0, len(samples), 64):
            batch = samples[start:start + 64]
            qids = [identity for _, identity in query_refs[start:start + len(batch)]]
            clips = torch.stack([self._features[identity][0] for identity in qids]).to(self.device)
            queries = tuple(torch.stack([self._features[identity][1][i] for identity in qids]).to(self.device)
                            for i in range(3))
            clip_rows = {name: _clip_rank_batch(clips, bank, clip_k) for name, bank in banks.items()}
            new_pairs += self._score_missing(qids, queries, signatures, members, support_features, clip_rows)
            for qidx, (sample, identity) in enumerate(zip(batch, qids)):
                row = {"image_path": str(sample["image_path"])}
                for name, section in clip_rows.items():
                    clip_topk = section[qidx]
                    ec_rows = []
                    for candidate in clip_topk:
                        key = candidate["class_name"]
                        scores = self._scores[signatures[key]][identity]
                        if scores is None:
                            continue
                        mean, total, count = scores
                        ec_rows.append(dict(class_raw=raw_names[key], mean_score=mean,
                                            total_score=total, reps_used=count))
                    ec_rows.sort(key=lambda item: item["mean_score"], reverse=True)
                    matched = len(ec_rows)
                    ec_rows = ec_rows[:ec_k]
                    for rank, candidate in enumerate(ec_rows, 1):
                        candidate["rank"] = rank
                    row[name] = dict(top_k=ec_rows, clip_topk=clip_topk,
                                     num_clip_candidates=len(clip_topk), num_matched_ec_classes=matched)
                label = sample.get("true_class_raw") or sample.get("true_class")
                if label:
                    row.update(true_class_raw=label, true_class=label)
                output.append(row)
            if start == 0 or len(output) == len(samples) or len(output) // 256 != start // 256:
                print(f"Session CLIP/EC queries: {len(output)}/{len(samples)}; "
                      f"new class scores: {new_pairs}", flush=True)
        if self._score_dirty:
            self._save_cache("class_scores.pt", self._scores)
            self._score_dirty = False
        return output
