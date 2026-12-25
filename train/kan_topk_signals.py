"""Batched CLIP and exemplar rankings for the KAN candidate builder."""

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from Model.FuzzyModel import FuzzyModel
from train import clip_topk_from_json_fixed as clip_api


_FUZZY_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def _read_batch(paths, clip_transform=None):
    fuzzy_images, clip_images = [], []
    for path in paths:
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            fuzzy_images.append(_FUZZY_TRANSFORM(rgb))
            if clip_transform is not None:
                clip_images.append(clip_transform(rgb))
    return torch.stack(fuzzy_images), torch.stack(clip_images) if clip_images else None


def _prepare_support(fuzzy, support, batch_size):
    names = list(support)
    keys = [clip_api._canonical_class_name(name) for name in names]
    if not keys or len(keys) != len(set(keys)) or any(not key for key in keys):
        raise ValueError("Support class names must have distinct nonempty canonical keys")
    unique_paths = {}
    members = {}
    for key, name in zip(keys, names):
        paths = list(support[name])
        if not paths:
            raise ValueError(f"No exemplar images for {name}")
        members[key] = []
        for path in paths:
            canonical = str(Path(path).resolve())
            index = unique_paths.setdefault(canonical, len(unique_paths))
            members[key].append(index)

    paths = list(unique_paths)
    pieces = []
    for start in range(0, len(paths), batch_size):
        images, _ = _read_batch(paths[start:start + batch_size])
        pieces.append(fuzzy.extract(images))
        done = min(start + batch_size, len(paths))
        if start == 0 or done == len(paths) or done // 128 != start // 128:
            print(f"EC support features: {done}/{len(paths)}", flush=True)
    features = tuple(torch.cat(branch) for branch in zip(*pieces))
    return dict(zip(keys, names)), members, features


def _prepare_banks(embeddings_dir, keys, embedding_dim, device):
    final_files, global_files = clip_api._find_embedding_files(str(embeddings_dir))
    banks = {}
    for name, files in (("final_topk", final_files), ("global_topk", global_files)):
        bank, summary = clip_api._prepare_embedding_bank_from_allowed_keys(
            files, embedding_dim, device, keys)
        if summary["files_loaded"] != len(keys):
            missing = set(keys) - set(bank["names"])
            raise ValueError(f"{name}: missing/invalid embeddings for {sorted(missing)}")
        if not torch.isfinite(bank["matrix"]).all():
            raise ValueError(f"{name}: CLIP embedding bank contains nonfinite values")
        banks[name] = bank
    return banks


def _clip_rank_batch(embeddings, bank, k):
    scores = embeddings @ bank["matrix"].T
    values, indices = torch.topk(scores, min(k, scores.shape[1]), dim=1)
    return [
        [dict(rank=rank, class_name=bank["names"][idx], similarity=score,
              embedding_file=bank["paths"][idx])
         for rank, (idx, score) in enumerate(zip(index_row, score_row), 1)]
        for index_row, score_row in zip(indices.tolist(), values.tolist())
    ]


def _fuzzy_rank_batch(fuzzy, queries, support_features, members, clip_rows,
                      class_names, ec_k):
    """Score only the union of CLIP candidates, once per query, then rerank each bank."""
    device = queries[0].device
    query_indices, support_indices, lengths, identities = [], [], [], []
    for qidx in range(queries[0].shape[0]):
        candidates = dict.fromkeys(row["class_name"] for section in clip_rows.values()
                                   for row in section[qidx])
        for key in candidates:
            indices = members[key]
            identities.append((qidx, key))
            lengths.append(len(indices))
            query_indices.extend([qidx] * len(indices))
            support_indices.extend(indices)

    qidxs = torch.tensor(query_indices, dtype=torch.long, device=device)
    sidxs = torch.tensor(support_indices, dtype=torch.long, device=device)
    pieces = []
    for qi, si in zip(qidxs.split(2048), sidxs.split(2048)):
        q = tuple(branch.index_select(0, qi) for branch in queries)
        s = tuple(branch.index_select(0, si) for branch in support_features)
        pieces.append(fuzzy.score_features(q, s))
    pair_scores = torch.cat(pieces)
    counts = torch.tensor(lengths, dtype=torch.long, device=device)
    totals = torch.segment_reduce(pair_scores, "sum", lengths=counts)
    means = totals / counts
    if not torch.isfinite(means).all():
        raise ValueError("Fuzzy exemplar scoring produced nonfinite values")
    score_by_query = [dict() for _ in range(queries[0].shape[0])]
    for (qidx, key), total, mean, count in zip(identities, totals.tolist(),
                                            means.tolist(), lengths):
        score_by_query[qidx][key] = (mean, total, count)

    result = [dict() for _ in score_by_query]
    for name, section in clip_rows.items():
        for qidx, clip_topk in enumerate(section):
            ec_rows = []
            for row in clip_topk:
                key = row["class_name"]
                mean, total, count = score_by_query[qidx][key]
                ec_rows.append(dict(class_raw=class_names[key], mean_score=mean,
                                    total_score=total, reps_used=count))
            ec_rows.sort(key=lambda row: row["mean_score"], reverse=True)
            ec_rows = ec_rows[:ec_k]
            for rank, row in enumerate(ec_rows, 1):
                row["rank"] = rank
            result[qidx][name] = dict(top_k=ec_rows, clip_topk=clip_topk,
                                      num_clip_candidates=len(clip_topk),
                                      num_matched_ec_classes=len(clip_topk))
    return result


@torch.inference_mode()
def generate_signals(samples, support, embeddings_dir, weights_dir, *, clip_k, ec_k,
                     device="cuda", batch_size=8, output_path=None):
    """Return legacy-compatible rankings with labels attached only after scoring.

    ``support`` defines the class universe. The optional output JSON can be reused
    directly by the KAN trainer without running either image backbone again.
    """
    if not samples or min(clip_k, ec_k, batch_size) < 1 or ec_k > clip_k:
        raise ValueError("Need at least one query, positive K/batch size and ec_k <= clip_k")
    device = torch.device(device)
    fuzzy = FuzzyModel.load(weights_dir, device="cpu", profile="predict").to(device)
    class_names, members, support_features = _prepare_support(fuzzy, support, batch_size)
    clip_model, clip_transform = clip_api._load_clip_model(
        "ViT-B-32", "laion2b_s34b_b79k", device)

    results, banks = [], None
    for start in range(0, len(samples), batch_size):
        batch = samples[start:start + batch_size]
        fuzzy_images, clip_images = _read_batch([row["image_path"] for row in batch], clip_transform)
        image_embeddings = F.normalize(clip_model.encode_image(clip_images.to(device)), p=2, dim=1)
        if banks is None:
            banks = _prepare_banks(embeddings_dir, list(class_names), image_embeddings.shape[1], device)
        clip_rows = {name: _clip_rank_batch(image_embeddings, bank, clip_k)
                     for name, bank in banks.items()}
        queries = fuzzy.extract(fuzzy_images)
        rows = _fuzzy_rank_batch(fuzzy, queries, support_features, members, clip_rows,
                                 class_names, ec_k)
        for sample, row in zip(batch, rows):
            row["image_path"] = str(sample["image_path"])
            if sample.get("true_class") or sample.get("true_class_raw"):
                label = sample.get("true_class_raw") or sample["true_class"]
                row["true_class_raw"] = label
                row["true_class"] = label
        results.extend(rows)
        done = len(results)
        if start == 0 or done == len(samples) or done // 64 != start // 64:
            print(f"CLIP/EC queries: {done}/{len(samples)}", flush=True)

    if output_path is not None:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_name(output.name + ".tmp")
        payload = dict(clip_top_k=clip_k, ec_top_k=ec_k,
                       selected_ec_classes=list(support), results=results)
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, allow_nan=False)
        temporary.replace(output)
    return results
