"""Reproducible refiner ablations on the repository's EC/CLIP JSON format.

This entrypoint never reads test labels while constructing candidate lists or
training a refiner. Run outputs are isolated beneath ../runs/<run_id>/.
"""
import argparse
import csv
import hashlib
import json
import random
import re
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from train import kan_fusion_ranker as legacy


CODE = Path(__file__).resolve().parent
BUNDLE = CODE.parent
REPO = BUNDLE.parent


def resolve(value):
    path = Path(value)
    return path.resolve() if path.is_absolute() else (REPO / path).resolve()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def code_hash():
    digest = hashlib.sha256()
    for path in sorted(CODE.rglob("*.py")):
        digest.update(path.relative_to(CODE).as_posix().encode())
        digest.update(bytes.fromhex(sha256(path)))
    return digest.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def rows_from_json(path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = legacy._extract_results(payload)
    if not rows:
        raise ValueError(f"No results in {path}")
    return rows


def sample_id(item):
    return str(item.get("sample_id") or item.get("image_path") or "")


def build_groups(rows, k):
    groups = []
    for item in rows:
        group = legacy._build_group_sample(item, k, force_include_true=False)
        if group is None:
            continue
        if not sample_id(item):
            raise ValueError("Each sample requires sample_id or image_path")
        groups.append((item, group))
    return groups


class LinearRanker(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Linear(in_dim, 1)

    def forward(self, x):
        return self.net(x).squeeze(-1)


class MLPRanker(nn.Module):
    def __init__(self, in_dim, hidden_dim=64, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.SiLU(),
                                 nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim // 2),
                                 nn.SiLU(), nn.Linear(hidden_dim // 2, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_refiner(kind, groups, output, seed, epochs, lr, hidden_dim):
    eligible = [g for _, g in groups if g.y_idx >= 0]
    if len(eligible) < 5:
        raise ValueError("Need at least five training samples with true class in candidate list")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    indices = list(range(len(eligible)))
    random.Random(seed).shuffle(indices)
    n_val = max(1, min(round(len(indices) * 0.2), len(indices) - 1))
    train_indices, val_indices = indices[n_val:], indices[:n_val]
    mean, std = legacy._compute_norm_stats(eligible, train_indices)
    in_dim = eligible[0].X.shape[1]
    model = (LinearRanker(in_dim) if kind == "linear"
             else MLPRanker(in_dim, hidden_dim)).to("cpu")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-4)
    best, best_state = float("inf"), None
    history = []
    for epoch in range(epochs):
        model.train()
        random.Random(seed + epoch).shuffle(train_indices)
        losses = []
        for index in train_indices:
            group = eligible[index]
            x = torch.from_numpy((group.X - mean) / std).float()
            logits = model(x).unsqueeze(0)
            target = torch.tensor([group.y_idx], dtype=torch.long)
            loss = F.cross_entropy(logits, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            val_losses = []
            for index in val_indices:
                group = eligible[index]
                x = torch.from_numpy((group.X - mean) / std).float()
                val_losses.append(float(F.cross_entropy(
                    model(x).unsqueeze(0), torch.tensor([group.y_idx]))))
        value = float(np.mean(val_losses))
        history.append({"epoch": epoch + 1, "train_loss": float(np.mean(losses)),
                        "val_loss": value})
        if value < best:
            best = value
            best_state = {key: tensor.detach().clone() for key, tensor in model.state_dict().items()}
    model.load_state_dict(best_state)
    torch.save({"kind": kind, "model_state": model.state_dict(), "X_mean": mean,
                "X_std": std, "in_dim": in_dim, "hidden_dim": hidden_dim,
                "seed": seed, "epochs": epochs, "lr": lr,
                "train_count": len(train_indices), "val_count": len(val_indices),
                "missing_true_candidate": len(groups) - len(eligible),
                "history": history}, output)
    return model, mean, std


def load_refiner(kind, checkpoint):
    if kind == "kan":
        model, mean, std, _ = legacy._load_checkpoint(str(checkpoint), torch.device("cpu"))
    else:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if saved["kind"] != kind:
            raise ValueError("Checkpoint refiner type differs from experiment")
        model = (LinearRanker(saved["in_dim"]) if kind == "linear"
                 else MLPRanker(saved["in_dim"], saved["hidden_dim"]))
        model.load_state_dict(saved["model_state"])
        mean, std = saved["X_mean"], saved["X_std"]
    model.eval()
    return model, mean, std


def raw_scores(item, group):
    ec_final = legacy._extract_ec_topk_from_section(item.get("final_topk", {}))
    by_key = {row["class_key"]: row["score"] for row in ec_final}
    return [by_key.get(key) for key in group.candidate_keys]


def make_prediction(item, group, kind, model, mean, std):
    raw = raw_scores(item, group)
    if kind == "none":
        # Original EC final top-1 score is the unrefined matching decision.
        scores = [float("-inf") if value is None else float(value) for value in raw]
        position = max(range(len(scores)), key=lambda i: scores[i])
        if not np.isfinite(scores[position]):
            position = 0
        refined = None
    else:
        with torch.no_grad():
            x = torch.from_numpy((group.X - mean) / std).float()
            logits = model(x)
            refined = [float(x) for x in logits.tolist()]
            position = int(torch.argmax(logits).item())
    predicted = group.candidate_keys[position]
    truth = group.true_key
    return {"session_id": int(item.get("session_id", 0)),
            "sample_id": sample_id(item), "true_class_id": truth,
            "predicted_class_id": predicted, "candidate_class_ids": group.candidate_keys,
            "raw_candidate_scores": raw, "refined_candidate_scores": refined,
            "candidate_count": len(group.candidate_keys),
            "correct": predicted == truth,
            "true_class_in_candidates": group.y_idx >= 0,
            "true_candidate_position": group.y_idx,
            "refiner_inputs": group.X.tolist()}


def metrics(predictions, session_map):
    grouped = defaultdict(list)
    for row in predictions:
        grouped[row["session_id"]].append(row)
    output = []
    matrix = []
    for session, rows in sorted(grouped.items()):
        if session_map:
            unknown = {row["true_class_id"] for row in rows} - session_map.keys()
            if unknown:
                raise ValueError(f"Missing class train session for {sorted(unknown)[:5]}")
        base = [row for row in rows if session_map.get(row["true_class_id"]) == 0]
        novel = [row for row in rows if session_map.get(row["true_class_id"], 0) > 0]
        correct = sum(row["correct"] for row in rows)
        value = {"session_id": session, "seen_query_count": len(rows), "correct_all": correct,
                 "accuracy_all_pct": 100 * correct / len(rows),
                 "base_query_count": len(base), "correct_base": sum(row["correct"] for row in base),
                 "accuracy_base_pct": 100 * sum(row["correct"] for row in base) / len(base) if base else None,
                 "novel_query_count": len(novel), "correct_novel": sum(row["correct"] for row in novel),
                 "accuracy_novel_pct": 100 * sum(row["correct"] for row in novel) / len(novel) if novel else None,
                 "candidate_recall_at_k_pct": 100 * sum(row["true_class_in_candidates"] for row in rows) / len(rows)}
        output.append(value)
        if session_map:
            for train_session in sorted(set(session_map.values())):
                cell = [row for row in rows if session_map[row["true_class_id"]] == train_session]
                if cell:
                    matrix.append({"session_id": session, "class_train_session": train_session,
                                   "query_count": len(cell), "correct_count": sum(row["correct"] for row in cell),
                                   "R_pct": 100 * sum(row["correct"] for row in cell) / len(cell)})
    summary = {"average_session_accuracy_pct": float(np.mean([x["accuracy_all_pct"] for x in output])),
               "final_accuracy_pct": output[-1]["accuracy_all_pct"],
               "PD_pp": output[0]["accuracy_all_pct"] - output[-1]["accuracy_all_pct"] if len(output) > 1 else None,
               "base_decline_pp": None, "n_sessions": len(output)}
    if len(output) > 1 and output[0]["accuracy_base_pct"] is not None and output[-1]["accuracy_base_pct"] is not None:
        summary["base_decline_pp"] = output[0]["accuracy_base_pct"] - output[-1]["accuracy_base_pct"]
    return output, matrix, summary


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    config_path = resolve(args.config)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    experiment = config["experiment_id"]
    kind = config["refiner"]
    if experiment not in {"E00", "E01", "E02", "E03"}:
        raise ValueError("This runner implements E00-E03 only; see status table")
    if args.limit and args.purpose != "smoke":
        raise ValueError("Limited runs must have purpose=smoke")
    if args.purpose == "benchmark" and not (args.protocol_file and args.support_manifest and
                                                args.class_session_map and args.session_id is not None and
                                                args.upstream_manifest):
        raise ValueError("Benchmark requires protocol, support, class map, session ID and upstream manifest")
    eval_path = resolve(args.eval_json)
    protocol_hash = sha256(resolve(args.protocol_file)) if args.protocol_file else None
    support_hash = sha256(resolve(args.support_manifest)) if args.support_manifest else None
    upstream = None
    if args.purpose == "benchmark":
        upstream = json.loads(resolve(args.upstream_manifest).read_text(encoding="utf-8"))
        expected = {"dataset": config["dataset"], "protocol_hash": protocol_hash,
                    "support_hash": support_hash, "eval_json_hash": sha256(eval_path)}
        if upstream.get("status") != "protocol_verified" or any(
            upstream.get(key) != value for key, value in expected.items()) or any(
            not upstream.get(key) for key in ("backbone_checkpoint_hash",
                                                   "scorer_checkpoint_hash",
                                                   "combiner_checkpoint_hash", "memory_hash")):
            raise ValueError("Upstream lineage manifest is incomplete or mismatched")
    eval_rows = rows_from_json(eval_path)
    if args.limit:
        eval_rows = eval_rows[:args.limit]
    groups = build_groups(eval_rows, int(config["candidate_pool_k"]))
    if not groups:
        raise ValueError("No valid candidate groups")
    run_id = args.run_id or f"{experiment}_{config['dataset']}_s{args.seed}_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", run_id):
        raise ValueError("run_id must be a simple name without path separators")
    out = BUNDLE / "runs" / run_id
    if out.exists() and args.resume and (out / "run.json").is_file():
        old = json.loads((out / "run.json").read_text(encoding="utf-8"))
        if old.get("status") in ("smoke_passed", "measured"):
            expected = {"experiment_id": experiment, "dataset": config["dataset"],
                        "purpose": args.purpose, "seed": args.seed,
                        "session_id": args.session_id, "eval_hash": sha256(eval_path),
                        "resolved_config_hash": sha256(config_path),
                        "bundle_code_hash": code_hash(),
                        "protocol_hash": protocol_hash, "support_hash": support_hash,
                        "class_session_map_hash": (sha256(resolve(args.class_session_map))
                                                   if args.class_session_map else None),
                        "train_json_hash": (sha256(resolve(args.train_json))
                                            if args.train_json else None),
                        "refiner_checkpoint_hash": (sha256(resolve(args.checkpoint))
                                                    if args.checkpoint else old.get("refiner_checkpoint_hash"))}
            if any(old.get(key) != value for key, value in expected.items()):
                raise ValueError("Completed run has different config, inputs or code; choose a new run ID")
            print(json.dumps({"run_dir": str(out), "status": old["status"], "resumed": True}))
            return
    out.mkdir(parents=True, exist_ok=False)
    cache_path = out / "candidate_cache.jsonl"
    with cache_path.open("w", encoding="utf-8") as stream:
        for item, group in groups:
            stream.write(json.dumps({"sample_id": sample_id(item),
                                     "candidate_class_ids": group.candidate_keys,
                                     "raw_matching_scores": raw_scores(item, group),
                                     "refiner_inputs": group.X.tolist()},
                                    ensure_ascii=False) + "\n")
    candidate_hash = sha256(cache_path)
    started = datetime.now(timezone.utc).isoformat()
    checkpoint = resolve(args.checkpoint) if args.checkpoint else None
    train_hash = None
    if args.purpose == "benchmark" and checkpoint is not None and kind != "none":
        if not args.checkpoint_provenance:
            raise ValueError("Benchmark checkpoint requires provenance manifest")
        provenance = json.loads(resolve(args.checkpoint_provenance).read_text(encoding="utf-8"))
        expected = {"checkpoint_hash": sha256(checkpoint), "dataset": config["dataset"],
                    "protocol_hash": protocol_hash, "support_hash": support_hash,
                    "candidate_cache_hash": candidate_hash}
        if provenance.get("status") != "verified" or any(
                provenance.get(key) != value for key, value in expected.items()):
            raise ValueError("Refiner checkpoint provenance does not match benchmark inputs")
    if kind != "none":
        if checkpoint is None and kind == "kan":
            raise ValueError("KAN requires --checkpoint")
        if checkpoint is None:
            if not args.train_json:
                raise ValueError("Linear/MLP training requires --train-json")
            train_path = resolve(args.train_json)
            if args.purpose == "benchmark":
                if not args.train_provenance:
                    raise ValueError("Benchmark refiner training requires train provenance")
                provenance = json.loads(resolve(args.train_provenance).read_text(encoding="utf-8"))
                if (provenance.get("status") != "verified" or
                    provenance.get("train_json_hash") != sha256(train_path) or
                    provenance.get("protocol_hash") != protocol_hash or
                    provenance.get("support_hash") != support_hash or
                    provenance.get("source_split") not in
                        ("base_train", "base_validation", "pseudo_novel")):
                    raise ValueError("Train provenance does not match allowed source split")
            train_rows = rows_from_json(train_path)
            train_ids = {sample_id(row) for row in train_rows}
            eval_ids = {sample_id(row) for row in eval_rows}
            if train_path == eval_path or train_ids & eval_ids:
                raise ValueError("Train and evaluation samples overlap")
            train_groups = build_groups(train_rows, int(config["candidate_pool_k"]))
            checkpoint = out / "refiner.pth"
            train_refiner(kind, train_groups, checkpoint, args.seed, args.epochs,
                          args.lr, args.hidden_dim)
            train_hash = sha256(train_path)
        model, mean, std = load_refiner(kind, checkpoint)
    else:
        model = mean = std = None
    session_map = {}
    if args.class_session_map:
        raw_map = json.loads(resolve(args.class_session_map).read_text(encoding="utf-8"))
        session_map = {legacy.normalize_name(k): int(v) for k, v in raw_map.items()}
    start = time.perf_counter()
    predictions = [make_prediction(item, group, kind, model, mean, std) for item, group in groups]
    if args.session_id is not None:
        for row in predictions:
            row["session_id"] = args.session_id
    if args.purpose == "benchmark":
        allowed = {key for key, session in session_map.items() if session <= args.session_id}
        if any(row["true_class_id"] not in allowed or
               not set(row["candidate_class_ids"]).issubset(allowed) for row in predictions):
            raise ValueError("Prediction contains an unseen or unmapped class")
    elapsed = time.perf_counter() - start
    for row in predictions:
        row["run_id"] = run_id
    with (out / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for row in predictions:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    session_rows, matrix, summary = metrics(predictions, session_map)
    for row in session_rows:
        row["seen_class_count"] = (sum(v <= row["session_id"] for v in session_map.values())
                                   if session_map else len({p["true_class_id"] for p in predictions
                                                            if p["session_id"] == row["session_id"]}))
        row["realized_K_cls"] = max(p["candidate_count"] for p in predictions
                                     if p["session_id"] == row["session_id"])
    write_csv(out / "metrics_session.csv", session_rows, list(session_rows[0]))
    if matrix:
        write_csv(out / "accuracy_matrix.csv", matrix, list(matrix[0]))
    write_json(out / "metrics_summary.json", summary)
    cache_hash = candidate_hash
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO,
                              text=True, capture_output=True, check=False)
    metadata = {"run_id": run_id, "experiment_id": experiment, "purpose": args.purpose,
                "dataset": config["dataset"], "seed": args.seed, "session_id": args.session_id,
                "protocol_hash": protocol_hash,
                "support_hash": support_hash,
                "backbone_checkpoint_hash": upstream.get("backbone_checkpoint_hash") if upstream else None,
                "scorer_checkpoint_hash": upstream.get("scorer_checkpoint_hash") if upstream else None,
                "combiner_checkpoint_hash": upstream.get("combiner_checkpoint_hash") if upstream else None,
                "memory_hash": upstream.get("memory_hash") if upstream else None,
                "resolved_config_hash": sha256(config_path),
                "class_session_map_hash": (sha256(resolve(args.class_session_map))
                                           if args.class_session_map else None),
                "bundle_code_hash": code_hash(),
                "eval_json": str(eval_path), "eval_hash": sha256(eval_path),
                "train_json_hash": train_hash, "refiner_checkpoint": str(checkpoint) if checkpoint else None,
                "refiner_checkpoint_hash": sha256(checkpoint) if checkpoint else None,
                "candidate_cache_hash": cache_hash, "source_module": str(Path(legacy.__file__).resolve()),
                "predictions_hash": sha256(out / "predictions.jsonl"),
                "change_manifest_hash": (sha256(BUNDLE / "changes_manifest.csv")
                                         if (BUNDLE / "changes_manifest.csv").is_file() else None),
                "code_revision": revision.stdout.strip() if revision.returncode == 0 else None,
                "parent_run_id": args.parent_run_id,
                "cwd": str(Path.cwd()), "entrypoint": str(Path(__file__).resolve()),
                "started_at": started, "completed_at": datetime.now(timezone.utc).isoformat(),
                "status": "smoke_passed" if args.purpose == "smoke" else "measured",
                "n_predictions": len(predictions), "latency_ms_per_sample": 1000 * elapsed / len(predictions),
                "candidate_misses": sum(not row["true_class_in_candidates"] for row in predictions),
                "parameters": sum(p.numel() for p in model.parameters()) if model else 0}
    write_json(out / "run.json", metadata)
    print(json.dumps({"run_dir": str(out), "summary": summary,
                      "candidate_misses": metadata["candidate_misses"]}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="JSON config, relative to repository root or absolute")
    parser.add_argument("--eval-json", required=True)
    parser.add_argument("--train-json")
    parser.add_argument("--checkpoint")
    parser.add_argument("--class-session-map", help="JSON mapping class ID/name to train session")
    parser.add_argument("--protocol-file")
    parser.add_argument("--support-manifest")
    parser.add_argument("--upstream-manifest", help="Hash lineage for benchmark EC candidate JSON")
    parser.add_argument("--checkpoint-provenance", help="KAN checkpoint lineage for benchmark")
    parser.add_argument("--train-provenance", help="Train JSON split lineage for benchmark MLP/Linear")
    parser.add_argument("--session-id", type=int)
    parser.add_argument("--run-id")
    parser.add_argument("--parent-run-id")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--purpose", choices=["smoke", "benchmark"], default="smoke")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--hidden-dim", type=int, default=64)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
