"""Jointly fit projection, fuzzy exemplar relation/attention and KAN in each FSCIL session."""

import argparse
import json
import math
import random
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from Model.RelationKAN import RelationKAN
from Model.kan_model import image_identity
from train.kan_session_data import load_session_data, session_lineage, save_session_support
from train.kan_topk_training import _split_stratified
from train.relation_kan_features import ResNetFeatureCache, make_clip_candidates, clip_items_for_samples
from train.retrain_kan_sessions import write_json, verify_or_write, update_summary, class_accuracy


ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "artifacts/kan_cub200_sessions_clip50_ec20_20261219"


class ExemplarBank:
    """Keep each distinct image embedding once, with per-class membership indices."""

    def __init__(self, support, identities, cache, device):
        self.names = list(support)
        self.paths = []
        self.identity_indices = {}
        members = []
        self.class_paths = []
        for paths in support.values():
            row = []
            for path in paths:
                identity = identities[path]
                if identity not in self.identity_indices:
                    self.identity_indices[identity] = len(self.paths)
                    self.paths.append(path)
                row.append(self.identity_indices[identity])
            members.append(row)
            self.class_paths.append(list(paths))
        width = max(map(len, members))
        self.members = torch.tensor([row + [-1] * (width - len(row)) for row in members],
                                    dtype=torch.long, device=device)
        self.features = cache.get(self.paths, identities).to(device)


class QueryBatches:
    def __init__(self, samples, items, bank, identities, cache, args):
        self.samples = samples
        self.bank = bank
        self.device = torch.device(args.device)
        data = make_clip_candidates(items, samples, bank.names, candidate_k=args.candidate_k,
                                    clip_k=args.clip_k)
        self.candidate_ids = data["candidate_ids"].to(self.device)
        self.clip_scores = data["clip_scores"].to(self.device)
        self.clip_ranks = data["clip_ranks"].to(self.device)
        self.targets = data["target_indices"].to(self.device)
        paths = [sample["image_path"] for sample in samples]
        self.features = cache.get(paths, identities).to(self.device)
        self.support_ids = torch.tensor([
            bank.identity_indices.get(identities[path], -1) for path in paths
        ], dtype=torch.long, device=self.device)
        cache.release_model()

    def forward(self, model, indices, projected_support=None):
        index = torch.as_tensor(indices, dtype=torch.long, device=self.device)
        return model(self.features[index], self.bank.features, self.candidate_ids[index],
                     self.clip_scores[index], self.clip_ranks[index], self.bank.members,
                     self.support_ids[index], projected_support=projected_support)


def masked_ce(logits, targets, valid, smoothing=0.0):
    log_prob = F.log_softmax(logits.masked_fill(~valid, -torch.inf), dim=1)
    hard = -log_prob.gather(1, targets[:, None]).squeeze(1)
    # Exclude padded candidate positions from label smoothing.
    smooth = -log_prob.masked_fill(~valid, 0).sum(1) / valid.sum(1)
    return ((1 - smoothing) * hard + smoothing * smooth).mean()


def joint_loss(output, targets, valid, relation_weight):
    kan_ce = masked_ce(output["logits"], targets, valid, smoothing=.05)
    relation_valid = valid & output["member_mask"].any(dim=-1)
    covered = relation_valid.gather(1, targets[:, None]).squeeze(1)
    if covered.any():
        fuzzy_logits = torch.logit(output["class_membership"].clamp(1e-5, 1 - 1e-5))
        relation_ce = masked_ce(fuzzy_logits[covered], targets[covered], relation_valid[covered])
    else:
        relation_ce = kan_ce.new_zeros(())
    return kan_ce + relation_weight * relation_ce, kan_ce, relation_ce


def kan_gradient_norms(model, kan_loss):
    parameters = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
    gradients = torch.autograd.grad(kan_loss, [param for _, param in parameters],
                                    retain_graph=True, allow_unused=True)
    squares = {}
    for (name, _), gradient in zip(parameters, gradients):
        group = name.split(".", 1)[0]
        squares.setdefault(group, 0.0)
        if gradient is not None:
            squares[group] += float(gradient.detach().square().sum())
    return {key: math.sqrt(value) for key, value in squares.items()}


def parameter_changes(model, initial):
    squares = {}
    for name, param in model.named_parameters():
        group = name.split(".", 1)[0]
        squares[group] = squares.get(group, 0.0) + float((param.detach().cpu() - initial[name]).square().sum())
    return {key: math.sqrt(value) for key, value in squares.items()}


@torch.no_grad()
def evaluate(model, batches, indices, batch_size, *, collect=False):
    model.eval()
    total = len(indices)
    correct = covered_count = 0
    nll = 0.0
    results = []
    projected_support = model.encode_features(batches.bank.features)
    for start in range(0, total, batch_size):
        rows = indices[start:start + batch_size]
        output = batches.forward(model, rows, projected_support=projected_support)
        candidates = batches.candidate_ids[rows]
        targets = batches.targets[rows]
        probabilities = F.softmax(output["logits"].masked_fill(candidates < 0, -torch.inf), dim=1)
        if not torch.isfinite(probabilities).all() or not torch.allclose(
                probabilities.sum(1), torch.ones_like(probabilities[:, 0]), atol=1e-5):
            raise RuntimeError("Invalid KAN candidate probability distribution")
        predictions = probabilities.argmax(1)
        covered = targets >= 0
        correct += int((predictions == targets).sum())
        covered_count += int(covered.sum())
        if covered.any():
            nll += float(-probabilities[covered, targets[covered]].clamp_min(1e-12).log().sum())
        if not collect:
            continue
        p = probabilities.cpu()
        classes = candidates.cpu()
        fuzzy = output["class_membership"].cpu()
        weights = output["exemplar_weights"].cpu()
        member_mask = output["member_mask"].cpu()
        for j, idx in enumerate(rows):
            sample = batches.samples[idx]
            valid = classes[j] >= 0
            order = p[j].argsort(descending=True)
            order = order[valid[order]][:5].tolist()
            pred_position = int(predictions[j])
            pred_class = int(classes[j, pred_position])
            exemplars = []
            for position in weights[j, pred_position].argsort(descending=True).tolist():
                if member_mask[j, pred_position, position]:
                    exemplars.append({"image_path": batches.bank.class_paths[pred_class][position],
                                      "weight": float(weights[j, pred_position, position])})
            results.append({
                "image_path": sample["image_path"], "true_class": sample.get("true_class", ""),
                "pred_class": batches.bank.names[pred_class],
                "is_correct": bool(predictions[j] == targets[j]),
                "target_in_candidates": bool(covered[j]),
                "candidate_classes": [batches.bank.names[int(i)] for i in classes[j, valid]],
                "probabilities": p[j, valid].tolist(),
                "top_k": [{"class": batches.bank.names[int(classes[j, k])],
                           "prob": float(p[j, k]), "fuzzy_membership": float(fuzzy[j, k])}
                          for k in order],
                "predicted_class_exemplar_weights": exemplars,
            })
    report = dict(total_images=total, correct=correct, accuracy=100 * correct / total,
                  candidate_hits=covered_count, candidate_misses=total - covered_count,
                  candidate_recall=100 * covered_count / total,
                  conditional_accuracy=100 * correct / covered_count if covered_count else None,
                  conditional_nll=nll / covered_count if covered_count else None)
    if collect:
        report["results"] = results
    return report


def train(model, batches, args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    groups = [SimpleNamespace(true_key=sample["true_class"]) for sample in batches.samples]
    train_ids, val_ids = _split_stratified(groups, .2, args.seed)
    eligible = [i for i in train_ids if int(batches.targets[i]) >= 0]
    if not eligible:
        raise RuntimeError("No labeled training query has a naturally retrieved target class")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs,
                                                          eta_min=args.lr * .05)
    initial = {name: param.detach().cpu().clone() for name, param in model.named_parameters()}
    print(f"Train split: {len(train_ids)}, covered={len(eligible)}, validation={len(val_ids)}", flush=True)
    history = []
    best_state = None
    best_accuracy, best_nll, best_epoch, stale = -1.0, math.inf, 0, 0
    gradient_norms = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        shuffled = eligible.copy()
        random.shuffle(shuffled)
        total_loss = total_kan = total_relation = 0.0
        correct = 0
        for start in range(0, len(shuffled), args.train_batch_size):
            rows = shuffled[start:start + args.train_batch_size]
            optimizer.zero_grad(set_to_none=True)
            output = batches.forward(model, rows)
            targets = batches.targets[rows]
            valid = batches.candidate_ids[rows] >= 0
            loss, kan_ce, relation_ce = joint_loss(output, targets, valid, args.relation_weight)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite joint loss at epoch {epoch}")
            if gradient_norms is None:
                gradient_norms = kan_gradient_norms(model, kan_ce)
                print("KAN cross-entropy gradient norms: " + json.dumps(gradient_norms), flush=True)
                for module in ("visual_projection", "relation", "attention", "kan"):
                    if not math.isfinite(gradient_norms.get(module, 0)) or gradient_norms.get(module, 0) <= 0:
                        raise RuntimeError(f"KAN cross-entropy does not reach {module}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.detach()) * len(rows)
            total_kan += float(kan_ce.detach()) * len(rows)
            total_relation += float(relation_ce.detach()) * len(rows)
            correct += int((output["logits"].argmax(1) == targets).sum())
        scheduler.step()
        val = evaluate(model, batches, val_ids, args.eval_batch_size)
        record = dict(epoch=epoch, train_loss=total_loss / len(eligible),
                      train_kan_ce=total_kan / len(eligible), train_relation_ce=total_relation / len(eligible),
                      train_accuracy=100 * correct / len(train_ids), val_accuracy=val["accuracy"],
                      val_nll=val["conditional_nll"], val_candidate_recall=val["candidate_recall"])
        history.append(record)
        print(f"Epoch {epoch:03d} | loss={record['train_loss']:.4f} "
              f"KAN CE={record['train_kan_ce']:.4f} relation CE={record['train_relation_ce']:.4f} "
              f"train={record['train_accuracy']:.2f}% val={val['accuracy']:.2f}%", flush=True)
        nll = val["conditional_nll"] if val["conditional_nll"] is not None else math.inf
        if val["accuracy"] > best_accuracy or (val["accuracy"] == best_accuracy and nll < best_nll):
            best_accuracy, best_nll, best_epoch, stale = val["accuracy"], nll, epoch, 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
        if stale >= args.patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    return dict(history=history, best_epoch=best_epoch, best_val_accuracy=best_accuracy,
                train_indices=train_ids, val_indices=val_ids, covered_train_indices=eligible,
                train_candidate_recall=100 * len(eligible) / len(train_ids),
                kan_only_gradient_norms=gradient_norms, parameter_change_norms=parameter_changes(model, initial))


def get_clip_items(args, session, phase, samples, classes):
    path = args.clip_source_dir / f"s{session:02d}" / f"{phase}_signals.json"
    if path.exists():
        return path
    return clip_items_for_samples(samples, classes, ROOT / "my_fscil_data/output_json/output_json/CUB200",
                                  device=args.device, batch_size=args.feature_batch_size, top_k=args.clip_k)


def run_session(args, data, cache, session):
    view = data.view(session)
    directory = args.run_dir / f"s{session:02d}"
    checkpoint_path = args.checkpoint_dir / f"relation_kan_s{session:02d}.pth"
    save_session_support(data, session, directory)
    config = dict(feature_dim=2048, projection_dim=args.projection_dim, relation_dim=64,
                  hidden_dim=64, grid_size=16, dropout=.1, ec_k=args.ec_k, clip_k=args.clip_k)
    lineage = session_lineage(view, data.identities)
    print(f"RELATION KAN SESSION {session} | {len(view.seen_classes)} classes | "
          f"train {len(view.train_samples)} | test {len(view.test_samples)}", flush=True)
    bank = ExemplarBank(view.support, data.identities, cache, args.device)
    if not checkpoint_path.exists():
        # Train and validation consume only the training split's images and CLIP lists.
        train_data = QueryBatches(view.train_samples, get_clip_items(args, session, "train", view.train_samples,
                                  view.seen_classes), bank, data.identities, cache, args)
        torch.manual_seed(args.seed)
        model = RelationKAN(**config).to(args.device)
        metadata = train(model, train_data, args)
        checkpoint = dict(format_version=1, architecture="RelationKAN", session=session,
                          model_config=config, model_state={key: value.detach().cpu() for key, value in model.state_dict().items()},
                          backbone_path=str(ROOT / "weights/backbone_full.pth"), backbone_sha256=args.backbone_sha256,
                          clip_k=args.clip_k, ec_k=args.ec_k, candidate_k=args.candidate_k,
                          support=view.support, lineage=lineage, metadata=metadata)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = checkpoint_path.with_suffix(".pth.tmp")
        torch.save(checkpoint, temporary)
        temporary.replace(checkpoint_path)
        write_json(directory / "training.json", metadata)
        del train_data, model
        if args.device == "cuda":
            torch.cuda.empty_cache()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if (checkpoint["session"] != session or checkpoint["lineage"] != lineage or
            checkpoint["model_config"] != config or checkpoint["support"] != view.support or
            checkpoint["backbone_sha256"] != args.backbone_sha256 or checkpoint["clip_k"] != args.clip_k or
            checkpoint["candidate_k"] != args.candidate_k):
        raise ValueError(f"Checkpoint protocol mismatch: {checkpoint_path}")
    model = RelationKAN(**config).to(args.device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    metadata = checkpoint["metadata"]
    print(f"Session {session} joint checkpoint saved; evaluating held-out images", flush=True)
    evaluation_path = directory / "evaluation.json"
    if evaluation_path.exists():
        evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    else:
        test_data = QueryBatches(view.test_samples, get_clip_items(args, session, "test", view.test_samples,
                                 view.seen_classes), bank, data.identities, cache, args)
        evaluation = evaluate(model, test_data, list(range(len(view.test_samples))), args.eval_batch_size, collect=True)
        write_json(evaluation_path, evaluation)
    if evaluation["total_images"] != len(view.test_samples):
        raise ValueError("Evaluation did not include all seen test queries")
    best = next(row for row in metadata["history"] if row["epoch"] == metadata["best_epoch"])
    summary = dict(session=session, seen_classes=len(view.seen_classes), train_queries=len(view.train_samples),
                   test_queries=len(view.test_samples), best_epoch=metadata["best_epoch"],
                   epochs=len(metadata["history"]), first_train_loss=metadata["history"][0]["train_loss"],
                   best_train_loss=best["train_loss"], validation_accuracy=metadata["best_val_accuracy"],
                   accuracy=evaluation["accuracy"], candidate_recall=evaluation["candidate_recall"],
                   base_accuracy=class_accuracy(evaluation["results"], 1, 100),
                   novel_accuracy=class_accuracy(evaluation["results"], 101, len(view.seen_classes)),
                   conditional_accuracy=evaluation["conditional_accuracy"], conditional_nll=evaluation["conditional_nll"],
                   checkpoint=str(checkpoint_path))
    write_json(directory / "summary.json", summary)
    print(f"RELATION KAN SESSION {session} COMPLETE | accuracy={summary['accuracy']:.2f}% | "
          f"candidate recall={summary['candidate_recall']:.2f}%", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_root", type=Path, required=True)
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--checkpoint_dir", type=Path, required=True)
    parser.add_argument("--clip_source_dir", type=Path, default=BASELINE)
    parser.add_argument("--clip_k", type=int, default=50)
    parser.add_argument("--ec_k", type=int, default=20)
    parser.add_argument("--candidate_k", type=int, default=100)
    parser.add_argument("--projection_dim", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--relation_weight", type=float, default=.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--feature_batch_size", type=int, default=16)
    parser.add_argument("--train_batch_size", type=int, default=32)
    parser.add_argument("--eval_batch_size", type=int, default=64)
    parser.add_argument("--cpu_threads", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--end_session", choices=range(11), type=int, default=10)
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if min(args.epochs, args.patience, args.projection_dim, args.train_batch_size,
           args.feature_batch_size, args.eval_batch_size, args.clip_k, args.ec_k,
           args.candidate_k) <= 0 or args.ec_k > args.clip_k or args.relation_weight < 0:
        raise ValueError("Invalid joint training configuration")
    torch.set_num_threads(args.cpu_threads)
    for key in ("dataset_root", "run_dir", "checkpoint_dir", "clip_source_dir"):
        setattr(args, key, getattr(args, key).resolve())
    args.backbone_sha256 = image_identity(ROOT / "weights/backbone_full.pth")
    protocol = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
                if key not in ("device", "end_session", "cpu_threads")}
    verify_or_write(args.run_dir / "run_config.json", protocol)
    data = load_session_data(args.dataset_root, novel_support_policy="all")
    cache = ResNetFeatureCache(ROOT / "weights", device=args.device, batch_size=args.feature_batch_size,
                              cache_dir=args.run_dir / "frozen_resnet_features")
    summaries = []
    for session in range(args.end_session + 1):
        summaries.append(run_session(args, data, cache, session))
        update_summary(args.run_dir, summaries)


if __name__ == "__main__":
    main()
