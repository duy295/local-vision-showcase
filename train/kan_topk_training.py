"""Batched KAN training on independently retrieved candidate scores."""

import math
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from Model.kan_model import build_group_sample
from train import kan_fusion_ranker as legacy


def make_groups(items, candidate_pool_k):
    return [
        build_group_sample(
            item, candidate_pool_k,
            label=item.get("true_class_raw") or item.get("true_class") or "",
        )
        for item in items
    ]


class _Batches:
    """Keep normalized features on CPU and move only a batch to the device."""

    def __init__(self, groups, mean, std, device, loss_alpha, loss_beta,
                 loss_gamma, loss_rank_power):
        self.groups = groups
        self.device = device
        self.features = [torch.from_numpy(((g.X - mean) / std).astype(np.float32))
                         for g in groups]
        self.weights = [
            legacy.compute_sample_loss_weight(g, loss_alpha, loss_beta,
                                              loss_gamma, loss_rank_power)
            for g in groups
        ]

    def get(self, indices):
        features = [self.features[i] for i in indices]
        lengths = [len(x) for x in features]
        x = torch.cat(features).to(self.device)
        weights = torch.tensor([self.weights[i] for i in indices],
                               dtype=torch.float32, device=self.device)
        targets = torch.tensor([self.groups[i].y_idx for i in indices],
                               dtype=torch.long, device=self.device)
        return x, lengths, targets, weights


def _probability_logits(logits, lengths):
    """Mask padding before normalizing each separate query's candidate rows."""
    padded = pad_sequence(logits.split(lengths), batch_first=True,
                          padding_value=-torch.inf)
    counts = torch.tensor(lengths, device=logits.device)
    mask = torch.arange(padded.shape[1], device=logits.device) < counts[:, None]
    return F.log_softmax(padded, dim=1), mask


def _auxiliary_loss(embeddings, lengths, lambda_aux):
    # The original objective averages pairwise modality cosines per query.
    norms = [F.normalize(embeddings[name], p=2, dim=1)
             for name in ("ecf", "ecg", "cf", "cg")]
    row_cosines = sum((a * b).sum(dim=1)
                      for i, a in enumerate(norms) for b in norms[i + 1:]) / 6
    counts = torch.tensor(lengths, device=row_cosines.device)
    group_ids = torch.repeat_interleave(
        torch.arange(len(lengths), device=row_cosines.device), counts,
        output_size=row_cosines.numel(),
    )
    sums = row_cosines.new_zeros(len(lengths)).scatter_add_(0, group_ids, row_cosines)
    return -lambda_aux * (sums / counts).mean()


@torch.no_grad()
def _evaluate(model, batches, indices, batch_size, *, collect=False, top_k_out=5):
    model.eval()
    rows = []
    total = covered = correct = 0
    nll = weighted_nll = brier = 0.0
    for start in range(0, len(indices), batch_size):
        batch_indices = indices[start:start + batch_size]
        x, lengths, targets, weights = batches.get(batch_indices)
        logits = model(x)
        log_probs, _ = _probability_logits(logits, lengths)
        probs = log_probs.exp()
        if not torch.isfinite(probs).all():
            raise ValueError("KAN produced non-finite candidate probabilities")
        pred = probs.argmax(dim=1)
        hits = targets >= 0
        labeled = sum(bool(batches.groups[i].true_key) for i in batch_indices)
        batch_covered = int(hits.sum())
        total += labeled
        covered += batch_covered
        correct += int((pred == targets).sum())
        if batch_covered:
            target_log_probs = log_probs[hits, targets[hits]]
            target_probs = target_log_probs.exp()
            nll -= float(target_log_probs.sum())
            weighted_nll -= float((target_log_probs * weights[hits]).sum())
            brier += float((probs[hits].square().sum(dim=1) - 2 * target_probs + 1).sum())
        if not collect:
            continue
        logits_cpu = logits.cpu().split(lengths)
        probs_cpu = probs.cpu()
        pred_cpu = pred.cpu().tolist()
        for row_no, group_idx in enumerate(batch_indices):
            group = batches.groups[group_idx]
            probability = probs_cpu[row_no, :lengths[row_no]]
            order = probability.argsort(descending=True, stable=True).tolist()
            candidate_rows = [
                {"rank": rank, "class": group.candidate_raw[i],
                 "class_key": group.candidate_keys[i], "prob": float(probability[i]),
                 "logit": float(logits_cpu[row_no][i])}
                for rank, i in enumerate(order[:top_k_out], 1)
            ]
            column = pred_cpu[row_no]
            row = dict(image_path=group.image_path, pred_class=group.candidate_raw[column],
                       pred_key=group.candidate_keys[column], candidate_keys=group.candidate_keys,
                       candidate_raw=group.candidate_raw, probabilities=probability.tolist(),
                       top_k=candidate_rows)
            if group.true_key:
                row.update(true_class=group.true_class_raw, target_in_candidates=group.y_idx >= 0,
                           is_correct=column == group.y_idx)
            rows.append(row)
    result = dict(
        total_images=len(indices), labeled_images=total, correct=correct,
        accuracy=100 * correct / total if total else None,
        candidate_hits=covered, candidate_misses=total - covered,
        candidate_recall=100 * covered / total if total else None,
        conditional_accuracy=100 * correct / covered if covered else None,
        conditional_nll=nll / covered if covered else None,
        conditional_brier=brier / covered if covered else None,
        conditional_weighted_nll=weighted_nll / covered if covered else None,
    )
    if collect:
        result["results"] = rows
    return result


def evaluate_batched(model, groups, mean, std, *, device="cpu", batch_size=32, top_k_out=5):
    if batch_size < 1 or top_k_out < 1:
        raise ValueError("batch_size and top_k_out must be positive")
    batches = _Batches(groups, np.asarray(mean), np.asarray(std), device, .15, .15, .25, 1.)
    model.to(device)
    return _evaluate(model, batches, list(range(len(groups))), batch_size,
                     collect=True, top_k_out=top_k_out)


def _split_stratified(groups, val_ratio, seed):
    """Keep each class represented in both splits whenever it has two queries."""
    rng = random.Random(seed)
    by_class = {}
    for i, group in enumerate(groups):
        by_class.setdefault(group.true_key, []).append(i)
    train_idx, val_idx = [], []
    for indices in by_class.values():
        rng.shuffle(indices)
        if len(indices) == 1:
            train_idx.extend(indices)
            continue
        n_val = max(1, min(len(indices) - 1, round(len(indices) * val_ratio)))
        val_idx.extend(indices[:n_val])
        train_idx.extend(indices[n_val:])
    if not val_idx:
        # All classes have only one query, so representation in both splits is impossible.
        return legacy._split_train_val(len(groups), val_ratio, seed)
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx, val_idx


def train_batched(groups, *, epochs=50, patience=12, lr=1e-3, weight_decay=1e-4,
                  hidden_dim=64, grid_size=16, dropout=.1, val_ratio=.2, seed=42,
                  device="cpu", batch_size=16, loss_alpha=.15, loss_beta=.15,
                  loss_gamma=.25, loss_rank_power=1., lambda_aux=.1,
                  use_feature_encoder=True, stratified=False):
    """Fit KAN without creating candidates from ground truth labels."""
    if len(groups) < 5 or not all(g.true_key for g in groups):
        raise ValueError("Need at least five labeled query groups")
    if not 0 < val_ratio < 1 or min(epochs, patience, batch_size) < 1:
        raise ValueError("Invalid training budget or validation ratio")
    if not np.isfinite([lr, weight_decay, lambda_aux, loss_alpha, loss_beta,
                       loss_gamma, loss_rank_power]).all() or lr <= 0 or weight_decay < 0:
        raise ValueError("Invalid optimizer or loss parameters")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if stratified:
        train_idx, val_idx = _split_stratified(groups, val_ratio, seed)
    else:
        train_idx, val_idx = legacy._split_train_val(len(groups), val_ratio, seed)
    covered_train = [i for i in train_idx if groups[i].y_idx >= 0]
    missed_train = [i for i in train_idx if groups[i].y_idx < 0]
    if not covered_train:
        raise ValueError("No training targets appear in independently selected candidates")
    mean, std = legacy._compute_norm_stats(groups, covered_train)
    batches = _Batches(groups, mean, std, device, loss_alpha, loss_beta,
                       loss_gamma, loss_rank_power)
    model_config = dict(in_dim=groups[0].X.shape[1], hidden_dim=hidden_dim,
                        grid_size=grid_size, dropout=dropout,
                        use_feature_encoder=use_feature_encoder)
    model = legacy.KANRanker(**model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    def schedule(epoch):
        if epoch < 5:
            return (epoch + 1) / 5
        progress = (epoch - 5) / max(1, epochs - 5)
        return .01 + .99 * .5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    print(f"Train split: {len(train_idx)} queries; covered={len(covered_train)}, "
          f"missing={len(missed_train)}; validation={len(val_idx)}", flush=True)
    best_acc, best_nll, best_state, best_epoch, stale = -1., math.inf, None, None, 0
    history = []
    shuffled = covered_train.copy()
    for epoch in range(1, epochs + 1):
        model.train()
        random.shuffle(shuffled)
        total_loss = 0.0
        correct = 0
        for start in range(0, len(shuffled), batch_size):
            indices = shuffled[start:start + batch_size]
            x, lengths, targets, weights = batches.get(indices)
            optimizer.zero_grad()
            if use_feature_encoder:
                logits, embeddings = model(x, return_embeddings=True)
                aux = _auxiliary_loss(embeddings, lengths, lambda_aux)
            else:
                logits, aux = model(x), x.new_zeros(())
            log_probs, mask = _probability_logits(logits, lengths)
            hard_ce = -log_probs.gather(1, targets[:, None]).squeeze(1)
            smooth_ce = -log_probs.masked_fill(~mask, 0.).sum(dim=1) / mask.sum(dim=1)
            ce = .9 * hard_ce + .1 * smooth_ce
            loss = (weights * ce).mean() + aux
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite training loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            total_loss += float(loss.detach()) * len(indices)
            correct += int((log_probs.argmax(dim=1) == targets).sum())
        scheduler.step()
        val = _evaluate(model, batches, val_idx, batch_size)
        val_acc = val["accuracy"] / 100
        val_nll = val["conditional_nll"]
        record = dict(epoch=epoch, train_loss=total_loss / len(shuffled),
                      train_acc=correct / len(train_idx),
                      conditional_train_acc=correct / len(shuffled),
                      val_loss=val["conditional_weighted_nll"], val_acc=val_acc,
                      val_candidate_recall=val["candidate_recall"],
                      val_conditional_accuracy=val["conditional_accuracy"], val_nll=val_nll)
        history.append(record)
        print(f"Epoch {epoch:03d} | train_loss={record['train_loss']:.4f} "
              f"train_acc={record['train_acc']:.4f} | val_acc={val_acc:.4f} "
              f"val_nll={val_nll}", flush=True)
        selection_nll = math.inf if val_nll is None else val_nll
        if val_acc > best_acc or (val_acc == best_acc and selection_nll < best_nll):
            best_acc, best_nll, best_epoch, stale = val_acc, selection_nll, epoch, 0
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
        else:
            stale += 1
        if stale >= patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    metadata = dict(
        model_type="kan", model_config=model_config, seed=seed,
        train_indices=train_idx, val_indices=val_idx,
        covered_train_indices=covered_train, skipped_train_indices=missed_train,
        covered_val_indices=[i for i in val_idx if groups[i].y_idx >= 0],
        missed_val_indices=[i for i in val_idx if groups[i].y_idx < 0],
        train_candidate_recall=100 * len(covered_train) / len(train_idx),
        best_val_acc=best_acc, best_epoch=best_epoch, history=history,
        training_config=dict(epochs=epochs, val_ratio=val_ratio, lr=lr,
                             weight_decay=weight_decay, patience=patience, lambda_aux=lambda_aux,
                             loss_alpha=loss_alpha, loss_beta=loss_beta, loss_gamma=loss_gamma,
                             loss_rank_power=loss_rank_power, batch_size=batch_size,
                             stratified=stratified),
    )
    return model, mean, std, metadata
