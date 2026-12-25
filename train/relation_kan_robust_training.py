"""Validation-selected, corruption-aware fine-tuning for RelationKAN."""

import math
import random
from collections import Counter

import torch
import torch.nn.functional as F


EVALUATION_SCENARIOS = {
    "clean": (0.0, 0.0),
    "ec_drop30": (0.30, 0.0),
    "feature_noise10": (0.0, 0.10),
    "combined": (0.50, 0.10),
}

DEFAULT_CONFIG = {
    "epochs": 8,
    "patience": 3,
    "lr": 2e-4,
    "weight_decay": 1e-3,
    "train_batch_size": 32,
    "eval_batch_size": 64,
    "exemplar_dropout": 0.20,
    "feature_noise": 0.05,
    "relation_weight": 0.20,
    "consistency_weight": 0.0,
    "label_smoothing": 0.05,
    "balance_power": 0.5,
    "ema_decay": 0.0,
    "seed": 42,
    "evaluation_seed": 20261219,
    "min_clean_accuracy": None,
    "min_robust_mean": None,
}


def _generator(device, seed):
    return torch.Generator(device=device).manual_seed(seed)


def _forward(model, batches, indices, *, drop_rate=0.0, noise_rate=0.0,
             mask_rng=None, noise_rng=None, projected_support=None):
    """Perturb EC membership and query features without consulting the label."""
    idx = torch.as_tensor(indices, dtype=torch.long, device=batches.features.device)
    query = batches.features[idx]
    candidates = batches.candidate_ids[idx]
    if noise_rate:
        rms = query.square().mean(dim=(1, 2), keepdim=True).sqrt()
        noise = torch.randn(query.shape, dtype=query.dtype, device=query.device, generator=noise_rng)
        query = query + noise_rate * rms * noise
    keep = None
    if drop_rate:
        support_keep = torch.rand((len(idx), len(batches.bank.features)), device=query.device,
                                  generator=mask_rng) >= drop_rate
        member_ids = batches.bank.members[candidates.clamp_min(0)].clamp_min(0)
        keep = support_keep[torch.arange(len(idx), device=query.device)[:, None, None], member_ids]
    return model(query, batches.bank.features, candidates, batches.clip_scores[idx],
                 batches.clip_ranks[idx], batches.bank.members, batches.support_ids[idx],
                 projected_support=projected_support, exemplar_keep_mask=keep)


@torch.no_grad()
def evaluate_robust(model, batches, indices, batch_size, seed=20261219):
    """Return clean and predefined corrupted accuracy on the same query set.

    Each query with no matching candidate remains in the denominator. Separate
    fixed RNG streams ensure masks and feature noise repeat across models when
    evaluated on the same ordered indices and batch size.
    """
    indices = list(indices)
    if not indices or batch_size <= 0:
        raise ValueError("Robust evaluation requires queries and a positive batch size")
    model.eval()
    device = batches.features.device
    projected_support = model.encode_features(batches.bank.features)
    metrics = {}
    for scenario, (drop_rate, noise_rate) in EVALUATION_SCENARIOS.items():
        mask_rng = _generator(device, seed)
        noise_rng = _generator(device, seed + 1)
        correct = covered_count = 0
        nll = 0.0
        for start in range(0, len(indices), batch_size):
            rows = indices[start:start + batch_size]
            output = _forward(model, batches, rows, drop_rate=drop_rate, noise_rate=noise_rate,
                              mask_rng=mask_rng, noise_rng=noise_rng,
                              projected_support=projected_support)
            logits = output["logits"]
            valid = batches.candidate_ids[rows] >= 0
            if not torch.isfinite(logits[valid]).all():
                raise RuntimeError(f"Nonfinite logits during {scenario} evaluation")
            log_prob = F.log_softmax(logits.masked_fill(~valid, -torch.inf), dim=1)
            predictions = log_prob.argmax(dim=1)
            targets = batches.targets[rows]
            covered = targets >= 0
            correct += int((predictions == targets).sum())
            covered_count += int(covered.sum())
            if covered.any():
                nll -= float(log_prob[covered, targets[covered]].sum())
        metrics[scenario] = 100.0 * correct / len(indices)
        metrics[f"{scenario}_conditional_nll"] = nll / covered_count if covered_count else None
    metrics["robust_mean"] = sum(metrics[name] for name in EVALUATION_SCENARIOS if name != "clean") / 3
    metrics["selection_score"] = (metrics["clean"] + metrics["robust_mean"]) / 2
    metrics["candidate_recall"] = 100.0 * int((batches.targets[indices] >= 0).sum()) / len(indices)
    return metrics


def _weighted_ce(logits, targets, valid, weights, smoothing=0.0):
    log_prob = F.log_softmax(logits.masked_fill(~valid, -torch.inf), dim=1)
    hard = -log_prob.gather(1, targets[:, None]).squeeze(1)
    smooth = -log_prob.masked_fill(~valid, 0).sum(dim=1) / valid.sum(dim=1)
    losses = (1 - smoothing) * hard + smoothing * smooth
    return (losses * weights).sum() / weights.sum()


def _relation_ce(output, targets, valid, weights):
    relation_valid = valid & output["member_mask"].any(dim=-1)
    covered = relation_valid.gather(1, targets[:, None]).squeeze(1)
    if not covered.any():
        return output["class_membership"].new_zeros(())
    fuzzy_logits = torch.logit(output["class_membership"].clamp(1e-5, 1 - 1e-5))
    return _weighted_ce(fuzzy_logits[covered], targets[covered], relation_valid[covered], weights[covered])


def _consistency_ce(clean_logits, augmented_logits, valid, weights):
    teacher = F.log_softmax(clean_logits.detach().masked_fill(~valid, -torch.inf), dim=1)
    student = F.log_softmax(augmented_logits.masked_fill(~valid, -torch.inf), dim=1)
    # Neither padded positions nor their undefined log ratios contribute to KL.
    teacher_prob = teacher.exp().masked_fill(~valid, 0)
    difference = teacher.masked_fill(~valid, 0) - student.masked_fill(~valid, 0)
    losses = (teacher_prob * difference).sum(dim=1)
    return (losses * weights).sum() / weights.sum()


def _class_weights(batches, train_ids, power):
    """Compute inverse-frequency weights using training labels only."""
    frequencies = Counter(batches.samples[i]["true_class"] for i in train_ids)
    weights = torch.ones(len(batches.samples), dtype=batches.features.dtype, device=batches.features.device)
    values = torch.tensor([frequencies[batches.samples[i]["true_class"]] ** -power for i in train_ids],
                          dtype=weights.dtype, device=weights.device)
    weights[train_ids] = values / values.mean()
    return weights


def _cpu_state(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


@torch.no_grad()
def _update_ema(shadow, model, decay):
    for key, value in model.state_dict().items():
        if value.is_floating_point():
            shadow[key].lerp_(value, 1 - decay)
        else:
            shadow[key].copy_(value)


def _validated_config(config):
    unknown = set(config) - set(DEFAULT_CONFIG)
    if unknown:
        raise ValueError(f"Unknown fine-tuning configuration keys: {sorted(unknown)}")
    settings = {**DEFAULT_CONFIG, **config}
    for key in ("epochs", "patience", "train_batch_size", "eval_batch_size"):
        if not isinstance(settings[key], int) or settings[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("exemplar_dropout", "label_smoothing", "ema_decay"):
        if not 0 <= settings[key] < 1:
            raise ValueError(f"{key} must be in [0, 1)")
    for key in ("weight_decay", "feature_noise", "relation_weight", "consistency_weight", "balance_power"):
        if not math.isfinite(settings[key]) or settings[key] < 0:
            raise ValueError(f"{key} must be nonnegative and finite")
    if not math.isfinite(settings["lr"]) or settings["lr"] <= 0:
        raise ValueError("lr must be positive and finite")
    for key in ("min_clean_accuracy", "min_robust_mean"):
        value = settings[key]
        if value is not None and not 0 <= value <= 100:
            raise ValueError(f"{key} must be a percentage or None")
    return settings


def _selection_key(metrics):
    return metrics["selection_score"], metrics["clean"]


def _meets_constraints(metrics, settings):
    return ((settings["min_clean_accuracy"] is None or metrics["clean"] >= settings["min_clean_accuracy"])
            and (settings["min_robust_mean"] is None or metrics["robust_mean"] >= settings["min_robust_mean"]))


def finetune(model, batches, train_ids, val_ids, config, device=None):
    """Fine-tune on the given training split and select a checkpoint by validation only."""
    settings = _validated_config(config)
    train_ids, val_ids = list(train_ids), list(val_ids)
    n = len(batches.samples)
    if (not train_ids or not val_ids or set(train_ids) & set(val_ids)
            or len(set(train_ids)) != len(train_ids) or len(set(val_ids)) != len(val_ids)
            or any(i < 0 or i >= n for i in train_ids + val_ids)):
        raise ValueError("Training and validation are required to be disjoint sets of valid query indices")
    requested = torch.device(device or batches.features.device)
    device = batches.features.device
    if requested.type != device.type or (requested.index is not None and requested.index != device.index):
        raise ValueError("Model/device must match the query feature device")
    model.to(device)
    randomizer = random.Random(settings["seed"])
    torch.manual_seed(settings["seed"])
    eligible = [i for i in train_ids if int(batches.targets[i]) >= 0]
    if not eligible:
        raise ValueError("No covered training targets")
    weights = _class_weights(batches, train_ids, settings["balance_power"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=settings["epochs"],
                                                          eta_min=settings["lr"] * .1)
    ema = ({key: value.detach().clone() for key, value in model.state_dict().items()}
           if settings["ema_decay"] else None)
    mask_rng = _generator(device, settings["seed"] + 1)
    noise_rng = _generator(device, settings["seed"] + 2)
    initial = evaluate_robust(model, batches, val_ids, settings["eval_batch_size"], settings["evaluation_seed"])
    unconstrained = (initial, _cpu_state(model), 0)
    constrained = unconstrained if _meets_constraints(initial, settings) else None
    stale = 0
    history = [{"epoch": 0, "validation": initial}]
    print(f"Epoch 000 | clean={initial['clean']:.2f}% robust={initial['robust_mean']:.2f}% "
          f"selection={initial['selection_score']:.2f}%", flush=True)
    for epoch in range(1, settings["epochs"] + 1):
        model.train()
        shuffled = eligible.copy()
        randomizer.shuffle(shuffled)
        totals = {key: 0.0 for key in ("train_loss", "train_kan_ce", "train_relation_ce", "train_consistency")}
        correct = 0
        for start in range(0, len(shuffled), settings["train_batch_size"]):
            rows = shuffled[start:start + settings["train_batch_size"]]
            targets, valid = batches.targets[rows], batches.candidate_ids[rows] >= 0
            batch_weights = weights[rows]
            optimizer.zero_grad(set_to_none=True)
            clean_logits = None
            if settings["consistency_weight"]:
                model.eval()
                with torch.no_grad():
                    clean_logits = _forward(model, batches, rows)["logits"]
                model.train()
            augmented = _forward(model, batches, rows, drop_rate=settings["exemplar_dropout"],
                                 noise_rate=settings["feature_noise"], mask_rng=mask_rng, noise_rng=noise_rng)
            kan_ce = _weighted_ce(augmented["logits"], targets, valid, batch_weights, settings["label_smoothing"])
            relation_ce = _relation_ce(augmented, targets, valid, batch_weights)
            consistency = (kan_ce.new_zeros(()) if clean_logits is None else
                           _consistency_ce(clean_logits, augmented["logits"], valid, batch_weights))
            loss = kan_ce + settings["relation_weight"] * relation_ce + settings["consistency_weight"] * consistency
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite robust fine-tuning loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            if ema is not None:
                _update_ema(ema, model, settings["ema_decay"])
            for key, value in zip(totals, (loss, kan_ce, relation_ce, consistency)):
                totals[key] += float(value.detach()) * len(rows)
            correct += int((augmented["logits"].argmax(dim=1) == targets).sum())
        scheduler.step()
        if ema is not None:
            live_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            model.load_state_dict(ema)
        validation = evaluate_robust(model, batches, val_ids, settings["eval_batch_size"], settings["evaluation_seed"])
        record = {"epoch": epoch, **{key: total / len(eligible) for key, total in totals.items()},
                  "train_accuracy": 100.0 * correct / len(train_ids), "validation": validation}
        history.append(record)
        print(f"Epoch {epoch:03d} | loss={record['train_loss']:.4f} clean={validation['clean']:.2f}% "
              f"robust={validation['robust_mean']:.2f}% selection={validation['selection_score']:.2f}%", flush=True)
        key = _selection_key(validation)
        improves_unconstrained = key > _selection_key(unconstrained[0])
        improves_constrained = (_meets_constraints(validation, settings)
                                and (constrained is None or key > _selection_key(constrained[0])))
        improves_selection = improves_constrained if constrained is not None else (improves_unconstrained or improves_constrained)
        if improves_unconstrained or improves_constrained:
            selected = (validation, _cpu_state(model), epoch)
            if improves_unconstrained:
                unconstrained = selected
            if improves_constrained:
                constrained = selected
        if improves_selection:
            stale = 0
        else:
            stale += 1
        if ema is not None:
            model.load_state_dict(live_state)
        if stale >= settings["patience"]:
            break
    best_metrics, best_state, best_epoch = constrained if constrained is not None else unconstrained
    model.load_state_dict(best_state)
    model.eval()
    report = {"config": settings, "history": history, "best_epoch": best_epoch,
              "best_validation": best_metrics, "train_count": len(train_ids), "validation_count": len(val_ids),
              "covered_train_count": len(eligible), "train_indices": train_ids, "val_indices": val_ids,
              "constraints": {key: settings[key] for key in ("min_clean_accuracy", "min_robust_mean")},
              "constraints_satisfied": constrained is not None,
              "unconstrained_best_epoch": unconstrained[2], "unconstrained_best_validation": unconstrained[0]}
    return best_state, report
