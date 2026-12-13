"""One score domain for learned and non-learned pair comparison.

Cosine is mapped from [-1, 1] to [0, 1] and averaged across the three
backbone streams. Learned mode preserves the original relation/combiner path.
"""
import torch
from torch.nn import functional as F


def score_triplet(q_feat, q_global, q_patch, s_feat, s_global, s_patch,
                  scorer_type="learned_pairwise", relation=None, combiner=None):
    inputs = ((q_feat, s_feat), (q_global, s_global), (q_patch, s_patch))
    if scorer_type == "learned_pairwise":
        if relation is None:
            raise ValueError("Learned scorer requires relation checkpoint")
        scores = [relation(q, s) for q, s in inputs]
        return (combiner(*scores) if combiner is not None
                else torch.clamp(sum(scores) / 3.0, 0, 1))
    if scorer_type == "cosine":
        scores = [(F.cosine_similarity(q, s, dim=1) + 1.0) / 2.0 for q, s in inputs]
        return sum(scores) / 3.0
    if scorer_type == "squared_euclidean":
        scores = [torch.exp(-torch.sum((F.normalize(q, dim=1) -
                                        F.normalize(s, dim=1)) ** 2, dim=1))
                  for q, s in inputs]
        return sum(scores) / 3.0
    raise ValueError(f"Unsupported scorer: {scorer_type}")
