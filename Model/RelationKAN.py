"""Trainable relation-guided KAN over frozen, pooled image features."""

import math

import torch
from torch import nn
import torch.nn.functional as F

from train.kan_fusion_ranker import KANRanker


class RelationKAN(nn.Module):
    """Refine independently retrieved CLIP candidates with weighted exemplars.

    The usual inputs are pooled ResNet features with ten views per image
    (one global image and nine patches). Their shared visual projection is
    learned before the original global/patch/final aggregation.
    """

    def __init__(self, feature_dim=2048, projection_dim=64, relation_dim=64,
                 hidden_dim=64, grid_size=16, dropout=.1, ec_k=20, clip_k=50,
                 projection_dropout=0., attention_temperature=1., uniform_attention_mix=0.,
                 relation_logit_weight=0., clip_logit_weight=0.):
        super().__init__()
        if min(feature_dim, projection_dim, relation_dim, hidden_dim, ec_k, clip_k) < 1:
            raise ValueError("Model dimensions and retrieval limits must be positive")
        if not 0. <= projection_dropout < 1.:
            raise ValueError("projection_dropout must be in [0, 1)")
        if not math.isfinite(attention_temperature) or attention_temperature <= 0.:
            raise ValueError("attention_temperature must be finite and positive")
        if not 0. <= uniform_attention_mix <= 1.:
            raise ValueError("uniform_attention_mix must be in [0, 1]")
        if not math.isfinite(relation_logit_weight) or relation_logit_weight < 0.:
            raise ValueError("relation_logit_weight must be finite and nonnegative")
        if not math.isfinite(clip_logit_weight) or clip_logit_weight < 0.:
            raise ValueError("clip_logit_weight must be finite and nonnegative")
        self.feature_dim = feature_dim
        self.ec_k = ec_k
        self.clip_k = clip_k
        self.projection_dropout = projection_dropout
        self.attention_temperature = attention_temperature
        self.uniform_attention_mix = uniform_attention_mix
        self.relation_logit_weight = relation_logit_weight
        self.clip_logit_weight = clip_logit_weight
        self.visual_projection = nn.Linear(feature_dim, projection_dim)
        self.relation = nn.Sequential(
            nn.Linear(3, relation_dim), nn.SiLU(),
            nn.Linear(relation_dim, relation_dim), nn.SiLU(),
            nn.Linear(relation_dim, 1),
        )
        self.attention = nn.Sequential(
            nn.Linear(4, relation_dim), nn.SiLU(), nn.Linear(relation_dim, 1),
        )
        self.kan = KANRanker(in_dim=49, hidden_dim=hidden_dim,
                             grid_size=grid_size, dropout=dropout)

    def encode_features(self, features):
        """Encode pooled views as normalized final, global and patch streams."""
        if features.ndim != 3 or features.shape[-1] != self.feature_dim:
            raise ValueError("Expected pooled image features [N,views,feature_dim]")
        projected = self.visual_projection(features.to(dtype=self.visual_projection.weight.dtype))
        if projected.shape[1] == 10:
            global_features = projected[:, 0]
            patches = projected[:, 1:]
            patch_features = 2 * (patches.mean(dim=1) + patches.amax(dim=1))
            final_features = (global_features + patch_features) / 2
            projected = torch.stack((final_features, global_features, patch_features), dim=1)
        elif projected.shape[1] != 3:
            raise ValueError("Expected 10 raw views or 3 already aggregated streams")
        if self.projection_dropout and self.training:
            projected = F.dropout(projected, p=self.projection_dropout, training=True)
        return F.normalize(projected, dim=-1)

    def _fuzzy_membership(self, query_features, support_features, member_ids, member_mask,
                          projected_support):
        query = self.encode_features(query_features)
        support = (self.encode_features(support_features) if projected_support is None
                   else projected_support)
        similarities = torch.einsum("bsd,nsd->bns", query, support)
        relation_logits = self.relation(similarities).squeeze(-1)
        attention_logits = self.attention(
            torch.cat((similarities, relation_logits.unsqueeze(-1)), dim=-1)
        ).squeeze(-1)

        batch_indices = torch.arange(query.shape[0], device=query.device)[:, None, None]
        member_similarities = similarities[batch_indices, member_ids]
        membership = relation_logits[batch_indices, member_ids].sigmoid()
        membership = membership.masked_fill(~member_mask, 0.)
        attention = attention_logits[batch_indices, member_ids]
        if self.attention_temperature != 1.:
            attention = attention / self.attention_temperature
        attention = attention.masked_fill(~member_mask, -torch.inf)
        has_members = member_mask.any(dim=-1, keepdim=True)
        # Empty classes or classes containing only the query have zero EC evidence.
        attention = attention.masked_fill(~has_members, 0.)
        weights = attention.softmax(dim=-1).masked_fill(~member_mask, 0.)
        if self.uniform_attention_mix:
            uniform = member_mask.to(weights.dtype) / member_mask.sum(dim=-1, keepdim=True).clamp_min(1)
            weights = (1. - self.uniform_attention_mix) * weights + self.uniform_attention_mix * uniform
        fuzzy = (weights * membership).sum(dim=-1)

        mean_cosine = (weights.unsqueeze(-1) * member_similarities).sum(dim=-2)
        mean_membership = membership.sum(dim=-1) / member_mask.sum(dim=-1).clamp_min(1)
        max_membership = membership.amax(dim=-1)
        variance = (weights * (membership - fuzzy.unsqueeze(-1)).square()).sum(dim=-1)
        concentration = weights.square().sum(dim=-1)
        # Eight continuous features retain relation gradients even outside EC Top-K.
        extras = torch.cat((
            fuzzy.unsqueeze(-1), mean_cosine, mean_membership.unsqueeze(-1),
            max_membership.unsqueeze(-1), variance.unsqueeze(-1),
            concentration.unsqueeze(-1),
        ), dim=-1)
        return fuzzy, extras, weights, membership

    @staticmethod
    def _safe_ratio(numerator, denominator):
        safe_den = torch.where(denominator < 0, -denominator.abs().clamp_min(1e-4),
                               denominator.abs().clamp_min(1e-4))
        return (numerator / safe_den).clamp(-3.5, 3.5)

    def _source_features(self, clip_scores, clip_ranks, fuzzy, valid_candidates, has_members):
        """Build legacy-layout source features using differentiable source scores."""
        clip_mask = (clip_ranks > 0) & valid_candidates.unsqueeze(-1)
        # Rank EC only within the corresponding CLIP bank, with valid EC support.
        eligible = clip_mask & has_members.unsqueeze(-1)
        fuzzy_banks = fuzzy.unsqueeze(-1).expand_as(clip_scores)
        order = fuzzy_banks.masked_fill(~eligible, -torch.inf).argsort(
            dim=1, descending=True, stable=True
        )
        positions = torch.arange(1, order.shape[1] + 1, device=order.device)[None, :, None]
        ec_ranks = torch.zeros_like(order).scatter(1, order, positions.expand_as(order))
        ec_ranks = ec_ranks.masked_fill(~eligible | (ec_ranks > self.ec_k), 0)
        ec_mask = ec_ranks > 0
        ec_scores = fuzzy_banks.masked_fill(~ec_mask, 0.)

        scores = torch.cat((ec_scores, clip_scores.masked_fill(~clip_mask, 0.)), dim=-1)
        ranks = torch.cat((ec_ranks, clip_ranks.masked_fill(~clip_mask, 0)), dim=-1)
        present = ranks > 0
        reciprocal = ranks.clamp_min(1).reciprocal().to(scores.dtype)
        reciprocal = reciprocal.masked_fill(~present, 0.)
        limits = scores.new_tensor([self.ec_k, self.ec_k, self.clip_k, self.clip_k])
        relative_rank = ((ranks.to(scores.dtype) - 1) / limits).clamp(0., 1.)
        relative_rank = relative_rank.masked_fill(~present, 1.)

        votes = ranks == 1
        top1 = (scores * votes).sum(dim=1, keepdim=True)
        top2_present = ranks == 2
        top2 = (scores * top2_present).sum(dim=1, keepdim=True)
        margins = top1 - top2
        rank_groups = torch.stack((
            scores, reciprocal, relative_rank, present.to(scores.dtype),
            scores - top1, margins.expand_as(scores),
        ), dim=-1).flatten(start_dim=-2)

        count = present.sum(dim=-1, keepdim=True).clamp_min(1)
        mean = scores.sum(dim=-1, keepdim=True) / count
        variance = ((scores - mean).square() * present).sum(dim=-1, keepdim=True) / count
        std = torch.where(count > 1, (variance + 1e-8).sqrt(), 0.)
        relative_scores = self._safe_ratio(scores, top1)
        confidence = torch.where(top2_present.any(dim=1, keepdim=True),
                                 self._safe_ratio(top1, top2), 1.)
        best_rank = relative_rank.amin(dim=-1, keepdim=True)
        weighted_scores = (scores * reciprocal).sum(dim=-1, keepdim=True)
        summaries = torch.cat((
            votes.to(scores.dtype), votes.sum(dim=-1, keepdim=True).to(scores.dtype),
            mean, std, relative_scores, confidence.expand_as(scores), best_rank, weighted_scores,
        ), dim=-1)
        return torch.cat((rank_groups, summaries), dim=-1), ec_scores, ec_ranks, ec_mask

    def forward(self, query_features, support_features, candidate_ids, clip_scores,
                clip_ranks, class_members, query_support_ids, *, projected_support=None,
                exemplar_keep_mask=None):
        if candidate_ids.ndim != 2 or query_support_ids.shape != candidate_ids.shape[:1]:
            raise ValueError("Expected candidate IDs [B,K] and self support IDs [B]")
        if clip_scores.shape != (*candidate_ids.shape, 2) or clip_ranks.shape != clip_scores.shape:
            raise ValueError("Expected CLIP scores and ranks with shape [B,K,2]")
        if len(query_features) != len(candidate_ids) or not len(support_features):
            raise ValueError("Feature batches must align with queries and include support")
        if class_members.ndim != 2 or min(class_members.shape) < 1:
            raise ValueError("Expected nonempty class members [C,E]")
        if projected_support is not None:
            if self.training:
                raise ValueError("Projected support may only be reused during evaluation")
            expected_shape = (len(support_features), 3, self.visual_projection.out_features)
            if projected_support.shape != expected_shape:
                raise ValueError("Projected support does not match the support feature bank")

        valid = candidate_ids >= 0
        if not valid.any(dim=1).all():
            raise ValueError("Every query requires at least one independently retrieved candidate")
        member_ids = class_members[candidate_ids.clamp_min(0)]
        member_mask = ((member_ids >= 0) & valid.unsqueeze(-1)
                       & (member_ids != query_support_ids[:, None, None]))
        if exemplar_keep_mask is not None:
            if exemplar_keep_mask.shape != member_mask.shape or exemplar_keep_mask.dtype != torch.bool:
                raise ValueError("Expected boolean exemplar_keep_mask [B,K,E]")
            kept = member_mask & exemplar_keep_mask.to(device=member_mask.device)
            # Exemplar dropout should not accidentally remove all eligible evidence.
            # Empty and self-only classes remain empty even when fallback is needed.
            needs_fallback = member_mask.any(dim=-1, keepdim=True) & ~kept.any(dim=-1, keepdim=True)
            first_eligible = member_mask & (member_mask.cumsum(dim=-1) == 1)
            member_mask = kept | (needs_fallback & first_eligible)
        fuzzy, extras, weights, membership = self._fuzzy_membership(
            query_features, support_features, member_ids.clamp_min(0), member_mask,
            projected_support,
        )
        features, ec_scores, ec_ranks, ec_mask = self._source_features(
            clip_scores, clip_ranks, fuzzy, valid, member_mask.any(dim=-1),
        )
        features = torch.cat((features, extras), dim=-1)
        features = features.masked_fill(~valid.unsqueeze(-1), 0.)
        logits = self.kan(features.flatten(0, 1)).reshape(candidate_ids.shape)
        logits = logits.masked_fill(~valid, -torch.inf)
        class_fuzzy_logits = torch.logit(fuzzy.float().clamp(1e-6, 1. - 1e-6))
        class_fuzzy_logits = class_fuzzy_logits.masked_fill(~valid, -torch.inf)
        # Standardize the strongest available CLIP similarity over each query's
        # candidate set so the semantic prior has a comparable logit scale.
        clip_available = valid & (clip_ranks > 0).any(dim=-1)
        clip_best = clip_scores.masked_fill(clip_ranks <= 0, -torch.inf).amax(dim=-1)
        clip_best = clip_best.masked_fill(~clip_available, 0.)
        count = clip_available.sum(dim=1, keepdim=True).clamp_min(1)
        clip_mean = clip_best.sum(dim=1, keepdim=True) / count
        clip_delta = (clip_best - clip_mean).masked_fill(~clip_available, 0.)
        clip_scale = (clip_delta.square().sum(dim=1, keepdim=True) / count + 1e-6).sqrt()
        clip_prior_logits = (clip_delta / clip_scale).masked_fill(~valid, 0.)
        if self.relation_logit_weight:
            logits = logits + self.relation_logit_weight * class_fuzzy_logits
        if self.clip_logit_weight:
            logits = logits + self.clip_logit_weight * clip_prior_logits
        return dict(
            logits=logits, probabilities=logits.softmax(dim=1),
            class_membership=fuzzy, class_fuzzy_logits=class_fuzzy_logits,
            clip_prior_logits=clip_prior_logits,
            exemplar_membership=membership, exemplar_weights=weights, member_mask=member_mask,
            ec_scores=ec_scores, ec_ranks=ec_ranks, ec_mask=ec_mask,
        )
