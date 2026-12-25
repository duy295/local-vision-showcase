import unittest

import torch
import torch.nn.functional as F

from Model.RelationKAN import RelationKAN


class RelationKANTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)
        self.model = RelationKAN(feature_dim=16, projection_dim=8, relation_dim=16,
                                 hidden_dim=32, dropout=0.0, ec_k=2, clip_k=3)
        self.query = torch.randn(2, 10, 16)
        self.support = torch.randn(5, 10, 16)
        self.candidates = torch.tensor([[0, 1, 2], [1, 2, -1]])
        self.scores = torch.tensor([[[.6, .5], [.5, .6], [.4, .4]],
                                    [[.6, .5], [.4, .6], [0., 0.]]])
        self.ranks = torch.tensor([[[1, 2], [2, 1], [3, 3]],
                                   [[1, 2], [2, 1], [0, 0]]])
        self.members = torch.tensor([[0, 1, -1], [0, 2, 3], [4, -1, -1]])
        self.self_ids = torch.tensor([0, -1])

    def forward(self, **kwargs):
        return self.model(self.query, self.support, self.candidates, self.scores,
                          self.ranks, self.members, self.self_ids, **kwargs)

    def test_kan_cross_entropy_updates_relation_and_attention(self):
        self.model.train()
        before = {name: parameter.detach().clone() for name, parameter in self.model.named_parameters()}
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-3)
        output = self.forward()
        loss = F.cross_entropy(output["logits"], torch.tensor([0, 1]))
        loss.backward()
        for name in ("visual_projection", "relation", "attention", "kan"):
            gradients = [p.grad for p in getattr(self.model, name).parameters() if p.grad is not None]
            self.assertTrue(gradients)
            self.assertGreater(sum(float(g.abs().sum()) for g in gradients), 0.0, name)
        optimizer.step()
        for name in ("visual_projection", "relation", "attention", "kan"):
            self.assertTrue(any(not torch.equal(p, before[key]) for key, p in self.model.named_parameters()
                                if key.startswith(name + ".")), name)

    def test_exemplar_self_mask_and_candidate_probabilities(self):
        self.model.eval()
        with torch.no_grad():
            output = self.forward()
            self.assertFalse(bool(output["member_mask"][0, 0, 0]))
            self.assertFalse(bool(output["member_mask"][0, 1, 0]))
            self.assertEqual(float(output["exemplar_weights"][0, 0, 0]), 0.0)
            self.assertEqual(float(output["exemplar_weights"][0, 1, 0]), 0.0)
            self.assertEqual(float(output["probabilities"][1, 2]), 0.0)
            torch.testing.assert_close(output["probabilities"].sum(1), torch.ones(2))
            projected = self.model.encode_features(self.support)
            cached = self.forward(projected_support=projected)
            torch.testing.assert_close(output["logits"], cached["logits"])

    def test_relation_logit_fusion_preserves_candidate_mask(self):
        self.model.eval()
        with torch.no_grad():
            base = self.forward()
            self.model.relation_logit_weight = .5
            self.model.clip_logit_weight = .25
            fused = self.forward()
            valid = self.candidates >= 0
            torch.testing.assert_close(fused["logits"][valid],
                                       base["logits"][valid] + .5 * base["class_fuzzy_logits"][valid]
                                       + .25 * base["clip_prior_logits"][valid])
            self.assertEqual(float(fused["probabilities"][1, 2]), 0.0)
            torch.testing.assert_close(fused["probabilities"].sum(1), torch.ones(2))


if __name__ == "__main__":
    unittest.main()
