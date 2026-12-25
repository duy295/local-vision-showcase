import unittest

import torch
import torch.nn.functional as F

from Model.RelationKAN import RelationKAN


class RobustRelationKANTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(71)
        self.config = dict(feature_dim=16, projection_dim=8, relation_dim=16,
                           hidden_dim=32, dropout=0., ec_k=2, clip_k=3)
        self.query = torch.randn(2, 10, 16)
        self.support = torch.randn(5, 10, 16)
        self.candidates = torch.tensor([[0, 1, 2], [1, 2, -1]])
        self.scores = torch.tensor([[[.6, .5], [.5, .6], [.4, .4]],
                                    [[.6, .5], [.4, .6], [0., 0.]]])
        self.ranks = torch.tensor([[[1, 2], [2, 1], [3, 3]],
                                   [[1, 2], [2, 1], [0, 0]]])
        self.members = torch.tensor([[0, 1, -1], [0, 2, 3], [4, -1, -1]])
        self.self_ids = torch.tensor([0, 4])

    def forward(self, model, **kwargs):
        return model(self.query, self.support, self.candidates, self.scores,
                     self.ranks, self.members, self.self_ids, **kwargs)

    def test_defaults_and_projection_dropout_compatibility(self):
        original = RelationKAN(**self.config).eval()
        explicit = RelationKAN(**self.config, projection_dropout=0., attention_temperature=1.,
                               uniform_attention_mix=0.).eval()
        stochastic = RelationKAN(**self.config, projection_dropout=.25).eval()
        # Robustness controls add no parameters or buffers to legacy checkpoints.
        explicit.load_state_dict(original.state_dict(), strict=True)
        stochastic.load_state_dict(original.state_dict(), strict=True)
        self.assertEqual(set(original.state_dict()), set(stochastic.state_dict()))
        with torch.no_grad():
            expected = self.forward(original)
            for key, value in expected.items():
                torch.testing.assert_close(value, self.forward(explicit)[key], rtol=0., atol=0.)
                torch.testing.assert_close(value, self.forward(stochastic)[key], rtol=0., atol=0.)
            stochastic.train()
            projected = stochastic.encode_features(self.query)
            self.assertFalse(torch.equal(projected, original.encode_features(self.query)))

    def test_dropout_fallback_never_restores_self_or_padding(self):
        model = RelationKAN(**self.config, attention_temperature=1.4,
                            uniform_attention_mix=.2).eval()
        keep = torch.zeros(2, 3, 3, dtype=torch.bool)
        keep[0, 0, 0] = True  # Matching query image must remain excluded.
        keep[0, 1, 0] = True  # Same query can be stored under multiple classes.
        keep[0, 1, 2] = True  # One valid member remains, so fallback is unnecessary.
        keep[1, 1, 0] = True  # Self-only class must remain empty.
        with torch.no_grad():
            result = self.forward(model, exemplar_keep_mask=keep)
        expected = torch.tensor([[[False, True, False], [False, False, True], [True, False, False]],
                                 [[True, False, False], [False, False, False], [False, False, False]]])
        torch.testing.assert_close(result["member_mask"], expected)
        self.assertTrue((result["exemplar_weights"][~expected] == 0).all())
        torch.testing.assert_close(result["exemplar_weights"].sum(-1), expected.any(-1).float())
        torch.testing.assert_close(result["probabilities"].sum(-1), torch.ones(2))

    def test_temperature_uniform_mix_and_ce_gradients(self):
        plain = RelationKAN(**self.config).eval()
        robust = RelationKAN(**self.config, projection_dropout=.1, attention_temperature=1.5,
                            uniform_attention_mix=.2).eval()
        robust.load_state_dict(plain.state_dict(), strict=True)
        with torch.no_grad():
            baseline = self.forward(plain)
            result = self.forward(robust)
            mask = baseline["member_mask"]
            tempered = baseline["exemplar_weights"].pow(1. / 1.5)
            tempered = tempered / tempered.sum(-1, keepdim=True).clamp_min(1e-8)
            uniform = mask.float() / mask.sum(-1, keepdim=True).clamp_min(1)
            torch.testing.assert_close(result["exemplar_weights"], .8 * tempered + .2 * uniform)
            torch.testing.assert_close(result["exemplar_weights"].sum(-1), mask.any(-1).float())
        robust.train()
        keep = torch.ones(2, 3, 3, dtype=torch.bool)
        keep[1, 0, 0] = False
        robust.zero_grad(set_to_none=True)
        loss = F.cross_entropy(self.forward(robust, exemplar_keep_mask=keep)["logits"], torch.tensor([0, 0]))
        loss.backward()
        for name in ("visual_projection", "relation", "attention", "kan"):
            gradients = [p.grad for p in getattr(robust, name).parameters() if p.grad is not None]
            self.assertTrue(gradients and all(torch.isfinite(g).all() for g in gradients), name)
            self.assertGreater(sum(float(g.abs().sum()) for g in gradients), 0., name)

    def test_rejects_invalid_controls(self):
        for control in (dict(projection_dropout=1.), dict(attention_temperature=float("inf")),
                        dict(attention_temperature=0.), dict(uniform_attention_mix=-.1)):
            with self.subTest(control=control), self.assertRaises(ValueError):
                RelationKAN(**self.config, **control)
        model = RelationKAN(**self.config)
        with self.assertRaises(ValueError):
            self.forward(model, exemplar_keep_mask=torch.ones(2, 3))
        with self.assertRaises(ValueError):
            self.forward(model, exemplar_keep_mask=torch.ones(2, 3, 3))


if __name__ == "__main__":
    unittest.main()
