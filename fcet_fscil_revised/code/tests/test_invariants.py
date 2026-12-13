import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from backbone.loss import StructureAwareClipLoss
from backbone.scorer_adapter import score_triplet
from fcet_runner import BUNDLE, make_prediction, metrics
from train.Ec_generate import select_random_paths
from train.kan_fusion_ranker import _build_group_sample


class InvariantTests(unittest.TestCase):
    def test_candidate_does_not_use_truth(self):
        item = {"image_path": "query_1.jpg", "true_class_raw": "902.Novel",
                "final_topk": {"top_k": [
                    {"class_raw": "101.Base", "mean_score": 0.8, "rank": 1},
                    {"class_raw": "207.Other", "mean_score": 0.6, "rank": 2}]}}
        strict = _build_group_sample(item, 2)
        legacy = _build_group_sample(item, 2, force_include_true=True)
        self.assertEqual(strict.y_idx, -1)
        self.assertNotIn("novel", strict.candidate_keys)
        self.assertIn("novel", legacy.candidate_keys)
        output = make_prediction(item, strict, "none", None, None, None)
        self.assertEqual(output["predicted_class_id"], "base")
        self.assertFalse(output["true_class_in_candidates"])

    def test_none_uses_raw_ec_argmax(self):
        item = {"image_path": "query_2.jpg", "true_class_raw": "305.Novel",
                "final_topk": {"top_k": [
                    {"class_raw": "207.Other", "mean_score": 0.3, "rank": 2},
                    {"class_raw": "305.Novel", "mean_score": 0.9, "rank": 1}]}}
        group = _build_group_sample(item, 2)
        self.assertEqual(make_prediction(item, group, "none", None, None, None)
                         ["predicted_class_id"], "novel")

    def test_metrics_counts_and_na(self):
        rows = [{"session_id": 0, "true_class_id": "base", "correct": True,
                 "true_class_in_candidates": True, "candidate_count": 2},
                {"session_id": 0, "true_class_id": "base", "correct": False,
                 "true_class_in_candidates": False, "candidate_count": 2},
                {"session_id": 1, "true_class_id": "base", "correct": False,
                 "true_class_in_candidates": True, "candidate_count": 2},
                {"session_id": 1, "true_class_id": "novel", "correct": True,
                 "true_class_in_candidates": True, "candidate_count": 2}]
        sessions, matrix, summary = metrics(rows, {"base": 0, "novel": 1})
        self.assertIsNone(sessions[0]["accuracy_novel_pct"])
        self.assertEqual(sessions[0]["accuracy_all_pct"], 50)
        self.assertEqual(sessions[1]["accuracy_base_pct"], 0)
        self.assertEqual(sessions[1]["accuracy_novel_pct"], 100)
        self.assertEqual(summary["PD_pp"], 0)
        self.assertEqual(summary["base_decline_pp"], 50)
        self.assertEqual(len(matrix), 3)

    def test_cosine_scorer_needs_no_learned_weights(self):
        q = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
        s = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
        cosine = score_triplet(q, q, q, s, s, s, "cosine")
        euclidean = score_triplet(q, q, q, s, s, s, "squared_euclidean")
        self.assertTrue(torch.allclose(cosine, torch.tensor([1.0, 0.0])))
        self.assertTrue(torch.isfinite(euclidean).all())
        self.assertTrue(((euclidean >= 0) & (euclidean <= 1)).all())

    def test_random_selection_cap_and_seed(self):
        paths = [f"allowed_{i}.jpg" for i in range(10)]
        first = select_random_paths(paths, 3, 42, 203)
        self.assertEqual(first, select_random_paths(paths, 3, 42, 203))
        self.assertEqual(len(first), 3)
        self.assertEqual(len(set(first)), 3)
        self.assertTrue(set(first).issubset(paths))

    def test_loss_original_and_toggles(self):
        source = BUNDLE.parent / "backbone" / "loss.py"
        spec = importlib.util.spec_from_file_location("original_loss", source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "cifar100"
            root.mkdir()
            (root / "a_final.json").write_text(json.dumps([1] + [0] * 511), encoding="utf-8")
            (root / "b_final.json").write_text(json.dumps([0, 1] + [0] * 510), encoding="utf-8")
            kw = {"output_json_path": tmp, "dataset_name": "cifar100",
                  "label_to_classname": ["a", "b"]}
            old = module.StructureAwareClipLoss(**kw)
            new = StructureAwareClipLoss(**kw)
            score = torch.tensor([0.8, 0.2], requires_grad=True)
            f1 = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
            f2 = torch.tensor([[0.9, 0.1], [0.0, 1.0]])
            rank = torch.tensor([1.0, 2.0])
            labels1 = torch.tensor([0, 0])
            labels2 = torch.tensor([0, 1])
            inputs = (score, f1, f2, rank, rank, labels1, labels2)
            self.assertTrue(torch.allclose(old(*inputs), new(*inputs), atol=1e-7))
            hard = StructureAwareClipLoss(**kw, target_mode="hard", use_margin=False)
            hard_loss = hard(*inputs)
            self.assertEqual(hard.last_terms["same_margin"], 0)
            self.assertEqual(hard.last_terms["diff_margin"], 0)
            self.assertTrue(torch.isfinite(hard_loss))
            hard_loss.backward()
            self.assertTrue(torch.isfinite(score.grad).all())


if __name__ == "__main__":
    unittest.main()
