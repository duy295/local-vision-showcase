"""Independent cosine score, selection, provenance and leakage checks (CPU)."""

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
from Modul.Cosine import Ec_synthesizer_cosine as synth
from Modul.Cosine import test_cosine as prediction
from train import Ec_synthesizer as original

torch.set_num_threads(2)


class FakeScorer(synth.CosineECScorer):
    def __init__(self, feature_map):
        self.feature_map = feature_map
        self.backbone_pth = "test_backbone.pth"

    def extract_batch(self, paths):
        features = torch.stack([self.feature_map[path] for path in paths])
        return (features, features.clone(), features.clone())

    def extract_features(self, path):
        features = self.feature_map[path].unsqueeze(0)
        return (features, features.clone(), features.clone())


class CosineTests(unittest.TestCase):
    def test_manual_scores_opposite_orthogonal_identical_and_average(self):
        scorer = synth.CosineECScorer(ROOT / "weights/backbone_full.pth")
        query = torch.tensor([[1., 0.]])
        support = torch.tensor([[-1., 0.], [0., 1.], [1., 0.]])
        mean, total, scores = scorer.score_query_vs_support(query, query, query, support, support, support)
        torch.testing.assert_close(scores, torch.tensor([0., .5, 1.]), rtol=0, atol=0)
        self.assertEqual(mean, .5)
        self.assertEqual(total, 1.5)
        mixed = scorer.score_query_vs_support(query, query, query, query, -query, torch.tensor([[0., 1.]]))[2]
        self.assertEqual(mixed.item(), .5)

    def test_cosine_priority_excludes_self_and_ignores_old_rank(self):
        values = torch.tensor([[1., 0.], [.8, .6], [-1., 0.]])
        paths = ["a.jpg", "b.jpg", "c.jpg"]
        order, priorities = synth.rank_cosine_exemplars(paths, (values, values, values))
        self.assertEqual(order, [1, 0, 2])
        torch.testing.assert_close(torch.tensor(priorities), torch.tensor([.45, .5, .05]))
        classes = {"bird": {"class_name": "Bird", "entries": [
            {"path": path, "rank": rank} for rank, path in enumerate(paths, 1)]}}
        scorer = FakeScorer(dict(zip(paths, values)))
        cache, selected = prediction.select_cosine_support(classes, scorer, image_per_ec=1, num_segments=0)
        self.assertEqual(selected["bird"]["entries"][0]["path"], "b.jpg")
        self.assertEqual(selected["bird"]["entries"][0]["cosine_rank"], 1)
        torch.testing.assert_close(cache["bird"][0], values[1:2])

    def test_early_class_limits_preserve_numeric_order_directory_and_merged(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "valid.jpg").write_bytes(b"real path, excluded entry intentionally missing")
            valid = {"class_name": "001.Zebra", "Ec": ["valid.jpg"]}
            invalid = {"class_name": "101.Ant", "Ec": ["missing.jpg"]}
            (root / "001.Zebra_Ec.json").write_text(json.dumps(valid))
            (root / "101.Ant_Ec.json").write_text(json.dumps(invalid))
            selected = prediction.load_cosine_entries(root, class_limit=1)
            self.assertEqual(set(selected), {"zebra"})
            with self.assertRaises(FileNotFoundError):
                prediction.load_cosine_entries(root)
            merged = root / "merged.json"
            merged.write_text(json.dumps({"101.Ant": ["missing.jpg"], "001.Zebra": ["valid.jpg"]}))
            selected = prediction.load_cosine_entries(merged, class_limit=1)
            self.assertEqual(set(selected), {"zebra"})

    def test_prediction_labels_only_change_metrics_and_no_fuzzy_or_clip(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder) / name for name in ("a.jpg", "b.jpg", "query.jpg")]
            for index, path in enumerate(paths):
                path.write_bytes(f"distinct image {index}".encode())
            a, b, q = map(str, paths)
            classes = {"a": {"class_name": "A", "entries": [{"path": a}]},
                       "b": {"class_name": "B", "entries": [{"path": b}]}}
            scorer = FakeScorer({a: torch.tensor([1., 0.]), b: torch.tensor([-1., 0.]), q: torch.tensor([1., 0.])})
            with patch("Model.FuzzyModel.FuzzyModel.load", side_effect=AssertionError("No fuzzy loading")), \
                 patch.object(original.CLIPExtractor, "__init__", side_effect=AssertionError("No CLIP loading")):
                labeled = prediction.predict_samples([{"image_path": q, "true_class": "b"}], classes, scorer)
                unlabeled = prediction.predict_samples([{"image_path": q}], classes, scorer)
            self.assertEqual(labeled["results"][0]["top_k"], unlabeled["results"][0]["top_k"])
            self.assertEqual(labeled["results"][0]["pred_key"], "a")
            self.assertFalse(labeled["results"][0]["is_correct"])
            self.assertEqual(unlabeled["labeled_images"], 0)
            self.assertIsNone(unlabeled["accuracy"])
            self.assertEqual(set(unlabeled["selected_ec"]), {"a", "b"})

    def test_query_overlap_guard_covers_copied_and_unselected_candidates(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            selected = root / "selected.jpg"
            unselected = root / "unselected.jpg"
            copied = root / "query.jpg"
            selected.write_bytes(b"support1")
            unselected.write_bytes(b"support2")
            copied.write_bytes(unselected.read_bytes())
            classes = {"bird": {"class_name": "Bird", "entries": [
                {"path": str(selected)}, {"path": str(unselected)}]}}
            for path in (selected, unselected, copied):
                with self.assertRaisesRegex(ValueError, "overlaps"):
                    prediction.reject_support_queries([{"image_path": str(path)}], classes)

    def test_original_pipeline_stages_remain_shared_and_backbone_only_load(self):
        self.assertTrue(issubclass(synth.CosineECSynthesizer, original.ECSynthesizer))
        self.assertIs(synth.CosineECScorer.extract_features, original.ECScorer.extract_features)
        weights = ROOT / "weights/backbone_full.pth"
        if not weights.is_file():
            self.skipTest("Real backbone checkpoint unavailable")
        with patch("Model.FuzzyModel.FuzzyModel.load", side_effect=AssertionError("No fuzzy loading")), \
             patch("backbone.relation_net.BilinearRelationNet", side_effect=AssertionError("No relation loading")), \
             patch.object(original.CLIPExtractor, "__init__", side_effect=AssertionError("No CLIP loading")):
            scorer = synth.CosineECScorer(weights)
            scorer.load()
            self.assertTrue(scorer._loaded)
            self.assertIsNone(scorer.relation)
            self.assertIsNone(scorer.combiner)
            self.assertIsNone(scorer.feat_cache_dir)
            self.assertFalse(scorer.backbone.training)
            self.assertTrue(all(not p.requires_grad for p in scorer.backbone.parameters()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
