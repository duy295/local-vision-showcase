"""CPU numerical, leakage and API checks for the images-to-KAN entry point."""

import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch
from Model import kan_model as api
from train import kan_fusion_ranker as legacy

torch.set_num_threads(2)


def signal(index=0):
    order = ["001.Class_a", "002.Class_b", "003.Class_c"]
    if index % 2:
        order = order[::-1]
    section = {
        "top_k": [{"rank": i + 1, "class_raw": cls, "mean_score": .9 - .15 * i + index * .001}
                  for i, cls in enumerate(order)],
        "clip_topk": [{"rank": i + 1, "class_name": cls, "similarity": .8 - .2 * i + index * .001}
                      for i, cls in enumerate(order[::-1])],
    }
    return {"image_path": f"query_{index}.jpg", "final_topk": section, "global_topk": copy.deepcopy(section)}


def groups(count=10):
    return [api.build_group_sample(signal(i), 3, label="001.Class_a") for i in range(count)]


class KANModelTests(unittest.TestCase):
    def test_model_class_is_original_kan(self):
        self.assertIs(api.KANRanker, legacy.KANRanker)

    def test_labels_never_change_candidates_features_or_probabilities(self):
        item = signal()
        variants = []
        for label in (None, "Class_a", "Class_b", "not_in_any_signal"):
            incoming = {**item, "true_class": label, "true_class_raw": "ignored_incoming_truth"}
            variants.append(api.build_group_sample(incoming, 2, label=label))
        first = variants[0]
        self.assertEqual(first.X.shape, (2, 41))
        model = api.KANRanker(41, hidden_dim=8, grid_size=4, dropout=0., use_feature_encoder=False).eval()
        reference = api.predict_group(model, first, np.zeros((1, 41)), np.ones((1, 41)))
        for group in variants:
            self.assertEqual(group.candidate_keys, first.candidate_keys)
            np.testing.assert_array_equal(group.X, first.X)
            result = api.predict_group(model, group, np.zeros((1, 41)), np.ones((1, 41)))
            self.assertEqual(result["probabilities"], reference["probabilities"])
        self.assertEqual(variants[-1].y_idx, -1)
        self.assertNotIn("not_in_any_signal", variants[-1].candidate_keys)
        self.assertAlmostEqual(sum(reference["probabilities"]), 1., places=6)

    def test_legacy_feature_values_preserved_for_independent_pool(self):
        item = signal()
        group = api.build_group_sample(item, 3, label="Class_a")
        original = legacy._build_group_sample({**item, "true_class_raw": "Class_a"}, 3)
        self.assertEqual(group.candidate_keys, original.candidate_keys)
        np.testing.assert_array_equal(group.X, original.X)

    def test_training_split_and_normalization_exclude_validation(self):
        source = groups()
        _, val = legacy._split_train_val(len(source), .2, 23)
        for index in val:
            source[index].X = source[index].X + 10000
        _, mean, std, metadata = api.train_ranker(
            source, epochs=1, val_ratio=.2, seed=23, hidden_dim=8,
            grid_size=4, dropout=0., use_feature_encoder=False)
        train = metadata["train_indices"]
        self.assertFalse(set(train) & set(metadata["val_indices"]))
        self.assertEqual(set(train) | set(metadata["val_indices"]), set(range(len(source))))
        expected_mean, expected_std = legacy._compute_norm_stats(source, train)
        np.testing.assert_array_equal(mean, expected_mean)
        np.testing.assert_array_equal(std, expected_std)
        self.assertLess(abs(mean).max(), 1000)

    def test_checkpoint_roundtrip_preserves_exact_predictions(self):
        source = groups()
        model, mean, std, metadata = api.train_ranker(
            source, epochs=1, seed=24, hidden_dim=8, grid_size=4,
            dropout=0., use_feature_encoder=False)
        config = api.PipelineConfig("weights", "Ec_result", "my_fscil_data")
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "kan.pth"
            api.save_checkpoint(target, model, mean, std, metadata, config,
                                {"query_paths": [], "query_sha256": [], "support_paths": [], "support_sha256": []})
            restored, checkpoint = api.load_checkpoint(target)
            before = api.predict_group(model, source[0], mean, std)
            after = api.predict_group(restored, source[0], checkpoint["X_mean"], checkpoint["X_std"])
            self.assertEqual(before, after)
            self.assertEqual(checkpoint["metadata"]["train_indices"], metadata["train_indices"])

    def test_missing_training_target_is_rejected(self):
        source = groups()
        source[0] = api.build_group_sample(signal(), 2, label="absent_target")
        with self.assertRaisesRegex(ValueError, "target"):
            api.train_ranker(source, epochs=1)

    def test_train_validation_queries_cannot_overlap_support_by_path_or_content(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder) / f"{i}.jpg" for i in range(5)]
            for i, path in enumerate(paths):
                path.write_bytes(f"unique_query_{i}".encode())
            rows = [{"image_path": str(path)} for path in paths]
            _, validation = legacy._split_train_val(5, .2, 42)
            with self.assertRaisesRegex(ValueError, "overlap|disjoint"):
                api.sample_lineage(rows, [str(paths[validation[0]])])
            duplicate = Path(folder) / "copied_support.jpg"
            duplicate.write_bytes(paths[validation[0]].read_bytes())
            with self.assertRaisesRegex(ValueError, "overlap|disjoint"):
                api.sample_lineage(rows, [str(duplicate)])
            unique_support = Path(folder) / "support.jpg"
            unique_support.write_bytes(b"unique_support")
            lineage = api.sample_lineage(rows, [str(unique_support)])
            self.assertEqual(len(lineage["query_sha256"]), 5)

    def test_external_test_guard_rejects_paths_and_copies(self):
        with tempfile.TemporaryDirectory() as folder:
            query = Path(folder) / "train.jpg"
            support = Path(folder) / "support.jpg"
            query.write_bytes(b"training")
            support.write_bytes(b"support")
            lineage = api.sample_lineage([{"image_path": str(query)}], [str(support)])
            for protected in (query, support):
                with self.assertRaises(ValueError):
                    api.ensure_disjoint([{"image_path": str(protected)}], lineage)
                copied = Path(folder) / "test_copy.jpg"
                copied.write_bytes(protected.read_bytes())
                with self.assertRaises(ValueError):
                    api.ensure_disjoint([{"image_path": str(copied)}], lineage)

    def test_manifest_relative_paths_and_unlabeled_single_image(self):
        with tempfile.TemporaryDirectory() as folder:
            image = Path(folder) / "image.png"
            image.write_bytes(b"file existence is enough for sample collection")
            manifest = Path(folder) / "samples.json"
            manifest.write_text(json.dumps([{"image_path": image.name, "true_class": "a"}]))
            collected = api.collect_samples(manifest=manifest, labeled=True)
            self.assertEqual(collected[0]["image_path"], api.canonical_path(image))
            single = api.collect_samples(image=image)
            self.assertNotIn("true_class", single[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
