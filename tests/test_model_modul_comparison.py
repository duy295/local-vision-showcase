"""CPU parity and protocol checks for canonical KAN versus revised MLP."""

import copy
import contextlib
import hashlib
import importlib.util
import io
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

import numpy as np
import torch
from Model import kan_model as canonical
from Modul.KAN_vs_MLP import compare

torch.set_num_threads(2)


def revised_module():
    spec = importlib.util.spec_from_file_location("revised_comparison_test", ROOT / "fcet_fscil_revised/code/train/new_train.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def sample_groups(count=6, root=None):
    result = []
    for i in range(count):
        names = ["a", "b"] if i % 2 else ["b", "a"]
        section = {"top_k": [{"rank": j + 1, "class_raw": name, "mean_score": .9 - .1*j + i*.01}
                             for j, name in enumerate(names)],
                   "clip_topk": [{"rank": j + 1, "class_name": name, "similarity": .8 - .2*j}
                                 for j, name in enumerate(names[::-1])]}
        path = f"query_{i}"
        if root is not None:
            path = str(Path(root) / f"query_{i}.jpg")
            Path(path).write_bytes(f"unique training image {i}".encode())
            path = canonical.canonical_path(path)
        signal = {"image_path": path, "final_topk": section, "global_topk": section}
        result.append(canonical.build_group_sample(signal, 2, label="a"))
    return result


class ComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old = revised_module()
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.groups = sample_groups(root=cls.root)
        cls.config = canonical.PipelineConfig("weights", "Ec_result", "my_fscil_data")
        support = cls.root / "support.jpg"
        support.write_bytes(b"separate support content")
        cls.samples = [{"image_path": group.image_path, "true_class": "a"} for group in cls.groups]
        cls.lineage = canonical.sample_lineage(cls.samples, [str(support)])
        # Source KAN exists before the comparison operation. Only this fixture setup trains it.
        source_model, mean, std, metadata = canonical.train_ranker(
            cls.groups, epochs=1, hidden_dim=8, grid_size=4, dropout=0.,
            use_feature_encoder=False, seed=73, device="cpu")
        cls.reference_path = cls.root / "source_kan.pth"
        canonical.save_checkpoint(cls.reference_path, source_model, mean, std, metadata, cls.config, cls.lineage)
        cls.source_bytes = cls.reference_path.read_bytes()
        cls.output = cls.root / "comparison"
        cls.trainer_calls = []
        def only_mlp(*args, **kwargs):
            cls.trainer_calls.append(kwargs.get("model_type"))
            return canonical.train_ranker(*args, **kwargs)
        with patch.object(compare, "train_ranker", side_effect=only_mlp), \
             patch.object(canonical.legacy, "_split_train_val", side_effect=AssertionError("Reference split must be reused")), \
             patch.object(canonical.legacy, "_compute_norm_stats", side_effect=AssertionError("Reference normalization must be reused")):
            cls.report = compare.train_comparison(
                cls.groups, cls.config, cls.lineage, cls.output,
                kan_checkpoint=cls.reference_path, device="cpu")
        cls.models, cls.checkpoints = {}, {}
        for name in ("kan", "mlp"):
            cls.models[name], cls.checkpoints[name] = canonical.load_checkpoint(
                cls.output / f"{name}.pth", model_factory=compare.build_model)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_kan_is_exact_model_class(self):
        self.assertIs(compare.KANRanker, canonical.KANRanker)
        self.assertIs(type(compare.build_model("kan", in_dim=41)), canonical.KANRanker)

    def test_mlp_state_keys_logits_and_embeddings_match_revised(self):
        for encoder in (False, True):
            old = self.old.MLPRanker(41, hidden_dim=8, dropout=.1, use_feature_encoder=encoder)
            new = compare.MLPRanker(41, hidden_dim=8, dropout=.1, use_feature_encoder=encoder)
            self.assertEqual(set(new.state_dict()), set(old.state_dict()))
            new.load_state_dict(old.state_dict(), strict=True)
            x = torch.randn(4, 41)
            for training in (False, True):
                old.train(training)
                new.train(training)
                torch.manual_seed(91)
                expected, embeddings_old = old(x, return_embeddings=True)
                torch.manual_seed(91)
                actual, embeddings_new = new(x, return_embeddings=True)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                self.assertEqual(set(embeddings_new), set(embeddings_old))
                for key in embeddings_old:
                    torch.testing.assert_close(embeddings_new[key], embeddings_old[key], rtol=0, atol=0)

    def test_revised_kan_matches_model_after_frontend_prefix_mapping(self):
        frontend = ("ecf_enc.", "ecg_enc.", "cf_enc.", "cg_enc.", "cross.", "fusion.")
        for encoder in (False, True):
            model = canonical.KANRanker(41, hidden_dim=8, grid_size=4, dropout=.1, use_feature_encoder=encoder)
            old = self.old.KANRanker(41, hidden_dim=8, grid_size=4, dropout=.1, use_feature_encoder=encoder)
            mapped = {(f"backbone.{key}" if encoder and key.startswith(frontend) else key): value
                      for key, value in model.state_dict().items()}
            old.load_state_dict(mapped, strict=True)
            x = torch.randn(4, 41)
            for training in (False, True):
                model.train(training)
                old.train(training)
                torch.manual_seed(93)
                actual = model(x)
                torch.manual_seed(93)
                expected = old(x)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_shared_training_and_checkpoint_protocol(self):
        compare.assert_shared_protocol(self.checkpoints)
        self.assertTrue(self.report["shared_protocol_verified"])
        self.assertEqual(self.checkpoints["kan"]["metadata"]["seed"], 73)
        self.assertEqual(self.checkpoints["kan"]["metadata"]["training_config"]["epochs"], 1)
        for name in ("kan", "mlp"):
            self.assertEqual(self.checkpoints[name]["metadata"]["model_type"], name)
            expected = canonical.predict_group(self.models[name], self.groups[0],
                self.checkpoints[name]["X_mean"], self.checkpoints[name]["X_std"])
            self.assertAlmostEqual(sum(expected["probabilities"]), 1., places=6)

    def test_comparison_trains_only_mlp_and_preserves_existing_kan_bytes_and_predictions(self):
        self.assertEqual(self.trainer_calls, ["mlp"])
        self.assertEqual(self.reference_path.read_bytes(), self.source_bytes)
        self.assertEqual((self.output / "kan.pth").read_bytes(), self.source_bytes)
        source_model, source = canonical.load_checkpoint(self.reference_path)
        for key, value in source["model_state"].items():
            torch.testing.assert_close(self.checkpoints["kan"]["model_state"][key], value, rtol=0, atol=0)
        for group in self.groups:
            old = canonical.predict_group(source_model, group, source["X_mean"], source["X_std"])
            copied = canonical.predict_group(self.models["kan"], group, source["X_mean"], source["X_std"])
            self.assertEqual(old, copied)
        frozen, _, _ = compare.load_reference_kan(self.reference_path)
        self.assertFalse(frozen.training)
        self.assertTrue(all(not parameter.requires_grad for parameter in frozen.parameters()))

    def test_mlp_parameters_learn_and_reference_protocol_is_inherited_exactly(self):
        torch.manual_seed(73)
        initial = compare.MLPRanker(**self.checkpoints["kan"]["metadata"]["model_config"])
        actual = self.checkpoints["mlp"]["model_state"]
        self.assertTrue(any(not torch.equal(value, actual[key]) for key, value in initial.state_dict().items()))
        kan, mlp = self.checkpoints["kan"], self.checkpoints["mlp"]
        for key in ("model_config", "train_indices", "val_indices", "seed"):
            self.assertEqual(kan["metadata"][key], mlp["metadata"][key])
        for key in ("X_mean", "X_std"):
            self.assertTrue(torch.equal(kan[key], mlp[key]))
        self.assertEqual(len(mlp["metadata"]["history"]), 1)

    def test_only_mlp_budget_overrides_change_training_metadata(self):
        destination = self.root / "overridden_mlp_budget"
        report = compare.train_comparison(
            self.groups, self.config, self.lineage, destination,
            kan_checkpoint=self.reference_path, epochs=2, lr=.002, patience=2, weight_decay=.0002)
        _, kan = canonical.load_checkpoint(destination / "kan.pth", model_factory=compare.build_model)
        _, mlp = canonical.load_checkpoint(destination / "mlp.pth", model_factory=compare.build_model)
        compare.assert_shared_protocol({"kan": kan, "mlp": mlp})
        self.assertEqual(kan["metadata"]["training_config"]["epochs"], 1)
        self.assertEqual(mlp["metadata"]["training_config"]["epochs"], 2)
        self.assertEqual(mlp["metadata"]["training_config"]["lr"], .002)
        self.assertEqual((destination / "kan.pth").read_bytes(), self.source_bytes)
        self.assertEqual(self.reference_path.read_bytes(), self.source_bytes)

    def test_different_kan_weights_with_identical_protocol_are_rejected(self):
        wrong = copy.deepcopy(self.checkpoints)
        key = next(k for k, tensor in wrong["kan"]["model_state"].items() if tensor.is_floating_point())
        wrong["kan"]["model_state"][key].view(-1)[0] += .1
        with self.assertRaises(ValueError):
            compare.assert_shared_protocol(wrong)

    def test_reference_samples_reordered_to_saved_indices_and_hash_changes_rejected(self):
        ordered, mapping = compare.order_reference_samples(list(reversed(self.samples)), self.lineage)
        self.assertEqual([row["image_path"] for row in ordered], self.lineage["query_paths"])
        changed = copy.deepcopy(self.lineage)
        changed["query_sha256"][0] = "0" * 64
        with self.assertRaises(ValueError):
            compare.order_reference_samples(self.samples, changed)
        with self.assertRaises(ValueError):
            compare.order_reference_samples(self.samples[:-1], self.lineage)
        duplicate = [self.samples[0]] + self.samples[:-1]
        with self.assertRaises(ValueError):
            compare.order_reference_samples(duplicate, self.lineage)
        with self.assertRaises(ValueError):
            compare.validate_reference_support([], self.lineage)
        bad_support = copy.deepcopy(self.lineage)
        bad_support["support_sha256"][0] = "f" * 64
        with self.assertRaises(ValueError):
            compare.validate_reference_support(self.lineage["support_paths"], bad_support)

    def test_direct_training_api_rejects_groups_outside_reference_order(self):
        with self.assertRaises(ValueError):
            compare.train_comparison(
                list(reversed(self.groups)), self.config, self.lineage, self.root / "bad_group_order",
                kan_checkpoint=self.reference_path)

    def test_copied_query_content_is_reconciled_before_reusing_reference_split(self):
        folder = self.root / "relocated_queries"
        folder.mkdir(exist_ok=True)
        supplied = []
        for index, row in enumerate(reversed(self.samples)):
            target = folder / f"copy_{index}.jpg"
            target.write_bytes(Path(row["image_path"]).read_bytes())
            supplied.append(dict(row, image_path=canonical.canonical_path(target)))
        ordered, mapping = compare.order_reference_samples(supplied, self.lineage)
        aliases = copy.deepcopy(self.groups)
        for group, row in zip(aliases, ordered):
            group.image_path = row["image_path"]
        destination = self.root / "relocated_comparison"
        compare.train_comparison(aliases, self.config, self.lineage, destination,
                                 kan_checkpoint=self.reference_path, query_mapping=mapping)
        _, pair = compare.load_comparison_pair(destination)
        self.assertEqual(pair["mlp"]["metadata"]["train_indices"], self.checkpoints["kan"]["metadata"]["train_indices"])
        self.assertEqual(pair["mlp"]["metadata"]["query_input_mapping"], mapping)

    def test_cli_requires_existing_kan_argument(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                compare.build_parser().parse_args(["train", "--train_manifest", "queries.json",
                                                  "--output_dir", "comparison"])

    def test_prediction_json_cannot_overwrite_checkpoint_inputs(self):
        before = (self.output / "mlp.pth").read_bytes()
        with patch.object(compare, "ImageScorePipeline", side_effect=AssertionError("Guard must run before image models")):
            with self.assertRaisesRegex(ValueError, "Prediction output"):
                compare.main(["test", "--checkpoint_dir", str(self.output),
                              "--test_image", self.groups[0].image_path,
                              "--output_json", str(self.output / "mlp.pth")])
        self.assertEqual((self.output / "mlp.pth").read_bytes(), before)

    def test_output_aliases_cannot_overwrite_reference_checkpoint(self):
        for filename in ("mlp.pth", "train_comparison.json", "kan_context.json"):
            folder = self.root / ("alias_" + filename.replace(".", "_"))
            folder.mkdir(exist_ok=True)
            reference = folder / filename
            reference.write_bytes(self.source_bytes)
            with self.assertRaises(ValueError):
                compare.guard_output_paths(reference, folder)
            self.assertEqual(reference.read_bytes(), self.source_bytes)
        hardlink_dir = self.root / "hardlink_alias"
        hardlink_dir.mkdir(exist_ok=True)
        hardlink = hardlink_dir / "mlp.pth"
        os.link(self.reference_path, hardlink)
        with self.assertRaises(ValueError):
            compare.guard_output_paths(self.reference_path, hardlink_dir)
        self.assertEqual(self.reference_path.read_bytes(), self.source_bytes)

    def test_source_checkpoint_changed_during_mlp_training_is_rejected(self):
        source = self.root / "externally_changed_source.pth"
        source.write_bytes(self.source_bytes)
        destination = self.root / "changed_during_training"
        def external_change(*args, **kwargs):
            result = canonical.train_ranker(*args, **kwargs)
            source.write_bytes(source.read_bytes() + b"externally changed")
            return result
        with patch.object(compare, "train_ranker", side_effect=external_change):
            with self.assertRaises(ValueError):
                compare.train_comparison(self.groups, self.config, self.lineage, destination,
                                         kan_checkpoint=source)
        self.assertFalse((destination / "kan.pth").exists())
        self.assertEqual(self.reference_path.read_bytes(), self.source_bytes)

    def test_missing_incomplete_and_invalid_reference_protocol_fail_clearly(self):
        with self.assertRaises(FileNotFoundError):
            compare.load_reference_kan(self.root / "missing.pth")
        legacy = self.root / "legacy.pth"
        torch.save({"model_state": self.checkpoints["kan"]["model_state"]}, legacy)
        with self.assertRaises(ValueError):
            compare.load_reference_kan(legacy)
        reference = self.checkpoints["kan"]
        invalid = []
        bad = copy.deepcopy(reference)
        bad["metadata"]["val_indices"] = bad["metadata"]["train_indices"][:1]
        invalid.append(bad)
        bad = copy.deepcopy(reference)
        bad["X_std"][0, 0] = 0.
        invalid.append(bad)
        bad = copy.deepcopy(reference)
        bad["X_mean"][0, 0] = float("nan")
        invalid.append(bad)
        bad = copy.deepcopy(reference)
        bad["metadata"]["model_config"]["in_dim"] = 40
        invalid.append(bad)
        for bad in invalid:
            with self.assertRaises(ValueError):
                canonical.validate_reference_protocol(bad, len(self.groups), 41)
        with self.assertRaises(ValueError):
            canonical.train_ranker(self.groups, model_type="mlp", model_factory=compare.build_model,
                                   reference_protocol=reference, seed=42)

    def test_mismatched_protocol_is_rejected(self):
        cases = []
        mismatch = copy.deepcopy(self.checkpoints)
        mismatch["mlp"]["metadata"]["seed"] += 1
        cases.append(mismatch)
        mismatch = copy.deepcopy(self.checkpoints)
        mismatch["mlp"]["X_mean"][0, 0] += 1
        cases.append(mismatch)
        mismatch = copy.deepcopy(self.checkpoints)
        mismatch["mlp"]["pipeline_config"]["candidate_pool_k"] += 1
        cases.append(mismatch)
        for checkpoints in cases:
            with self.assertRaises(ValueError):
                compare.assert_shared_protocol(checkpoints)

    def test_evaluation_predictions_are_label_independent(self):
        labeled = self.groups
        unlabeled = copy.deepcopy(labeled)
        for group in unlabeled:
            group.true_key = ""
            group.true_class_raw = ""
            group.y_idx = -1
        a = compare.evaluate_groups(self.models, self.checkpoints, labeled, [{}] * len(labeled))
        b = compare.evaluate_groups(self.models, self.checkpoints, unlabeled, [{}] * len(unlabeled))
        for name in ("kan", "mlp"):
            self.assertEqual(b["results"][name]["labeled_images"], 0)
            self.assertIsNone(b["results"][name]["accuracy"])
            for x, y in zip(a["results"][name]["results"], b["results"][name]["results"]):
                self.assertEqual(x["candidate_keys"], y["candidate_keys"])
                self.assertEqual(x["probabilities"], y["probabilities"])


class LegacyComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.groups = sample_groups(root=cls.root)
        support = cls.root / "support.jpg"
        support.write_bytes(b"legacy declared support content")
        cls.samples = [{"image_path": group.image_path, "true_class": "a"} for group in cls.groups]
        cls.lineage = canonical.sample_lineage(cls.samples, [str(support)])
        cls.config = canonical.PipelineConfig("weights", "Ec_result", "my_fscil_data", top_k=2, candidate_pool_k=2)
        torch.manual_seed(213)
        source = canonical.KANRanker(41, hidden_dim=8, grid_size=4, dropout=0., use_feature_encoder=False).eval()
        cls.raw = dict(model_state=source.state_dict(),
                       X_mean=np.linspace(-.3, .3, 41, dtype=np.float32).reshape(1, 41),
                       X_std=np.linspace(.1, 1.1, 41, dtype=np.float32).reshape(1, 41),
                       config=dict(in_dim=41, hidden_dim=8, grid_size=4, dropout=0.,
                                   use_feature_encoder=False, candidate_pool_k=2, lambda_aux=.1,
                                   loss_alpha=.15, loss_beta=.15, loss_gamma=.25, loss_rank_power=1.))
        cls.reference_path = cls.root / "legacy_kan.pth"
        torch.save(cls.raw, cls.reference_path)
        cls.source_bytes = cls.reference_path.read_bytes()
        cls.output = cls.root / "comparison"
        cls.trainer_calls = []
        def only_mlp(*args, **kwargs):
            cls.trainer_calls.append(kwargs.get("model_type"))
            return canonical.train_ranker(*args, **kwargs)
        with patch.object(compare, "train_ranker", side_effect=only_mlp), \
             patch.object(canonical.legacy, "_compute_norm_stats", side_effect=AssertionError("Keep original legacy normalization")), \
             patch.object(compare, "_split_train_val", wraps=canonical.legacy._split_train_val) as split:
            cls.report = compare.train_comparison(
                cls.groups, cls.config, cls.lineage, cls.output,
                kan_checkpoint=cls.reference_path, epochs=1, seed=29, val_ratio=.34)
            cls.new_split_calls = split.call_count
        cls.models, cls.checkpoints = compare.load_comparison_pair(cls.output)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_legacy_only_mlp_training_keeps_raw_kan_and_normalization(self):
        self.assertEqual(self.trainer_calls, ["mlp"])
        self.assertEqual(self.new_split_calls, 1)
        self.assertEqual(self.reference_path.read_bytes(), self.source_bytes)
        self.assertEqual((self.output / "kan.pth").read_bytes(), self.source_bytes)
        for name in ("kan", "mlp"):
            torch.testing.assert_close(self.checkpoints[name]["X_mean"], torch.from_numpy(self.raw["X_mean"]), rtol=0, atol=0)
            torch.testing.assert_close(self.checkpoints[name]["X_std"], torch.from_numpy(self.raw["X_std"]), rtol=0, atol=0)
        old = canonical.KANRanker(**{key: self.raw["config"][key] for key in (
            "in_dim", "hidden_dim", "grid_size", "dropout", "use_feature_encoder")}).eval()
        old.load_state_dict(self.raw["model_state"])
        for group in self.groups:
            expected = canonical.predict_group(old, group, self.raw["X_mean"], self.raw["X_std"])
            actual = canonical.predict_group(self.models["kan"], group, self.raw["X_mean"], self.raw["X_std"])
            self.assertEqual(actual, expected)
        self.assertTrue(all(not parameter.requires_grad for parameter in self.models["kan"].parameters()))

    def test_legacy_report_does_not_invent_historical_kan_split_or_pipeline(self):
        self.assertFalse(self.report["shared_protocol_verified"])
        self.assertTrue(self.report["shared_inputs_verified"])
        self.assertFalse(self.report["kan_training_provenance_verified"])
        self.assertFalse(self.report["results"]["kan"]["trained"])
        self.assertTrue(self.report["results"]["mlp"]["trained"])
        old_metadata = self.report["results"]["kan"]["metadata"]
        for key in ("train_indices", "val_indices", "history", "best_val_acc"):
            self.assertNotIn(key, old_metadata)
        context = json.loads((self.output / "kan_context.json").read_text())
        self.assertFalse(context["kan_training_provenance_verified"])
        self.assertFalse(context["shared_protocol_verified"])
        self.assertIn("unknown", context["evaluation_exclusions_scope"])
        self.assertIn("declared", context["pipeline_provenance"])
        new = self.checkpoints["mlp"]["metadata"]
        self.assertEqual(new["seed"], 29)
        self.assertEqual(new["training_config"]["val_ratio"], .34)
        self.assertEqual(len(new["history"]), 1)
        self.assertTrue(set(new["train_indices"]).isdisjoint(new["val_indices"]))
        self.assertEqual(len(new["val_indices"]), 2)

    def test_legacy_mlp_actually_learns_and_pair_rejects_changed_kan(self):
        torch.manual_seed(29)
        initial = compare.MLPRanker(**self.checkpoints["mlp"]["metadata"]["model_config"])
        trained = self.checkpoints["mlp"]["model_state"]
        self.assertTrue(any(not torch.equal(value, trained[key]) for key, value in initial.state_dict().items()))
        tampered = copy.deepcopy(self.checkpoints)
        key = next(key for key, value in tampered["kan"]["model_state"].items() if value.is_floating_point())
        tampered["kan"]["model_state"][key].view(-1)[0] += .01
        with self.assertRaises(ValueError):
            compare.assert_shared_protocol(tampered)

    def test_legacy_context_tampering_is_rejected(self):
        target = self.root / "tampered_pair"
        target.mkdir(exist_ok=True)
        for name in ("kan.pth", "mlp.pth", "kan_context.json"):
            (target / name).write_bytes((self.output / name).read_bytes())
        context_file = target / "kan_context.json"
        context_file.write_text(context_file.read_text() + "\n")
        with self.assertRaises(ValueError):
            compare.load_comparison_pair(target)

    def test_legacy_needs_declared_pipeline_and_matching_candidate_pool(self):
        _, reference, _ = compare.load_reference_kan(self.reference_path)
        for missing in ("weights", "ec_json_dir", "embeddings_dir"):
            declared = dict(weights="weights", ec_json_dir="Ec_result", embeddings_dir="my_fscil_data")
            del declared[missing]
            with self.assertRaises(ValueError):
                compare.legacy_pipeline_config(reference, declared)
        with self.assertRaises(ValueError):
            compare.legacy_pipeline_config(reference, dict(weights="weights", ec_json_dir="Ec_result",
                                                          embeddings_dir="my_fscil_data", candidate_pool_k=3))
        configured = compare.legacy_pipeline_config(reference, dict(weights="weights", ec_json_dir="Ec_result",
                                                                  embeddings_dir="my_fscil_data"))
        self.assertEqual(configured.candidate_pool_k, 2)
        self.assertEqual(configured.top_k, 2)

    def test_legacy_invalid_normalization_is_rejected_before_training(self):
        for index, mutation in enumerate(("nonpositive_std", "wrong_dimension", "unknown_version")):
            raw = copy.deepcopy(self.raw)
            if mutation == "nonpositive_std":
                raw["X_std"][0, 0] = 0.
            elif mutation == "wrong_dimension":
                raw["X_mean"] = raw["X_mean"][:, :-1]
            else:
                raw["format_version"] = 99
            source = self.root / f"invalid_legacy_{index}.pth"
            torch.save(raw, source)
            with self.assertRaises(ValueError):
                compare.load_reference_kan(source)

    def test_actual_root_legacy_load_preserves_original_logits_without_writing(self):
        source = ROOT / "weights/kan_fusion_ranker.pth"
        if not source.is_file():
            self.skipTest("Root legacy checkpoint unavailable")
        before = hashlib.sha256(source.read_bytes()).hexdigest()
        model, checkpoint, marker = compare.load_reference_kan(source)
        original, mean, std, config = canonical.legacy._load_checkpoint(source, "cpu")
        original.eval()
        inputs = torch.linspace(-1, 1, 82).reshape(2, 41)
        with torch.no_grad():
            expected = original(inputs)
            actual = model(inputs)
        # Frozen MHA can select a different CPU kernel from the original unfrozen loader.
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)
        original.requires_grad_(False)
        with torch.no_grad():
            frozen_expected = original(inputs)
        torch.testing.assert_close(actual, frozen_expected, rtol=0, atol=0)
        for key, value in original.state_dict().items():
            torch.testing.assert_close(checkpoint["model_state"][key], value, rtol=0, atol=0)
        self.assertEqual(marker["checkpoint_format"], "legacy")
        self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), before)
        self.assertFalse(checkpoint["metadata"]["training_provenance_verified"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
