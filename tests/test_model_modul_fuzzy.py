"""Independent item-1 checks. Run with the repository's env Python (CPU)."""

import ast
import copy
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import sys
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
import torch.nn.functional as F

from Model.FuzzyModel import FuzzyModel, load_checkpoint
from backbone.relation_net import BilinearRelationNet
from backbone.calculate_score import cosine_triplet
from train import predict_all, Ec_generate, Ec_synthesizer

torch.set_num_threads(2)
ARCHIVED_BASELINE = ROOT / "artifacts/model_modul_baseline_20261119.zip"
TEMP_BASELINE = Path(os.environ.get("TEMP", tempfile.gettempdir())) / "fscil-model-modul-before-20261119"
SNAPSHOT = Path(os.environ.get("FSCIL_BASELINE_DIR", str(
    ARCHIVED_BASELINE if ARCHIVED_BASELINE.is_file() else TEMP_BASELINE)))
WEIGHTS = Path(os.environ.get("FSCIL_WEIGHTS_DIR", str(ROOT / "weights")))
BASELINE_FILES = ("train/main.py", "train/predict_all.py", "train/Ec_generate.py",
                  "train/Ec_synthesizer.py", "test.py", "train/clip_topk_from_json_fixed.py",
                  "train/kan_fusion_ranker.py", "backbone_hashes.json")


def baseline_ready():
    if SNAPSHOT.is_file():
        try:
            with zipfile.ZipFile(SNAPSHOT) as archive:
                return set(BASELINE_FILES).issubset(archive.namelist())
        except zipfile.BadZipFile:
            return False
    return SNAPSHOT.is_dir() and all((SNAPSHOT / name).is_file() for name in BASELINE_FILES)


def baseline_bytes(relative_path):
    if SNAPSHOT.is_file():
        with zipfile.ZipFile(SNAPSHOT) as archive:
            return archive.read(relative_path)
    return (SNAPSHOT / relative_path).read_bytes()


BASELINE_READY = baseline_ready()
BASELINE_SKIP_REASON = "Original baseline missing or incomplete; set FSCIL_BASELINE_DIR to a complete directory or ZIP"


def original_combiner(relative_path):
    source = baseline_bytes(relative_path).decode("utf-8-sig")
    tree = ast.parse(source)
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ScoreCombinerNet")
    namespace = {"torch": torch}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(relative_path), "exec"), namespace)
    return namespace["ScoreCombinerNet"]()


class FuzzyCompatibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        required = [WEIGHTS / f"{name}_full.pth" for name in ("backbone", "relation", "score_combiner")]
        if not all(path.is_file() for path in required):
            raise unittest.SkipTest("Real checkpoints unavailable; set FSCIL_WEIGHTS_DIR")
        cls.model = FuzzyModel.load(WEIGHTS, device="cpu", profile="predict")
        cls.q = tuple(torch.randn(1, 512) for _ in range(3))
        cls.s = tuple(torch.randn(4, 512) for _ in range(3))

    @unittest.skipUnless(BASELINE_READY, BASELINE_SKIP_REASON)
    def test_profiles_match_original_combiners_in_eval_and_train(self):
        mapping = {
            "train": "train/main.py",
            "predict": "train/predict_all.py",
            "ec_generate": "train/Ec_generate.py",
            "pair_test": "test.py",
        }
        state = self.model.combiner.state_dict()
        scores = tuple(torch.linspace(0.1, 0.9, 8) for _ in range(3))
        for profile, path in mapping.items():
            original = original_combiner(path)
            # No need to allocate another ResNet for this profile check.
            from Model.FuzzyModel import PROFILES, ScoreCombinerNet
            dropout, temperature = PROFILES[profile]
            unified = ScoreCombinerNet(dropout=dropout, temperature=temperature)
            original.load_state_dict(state)
            unified.load_state_dict(state)
            self.assertEqual(set(original.state_dict()), set(unified.state_dict()))
            for training in (False, True):
                original.train(training)
                unified.train(training)
                torch.manual_seed(47)
                expected = original(*scores)
                torch.manual_seed(47)
                actual = unified(*scores)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @unittest.skipUnless(BASELINE_READY, BASELINE_SKIP_REASON)
    def test_real_checkpoints_and_feature_scores_match_old_math(self):
        relation = BilinearRelationNet().eval()
        relation.load_state_dict(torch.load(WEIGHTS / "relation_full.pth", weights_only=True, map_location="cpu"))
        combiner = original_combiner("train/predict_all.py").eval()
        combiner.load_state_dict(torch.load(WEIGHTS / "score_combiner_full.pth", weights_only=True, map_location="cpu"))
        with torch.no_grad():
            expected = combiner(*(relation(q.repeat(4, 1), s) for q, s in zip(self.q, self.s)))
            actual = self.model.score_features(self.q, self.s)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertEqual(actual.shape, (4,))
        for name, component in (("backbone", self.model.backbone), ("relation", self.model.relation),
                                ("score_combiner", self.model.combiner)):
            old = torch.load(WEIGHTS / f"{name}_full.pth", weights_only=True, map_location="cpu")
            self.assertEqual(set(old), set(component.state_dict()))

    def test_training_outputs_gradients_and_batchnorm_match(self):
        model = self.model
        old_relation, old_combiner = copy.deepcopy(model.relation), copy.deepcopy(model.combiner)
        model.relation.train()
        model.combiner.train()
        old_relation.train()
        old_combiner.train()
        new_q = [torch.randn(4, 512, requires_grad=True) for _ in range(3)]
        old_q = [x.detach().clone().requires_grad_() for x in new_q]
        new_s = [torch.randn(4, 512, requires_grad=True) for _ in range(3)]
        old_s = [x.detach().clone().requires_grad_() for x in new_s]
        torch.manual_seed(51)
        expected = old_combiner(*(old_relation(q, s) for q, s in zip(old_q, old_s)))
        expected.sum().backward()
        torch.manual_seed(51)
        actual = model.score_features(new_q, new_s)
        actual.sum().backward()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for a, b in zip(new_q + new_s, old_q + old_s):
            torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)
        for a, b in zip(model.relation.parameters(), old_relation.parameters()):
            torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)
        # Restore the shared real-checkpoint model before the following tests.
        model.relation.load_state_dict(torch.load(WEIGHTS / "relation_full.pth", weights_only=True, map_location="cpu"))
        model.zero_grad(set_to_none=True)
        model.eval()

    def test_predict_caller_preserves_fuzzy_and_cosine_outputs(self):
        cache = {"one": {"s_feat": self.s[0], "s_global": self.s[1], "s_patch": self.s[2], "k": 4}}
        args = (*self.q, cache)
        with torch.no_grad():
            legacy = predict_all._score_query_features(*args, self.model.relation, self.model.combiner)
            unified = predict_all._score_query_features(*args, self.model, None)
            self.assertEqual(legacy, unified)
            cosine = predict_all._score_query_features(*args, None, None)
            expected = cosine_triplet(tuple(q.repeat(4, 1) for q in self.q), self.s)
            self.assertEqual(cosine[0][0][1], expected.mean().item())

    def test_ec_scorer_and_rankings_delegate_without_changed_results(self):
        scorer = Ec_synthesizer.ECScorer(str(WEIGHTS), "cpu")
        scorer.fuzzy = self.model
        scorer._loaded = True
        with torch.no_grad():
            mean, total, scores = scorer.score_query_vs_support(*self.q, *self.s)
            expected = self.model.score_features(self.q, self.s)
            torch.testing.assert_close(scores, expected, rtol=0, atol=0)
            self.assertEqual(mean, expected.mean().item())
            self.assertEqual(total, expected.sum().item())
            features = tuple(torch.randn(4, 512) for _ in range(3))
            paths = [f"image_{i}.jpg" for i in range(4)]
            args = (list(range(4)), *features, paths)
            legacy = Ec_generate.compute_class_rankings(*args, self.model.relation, self.model.combiner, "cpu")
            unified = Ec_generate.compute_class_rankings(*args, self.model, None, "cpu")
            self.assertEqual(legacy, unified)

    def test_features_preserve_raw_and_normalized_conventions(self):
        images = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            expected = self.model.backbone(images)
            actual = self.model.extract(images)
            normalized = self.model.extract(images, normalize=True)
        for old, raw, norm in zip(expected, actual, normalized):
            torch.testing.assert_close(raw, old, rtol=0, atol=0)
            torch.testing.assert_close(norm, F.normalize(old.float(), p=2, dim=1), rtol=0, atol=0)

    def test_missing_checkpoint_combiner_and_wrapped_keys(self):
        with self.assertRaises(FileNotFoundError):
            load_checkpoint(self.model.relation, ROOT / "weights/does-not-exist.pth")
        with self.assertRaises(ValueError):
            FuzzyModel.from_checkpoints("missing", "missing", use_combiner=True)
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "wrapped.pth"
            torch.save({"state_dict": {"module." + k: v for k, v in self.model.relation.state_dict().items()}}, target)
            relation = BilinearRelationNet()
            load_checkpoint(relation, target)
            for key, value in relation.state_dict().items():
                torch.testing.assert_close(value, self.model.relation.state_dict()[key], rtol=0, atol=0)

    def test_no_combiner_preserves_ec_generate_average_fallback(self):
        combiner = self.model.combiner
        try:
            self.model.combiner = None
            with torch.no_grad():
                expected = torch.clamp(sum(self.model.relation(q.repeat(4, 1), s)
                                           for q, s in zip(self.q, self.s)) / 3.0, 0.0, 1.0)
                torch.testing.assert_close(self.model.score_features(self.q, self.s), expected, rtol=0, atol=0)
        finally:
            self.model.combiner = combiner

    @unittest.skipUnless(BASELINE_READY, BASELINE_SKIP_REASON)
    def test_backbone_and_original_clip_kan_scripts_unchanged(self):
        before = json.loads(baseline_bytes("backbone_hashes.json").decode("utf-8-sig"))
        for row in before:
            actual_path = ROOT / "backbone" / PureWindowsPath(row["Path"]).name
            digest = hashlib.sha256(actual_path.read_bytes()).hexdigest().upper()
            self.assertEqual(digest, row["Hash"], row["Path"])
        for path in ("train/clip_topk_from_json_fixed.py", "train/kan_fusion_ranker.py"):
            self.assertEqual((ROOT / path).read_bytes(), baseline_bytes(path))
        for path in ("train/main.py", "train/predict_all.py", "train/Ec_generate.py", "train/Ec_synthesizer.py", "test.py"):
            tree = ast.parse((ROOT / path).read_text(encoding="utf-8-sig"))
            calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                     and isinstance(n.func, ast.Name) and n.func.id == "BilinearRelationNet"]
            self.assertFalse(calls, path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
