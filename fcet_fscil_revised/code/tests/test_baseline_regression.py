"""Fixed real JSON regression against the untouched repository implementation."""
import importlib.util
import json
import sys
import unittest

import numpy as np
import torch

from fcet_runner import BUNDLE
from train import kan_fusion_ranker as revised


class BaselineRegression(unittest.TestCase):
    def test_legacy_candidate_and_prediction_match(self):
        source = BUNDLE.parent / "train" / "kan_fusion_ranker.py"
        fixture = BUNDLE.parent / "output_json" / "session" / "test" / "test_s9_10_3.json"
        checkpoint = BUNDLE.parent / "weights" / "kan_fusion_ranker_real_s9_all.pth"
        if not all(path.exists() for path in (source, fixture, checkpoint)):
            self.skipTest("Historical JSON or checkpoint unavailable")
        spec = importlib.util.spec_from_file_location("original_ranker", source)
        original = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = original
        spec.loader.exec_module(original)
        model, mean, std, cfg = revised._load_checkpoint(str(checkpoint), torch.device("cpu"))
        model.eval()
        payload = json.loads(fixture.read_text(encoding="utf-8"))
        rows = original._extract_results(payload)[:3]
        for item in rows:
            before = original._build_group_sample(item, cfg["candidate_pool_k"])
            after = revised._build_group_sample(item, cfg["candidate_pool_k"],
                                                 force_include_true=True)
            self.assertEqual(before.candidate_keys, after.candidate_keys)
            self.assertEqual(before.y_idx, after.y_idx)
            self.assertTrue(np.array_equal(before.X, after.X))
            with torch.no_grad():
                x1 = torch.from_numpy((before.X - mean) / std).float()
                x2 = torch.from_numpy((after.X - mean) / std).float()
                self.assertTrue(torch.equal(model(x1), model(x2)))


if __name__ == "__main__":
    unittest.main()
