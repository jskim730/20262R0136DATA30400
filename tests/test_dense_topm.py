"""Check top-m aggregation independently of the frozen encoder."""

from pathlib import Path
import sys
import unittest
import json
import tempfile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from review_matching.dense_topm import topm_scores
from review_matching.dense_experiment import load_config


class TopMTests(unittest.TestCase):
    def test_combined_experiment_config_accepts_top3_and_preserves_legacy(self):
        root = Path(__file__).resolve().parents[1]
        legacy = load_config(root / "configs/dense_four_methods.json")
        current = load_config(root / "configs/dense_e5_large_aggregations.json")
        self.assertEqual(legacy["methods"], ["mean", "max", "top2", "medoid"])
        self.assertEqual(current["methods"], ["mean", "max", "top2", "top3"])
        for methods in (["top3", "top3"], ["top9"]):
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "config.json"
                path.write_text(json.dumps({**current, "methods": methods}), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_config(path)

    def test_per_product_selection_matches_scalar_sort(self):
        values = torch.tensor([[[1., -2., .5], [0., -1., .5], [.5, -4., .1], [-.2, -3., .8], [.7, -5., .6]]])
        actual = topm_scores(values, [1, 2, 3, 4, 5])
        for m in range(1, 6):
            expected = [sum(sorted(values[0, :, j].tolist(), reverse=True)[:m]) / m for j in range(3)]
            np.testing.assert_allclose(actual[f"top{m}"].numpy(), [expected], atol=2e-7, rtol=0)
        for counts in ([], [0], [6]):
            with self.assertRaises(ValueError):
                topm_scores(values, counts)


if __name__ == "__main__":
    unittest.main()
