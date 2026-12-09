"""Sibling-review evidence: tail counts and missing references."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from review_matching.postprocess.overlap_evidence import candidate_evidence, upper_tail


class ReviewOverlapProbeTests(unittest.TestCase):
    def test_upper_tail_counts_ties_and_ignores_scale(self):
        scores = np.array([[0.1, 0.5, 0.5, 0.9]])
        tail = upper_tail(scores, scores[:, [1, 3, 0]])
        np.testing.assert_allclose(tail, -np.log10([[3 / 4, 1 / 4, 1.]]))
        moved = 3 * scores + 1
        np.testing.assert_allclose(upper_tail(moved, moved[:, [1, 3, 0]]), tail)

    def test_missing_references_carry_no_evidence(self):
        scores = np.array([[0.2, 0.8, 0.5]])
        gaps = np.array([[3., 0.5, 0.5]])
        cosine, text, time = candidate_evidence(scores, gaps, np.array([[1, -1, 0]]))
        np.testing.assert_allclose(cosine, [[0.8, 0., 0.2]])
        np.testing.assert_allclose(text, [[-np.log10(1 / 3), 0., 0.]])
        np.testing.assert_allclose(time, [[-np.log10(2 / 3), 0., 0.]])


if __name__ == "__main__":
    unittest.main()
