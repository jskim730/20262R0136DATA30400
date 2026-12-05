from collections import Counter
from pathlib import Path
import sys
import unittest

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from review_matching.review_memory import fit_tfidf, tfidf_rows, tfidf_vocabulary
from review_matching.review_overlap_probe import (
    candidate_evidence, null_distribution, null_logp, partition_reviews, upper_tail,
)


def products(count):
    return [{"reviews": [{"text": f"p{i} r{j}", "timestamp": j} for j in range(5)]} for i in range(count)]


class ReviewOverlapProbeTests(unittest.TestCase):
    def test_null_products_do_not_change_split_and_use_unused_reviews(self):
        rows = products(4)
        probes, refs, nulls = partition_reviews(rows, np.array([1]), np.random.default_rng(0))
        again, refs_again, null_probes = partition_reviews(rows, np.array([1]), np.random.default_rng(0), [3, 0])
        self.assertEqual((probes, refs, nulls), (again, refs_again, []))
        for probe, own in zip(null_probes, (refs[3], refs[0])):
            texts = {r["text"] for r in probe["reviews"]}
            self.assertEqual(len(texts), 2)
            self.assertFalse(texts & {r["text"] for r in own["reviews"]})
        with self.assertRaises(ValueError):
            partition_reviews(rows, np.array([1]), np.random.default_rng(0), [1])

    def test_tfidf_transform_matches_fit_and_drops_unknown_words(self):
        bags = [Counter(a=2, b=1), Counter(b=1, c=1), Counter(a=1, c=3)]
        vocab, idf = tfidf_vocabulary(bags, 1, 1.0)
        fitted, size = fit_tfidf(bags, 1, 1.0)
        self.assertEqual(size, 3)
        np.testing.assert_allclose(tfidf_rows(bags, vocab, idf).toarray(), fitted.toarray())
        np.testing.assert_allclose(tfidf_rows([Counter(a=1, z=5)], vocab, idf).toarray(), [[1., 0., 0.]])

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

    def test_null_excludes_each_probes_own_sibling(self):
        memory = sp.csr_matrix([[1., 0.], [0., 1.], [np.sqrt(.5), np.sqrt(.5)]])
        nulls = sp.csr_matrix([[1., 0.], [0., 1.]])
        survival, total, report = null_distribution(
            nulls, memory, np.array([0, 1]), np.array([2010., 2015.]), np.array([2010., 2015., 2012.]), 10, 1)
        self.assertEqual(total, 4)
        self.assertEqual((survival[0], survival[7], survival[8]), (4, 2, 0))
        np.testing.assert_allclose(null_logp(np.array([1., 0.]), survival, total), -np.log10([1 / 5, 1.]))
        self.assertEqual(report["positive"]["text_rank1"], 1.0)
        self.assertEqual(report["positive"]["time_rank_median"], 1.0)


if __name__ == "__main__":
    unittest.main()
