from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from review_matching.submission_postprocess import column_penalty, distinct_review_votes, top_ten


class SubmissionPostprocessTests(unittest.TestCase):
    def test_query_competition_excludes_own_weight(self):
        rows = np.array([[0, 1], [0, 2]])
        logits = np.array([[0., 0.], [np.log(3.), 0.]])
        _, penalty, mass = column_penalty(rows, logits, 3, 1)
        np.testing.assert_allclose(mass, [1.25, 0.5, 0.25])
        np.testing.assert_allclose(penalty, [[np.log1p(.75), 0.], [np.log1p(.5), 0.]])
        _, shifted, _ = column_penalty(rows, logits + [[8.], [-100.]], 3, 1)
        np.testing.assert_allclose(penalty, shifted)
        _, local, _ = column_penalty(rows[:1], logits[:1], 3, 1, extra_mass=[.75, 0., .25])
        np.testing.assert_allclose(local, penalty[:1])

    def test_zero_strength_keeps_ties_and_competition_can_promote_eleventh(self):
        rows = np.array([np.arange(11), [9, *range(11, 21)]])
        scores = np.array([[4.] * 9 + [1., .9], [15.] + [-10.] * 10])
        values, penalty, _ = column_penalty(rows, scores, 21, 1)
        np.testing.assert_array_equal(top_ten(rows, values)[0], np.arange(10))
        np.testing.assert_array_equal(top_ten(rows, values - 2 * penalty)[0], [*range(9), 10])
        self.assertEqual(top_ten(rows, values - 2 * penalty)[1, 0], 9)

    def test_votes_exclude_self_and_ignore_repeated_review(self):
        def query(*texts):
            return {"reviews": [{"text": t} for t in texts]}

        bank = [query("alpha beta"), query("gamma delta"), query("epsilon zeta")]
        probes = [query("alpha", " ALPHA ", "beta"), query("gamma", "delta"), query("epsilon")]
        votes = distinct_review_votes(bank, probes, np.array([0, 1, 2]), np.array([True, True, False]),
                                      np.array([-1, 1, -1]), {"token_pattern": "[a-z]+", "min_df": 1,
                                                              "max_df_fraction": 1., "chunk": 2}, 1)
        np.testing.assert_array_equal(votes, [2, 0, 0])


if __name__ == "__main__":
    unittest.main()
