"""Synthetic tokenizer checks, including final-SEP truncation and review loss."""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from transformers import BertTokenizerFast

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from review_matching.dense_diagnostics import (grouped_metrics, length_stats, measure_products, measure_queries,
                                             query_diagnostics, span_token_counts)


class DenseDiagnosticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.path = Path(cls.directory.name)
        vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "query", "passage", ":",
                 "title", "store", "features", "description", "red", "blue", "box"]
        (cls.path / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
        cls.tokenizer = BertTokenizerFast(vocab_file=str(cls.path / "vocab.txt"), do_lower_case=True)
        cls.settings = {"product_fields": ["title", "store", "features", "description"],
                        "query_prefix": "query: ", "passage_prefix": "passage: ",
                        "review_separator": "\n\n", "max_length": 8}

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_offsets_ignore_special_tokens_and_empty_spans(self):
        counts = span_token_counts([(0, 0), (0, 2), (3, 5), (5, 9), (0, 0)], [(0, 2), (3, 9), (4, 4)])
        np.testing.assert_array_equal(counts, [1, 2, 0])

    def test_concat_loss_accounts_for_final_sep(self):
        rows = [{"reviews": [{"text": "red"} for _ in range(5)]}]
        measured = measure_queries(self.tokenizer, rows, self.settings, 2)
        np.testing.assert_array_equal(measured["review_lengths"], [[5] * 5])
        np.testing.assert_array_equal(measured["concat_lengths"], [9])
        np.testing.assert_array_equal(measured["concat_review_tokens_before"], [[1] * 5])
        np.testing.assert_array_equal(measured["concat_review_tokens_kept"], [[1, 1, 1, 1, 0]])
        diagnostic = query_diagnostics(measured, 8)
        self.assertEqual(diagnostic["queries_with_any_review_truncated"], 0)
        self.assertEqual(diagnostic["concat_queries_losing_at_least_one_review_entirely"], 1)

    def test_product_field_loss_and_blank_fields(self):
        rows = [{"item_id": "p0", "title": "red box", "store": "", "features": " ".join(["blue"] * 20), "description": ""}]
        measured = measure_products(self.tokenizer, rows, self.settings, 1)
        np.testing.assert_array_equal(measured["field_tokens_before"], [[4, 0, 22, 0]])
        np.testing.assert_array_equal(measured["field_tokens_kept"], [[4, 0, 0, 0]])
        self.assertEqual(int(measured["lengths"][0]), 30)

    def test_stats_and_group_counts(self):
        observed = length_stats(np.array([4, 8, 12]), 8)
        self.assertEqual(observed["texts"], 3)
        self.assertEqual(observed["truncated_texts"], 1)
        self.assertEqual(observed["tokens_removed"], 4)
        result = grouped_metrics({"top2": np.array([1, 20, 1000, 1001])},
                                 {"all": np.ones(4, dtype=bool), "empty": np.zeros(4, dtype=bool)})
        self.assertEqual(result["all"]["top2"]["rank_buckets"],
                         {"1_to_10": 1, "11_to_100": 1, "101_to_1000": 1, "above_1000": 1})
        self.assertEqual(result["empty"]["top2"], {"queries": 0})


if __name__ == "__main__":
    unittest.main()
