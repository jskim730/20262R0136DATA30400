"""Semantic edge cases and data preservation, using synthetic text only."""

import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from review_matching.data.preprocessing import clean_rows, CleaningConfig, TextCleaner, validate_preservation


class CleaningTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1]
        config = json.loads((root / "configs/preprocessing.json").read_text(encoding="utf-8"))["basic_cleaning"]
        self.cleaner = TextCleaner(CleaningConfig(**config))

    def test_html_boundaries_inline_words_and_entities(self):
        text = '<p>water<b>proof</b><br />not bad &amp; durable</p><li>12.5 mm</li>'
        cleaned, events = self.cleaner.clean(text)
        self.assertEqual(cleaned, 'waterproof\nnot bad & durable\n\n12.5 mm')
        self.assertEqual(events['html_tags_removed'], 7)
        self.assertEqual(events['entity_references_decoded'], 1)
        self.assertEqual(self.cleaner.clean(cleaned)[0], cleaned)

    def test_no_broad_deletion_or_unicode_normalization(self):
        text = 'A-12 3.5mm 5–10V NOT good < 5 > 2 <3 &notebook; &unknown; '
        text += '<custom>keep</custom> https://example.test/p?x=1&y=2 '
        text += '👩\u200d💻 가\u200c나 \u00ad \u200e \u0092 ① ㎜'
        self.assertEqual(self.cleaner.clean(text)[0], text)

    def test_strict_entities_and_invalid_numeric_references(self):
        text = '&amp;#34;Hi&#34; &eacute; &#xFF0C; &notebook; &#0; &#xD800; &#99999999;'
        expected = '"Hi" é ， &notebook; &#0; &#xD800; &#99999999;'
        self.assertEqual(self.cleaner.clean(text)[0], expected)
        self.assertEqual(self.cleaner.clean(expected)[0], expected)
        self.assertEqual(self.cleaner.clean('&lt;3 &lt; 5 &gt; 2')[0], '<3 < 5 > 2')

    def test_safe_attributes_and_malformed_text(self):
        text = '<P style="color:red">good</P> <B>case</B> <bracket>literal</bracket> <b=3>keep'
        self.assertEqual(self.cleaner.clean(text)[0], 'good\ncase <bracket>literal</bracket> <b=3>keep')

    def test_controls_preserve_boundaries_and_paragraphs(self):
        text = '\ufeffone\u200btwo\x00three\r\n\r\n\r\n four\t five '
        self.assertEqual(self.cleaner.clean(text)[0], 'one two three\n\nfour five')

    def test_query_metadata_labels_and_review_order(self):
        reviews = [{'text': f'not<br />bad {i}', 'timestamp': 100+i, 'rating': i,
                    'verified_purchase': True, 'helpful_vote': 7} for i in range(5)]
        original = [{'query_id':'q1', 'item_id':'p1', 'category_path':['c'], 'reviews':reviews}]
        cleaned, stats = clean_rows(original, 'train_gold', self.cleaner)
        validate_preservation(original, cleaned, 'train_gold')
        self.assertEqual(stats['changed_rows'], 1)
        self.assertEqual(stats['changed_reviews'], 5)
        self.assertEqual([r['text'] for r in cleaned[0]['reviews']], [f'not\nbad {i}' for i in range(5)])
        self.assertEqual(original[0]['reviews'][0]['text'], 'not<br />bad 0')
        cleaned[0]['reviews'][0]['timestamp'] = -1
        with self.assertRaises(ValueError):
            validate_preservation(original, cleaned, 'train_gold')

    def test_empty_reviews_rejected_catalog_empty_fields_allowed(self):
        row = {'query_id':'q1','reviews':[{'text':'<br />'} for _ in range(5)]}
        with self.assertRaises(ValueError):
            clean_rows([row], 'test_queries', self.cleaner)
        catalog = [{'item_id':'p1', 'title':'Case', 'store':'None', 'features':'', 'description':'<p></p>'}]
        cleaned, stats = clean_rows(catalog, 'catalog', self.cleaner)
        validate_preservation(catalog, cleaned, 'catalog')
        self.assertEqual(cleaned[0]['store'], 'None')
        self.assertEqual(stats['fields']['description']['nonempty_to_empty'], 1)


if __name__ == '__main__':
    unittest.main()
