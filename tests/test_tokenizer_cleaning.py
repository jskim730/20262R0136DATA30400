"""Real pinned tokenizer checks, with synthetic strings only."""

import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from review_matching.data.tokenizer import load_tokenizer, process_texts
from review_matching.data.tokenizer_cleaning import UnkCleaner, unknown_stats


class TokenizerCleaningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        cls.config = json.loads((root/"configs/preprocessing.json").read_text(encoding="utf-8"))["tokenizer_cleaning"]
        try:
            cls.tokenizer = load_tokenizer(cls.config)
        except FileNotFoundError as error:
            raise unittest.SkipTest(f"{error} (needs network once)")
        cls.cleaner = UnkCleaner(cls.tokenizer,cls.config)

    def test_unit_normalization_preserves_numeric_value_and_unit(self):
        for original,expected in (("25℃","25 °C"),("77℉","77 °F"),("5㎜","5 mm"),("3㎡","3 m²")):
            with self.subTest(original=original):
                result,trace = self.cleaner.clean(original)
                self.assertEqual(result,expected)
                self.assertTrue(trace)
                self.assertNotIn(self.tokenizer.unk_token_id,self.tokenizer.encode(result,add_special_tokens=False))

    def test_preserve_valid_units_case_numbers_negation_and_identifiers(self):
        text = 'Brand® A-12 NOT compatible with A-13; 5µm ±1 °C; 3×5 mm.'
        self.assertEqual(self.cleaner.clean(text),(text,[]))

    def test_bracket_and_typographic_letters(self):
        self.assertEqual(self.cleaner.clean('【Waterproof】')[0],'[Waterproof]')
        self.assertEqual(self.cleaner.clean('𝗕𝗼𝗹𝗱')[0],'Bold')
        self.assertEqual(self.cleaner.clean('Ａ１２')[0],'A12')

    def test_fraction_value_is_not_deleted(self):
        self.assertEqual(self.cleaner.clean('2⅖ inches')[0],'2 2/5 inches')

    def test_ambiguous_emoji_kept_and_words_rescued(self):
        text = 'good😀quality'
        result,_ = self.cleaner.clean(text)
        self.assertEqual(result,'good 😀 quality')
        encoded = self.tokenizer(result,add_special_tokens=False,return_offsets_mapping=True)
        stats = unknown_stats(result,encoded['input_ids'],encoded['offset_mapping'],self.tokenizer.unk_token_id)
        self.assertEqual(stats['alphanumeric_characters_under_unk'],0)
        self.assertIn('good',self.tokenizer.tokenize(result))
        self.assertIn('quality',self.tokenizer.tokenize(result))

    def test_graphemes_and_emoji_only_reviews_preserved(self):
        for emoji in ('👩‍💻','👍🏽','❤️','😀'):
            self.assertEqual(self.cleaner.clean(emoji)[0],emoji)
            result,_ = self.cleaner.clean('good'+emoji+'quality')
            self.assertEqual(result,'good '+emoji+' quality')

    def test_symbol_only_runs_do_not_gain_artificial_unk_tokens(self):
        for text in ('😀😀😀','👍🏽👍🏽','Wow 😀😀😀'):
            self.assertEqual(self.cleaner.clean(text)[0],text)
        text='good😀😁quality'
        result,_=self.cleaner.clean(text)
        self.assertEqual(result,'good 😀😁 quality')
        self.assertEqual(self.tokenizer.encode(result,add_special_tokens=False).count(self.tokenizer.unk_token_id),1)

    def test_decoration_and_value_context_differ(self):
        self.assertEqual(self.cleaner.clean('✅Premium quality')[0],'Premium quality')
        self.assertEqual(self.cleaner.clean('Waterproof:✔')[0],'Waterproof:✔')
        self.assertEqual(self.cleaner.clean('Capacity ✓ 12 oz')[0],'Capacity ✓ 12 oz')
        self.assertEqual(self.cleaner.clean('✅')[0],'✅')

    def test_composed_brackets_and_marker_chains_are_idempotent(self):
        for text in ('✔️〖Premium quality〗','✔✅Premium quality','✔［Premium quality］'):
            first,_ = self.cleaner.clean(text)
            self.assertNotIn('✔',first)
            self.assertNotIn('✅',first)
            self.assertEqual(self.cleaner.clean(first)[0],first)

    def test_unknown_words_and_long_ascii_preserved(self):
        for text in ('a'*101,'𐐀','A-'+('z'*110)):
            self.assertEqual(self.cleaner.clean(text)[0],text)

    def test_idempotence_and_batch_metrics(self):
        originals=['25℃','【good😀quality】','👍🏽','token', 'a'*101]
        results,stats,audit=process_texts(originals,self.cleaner,self.config)
        self.assertEqual(stats['counts']['changed_texts'],2)
        self.assertEqual(len(audit),2)
        self.assertLess(stats['after']['alphanumeric_characters_under_unk'],stats['before']['alphanumeric_characters_under_unk'])
        for result in results:
            self.assertEqual(self.cleaner.clean(result)[0],result)


if __name__ == '__main__':
    unittest.main()
