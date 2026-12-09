"""Semantic preservation edge cases, synthetic text only."""

import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from review_matching.data.catalog_cleaning import CatalogCleaner, normalized


class CatalogCleaningTests(unittest.TestCase):
    def setUp(self):
        self.cleaner = CatalogCleaner(json.loads((Path(__file__).resolve().parents[1]/"configs/preprocessing.json").read_text(encoding="utf-8"))["catalog_cleaning"])

    def test_exact_field_preserved_once_and_no_input_mutation(self):
        row = {"item_id":"x","title":"★ Case","store":"Brand", "features":"Red 12.5 mm case.","description":"Red 12.5 mm case."}
        result,events,trace,_ = self.cleaner.clean(row)
        self.assertEqual(result['description'],'')
        self.assertEqual(result['features'],row['features'])
        self.assertNotEqual(row['description'],'')
        self.assertEqual(events['duplicate_units_removed'],1)
        self.assertEqual(trace['duplicates'][0]['unit'],'whole_field')
        self.assertEqual(self.cleaner.clean(result)[0],result)

    def test_cross_field_sentences_keep_unique_content_and_boundaries(self):
        f = 'Fits model A-12. Capacity is 12.5 ounces. Do not submerge.'
        d = 'Fits model A-12. Color is blue. Do not submerge.'
        result,evidence = self.cleaner.deduplicate(f,d)
        self.assertEqual(result,'Color is blue.')
        self.assertEqual(len(evidence),2)
        for event in evidence:
            a,b = event['description_span']; c,e = event['feature_span']
            self.assertEqual(normalized(d[a:b]),normalized(f[c:e]))

    def test_near_duplicates_numbers_negation_and_case_stay(self):
        f = 'Fits model A-12. Capacity is 12.5 oz. It is waterproof.'
        d = 'Fits model A-13. Capacity is 13.5 oz. It is not waterproof. fits model A-12.'
        self.assertEqual(self.cleaner.deduplicate(f,d),(d,[]))
        self.assertEqual(self.cleaner.deduplicate('Waterproof','Waterproof except at seams.'),('Waterproof except at seams.',[]))

    def test_whitespace_exact_paragraph_and_abbreviation_protection(self):
        f = 'Made in USA.\nWorks with e.g. Model A. Capacity is 12.5 oz.'
        d = 'Made  in USA.\nUnique detail remains.'
        self.assertEqual(self.cleaner.deduplicate(f,d)[0],'Unique detail remains.')
        text = 'A. Smith uses e.g. Model Alpha. It weighs 12.5 oz. More text.'
        units = [text[a:b] for a,b in self.cleaner.sentences(text,0,len(text))]
        self.assertEqual(units[0],'A. Smith uses e.g. Model Alpha.')
        self.assertIn('12.5 oz.',units[-1])

    def test_checklist_headings_and_selectors(self):
        text = '✅ Waterproof design ✔️ Durable metal body'
        result,events,trace = self.cleaner.remove_markers(text)
        self.assertEqual(result,'Waterproof design Durable metal body')
        self.assertEqual(events['marker_codepoints_removed'],2)
        self.assertEqual(events['variation_selectors_removed'],1)
        self.assertEqual(len(trace),2)

    def test_ambiguous_emoji_values_and_units_remain(self):
        text = 'Rating ★★★★★; heart ♥; ⚠ 5V; size 3×5 mm ±1 °C; waterproof: ✓; 2 ✓ 3; emoji 👩‍💻'
        self.assertEqual(self.cleaner.remove_markers(text)[0],text)
        self.assertEqual(self.cleaner.remove_markers('Capacity ✓ 12 oz')[0],'Capacity ✓ 12 oz')
        self.assertEqual(self.cleaner.remove_markers('Status ✔ Valid')[0],'Status ✔ Valid')
        self.assertEqual(self.cleaner.remove_markers('✅')[0],'✅')

    def test_standalone_ornaments_keep_other_content(self):
        self.assertEqual(self.cleaner.remove_markers('✨✨✨\nUseful text.')[0],'Useful text.')
        self.assertEqual(self.cleaner.remove_markers('✨✨✨')[0],'✨✨✨')
        self.assertEqual(self.cleaner.remove_markers('Pattern ✨✨✨ shown')[0],'Pattern ✨✨✨ shown')


if __name__ == '__main__':
    unittest.main()
