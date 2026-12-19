"""Check the raw-to-final stage order and metadata with synthetic examples."""

from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from review_matching.data.pipeline import Preprocessor
from review_matching.data.tokenizer import load_tokenizer


class RawPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root=Path(__file__).resolve().parents[1]
        cls.config=json.loads((root/'configs/preprocessing.json').read_text(encoding='utf-8'))
        try:
            tokenizer=load_tokenizer(cls.config['tokenizer_cleaning'])
        except FileNotFoundError as error:
            raise unittest.SkipTest(f"{error} (needs network once)")
        cls.processor=Preprocessor(cls.config,tokenizer)

    def test_raw_catalog_composes_html_dedup_and_units_in_order(self):
        raw=[{'item_id':'p0','title':'Thermometer 25℃','store':'Brand',
              'features':'<p>✅ Waterproof design.</p><p>Capacity is 5㎜.</p>',
              'description':'Waterproof design. Color is blue.'}]
        saved=deepcopy(raw)
        with patch('pathlib.Path.read_text',side_effect=AssertionError('No intermediate files allowed')):
            final,stats,audit=self.processor.apply(raw,'catalog')
        self.assertEqual(raw,saved)
        self.assertEqual(final,[{'item_id':'p0','title':'Thermometer 25 °C','store':'Brand',
                                'features':'Waterproof design.\n\nCapacity is 5 mm .',
                                'description':'Color is blue.'}])
        self.assertEqual(stats['changed_rows_raw_to_final'],1)
        self.assertEqual(len(audit['catalog_stage']),1)
        self.assertTrue(audit['normalized'])

    def test_queries_keep_five_review_order_labels_and_metadata(self):
        text='good😀quality &amp; durable<br/>25℃'
        for name in ('train_gold','test_queries'):
            row={'query_id':'q0','reviews':[{'text':text,'timestamp':i,'rating':5.0} for i in range(5)]}
            if name=='train_gold':
                row.update(item_id='p0',category_path='unused')
            raw=[row]; saved=deepcopy(raw)
            first,stats,audit=self.processor.apply(raw,name)
            second,_,_=self.processor.apply(raw,name)
            self.assertEqual(raw,saved)
            self.assertEqual(first,second)
            self.assertEqual([r['text'] for r in first[0]['reviews']],['good 😀 quality & durable\n25 °C']*5)
            self.assertEqual([r['timestamp'] for r in first[0]['reviews']],list(range(5)))
            self.assertEqual(first[0].keys(),row.keys())
            self.assertEqual(stats['basic']['changed_reviews'],5)
            self.assertEqual(audit['catalog_stage'],[])

    def test_unknown_dataset_rejected(self):
        with self.assertRaises(ValueError):
            self.processor.apply([{}],'unsupported')


if __name__=='__main__':
    unittest.main()
