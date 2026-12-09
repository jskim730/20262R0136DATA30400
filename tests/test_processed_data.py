"""Derived input tampering, metadata preservation and actual BM25 routing."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from review_matching.common.io import file_sha256
from review_matching.data.processed import ProcessedSource
from review_matching.retrieval.bm25 import BM25Config
from review_matching.retrieval.bm25_run import run_bm25


class ProcessedDataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.directory = self.root / 'processed'
        self.directory.mkdir()
        catalog = [{'item_id':f'p{i}', 'title':f'token{i}', 'store':'', 'features':'', 'description':''}
                   for i in range(12)]
        reviews = [{'text':'token3<br>good', 'timestamp':i, 'rating':5} for i in range(5)]
        self.original = {'catalog':catalog,
                         'train_gold':[{'query_id':'q0', 'item_id':'p3', 'category_path':'unused', 'reviews':reviews}],
                         'test_queries':[{'query_id':'t0', 'reviews':reviews}]}
        self.cleaned = json.loads(json.dumps(self.original))
        for name in ('train_gold','test_queries'):
            for review in self.cleaned[name][0]['reviews']:
                review['text'] = 'token3\ngood'
        self.manifest = {'schema_version':1, 'policy_name':'review_matching_clean', 'files':[]}
        for name, rows in self.cleaned.items():
            path = self.directory / (name + '.json')
            path.write_text(json.dumps(rows), encoding='utf-8')
            self.manifest['files'].append({'path':path.name, 'bytes':path.stat().st_size,
                                          'sha256':file_sha256(path), 'source_sha256':'raw-digest', 'rows':len(rows)})
        self.write_manifest()

    def write_manifest(self):
        path = self.directory / 'manifest.json'
        path.write_text(json.dumps(self.manifest), encoding='utf-8')
        self.manifest_digest = file_sha256(path)

    def test_verified_processed_data_reaches_shared_bm25(self):
        with patch('review_matching.data.processed.load_raw_source', side_effect=lambda name:(self.original[name],'raw-digest')):
            source = ProcessedSource(self.directory, self.manifest_digest)
            self.assertEqual(source('train_gold')[0][0]['reviews'][0]['text'], 'token3\ngood')
            with patch('review_matching.retrieval.bm25_run.project_path', return_value=self.root / 'runs'):
                output = run_bm25(BM25Config(top_k=10), datasets=('train_gold',), limit=None,
                                  run_id='clean', processed_dir=self.directory,
                                  processed_manifest_sha256=self.manifest_digest)
        summary = json.loads((output / 'summary.json').read_text())
        self.assertEqual(summary['input_condition'], 'processed')
        self.assertEqual(summary['datasets']['train_gold']['metrics']['recall@10'], 1.)
        self.assertEqual(summary['processed_data']['manifest_sha256'], self.manifest_digest)
        self.assertNotEqual(summary['catalog_source_sha256'], 'raw-digest')
        self.assertFalse((output / 'bm25_submission.csv').exists())

    def test_manifest_and_file_tampering_rejected(self):
        with self.assertRaises(ValueError):
            ProcessedSource(self.directory, '0'*64)
        source = ProcessedSource(self.directory, self.manifest_digest)
        path = self.directory / 'catalog.json'
        with path.open('a',encoding='utf-8') as stream:
            stream.write('\n')
        with self.assertRaises(ValueError):
            source('catalog')

    def test_unknown_policy_rejected(self):
        self.manifest['policy_name']='unsupported_policy'
        self.write_manifest()
        with self.assertRaises(ValueError):
            ProcessedSource(self.directory,self.manifest_digest)

    def test_no_raw_fallback_when_processed_default_missing(self):
        with patch('review_matching.data.processed.project_path',return_value=self.root/'missing'), \
             patch('review_matching.data.processed.load_raw_source') as raw:
            with self.assertRaises(FileNotFoundError):
                ProcessedSource()
            raw.assert_not_called()

    def test_hash_valid_metadata_change_and_missing_pin_rejected(self):
        path = self.directory / 'train_gold.json'
        rows = self.cleaned['train_gold']
        rows[0]['reviews'][0]['timestamp'] = -1
        path.write_text(json.dumps(rows),encoding='utf-8')
        entry = next(e for e in self.manifest['files'] if e['path']==path.name)
        entry.update(bytes=path.stat().st_size,sha256=file_sha256(path))
        self.write_manifest()
        with patch('review_matching.data.processed.load_raw_source', side_effect=lambda name:(self.original[name],'raw-digest')):
            with self.assertRaises(ValueError):
                ProcessedSource(self.directory,self.manifest_digest)('train_gold')
        with self.assertRaises(ValueError):
            run_bm25(BM25Config(),processed_dir=self.directory)


if __name__ == '__main__':
    unittest.main()
