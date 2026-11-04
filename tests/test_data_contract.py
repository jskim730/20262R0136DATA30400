"""Canonical provenance and stale-cache guards, without real training data."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from review_matching.data_contract import policy_fingerprint,preprocessing_config
from review_matching.ltr_data import require_current_cache,resolve_encoder_config


class DataContractTests(unittest.TestCase):
    def test_policy_does_not_depend_on_output_or_batch_paths(self):
        import copy
        config=preprocessing_config()
        relocated=copy.deepcopy(config)
        relocated['output_dir']='data/another'
        relocated['tokenizer_cleaning']['tokenizer_dir']='cache/another'
        relocated['tokenizer_cleaning']['batch_size']=7
        self.assertEqual(policy_fingerprint(config),policy_fingerprint(relocated))
        relocated['catalog_cleaning']['minimum_duplicate_characters']+=1
        self.assertNotEqual(policy_fingerprint(config),policy_fingerprint(relocated))

    def test_raw_and_mismatched_cache_rejected_before_training(self):
        with self.assertRaisesRegex(ValueError,'Legacy cache'):
            require_current_cache({'dataset':'train_gold'})
        expected={'policy_name':'review_matching_clean','policy_sha256':'a','source_sha256':{'catalog':'new'}}
        with patch('review_matching.ltr_data.current_data_identity',return_value=expected):
            require_current_cache({'input_data':expected})
            with self.assertRaisesRegex(ValueError,'differs'):
                require_current_cache({'input_data':{'source_sha256':{'catalog':'raw'}}})

    def test_missing_processed_encoder_is_actionable(self):
        with self.assertRaisesRegex(ValueError,'scripts/encode.py'):
            resolve_encoder_config({'encoder_run':'runs/nonexistent_processed_encoder','encoder_manifest':'encoder_artifacts.json'})


if __name__=='__main__':
    unittest.main()
