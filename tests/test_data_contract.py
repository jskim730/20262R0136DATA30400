"""Canonical provenance and stale-cache guards, without real training data."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from review_matching.data.contract import policy_fingerprint, preprocessing_config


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


if __name__=='__main__':
    unittest.main()
