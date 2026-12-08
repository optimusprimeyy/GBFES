"""Check paper-cohort coverage and saved score/index alignment."""
import json
from pathlib import Path
import unittest
import numpy as np
from utils.data import validate_split

ROOT = Path(__file__).resolve().parents[1]

class ArchivedRecordTests(unittest.TestCase):
    def test_saved_splits_and_scores(self):
        config = json.loads((ROOT/'gbfes_fixed_params.json').read_text())
        experiment = ROOT/'results/paper28'
        count = 0
        for dataset in config['datasets']:
            for seed in config['split_seeds']:
                folder = experiment/dataset/f'seed{seed}'
                split = json.loads((folder/'split.json').read_text())
                self.assertTrue(validate_split(split))
                for method in config['methods']:
                    with np.load(folder/method/'scores.npz', allow_pickle=False) as scores:
                        np.testing.assert_array_equal(scores['original_indices'], split['test_indices'])
                        np.testing.assert_array_equal(scores['labels'], split['labels'])
                        self.assertEqual(len(scores['scores']), len(split['labels']))
                    count += 1
        self.assertEqual(count, 924)

if __name__ == '__main__':
    unittest.main()
