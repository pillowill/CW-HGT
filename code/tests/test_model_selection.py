"""Tests for the stopping boundary and actual outer-holdout membership."""
import unittest
import numpy as np
from experiments.early_stopping import EarlyStopping
from experiments.splits import build_protocol_b, build_protocol_b_final, build_fixed_811


class TestStopping(unittest.TestCase):
    def test_fixed_811_counts_and_disjoint_negative_pools(self):
        pairs = np.array([(i, i % 5) for i in range(252)])
        record = build_fixed_811(pairs, 252, 50)[0]
        self.assertEqual([len(record[k]) for k in ['train', 'val', 'test']], [202, 25, 25])
        self.assertEqual(len(set(record['train']) | set(record['val']) | set(record['test'])), 252)
        positives = set(map(tuple, pairs))
        pools = [set(map(tuple, record[k])) for k in ['train_neg', 'val_neg', 'test_neg']]
        self.assertFalse(any(pool & positives for pool in pools))
        self.assertFalse(pools[0] & pools[1] or pools[0] & pools[2] or pools[1] & pools[2])
        again = build_fixed_811(pairs, 252, 50)[0]
        for key in ['train', 'val', 'test', 'train_neg', 'val_neg', 'test_neg']:
            np.testing.assert_array_equal(record[key], again[key])

    def test_stops_after_twenty_non_improving_epochs(self):
        s = EarlyStopping(20)
        self.assertTrue(s.update(1, 0.5))
        for epoch in range(2, 21):
            self.assertFalse(s.update(epoch, 0.5))
            self.assertEqual(s.stopped_epoch, 0)
        s.update(21, 0.5)
        self.assertEqual(s.stopped_epoch, 21)
        self.assertFalse(s.update(22, 0.1))
        self.assertEqual(s.best_epoch, 1)

    def test_improvement_resets_patience(self):
        s = EarlyStopping(2)
        for epoch, value in enumerate([1.0, 1.1, 0.9, 0.95, 0.95], 1):
            s.update(epoch, value)
        self.assertEqual((s.best_epoch, s.stopped_epoch), (3, 5))

    def test_nonfinite_loss_does_not_become_best(self):
        s = EarlyStopping(2)
        s.update(1, 1.0)
        s.update(2, float('nan'))
        s.update(3, float('inf'))
        self.assertEqual((s.best_epoch, s.stopped_epoch), (1, 3))

    def test_final_protocol_scores_the_original_outer_holdout(self):
        pairs = np.array([(i, i % 5) for i in range(100)])
        historical = build_protocol_b(pairs, 100, 20)
        final = build_protocol_b_final(pairs, 100, 20)[0]
        np.testing.assert_array_equal(final['test'], historical[0]['test_independent'])
        self.assertEqual(len(final['test']), 20)
        self.assertEqual(len(set(final['test']) & set(final['train'])), 0)
        for a, b in [('train_neg', 'val_neg'), ('train_neg', 'test_neg'),
                     ('val_neg', 'test_neg')]:
            self.assertFalse(set(map(tuple, final[a])) & set(map(tuple, final[b])))


if __name__ == '__main__':
    unittest.main()
