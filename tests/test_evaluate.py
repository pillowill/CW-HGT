import unittest
import numpy as np
from evaluate import ranking, evaluate


class Metrics(unittest.TestCase):
    def test_tied_scores(self):
        np.testing.assert_allclose(ranking(np.ones(2), np.ones(3)), [.5, .4])

    def test_threshold_and_positive_weighting(self):
        # Thresholds 1 and 3 both give validation F1=2/3. Only 1 accepts all test positives.
        scores = np.array([[3, 1], [1, 2], [2, 3], [2, 0], [0, 0], [1, 0]])
        split = dict(V=[[0,0],[1,0]], VN=[[2,0],[3,0]], E=[[2,0],[3,0],[0,1]],
                     EN=[[4,0],[4,1],[5,1]], pool=[[5,0],[1,1]])
        metrics = evaluate(scores, {k: np.array(v) for k,v in split.items()})
        np.testing.assert_allclose(metrics, [1,1,1,2/3])
