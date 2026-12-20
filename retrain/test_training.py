"""CPU regression checks for the frozen-input training interface."""
import unittest
from types import SimpleNamespace
from run import jobs
from variants import configure, suites, torch, np


class TrainingTests(unittest.TestCase):
    def test_schedule(self):
        for suite, count in [('cv', 30), ('cold', 9), ('loso', 48), ('ratio', 960), ('noise', 540)]:
            args = SimpleNamespace(suite=suite, folds=None, arms=None, seeds=[3047, 3048, 3049])
            self.assertEqual(len(set(jobs(args))), count)

    def test_decoder_and_seed(self):
        model = configure('CW', 3047, 'cv/01')[0].eval()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 1988842)
        ref = configure('Full', 3047, 'cv/01')[0]
        for p, q in zip(model.parameters(), ref.parameters()):
            self.assertTrue(torch.equal(p, q))
        a, b = torch.randn(2, 128), torch.randn(2, 128)
        logits = model.decode({'lnc': a, 'stress': b}, torch.tensor([[0, 0], [1, 1]]))
        expected = model.predictor.net(torch.cat([a + b, a * b, a, b], 1)).flatten()
        torch.testing.assert_close(logits, expected)

    def test_fold_controls(self):
        for suite in suites:
            args = SimpleNamespace(suite=suite, folds=[1], arms=None, seeds=[3047])
            for arm, seed, split in jobs(args):
                with self.subTest(arm=arm, split=split):
                    _, data, z, _, neg, loss = configure(arm, seed, split)
                    self.assertTrue(data.validate())
                    forbidden = np.vstack([z[k] for k in ('T', 'V', 'E', 'VN', 'EN')])
                    self.assertFalse(set(map(tuple, forbidden)).intersection(map(tuple, z[neg])))
                    value = loss(torch.zeros(len(z['T'])), torch.zeros(len(z[neg])))
                    self.assertTrue(torch.isfinite(value))


if __name__ == '__main__':
    unittest.main()
