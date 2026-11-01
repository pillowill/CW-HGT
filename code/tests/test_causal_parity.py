# -*- coding: utf-8 -*-
"""Parity tests: compiled ``c_utils`` vs the pure-Python reference.

Skipped when the extension is not built.  Build it first::

    cd code && python setup.py build_ext --inplace

The point of these tests is that the optional Cython accelerator must produce
bit-comparable numbers to ``causal_core``; if the two ever drift apart, the walk
that produced a reported result becomes ambiguous.

Run from the repository root::

    python -m unittest discover -s code/tests -t code -v
"""
import unittest

import numpy as np

import causal_core as cc

try:  # optional accelerator
    import c_utils
except Exception:  # pragma: no cover - depends on the local build
    c_utils = None

# A prebuilt ``c_utils.cp311-win_amd64.pyd`` is committed in the repository.  It
# was compiled from the *old* .pyx and therefore exposes neither
# ``community_weights`` nor ``transition_scores``.  Importing it succeeds, which
# is exactly the trap the rebuild note in CHANGES.md warns about, so treat it as
# "not built" rather than failing the parity assertions.
_CU_STALE = c_utils is not None and not (
    hasattr(c_utils, "community_weights") and hasattr(c_utils, "transition_scores")
)
_SKIP_REASON = (
    "compiled c_utils is missing the corrected API (stale prebuilt .pyd); "
    "rebuild with `cd code && python setup.py build_ext --inplace`"
)


def _toy_problem(seed=0, n_nodes=40, n_steps=6):
    """Random directed graph + labels + contexts."""
    rng = np.random.default_rng(seed)
    adj = (rng.random((n_nodes, n_nodes)) < 0.12).astype(np.float64)
    np.fill_diagonal(adj, 1.0)
    labels = cc.encode_labels(rng.integers(0, 5, n_nodes))
    contexts = rng.integers(1, 4, n_nodes).astype(np.int64)
    neighbor_table = {i: np.nonzero(adj[i])[0].astype(np.int64) for i in range(n_nodes)}
    return adj, labels, contexts, neighbor_table


class TestStaleExtensionGuard(unittest.TestCase):
    """The backend switch must refuse a stale extension instead of using it."""

    def test_stale_or_missing_extension_raises(self):
        if c_utils is not None and not _CU_STALE:
            self.skipTest("c_utils is correctly built; the guard is covered by the parity tests")
        with self.assertRaises(ImportError):
            cc.set_backend("cython")
        self.assertEqual(cc.get_backend(), "python")


@unittest.skipIf(c_utils is None, "c_utils is not built (python setup.py build_ext --inplace)")
@unittest.skipIf(_CU_STALE, _SKIP_REASON)
class TestCythonParity(unittest.TestCase):
    def test_exposes_corrected_api(self):
        self.assertTrue(hasattr(c_utils, "community_weights"))
        self.assertTrue(hasattr(c_utils, "transition_scores"))

    def test_community_weights_match(self):
        adj, labels, contexts, neighbor_table = _toy_problem()
        for node in range(0, 40, 7):
            candidates = [int(c) for c in neighbor_table[node]]
            if not candidates:
                continue
            ref = cc.community_weights(candidates, labels[candidates], contexts[candidates])
            got = c_utils.community_weights(
                np.asarray(candidates, dtype=np.int64),
                np.asarray(labels[candidates], dtype=np.int64),
                np.asarray(contexts[candidates], dtype=np.int64),
                1.0,
            )
            self.assertEqual(list(got.keys()), list(ref.keys()))
            for key in ref:
                self.assertAlmostEqual(ref[key], got[key], places=12)

    def test_transition_scores_match(self):
        adj, labels, contexts, neighbor_table = _toy_problem(seed=1)
        weights = cc.community_weights([1, 2, 3], labels[[1, 2, 3]], contexts[[1, 2, 3]])
        for prev in (None, 0, 5):
            ref_n, ref_s = cc.transition_scores(neighbor_table, 4.0, 3.0, weights, prev)
            got_n, got_s = c_utils.transition_scores(neighbor_table, 4.0, 3.0, weights, prev)
            self.assertEqual(ref_n, list(got_n))
            np.testing.assert_allclose(ref_s, np.asarray(got_s), rtol=0, atol=1e-12)

    def test_walk_sequence_identical_under_both_backends(self):
        adj, labels, contexts, neighbor_table = _toy_problem(seed=2)
        walks = {}
        for backend in ("python", "cython"):
            cc.set_backend(backend)
            try:
                walks[backend] = [
                    cc.walk_sequence(node, neighbor_table, labels, contexts, 4, 3, 6)
                    for node in range(40)
                ]
            finally:
                cc.set_backend("python")
        self.assertEqual(walks["python"], walks["cython"])


if __name__ == "__main__":
    unittest.main()
