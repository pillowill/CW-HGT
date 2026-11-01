# -*- coding: utf-8 -*-
"""Unit tests for ``causal_core`` (no DGL, no torch, no dataset needed).

Run from the repository root::

    python -m unittest discover -s code/tests -t code -v
"""
import unittest

import numpy as np

import causal_core as cc


class TestEncodeLabels(unittest.TestCase):
    def test_zero_based_becomes_one_based(self):
        self.assertEqual(cc.encode_labels([0, 0, 1, 2, 2, 2]).tolist(), [1, 1, 2, 3, 3, 3])

    def test_non_contiguous_ids_are_compacted(self):
        labels = cc.encode_labels([7, 7, 42, 100])
        self.assertEqual(labels.tolist(), [1, 1, 2, 3])
        self.assertEqual(cc.num_classes(labels), 3)

    def test_empty(self):
        self.assertEqual(cc.num_classes(cc.encode_labels([])), 0)

    def test_dtype_is_integer(self):
        self.assertTrue(np.issubdtype(cc.encode_labels([0, 1]).dtype, np.integer))


class TestCommunityWeights(unittest.TestCase):
    def test_hand_computed(self):
        # labels: node10=1, node11=1, node12=2 ; contexts: 1, 2, 1
        # counts = [[1, 1], [1, 0]], column sums = [2, 1], C = 2, s = 1
        #   p(0|0) = 2/4 = 0.5     p(0|1) = 2/3
        #   p(1|0) = 2/4 = 0.5     p(1|1) = 1/3
        #   w = 1 / (3 * p)
        w = cc.community_weights([10, 11, 12], [1, 1, 2], [1, 2, 1])
        self.assertAlmostEqual(w[10], 1.0 / (3 * 0.5))
        self.assertAlmostEqual(w[11], 1.0 / (3 * (2.0 / 3.0)))
        self.assertAlmostEqual(w[12], 1.0 / (3 * 0.5))

    def test_keys_follow_input_order(self):
        nodes = [5, 3, 9, 1]
        w = cc.community_weights(nodes, [1, 2, 1, 2], [1, 1, 2, 2])
        self.assertEqual(list(w.keys()), nodes)

    def test_no_dependence_on_label_magnitude(self):
        """Relabelling communities must not change any weight.

        The old formula multiplied by the integer community id, so a community
        labelled 5 received five times the weight of one labelled 1.
        """
        nodes = [0, 1, 2, 3, 4, 5]
        labels = [1, 1, 2, 2, 3, 3]
        contexts = [1, 2, 1, 2, 1, 2]
        base = cc.community_weights(nodes, labels, contexts)

        relabelled = [11, 11, 3, 3, 77, 77]
        other = cc.community_weights(nodes, relabelled, contexts)
        for node in nodes:
            self.assertAlmostEqual(base[node], other[node])

    def test_smoothing_prevents_division_by_zero(self):
        # community 2 never co-occurs with context 2 -> the (2, 2) cell is empty
        nodes = [0, 1, 2]
        labels = [1, 1, 2]
        contexts = [1, 1, 2]
        w = cc.community_weights(nodes, labels, contexts, smoothing=1.0)
        self.assertTrue(all(np.isfinite(v) for v in w.values()))
        self.assertTrue(all(v > 0 for v in w.values()))

    def test_empty_input(self):
        self.assertEqual(cc.community_weights([], [], []), {})

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            cc.community_weights([0, 1], [1], [1, 2])


class TestTransitionScores(unittest.TestCase):
    def test_product_not_sum(self):
        """score = bias * weight; no additive +1 offset."""
        neighbor_table = {0: [1]}
        weights = {1: 2.0, 5: 1.0}
        neighbors, scores = cc.transition_scores(neighbor_table, 4, 3, weights, prev_node=0)
        self.assertEqual(neighbors, [1, 5])
        # node 1 is adjacent to 0 -> bias 1
        self.assertAlmostEqual(scores[0], 2.0)
        # node 5 is not adjacent -> bias 1/q
        self.assertAlmostEqual(scores[1], 1.0 / 3.0)

    def test_return_edge_bias(self):
        neighbors, scores = cc.transition_scores({7: []}, 4, 3, {7: 3.0}, prev_node=7)
        self.assertEqual(neighbors, [7])
        self.assertAlmostEqual(scores[0], 3.0 * 0.25)

    def test_first_step_bias_is_one(self):
        _, scores = cc.transition_scores({}, 4, 3, {1: 1.5, 2: 2.5}, prev_node=None)
        np.testing.assert_allclose(scores, [1.5, 2.5])

    def test_alignment_with_candidate_order(self):
        """scores[i] must belong to neighbors[i] for an arbitrarily ordered dict."""
        weights = {8: 1.0, 3: 2.0, 11: 4.0}
        neighbors, scores = cc.transition_scores({0: set()}, 4, 3, weights, prev_node=0)
        self.assertEqual(neighbors, [8, 3, 11])
        np.testing.assert_allclose(scores, [1.0 / 3.0, 2.0 / 3.0, 4.0 / 3.0])

    def test_empty(self):
        neighbors, scores = cc.transition_scores({}, 4, 3, {}, prev_node=0)
        self.assertEqual(neighbors, [])
        self.assertEqual(scores.size, 0)

    def test_greedy_picks_argmax(self):
        weights = {1: 1.0, 2: 5.0, 3: 2.0}
        self.assertEqual(cc.greedy_next({0: []}, 4, 3, weights, prev_node=0), 2)

    def test_greedy_ties_resolve_to_first(self):
        weights = {9: 1.0, 4: 1.0}
        self.assertEqual(cc.greedy_next({0: []}, 4, 3, weights, prev_node=0), 9)


class TestWalkSequence(unittest.TestCase):
    def setUp(self):
        self.adj = np.zeros((3, 3))
        self.adj[0, 1] = 1
        self.adj[1, 2] = 1
        self.neighbor_table = {0: [1], 1: [2], 2: []}
        self.labels = np.array([1, 1, 1])
        self.contexts = np.array([1, 1, 1])

    def test_walk_length_counts_nodes(self):
        walk = cc.walk_sequence(0, self.neighbor_table, self.labels, self.contexts, 4, 3, 2)
        self.assertEqual(len(walk), 2)

    def test_stops_at_isolated_node_instead_of_restarting(self):
        """A path that reaches a dead end ends there and keeps its own start."""
        walk = cc.walk_sequence(0, self.neighbor_table, self.labels, self.contexts, 4, 3, 10)
        self.assertEqual(walk, [0, 1, 2])
        self.assertEqual(walk[0], 0)

    def test_isolated_start(self):
        walk = cc.walk_sequence(2, self.neighbor_table, self.labels, self.contexts, 4, 3, 5)
        self.assertEqual(walk, [2])

    def test_deterministic(self):
        first = cc.walk_sequence(0, self.neighbor_table, self.labels, self.contexts, 4, 3, 10)
        second = cc.walk_sequence(0, self.neighbor_table, self.labels, self.contexts, 4, 3, 10)
        self.assertEqual(first, second)

    def test_zero_length(self):
        self.assertEqual(cc.walk_sequence(0, self.neighbor_table, self.labels, self.contexts, 4, 3, 0), [])


class TestWalkAdjacency(unittest.TestCase):
    def setUp(self):
        self.adj = np.zeros((5, 5))
        for u, v in [(0, 1), (1, 2), (2, 3), (0, 2), (0, 3)]:
            self.adj[u, v] = 1

    def test_consecutive_edges_only(self):
        """Path 0->1->2->3 must not become the star 0->{1,2,3}."""
        cus = cc.build_walk_adjacency([[0, 1, 2, 3]], self.adj)
        self.assertEqual(int(cus[0, 1]), 1)
        self.assertEqual(int(cus[1, 2]), 1)
        self.assertEqual(int(cus[2, 3]), 1)
        # the old implementation created exactly these two edges
        self.assertEqual(int(cus[0, 2]), 0)
        self.assertEqual(int(cus[0, 3]), 0)

    def test_edges_absent_from_the_original_graph_are_dropped(self):
        adj = np.zeros((4, 4))
        adj[0, 1] = 1
        adj[1, 2] = 1
        adj[2, 3] = 0  # 2->3 does not exist
        cus = cc.build_walk_adjacency([[0, 1, 2, 3]], adj)
        self.assertEqual(int(cus.sum()), 2)
        self.assertEqual(int(cus[2, 3]), 0)

    def test_symmetrize_option(self):
        sym = cc.build_walk_adjacency([[0, 1, 2]], self.adj, symmetrize=True)
        self.assertEqual(int(sym[1, 0]), 1)
        self.assertEqual(int(sym[2, 1]), 1)

    def test_accepts_random_walk_array_with_padding(self):
        walks = np.array([[0, 1, 2, -1], [1, 2, -1, -1]])
        cus = cc.build_walk_adjacency(walks, self.adj)
        expected = {(0, 1), (1, 2)}
        got = {(int(u), int(v)) for u, v in zip(*np.nonzero(cus))}
        self.assertEqual(got, expected)

    def test_accepts_multi_walk_bundles(self):
        multi = [[[0, 1, 2]], [[1, 2, 3]]]  # list of per-node path bundles
        cus = cc.build_walk_adjacency(multi, self.adj)
        got = {(int(u), int(v)) for u, v in zip(*np.nonzero(cus))}
        self.assertEqual(got, {(0, 1), (1, 2), (2, 3)})

    def test_accepts_dict_of_paths(self):
        cus = cc.build_walk_adjacency({0: [0, 1, 2]}, self.adj)
        got = {(int(u), int(v)) for u, v in zip(*np.nonzero(cus))}
        self.assertEqual(got, {(0, 1), (1, 2)})

    def test_none_input(self):
        cus = cc.build_walk_adjacency(None, self.adj)
        self.assertEqual(int(cus.sum()), 0)


class TestPerturbFeatures(unittest.TestCase):
    def test_none_is_identity(self):
        X = np.array([[0.35, -0.72], [1.0, 0.0]])
        out = cc.perturb_features(X, [True, True], mode="none")
        np.testing.assert_array_equal(out, X)

    def test_continuous_values_are_actually_changed(self):
        """The old 0/1 flip was a no-op for values other than 0 and 1."""
        X = np.array([[0.35, -0.72, 2.5], [0.1, 0.2, 0.3]])
        out = cc.perturb_features(X, [True, True], mode="dropout", drop_rate=1.0, seed=0)
        np.testing.assert_array_equal(out, np.zeros_like(X))

    def test_rows_outside_the_mask_are_untouched(self):
        X = np.array([[0.35, -0.72], [0.1, 0.2]])
        out = cc.perturb_features(X, [False, True], mode="dropout", drop_rate=1.0, seed=0)
        np.testing.assert_array_equal(out[0], X[0])
        np.testing.assert_array_equal(out[1], np.zeros(2))

    def test_mask_is_drawn_per_row(self):
        """Rows must not share one stale observation mask."""
        X = np.tile(np.linspace(0.01, 0.64, 64), (2, 1))
        out = cc.perturb_features(X, [True, True], mode="dropout", drop_rate=0.5, seed=3)
        self.assertFalse(np.array_equal(out[0], out[1]))

    def test_dtype_preserved(self):
        X = np.ones((3, 2), dtype=np.float32)
        out = cc.perturb_features(X, [True, True, True], mode="gaussian", seed=0)
        self.assertEqual(out.dtype, np.float32)

    def test_gaussian_touches_only_the_mask(self):
        X = np.linspace(0.1, 1.0, 20).reshape(10, 2)
        mask = np.zeros(10, dtype=bool)
        mask[3] = True
        out = cc.perturb_features(X, mask, mode="gaussian", noise_scale=1.0, seed=1)
        untouched = np.ones(10, dtype=bool)
        untouched[3] = False
        np.testing.assert_array_equal(out[untouched], X[untouched])
        self.assertFalse(np.array_equal(out[3], X[3]))

    def test_invalid_mode(self):
        with self.assertRaises(ValueError):
            cc.perturb_features(np.zeros((2, 2)), [True, True], mode="binary-flip")

    def test_wrong_mask_length(self):
        with self.assertRaises(ValueError):
            cc.perturb_features(np.zeros((2, 2)), [True], mode="dropout")


class TestContexts(unittest.TestCase):
    def _star_graph(self):
        adj = np.zeros((6, 6))
        adj[0, 1:] = 1
        for i in range(1, 6):
            adj[i, 0] = 1
            adj[i, i] = 1
        return adj

    def test_structural_is_deterministic_and_skips_perturbation(self):
        adj = self._star_graph()
        a, mask_a = cc.make_contexts(adj, mode="structural", seed=0)
        b, mask_b = cc.make_contexts(adj, mode="structural", seed=999)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(mask_a.any())
        self.assertFalse(mask_b.any())
        self.assertGreaterEqual(int(a.min()), 1)

    def test_perturb_mode_flags_exactly_u1(self):
        adj = self._star_graph()
        contexts, mask = cc.make_contexts(adj, mode="perturb", seed=5)
        np.testing.assert_array_equal(mask, contexts == 1)
        self.assertEqual(set(contexts.tolist()), {1, 2})

    def test_perturb_context_matches_original_seeded_flags_without_global_rng_change(self):
        adj = self._star_graph()
        np.random.seed(42)
        expected_next = np.random.random()
        np.random.seed(42)
        contexts, _ = cc.make_contexts(adj, mode="perturb", seed=3047)
        np.testing.assert_array_equal(contexts, np.random.RandomState(3047).randint(1, 3, 6))
        self.assertEqual(np.random.random(), expected_next)

    def test_random_mode_never_perturbs(self):
        adj = self._star_graph()
        contexts, mask = cc.make_contexts(adj, mode="random", seed=5)
        self.assertFalse(mask.any())
        self.assertEqual(set(contexts.tolist()), {1, 2})

    def test_invalid_mode(self):
        with self.assertRaises(ValueError):
            cc.make_contexts(np.zeros((3, 3)), mode="causal")


class TestBackend(unittest.TestCase):
    def test_python_backend_is_default(self):
        self.assertEqual(cc.set_backend("python"), "python")
        self.assertEqual(cc.get_backend(), "python")

    def test_unknown_backend(self):
        with self.assertRaises(ValueError):
            cc.set_backend("numpy-ufunc")


if __name__ == "__main__":
    unittest.main()
