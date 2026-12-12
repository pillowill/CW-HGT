# -*- coding: utf-8 -*-
"""
@Time ： 2024/6/5 15:19
@Auth ： He Yu
@File ：CausalWalk.py
@IDE ：PyCharm

Causal walk sampling over the lncRNA-miRNA-stress graph.

Pipeline (unchanged in spirit, corrected in detail):

    G_train --Louvain--> Y --inverse-conditional weighting--> w
            --Node2Vec bias--> alpha --greedy walk--> paths

The numerical core lives in ``causal_core.py`` so that it can be unit-tested
without DGL; this module only adapts it to the graph/DGL world and adds the two
random-walk baselines used in the ablation.

Corrections carried over from the code review (see ``CHANGES.md``):

* community labels are re-encoded to ``1..C`` (:func:`causal_core.encode_labels`);
* the walk no longer re-selects a random start node when it hits an isolated
  node - the path simply ends there;
* ``walk_length`` means *number of nodes* for CW, RW and Node2Vec alike, and the
  duplicated start node that used to be prepended to DGL walks is gone;
* DGL's ``-1`` end-of-walk padding is clipped instead of forwarded downstream.
"""
import numpy as np
import dgl
import torch.nn as nn
from dgl.sampling import node2vec_random_walk, random_walk

import causal_core
from causal_core import build_walk_adjacency, encode_labels, num_classes, walk_sequence


def _traces_to_array(result):
    """``dgl.sampling.random_walk`` returns ``(traces, eids)`` in DGL >= 1.0."""
    if isinstance(result, tuple):
        result = result[0]
    return result.numpy()


def _clip_negative(walks):
    """Cut every DGL trace at its first ``-1`` (walk could not be continued)."""
    paths = []
    for row in np.asarray(walks):
        path = []
        for value in row:
            value = int(value)
            if value < 0:
                break
            path.append(value)
        paths.append(path)
    return paths


class RandomWalk(object):
    """Uniform random walk baseline (``walk_type='RW'``)."""

    def __init__(self, adj, n_nodes, walk_length, start_nodes=None, multi_n=1):
        self.adj = adj
        self.n_nodes = n_nodes
        # The manuscript uses all nodes; baselines share the same start set.
        self.start_nodes = (list(range(n_nodes)) if start_nodes is None
                            else [int(n) for n in start_nodes])
        self.walk_length = int(walk_length)
        self.multi_n = int(multi_n)
        if self.multi_n < 1:
            raise ValueError('multi_n must be positive')
        src, dst = np.nonzero(adj)
        self.g = dgl.graph((src, dst), num_nodes=self.n_nodes)

    def random_walks(self):
        # DGL returns `length + 1` nodes per trace, start node included, so a
        # `walk_length`-node path needs `walk_length - 1` transitions.  The old
        # code asked for `walk_length` and then prepended the start node again,
        # which made RW paths one node longer than CW paths.
        steps = max(0, self.walk_length - 1)
        starts = np.repeat(self.start_nodes, self.multi_n).tolist()
        walks = _traces_to_array(random_walk(self.g, starts, length=steps))
        paths = _clip_negative(walks)
        walks_dict = {node: paths[i*self.multi_n:(i+1)*self.multi_n]
                      for i,node in enumerate(self.start_nodes)}
        if self.multi_n == 1:
            walks_dict = {node: bundle[0] for node,bundle in walks_dict.items()}
        return paths, walks_dict


class N2V_RandomWalk(object):
    """Node2Vec-biased random walk baseline (``walk_type='N2VRW'``)."""

    def __init__(self, adj, n_nodes, p, q, walk_length, start_nodes=None, multi_n=1):
        self.adj = adj
        self.n_nodes = n_nodes
        self.start_nodes = (list(range(n_nodes)) if start_nodes is None
                            else [int(n) for n in start_nodes])
        self.p = p
        self.q = q
        self.walk_length = int(walk_length)
        self.multi_n = int(multi_n)
        if self.multi_n < 1:
            raise ValueError('multi_n must be positive')
        src, dst = np.nonzero(adj)
        self.g = dgl.graph((src, dst), num_nodes=self.n_nodes)

    def node2vec_random_walks(self):
        # node2vec_random_walk delegates to random_walk, so its `walk_length`
        # argument is the number of TRANSITIONS and the trace has one node more.
        # A `walk_length`-node path therefore needs `walk_length - 1` steps; the
        # old code passed `walk_length` and prepended the start node again.
        steps = max(0, self.walk_length - 1)
        starts = np.repeat(self.start_nodes, self.multi_n).tolist()
        walks = _traces_to_array(
            node2vec_random_walk(self.g, starts, self.p, self.q, steps)
        )
        paths = _clip_negative(walks)
        walks_dict = {node: paths[i*self.multi_n:(i+1)*self.multi_n]
                      for i,node in enumerate(self.start_nodes)}
        if self.multi_n == 1:
            walks_dict = {node: bundle[0] for node,bundle in walks_dict.items()}
        return paths, walks_dict


class CausalWalk(object):
    """Causal walk: one path per start node.

    ``start_nodes=None`` follows the manuscript: one walk per graph node.
    An explicit subset is retained for historical comparisons. The walk itself
    is unconstrained - it may use every relation block - and the subgraph is the
    set of consecutive path edges; the model later splices the *complete* l_s and
    m_s blocks onto that subgraph.

    ``weight_mode`` and ``selection`` are the two components the revision
    experiments toggle (E3); the defaults are the proposed CW.
    """

    # number of worker processes used by ``multi_causal_path``
    n_workers = 1

    def __init__(self, net, con, p=1, q=1, walk_length=100, smoothing=1.0,
                 weight_mode="inverse_conditional", selection="greedy", seed=None,
                 start_nodes=None, epsilon=0.1, top_p=0.9, target_bonus=1.0,
                 target_nodes=None, labels=None, edge_weights=None):
        self._net = net
        self._walk_length = int(walk_length)
        self.p = p
        self.q = q
        self.con = np.asarray(con)
        self.smoothing = float(smoothing)
        self.weight_mode = str(weight_mode)
        self.selection = str(selection)
        self.rng = np.random.default_rng(seed)
        self.num_node = self._net.shape[0]
        self.start_nodes = (list(range(self.num_node)) if start_nodes is None
                            else [int(n) for n in start_nodes])
        self.epsilon = float(epsilon)
        self.top_p = float(top_p)
        self.target_bonus = float(target_bonus)
        self.target_mask = None
        if target_nodes is not None:
            self.target_mask = np.zeros(self.num_node, dtype=bool)
            self.target_mask[[int(n) for n in target_nodes]] = True
        # Community labels are a PRE-TREATMENT variable (protocol §2.1): the
        # paired arms of an IG-CW intervention must share one frozen Y, so an
        # explicit label vector is used verbatim.  ``labels=None`` keeps the
        # historical behaviour (Louvain on this arm's graph) and is
        # bit-identical to the audited pipeline.
        if labels is None:
            self.Y = self.get_community_labels(self._net)
        else:
            self.Y = encode_labels(labels)
        self.num_classes = num_classes(self.Y)
        # Per-edge walk weights for weight_mode='edge_effects' (IG-CW arm);
        # keys are (u, v) in the packed node indexing.  Ignored otherwise.
        self.edge_weights = None if edge_weights is None else dict(edge_weights)
        self.neighbor_table = {
            i: np.nonzero(self._net[i])[0].astype(np.int64) for i in range(self.num_node)
        }

    @staticmethod
    def get_community_labels(adj):
        """Louvain communities on the training graph, re-encoded to ``1..C``.

        Louvain returns 0-based ids; the frequency table behind the weight used
        ``label - 1`` indexing, so id 0 was silently mapped to the last row.

        ``sknetwork`` changed what ``Louvain.fit_transform`` returns: older
        releases return the label vector, while 0.31 returns the membership
        matrix (``n_nodes x n_communities``).  ``labels_`` is used as the
        fallback so the same call works with both.
        """
        from sknetwork.clustering import Louvain

        louvain = Louvain()
        result = louvain.fit_transform(adj)
        if hasattr(result, "toarray"):  # sparse membership matrix (sknetwork >= 0.31)
            result = result.toarray()
        result = np.ravel(np.asarray(result, dtype=np.float64))
        if result.size != adj.shape[0]:
            result = np.ravel(np.asarray(louvain.labels_))
        if result.size != adj.shape[0]:
            raise RuntimeError(
                f"Louvain returned {result.size} labels for {adj.shape[0]} nodes"
            )
        return encode_labels(result)

    def causal_walk(self, start_node, return_weights=False):
        """One path from ``start_node`` (may be shorter than ``walk_length``).

        With ``return_weights=True`` it also returns ``[(u, v, w), ...]``, the
        per-step causal weight of the chosen node normalised by that step's mean.
        """
        return walk_sequence(
            start_node,
            self.neighbor_table,
            self.Y,
            self.con,
            self.p,
            self.q,
            self._walk_length,
            smoothing=self.smoothing,
            weight_mode=self.weight_mode,
            selection=self.selection,
            rng=self.rng,
            epsilon=self.epsilon,
            top_p=self.top_p,
            target_mask=self.target_mask,
            target_bonus=self.target_bonus,
            return_weights=return_weights,
            edge_weights=self.edge_weights,
        )

    def causal_path(self):
        return {i: self.causal_walk(i) for i in self.start_nodes}

    def single_causal_path(self, node_index, rewalk_num):
        paths, weights = [], {}
        for _ in range(int(rewalk_num)):
            path, steps = self.causal_walk(node_index, return_weights=True)
            paths.append(path)
            for u, v, w in steps:
                weights[(u, v)] = max(weights.get((u, v), 0.0), float(w))
        return node_index, (paths, weights)

    def multi_causal_path(self, rewalk_num):
        """``multi_n`` paths per start node (one per lncRNA by default).

        Sequential by default: a walk costs microseconds per node, and a process
        pool on Windows re-imports this module in every worker for no measurable
        gain.  ``n_workers > 1`` restores the pool for large graphs.
        """
        if self.n_workers > 1:
            import multiprocessing

            with multiprocessing.Pool(processes=self.n_workers) as pool:
                results = pool.starmap(
                    self.single_causal_path,
                    [(i, rewalk_num) for i in self.start_nodes],
                )
            paths = {node_index: walks for node_index, (walks, _) in results}
            weights = {}
            for _, (_, step_weights) in results:
                for key, value in step_weights.items():
                    weights[key] = max(weights.get(key, 0.0), value)
            return paths, weights

        paths, weights = {}, {}
        for start in self.start_nodes:
            start_paths, step_weights = [], {}
            for _ in range(int(rewalk_num)):
                path, steps = self.causal_walk(start, return_weights=True)
                start_paths.append(path)
                for u, v, w in steps:
                    step_weights[(u, v)] = max(step_weights.get((u, v), 0.0), float(w))
            paths[start] = start_paths
            for key, value in step_weights.items():
                weights[key] = max(weights.get(key, 0.0), value)
        return paths, weights


class MultiCausalWalk(nn.Module):
    def __init__(self, p, q, walk_length, window_size, multi_n=1, smoothing=1.0,
                 backend="python", n_workers=1, weight_mode="inverse_conditional",
                 selection="greedy", seed=None, start_nodes=None, epsilon=0.1,
                 top_p=0.9, target_bonus=1.0, target_nodes=None,
                 labels=None, edge_weights=None):
        super(MultiCausalWalk, self).__init__()
        self.p = p
        self.q = q
        self.walk_length = int(walk_length)
        self.window_size = window_size
        self.multi_n = int(multi_n)
        self.smoothing = float(smoothing)
        self.backend = backend
        self.n_workers = int(n_workers)
        self.weight_mode = weight_mode
        self.selection = selection
        self.seed = seed
        self.start_nodes = start_nodes
        self.epsilon = float(epsilon)
        self.top_p = float(top_p)
        self.target_bonus = float(target_bonus)
        self.target_nodes = target_nodes
        # Frozen pre-treatment labels / per-edge weights (IG-CW arms).
        self.labels = labels
        self.edge_weights = None if edge_weights is None else dict(edge_weights)
        # filled by forward(): per-edge causal weight of the sampled paths
        self.last_edge_weights = {}

    def forward(self, adj, Con_Us):
        causal_core.set_backend(self.backend)
        c_walker = CausalWalk(adj, Con_Us, self.p, self.q,
                              walk_length=self.walk_length, smoothing=self.smoothing,
                              weight_mode=self.weight_mode, selection=self.selection,
                              seed=self.seed, start_nodes=self.start_nodes,
                              epsilon=self.epsilon, top_p=self.top_p,
                              target_bonus=self.target_bonus,
                              target_nodes=self.target_nodes,
                              labels=self.labels,
                              edge_weights=self.edge_weights)
        c_walker.n_workers = self.n_workers
        multi_paths, edge_weights = c_walker.multi_causal_path(self.multi_n)
        self.last_edge_weights = edge_weights
        multi_walks = list(multi_paths.values())
        return multi_walks, multi_paths


def walks_to_adjacency(walks, adj, symmetrize=False):
    """Expose :func:`causal_core.build_walk_adjacency` under a walk-shaped name."""
    return build_walk_adjacency(walks, adj, symmetrize=symmetrize)


if __name__ == "__main__":
    from bulit_graphs import lnc_mi_stress_graphs

    data = lnc_mi_stress_graphs.MYdataset()
    hg = data[0]
    node_feats = hg.ndata["h"]
    print("lnc", tuple(node_feats["lnc"].shape),
          "mi", tuple(node_feats["mi"].shape),
          "stress", tuple(node_feats["stress"].shape))
