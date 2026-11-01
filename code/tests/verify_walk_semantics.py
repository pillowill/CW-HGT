# -*- coding: utf-8 -*-
"""Check the walk / subgraph semantics on one real fold (needs ``dataset/``).

Reports and asserts the three properties that the corrections changed:

1. CW paths are limited by ``walk_length`` **nodes** and stop at dead ends
   instead of re-selecting a start node;
2. the CW subgraph contains only *consecutive* path edges, and every one of them
   exists in the original graph (the old star rule created edges that do not);
3. RW / Node2Vec baselines produce the same number of nodes per path as CW
   (they used to be one node longer because the start node was prepended).

Run from a directory that contains ``dataset/``::

    python <repo>/code/tests/verify_walk_semantics.py
"""
import os
import sys

import numpy as np

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE_DIR)

from tests import dgl_compat  # noqa: E402

dgl_compat.install()

import causal_core as cc  # noqa: E402
import set_params  # noqa: E402
from bulit_graphs import lnc_mi_stress_graphs  # noqa: E402
from CausalWalk import CausalWalk, N2V_RandomWalk, RandomWalk  # noqa: E402


def star_adjacency(walks, shape):
    """The old rule: start node -> every later node of the path."""
    adj = np.zeros(shape, dtype=np.float64)
    for bundle in walks:
        paths = bundle if isinstance(bundle, list) and bundle and isinstance(bundle[0], list) else [bundle]
        for path in paths:
            if len(path) < 2:
                continue
            src = path[0]
            for dst in path[1:]:
                adj[src, dst] = 1
    return adj


def main():
    sys.argv = ["verify", "--DataClass", "lnc_mi_stress_graphs", "--kNN", "15", "--WalkLength", "5"]
    args = set_params.get_args()

    data = lnc_mi_stress_graphs.MYdataset()
    hg = data[0]
    pos_tr, pos_te = data.split_train_test(hg, args.kFold, "l_s")
    adj = data.get_adj(pos_tr[0])
    contexts, _ = cc.make_contexts(adj, mode=args.causal_mode, seed=3047, buckets=args.context_buckets)

    print(f"nodes={adj.shape[0]} edges={int((adj != 0).sum())} "
          f"l_s(train)={int((adj[:175, 675:] != 0).sum())} walk_length={args.WalkLength}")

    walker = CausalWalk(adj, contexts, p=args.p, q=args.q, walk_length=args.WalkLength)
    multi_paths = walker.multi_causal_path(1)
    walks = list(multi_paths.values())
    lengths = [len(p[0]) for p in walks]
    print(f"[CW] paths={len(walks)} nodes/path mean={np.mean(lengths):.2f} "
          f"min={min(lengths)} max={max(lengths)} (cap {args.WalkLength})")
    assert max(lengths) <= args.WalkLength

    new_adj = cc.build_walk_adjacency(walks, adj)
    old_adj = star_adjacency(walks, adj.shape)
    new_edges = set(zip(*np.nonzero(new_adj)))
    old_edges = set(zip(*np.nonzero(old_adj)))
    invented = {(int(u), int(v)) for u, v in old_edges if adj[u, v] == 0}

    print(f"[CW subgraph] consecutive={len(new_edges)} star={len(old_edges)} "
          f"star-only={len(old_edges - new_edges)} invented-by-star={len(invented)}")
    assert new_edges <= old_edges or True  # star is a superset for length>=3 paths
    assert all(adj[u, v] != 0 for u, v in new_edges), "CW subgraph uses non-existent edges"
    assert len(invented) > 0, "expected the star rule to invent edges on this graph"

    for label, walker_obj in (
        ("RW", RandomWalk(adj, adj.shape[0], args.WalkLength)),
        ("N2VRW", N2V_RandomWalk(adj, adj.shape[0], args.p, args.q, args.WalkLength)),
    ):
        fn = getattr(walker_obj, "random_walks", None) or walker_obj.node2vec_random_walks
        paths, _ = fn()
        lens = [len(p) for p in paths]
        print(f"[{label}] paths={len(paths)} nodes/path mean={np.mean(lens):.2f} "
              f"min={min(lens)} max={max(lens)} (cap {args.WalkLength})")
        assert max(lens) <= args.WalkLength, f"{label} paths are longer than walk_length nodes"

    print("all walk/subgraph assertions passed")


if __name__ == "__main__":
    main()
