# -*- coding: utf-8 -*-
"""Describe exactly what the CW walk traverses, where it starts, and how the
subgraph is assembled into the graph used for message passing.

Mirrors the model code path:
  * starts = one walk per graph node (the paper protocol, ``--walk_start_type all``);
  * the walk may use every relation block of the packed adjacency;
  * the CW subgraph keeps only consecutive path edges;
  * ``build_custom_graph`` then splices the **complete** l_s and m_s blocks on top.

Run from a directory that has ./dataset/ ::

    python <repo>/code/experiments/describe_walk.py
"""
from __future__ import annotations

import os
import sys
from collections import Counter

import numpy as np

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from experiments.cli import take_argv  # noqa: E402

REAL_ARGV = take_argv()

from experiments.data import load_dataset  # noqa: E402
from experiments import splits as split_lib  # noqa: E402
from causal_core import build_walk_adjacency, make_contexts  # noqa: E402
from CausalWalk import CausalWalk  # noqa: E402

NODE_TYPES = ("lnc", "mi", "stress")


def node_type(index, blocks):
    for name, (lo, hi) in blocks.items():
        if lo <= index < hi:
            return name
    return "?"


def edge_type(u, v, blocks):
    return f"{node_type(u, blocks)}->{node_type(v, blocks)}"


def block_composition(matrix, blocks):
    out = Counter()
    for rname, (r0, r1) in blocks.items():
        for cname, (c0, c1) in blocks.items():
            out[f"{rname}->{cname}"] = int((matrix[r0:r1, c0:c1] != 0).sum())
    return out


def main():
    ds = load_dataset()
    blocks = ds.block

    candidates = [os.path.join(CODE_DIR, "..", "..", "..", "splits"),
                  os.path.join(CODE_DIR, "..", "..", "splits"),
                  os.path.join(CODE_DIR, "..", "splits")]
    splits_root = next((path for path in candidates
                        if os.path.isfile(os.path.join(path, "A_1x10fold", "manifest.json"))), candidates[0])
    folds = split_lib.load(splits_root, "A_1x10fold")[1]
    train_pairs = ds.ls_pairs[folds[0]["train"]]
    from experiments.runner import build_task_graph

    hg = build_task_graph(ds, train_pairs)
    adj = ds.data.get_adj(hg)
    n_lnc = ds.num_nodes["lnc"]
    walk_length = 5

    print("== 1. adjacency the walk runs on ==")
    print(f"   packed adjacency {adj.shape}, non-zero {int((adj != 0).sum())}")
    for ntype, (lo, hi) in blocks.items():
        print(f"   node block {ntype:7s} [{lo}, {hi}) = {hi - lo} nodes")
    print("   relation blocks (row type -> column type):")
    for etype in hg.canonical_etypes:
        print(f"     {etype[1]:4s}  {etype[0]:6s} -> {etype[2]:6s}  edges={hg.num_edges(etype):5d}")

    contexts, _ = make_contexts(adj, mode="structural", seed=3047)
    start_nodes = list(range(n_lnc))  # one walk per lncRNA, as in the paper
    walker = CausalWalk(adj, contexts, p=4, q=3, walk_length=walk_length,
                        start_nodes=start_nodes)
    multi = walker.multi_causal_path(1)

    print("\n== 2. walk starts ==")
    starts = Counter(node_type(i, blocks) for i in multi)
    print(f"   one walk per lncRNA: {len(multi)} paths, starts by node type: {dict(starts)}")

    print("\n== 3. steps actually taken ==")
    step_types = Counter()
    reach = Counter()
    path_lengths = []
    for start, bundles in multi.items():
        path = bundles[0]
        path_lengths.append(len(path))
        reach.update(node_type(node, blocks) for node in path)
        for u, v in zip(path[:-1], path[1:]):
            step_types[edge_type(u, v, blocks)] += 1

    print(f"   walk_length={walk_length} -> nodes per path: "
          f"min {min(path_lengths)}, max {max(path_lengths)}, mean {np.mean(path_lengths):.2f}")
    print(f"   node-type visits along the paths: {dict(reach)}")
    print("   step relation types:")
    for key, count in step_types.most_common():
        print(f"     {key:16s} {count:5d}")

    cus = build_walk_adjacency(list(multi.values()), adj)
    cw_blocks = block_composition(cus, blocks)
    print("\n== 4. CW subgraph (consecutive path edges) ==")
    print(f"   edges {int((cus != 0).sum())}")
    for key, count in cw_blocks.items():
        if count:
            print(f"     {key:16s} {count:5d}")

    # what build_custom_graph actually feeds the HGT
    n_mi, n_stress = ds.num_nodes["mi"], ds.num_nodes["stress"]
    msg = np.zeros_like(cus)
    msg[:n_lnc, :n_lnc] = cus[:n_lnc, :n_lnc]                      # l_l  <- CW
    msg[:n_lnc, n_lnc:n_lnc + n_mi] = cus[:n_lnc, n_lnc:n_lnc + n_mi]  # l_m <- CW
    msg[n_lnc:n_lnc + n_mi, n_lnc:n_lnc + n_mi] = cus[n_lnc:n_lnc + n_mi, n_lnc:n_lnc + n_mi]  # m_m <- CW
    msg[n_lnc + n_mi:, n_lnc + n_mi:] = cus[n_lnc + n_mi:, n_lnc + n_mi:]  # s_s <- CW
    msg[:n_lnc, n_lnc + n_mi:] = adj[:n_lnc, n_lnc + n_mi:]        # l_s  <- FULL
    msg[n_lnc:n_lnc + n_mi, n_lnc + n_mi:] = adj[n_lnc:n_lnc + n_mi, n_lnc + n_mi:]  # m_s <- FULL

    print("\n== 5. graph actually used for HGT message passing ==")
    print(f"   edges {int((msg != 0).sum())}  (four CW blocks + complete l_s and m_s)")
    for key, count in block_composition(msg, blocks).items():
        if count:
            print(f"     {key:16s} {count:5d}")
    print("   l_s: "
          f"{int((msg[:n_lnc, n_lnc + n_mi:] != 0).sum())} of "
          f"{int((adj[:n_lnc, n_lnc + n_mi:] != 0).sum())} training edges kept")
    print("   m_s: "
          f"{int((msg[n_lnc:n_lnc + n_mi, n_lnc + n_mi:] != 0).sum())} of "
          f"{int((adj[n_lnc:n_lnc + n_mi, n_lnc + n_mi:] != 0).sum())} edges kept")


if __name__ == "__main__":
    main()
