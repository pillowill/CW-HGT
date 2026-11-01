# -*- coding: utf-8 -*-
"""Check whether the similarity (kNN) blocks contain the k *least* similar edges.

The corrected builder offers two variants:

* ``cosine_knn_edges``       - cosine top-k (the default used by every experiment)
* ``legacy_noise_knn_edges`` - top-k **plus** the k least similar (only via ``--knn_noise``)

This script recomputes the top-k edge set from the features and compares it with
the edges actually present in the graph the experiments trained on, for each
node type, and prints whether any "farthest neighbour" edge is present.

Run from a directory that has ./dataset/ ::

    python <repo>/code/experiments/check_knn.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from experiments.cli import take_argv  # noqa: E402

REAL_ARGV = take_argv()

from experiments.data import load_dataset  # noqa: E402
from knn_graphs import cosine_knn_edges, legacy_noise_knn_edges  # noqa: E402

BLOCK_ETYPE = {"lnc": ("lnc", "l_l", "lnc"),
               "mi": ("mi", "m_m", "mi"),
               "stress": ("stress", "s_s", "stress")}


def edges_of(hg, etype):
    src, dst = hg.edges(etype=etype)
    return set(zip(src.cpu().numpy().tolist(), dst.cpu().numpy().tolist()))


def main():
    ds = load_dataset()
    k = int(ds.args.kNN)
    print(f"k = {k}, knn_noise flag = {bool(getattr(ds.args, 'knn_noise', False))}")

    for ntype, etype in BLOCK_ETYPE.items():
        n = ds.num_nodes[ntype]
        actual = edges_of(ds.hg, etype)
        clean = cosine_knn_edges(ds.features[ntype], k)
        clean_set = set(zip(clean[0].tolist(), clean[1].tolist()))
        noisy = legacy_noise_knn_edges(ds.features[ntype], k)
        noisy_set = set(zip(noisy[0].tolist(), noisy[1].tolist()))

        farthest_only = noisy_set - clean_set
        print(f"\n[{ntype}] nodes={n} k={k}")
        print(f"  edges in the training graph : {len(actual)}")
        print(f"  pure cosine top-k edges     : {len(clean_set)}  "
              f"(== n*k = {n * k})")
        print(f"  top-k + farthest variant    : {len(noisy_set)}  "
              f"(+{len(farthest_only)} extra 'least similar' edges)")
        print(f"  graph == pure top-k         : {actual == clean_set}")
        print(f"  farthest-only edges present : {len(actual & farthest_only)}")
        if actual != clean_set:
            print(f"  missing from graph          : {len(clean_set - actual)}")
            print(f"  unexpected in graph         : {len(actual - clean_set)}")

    # cross-check with what the runner actually configured
    from experiments.runner import RunConfig

    print("\nRunConfig defaults used by every experiment:")
    cfg = RunConfig()
    print(f"  knn_noise = {cfg.knn_noise}  |  noise_level = {cfg.noise_level}")


if __name__ == "__main__":
    main()
