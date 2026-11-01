# -*- coding: utf-8 -*-
"""Run one fold of each new component to verify the items 1-4 / 7 wiring.

Not an experiment: 20 epochs, one fold, prints the subgraph size, the edge-weight
statistics and the accuracy so that a broken wiring is obvious immediately.
"""
from __future__ import annotations

import os
import sys

import numpy as np

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from experiments.cli import take_argv  # noqa: E402

REAL_ARGV = take_argv()

from experiments import splits as split_lib  # noqa: E402
from experiments.data import load_dataset  # noqa: E402
from experiments.runner import RunConfig, run_fold  # noqa: E402

COMMON = dict(epochs=20, neg_ratio=1)

VARIANTS = {
    "baseline_cw": dict(walk_type="CW"),
    "item1_edge_weights": dict(walk_type="CW", edge_weight_mode="causal"),
    "item2_multi5": dict(walk_type="CW", multi_walk=5),
    "item3_epsilon": dict(walk_type="CW", selection="epsilon_greedy", epsilon=0.2),
    "item3_top_p": dict(walk_type="CW", selection="top_p", top_p=0.9),
    "item4_target": dict(walk_type="CW", walk_target="stress", target_bonus=3.0),
    "item7_budget": dict(walk_type="CW", subgraph_budget=340),
    "all_combined": dict(walk_type="CW", edge_weight_mode="causal", multi_walk=3,
                         selection="epsilon_greedy", epsilon=0.2,
                         walk_target="stress", target_bonus=3.0, subgraph_budget=340),
    "rw_budget": dict(walk_type="RW", subgraph_budget=340),
    "n2v_budget": dict(walk_type="N2VRW", subgraph_budget=340),
}


def main():
    ds = load_dataset()
    candidates = [os.path.join(CODE_DIR, "..", "..", "..", "splits"),
                  os.path.join(CODE_DIR, "..", "..", "splits")]
    root = next((p for p in candidates
                 if os.path.isfile(os.path.join(p, "A_1x10fold", "manifest.json"))), candidates[0])
    folds = split_lib.load(root, "A_1x10fold")[1]
    split = folds[0]

    for name, overrides in VARIANTS.items():
        cfg = RunConfig(tag=name, **COMMON, **overrides)
        record = run_fold(ds, cfg, split)
        sub = record["subgraph"]
        print(f"{name:20s} auc={record['test']['auc']:.4f} "
              f"cw_edges={sub.get('cw_edges')} "
              f"l_s={sub.get('cw_edges_l_s')} l_m={sub.get('cw_edges_l_m')} "
              f"mm={sub.get('cw_edges_m_m')} ss={sub.get('cw_edges_s_s')}")


if __name__ == "__main__":
    main()
