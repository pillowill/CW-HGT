# -*- coding: utf-8 -*-
"""E3b - component study for the four walk upgrades (items 1-4) under an equal
edge budget (item 7).

Every walk-based variant is capped to ``--budget`` edges of the CW subgraph, so a
method cannot win by keeping more edges.  HGT (no walk) is the un-pruned
reference and Random-Pruning is the equal-size random control.

Components
    item1  edge_weight_mode=causal   causal weight enters HGT attention as a bias
    item2  multi_walk=N              N paths per lncRNA (only meaningful together
                                     with a stochastic selection: greedy is
                                     deterministic, so 5 identical walks add nothing)
    item3  selection=epsilon_greedy  exploration instead of pure argmax
    item4  walk_target=stress        steer the walk to the prediction target
    item7  subgraph_budget=B         equal edge budget for every variant

Usage::

    python code/experiments/run_components.py --out ../results --folds 10 --epochs 200
"""
from __future__ import annotations

import argparse
import json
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
from experiments.runner import RunConfig, run_fold, summarize, write_records  # noqa: E402

BUDGET = 340

VARIANTS = {
    # references
    "HGT": dict(walk_type=None, subgraph_budget=0),
    "Random-Pruning-HGT": dict(walk_type="CW", subgraph="random_prune"),
    # baselines at the same budget
    "RW-HGT": dict(walk_type="RW"),
    "N2VRW-HGT": dict(walk_type="N2VRW"),
    "Greedy-N2V-HGT": dict(walk_type="CW", weight_mode="uniform", selection="greedy"),
    # CW and its upgrades
    "CW-HGT": dict(walk_type="CW"),
    "CW+edgeW": dict(walk_type="CW", edge_weight_mode="causal"),
    "CW+epsilon": dict(walk_type="CW", selection="epsilon_greedy", epsilon=0.2),
    "CW+target": dict(walk_type="CW", walk_target="stress", target_bonus=3.0),
    "CW+multi3": dict(walk_type="CW", multi_walk=3, selection="epsilon_greedy", epsilon=0.2),
    "CW+all": dict(walk_type="CW", edge_weight_mode="causal", multi_walk=3,
                   selection="epsilon_greedy", epsilon=0.2,
                   walk_target="stress", target_bonus=3.0),
}

ORDER = ["HGT", "Random-Pruning-HGT", "RW-HGT", "N2VRW-HGT", "Greedy-N2V-HGT",
         "CW-HGT", "CW+edgeW", "CW+epsilon", "CW+target", "CW+multi3", "CW+all"]


def parse(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", default="../splits")
    parser.add_argument("--out", default="../results")
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--budget", type=int, default=BUDGET)
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--merge-from", nargs="*", default=None,
                        help="merge these already-written e3b_components.jsonl files "
                             "instead of training (parallel streams)")
    return parser.parse_args(argv[1:])


def load_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main():
    args = parse(REAL_ARGV)

    if args.merge_from:
        records = [record for path in args.merge_from for record in load_jsonl(path)]
        results = {}
        for record in records:
            results.setdefault(record["config"]["tag"], []).append(record)
        write_summary(results, os.path.join(args.out, "E3b"), args.budget,
                      write_records_too=True, all_records=records)
        return

    ds = load_dataset()

    folds = split_lib.ensure(
        args.splits, f"A_1x{args.folds}fold", ds.ls_pairs, split_lib.build_protocol_a,
        n_lnc=ds.num_nodes["lnc"], n_stress=ds.num_nodes["stress"],
        n_repeats=1, k_folds=args.folds,
    )

    wanted = set(args.only) if args.only else set(VARIANTS)
    results = {}
    for name in ORDER:
        if name not in wanted:
            continue
        overrides = dict(VARIANTS[name])
        if overrides.get("walk_type") != None:  # noqa: E711  (walk variants get the budget)
            overrides.setdefault("subgraph_budget", args.budget)
        cfg = RunConfig(tag=name, epochs=args.epochs, neg_ratio=1, **overrides)
        results[name] = [run_fold(ds, cfg, split) for split in folds]

    out_dir = os.path.join(args.out, "E3b")
    os.makedirs(out_dir, exist_ok=True)
    all_records = [record for name in ORDER if name in results for record in results[name]]
    write_records(all_records, out_dir, "e3b_components")

    write_summary(results, out_dir, args.budget)
    return


def write_summary(results, out_dir, budget, write_records_too=False, all_records=None):
    os.makedirs(out_dir, exist_ok=True)
    if write_records_too and all_records is not None:
        write_records(all_records, out_dir, "e3b_components")

    lines = ["# E3b - walk components under an equal edge budget", "",
             f"10-fold, 200 epochs, training negatives 1:1, test candidates 1:1, "
             f"walk subgraph capped at {budget} edges for every walk variant.", "",
             "| variant | AUC | AUPR | F1 | CW edges |", "| --- | --- | --- | --- | --- |"]
    for name in ORDER:
        if name not in results:
            continue
        stats = summarize(results[name])
        edges = [r["subgraph"].get("cw_edges", 0) for r in results[name]]
        lines.append(f"| {name} | {stats['auc']['mean']:.4f} ± {stats['auc']['std']:.4f} | "
                     f"{stats['aupr']['mean']:.4f} ± {stats['aupr']['std']:.4f} | "
                     f"{stats['f1']['mean']:.4f} ± {stats['f1']['std']:.4f} | "
                     f"{np.mean(edges):.0f} |")

    from scipy.stats import wilcoxon

    lines += ["", "## Paired comparison (same folds)", "",
              "| pair | dAUC (p) | dAUPR (p) |", "| --- | --- | --- |"]
    def paired(a, b, label):
        if a not in results or b not in results:
            return
        ra = {r["split"]["fold"]: r for r in results[a]}
        rb = {r["split"]["fold"]: r for r in results[b]}
        keys = sorted(set(ra) & set(rb))
        if len(keys) < 5:
            return
        da = np.array([ra[k]["test"]["auc"] - rb[k]["test"]["auc"] for k in keys])
        dp = np.array([ra[k]["test"]["aupr"] - rb[k]["test"]["aupr"] for k in keys])
        try:
            pa = wilcoxon(da).pvalue if np.any(da != 0) else 1.0
            pp = wilcoxon(dp).pvalue if np.any(dp != 0) else 1.0
        except ValueError:
            pa = pp = 1.0
        lines.append(f"| {label} | {da.mean():+.4f} (p={pa:.3f}) | {dp.mean():+.4f} (p={pp:.3f}) |")

    for name in ORDER:
        if name in results and name != "CW-HGT":
            paired(name, "CW-HGT", f"{name} - CW-HGT")
    paired("CW+all", "N2VRW-HGT", "CW+all - N2VRW-HGT")
    paired("CW+all", "RW-HGT", "CW+all - RW-HGT")
    paired("CW+all", "HGT", "CW+all - HGT")

    with open(os.path.join(out_dir, "e3b_summary.md"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
