# -*- coding: utf-8 -*-
"""E3 - controlled model comparison and CW component ablation.

All variants run through the same corrected code path; only the named component
changes:

===============  =========  =============  ==========
variant          weights    node2vec bias  selection
===============  =========  =============  ==========
HGT              no walk    -              -
RW-HGT           no         no             uniform
N2VRW-HGT        no         yes            sampled
Greedy-N2V-HGT   no         yes            greedy
Weighted-RW-HGT  yes        yes            sampled
CW-HGT           yes        yes            greedy
===============  =========  =============  ==========

Two extra controls:

* ``Community-Frequency-HGT`` - weights from the community marginal only (no
  context ``U``), i.e. "is the conditional weight worth anything?".
* ``Random-Pruning-HGT`` - random subgraph with the same per-block edge counts as
  the CW subgraph, i.e. "is the gain from the selection or only from sparsity?".

A training-free similarity baseline is added as a transparent reference:

    s(l, t) = sum_{l' in N_k(l)} sim(l, l') * A_train(l', t) / sum_{l' in N_k(l)} sim(l, l')

Usage::

    python <repo>/code/experiments/run_e3.py --splits ../splits --out ../results \
        --repeats 1 --folds 10 --epochs 200
"""
from __future__ import annotations

import argparse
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
from experiments.runner import (RunConfig, metrics_at, best_threshold, run_fold,  # noqa: E402
                                summarize, write_records)

VARIANTS = [
    ("HGT", dict(walk_type=None)),
    ("RW-HGT", dict(walk_type="RW")),
    ("N2VRW-HGT", dict(walk_type="N2VRW")),
    ("Greedy-N2V-HGT", dict(walk_type="CW", weight_mode="uniform", selection="greedy")),
    ("Weighted-RW-HGT", dict(walk_type="CW", weight_mode="inverse_conditional", selection="prob")),
    ("Community-Frequency-HGT", dict(walk_type="CW", weight_mode="community_frequency",
                                     selection="greedy")),
    ("Random-Pruning-HGT", dict(walk_type="CW", subgraph="random_prune")),
    ("CW-HGT", dict(walk_type="CW")),
]


def parse(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", default="../splits")
    parser.add_argument("--out", default="../results")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--only", nargs="*", default=None)
    return parser.parse_args(argv[1:])


def similarity_baseline(ds, train_pairs, val_pairs, val_neg, test_pairs, test_neg):
    """Transparent kNN-similarity propagation of the training associations."""
    n_lnc = ds.num_nodes["lnc"]
    n_stress = ds.num_nodes["stress"]
    l_l = ds.adj[:n_lnc, :n_lnc]

    x = ds.features["lnc"].numpy().astype(np.float64)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    x = x / norms
    cosine = x @ x.T

    weights = np.where(l_l != 0, cosine, 0.0)
    assoc = np.zeros((n_lnc, n_stress))
    assoc[np.asarray(train_pairs)[:, 0], np.asarray(train_pairs)[:, 1]] = 1.0

    numerator = weights @ assoc
    denominator = weights.sum(axis=1, keepdims=True)
    denominator[denominator == 0] = 1.0
    score = numerator / denominator

    def pair_scores(pairs):
        pairs = np.asarray(pairs, dtype=np.int64)
        return score[pairs[:, 0], pairs[:, 1]]

    val_scores = np.concatenate([pair_scores(val_pairs), pair_scores(val_neg)])
    val_y = np.concatenate([np.ones(len(val_pairs)), np.zeros(len(val_neg))])
    threshold, val_f1 = best_threshold(val_y, val_scores)
    test_scores = np.concatenate([pair_scores(test_pairs), pair_scores(test_neg)])
    test_y = np.concatenate([np.ones(len(test_pairs)), np.zeros(len(test_neg))])
    return metrics_at(test_y, test_scores, threshold), float(threshold), float(val_f1)


def paired_stats(results_by_variant, baseline="CW-HGT"):
    """Mean difference and Wilcoxon p-value against CW-HGT on identical folds."""
    from scipy.stats import wilcoxon

    lines = []
    base = results_by_variant.get(baseline, [])
    if not base:
        return lines
    key = lambda r: (r["split"].get("repeat", 0), r["split"].get("fold", 0))  # noqa: E731
    base_map = {key(r): r for r in base}
    for name, records in results_by_variant.items():
        if name == baseline:
            continue
        pairs = [(r, base_map[key(r)]) for r in records if key(r) in base_map]
        if len(pairs) < 5:
            continue
        cells = []
        for metric in ("auc", "aupr", "f1"):
            diffs = np.array([r["test"][metric] - b["test"][metric] for r, b in pairs])
            try:
                p_value = wilcoxon(diffs).pvalue if np.any(diffs != 0) else 1.0
            except ValueError:
                p_value = 1.0
            cells.append(f"{diffs.mean():+.4f} (p={p_value:.3f})")
        lines.append(f"| {name} | {cells[0]} | {cells[1]} | {cells[2]} | n={len(pairs)} |")
    return lines


def main():
    args = parse(REAL_ARGV)
    ds = load_dataset()

    name = f"A_{args.repeats}x{args.folds}fold"
    folds = split_lib.ensure(
        args.splits, name, ds.ls_pairs, split_lib.build_protocol_a,
        n_lnc=ds.num_nodes["lnc"], n_stress=ds.num_nodes["stress"],
        n_repeats=args.repeats, k_folds=args.folds,
    )

    out_dir = os.path.join(args.out, "E3")
    os.makedirs(out_dir, exist_ok=True)

    wanted = set(args.only) if args.only else None
    results_by_variant = {}
    all_records = []
    for name_, overrides in VARIANTS:
        if wanted and name_ not in wanted:
            continue
        cfg = RunConfig(tag=name_, epochs=args.epochs, neg_ratio=1, **overrides)
        records = [run_fold(ds, cfg, split) for split in folds]
        results_by_variant[name_] = records
        all_records.extend(records)

    # training-free similarity baseline on the same folds
    if not wanted or "Similarity" in wanted:
        baseline_records = []
        for split in folds:
            pairs = ds.ls_pairs
            metrics, threshold, val_f1 = similarity_baseline(
                ds, pairs[split["train"]], pairs[split["val"]], split["val_neg"],
                pairs[split["test"]], split["test_neg"][: len(split["test"])],
            )
            baseline_records.append({
                "config": {"tag": "Similarity"},
                "split": {k: split.get(k) for k in ("protocol", "repeat", "fold")},
                "test": metrics,
                "threshold": threshold,
                "val_f1_at_threshold": val_f1,
                "subgraph": {},
                "leakage": {},
                "seconds": 0.0,
            })
        results_by_variant["Similarity"] = baseline_records
        all_records.extend(baseline_records)

    write_records(all_records, out_dir, "e3_variants")

    lines = ["# E3 - model comparison and CW component ablation", "",
             f"Splits: {name} ({len(folds)} folds), epochs={args.epochs}, "
             "training negatives 1:1, test candidates 1:1.", "",
             "| variant | AUC | AUPR | F1 | precision | recall | n |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for name_, records in results_by_variant.items():
        stats = summarize(records)
        lines.append(f"| {name_} | {stats['auc']['mean']:.4f} ± {stats['auc']['std']:.4f} | "
                     f"{stats['aupr']['mean']:.4f} ± {stats['aupr']['std']:.4f} | "
                     f"{stats['f1']['mean']:.4f} ± {stats['f1']['std']:.4f} | "
                     f"{stats['precision']['mean']:.4f} | {stats['recall']['mean']:.4f} | "
                     f"{stats['n_runs']} |")
    lines += ["", "## Paired comparison against CW-HGT (same folds)", "",
              "| variant | dAUC (p) | dAUPR (p) | dF1 (p) | pairs |",
              "| --- | --- | --- | --- | --- |"]
    lines += paired_stats(results_by_variant)
    lines += ["", "## CW subgraph sizes", "",
              "| variant | mean edges | mean l_s edges | mean l_l/m_m/s_s edges |",
              "| --- | --- | --- | --- |"]
    for name_, records in results_by_variant.items():
        subs = [r.get("subgraph", {}) for r in records if r.get("subgraph")]
        if not subs:
            continue
        mean = lambda k: float(np.mean([s.get(k, 0) for s in subs]))  # noqa: E731
        lines.append(f"| {name_} | {mean('cw_edges'):.1f} | {mean('cw_edges_l_s'):.1f} | "
                     f"{mean('cw_edges_l_l') + mean('cw_edges_m_m') + mean('cw_edges_s_s'):.1f} |")
    lines += ["", "The similarity baseline is training-free; its threshold is selected on the "
              "validation split of each fold like the learned variants."]
    with open(os.path.join(out_dir, "e3_summary.md"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
