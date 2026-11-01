# -*- coding: utf-8 -*-
"""E2 - positive-to-negative ratio sensitivity.

Two questions are separated, as the review asks:

1. **training ratio** - fix the test candidate set, vary the negatives the model
   is trained on (1:1, 1:5, 1:10);
2. **evaluation ratio** - fix one trained model, vary the test candidate set
   (1:1, 1:5, 1:10 and the full unobserved candidate set).

The negative pool stored in the split file is nested (a 1:10 draw), so 1:1 and
1:5 are prefixes of the 1:10 candidates and the comparison is not confounded by
drawing new pairs.

Usage::

    python <repo>/code/experiments/run_e2.py --splits ../splits --out ../results \
        --repeats 1 --folds 10 --epochs 200
"""
from __future__ import annotations

import argparse
import os
import sys

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from experiments.cli import take_argv  # noqa: E402

REAL_ARGV = take_argv()

from experiments import splits as split_lib  # noqa: E402
from experiments.data import load_dataset  # noqa: E402
from experiments.runner import RunConfig, run_fold, summarize, write_records  # noqa: E402


def parse(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", default="../splits")
    parser.add_argument("--out", default="../results")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--train-ratios", nargs="*", type=int, default=[1, 5, 10])
    parser.add_argument("--test-ratios", nargs="*", type=int, default=[1, 5, 10])
    parser.add_argument("--include-full-candidate", action="store_true", default=True)
    return parser.parse_args(argv[1:])


def main():
    args = parse(REAL_ARGV)
    ds = load_dataset()

    name = f"A_{args.repeats}x{args.folds}fold_negpool10"
    folds = split_lib.ensure(
        args.splits, name, ds.ls_pairs, split_lib.build_protocol_a,
        n_lnc=ds.num_nodes["lnc"], n_stress=ds.num_nodes["stress"],
        n_repeats=args.repeats, k_folds=args.folds, test_neg_per_pos=10,
    )

    out_dir = os.path.join(args.out, "E2")
    os.makedirs(out_dir, exist_ok=True)

    # --- 1. training-side sweep (test candidates fixed at 1:1) ------------- #
    train_results = []
    for ratio in args.train_ratios:
        cfg = RunConfig(tag=f"E2_train{ratio}", epochs=args.epochs, neg_ratio=ratio,
                        test_neg_ratio=1, walk_type="CW")
        for split in folds:
            train_results.append(run_fold(ds, cfg, split))
        print(f"[E2] training ratio 1:{ratio} done "
              f"({len(folds)} folds)")

    write_records(train_results, out_dir, "e2_train_ratio")

    # --- 2. evaluation-side sweep (one fixed model per fold) --------------- #
    eval_results = []
    for ratio in args.test_ratios:
        cfg = RunConfig(tag=f"E2_test{ratio}", epochs=args.epochs, neg_ratio=1,
                        test_neg_ratio=ratio, walk_type="CW")
        for split in folds:
            eval_results.append(run_fold(ds, cfg, split))

    if args.include_full_candidate:
        cfg = RunConfig(tag="E2_test_all_unobserved", epochs=args.epochs, neg_ratio=1,
                        test_all_unobserved=True, walk_type="CW")
        for split in folds:
            eval_results.append(run_fold(ds, cfg, split))

    write_records(eval_results, out_dir, "e2_test_ratio")

    # --- summary ----------------------------------------------------------- #
    lines = ["# E2 - positive-to-negative ratio", ""]
    lines.append("## Training-side sweep (test candidates fixed at 1:1)")
    lines.append("")
    lines.append("| train ratio | AUC | AUPR | F1 | precision | recall | n |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for ratio in args.train_ratios:
        subset = [r for r in train_results if r["config"]["tag"] == f"E2_train{ratio}"]
        stats = summarize(subset)
        lines.append(f"| 1:{ratio} | {stats['auc']['mean']:.4f} ± {stats['auc']['std']:.4f} | "
                     f"{stats['aupr']['mean']:.4f} ± {stats['aupr']['std']:.4f} | "
                     f"{stats['f1']['mean']:.4f} ± {stats['f1']['std']:.4f} | "
                     f"{stats['precision']['mean']:.4f} | {stats['recall']['mean']:.4f} | "
                     f"{stats['n_runs']} |")
    lines.append("")
    lines.append("## Evaluation-side sweep (training ratio fixed at 1:1)")
    lines.append("")
    lines.append("| test ratio | AUC | AUPR | F1 | precision | recall | n |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for ratio in list(args.test_ratios) + (["all"] if args.include_full_candidate else []):
        tag = f"E2_test{ratio}"
        subset = [r for r in eval_results if r["config"]["tag"] == tag]
        stats = summarize(subset)
        lines.append(f"| {ratio} | {stats['auc']['mean']:.4f} ± {stats['auc']['std']:.4f} | "
                     f"{stats['aupr']['mean']:.4f} ± {stats['aupr']['std']:.4f} | "
                     f"{stats['f1']['mean']:.4f} ± {stats['f1']['std']:.4f} | "
                     f"{stats['precision']['mean']:.4f} | {stats['recall']['mean']:.4f} | "
                     f"{stats['n_runs']} |")
    lines.append("")
    lines.append("Negatives are sampled from unobserved pairs; they are not experimentally "
                 "confirmed negatives. The threshold for F1 is chosen on the validation split "
                 "of each fold, never on the test pairs.")
    with open(os.path.join(out_dir, "e2_summary.md"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
