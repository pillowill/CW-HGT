# -*- coding: utf-8 -*-
"""E1 - strict partitioning, leakage control and independent testing.

Runs the corrected CW-HGT on frozen splits:

* protocol A: repeated 10-fold CV (the original protocol, re-run properly);
* protocol B: one fixed independent hold-out scored once.

Writes, per experiment directory:

    <splits>/A_5x10fold/          fold indices, seeds, negative candidates, SHA-256
    <splits>/B_independent_holdout/
    <out>/E1/e1_protocolA.{jsonl,csv}, e1_protocolB.{jsonl,csv}
    <out>/E1/e1_summary.md        mean/std plus the leakage counters

Usage (from a directory that contains ``dataset/``)::

    python <repo>/code/experiments/run_e1.py --splits ../splits --out ../results \
        --repeats 5 --epochs 200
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
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--tag", default="E1_cw_hgt")
    parser.add_argument("--protocols", nargs="*", default=["A", "B"])
    parser.add_argument("--limit", type=int, default=0, help="stop after N runs (pilot use)")
    parser.add_argument("--inner-folds", type=int, default=5)
    return parser.parse_args(argv[1:])


def main():
    args = parse(REAL_ARGV)
    ds = load_dataset()

    outputs = {}
    for protocol in args.protocols:
        if protocol == "A":
            name = f"A_{args.repeats}x{args.folds}fold"
            records_split = split_lib.ensure(
                args.splits, name, ds.ls_pairs, split_lib.build_protocol_a,
                n_lnc=ds.num_nodes["lnc"], n_stress=ds.num_nodes["stress"],
                n_repeats=args.repeats, k_folds=args.folds,
            )
        elif protocol == "B":
            name = "B_independent_final"
            records_split = split_lib.ensure(
                args.splits, name, ds.ls_pairs, split_lib.build_protocol_b_final,
                n_lnc=ds.num_nodes["lnc"], n_stress=ds.num_nodes["stress"],
            )
        else:
            raise SystemExit(f"unknown protocol {protocol!r}")

        cfg = RunConfig(tag=f"{args.tag}_{protocol}", epochs=args.epochs,
                        neg_ratio=1, walk_type="CW")
        results = []
        for split in records_split:
            rec = run_fold(ds, cfg, split)
            results.append(rec)
            if args.limit and len(results) >= args.limit:
                print(f"[E1] pilot limit reached ({args.limit} runs)")
                break

        out_dir = os.path.join(args.out, "E1")
        write_records(results, out_dir, f"e1_protocol{protocol}")
        outputs[protocol] = (results, summarize(results))

    out_dir = os.path.join(args.out, "E1")
    os.makedirs(out_dir, exist_ok=True)
    lines = ["# E1 - strict partitioning / independent test", ""]
    for protocol, (results, summary) in outputs.items():
        lines.append(f"## Protocol {protocol} ({len(results)} runs)")
        lines.append("")
        lines.append("| metric | mean | std | n |")
        lines.append("| --- | --- | --- | --- |")
        for key in ("auc", "aupr", "f1", "precision", "recall", "specificity", "accuracy"):
            stats = summary[key]
            lines.append(f"| {key} | {stats['mean']:.4f} | {stats['std']:.4f} | {stats['n']} |")
        lines.append("")
        leaks = [r["leakage"] for r in results]
        cw_overlap = [r["subgraph"].get("cw_overlap_with_test", 0) for r in results]
        invented = [r["subgraph"].get("cw_edges_not_in_training_graph", 0) for r in results]
        cw_edges = [r["subgraph"].get("cw_edges", 0) for r in results]
        lines.append(f"- test pairs inside the training graph: max {max(l['test_in_train_graph'] for l in leaks)}")
        lines.append(f"- test l_s edges present as graph edge: max {max(l['test_pairs_present_as_edge'] for l in leaks)}")
        lines.append(f"- test pairs inside the CW subgraph: max {max(cw_overlap)}")
        lines.append(f"- CW subgraph edges missing from the training graph: max {max(invented)}")
        lines.append(f"- CW subgraph edges per fold: mean {sum(cw_edges) / max(1, len(cw_edges)):.1f}"
                     f" (min {min(cw_edges)}, max {max(cw_edges)})")
        lines.append("")
    with open(os.path.join(out_dir, "e1_summary.md"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
