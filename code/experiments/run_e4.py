# -*- coding: utf-8 -*-
"""E4 - noise robustness and CW subgraph quality.

For each noise level ``{0, 1k, 2k, 3k}`` (``k`` = the kNN size) the same fold
splits are re-trained on the noisy training graph, and four models are compared:
CW-HGT, HGT (no walk), N2VRW-HGT and Greedy-N2V-HGT.

Reported per (level, model):

* AUC / AUPR / F1 on the held-out associations;
* ``noise_keep_rate`` - fraction of the injected noise edges that survive into
  the CW subgraph;
* ``edge_keep_rate``  - fraction of *all* eligible edges the CW subgraph keeps
  (i.e. what a uniformly random subgraph of the same size would keep), which is
  the fair baseline for the noise retention.

The difference between the two rates is what distinguishes "CW filters noise"
from "CW simply keeps fewer edges".

Usage::

    python <repo>/code/experiments/run_e4.py --splits ../splits --out ../results \
        --repeats 1 --folds 10 --epochs 200 --levels 0 1 2 3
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
from experiments.noise import inject_low_similarity  # noqa: E402
from experiments.runner import RunConfig, run_fold, summarize, write_records  # noqa: E402

MODELS = {
    "CW-HGT": dict(walk_type="CW"),
    "HGT": dict(walk_type=None),
    "N2VRW-HGT": dict(walk_type="N2VRW"),
    "Greedy-N2V-HGT": dict(walk_type="CW", weight_mode="uniform", selection="greedy"),
}


def parse(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", default="../splits")
    parser.add_argument("--out", default="../results")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--levels", nargs="*", type=int, default=[0, 1, 2, 3])
    parser.add_argument("--models", nargs="*", default=list(MODELS))
    parser.add_argument("--k", type=int, default=15)
    return parser.parse_args(argv[1:])


def main():
    args = parse(REAL_ARGV)
    ds = load_dataset()

    name = f"A_{args.repeats}x{args.folds}fold"
    folds = split_lib.ensure(
        args.splits, name, ds.ls_pairs, split_lib.build_protocol_a,
        n_lnc=ds.num_nodes["lnc"], n_stress=ds.num_nodes["stress"],
        n_repeats=args.repeats, k_folds=args.folds,
    )

    out_dir = os.path.join(args.out, "E4")
    os.makedirs(out_dir, exist_ok=True)

    all_records = []
    per_level = {}
    for level in args.levels:
        noisy_hg, injected = inject_low_similarity(ds, level, k=args.k, seed=0)
        per_level[level] = {}
        for model_name in args.models:
            cfg = RunConfig(tag=f"E4_L{level}_{model_name}", epochs=args.epochs,
                            neg_ratio=1, noise_level=level, **MODELS[model_name])
            records = [run_fold(ds, cfg, split, base_hg=noisy_hg, injected=injected)
                       for split in folds]
            per_level[level][model_name] = records
            all_records.extend(records)

    write_records(all_records, out_dir, "e4_noise")

    lines = ["# E4 - noise robustness and subgraph quality", "",
             f"Splits: {name} ({len(folds)} folds), k={args.k}, epochs={args.epochs}. "
             "Noise edges are injected only into the similarity blocks of the training graph.", ""]
    for metric in ("auc", "aupr"):
        lines.append(f"## {metric.upper()} by noise level")
        lines.append("")
        header = "| model | " + " | ".join(f"L{lv}" for lv in args.levels) + " |"
        lines.append(header)
        lines.append("| --- | " + " | ".join("---" for _ in args.levels) + " |")
        for model_name in args.models:
            cells = []
            for level in args.levels:
                stats = summarize(per_level[level][model_name])
                cells.append(f"{stats[metric]['mean']:.4f} ± {stats[metric]['std']:.4f}")
            lines.append(f"| {model_name} | " + " | ".join(cells) + " |")
        lines.append("")

    lines.append("## CW subgraph quality vs injected noise (CW-HGT only)")
    lines.append("")
    lines.append("| level | injected edges | kept noise edges | noise_keep_rate | edge_keep_rate | cw edges |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for level in args.levels:
        records = per_level[level].get("CW-HGT", [])
        if not records:
            continue
        injected_n = np.mean([r["subgraph"].get("noise_edges_injected", 0) for r in records])
        kept = np.mean([r["subgraph"].get("noise_edges_kept", 0) for r in records])
        keep_rate = np.mean([r["subgraph"].get("noise_keep_rate", float("nan")) for r in records])
        edge_rate = np.mean([r["subgraph"].get("edge_keep_rate", float("nan")) for r in records])
        cw_edges = np.mean([r["subgraph"].get("cw_edges", 0) for r in records])
        lines.append(f"| L{level} | {injected_n:.0f} | {kept:.0f} | {keep_rate:.4f} | "
                     f"{edge_rate:.4f} | {cw_edges:.0f} |")
    lines += ["",
              "``edge_keep_rate`` is the fraction of eligible edges the CW subgraph keeps; a "
              "uniformly random subgraph of the same size would keep noise at that rate. "
              "``noise_keep_rate`` below ``edge_keep_rate`` means the walk actively avoided the "
              "injected edges rather than merely keeping fewer edges."]
    with open(os.path.join(out_dir, "e4_summary.md"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
