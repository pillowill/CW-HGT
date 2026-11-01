# -*- coding: utf-8 -*-
"""Merge the split experiment streams and rebuild the summary tables.

E3 and E4 were run as two parallel streams (two GPUs each) to halve the wall
time, so their per-run records live in ``results/E3_part*/E3/e3_variants.jsonl``
and ``results/E4_L*/E4/e4_noise.jsonl``.  This script concatenates them into the
canonical location and regenerates the summary markdown, so the
``results/README.md`` layout stays what the paper refers to.

Usage::

    python code/experiments/collect.py --results ../results
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from experiments.cli import take_argv  # noqa: E402

REAL_ARGV = take_argv()

from experiments.runner import summarize, write_records  # noqa: E402
from experiments.run_e3 import paired_stats  # noqa: E402


def load_jsonl(pattern):
    records = []
    for path in sorted(glob.glob(pattern)):
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    return records


def merge_e3(results_root):
    records = load_jsonl(os.path.join(results_root, "E3_part*", "E3", "e3_variants.jsonl"))
    if not records:
        print("[collect] no E3 part files found")
        return None
    out_dir = os.path.join(results_root, "E3")
    write_records(records, out_dir, "e3_variants")

    order = ["HGT", "RW-HGT", "N2VRW-HGT", "Greedy-N2V-HGT", "Weighted-RW-HGT",
             "Community-Frequency-HGT", "Random-Pruning-HGT", "CW-HGT", "Similarity"]
    by_variant = {}
    for record in records:
        by_variant.setdefault(record["config"]["tag"], []).append(record)

    lines = ["# E3 - model comparison and CW component ablation", "",
             f"{len(records)} runs, 10 folds, 200 epochs, training negatives 1:1, "
             "test candidates 1:1, threshold on the validation split.", "",
             "| variant | AUC | AUPR | F1 | precision | recall | n |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for name in order:
        if name not in by_variant:
            continue
        stats = summarize(by_variant[name])
        lines.append(f"| {name} | {stats['auc']['mean']:.4f} ± {stats['auc']['std']:.4f} | "
                     f"{stats['aupr']['mean']:.4f} ± {stats['aupr']['std']:.4f} | "
                     f"{stats['f1']['mean']:.4f} ± {stats['f1']['std']:.4f} | "
                     f"{stats['precision']['mean']:.4f} | {stats['recall']['mean']:.4f} | "
                     f"{stats['n_runs']} |")
    lines += ["", "## Paired comparison against CW-HGT (same folds)", "",
              "| variant | dAUC (p) | dAUPR (p) | dF1 (p) | pairs |",
              "| --- | --- | --- | --- | --- |"]
    lines += paired_stats(by_variant)
    lines += ["", "## CW subgraph sizes", "",
              "| variant | mean edges | mean l_s edges | mean l_l/m_m/s_s edges |",
              "| --- | --- | --- | --- |"]
    for name in order:
        records_v = by_variant.get(name, [])
        subs = [r.get("subgraph", {}) for r in records_v if r.get("subgraph")]
        if not subs:
            continue
        mean = lambda k: float(np.mean([s.get(k, 0) for s in subs]))  # noqa: E731
        lines.append(f"| {name} | {mean('cw_edges'):.1f} | {mean('cw_edges_l_s'):.1f} | "
                     f"{mean('cw_edges_l_l') + mean('cw_edges_m_m') + mean('cw_edges_s_s'):.1f} |")
    with open(os.path.join(out_dir, "e3_summary.md"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    print("\n".join(lines))
    return by_variant


def merge_e4(results_root):
    records = load_jsonl(os.path.join(results_root, "E4_L*", "E4", "e4_noise.jsonl"))
    if not records:
        print("[collect] no E4 part files found")
        return None
    out_dir = os.path.join(results_root, "E4")
    write_records(records, out_dir, "e4_noise")

    by_key = {}
    for record in records:
        by_key.setdefault(record["config"]["tag"], []).append(record)
    levels = sorted({int(r["config"]["noise_level"]) for r in records})
    models = ["CW-HGT", "HGT", "N2VRW-HGT", "Greedy-N2V-HGT"]

    lines = ["# E4 - noise robustness and subgraph quality", "",
             f"{len(records)} runs, 10 folds, 200 epochs. Noise edges are injected only into "
             "the similarity blocks of the training graph.", ""]
    for metric in ("auc", "aupr"):
        lines += [f"## {metric.upper()} by noise level", "",
                  "| model | " + " | ".join(f"L{lv}" for lv in levels) + " |",
                  "| --- | " + " | ".join("---" for _ in levels) + " |"]
        for model in models:
            cells = []
            for level in levels:
                key = f"E4_L{level}_{model}"
                stats = summarize(by_key.get(key, []))
                cells.append(f"{stats[metric]['mean']:.4f} ± {stats[metric]['std']:.4f}"
                             if key in by_key else "—")
            lines.append(f"| {model} | " + " | ".join(cells) + " |")
        lines.append("")

    lines += ["## CW subgraph quality vs injected noise (CW-HGT)", "",
              "| level | injected edges | kept noise edges | noise_keep_rate | edge_keep_rate | cw edges |",
              "| --- | --- | --- | --- | --- | --- |"]
    for level in levels:
        recs = by_key.get(f"E4_L{level}_CW-HGT", [])
        if not recs:
            continue
        f = lambda k: float(np.mean([r["subgraph"].get(k, np.nan) for r in recs]))  # noqa: E731
        lines.append(f"| L{level} | {f('noise_edges_injected'):.0f} | {f('noise_edges_kept'):.0f} | "
                     f"{f('noise_keep_rate'):.4f} | {f('edge_keep_rate'):.4f} | {f('cw_edges'):.0f} |")
    lines += ["",
              "``edge_keep_rate`` is the fraction of eligible edges kept by the CW subgraph, i.e. "
              "the noise retention a uniformly random subgraph of the same size would show. "
              "``noise_keep_rate`` below it means the walk actively avoided the injected edges."]
    with open(os.path.join(out_dir, "e4_summary.md"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    print("\n".join(lines))
    return by_key


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="../results")
    parser.add_argument("--which", nargs="*", default=["e3", "e4"])
    args = parser.parse_args(REAL_ARGV[1:])

    if "e3" in args.which:
        merge_e3(args.results)
    if "e4" in args.which:
        merge_e4(args.results)


if __name__ == "__main__":
    main()

