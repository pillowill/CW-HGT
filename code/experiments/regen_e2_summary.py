# -*- coding: utf-8 -*-
"""Rebuild ``results/E2/e2_summary.md`` from the recorded runs.

The summary is normally written by ``run_e2.py`` right after training.  This
script only re-formats the existing ``.jsonl`` records (no training), which is
what is needed after fixing a tag/label in the table.

Usage::

    python code/experiments/regen_e2_summary.py --results ../results
"""
from __future__ import annotations

import argparse
import json
import os
import sys

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from experiments.cli import take_argv  # noqa: E402

REAL_ARGV = take_argv()

from experiments.runner import summarize  # noqa: E402


def load(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def row(label, stats):
    return (f"| {label} | {stats['auc']['mean']:.4f} ± {stats['auc']['std']:.4f} | "
            f"{stats['aupr']['mean']:.4f} ± {stats['aupr']['std']:.4f} | "
            f"{stats['f1']['mean']:.4f} ± {stats['f1']['std']:.4f} | "
            f"{stats['precision']['mean']:.4f} | {stats['recall']['mean']:.4f} | "
            f"{stats['n_runs']} |")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="../results")
    args = parser.parse_args(REAL_ARGV[1:])

    out_dir = os.path.join(args.results, "E2")
    train_records = load(os.path.join(out_dir, "e2_train_ratio.jsonl"))
    test_records = load(os.path.join(out_dir, "e2_test_ratio.jsonl"))

    def subset(records, tag):
        return [r for r in records if r["config"]["tag"] == tag]

    train_ratios = sorted({r["config"]["neg_ratio"] for r in train_records})
    test_tags = []
    for record in test_records:
        tag = record["config"]["tag"]
        if tag not in test_tags:
            test_tags.append(tag)

    lines = ["# E2 - positive-to-negative ratio", "",
             "## Training-side sweep (test candidates fixed at 1:1)", "",
             "| train ratio | AUC | AUPR | F1 | precision | recall | n |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for ratio in train_ratios:
        lines.append(row(f"1:{ratio}", summarize(subset(train_records, f"E2_train{ratio}"))))
    lines += ["", "## Evaluation-side sweep (training ratio fixed at 1:1)", "",
              "| test ratio | AUC | AUPR | F1 | precision | recall | n |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for tag in test_tags:
        label = "all unobserved" if "all" in tag else tag.replace("E2_test", "")
        label = label if label.startswith("1:") else f"1:{label}" if label.isdigit() else label
        lines.append(row(label, summarize(subset(test_records, tag))))

    n_all = len(subset(test_records, "E2_test_all_unobserved"))
    if n_all:
        rec = subset(test_records, "E2_test_all_unobserved")[0]
        lines += ["", f"The `all unobserved` row scores {rec['counts']['test_neg']} unobserved pairs "
                      "per fold (prevalence 1:%.1f), i.e. the realistic candidate setting; "
                      "AUC stays comparable while AUPR necessarily drops with prevalence."
                      % (rec["counts"]["test_neg"] / rec["counts"]["test_pos"])]
    lines += ["", "Negatives are sampled from unobserved pairs; they are not experimentally "
                  "confirmed negatives. The F1 threshold is chosen on the validation split of "
                  "each fold, never on the test pairs."]

    with open(os.path.join(out_dir, "e2_summary.md"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
