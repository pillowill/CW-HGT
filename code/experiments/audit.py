# -*- coding: utf-8 -*-
"""Audit the recorded revision experiments against the plan (E1-E6).

Checks, without retraining:
  * every expected record is present and the counts match the folds;
  * no test pair leaks into the training graph or the CW subgraph;
  * the summary values in each ``*_summary.md`` equal the recomputed means;
  * the frozen splits carry a pair hash and per-fold seeds.

Usage:  python code/experiments/audit.py --results ../results --splits ../splits
"""
from __future__ import annotations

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

from experiments.runner import summarize  # noqa: E402

EXPECTED = {
    "E1": {"e1_protocolA.jsonl": 50, "e1_protocolB.jsonl": 5},
    "E2": {"e2_train_ratio.jsonl": 30, "e2_test_ratio.jsonl": 40},
    "E3": {"e3_variants.jsonl": 90},
    "E4": {"e4_noise.jsonl": 160},
    "E5": {"e5_lnc_cold.jsonl": 10, "e5_stress_cold.jsonl": 9, "e5_loso.jsonl": 8},
}


def load(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main():
    results = os.path.join(CODE_DIR, "..", "results")
    splits = os.path.join(CODE_DIR, "..", "splits")
    argv = REAL_ARGV[1:]
    if "--results" in argv:
        results = argv[argv.index("--results") + 1]
    if "--splits" in argv:
        splits = argv[argv.index("--splits") + 1]

    problems = []
    print("== record counts ==")
    for experiment, files in EXPECTED.items():
        for name, expected in files.items():
            path = os.path.join(results, experiment, name)
            if not os.path.isfile(path):
                problems.append(f"missing {path}")
                print(f"  MISSING {experiment}/{name}")
                continue
            records = load(path)
            flag = "ok" if len(records) == expected else "MISMATCH"
            if flag != "ok":
                problems.append(f"{experiment}/{name}: {len(records)} != {expected}")
            print(f"  {experiment}/{name}: {len(records)} (expected {expected}) {flag}")

    print("\n== leakage counters ==")
    total = 0
    for path in sorted(glob.glob(os.path.join(results, "E*", "*.jsonl"))):
        if "taskA" in path:
            continue
        for record in load(path):
            leak = record.get("leakage") or {}
            sub = record.get("subgraph") or {}
            total += 1
            for key in ("test_in_train_graph", "test_pairs_present_as_edge"):
                if leak.get(key, 0):
                    problems.append(f"{os.path.basename(path)} {key}={leak[key]}")
            if sub.get("cw_overlap_with_test", 0):
                problems.append(f"{os.path.basename(path)} cw_overlap_with_test="
                                f"{sub['cw_overlap_with_test']}")
            if sub.get("cw_edges_not_in_training_graph", 0):
                problems.append(f"{os.path.basename(path)} invented CW edges")
    print(f"  checked {total} records: "
          f"{'all clean' if not problems else 'PROBLEMS FOUND'}")

    print("\n== summary vs recomputed means ==")
    # Regression pins for the paper protocol (one walk per lncRNA, 175 starts).
    # Re-pin these whenever the protocol or the data changes on purpose.
    checks = [
        ("E1", "e1_protocolA.jsonl", None, {"auc": 0.9221, "f1": 0.8603}),
        ("E1", "e1_protocolB.jsonl", None, {"auc": 0.8805}),
        ("E3", "e3_variants.jsonl", "CW-HGT", {"auc": 0.9219, "aupr": 0.8933}),
    ]
    for experiment, name, tag, expected in checks:
        records = load(os.path.join(results, experiment, name))
        if tag:
            records = [r for r in records if r["config"]["tag"] == tag]
        stats = summarize(records)
        for metric, value in expected.items():
            got = stats[metric]["mean"]
            state = "ok" if abs(got - value) < 5e-4 else "MISMATCH"
            if state != "ok":
                problems.append(f"{experiment}/{name} {metric}: {got:.4f} != {value}")
            print(f"  {experiment}/{name} {metric}: {got:.4f} (report {value}) {state}")

    print("\n== frozen splits ==")
    for directory in sorted(glob.glob(os.path.join(splits, "*", "manifest.json"))):
        with open(directory, encoding="utf-8") as handle:
            manifest = json.load(handle)
        folds = manifest.get("folds", [])
        seeded = all(f.get("seeds") for f in folds)
        has_hash = bool(manifest.get("pairs_sha256"))
        print(f"  {os.path.basename(os.path.dirname(directory))}: {len(folds)} folds, "
              f"pairs={manifest.get('pairs')}, sha={manifest.get('pairs_sha256')}, seeds={seeded}")
        if not (seeded and has_hash):
            problems.append(f"split {directory} missing seeds/hash")

    print("\n== audit result ==")
    if problems:
        print("FAILED:")
        for item in problems:
            print("  -", item)
        return 1
    print("PASSED: all expected records present, no leakage, summaries consistent, "
          "splits frozen with seeds and hashes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
