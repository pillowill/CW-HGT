# -*- coding: utf-8 -*-
"""E6 - strict case study, split into two separate tasks.

Task A - hidden-association recovery (quantitative).
    A set of known lncRNA-stress associations is deleted from the training graph
    *before* Louvain / CW / HGT, the model is retrained on the remaining
    associations, and every candidate pair is scored.  Reported: rank, MRR and
    Hits@K of the hidden associations.

Task B - candidate discovery (qualitative, needs external evidence).
    Train on all permitted associations, score the unobserved pairs, and write
    the top candidates with names and species.  Nothing here is labelled as
    validated: the output is a list for manual literature/database checking.

Usage::

    python <repo>/code/experiments/run_e6.py --out ../results \
        --target-mode stress --target-stress Drought --replicates 5
"""
from __future__ import annotations

import argparse
import os
import sys

import json

import numpy as np
import pandas as pd

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from experiments.cli import take_argv  # noqa: E402

REAL_ARGV = take_argv()

from experiments import splits as split_lib  # noqa: E402
from experiments.data import load_dataset  # noqa: E402
from experiments.runner import (RunConfig, score_pairs, train_model, write_records)  # noqa: E402


def parse(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="../results")
    parser.add_argument("--splits", default="../splits")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--target-mode", default="stress", choices=["stress", "random"])
    parser.add_argument("--target-stress", default="Drought")
    parser.add_argument("--n-targets", type=int, default=20)
    parser.add_argument("--replicates", type=int, default=5)
    parser.add_argument("--top-k", type=int, default=50)
    return parser.parse_args(argv[1:])


def rank_candidates(candidates, scores, targets):
    """Rank of each target inside the full candidate set (1 = best)."""
    order = np.argsort(-scores)
    rank_of = {tuple(map(int, candidates[i])): int(r) + 1 for r, i in enumerate(order)}
    return [rank_of.get(tuple(map(int, t)), -1) for t in targets]


def main():
    args = parse(REAL_ARGV)
    ds = load_dataset()
    lnc_map, stress_map = ds.id_maps()
    inv_stress = {v.strip().lower(): k for k, v in stress_map.items()}

    out_dir = os.path.join(args.out, "E6")
    os.makedirs(out_dir, exist_ok=True)

    all_pairs = ds.all_pairs()
    positive_set = {tuple(map(int, p)) for p in ds.ls_pairs}

    records = []
    rank_rows = []

    for rep in range(args.replicates):
        rng = np.random.default_rng(6000 + rep)
        if args.target_mode == "stress":
            stress_id = inv_stress.get(args.target_stress.strip().lower())
            if stress_id is None:
                raise SystemExit(f"unknown stress term {args.target_stress!r}")
            target_idx = np.where(ds.ls_pairs[:, 1] == stress_id)[0]
            targets = ds.ls_pairs[target_idx]
            target_desc = f"all {len(targets)} pairs of stress={args.target_stress}"
        else:
            target_idx = rng.choice(len(ds.ls_pairs), size=min(args.n_targets, len(ds.ls_pairs)),
                                    replace=False)
            targets = ds.ls_pairs[target_idx]
            target_desc = f"{len(targets)} randomly chosen pairs (seed {6000 + rep})"

        held = set(map(tuple, targets.tolist()))
        remaining = np.array([i for i in range(len(ds.ls_pairs))
                              if tuple(map(int, ds.ls_pairs[i])) not in held])
        split_rng = np.random.default_rng(6100 + rep)
        train_idx, val_idx = split_lib._split_positions(split_rng, remaining, 0.1)
        train_pairs = ds.ls_pairs[train_idx]
        val_pairs = ds.ls_pairs[val_idx]
        val_neg = split_lib._sample_pairs(split_rng, max(1, len(val_pairs)),
                                          ds.num_nodes["lnc"], ds.num_nodes["stress"],
                                          positive_set)
        train_neg = split_lib._sample_pairs(split_rng, len(train_pairs),
                                            ds.num_nodes["lnc"], ds.num_nodes["stress"],
                                            positive_set)

        cfg = RunConfig(tag=f"E6_hidden_{args.target_mode}", epochs=args.epochs, neg_ratio=1)
        bundle = train_model(ds, cfg, train_pairs, val_pairs, val_neg, train_neg=train_neg)

        train_keys = {tuple(map(int, p)) for p in train_pairs}
        candidates = np.array([p for p in all_pairs if tuple(map(int, p)) not in train_keys])
        scores = score_pairs(ds, bundle, candidates)
        ranks = rank_candidates(candidates, scores, targets.reshape(-1, 2))

        n_cand = len(candidates)
        rr = [1.0 / r for r in ranks if r > 0]
        hits = {k: int(sum(1 for r in ranks if 0 < r <= k)) for k in (10, 20, 50, 100)}
        records.append({
            "config": cfg.as_dict(),
            "split": {"protocol": "E6_taskA", "repeat": rep, "fold": 0},
            "counts": {"train_pos": int(len(train_pairs)), "hidden": len(targets),
                       "candidates": int(n_cand)},
            "threshold": bundle["threshold"],
            "test": {"mrr": float(np.mean(rr)) if rr else float("nan"),
                     "median_rank": float(np.median(ranks)),
                     "hits@10": hits[10], "hits@20": hits[20], "hits@50": hits[50],
                     "hits@100": hits[100],
                     "n_hidden": int(len(targets)),
                     "mean_rank": float(np.mean(ranks))},
            "leakage": bundle["leak"],
            "subgraph": {},
            "seconds": 0.0,
            "description": target_desc,
        })
        for (lnc, stress), rank in zip(targets, ranks):
            rank_rows.append({
                "replicate": rep, "lncRNA_name": lnc_map.get(int(lnc)), "stress_name": stress_map.get(int(stress)),
                "lncRNA_id": int(lnc), "stress_id": int(stress),
                "rank": int(rank), "n_candidates": int(n_cand),
                "score": float(scores[list(map(tuple, candidates)).index((int(lnc), int(stress)))]),
            })

    task_a = pd.DataFrame(rank_rows)
    task_a.to_csv(os.path.join(out_dir, "e6_taskA_hidden_recovery.csv"), index=False)
    with open(os.path.join(out_dir, "e6_taskA_replicates.jsonl"), "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"[E6] task A: {len(records)} replicates, {len(task_a)} hidden pairs ranked")

    # ---------------- Task B: candidate discovery ---------------- #
    split_rng = np.random.default_rng(6200)
    all_idx = np.arange(len(ds.ls_pairs))
    train_idx, val_idx = split_lib._split_positions(split_rng, all_idx, 0.1)
    # Task B trains on every permitted association; the 10% split only supplies
    # the validation negatives for the (unused) threshold.
    cfg_b = RunConfig(tag="E6_candidate_discovery", epochs=args.epochs, neg_ratio=1)
    train_neg_b = split_lib._sample_pairs(split_rng, len(ds.ls_pairs),
                                          ds.num_nodes["lnc"], ds.num_nodes["stress"],
                                          positive_set)
    bundle_b = train_model(ds, cfg_b, ds.ls_pairs, ds.ls_pairs[val_idx],
                           split_lib._sample_pairs(split_rng, max(1, len(val_idx)),
                                                   ds.num_nodes["lnc"], ds.num_nodes["stress"],
                                                   positive_set),
                           train_neg=train_neg_b)

    unobserved = np.array([p for p in all_pairs if tuple(map(int, p)) not in positive_set])
    scores_b = score_pairs(ds, bundle_b, unobserved)
    order = np.argsort(-scores_b)
    top = unobserved[order[: args.top_k]]
    frame = pd.DataFrame({
        "rank": np.arange(1, len(top) + 1),
        "lncRNA_name": [lnc_map.get(int(u)) for u, _ in top],
        "stress_name": [stress_map.get(int(v)) for _, v in top],
        "lncRNA_id": [int(u) for u, _ in top],
        "stress_id": [int(v) for _, v in top],
        "score": scores_b[order[: args.top_k]],
        "evidence_status": "unvalidated_candidate",
    })
    frame.to_csv(os.path.join(out_dir, "e6_taskB_top_candidates.csv"), index=False)

    lines = ["# E6 - case study", "",
             "## Task A - hidden-association recovery", "",
             f"Target definition: {args.target_mode} ({args.replicates} replicates), "
             f"epochs={args.epochs}.", "",
             "| replicate | hidden | candidates | MRR | median rank | Hits@20 | Hits@50 |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for record in records:
        t = record["test"]
        lines.append(f"| {record['split']['repeat']} | {t['n_hidden']} | {record['counts']['candidates']} | "
                     f"{t['mrr']:.4f} | {t['median_rank']:.1f} | {t['hits@20']} | {t['hits@50']} |")
    mean = lambda k: float(np.nanmean([r["test"][k] for r in records]))  # noqa: E731
    lines += ["", f"Mean over replicates: MRR {mean('mrr'):.4f}, "
                  f"median rank {mean('median_rank'):.1f}, "
                  f"Hits@10 {mean('hits@10'):.1f}, Hits@20 {mean('hits@20'):.1f}, "
                  f"Hits@50 {mean('hits@50'):.1f}.", "",
              "## Task B - candidate discovery", "",
              f"Trained on all {len(ds.ls_pairs)} associations and scored the "
              f"{len(unobserved)} unobserved pairs; the top {args.top_k} are written to "
              "`e6_taskB_top_candidates.csv` with `evidence_status=unvalidated_candidate`. "
              "No claim of validation is made here: each row needs independent literature or "
              "database evidence before it can be reported as biological support."]
    with open(os.path.join(out_dir, "e6_summary.md"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
