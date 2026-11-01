# -*- coding: utf-8 -*-
"""E5 - node cold start and leave-one-species-out.

Three evaluations, all reusing the corrected CW-HGT and the strict protocol:

``lnc_cold``   all associations of a held-out lncRNA are removed from training;
``stress_cold`` the same for a held-out stress term;
``loso``       all associations whose lncRNA belongs to one of the eight species
               are removed from training (species-held-out *association
               transfer*: the nodes and their sequence/semantic features are
               still in the graph, so this is not inductive generalisation to
               unseen nodes).

Species membership comes from the per-species tables in ``<repo>/dataset`` and
is mapped onto the global node ids; every species' pairs map onto the graph.
Loops with 1-2 positives are reported but flagged as unstable.

Usage::

    python <repo>/code/experiments/run_e5.py --splits ../splits --out ../results \
        --epochs 200 --tasks lnc_cold stress_cold loso
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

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
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--tasks", nargs="*", default=["lnc_cold", "stress_cold", "loso"])
    parser.add_argument("--repo-dataset", default=os.path.join(CODE_DIR, "..", "dataset"))
    parser.add_argument("--folds", type=int, default=10)
    return parser.parse_args(argv[1:])


def species_pairs(ds, repo_dataset):
    """``(species ids per pair, species names)`` for the global l_s pairs."""
    lnc_map, stress_map = ds.id_maps()
    inv_lnc = {v.strip(): k for k, v in lnc_map.items()}
    inv_stress = {v.strip().lower(): k for k, v in stress_map.items()}
    known = {tuple(map(int, p)) for p in ds.ls_pairs}

    names = []
    pair_species = np.full(len(ds.ls_pairs), -1, dtype=np.int64)
    for species in sorted(os.listdir(repo_dataset)):
        table = os.path.join(repo_dataset, species, f"{species}_lncRNA_stress.csv")
        if not os.path.isfile(table):
            continue
        frame = pd.read_csv(table)
        species_id = len(names)
        names.append(species)
        matched = 0
        for _, row in frame.iterrows():
            lnc = inv_lnc.get(str(row["nameOf_nc"]).strip())
            stress = inv_stress.get(str(row["stress_treatments"]).strip().lower())
            if lnc is None or stress is None or (lnc, stress) not in known:
                continue
            matched += 1
        # second pass: label the pairs (a pair can belong to one species only)
        for _, row in frame.iterrows():
            lnc = inv_lnc.get(str(row["nameOf_nc"]).strip())
            stress = inv_stress.get(str(row["stress_treatments"]).strip().lower())
            if lnc is None or stress is None:
                continue
            idx = np.where((ds.ls_pairs[:, 0] == lnc) & (ds.ls_pairs[:, 1] == stress))[0]
            for i in idx:
                pair_species[i] = species_id
        print(f"[species] {species:26s} matched pairs {matched:4d}")
    unmatched = int((pair_species < 0).sum())
    if unmatched:
        print(f"[species] warning: {unmatched} pairs could not be assigned to a species")
    return pair_species, names


def main():
    args = parse(REAL_ARGV)
    ds = load_dataset()
    out_dir = os.path.join(args.out, "E5")
    os.makedirs(out_dir, exist_ok=True)

    cfg = RunConfig(tag="E5", epochs=args.epochs, neg_ratio=1, walk_type="CW")
    all_records = []
    sections = []

    if "lnc_cold" in args.tasks:
        n_lnc = ds.num_nodes["lnc"]
        # 10 groups of lncRNAs (shuffled), one held-out group per fold
        rng = np.random.default_rng(4000)
        order = rng.permutation(n_lnc)
        groups = np.array_split(order, args.folds)
        group_of_lnc = np.full(n_lnc, -1, dtype=np.int64)
        for gid, members in enumerate(groups):
            group_of_lnc[members] = gid
        pair_group = group_of_lnc[ds.ls_pairs[:, 0]]
        held = [g for g in range(args.folds) if (pair_group == g).any()]
        records = split_lib.build_group_holdout(
            ds.ls_pairs, pair_group, ds.num_nodes["lnc"], ds.num_nodes["stress"],
            held_groups=held, vary_axis=1, protocol="lnc_cold",
        )
        split_lib.save(records, ds.ls_pairs, args.splits, "E5_lnc_cold")
        results = [run_fold(ds, RunConfig(**{**cfg.as_dict(), "tag": "E5_lnc_cold"}), split)
                   for split in records]
        write_records(results, out_dir, "e5_lnc_cold")
        all_records.extend(results)
        sections.append(("lncRNA cold start", results, "per held-out lncRNA group"))

    if "stress_cold" in args.tasks:
        n_stress = ds.num_nodes["stress"]
        # 10 groups of stress terms, one held-out group per fold: holding out a
        # single term would give folds with 1-3 positives and useless estimates.
        rng = np.random.default_rng(4100)
        order = rng.permutation(n_stress)
        groups = np.array_split(order, args.folds)
        group_of_stress = np.full(n_stress, -1, dtype=np.int64)
        for gid, members in enumerate(groups):
            group_of_stress[members] = gid
        pair_group = group_of_stress[ds.ls_pairs[:, 1]]
        held = [g for g in range(args.folds) if (pair_group == g).any()]
        records = split_lib.build_group_holdout(
            ds.ls_pairs, pair_group, ds.num_nodes["lnc"], ds.num_nodes["stress"],
            held_groups=held, vary_axis=0, protocol="stress_cold",
        )
        split_lib.save(records, ds.ls_pairs, args.splits, "E5_stress_cold")
        results = [run_fold(ds, RunConfig(**{**cfg.as_dict(), "tag": "E5_stress_cold"}), split)
                   for split in records]
        write_records(results, out_dir, "e5_stress_cold")
        all_records.extend(results)
        sections.append(("stress cold start", results, "per held-out stress term"))

    if "loso" in args.tasks:
        pair_species, names = species_pairs(ds, args.repo_dataset)
        valid = pair_species >= 0
        print(f"[loso] {int(valid.sum())} of {len(ds.ls_pairs)} pairs carry a species label")
        held = [i for i in range(len(names)) if (pair_species == i).any()]
        records = split_lib.build_group_holdout(
            ds.ls_pairs, pair_species, ds.num_nodes["lnc"], ds.num_nodes["stress"],
            held_groups=held, vary_axis=1, protocol="loso",
        )
        for record in records:
            record["group"] = names[int(record["group"])] if record["group"].isdigit() else record["group"]
        split_lib.save(records, ds.ls_pairs, args.splits, "E5_loso")
        results = []
        for split in records:
            tag = f"E5_loso_{split['group']}"
            results.append(run_fold(ds, RunConfig(**{**cfg.as_dict(), "tag": tag}), split))
        write_records(results, out_dir, "e5_loso")
        all_records.extend(results)
        sections.append(("leave-one-species-out", results, "per held-out species"))

    lines = ["# E5 - cold start and cross-species", "",
             f"epochs={args.epochs}, training negatives 1:1, test candidates 1:1 "
             "(kept within the held-out node group).", ""]
    for title, records, note in sections:
        lines += [f"## {title}", "", f"_{note}_", "",
                  "| metric | mean | std | n |", "| --- | --- | --- | --- |"]
        stats = summarize(records)
        for key in ("auc", "aupr", "f1", "precision", "recall"):
            lines.append(f"| {key} | {stats[key]['mean']:.4f} | {stats[key]['std']:.4f} | "
                         f"{stats[key]['n']} |")
        lines.append("")
        if title.startswith("leave"):
            lines += ["| species | #positives | AUC | AUPR |", "| --- | --- | --- | --- |"]
            for record in records:
                lines.append(f"| {record['split'].get('group')} | {record['counts']['test_pos']} | "
                             f"{record['test']['auc']:.4f} | {record['test']['aupr']:.4f} |")
            lines += ["", "Species with 1-2 positives give unstable per-species estimates; "
                      "the pooled mean is reported but should not be read as a per-species ranking."]
            lines.append("")
    with open(os.path.join(out_dir, "e5_summary.md"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
