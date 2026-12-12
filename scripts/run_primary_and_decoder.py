# -*- coding: utf-8 -*-
"""Route B: pair-level decoder head on the frozen CW-HGT backbone.

Two arms (see 路线B实验方案.md, frozen before any training):

  CW-HGT     dot-product decoder, byte-for-byte the frozen protocol (local
             paired control on this machine/GPU)
  CW-HGT-PH  identical backbone, decoder replaced by a pair-level MLP head
             z = [h_lnc ; h_stress ; h_lnc*h_stress] -> Linear(384,128) ->
             LeakyReLU -> Dropout(0.1) -> Linear(128,1)

Tasks: main (frozen fixed_8_1_1_seed1000) and the eight frozen LOSO species
folds (review_generalization_seed1000). Seeds 3047/3048/3049 on both arms
(54 runs). Everything else -- graph construction, walks, HGT, loss, optimizer,
early stopping, threshold rule -- is exactly run_one() from the frozen code.

Completed runs (run_meta.json + predictions present) are skipped, so an
interrupted batch resumes with the same command. Incremental flags:
--arms / --tasks / --folds / --seeds.

The training-loop code itself (repos/CW-HGT/code) is never modified; the PH
arm is wired in by swapping the predictor module at runtime. Bytecode writing
is disabled so the frozen code tree stays untouched.
"""
import os
import sys

PKG = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(PKG)
CODE = os.path.join(BASE, "code")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True
sys.path.insert(0, CODE)
os.chdir(PKG)  # './dataset' resolves to this package's assembled copy

from experiments.cli import take_argv

REAL_ARGV = take_argv()  # neutralize argv before set_params parses it

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import dgl

ARMS = ("CW-HGT", "CW-HGT-PH", "RW-HGT-PH", "N2VRW-HGT-PH", "HGT-PH")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_inputs():
    """Every manifest entry must match its source (or local copy) right now."""
    manifest = json.loads(open(os.path.join(PKG, "input_manifest.json"), encoding="utf-8").read())
    checked = 0
    for label, entry in manifest.items():
        digest = entry["sha256"]
        if label.startswith("payload/dataset/") or label.startswith("repos/dataset/"):
            rel = label.split("/", 1)[1].split("/", 1)[1]
            local = os.path.join(PKG, "dataset", rel)
            assert os.path.isfile(local), f"missing assembled dataset file: {local}"
            assert sha256(local) == digest, f"dataset copy drifted: {label}"
        elif label.startswith("code/"):
            rel = label[len("code/"):]
            src = os.path.join(CODE, *rel.split("/"))
            assert sha256(src) == digest, f"frozen code changed since freeze: {label}"
        else:
            raise AssertionError(f"unknown manifest label: {label}")
        checked += 1
    print(f"[inputs] {checked} manifest entries verified", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arms", default="all", help="all | CW-HGT | CW-HGT-PH | comma list")
    p.add_argument("--tasks", default="all",
                   help="all | main | loso | cold | case | ratio | comma list "
                        "(cold=fold0/1, case=fold10, ratio=train 1:5 & 1:10 on main split)")
    p.add_argument("--folds", default="2,3,4,5,6,7,8,9", help="LOSO fold numbers")
    p.add_argument("--seeds", default="3047,3048,3049")
    args = p.parse_args(REAL_ARGV[1:])
    args.epochs = 200
    args.patience = 20
    seeds = [int(x) for x in str(args.seeds).split(",") if x.strip()]
    folds = [int(x) for x in str(args.folds).split(",") if x.strip()]
    arms = list(ARMS) if args.arms == "all" else [a.strip() for a in args.arms.split(",") if a.strip()]
    tasks = ["main", "loso"] if args.tasks == "all" else [t.strip() for t in args.tasks.split(",") if t.strip()]
    for a in arms:
        assert a in ARMS, a

    verify_inputs()

    from experiments.data import load_dataset
    from experiments import splits as split_lib
    from experiments.review_holdouts import build, verify_split
    from experiments import runner as runner_mod
    from experiments import run_fixed_811 as fixed_mod
    from experiments.run_fixed_811 import run_one
    from CW_GNN import CW_GNN
    import dgl.function as fn

    ds = load_dataset()

    # ---- frozen splits -------------------------------------------------- #
    main_dir = os.path.join(BASE, "splits")
    manifest_main, frozen_main = split_lib.load(main_dir, "fixed_8_1_1_seed1000")
    assert manifest_main["pairs_sha256"] == split_lib.pairs_hash(ds.ls_pairs)
    main_split = frozen_main[0]
    assert (len(main_split["train"]), len(main_split["val"]), len(main_split["test"])) == (202, 25, 25)

    gen_dir = os.path.join(BASE, "results_generalization_cases_811", "split")
    records_rebuilt, _, _ = build(ds, "./dataset")
    _, frozen_gen = split_lib.load(gen_dir, "review_generalization_seed1000")
    assert len(records_rebuilt) == len(frozen_gen) == 11
    for a, b in zip(records_rebuilt, frozen_gen):
        for key in ["train", "val", "test", "train_neg", "val_neg", "test_neg"]:
            np.testing.assert_array_equal(a[key], b[key])
    print("[splits] rebuilt LOSO == persisted for all 11 records", flush=True)
    # Train from the REBUILT records (they carry heldout_axis / heldout_nodes
    # metadata that split_lib.load does not persist; arrays are asserted equal
    # above, exactly as run_review_generalization.py does).
    loso_records = {r["fold"]: r for r in records_rebuilt if r["protocol"] == "loso"}
    gen_records = {r["fold"]: r for r in records_rebuilt if r["protocol"] != "loso"}
    assert set(gen_records) == {0, 1, 10}, sorted(gen_records)
    COLD_FOLDS, CASE_FOLDS, RATIO_VALUES = [0, 1], [10], [5, 10]

    # ---- arms ------------------------------------------------------------ #
    class PairHeadPredictor(torch.nn.Module):
        """Frozen head: z=[h_src;h_dst;h_src*h_dst] -> MLP. No normalization."""

        def __init__(self, dim, dropout=0.1):
            super().__init__()
            self.net = torch.nn.Sequential(
                torch.nn.Linear(3 * dim, dim), torch.nn.LeakyReLU(),
                torch.nn.Dropout(dropout), torch.nn.Linear(dim, 1))

        def forward(self, graph, h, etype):
            with graph.local_scope():
                graph.ndata["h"] = h

                def pair_message(edges):
                    return {"z": torch.cat([edges.src["h"], edges.dst["h"],
                                            edges.src["h"] * edges.dst["h"]], dim=-1)}

                graph.apply_edges(pair_message, etype=etype)
                return self.net(graph.edges[etype].data["z"]).squeeze(-1)

    class CW_GNN_PairHead(CW_GNN):
        """Same backbone; only the decoder module is replaced."""

        def __init__(self, in_feats, h_feats, out_feats, *a, **kw):
            super().__init__(in_feats, h_feats, out_feats, *a, **kw)
            assert kw.get("is_hetero", False) is True
            self.predictor = PairHeadPredictor(out_feats)

    original_cw_gnn = runner_mod.CW_GNN
    # Promotion addendum (路线B转正整合预注册.md): pair-decoder arms for the
    # remaining backbone variants. Runtime patch only; frozen files untouched.
    fixed_mod.VARIANTS.update({"CW-HGT-PH": "CW", "RW-HGT-PH": "RW",
                               "N2VRW-HGT-PH": "N2VRW", "HGT-PH": None})

    def inspect_loso(ds_, bundle, split):
        axis = split["heldout_axis"]
        held = split["heldout_nodes"]
        a0, a1 = ds_.block["lnc"]
        s0, s1 = ds_.block["stress"]
        block = bundle["adj"][a0:a1, s0:s1]
        if axis == 0:
            assert not np.any(block[held, :])
        else:
            assert not np.any(block[:, held])
        assert bundle["model"].start_nodes == list(range(725))
        return {"all_725_nodes_start_walks": True,
                "heldout_associations_absent_from_training_graph": True,
                "heldout_nodes": len(held), "heldout_axis": axis}

    records_path = os.path.join(PKG, "records.jsonl")
    records = []
    if os.path.exists(records_path):
        with open(records_path, encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]

    sources = {}
    for name in ["run_pair_head.py", "setup_inputs.py", "verify_and_report.py",
                 "路线B实验方案.md"]:
        fp = os.path.join(PKG, name)
        if os.path.isfile(fp):
            sources[name] = sha256(fp)
    sources_note = {"package_scripts": sources, "code_root": CODE}

    print(f"[plan] arms={arms} tasks={tasks} folds={folds} seeds={seeds}", flush=True)
    queue = []
    for seed in seeds:
        if "main" in tasks:
            for arm in arms:
                queue.append(("main", None, seed, arm))
        if "loso" in tasks:
            for fold in folds:
                for arm in arms:
                    queue.append(("loso", fold, seed, arm))
        if "cold" in tasks:
            for fold in COLD_FOLDS:
                for arm in arms:
                    queue.append(("cold", fold, seed, arm))
        if "case" in tasks:
            for fold in CASE_FOLDS:
                for arm in arms:
                    queue.append(("case", fold, seed, arm))
        if "ratio" in tasks:
            for ratio in RATIO_VALUES:
                for arm in arms:
                    queue.append(("ratio", ratio, seed, arm))

    for task, fold, seed, arm in queue:
        if task == "main":
            split = main_split
            folder = os.path.join(PKG, "main", f"seed{seed}", arm)
            group = "fixed_8_1_1"
        elif task == "ratio":
            split = main_split
            folder = os.path.join(PKG, f"ratio{fold}", f"seed{seed}", arm)
            group = f"fixed_8_1_1_train1to{fold}"
        elif task == "loso":
            split = loso_records[fold]
            folder = os.path.join(PKG, "loso", f"fold{fold}", f"seed{seed}", arm)
            group = split["group"]
        else:
            split = gen_records[fold]
            folder = os.path.join(PKG, task, f"fold{fold}", f"seed{seed}", arm)
            group = split["group"]
        meta_path = os.path.join(folder, "run_meta.json")
        pred_path = os.path.join(folder, f"{arm}_predictions.npz")
        if os.path.isfile(meta_path) and os.path.isfile(pred_path):
            record = json.loads(open(meta_path, encoding="utf-8").read())["record"]
            records = [r for r in records
                       if not (r["arm"] == arm and r["task"] == task
                               and r["fold"] == fold and r["seed"] == seed)]
            records.append(record)
            print(f"[skip] {task} fold={fold} seed={seed} {arm} already completed", flush=True)
            continue
        os.makedirs(folder, exist_ok=True)
        args.seed = seed
        args.train_neg_ratio = fold if task == "ratio" else 1
        args.multi_walk = 1
        runner_mod.CW_GNN = CW_GNN_PairHead if arm.endswith("-PH") else original_cw_gnn
        if task in ("loso", "cold", "case"):
            verify_split(ds, split)
            inspector = lambda b: inspect_loso(ds, b, split)
        else:
            inspector = None
        started = time.perf_counter()
        print(f"[start] {task} fold={fold} seed={seed} arm={arm}", flush=True)
        record = run_one(ds, split, arm, args, Path(folder),
                         inspect_bundle=inspector)
        if task in ("loso", "cold", "case"):
            record["split"] = {"protocol": split["protocol"], "repeat": 0,
                               "fold": fold, "group": group}
        elif task == "ratio":
            record["split"] = {"protocol": "fixed_8_1_1", "repeat": 0, "fold": 0,
                               "group": group, "train_neg_ratio": fold}
        else:
            record["split"] = {"protocol": "fixed_8_1_1", "repeat": 0, "fold": 0, "group": group}
        z = np.load(pred_path)
        threshold = float(np.mean(z["test_scores"], dtype=np.float64))
        from experiments.runner import metrics_at
        record["test_probability_mean_threshold"] = threshold
        record["test_probability_mean"] = metrics_at(z["test_labels"], z["test_scores"], threshold)
        record["arm"] = arm
        record["task"] = task
        record["fold"] = fold
        record["seed"] = seed
        record["package_sources"] = sources_note
        meta = {"task": task, "fold": fold, "group": group, "seed": seed,
                "arm": arm, "record": record}
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=1, ensure_ascii=False)
        records = [r for r in records
                   if not (r["arm"] == arm and r["task"] == task
                           and r["fold"] == fold and r["seed"] == seed)]
        records.append(record)
        with open(records_path, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        t = record["test"]
        print(f"[done] {task} fold={fold} seed={seed} arm={arm} "
              f"auc={t['auc']:.4f} aupr={t['aupr']:.4f} ({time.perf_counter()-started:.0f}s)",
              flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"[records] {len(records)} runs -> {records_path}", flush=True)
    done = {(r["task"], r["fold"], r["seed"], r["arm"]) for r in records}
    missing = [q for q in queue if (q[0], q[1], q[2], q[3]) not in done]
    if missing:
        print(f"[pending] {len(missing)} runs not yet completed", flush=True)
    else:
        print("[batch] all requested runs completed", flush=True)


if __name__ == "__main__":
    main()
