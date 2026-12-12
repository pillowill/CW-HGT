# -*- coding: utf-8 -*-
"""3-seed LMS heterogeneous network relation ablation under the primary CW-HGT (pair) model
on the fixed 8:1:1 split (partition seed 1000, model seeds 3047/3048/3049).

Conditions:
  - wo_LL: remove lncRNA-lncRNA similarity
  - wo_MM: remove miRNA-miRNA similarity
  - wo_SS: remove stress-stress similarity
  - wo_LM: remove predicted lncRNA-miRNA interactions
  - wo_MS: remove curated miRNA-stress associations
  - Full : complete LMS heterogeneous network (CW-HGT)
"""
from __future__ import annotations

import os
import sys
import json
import time
from pathlib import Path

PKG = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(PKG)
CODE = os.path.join(BASE, "code")
DATASET_CWD = BASE

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True
sys.path.insert(0, CODE)
os.chdir(DATASET_CWD)

from experiments.cli import take_argv
_ = take_argv()

import numpy as np
import torch
import dgl

from experiments.data import load_dataset, LS
from experiments import splits as split_lib
from experiments.network_ablation import REMOVED, remove_relation
from experiments.runner import (
    RunConfig, DEVICE, apply_config, build_task_graph, pairs_graph,
    metrics_at, best_threshold, score_pairs
)
from experiments.early_stopping import EarlyStopping
from causal_core import make_contexts, perturb_features
from CW_GNN import CW_GNN
from new_main import compute_loss
from ranger import Ranger


class PairHeadPredictor(torch.nn.Module):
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
    def __init__(self, in_feats, h_feats, out_feats, *a, **kw):
        super().__init__(in_feats, h_feats, out_feats, *a, **kw)
        self.predictor = PairHeadPredictor(out_feats)


CONDITIONS = ["wo_LL", "wo_MM", "wo_SS", "wo_LM", "wo_MS", "Full"]


def run_one(ds, ms, cond, seed):
    t0 = time.time()
    train_pos = ds.ls_pairs[ms["train"]]
    val_pos = ds.ls_pairs[ms["val"]]
    test_pos = ds.ls_pairs[ms["test"]]
    train_neg = ms["train_neg"][:len(train_pos)]
    val_neg = ms["val_neg"][:len(val_pos)]
    test_neg = ms["test_neg"][:len(test_pos)]

    cfg = RunConfig(
        tag=f"lms_{cond}", walk_type="CW",
        weight_mode="inverse_conditional",
        epochs=200, causal_mode="perturb", perturb_mode="dropout",
        perturb_drop_rate=0.3, walk_start_type="all", selection="greedy",
        multi_walk=1, subgraph_budget=0, edge_weight_mode="none",
        seed_offset=seed - 3047, neg_ratio=1,
    )
    apply_config(cfg)
    dgl.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    base_hg = ds.hg if cond == "Full" else remove_relation(ds.hg, cond)
    task_hg = build_task_graph(ds, train_pos, base_hg=base_hg)
    adj = ds.data.get_adj(task_hg)

    contexts, perturb_mask = make_contexts(adj, mode=cfg.causal_mode, seed=seed, buckets=3)
    feats = {ntype: values.clone() for ntype, values in ds.features.items()}
    train_feats = {
        ntype: torch.from_numpy(perturb_features(
            ds.features[ntype].numpy(),
            perturb_mask[ds.block[ntype][0]:ds.block[ntype][1]],
            mode=cfg.perturb_mode, drop_rate=cfg.perturb_drop_rate, seed=seed))
        for ntype in ("lnc", "mi", "stress")
    }

    node_dict = {ntype: i for i, ntype in enumerate(ds.hg.ntypes)}
    edge_dict = {etype: i for i, etype in enumerate(ds.hg.etypes)}
    in_dims = [ds.features["lnc"].shape[1], ds.features["mi"].shape[1],
               ds.features["stress"].shape[1]]

    model = CW_GNN_PairHead(
        in_dims, cfg.hid_dim, cfg.out_dim, adj, contexts, cfg.p, cfg.q,
        cfg.walk_length, int(0.4 * cfg.walk_length), node_dict, edge_dict,
        n_layers=cfg.n_layers, n_headers=cfg.n_headers,
        multi_n=cfg.multi_walk, is_hetero=cfg.is_hetero
    ).to(DEVICE)
    optimizer = Ranger(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    pos_g = pairs_graph(ds, train_pos).to(DEVICE)
    neg_g = pairs_graph(ds, train_neg).to(DEVICE)
    val_pos_g = pairs_graph(ds, val_pos).to(DEVICE)
    val_neg_g = pairs_graph(ds, val_neg).to(DEVICE)

    stopper = EarlyStopping(20)
    best_state = None
    model.train()
    for epoch in range(1, 201):
        pos_score, neg_score, _ = model(adj, adj, train_feats, pos_g, neg_g, LS)
        loss = compute_loss(pos_score, neg_score)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            vp, vn, _ = model(adj, adj, feats, val_pos_g, val_neg_g, LS)
            val_loss = float(compute_loss(vp, vn).item())
        if stopper.update(epoch, val_loss):
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.train()
        if stopper.stopped_epoch:
            break

    model.load_state_dict(best_state)
    model.eval()
    bundle = {"model": model, "adj": adj, "feats": feats}

    val_scores = score_pairs(ds, bundle, np.concatenate([val_pos, val_neg]))
    val_y = np.r_[np.ones(len(val_pos)), np.zeros(len(val_neg))]
    thr, _ = best_threshold(val_y, val_scores)

    test_scores = score_pairs(ds, bundle, np.concatenate([test_pos, test_neg]))
    test_y = np.r_[np.ones(len(test_pos)), np.zeros(len(test_neg))]
    m = metrics_at(test_y, test_scores, thr)

    return {
        "condition": cond,
        "seed": seed,
        "best_epoch": stopper.best_epoch,
        "auc": m["auc"],
        "ap": m["aupr"],
        "pre": m["precision"],
        "rec": m["recall"],
        "acc": m["accuracy"],
        "f1": m["f1"],
        "seconds": round(time.time() - t0, 2),
    }


def main():
    ds = load_dataset()
    _, main_splits = split_lib.load(os.path.join(BASE, "splits"), "fixed_8_1_1_seed1000")
    ms = main_splits[0]
    seeds = [3047, 3048, 3049]
    rows = []
    for cond in CONDITIONS:
        for seed in seeds:
            r = run_one(ds, ms, cond, seed)
            rows.append(r)
            print(
                f"[LMS-Abl] {cond:6s} seed={seed} AUC={r['auc']:.4f} AP={r['ap']:.4f} "
                f"PRE={r['pre']:.4f} REC={r['rec']:.4f} ACC={r['acc']:.4f} F1={r['f1']:.4f} ({r['seconds']}s)",
                flush=True,
            )

    summary = {}
    for cond in CONDITIONS:
        sub = [r for r in rows if r["condition"] == cond]
        summary[cond] = {
            k: [float(np.mean([r[k] for r in sub])), float(np.std([r[k] for r in sub], ddof=1))]
            for k in ("auc", "ap", "pre", "rec", "acc", "f1")
        }
    out_path = Path(PKG) / "suite_lms_ablation_pair.json"
    out_path.write_text(json.dumps({"rows": rows, "summary": summary}, indent=2), encoding="utf-8")
    print("\n=== LMS RELATION ABLATION SUMMARY (CW-HGT pair, 3 seeds) ===", flush=True)
    for cond, d in summary.items():
        print(
            f"  {cond:6s}: AUC={d['auc'][0]:.4f}+-{d['auc'][1]:.4f} | "
            f"AP={d['ap'][0]:.4f}+-{d['ap'][1]:.4f} | "
            f"PRE={d['pre'][0]:.4f}+-{d['pre'][1]:.4f} | "
            f"REC={d['rec'][0]:.4f}+-{d['rec'][1]:.4f} | "
            f"ACC={d['acc'][0]:.4f}+-{d['acc'][1]:.4f} | "
            f"F1={d['f1'][0]:.4f}+-{d['f1'][1]:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
