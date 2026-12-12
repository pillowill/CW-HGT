# -*- coding: utf-8 -*-
"""Plan B Gate Experiment: Matched Marginal walk weight on 8-species LOSO (3 seeds)
comparing 4 arms on identical frozen folds:
  - Baseline         (unweighted)
  - CB-IPW           (true S_deg back-door inverse-probability weighting)
  - CB-Resample      (Alg. 1 stochastic resampling)
  - CB-IPW-Shuffled  (within-class permuted negative control)
"""
from __future__ import annotations

import os
import sys
import json
import time
from pathlib import Path
from collections import defaultdict

PKG = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(PKG)
CODE = os.path.join(BASE, "code")
CB_DIR = os.path.join(BASE, "scripts")
DATASET_CWD = BASE

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True
sys.path.insert(0, CODE)
sys.path.insert(0, CB_DIR)
os.chdir(DATASET_CWD)

from experiments.cli import take_argv
_ = take_argv()

import numpy as np
import torch
import dgl

from experiments.data import load_dataset, LS
from experiments.review_holdouts import build
from experiments.runner import (
    RunConfig, DEVICE, apply_config, build_task_graph, pairs_graph,
    metrics_at, best_threshold, score_pairs
)
from experiments.early_stopping import EarlyStopping
from causal_core import make_contexts, perturb_features
from new_main import compute_loss
from ranger import Ranger

from run_cb_ipw_core import (
    CW_GNN_PairHead, causal_bootstrap_weights,
    build_stress_matched_negatives, weighted_compute_loss
)


def run_one(ds, train_pos, train_neg, val_pos, val_neg, test_pos, test_neg,
            deconf_test_neg, arm_name, seed, epochs=200, patience=20):
    t0 = time.time()
    cfg = RunConfig(
        tag=f"mm_{arm_name}", walk_type="CW",
        weight_mode="matched_marginal",
        epochs=epochs, causal_mode="perturb", perturb_mode="dropout",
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

    task_hg = build_task_graph(ds, train_pos)
    adj = ds.data.get_adj(task_hg)

    test_keys = {tuple(map(int, p)) for p in test_pos}
    train_keys = {tuple(map(int, p)) for p in train_pos}
    assert not (test_keys & train_keys), "train/test positive overlap!"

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

    w_pos_np, w_neg_np = causal_bootstrap_weights(train_pos, train_neg, alpha=1.0, max_ratio=5.0)
    if arm_name == "CB-IPW-Shuffled":
        shuf_rng = np.random.default_rng(seed + 77777)
        w_pos_np = shuf_rng.permutation(w_pos_np)
        w_neg_np = shuf_rng.permutation(w_neg_np)
    w_pos_t = torch.from_numpy(w_pos_np).float().to(DEVICE)
    w_neg_t = torch.from_numpy(w_neg_np).float().to(DEVICE)
    boot_rng = np.random.default_rng(seed + 10000)

    stopper = EarlyStopping(patience)
    best_state = None
    model.train()
    for epoch in range(1, epochs + 1):
        if arm_name == "Baseline":
            pos_score, neg_score, _ = model(adj, adj, train_feats, pos_g, neg_g, LS)
            loss = compute_loss(pos_score, neg_score)
        elif arm_name in ("CB-IPW", "CB-IPW-Shuffled"):
            pos_score, neg_score, _ = model(adj, adj, train_feats, pos_g, neg_g, LS)
            loss = weighted_compute_loss(pos_score, neg_score, w_pos_t, w_neg_t)
        elif arm_name == "CB-Resample":
            p_prob = w_pos_np / w_pos_np.sum()
            n_prob = w_neg_np / w_neg_np.sum()
            idx_p = boot_rng.choice(len(train_pos), size=len(train_pos), replace=True, p=p_prob)
            idx_n = boot_rng.choice(len(train_neg), size=len(train_neg), replace=True, p=n_prob)
            pg_b = pairs_graph(ds, train_pos[idx_p]).to(DEVICE)
            ng_b = pairs_graph(ds, train_neg[idx_n]).to(DEVICE)
            pos_score, neg_score, _ = model(adj, adj, train_feats, pg_b, ng_b, LS)
            loss = compute_loss(pos_score, neg_score)
        else:
            raise ValueError(arm_name)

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
    std_m = metrics_at(test_y, test_scores, thr)

    deconf_m = None
    if deconf_test_neg is not None:
        d_scores = score_pairs(ds, bundle, np.concatenate([test_pos, deconf_test_neg]))
        d_y = np.r_[np.ones(len(test_pos)), np.zeros(len(deconf_test_neg))]
        deconf_m = metrics_at(d_y, d_scores, thr)

    return {
        "arm": arm_name,
        "seed": seed,
        "best_epoch": stopper.best_epoch,
        "std_auc": std_m["auc"],
        "std_ap": std_m["aupr"],
        "std_f1": std_m["f1"],
        "deconf_auc": deconf_m["auc"] if deconf_m else None,
        "deconf_ap": deconf_m["aupr"] if deconf_m else None,
        "seconds": round(time.time() - t0, 2),
    }


def main():
    ds = load_dataset()
    recs, _, _ = build(ds, "./dataset")
    seeds = [3047, 3048, 3049]
    arms = ["Baseline", "CB-IPW", "CB-Resample", "CB-IPW-Shuffled"]

    tasks = []
    for r in recs:
        if r["protocol"] != "loso":
            continue
        tr_p = ds.ls_pairs[r["train"]]
        va_p = ds.ls_pairs[r["val"]]
        te_p = ds.ls_pairs[r["test"]]
        tr_n = r["train_neg"]
        va_n = r["val_neg"]
        te_n = r["test_neg"]
        forb = set(ds.ls_set) | set(map(tuple, tr_n)) | set(map(tuple, va_n)) | set(map(tuple, te_n))
        dn = build_stress_matched_negatives(ds, te_p, forb, seed=9100 + r["fold"])
        tasks.append((r["group"], tr_p, tr_n, va_p, va_n, te_p, te_n, dn))

    out_dir = Path(PKG)
    rec_path = out_dir / "planB_mm_loso_records.jsonl"
    done = set()
    results = []
    if rec_path.exists():
        for line in rec_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                results.append(row)
                done.add((row["group"], row["seed"], row["arm"]))

    for group, tr_p, tr_n, va_p, va_n, te_p, te_n, dn in tasks:
        for seed in seeds:
            for arm in arms:
                if (group, seed, arm) in done:
                    continue
                res = run_one(ds, tr_p, tr_n, va_p, va_n, te_p, te_n, dn, arm, seed)
                res["group"] = group
                res["n_test_pos"] = int(len(te_p))
                results.append(res)
                with rec_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(res) + "\n")
                print(
                    f"[MM-LOSO:{group:20s}] seed={seed} {arm:15s} "
                    f"std={res['std_auc']:.4f}/{res['std_ap']:.4f} "
                    f"deconf={res['deconf_auc']:.4f} ({res['seconds']}s)",
                    flush=True,
                )

    summary = {}
    for arm in arms:
        arm_rows = [r for r in results if r["arm"] == arm]
        w_aucs, w_aps, m_aucs, m_aps, d_aucs, ath_aucs = [], [], [], [], [], []
        for s in seeds:
            lr = [r for r in arm_rows if r["seed"] == s]
            tot = sum(r["n_test_pos"] for r in lr)
            w_aucs.append(sum(r["n_test_pos"] * r["std_auc"] for r in lr) / tot)
            w_aps.append(sum(r["n_test_pos"] * r["std_ap"] for r in lr) / tot)
            m_aucs.append(float(np.mean([r["std_auc"] for r in lr])))
            m_aps.append(float(np.mean([r["std_ap"] for r in lr])))
            d_aucs.append(sum(r["n_test_pos"] * r["deconf_auc"] for r in lr) / tot)
            ath = [r["std_auc"] for r in lr if r["group"] == "Arabidopsis thaliana"]
            if ath:
                ath_aucs.append(ath[0])

        def _ms(v):
            return [float(np.mean(v)), float(np.std(v, ddof=1))]

        summary[arm] = {
            "loso_std_w_auc": _ms(w_aucs),
            "loso_std_w_ap": _ms(w_aps),
            "loso_std_m_auc": _ms(m_aucs),
            "loso_std_m_ap": _ms(m_aps),
            "loso_deconf_w_auc": _ms(d_aucs),
            "ath_auc": _ms(ath_aucs),
        }

    (out_dir / "planB_mm_loso_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== PLAN B GATE SUMMARY (Matched Marginal, 8-species LOSO, 3 seeds) ===", flush=True)
    for arm, d in summary.items():
        print(
            f"  {arm:15s}: wAUC={d['loso_std_w_auc'][0]:.4f}+-{d['loso_std_w_auc'][1]:.4f} | "
            f"wAP={d['loso_std_w_ap'][0]:.4f}+-{d['loso_std_w_ap'][1]:.4f} | "
            f"mAUC={d['loso_std_m_auc'][0]:.4f} | "
            f"deconf={d['loso_deconf_w_auc'][0]:.4f}+-{d['loso_deconf_w_auc'][1]:.4f} | "
            f"Ath={d['ath_auc'][0]:.4f}+-{d['ath_auc'][1]:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
