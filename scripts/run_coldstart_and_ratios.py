# -*- coding: utf-8 -*-
"""Plan B Remaining Experiments (Matched Marginal walk weight, 3 seeds 3047-3049):
1. Main 8:1:1 (Baseline, CB-IPW, CB-Resample): full metrics (AUC/AP/PRE/REC/ACC/F1)
   + Baseline evaluation-only shifted test ratios (1:5, 1:10) + subgraph edge keep rate.
2. Training negative-ratio sensitivity: 1:5 and 1:10 (val/test fixed at 1:1).
3. Grouped holdouts: lnc_cold, stress_cold, case_hidden (Salt/Drought/Light).
4. LMS 5-relation ablation: wo_LL, wo_MM, wo_SS, wo_LM, wo_MS, Full.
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
from experiments import splits as split_lib
from experiments.review_holdouts import build
from experiments.network_ablation import remove_relation
from experiments.runner import (
    RunConfig, DEVICE, apply_config, build_task_graph, pairs_graph,
    metrics_at, best_threshold, score_pairs
)
from experiments.early_stopping import EarlyStopping
from causal_core import make_contexts, perturb_features
from new_main import compute_loss
from ranger import Ranger

from run_cb_ipw_core import (
    CW_GNN_PairHead, causal_bootstrap_weights, weighted_compute_loss
)


def run_job(ds, train_pos, train_neg, val_pos, val_neg, test_pos, test_neg,
            seed, tag, arm="Baseline", neg_ratio=1, base_hg=None, extra_test_negs=None):
    t0 = time.time()
    cfg = RunConfig(
        tag=tag, walk_type="CW",
        weight_mode="matched_marginal",
        epochs=200, causal_mode="perturb", perturb_mode="dropout",
        perturb_drop_rate=0.3, walk_start_type="all", selection="greedy",
        multi_walk=1, subgraph_budget=0, edge_weight_mode="none",
        seed_offset=seed - 3047, neg_ratio=neg_ratio,
    )
    apply_config(cfg)
    dgl.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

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

    w_pos_np, w_neg_np = causal_bootstrap_weights(train_pos, train_neg, alpha=1.0, max_ratio=5.0)
    w_pos_t = torch.from_numpy(w_pos_np).float().to(DEVICE)
    w_neg_t = torch.from_numpy(w_neg_np).float().to(DEVICE)
    boot_rng = np.random.default_rng(seed + 10000)

    stopper = EarlyStopping(20)
    best_state = None
    model.train()
    for epoch in range(1, 201):
        if arm == "Baseline":
            pos_score, neg_score, _ = model(adj, adj, train_feats, pos_g, neg_g, LS)
            loss = compute_loss(pos_score, neg_score)
        elif arm == "CB-IPW":
            pos_score, neg_score, _ = model(adj, adj, train_feats, pos_g, neg_g, LS)
            loss = weighted_compute_loss(pos_score, neg_score, w_pos_t, w_neg_t)
        elif arm == "CB-Resample":
            p_prob = w_pos_np / w_pos_np.sum()
            n_prob = w_neg_np / w_neg_np.sum()
            idx_p = boot_rng.choice(len(train_pos), size=len(train_pos), replace=True, p=p_prob)
            idx_n = boot_rng.choice(len(train_neg), size=len(train_neg), replace=True, p=n_prob)
            pg_b = pairs_graph(ds, train_pos[idx_p]).to(DEVICE)
            ng_b = pairs_graph(ds, train_neg[idx_n]).to(DEVICE)
            pos_score, neg_score, _ = model(adj, adj, train_feats, pg_b, ng_b, LS)
            loss = compute_loss(pos_score, neg_score)
        else:
            raise ValueError(arm)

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

    # Count kept eligible auxiliary edges in the walk-induced subgraph
    kept_aux = None
    if hasattr(model, "_custom_g") and model._custom_g is not None:
        g_sub = model._custom_g
        aux_ets = [("lnc", "l_l", "lnc"), ("mi", "m_m", "mi"),
                   ("stress", "s_s", "stress"), ("lnc", "l_m", "mi")]
        kept_aux = int(sum(g_sub.num_edges(et) for et in aux_ets))

    extra = {}
    if extra_test_negs:
        for k, tneg in extra_test_negs.items():
            es = score_pairs(ds, bundle, np.concatenate([test_pos, tneg]))
            ey = np.r_[np.ones(len(test_pos)), np.zeros(len(tneg))]
            em = metrics_at(ey, es, thr)
            extra[k] = {"auc": em["auc"], "ap": em["aupr"], "f1": em["f1"]}

    return {
        "tag": tag,
        "arm": arm,
        "seed": seed,
        "best_epoch": stopper.best_epoch,
        "auc": m["auc"],
        "ap": m["aupr"],
        "pre": m["precision"],
        "rec": m["recall"],
        "acc": m["accuracy"],
        "f1": m["f1"],
        "kept_aux_edges": kept_aux,
        "extra_test": extra,
        "seconds": round(time.time() - t0, 2),
    }


def agg(rows, keys=("auc", "ap", "pre", "rec", "acc", "f1")):
    return {
        k: [float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows], ddof=1))]
        for k in keys
    }


def main():
    ds = load_dataset()
    _, main_splits = split_lib.load(os.path.join(BASE, "splits"), "fixed_8_1_1_seed1000")
    ms = main_splits[0]
    recs, _, _ = build(ds, "./dataset")
    seeds = [3047, 3048, 3049]

    tr_p = ds.ls_pairs[ms["train"]]
    va_p = ds.ls_pairs[ms["val"]]
    te_p = ds.ls_pairs[ms["test"]]
    tr_n1 = ms["train_neg"][:len(tr_p)]
    tr_n5 = ms["train_neg"][:5 * len(tr_p)]
    tr_n10 = ms["train_neg"][:10 * len(tr_p)]
    va_n1 = ms["val_neg"][:len(va_p)]
    te_n1 = ms["test_neg"][:len(te_p)]
    te_n5 = ms["test_neg"][:5 * len(te_p)]
    te_n10 = ms["test_neg"][:10 * len(te_p)]

    out_dir = Path(PKG)
    rec_path = out_dir / "planB_mm_remaining_records.jsonl"
    done = {}
    if rec_path.exists():
        for line in rec_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[(r["section"], r["name"], r["seed"])] = r

    def save_run(section, name, seed, res):
        res["section"] = section
        res["name"] = name
        done[(section, name, seed)] = res
        with rec_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(res) + "\n")
        print(
            f"[{section}:{name:12s}] seed={seed} AUC={res['auc']:.4f} AP={res['ap']:.4f} "
            f"F1={res['f1']:.4f} ({res['seconds']}s)",
            flush=True,
        )

    # 1. Main 8:1:1 (Baseline + CB-IPW + CB-Resample)
    for arm in ("Baseline", "CB-IPW", "CB-Resample"):
        for seed in seeds:
            if ("main", arm, seed) in done:
                continue
            extra_negs = {"test_1to5": te_n5, "test_1to10": te_n10} if arm == "Baseline" else None
            r = run_job(ds, tr_p, tr_n1, va_p, va_n1, te_p, te_n1, seed,
                        tag=f"mm_main_{arm}", arm=arm, neg_ratio=1, extra_test_negs=extra_negs)
            save_run("main", arm, seed, r)

    # 2. Training negative-ratio sensitivity (1:5, 1:10)
    for name, tr_n, nr in (("train_1to5", tr_n5, 5), ("train_1to10", tr_n10, 10)):
        for seed in seeds:
            if ("ratio", name, seed) in done:
                continue
            r = run_job(ds, tr_p, tr_n, va_p, va_n1, te_p, te_n1, seed,
                        tag=f"mm_{name}", arm="Baseline", neg_ratio=nr)
            save_run("ratio", name, seed, r)

    # 3. Grouped holdouts: lnc_cold, stress_cold, case_hidden
    for rec in recs:
        if rec["protocol"] not in ("lnc_cold", "stress_cold", "case_hidden"):
            continue
        pname = rec["protocol"]
        tp = ds.ls_pairs[rec["train"]]
        vp = ds.ls_pairs[rec["val"]]
        ep = ds.ls_pairs[rec["test"]]
        for seed in seeds:
            if ("holdout", pname, seed) in done:
                continue
            r = run_job(ds, tp, rec["train_neg"], vp, rec["val_neg"], ep, rec["test_neg"],
                        seed, tag=f"mm_{pname}", arm="Baseline", neg_ratio=1)
            save_run("holdout", pname, seed, r)

    # 4. LMS 5-relation ablation
    for cond in ("wo_LL", "wo_MM", "wo_SS", "wo_LM", "wo_MS", "Full"):
        base_hg = ds.hg if cond == "Full" else remove_relation(ds.hg, cond)
        for seed in seeds:
            if ("lms", cond, seed) in done:
                continue
            r = run_job(ds, tr_p, tr_n1, va_p, va_n1, te_p, te_n1, seed,
                        tag=f"mm_lms_{cond}", arm="Baseline", neg_ratio=1, base_hg=base_hg)
            save_run("lms", cond, seed, r)

    # Summarize all sections
    summary = {"main": {}, "ratio": {}, "test_shift": {}, "holdout": {}, "lms": {}}
    for arm in ("Baseline", "CB-IPW", "CB-Resample"):
        rows = [done[("main", arm, s)] for s in seeds]
        summary["main"][arm] = agg(rows)
        if arm == "Baseline":
            summary["main"]["kept_aux_edges"] = [r["kept_aux_edges"] for r in rows]
            for k in ("test_1to5", "test_1to10"):
                summary["test_shift"][k] = {
                    m: [float(np.mean([r["extra_test"][k][m] for r in rows])),
                        float(np.std([r["extra_test"][k][m] for r in rows], ddof=1))]
                    for m in ("auc", "ap", "f1")
                }

    for name in ("train_1to5", "train_1to10"):
        summary["ratio"][name] = agg([done[("ratio", name, s)] for s in seeds], ("auc", "ap", "f1"))

    for pname in ("lnc_cold", "stress_cold", "case_hidden"):
        summary["holdout"][pname] = agg([done[("holdout", pname, s)] for s in seeds], ("auc", "ap", "f1"))

    for cond in ("wo_LL", "wo_MM", "wo_SS", "wo_LM", "wo_MS", "Full"):
        summary["lms"][cond] = agg([done[("lms", cond, s)] for s in seeds], ("auc", "ap", "f1"))

    (out_dir / "planB_mm_remaining_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("\n=== PLAN B REMAINING SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
