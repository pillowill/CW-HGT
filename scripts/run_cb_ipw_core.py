# -*- coding: utf-8 -*-
"""Stage C2: Back-door Causal Bootstrapping (Little & Badawy 2020, Alg. 1)
for deconfounding stress-degree shortcut bias in plant lncRNA-stress link prediction.

Pre-registered evaluation (2026-12-02, isolated from Route A final package):
- Backbone: CW-HGT-PH (pair-level interaction decoder, frozen architecture & protocol)
- Confounder S: training stress-degree stratum (3 bins: low / mid / high), computed
  STRICTLY from training positives only (zero leakage).
- Treatment/Target Y: link label in {0, 1} on training pairs.
- Causal Bootstrapping weights (Little & Badawy 2020, Eq. 5 & Alg. 1):
    w_i = 1 / (N * p_hat(y_i | S_i)),  p_hat(y | s) = (n(y, s) + alpha) / (n(s) + 2*alpha)
  normalized within each class (pos / neg) with clip to avoid extreme variance.
- Arms (all sharing identical walk subgraph, HGT init, features, optimizer, early stopping):
    1. Baseline        : standard unweighted training (reproduces CW-HGT-PH)
    2. CB-IPW          : Back-door Causal Bootstrapping weighted BCE loss (exact IPW expectation)
    3. CB-Resample     : Back-door Causal Bootstrapping stochastic resampling per epoch (Alg. 1)
- Evaluation regimes (both standard AND stress-degree-matched deconfounded test sets!):
    * Main split (fixed_8_1_1_seed1000):
        - standard test (25 pos vs 25 uniform neg)
        - deconfounded test (25 pos vs 25 stress-degree-matched neg, eliminating degree shortcut!)
    * Stress cold-start (fold 1, 9 unseen-stress pos vs 9 neg; degree shortcut AUC == 0.5000)
    * Multi-stress case holdout (fold 10, Salt/Drought/Light, 103 pos vs 103 neg; degree shortcut == 0.5000)
    * Eight-species LOSO (folds 2..9, 252 pos):
        - standard LOSO test
        - deconfounded LOSO test (stress-degree-matched negatives where feasible)
- Seeds: 3047, 3048, 3049.
"""
from __future__ import annotations

import os
import sys
import json
import time
import argparse
from collections import Counter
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
REAL_ARGV = take_argv()

import numpy as np
import torch
import torch.nn.functional as F
import dgl
from sklearn.metrics import roc_auc_score, average_precision_score

from experiments.data import load_dataset, LS
from experiments import splits as split_lib
from experiments.review_holdouts import build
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


def stress_degree_strata(train_pos, pairs):
    """Assign each pair (l, s) to a stress-degree stratum using ONLY train_pos."""
    deg = Counter(int(p[1]) for p in train_pos)
    vals = sorted(deg.values())
    if not vals:
        return np.zeros(len(pairs), dtype=np.int64)
    q1 = max(1, int(np.quantile(vals, 0.50)))
    q2 = max(q1 + 1, int(np.quantile(vals, 0.80)))
    strata = []
    for _, s in pairs:
        d = deg.get(int(s), 0)
        if d == 0:
            strata.append(0)
        elif d <= q1:
            strata.append(1)
        elif d <= q2:
            strata.append(2)
        else:
            strata.append(3)
    return np.asarray(strata, dtype=np.int64)


def causal_bootstrap_weights(train_pos, train_neg, alpha=1.0, max_ratio=5.0):
    """Little & Badawy (2020) Algorithm 1 back-door weights: w_i = 1 / (N * p_hat(y_i | S_i)).

    Computed strictly on training pairs (train_pos, train_neg).
    Normalized to mean=1 within positives and within negatives separately, with
    gentle clipping [1/max_ratio, max_ratio] for finite-sample stability.
    """
    all_pairs = np.vstack([train_pos, train_neg])
    y = np.r_[np.ones(len(train_pos), dtype=np.int64), np.zeros(len(train_neg), dtype=np.int64)]
    S = stress_degree_strata(train_pos, all_pairs)

    n_s = Counter(S.tolist())
    n_ys = Counter(zip(y.tolist(), S.tolist()))
    N = len(y)
    raw_w = np.zeros(N, dtype=np.float64)
    for i in range(N):
        yi, si = int(y[i]), int(S[i])
        p_y_given_s = (n_ys[(yi, si)] + alpha) / (n_s[si] + 2.0 * alpha)
        raw_w[i] = 1.0 / (N * p_y_given_s)

    w_pos = raw_w[:len(train_pos)]
    w_neg = raw_w[len(train_pos):]
    w_pos = np.clip(w_pos / np.mean(w_pos), 1.0 / max_ratio, max_ratio)
    w_neg = np.clip(w_neg / np.mean(w_neg), 1.0 / max_ratio, max_ratio)
    w_pos = w_pos / np.mean(w_pos)
    w_neg = w_neg / np.mean(w_neg)
    return w_pos, w_neg


def build_stress_matched_negatives(ds, test_pos, forbidden_pairs, seed=9001):
    """Construct a deconfounded test negative set matching the EXACT stress distribution
    of test_pos (so stress-degree shortcut AUC is mathematically 0.5000)."""
    rng = np.random.default_rng(seed)
    n_lnc = ds.num_nodes["lnc"]
    used = set(forbidden_pairs)
    neg = []
    for _, s in test_pos:
        s = int(s)
        cands = [(l, s) for l in range(n_lnc) if (l, s) not in used]
        if not cands:
            return None
        chosen = cands[int(rng.integers(0, len(cands)))]
        neg.append(chosen)
        used.add(chosen)
    return np.asarray(neg, dtype=np.int64).reshape(-1, 2)


def weighted_compute_loss(pos_score, neg_score, w_pos, w_neg):
    """Weighted BCE + weighted pairwise margin loss (reduces to compute_loss when w=1)."""
    pos_labels = torch.ones_like(pos_score)
    neg_labels = torch.zeros_like(neg_score)
    labels = torch.cat([pos_labels, neg_labels])
    scores = torch.cat([pos_score, neg_score])
    weights = torch.cat([w_pos, w_neg])
    bce_per = F.binary_cross_entropy(torch.sigmoid(scores), labels, reduction="none")
    loss1 = (bce_per * weights).mean()
    n_edges = pos_score.shape[0]
    margin_per = (1 - pos_score.unsqueeze(1) + neg_score.view(n_edges, -1)).clamp(min=0)
    pair_w = 0.5 * (w_pos.unsqueeze(1) + w_neg.view(n_edges, -1))
    loss2 = (margin_per * pair_w).mean()
    return (loss1 + loss2) / 2.0


def run_arm(ds, train_pos, train_neg, val_pos, val_neg, test_pos, test_neg,
            deconf_test_neg, arm_name, seed, epochs=200, patience=20):
    t0 = time.time()
    cfg = RunConfig(
        tag=arm_name, walk_type="CW", epochs=epochs,
        causal_mode="perturb", perturb_mode="dropout", perturb_drop_rate=0.3,
        walk_start_type="all", selection="greedy", multi_walk=1,
        subgraph_budget=0, edge_weight_mode="none",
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

    # Leakage assertion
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
        elif arm_name == "CB-IPW":
            pos_score, neg_score, _ = model(adj, adj, train_feats, pos_g, neg_g, LS)
            loss = weighted_compute_loss(pos_score, neg_score, w_pos_t, w_neg_t)
        elif arm_name == "CB-Resample":
            # Exact Little & Badawy Alg. 1: weighted bootstrap resampling with replacement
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
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", default="3047,3048,3049")
    p.add_argument("--arms", default="Baseline,CB-IPW,CB-Resample")
    p.add_argument("--tasks", default="main,stress_cold,case_hidden,loso")
    args = p.parse_args(REAL_ARGV[1:])
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    arms = [x.strip() for x in args.arms.split(",") if x.strip()]
    wanted_tasks = {x.strip() for x in args.tasks.split(",") if x.strip()}

    ds = load_dataset()
    _, main_splits = split_lib.load(os.path.join(BASE, "splits"), "fixed_8_1_1_seed1000")
    ms = main_splits[0]
    recs, _, _ = build(ds, "./dataset")

    tasks = []
    # 1. Main split
    if "main" in wanted_tasks:
        tr_p = ds.ls_pairs[ms["train"]]
        va_p = ds.ls_pairs[ms["val"]]
        te_p = ds.ls_pairs[ms["test"]]
        tr_n = ms["train_neg"][:len(tr_p)]
        va_n = ms["val_neg"][:len(va_p)]
        te_n = ms["test_neg"][:len(te_p)]
        forb = set(ds.ls_set) | set(map(tuple, tr_n)) | set(map(tuple, va_n)) | set(map(tuple, te_n))
        deconf_n = build_stress_matched_negatives(ds, te_p, forb, seed=9001)
        tasks.append(("main", "main_811", tr_p, tr_n, va_p, va_n, te_p, te_n, deconf_n))

    # 2. Stress cold-start (fold 1) & Case hidden (fold 10) & 8 LOSO folds (folds 2..9)
    for r in recs:
        if r["protocol"] not in wanted_tasks:
            continue
        tr_p = ds.ls_pairs[r["train"]]
        va_p = ds.ls_pairs[r["val"]]
        te_p = ds.ls_pairs[r["test"]]
        tr_n = r["train_neg"]
        va_n = r["val_neg"]
        te_n = r["test_neg"]
        forb = set(ds.ls_set) | set(map(tuple, tr_n)) | set(map(tuple, va_n)) | set(map(tuple, te_n))
        dn = build_stress_matched_negatives(ds, te_p, forb, seed=9100 + r["fold"]) if r["protocol"] == "loso" else None
        tasks.append((r["protocol"], r["group"], tr_p, tr_n, va_p, va_n, te_p, te_n, dn))

    out_dir = Path(PKG)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec_path = out_dir / "records.jsonl"
    done = set()
    results = []
    if rec_path.exists():
        for line in rec_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                results.append(row)
                done.add((row["task_type"], row["group"], row["seed"], row["arm"]))
    for task_type, group, tr_p, tr_n, va_p, va_n, te_p, te_n, dn in tasks:
        for seed in seeds:
            for arm in arms:
                if (task_type, group, seed, arm) in done:
                    continue
                res = run_arm(ds, tr_p, tr_n, va_p, va_n, te_p, te_n, dn, arm, seed)
                res["task_type"] = task_type
                res["group"] = group
                res["n_test_pos"] = int(len(te_p))
                results.append(res)
                with rec_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(res) + "\n")
                d_str = f" deconf_AUC={res['deconf_auc']:.4f}" if res["deconf_auc"] is not None else ""
                print(f"[{task_type}:{group}] seed={seed} {arm:11s} "
                      f"AUC={res['std_auc']:.4f} AP={res['std_ap']:.4f}{d_str} "
                      f"(ep={res['best_epoch']}, {res['seconds']}s)", flush=True)

    # Aggregate summary
    summary = {}
    for arm in arms:
        arm_rows = [r for r in results if r["arm"] == arm]
        def _ms(vals):
            if not vals:
                return None
            return [float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0]
        m_rows = [r for r in arm_rows if r["task_type"] == "main"]
        sc_rows = [r for r in arm_rows if r["task_type"] == "stress_cold"]
        ch_rows = [r for r in arm_rows if r["task_type"] == "case_hidden"]
        loso_std_aucs, loso_std_aps, loso_dec_aucs, loso_dec_aps = [], [], [], []
        for s in seeds:
            lr = [r for r in arm_rows if r["task_type"] == "loso" and r["seed"] == s]
            if lr:
                tot = sum(r["n_test_pos"] for r in lr)
                loso_std_aucs.append(sum(r["n_test_pos"] * r["std_auc"] for r in lr) / tot)
                loso_std_aps.append(sum(r["n_test_pos"] * r["std_ap"] for r in lr) / tot)
                loso_dec_aucs.append(sum(r["n_test_pos"] * r["deconf_auc"] for r in lr) / tot)
                loso_dec_aps.append(sum(r["n_test_pos"] * r["deconf_ap"] for r in lr) / tot)

        summary[arm] = {
            "main_std_auc": _ms([r["std_auc"] for r in m_rows]),
            "main_std_ap": _ms([r["std_ap"] for r in m_rows]),
            "main_deconf_auc": _ms([r["deconf_auc"] for r in m_rows]),
            "main_deconf_ap": _ms([r["deconf_ap"] for r in m_rows]),
            "stress_cold_auc": _ms([r["std_auc"] for r in sc_rows]),
            "case_hidden_auc": _ms([r["std_auc"] for r in ch_rows]),
            "loso_std_w_auc": _ms(loso_std_aucs),
            "loso_std_w_ap": _ms(loso_std_aps),
            "loso_deconf_w_auc": _ms(loso_dec_aucs),
            "loso_deconf_w_ap": _ms(loso_dec_aps),
        }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== AGGREGATE SUMMARY (mean +- sd across seeds) ===", flush=True)
    for arm, d in summary.items():
        print(f"\nArm: {arm}", flush=True)
        for k, v in d.items():
            if v is not None:
                print(f"  {k:20s}: {v[0]:.4f} +- {v[1]:.4f}", flush=True)


if __name__ == "__main__":
    main()
