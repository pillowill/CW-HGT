# -*- coding: utf-8 -*-
"""One training + evaluation run of the corrected CW-HGT under a fixed split.

The runner is the single code path shared by every experiment:

    train positives  -> LMS training graph (only these l_s edges)
    Louvain + weights + CW walks  -> CW subgraph
    HGT message passing on the CW subgraph
    val positives/negatives -> classification threshold
    test positives/negatives -> metrics

Nothing from the test fold is used before the final scoring step, and the
leakage checks in :func:`run_fold` fail loudly if it ever is.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field, asdict

import numpy as np
import torch

import causal_core
import CW_GNN as cwgnn_module
from CausalWalk import CausalWalk
from CW_GNN import CW_GNN
from causal_core import make_contexts, perturb_features
from experiments.data import LS, SL
from new_main import compute_loss
from ranger import Ranger
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class RunConfig:
    """Everything that defines a run apart from the split."""

    tag: str = "cw_hgt"
    walk_type: str = "CW"          # CW | RW | N2VRW | None
    causal_mode: str = "structural"  # structural | perturb | random
    perturb_mode: str = "none"     # none | dropout | gaussian
    perturb_drop_rate: float = 0.3 # fixed feature masking rate when dropout is enabled
    weight_mode: str = "inverse_conditional"  # inverse_conditional | community_frequency | uniform
    walk_start_type: str = "all"   # one walk from every node, as specified in the manuscript
    walk_domain: str = "full"      # full | restricted (IG-CW: mask l_s/s_l/m_s/s_m in the walk INPUT only)
    selection: str = "greedy"      # greedy | prob | epsilon_greedy | top_p
    epsilon: float = 0.1
    top_p: float = 0.9
    walk_target: str = "none"      # none | stress (steer the walk to the prediction target)
    target_bonus: float = 2.0
    subgraph_budget: int = 0       # equal edge budget for every walk variant
    edge_weight_mode: str = "none" # causal -> causal weight reaches HGT attention
    subgraph: str = "walk"         # walk | random_prune
    walk_length: int = 5
    n_layers: int = 5
    n_headers: int = 2
    hid_dim: int = 128
    out_dim: int = 128
    p: float = 4.0
    q: int = 3
    epochs: int = 200
    lr: float = 0.005
    weight_decay: float = 0.001
    neg_ratio: int = 1             # training negatives per positive
    test_neg_ratio: int = 1        # test negatives per positive (E2 test-side sweep)
    test_all_unobserved: bool = False  # score every unobserved pair as candidate (E2)
    weight_smoothing: float = 1.0
    walk_backend: str = "python"
    n_workers: int = 1
    multi_walk: int = 1
    is_hetero: bool = True
    knn_noise: bool = False
    noise_level: int = 0           # injected low-similarity edges per node (E4)
    seed_offset: int = 0
    notes: str = ""

    def as_dict(self):
        return asdict(self)


def apply_config(cfg: RunConfig):
    """Push the config onto the module-level ``args`` that CW_GNN reads."""
    args = cwgnn_module.args
    args.walk_type = cfg.walk_type
    args.weight_mode = cfg.weight_mode
    args.walk_start_type = cfg.walk_start_type
    args.selection = cfg.selection
    args.epsilon = cfg.epsilon
    args.top_p = cfg.top_p
    args.walk_target = cfg.walk_target
    args.target_bonus = cfg.target_bonus
    args.subgraph_budget = cfg.subgraph_budget
    args.edge_weight_mode = cfg.edge_weight_mode
    args.subgraph_mode = cfg.subgraph
    args.causal_mode = cfg.causal_mode
    args.perturb_mode = cfg.perturb_mode
    args.weight_smoothing = cfg.weight_smoothing
    args.walk_backend = cfg.walk_backend
    args.n_workers = cfg.n_workers
    args.NumMultiWalk = cfg.multi_walk
    args.WalkLength = cfg.walk_length
    args.nLayers = cfg.n_layers
    args.nHeaders = cfg.n_headers
    args.HidDim = cfg.hid_dim
    args.OutDim = cfg.out_dim
    args.p = cfg.p
    args.q = cfg.q
    args.isHetero = cfg.is_hetero
    args.knn_noise = cfg.knn_noise
    args.epochs = cfg.epochs
    args.lr = cfg.lr
    args.weight_decay = cfg.weight_decay


def build_task_graph(ds, train_pairs, base_hg=None):
    """Heterograph whose ``l_s`` edges are exactly ``train_pairs``.

    ``base_hg`` overrides the source of the non-``l_s`` edge types, which is how
    E4 injects artificial low-similarity edges into the training graph only.
    """
    import dgl

    base_hg = ds.hg if base_hg is None else base_hg
    n_lnc = ds.num_nodes["lnc"]
    n_stress = ds.num_nodes["stress"]
    n_mi = ds.num_nodes["mi"]

    train_pairs = np.asarray(train_pairs, dtype=np.int64).reshape(-1, 2)
    src = torch.from_numpy(train_pairs[:, 0])
    dst = torch.from_numpy(train_pairs[:, 1])

    edge_dict = {}
    for etype in base_hg.canonical_etypes:
        if etype == LS:
            edge_dict[etype] = (src, dst)
        elif etype == SL:
            edge_dict[etype] = (dst, src)
        else:
            s, d = base_hg.edges(etype=etype)
            edge_dict[etype] = (s, d)

    graph = dgl.heterograph(edge_dict, num_nodes_dict={"lnc": n_lnc, "mi": n_mi, "stress": n_stress})
    graph.ndata["h"] = ds.features
    return graph


def pairs_graph(ds, pairs):
    """Scoring graph: exactly the given ``(lnc, stress)`` pairs."""
    import dgl

    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    src = torch.from_numpy(pairs[:, 0])
    dst = torch.from_numpy(pairs[:, 1])
    return dgl.heterograph(
        {LS: (src, dst), SL: (dst, src)},
        num_nodes_dict={"lnc": ds.num_nodes["lnc"], "mi": ds.num_nodes["mi"],
                        "stress": ds.num_nodes["stress"]},
    )


def metrics_at(y_true, scores, threshold):
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=np.float64)
    pred = (scores >= threshold).astype(int)
    cm = confusion_matrix(y_true, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "auc": float(roc_auc_score(y_true, scores)) if len(set(y_true.tolist())) > 1 else float("nan"),
        "aupr": float(average_precision_score(y_true, scores)) if len(set(y_true.tolist())) > 1 else float("nan"),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "accuracy": float(accuracy_score(y_true, pred)),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def best_threshold(y_true, scores):
    """Threshold maximising F1 on the validation set (never on the test set)."""
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=np.float64)
    candidates = np.unique(scores)
    if candidates.size > 400:
        candidates = np.quantile(scores, np.linspace(0.01, 0.99, 400))
    best_f1, best_t = -1.0, float(np.median(scores))
    for t in candidates:
        pred = (scores >= t).astype(int)
        f1 = f1_score(y_true, pred, zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t, float(best_f1)


def subgraph_report(model, ds, test_pairs, train_pairs, adj=None, injected=None):
    """Edge counts of the CW subgraph, leakage checks and noise retention.

    ``injected`` is a set of global ``(u, v)`` index pairs that E4 added to the
    similarity blocks; ``adj`` is the task adjacency actually used, so edge
    counts are relative to the graph the model saw (noise included).
    """
    n_lnc, n_mi, n_stress = ds.num_nodes["lnc"], ds.num_nodes["mi"], ds.num_nodes["stress"]
    cus = getattr(model, "cus_adj", None)
    report = {}
    if cus is None or not np.any(cus):
        return {"cw_edges": 0, "skipped": True}

    i, j = ds.block["lnc"]
    mi_a, mi_b = ds.block["mi"]
    s_a, s_b = ds.block["stress"]
    report["cw_edges"] = int((cus != 0).sum())
    report["cw_edges_l_s"] = int((cus[:n_lnc, s_a:].astype(bool)).sum())
    report["cw_edges_l_l"] = int((cus[:n_lnc, :n_lnc].astype(bool)).sum())
    report["cw_edges_l_m"] = int((cus[:n_lnc, mi_a:mi_b].astype(bool)).sum())
    report["cw_edges_m_m"] = int((cus[mi_a:mi_b, mi_a:mi_b].astype(bool)).sum())
    report["cw_edges_m_s"] = int((cus[mi_a:mi_b, s_a:].astype(bool)).sum())
    report["cw_edges_s_s"] = int((cus[s_a:, s_a:].astype(bool)).sum())

    adj_used = ds.adj if adj is None else adj
    adj_nonzero = adj_used != 0
    invented = int(np.logical_and(cus != 0, ~adj_nonzero).sum())
    report["cw_edges_not_in_training_graph"] = invented

    cw_pairs = set()
    rows, cols = np.nonzero(cus[:n_lnc, s_a:])
    for u, v in zip(rows, cols):
        cw_pairs.add((int(u), int(v)))
    test_keys = {tuple(map(int, p)) for p in np.asarray(test_pairs)}
    train_keys = {tuple(map(int, p)) for p in np.asarray(train_pairs)}
    report["cw_pairs_count"] = len(cw_pairs)
    report["cw_overlap_with_test"] = len(cw_pairs & test_keys)
    report["cw_overlap_with_train"] = len(cw_pairs & train_keys)

    # ---- noise retention (E4) -------------------------------------------- #
    # Only the similarity blocks are eligible: the l_s / m_s blocks are copied
    # from the training graph verbatim and the walk never filters them.
    eligible = [(0, n_lnc, 0, n_lnc), (mi_a, mi_b, mi_a, mi_b), (s_a, s_b, s_a, s_b)]
    cw_eligible = set()
    adj_eligible = set()
    for r0, r1, c0, c1 in eligible:
        rr, cc = np.nonzero(cus[r0:r1, c0:c1])
        cw_eligible.update((int(r) + r0, int(c) + c0) for r, c in zip(rr, cc))
        rr, cc = np.nonzero(adj_used[r0:r1, c0:c1])
        adj_eligible.update((int(r) + r0, int(c) + c0) for r, c in zip(rr, cc))

    report["eligible_edges"] = len(adj_eligible)
    report["cw_eligible_edges"] = len(cw_eligible)
    report["edge_keep_rate"] = len(cw_eligible) / max(1, len(adj_eligible))
    if injected is not None:
        injected = {(int(u), int(v)) for u, v in injected}
        injected_eligible = injected & adj_eligible
        kept = cw_eligible & injected_eligible
        report["noise_edges_injected"] = len(injected_eligible)
        report["noise_edges_kept"] = len(kept)
        report["noise_keep_rate"] = len(kept) / max(1, len(injected_eligible))
    return report


def train_model(ds, cfg: RunConfig, train_pairs, val_pairs, val_neg, train_neg=None,
                base_hg=None, test_pairs=None, epoch_observer=None,
                adj_walk=None, labels=None, edge_weights=None):
    """Fit one model on ``train_pairs`` and return everything needed to score.

    The returned bundle lets E6 rank arbitrary candidate pairs without
    retraining; :func:`run_fold` uses the same code path for the metric-based
    experiments, so both report numbers from an identical training procedure.

    IG-CW hooks (protocol v1.1 §1.1/§2.1):
    * ``cfg.walk_domain`` selects the walk-INPUT domain.  ``'full'`` (default)
      keeps walks on the training adjacency, bit-identical to the audited
      pipeline; ``'restricted'`` masks the cross-stress blocks (l_s/s_l/m_s/s_m)
      in the walk input only - message passing keeps the full training graph.
    * ``labels`` freezes the pre-treatment community labels Y across the paired
      arms (``None`` = Louvain on each arm's graph, the historical behaviour).
      The context variable U stays computed on the training adjacency either
      way, so the walk-domain intervention is the only thing that varies.
    * ``adj_walk`` / ``edge_weights`` let the paired-arm evaluator inject an
      intervention-arm graph / per-edge walk weights directly.
    """
    started = time.time()
    apply_config(cfg)
    import dgl
    dgl.seed(3047 + cfg.seed_offset)
    torch.manual_seed(3047 + cfg.seed_offset)
    np.random.seed(3047 + cfg.seed_offset)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(3047 + cfg.seed_offset)

    train_pairs = np.asarray(train_pairs, dtype=np.int64).reshape(-1, 2)
    val_pairs = np.asarray(val_pairs, dtype=np.int64).reshape(-1, 2)
    val_neg = np.asarray(val_neg, dtype=np.int64).reshape(-1, 2)
    if train_neg is None:
        train_neg = np.zeros((0, 2), dtype=np.int64)
    else:
        train_neg = np.asarray(train_neg, dtype=np.int64).reshape(-1, 2)

    task_hg = build_task_graph(ds, train_pairs, base_hg=base_hg)
    adj = ds.data.get_adj(task_hg)

    # ---- IG-CW walk-domain plumbing ------------------------------------- #
    # The walk-INPUT graph.  ``cfg.walk_domain='restricted'`` derives the mask
    # from the training adjacency (an explicitly passed ``adj_walk`` is then
    # ignored, so the enum stays the single source of truth); ``'full'`` keeps
    # walks on the training adjacency unless the caller injects an arm graph.
    walk_domain = str(getattr(cfg, "walk_domain", "full")).lower()
    if walk_domain not in ("full", "restricted"):
        raise ValueError(f"unknown walk_domain {walk_domain!r}; expected full|restricted")
    if walk_domain == "restricted":
        from causal.walk_domain import restricted_walk_domain_mask
        adj_walk = restricted_walk_domain_mask(adj, ds.num_nodes["lnc"], ds.num_nodes["mi"])
    elif adj_walk is None:
        adj_walk = adj
    if adj_walk.shape != adj.shape:
        raise ValueError(f"adj_walk shape {adj_walk.shape} != adj shape {adj.shape}")

    leak = {
        "l_s_edges_in_training_graph": int(task_hg.num_edges(LS)),
        "l_s_edges_expected": int(len(train_pairs)),
    }
    if test_pairs is not None:
        test_pairs = np.asarray(test_pairs, dtype=np.int64).reshape(-1, 2)
        test_keys = {tuple(map(int, p)) for p in test_pairs}
        train_keys = {tuple(map(int, p)) for p in train_pairs}
        leak["test_in_train_graph"] = len(test_keys & train_keys)
        leak["test_pairs_present_as_edge"] = int(sum(
            1 for u, v in test_pairs if task_hg.has_edges_between(
                torch.tensor([int(u)]), torch.tensor([int(v)]), etype=LS)))
        if leak["test_in_train_graph"] or leak["test_pairs_present_as_edge"]:
            raise AssertionError(f"test/train leakage detected: {leak}")

    contexts, perturb_mask = make_contexts(adj, mode=cfg.causal_mode,
                                           seed=3047 + cfg.seed_offset, buckets=3)
    # Perturb only the training view. Validation, checkpoint selection and
    # test scoring all consume the original features, as in the original entry.
    feats = {ntype: values.clone() for ntype, values in ds.features.items()}
    train_feats = {
        "lnc": torch.from_numpy(perturb_features(
            ds.features["lnc"].numpy(), perturb_mask[ds.block["lnc"][0]:ds.block["lnc"][1]],
            mode=cfg.perturb_mode, drop_rate=cfg.perturb_drop_rate,
            seed=3047 + cfg.seed_offset)),
        "mi": torch.from_numpy(perturb_features(
            ds.features["mi"].numpy(), perturb_mask[ds.block["mi"][0]:ds.block["mi"][1]],
            mode=cfg.perturb_mode, drop_rate=cfg.perturb_drop_rate,
            seed=3047 + cfg.seed_offset)),
        "stress": torch.from_numpy(perturb_features(
            ds.features["stress"].numpy(), perturb_mask[ds.block["stress"][0]:ds.block["stress"][1]],
            mode=cfg.perturb_mode, drop_rate=cfg.perturb_drop_rate,
            seed=3047 + cfg.seed_offset)),
    }

    node_dict = {ntype: i for i, ntype in enumerate(ds.hg.ntypes)}
    edge_dict = {etype: i for i, etype in enumerate(ds.hg.etypes)}
    in_dims = [ds.features["lnc"].shape[1], ds.features["mi"].shape[1],
               ds.features["stress"].shape[1]]

    model = CW_GNN(in_dims, cfg.hid_dim, cfg.out_dim, adj, contexts, cfg.p, cfg.q,
                   cfg.walk_length, int(0.4 * cfg.walk_length), node_dict, edge_dict,
                   n_layers=cfg.n_layers, n_headers=cfg.n_headers,
                   multi_n=cfg.multi_walk, is_hetero=cfg.is_hetero,
                   adj_walk=adj_walk, labels=labels,
                   edge_weights=edge_weights).to(DEVICE)
    optimizer = Ranger(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    if train_neg is None:
        train_neg = np.zeros((0, 2), dtype=np.int64)
    pos_g = pairs_graph(ds, train_pairs).to(DEVICE)
    neg_g = pairs_graph(ds, train_neg).to(DEVICE)

    model.train()
    losses = []
    for epoch in range(1, cfg.epochs + 1):
        pos_score, neg_score, _ = model(adj, adj, train_feats, pos_g, neg_g, LS)
        loss = compute_loss(pos_score, neg_score)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
        if epoch_observer is not None:
            if epoch_observer(model, epoch, adj, feats) is False:
                break

    model.eval()
    with torch.no_grad():
        val_g = pairs_graph(ds, np.concatenate([val_pairs, val_neg])).to(DEVICE)
        empty = pairs_graph(ds, np.zeros((0, 2), dtype=np.int64)).to(DEVICE)
        val_score, _, _ = model(adj, adj, feats, val_g, empty, LS)
        val_scores = torch.sigmoid(val_score).cpu().numpy().reshape(-1)

    val_y = np.concatenate([np.ones(len(val_pairs)), np.zeros(len(val_neg))])
    threshold, val_f1 = best_threshold(val_y, val_scores)

    return {
        "model": model, "adj": adj, "adj_walk": adj_walk,
        "walk_domain": walk_domain, "walk_labels": labels,
        "feats": feats, "train_feats": train_feats,
        "contexts": contexts, "perturb_mask": perturb_mask,
        "threshold": float(threshold), "val_f1": float(val_f1),
        "leak": leak, "losses": losses, "started": started,
        "counts": {"train_pos": int(len(train_pairs)), "train_neg": int(len(train_neg)),
                   "val_pos": int(len(val_pairs)), "val_neg": int(len(val_neg))},
    }


def score_pairs(ds, bundle, pairs):
    """Sigmoid scores for arbitrary candidate pairs under a trained bundle."""
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    model, adj, feats = bundle["model"], bundle["adj"], bundle["feats"]
    empty = pairs_graph(ds, np.zeros((0, 2), dtype=np.int64)).to(DEVICE)
    chunks = []
    with torch.no_grad():
        for start in range(0, len(pairs), 8192):
            chunk = pairs[start:start + 8192]
            graph = pairs_graph(ds, chunk).to(DEVICE)
            scores, _, _ = model(adj, adj, feats, graph, empty, LS)
            chunks.append(torch.sigmoid(scores).cpu().numpy().reshape(-1))
    if not chunks:
        return np.zeros(0, dtype=np.float64)
    return np.concatenate(chunks)


def run_fold(ds, cfg: RunConfig, split, verbose=True, base_hg=None, injected=None):
    """Train on one fold and score the held-out pairs.

    ``base_hg`` / ``injected`` are only used by E4 (noise injection into the
    similarity blocks of the training graph).
    """
    pairs = ds.ls_pairs
    train_pairs = pairs[split["train"]]
    val_pairs = pairs[split["val"]]
    test_pairs = pairs[split["test"]]

    train_neg = split["train_neg"][: len(train_pairs) * cfg.neg_ratio]
    val_neg = split["val_neg"][: max(1, len(val_pairs))]
    if cfg.test_all_unobserved:
        # every pair that is not a positive of this fold: the realistic candidate
        # set (prevalence ~252/8750), used only for the E2 evaluation-side sweep
        known = {tuple(map(int, p)) for p in
                 np.concatenate([train_pairs, val_pairs, test_pairs])}
        all_pairs = ds.all_pairs()
        keep = np.array([tuple(map(int, p)) not in known for p in all_pairs])
        test_neg = all_pairs[keep]
    else:
        test_neg = split["test_neg"][: len(test_pairs) * max(1, cfg.test_neg_ratio)]

    bundle = train_model(ds, cfg, train_pairs, val_pairs, val_neg,
                         train_neg=train_neg, base_hg=base_hg, test_pairs=test_pairs)
    model = bundle["model"]

    graph_report = subgraph_report(model, ds, test_pairs, train_pairs,
                                   adj=bundle["adj"], injected=injected)

    test_scores = score_pairs(ds, bundle, np.concatenate([test_pairs, test_neg]))
    test_y = np.concatenate([np.ones(len(test_pairs)), np.zeros(len(test_neg))])
    test_metrics = metrics_at(test_y, test_scores, bundle["threshold"])

    record = {
        "config": cfg.as_dict(),
        "split": {k: (int(v) if isinstance(v, (int, np.integer)) else v)
                  for k, v in split.items() if k in ("protocol", "repeat", "fold", "group",
                                                     "n_train_pos", "n_val_pos", "n_test_pos",
                                                     "n_test_independent")},
        "counts": {**bundle["counts"], "test_pos": int(len(test_pairs)),
                   "test_neg": int(len(test_neg))},
        "threshold": bundle["threshold"], "val_f1_at_threshold": bundle["val_f1"],
        "test": test_metrics,
        "leakage": bundle["leak"],
        "subgraph": graph_report,
        "final_loss": float(np.mean(bundle["losses"][-10:])) if bundle["losses"] else float("nan"),
        "seconds": round(time.time() - bundle["started"], 2),
    }
    if verbose:
        print(f"[run] {cfg.tag} rep{split.get('repeat', 0)} fold{split.get('fold', 0)} "
              f"auc={test_metrics['auc']:.4f} aupr={test_metrics['aupr']:.4f} "
              f"f1={test_metrics['f1']:.4f} ({record['seconds']}s)")
    return record


def write_records(records, out_dir, name):
    """Append-only JSONL plus a CSV summary of test metrics."""
    os.makedirs(out_dir, exist_ok=True)
    jsonl = os.path.join(out_dir, f"{name}.jsonl")
    with open(jsonl, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    import csv

    csv_path = os.path.join(out_dir, f"{name}.csv")
    fields = ["tag", "protocol", "repeat", "fold", "auc", "aupr", "f1", "precision",
              "recall", "specificity", "accuracy", "threshold", "cw_edges",
              "cw_edges_l_s", "cw_overlap_with_test", "seconds"]
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow({
                "tag": record["config"]["tag"],
                "protocol": record["split"].get("protocol"),
                "repeat": record["split"].get("repeat"),
                "fold": record["split"].get("fold"),
                **{k: record["test"][k] for k in ("auc", "aupr", "f1", "precision", "recall",
                                                  "specificity", "accuracy")},
                "threshold": record["threshold"],
                "cw_edges": record["subgraph"].get("cw_edges"),
                "cw_edges_l_s": record["subgraph"].get("cw_edges_l_s"),
                "cw_overlap_with_test": record["subgraph"].get("cw_overlap_with_test"),
                "seconds": record["seconds"],
            })
    print(f"[record] {len(records)} runs -> {jsonl} / {csv_path}")
    return jsonl, csv_path


def summarize(records):
    """Mean/std of the test metrics, ignoring NaN."""
    keys = ("auc", "aupr", "f1", "precision", "recall", "specificity", "accuracy")
    out = {}
    for key in keys:
        values = np.array([r["test"][key] for r in records], dtype=np.float64)
        values = values[np.isfinite(values)]
        out[key] = {"mean": float(values.mean()) if values.size else float("nan"),
                    "std": float(values.std(ddof=1)) if values.size > 1 else float("nan"),
                    "n": int(values.size)}
    out["n_runs"] = len(records)
    return out
