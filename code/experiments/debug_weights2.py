# -*- coding: utf-8 -*-
"""Debug: are the causal edge weights actually reaching the subgraph and the HGT?"""
from __future__ import annotations

import os
import sys

import numpy as np

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from experiments.cli import take_argv  # noqa: E402

REAL_ARGV = take_argv()

from experiments import splits as split_lib  # noqa: E402
from experiments.data import load_dataset  # noqa: E402
from experiments.runner import RunConfig, apply_config, build_task_graph  # noqa: E402
from causal_core import make_contexts  # noqa: E402
from CW_GNN import CW_GNN  # noqa: E402


def main():
    ds = load_dataset()
    root = os.path.join(CODE_DIR, "..", "..", "..", "splits")
    folds = split_lib.load(root, "A_1x10fold")[1]
    split = folds[0]
    train_pairs = ds.ls_pairs[split["train"]]

    cfg = RunConfig(tag="dbg", epochs=1, edge_weight_mode="causal")
    apply_config(cfg)
    hg = build_task_graph(ds, train_pairs)
    adj = ds.data.get_adj(hg)
    contexts, _ = make_contexts(adj, mode=cfg.causal_mode, seed=3047)
    node_dict = {n: i for i, n in enumerate(ds.hg.ntypes)}
    edge_dict = {e: i for i, e in enumerate(ds.hg.etypes)}
    in_dims = [ds.features["lnc"].shape[1], ds.features["mi"].shape[1],
               ds.features["stress"].shape[1]]

    model = CW_GNN(in_dims, cfg.hid_dim, cfg.out_dim, adj, contexts, cfg.p, cfg.q,
                   cfg.walk_length, int(0.4 * cfg.walk_length), node_dict, edge_dict,
                   n_layers=cfg.n_layers, n_headers=cfg.n_headers,
                   is_hetero=cfg.is_hetero)

    weights = model.walk_edge_weights
    print("edge weight entries recorded:", len(weights))
    if weights:
        values = np.array(list(weights.values()))
        print("  min/median/max:", round(float(values.min()), 3),
              round(float(np.median(values)), 3), round(float(values.max()), 3))
        print("  count not equal to 1.0:", int((np.abs(values - 1.0) > 1e-9).sum()),
              "of", len(values))

    g = model.build_custom_graph(model.causal_walks_list)
    cus = model.cus_adj
    vals = cus[cus != 0]
    print("cus_adj nonzero:", len(vals),
          "min/median/max:", round(float(vals.min()), 3),
          round(float(np.median(vals)), 3), round(float(vals.max()), 3))
    print("cus_adj entries not equal to 1.0:", int((np.abs(vals - 1.0) > 1e-9).sum()))

    for etype in [("lnc", "l_l", "lnc"), ("lnc", "l_m", "mi"), ("lnc", "l_s", "stress")]:
        w = g.edges[etype].data.get("w")
        if w is None:
            print(f"  edata w {etype[1]:4s}: MISSING")
        else:
            wa = w.numpy()
            print(f"  edata w {etype[1]:4s}: n={len(wa)} min={wa.min():.3f} "
                  f"max={wa.max():.3f} notone={int((np.abs(wa - 1.0) > 1e-9).sum())}")

    print("edge_weight_scale:", float(model.hgts.gcs[0].edge_weight_scale.item()))

    feats = {k: v.float() for k, v in ds.features.items()}
    g.ndata["h"] = feats
    h_with = model.hgts(g)[0]["lnc"].detach().clone()
    for etype in g.canonical_etypes:
        if "w" in g.edges[etype].data.keys():
            g.edges[etype].data.pop("w")
    h_without = model.hgts(g)[0]["lnc"].detach().clone()
    print("max abs h_with - h_without:", float((h_with - h_without).abs().max()))


if __name__ == "__main__":
    main()
