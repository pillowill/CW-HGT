# -*- coding: utf-8 -*-
"""Dataset access for the revision experiments.

Everything the experiment scripts need about the data comes through
:func:`load_dataset`, so the node numbering, the edge orientation and the
feature matrices are identical to the corrected model code.

Node layout of the packed 725 x 725 adjacency (``MYdataset.get_adj``):

    rows 0..174     lncRNA      (175)
    rows 175..674   miRNA       (500)
    rows 675..724   stress      (50)

and ``l_s`` is ``lncRNA -> stress`` (the CSV columns are
``stress_treatments, nameOf_nc`` and the builder flips them).
"""
from __future__ import annotations

import os
import sys

import numpy as np

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from tests import dgl_compat  # noqa: E402

dgl_compat.install()  # get_adj -> NumPy (no dgl_sparse needed)

import set_params  # noqa: E402
from bulit_graphs import (  # noqa: E402
    lnc_mi_stress_graphs,
    lnc_stress_graphs,
    mi_stress_graphs,
)

_BUILDERS = {
    "lnc_mi_stress_graphs": lnc_mi_stress_graphs,
    "lnc_stress_graphs": lnc_stress_graphs,
    "mi_stress_graphs": mi_stress_graphs,
}

LS = ("lnc", "l_s", "stress")
SL = ("stress", "s_l", "lnc")


class Dataset(object):
    """Container for one ``DataClass`` of the model."""

    def __init__(self, data_class="lnc_mi_stress_graphs", knn=15, walk_length=5,
                 argv_extra=None):
        argv = ["experiment", "--DataClass", data_class, "--kNN", str(knn),
                "--WalkLength", str(walk_length)]
        if argv_extra:
            argv += list(argv_extra)
        sys.argv = argv

        self.data_class = data_class
        self.args = set_params.get_args()
        builder = _BUILDERS[data_class]
        self.data = builder.MYdataset()
        self.hg = self.data[0]
        self.features = self.hg.ndata["h"]
        self.num_nodes = {ntype: self.hg.num_nodes(ntype) for ntype in self.hg.ntypes}
        self.adj = self.data.get_adj(self.hg)

        # l_s pairs as (lnc_idx, stress_idx)
        src, dst = self.hg.edges(etype=LS)
        self.ls_pairs = np.stack([src.cpu().numpy(), dst.cpu().numpy()], axis=1).astype(np.int64)
        self.ls_pairs = np.unique(self.ls_pairs, axis=0)
        self.ls_set = {tuple(map(int, p)) for p in self.ls_pairs}

        self.block = {}
        offset = 0
        for ntype in self.hg.ntypes:
            self.block[ntype] = (offset, offset + self.num_nodes[ntype])
            offset += self.num_nodes[ntype]

        self.edge_counts = {et: int(self.hg.num_edges(et)) for et in self.hg.canonical_etypes}

    # -- helpers ---------------------------------------------------------- #
    def l_s_block(self, adj=None):
        adj = self.adj if adj is None else adj
        a, b = self.block["lnc"]
        c, d = self.block["stress"]
        return adj[a:b, c:d]

    def all_pairs(self):
        """Every possible (lncRNA, stress) pair, in a fixed order."""
        n_lnc = self.num_nodes["lnc"]
        n_stress = self.num_nodes["stress"]
        return np.stack(np.meshgrid(np.arange(n_lnc), np.arange(n_stress), indexing="ij"),
                        axis=-1).reshape(-1, 2)

    def id_maps(self):
        import pandas as pd

        lnc = pd.read_csv("./dataset/lnc_ids.csv")
        stress = pd.read_csv("./dataset/stress_ids.csv")
        lnc_map = dict(zip(lnc["lnc_id"].astype(int), lnc["nameOf_nc"].astype(str)))
        stress_map = dict(zip(stress["stress_id"].astype(int), stress["stress_treatments"].astype(str)))
        return lnc_map, stress_map

    def summary(self):
        return {
            "data_class": self.data_class,
            "num_nodes": dict(self.num_nodes),
            "edge_counts": dict(self.edge_counts),
            "l_s_pairs": int(len(self.ls_pairs)),
            "knn": int(self.args.kNN),
            "walk_length": int(self.args.WalkLength),
        }


def load_dataset(**kwargs):
    ds = Dataset(**kwargs)
    print("[data]", ds.summary())
    return ds
