# -*- coding: utf-8 -*-
"""Test helper: dense adjacency without the optional ``dgl_sparse`` extension.

``dgl.DGLHeteroGraph.adj(etype).to_dense()`` loads the ``dgl_sparse`` C++
extension.  The DGL 1.1.2 wheel installed in ``conda env cwhgt-tcbb`` ships
DLLs only up to ``dgl_sparse_pytorch_2.0.1`` while the environment runs
PyTorch 2.1.2, so the call raises::

    FileNotFoundError: Cannot find DGL C++ sparse library at .../dgl_sparse/dgl_sparse_pytorch_2.1.2.dll

``dgl.adj(etype)`` is a thin wrapper - rows are source nodes, columns are
destination nodes and parallel edges are summed - so the same matrix can be
rebuilt from ``g.edges(etype)`` with NumPy.  This module monkeypatches the
builders for tests only; it is not imported by the training entry points, so
the shipped code path still uses DGL whenever the extension is available.
"""
import numpy as np


def dense_adjacency(g, etype):
    src, dst = g.edges(etype=etype)
    src, dst = src.cpu().numpy(), dst.cpu().numpy()
    out = np.zeros((int(g.num_nodes(etype[0])), int(g.num_nodes(etype[2]))), dtype=np.float64)
    np.add.at(out, (src, dst), 1.0)
    return out


def packed_adjacency(g):
    """Equivalent of ``MYdataset.get_adj`` (block rows follow ``g.ntypes``)."""
    blocks = {ntype: [] for ntype in g.ntypes}
    for etype in g.canonical_etypes:
        blocks[etype[0]].append(dense_adjacency(g, etype))
    return np.concatenate([np.concatenate(blocks[ntype], axis=1) for ntype in g.ntypes], axis=0)


def community_labels(g, edge_type):
    """Equivalent of ``MYdataset.get_community_labels``."""
    from sknetwork.clustering import Louvain

    adj = dense_adjacency(g, edge_type) if isinstance(edge_type, tuple) else None
    if adj is None:  # short edge-type name
        etype = [et for et in g.canonical_etypes if et[1] == edge_type][0]
        adj = dense_adjacency(g, etype)
    m, n = adj.shape
    bi_adj = np.concatenate(
        (np.concatenate((np.zeros((m, m)), adj), axis=1),
         np.concatenate((adj.T, np.zeros((n, n))), axis=1)),
        axis=0,
    )
    labels = Louvain().fit_transform(bi_adj)
    node_types = g.ntypes
    if len(node_types) < 2:
        g.nodes[node_types[0]].data[f"{edge_type}_y"] = np.asarray(labels[:m])
    else:
        g.nodes[node_types[0]].data[f"{edge_type}_y"] = np.asarray(labels[:m])
        g.nodes[node_types[1]].data[f"{edge_type}_y"] = np.asarray(labels[m:])
    return g


def install():
    """Patch every MYdataset builder in the repo (tests only)."""
    from bulit_graphs import lnc_mi_stress_graphs, lnc_stress_graphs, mi_stress_graphs

    modules = [lnc_mi_stress_graphs, lnc_stress_graphs, mi_stress_graphs]
    try:
        from bulit_graphs.ab_graphs import lnc_mi_stress_graphs as ab_lnc_mi
        from bulit_graphs.ab_graphs import lnc_stress_graphs as ab_lnc_stress

        modules += [ab_lnc_mi, ab_lnc_stress]
    except Exception:  # pragma: no cover - ablation package is optional
        pass

    for module in modules:
        cls = module.MYdataset
        if getattr(cls, "_dgl_compat_patched", False):
            continue
        cls.get_adj = lambda self, g: packed_adjacency(g)
        cls.get_community_labels = staticmethod(community_labels)
        cls._dgl_compat_patched = True
    return True
