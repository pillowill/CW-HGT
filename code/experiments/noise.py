# -*- coding: utf-8 -*-
"""E4 - artificial low-similarity edges injected into the training graph.

Noise is added only to the similarity blocks (lncRNA-lncRNA, miRNA-miRNA,
stress-stress): for every node the ``k`` **least** similar partners that are not
already connected are added as extra edges.  The experimentally curated
``l_s`` / ``m_s`` associations are never touched, and the injected edges are
returned so the retention statistics can be computed per run.

``level`` is a multiple of ``k`` (the same ``k`` used for the similarity graph),
i.e. level 1 injects ``k`` extra edges per node, level 3 injects ``3k``.
"""
from __future__ import annotations

import numpy as np
import torch


def _block_etype(node_type):
    return (node_type, f"{'l' if node_type == 'lnc' else 'm' if node_type == 'mi' else 's'}_"
            f"{'l' if node_type == 'lnc' else 'm' if node_type == 'mi' else 's'}", node_type)


def _cosine(features):
    x = features.detach().float().cpu().numpy().astype(np.float64)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (x / norms) @ (x / norms).T


def inject_low_similarity(ds, level, k=15, seed=0):
    """Return ``(hg_with_noise, injected_edges)``.

    ``injected_edges`` is a set of global ``(row, col)`` indices into the packed
    adjacency, so it can be compared with the CW subgraph directly.
    """
    import dgl

    if level <= 0:
        return ds.hg, set()

    n_add = int(level) * int(k)
    offset = {ntype: ds.block[ntype][0] for ntype in ds.hg.ntypes}
    edge_dict = {}
    injected = set()

    for ntype in ("lnc", "mi", "stress"):
        etype = _block_etype(ntype)
        src, dst = ds.hg.edges(etype=etype)
        src = src.cpu().numpy()
        dst = dst.cpu().numpy()
        n = ds.num_nodes[ntype]

        existing = np.zeros((n, n), dtype=bool)
        existing[src, dst] = True
        np.fill_diagonal(existing, True)

        similarity = _cosine(ds.features[ntype])
        order = np.argsort(similarity, axis=1)  # ascending: least similar first

        add_src, add_dst = [], []
        for i in range(n):
            added = 0
            for j in order[i]:
                if added >= n_add:
                    break
                if existing[i, j]:
                    continue
                existing[i, j] = True
                add_src.append(i)
                add_dst.append(j)
                injected.add((int(i) + offset[ntype], int(j) + offset[ntype]))
                added += 1

        if add_src:
            src = np.concatenate([src, np.asarray(add_src, dtype=src.dtype)])
            dst = np.concatenate([dst, np.asarray(add_dst, dtype=dst.dtype)])
        edge_dict[etype] = (torch.from_numpy(src), torch.from_numpy(dst))

    for etype in ds.hg.canonical_etypes:
        if etype in edge_dict:
            continue
        s, d = ds.hg.edges(etype=etype)
        edge_dict[etype] = (s, d)

    noisy = dgl.heterograph(edge_dict, num_nodes_dict=dict(ds.num_nodes))
    noisy.ndata["h"] = ds.features
    print(f"[noise] level {level} ({n_add} edges/node): injected {len(injected)} edges")
    return noisy, injected
