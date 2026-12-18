# -*- coding: utf-8 -*-
"""
Similarity-graph construction for the three intra-type blocks (l-l, m-m, s-s).

The previous builder (``MYdataset.custom_knn_graph_blas``) had two problems that
changed the network that everything downstream (Louvain labels, CW weights,
walks, message passing) is computed on:

1. it measured **Euclidean** distance through ``torch.cdist`` although the
   parameter was named ``dist='cosine'`` and the manuscript describes a cosine
   similarity network;
2. it always added the ``k`` **least** similar nodes on top of the ``k`` most
   similar ones (``torch.topk(..., largest=True)``), i.e. artificial "noise"
   edges were part of every reported run, not of a controlled ablation.

``build_knn_edges`` keeps the two behaviours apart:

* ``noise=False`` (default) -> plain cosine top-k;
* ``noise=True``             -> the legacy *"k nearest + k farthest"* graph, kept
  only so the old configuration can still be reproduced as an ablation.

Both variants drop self-loops and duplicate pairs.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

__all__ = ["cosine_knn_edges", "legacy_noise_knn_edges", "build_knn_edges"]


def _dedup(src, dst, num_nodes):
    """Drop self-loops and duplicate ``(src, dst)`` pairs, keep order stable."""
    keep = src != dst
    src, dst = src[keep], dst[keep]
    if src.numel() == 0:
        return src, dst
    key = src.to(torch.int64) * num_nodes + dst.to(torch.int64)
    order = torch.argsort(key, stable=True)
    sorted_key = key[order]
    first_occurrence = torch.ones_like(sorted_key, dtype=torch.bool)
    first_occurrence[1:] = sorted_key[1:] != sorted_key[:-1]
    keep_idx = torch.sort(order[first_occurrence]).values
    return src[keep_idx], dst[keep_idx]


def _cosine_similarity(x):
    x = x.detach().float().cpu()
    if x.ndim != 2:
        raise ValueError(f"expected a 2-D feature matrix, got shape {tuple(x.shape)}")
    x = F.normalize(x, p=2, dim=1, eps=1e-12)
    sim = x @ x.t()
    sim.fill_diagonal_(float("-inf"))
    return sim


def cosine_knn_edges(x, k):
    """Cosine top-k edges, one directed edge per (node, neighbour) pair.

    Parameters
    ----------
    x : torch.Tensor, shape (n_nodes, n_dims)
    k : int
        Neighbours per node; clamped to ``n_nodes - 1``.

    Returns
    -------
    (src, dst) : (torch.LongTensor, torch.LongTensor)
    """
    sim = _cosine_similarity(x)
    n = sim.shape[0]
    k = max(1, min(int(k), n - 1))
    neighbors = torch.topk(sim, k=k, dim=1, largest=True).indices
    src = torch.arange(n).repeat_interleave(k)
    dst = neighbors.reshape(-1)
    return _dedup(src, dst, n)


def legacy_noise_knn_edges(x, k):
    """Legacy graph: ``k`` nearest **plus** ``k`` farthest neighbours per node.

    Equals the old ``custom_knn_graph_blas`` output (``2k`` directed edges per
    node) except that it now uses the cosine metric the configuration claimed
    and removes duplicates/self-loops.  Only for the noise ablation; not the
    default.
    """
    sim = _cosine_similarity(x)
    n = sim.shape[0]
    k = max(1, min(int(k), n - 1))
    nearest = torch.topk(sim, k=k, dim=1, largest=True).indices
    farthest = torch.topk(sim, k=k, dim=1, largest=False).indices
    neighbors = torch.cat([nearest, farthest], dim=1)
    src = torch.arange(n).repeat_interleave(2 * k)
    dst = neighbors.reshape(-1)
    return _dedup(src, dst, n)


def build_knn_edges(x, k, noise=False):
    """Dispatcher used by the three graph builders.

    ``noise=False`` -> :func:`cosine_knn_edges` (default, paper definition)
    ``noise=True``  -> :func:`legacy_noise_knn_edges` (ablation only)
    """
    return legacy_noise_knn_edges(x, k) if noise else cosine_knn_edges(x, k)
