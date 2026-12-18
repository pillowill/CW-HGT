"""Training primitives for the v5.5 frozen-graph experiments."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

import pyg_cw as mod
import ranger as optmod


def loss(pos_score, neg_score):
    if pos_score.shape != neg_score.shape:
        raise ValueError('paired positive/negative score arrays must have equal shape')
    bce = F.binary_cross_entropy_with_logits(
        torch.cat([pos_score, neg_score]),
        torch.cat([torch.ones_like(pos_score), torch.zeros_like(neg_score)]))
    margin = (1 - pos_score + neg_score).relu().mean()
    return 0.5 * (bce + margin)


def auc(pos_score, neg_score):
    diff = pos_score[:, None] - neg_score
    return float(((diff > 0) + 0.5 * (diff == 0)).mean())


def degree(block, cw, relation_index, seed):
    """Select a degree-matched subgraph using a seeded random linear objective."""
    edges = np.array(np.nonzero(block))
    chosen = np.flatnonzero(cw[tuple(edges)])
    n = len(block)
    hist = lambda a: np.bincount(a, minlength=n)
    target = np.r_[hist(edges[0, chosen]), hist(edges[1, chosen])]
    valid = np.flatnonzero((target[edges[0]] > 0) & (target[n + edges[1]] > 0))
    incidence = coo_matrix((np.ones(len(valid) * 2),
                            (np.r_[edges[0, valid], n + edges[1, valid]],
                             np.tile(np.arange(len(valid)), 2))),
                           shape=(2 * n, len(valid)))
    rng = np.random.default_rng(70000 + 10 * relation_index + seed - 3047)
    rng.choice(edges.shape[1], len(chosen), replace=False)
    solution = linprog(rng.random(len(valid)), A_eq=incidence, b_eq=target,
                       bounds=(0, 1), method='highs')
    if not solution.success:
        raise RuntimeError(f'degree-matched graph optimization failed: {solution.message}')
    selected = valid[solution.x > 0.5]
    for axis in (0, 1):
        np.testing.assert_array_equal(hist(edges[axis, chosen]), hist(edges[axis, selected]))
    return edges[:, selected]
