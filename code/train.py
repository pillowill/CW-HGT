"""Training primitives for the frozen-graph experiments."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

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
