"""Training-only stress-degree strata and causal-bootstrap weights."""
from collections import Counter
import numpy as np


def stress_degree_strata(train_pos, pairs):
    degree = Counter(int(pair[1]) for pair in train_pos)
    values = sorted(degree.values())
    if not values:
        return np.zeros(len(pairs), dtype=np.int64)
    q1 = max(1, int(np.quantile(values, 0.50)))
    q2 = max(q1 + 1, int(np.quantile(values, 0.80)))
    result = []
    for _, stress in pairs:
        count = degree.get(int(stress), 0)
        result.append(0 if count == 0 else 1 if count <= q1 else 2 if count <= q2 else 3)
    return np.asarray(result, dtype=np.int64)


def causal_bootstrap_weights(train_pos, train_neg, alpha=1.0, max_ratio=5.0):
    """Estimate and normalize inverse P(label | training stress-degree stratum) weights."""
    all_pairs = np.vstack([train_pos, train_neg])
    labels = np.r_[np.ones(len(train_pos), dtype=np.int64),
                   np.zeros(len(train_neg), dtype=np.int64)]
    strata = stress_degree_strata(train_pos, all_pairs)
    n_s = Counter(strata.tolist())
    n_ys = Counter(zip(labels.tolist(), strata.tolist()))
    raw = np.empty(len(labels), dtype=np.float64)
    for i, (label, stratum) in enumerate(zip(labels, strata)):
        probability = (n_ys[(int(label), int(stratum))] + alpha) / (n_s[int(stratum)] + 2.0 * alpha)
        raw[i] = 1.0 / (len(labels) * probability)
    positive = np.clip(raw[:len(train_pos)] / raw[:len(train_pos)].mean(), 1.0 / max_ratio, max_ratio)
    negative = np.clip(raw[len(train_pos):] / raw[len(train_pos):].mean(), 1.0 / max_ratio, max_ratio)
    positive /= positive.mean()
    negative /= negative.mean()
    return positive, negative
