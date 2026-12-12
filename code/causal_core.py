# -*- coding: utf-8 -*-
"""
Pure-Python reference implementation of the causal-walk core.

This module is the single source of truth for the numerical parts of the
Causal Walk (CW).  It has no dependency on DGL, PyTorch or the repo's
``set_params`` module, so it can be unit-tested in isolation and used as the
oracle against which the optional Cython accelerator (``c_utils.pyx``) is
checked.

Design points inherited from Causal GraphSAGE (Zhang et al., Pattern
Recognition 2022, ``chapter7/causal_sampling.py``):

* the neighbourhood is re-weighted by an inverse conditional probability
  ``1 / p(community | context)`` estimated on the candidate neighbourhood;
* the weights multiply a Node2Vec-style topological bias and the resulting
  scores drive a greedy step.

Deviations from the original CG code, all deliberate (see ``CHANGES.md``):

1. community labels are re-encoded to ``1..C`` before any indexing, so no
   frequency table is indexed with ``label - 1`` on 0-based Louvain output;
2. the weight is ``1 / (N * p(y_i | u_i))``.  CG multiplies by the integer
   label value ``j``, which makes the weight depend on an arbitrary community
   id (Louvain ids carry no magnitude).  A Laplace-smoothed estimate removes
   the zero-probability division at the same time;
3. the transition score is ``bias * weight``, matching the manuscript's
   ``alpha = b_pq(t, v) * w_v``.  CG's code adds an extra ``+1``
   (``bias * (1 + weight)``), which compresses the relative difference between
   candidates;
4. every function returns candidate nodes and scores as *aligned arrays*; no
   value is appended from a parallel loop.

Symbols
-------
``N``  number of candidate neighbours in the current step
``C``  number of distinct communities among those candidates
``K``  number of distinct context values among those candidates
``Y``  community pseudo-label (Louvain on the training graph)
``U``  context variable; see :func:`make_contexts` for the three modes
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "encode_labels",
    "num_classes",
    "community_weights",
    "community_frequency_weights",
    "matched_marginal_weights",
    "uniform_weights",
    "weights_for",
    "transition_scores",
    "score_to_prob",
    "greedy_next",
    "get_backend",
    "set_backend",
    "walk_sequence",
    "perturb_features",
    "walk_edges",
    "build_walk_adjacency",
    "structural_context",
    "make_contexts",
    "CONTEXT_MODES",
    "PERTURB_MODES",
    "WEIGHT_MODES",
    "SELECTION_MODES",
]

CONTEXT_MODES = ("structural", "perturb", "random")
PERTURB_MODES = ("none", "dropout", "gaussian")
WEIGHT_MODES = ("inverse_conditional", "community_frequency", "matched_marginal",
                "uniform", "edge_effects")
SELECTION_MODES = ("greedy", "prob", "epsilon_greedy", "top_p")


# --------------------------------------------------------------------------- #
# 1. community labels
# --------------------------------------------------------------------------- #
def encode_labels(raw_labels):
    """Map arbitrary community ids to contiguous ``1..C`` integers.

    Louvain (``sknetwork``) returns ``0..C-1``.  The frequency table used to
    estimate ``p(Y | U)`` was written with ``Nyu[y - 1]`` indexing, which is
    undefined for ``y = 0`` once Cython bounds/wraparound checks are disabled.
    Re-encoding here keeps a single convention everywhere downstream.

    Parameters
    ----------
    raw_labels : array-like of int

    Returns
    -------
    labels : np.ndarray, dtype int64, values in ``1..C``
    """
    raw = np.asarray(raw_labels).ravel()
    if raw.size == 0:
        return np.zeros(0, dtype=np.int64)
    _, inverse = np.unique(raw, return_inverse=True)
    return (inverse + 1).astype(np.int64)


def num_classes(labels):
    """Number of distinct communities in ``labels`` (``C``)."""
    labels = np.asarray(labels).ravel()
    return int(np.unique(labels).size) if labels.size else 0


# --------------------------------------------------------------------------- #
# 2. inverse conditional-probability weights
# --------------------------------------------------------------------------- #
def community_weights(nodes, labels, contexts, smoothing=1.0):
    """Backdoor-style re-weighting of the candidate neighbourhood.

    ``w_i = 1 / (N * p_hat(y_i | u_i))`` with

    ``p_hat(y | u) = (n(y, u) + s) / (n(u) + s * C)``

    estimated on the candidate set only (same scope as CG, which estimates on
    the sampled neighbourhood, not on the whole graph).

    Parameters
    ----------
    nodes : sequence of int
        Candidate node ids; these become the keys of the returned mapping.
    labels : array-like of int
        Community label of each candidate (encoded ``1..C`` or any integers
        with a consistent ordering).
    contexts : array-like of int
        Context value ``U`` of each candidate.
    smoothing : float
        Laplace pseudo-count ``s``.  ``s = 0`` recovers the un-smoothed
        estimator, but then an empty ``(y, u)`` cell divides by zero; values
        ``>= 1`` are recommended.

    Returns
    -------
    dict[int, float]
        ``node -> weight``.  The insertion order follows ``nodes``, which is
        what keeps :func:`transition_scores` aligned with the caller's
        neighbour order.
    """
    nodes = list(nodes)
    n = len(nodes)
    if n == 0:
        return {}

    labels = np.asarray(labels).ravel()
    contexts = np.asarray(contexts).ravel()
    if labels.size != n or contexts.size != n:
        raise ValueError(
            f"length mismatch: nodes={n}, labels={labels.size}, contexts={contexts.size}"
        )

    # continuous 0-based indices for both variables
    _, y_idx = np.unique(labels, return_inverse=True)
    _, u_idx = np.unique(contexts, return_inverse=True)
    y_idx = y_idx.ravel()
    u_idx = u_idx.ravel()
    n_classes = int(y_idx.max()) + 1
    n_contexts = int(u_idx.max()) + 1

    counts = np.zeros((n_classes, n_contexts), dtype=np.float64)
    np.add.at(counts, (y_idx, u_idx), 1.0)

    # Laplace-smoothed p(Y | U); column sums are the per-context counts
    conditional = (counts + smoothing) / (
        counts.sum(axis=0, keepdims=True) + smoothing * n_classes
    )

    weights = 1.0 / (n * conditional[y_idx, u_idx])
    return {int(node): float(w) for node, w in zip(nodes, weights)}


def community_frequency_weights(nodes, labels, smoothing=1.0):
    """Weight from the community marginal only: ``1 / (N * p(y_i))``.

    Ablation control for the conditional weight: it keeps the "rare community is
    up-weighted" behaviour but drops the context variable ``U``.  If CW-HGT does
    not beat this variant, the condition ``p(y | u)`` adds nothing beyond
    frequency weighting.
    """
    nodes = list(nodes)
    n = len(nodes)
    if n == 0:
        return {}
    labels = np.asarray(labels).ravel()
    if labels.size != n:
        raise ValueError(f"length mismatch: nodes={n}, labels={labels.size}")
    _, y_idx = np.unique(labels, return_inverse=True)
    y_idx = y_idx.ravel()
    n_classes = int(y_idx.max()) + 1
    counts = np.bincount(y_idx, minlength=n_classes).astype(np.float64)
    marginal = (counts + smoothing) / (n + smoothing * n_classes)
    weights = 1.0 / (n * marginal[y_idx])
    return {int(node): float(w) for node, w in zip(nodes, weights)}


def matched_marginal_weights(nodes, labels, contexts, smoothing=1.0):
    """Marginalize the SAME Laplace-smoothed joint Y,U table as Conditional.

    The Conditional cells use pseudocount ``s`` per (y,u). Summing over the
    K context values observed in the current candidate neighborhood gives
    p_M(Y=y)=(n(y)+s*K)/(N+s*C*K), where C is the number of community labels
    observed in that candidate neighborhood. Do NOT hard-code K=buckets=3:
    for mode='perturb', U has values 1 and 2, and a neighborhood may have K=1.
    """
    nodes = list(nodes)
    n = len(nodes)
    if n == 0:
        return {}
    labels = np.asarray(labels).ravel()
    contexts = np.asarray(contexts).ravel()
    if labels.size != n or contexts.size != n:
        raise ValueError(f"length mismatch: nodes={n}, labels={labels.size}, contexts={contexts.size}")
    _, y_idx = np.unique(labels, return_inverse=True)
    n_classes = int(y_idx.max()) + 1
    n_contexts = int(np.unique(contexts).size)
    counts = np.bincount(y_idx, minlength=n_classes).astype(np.float64)
    pseudo = float(smoothing) * n_contexts
    marg = (counts + pseudo) / (n + pseudo * n_classes)
    weights = 1.0 / (n * marg[y_idx])
    return {int(node): float(weight) for node, weight in zip(nodes, weights)}


def uniform_weights(nodes):
    """No weighting at all (``w == 1``): isolates the Node2Vec bias."""
    return {int(node): 1.0 for node in nodes}


def weights_for(nodes, labels, contexts, mode="inverse_conditional", smoothing=1.0):
    """Dispatch on the weighting scheme (E3 ablation knob)."""
    mode = str(mode).lower()
    if mode == "inverse_conditional":
        return community_weights(nodes, labels, contexts, smoothing=smoothing)
    if mode == "community_frequency":
        return community_frequency_weights(nodes, labels, smoothing=smoothing)
    if mode == "matched_marginal":
        return matched_marginal_weights(nodes, labels, contexts, smoothing=smoothing)
    if mode in ("uniform", "none"):
        return uniform_weights(nodes)
    raise ValueError(f"unknown weight mode {mode!r}; expected {WEIGHT_MODES}")


# --------------------------------------------------------------------------- #
# 3. transition scores
# --------------------------------------------------------------------------- #
def transition_scores(neighbor_table, p, q, weights, prev_node=None):
    """``alpha_{t,u,v} = b_pq(t, v) * w_v`` for every candidate ``v``.

    ``b_pq`` follows Node2Vec:

    ==================  ==========
    relation of v to t  bias
    ==================  ==========
    t is the first node ``1``
    ``v == t``          ``1 / p``
    ``v`` adjacent to t ``1``
    otherwise           ``1 / q``
    ==================  ==========

    No ``+1`` offset: the manuscript defines the score as a product, and an
    additive constant changes the relative order across bias classes.  The
    caller applies :func:`greedy_next` (argmax), so the scores do not need to
    be normalised; use :func:`score_to_prob` only for a stochastic variant.

    Returns
    -------
    (neighbors, scores) : (list[int], np.ndarray[float64])
        Strictly aligned: ``scores[i]`` belongs to ``neighbors[i]``.
    """
    neighbors = list(weights.keys())
    scores = np.empty(len(neighbors), dtype=np.float64)
    if not neighbors:
        return neighbors, scores

    prev_neighbors = None
    if prev_node is not None:
        prev_neighbors = neighbor_table.get(int(prev_node), ())

    for idx, node in enumerate(neighbors):
        weight = float(weights[node])
        if prev_node is None:
            bias = 1.0
        elif node == prev_node:
            bias = 1.0 / p
        elif node in prev_neighbors:
            bias = 1.0
        else:
            bias = 1.0 / q
        scores[idx] = bias * weight
    return neighbors, scores


def score_to_prob(scores):
    """Normalise scores into a probability vector (stochastic-walk variant)."""
    scores = np.asarray(scores, dtype=np.float64)
    total = scores.sum()
    if total <= 0 or not np.isfinite(total):
        return np.full(scores.shape, 1.0 / scores.size, dtype=np.float64)
    return scores / total


def greedy_next(neighbor_table, p, q, weights, prev_node=None):
    """Deterministic argmax step; ties resolve to the first candidate.

    ``weights`` is a ``dict`` built from an ordered neighbour list, so the
    first-tie rule is reproducible.  Returns ``None`` when there is nothing to
    choose from.
    """
    neighbors, scores = _IMPL["transition_scores"](neighbor_table, p, q, weights, prev_node)
    if not neighbors:
        return None
    return neighbors[int(np.argmax(scores))]


# --------------------------------------------------------------------------- #
# 3b. backend switch (pure Python reference vs compiled c_utils)
# --------------------------------------------------------------------------- #
_IMPL = {
    "community_weights": community_weights,
    "transition_scores": transition_scores,
}
_BACKEND_NAME = "python"


def get_backend():
    """Name of the active backend (``'python'`` or ``'cython'``)."""
    return _BACKEND_NAME


def set_backend(name="python"):
    """Select which implementations :func:`walk_sequence` uses.

    ``'python'`` (default) uses this module.  ``'cython'`` uses ``c_utils``,
    which must be built first (``python setup.py build_ext --inplace``) and is
    checked against this module by ``tests/test_causal_parity.py``.

    Raises
    ------
    ImportError
        If ``'cython'`` is requested but the extension is missing or stale
        (i.e. it does not expose the corrected API).
    """
    global _IMPL, _BACKEND_NAME

    name = str(name).lower()
    if name in ("python", "py", "reference"):
        _IMPL = {
            "community_weights": community_weights,
            "transition_scores": transition_scores,
        }
        _BACKEND_NAME = "python"
        return _BACKEND_NAME

    if name not in ("cython", "c", "c_utils"):
        raise ValueError(f"unknown backend {name!r}; expected 'python' or 'cython'")

    try:
        import c_utils  # noqa: F401
    except Exception as exc:  # pragma: no cover - depends on local build
        raise ImportError(
            "backend='cython' requested but c_utils could not be imported "
            f"({exc}). Rebuild it with `cd code && python setup.py build_ext --inplace`."
        ) from exc

    missing = [
        attr
        for attr in ("community_weights", "transition_scores")
        if not hasattr(c_utils, attr)
    ]
    if missing:
        raise ImportError(
            "the compiled c_utils is stale: missing "
            f"{missing}. Rebuild it with `python setup.py build_ext --inplace`."
        )

    _IMPL = {
        "community_weights": c_utils.community_weights,
        "transition_scores": c_utils.transition_scores,
    }
    _BACKEND_NAME = "cython"
    return _BACKEND_NAME


# --------------------------------------------------------------------------- #
# 4. the walk itself
# --------------------------------------------------------------------------- #
def walk_sequence(start, neighbor_table, labels, contexts, p, q, walk_length,
                  smoothing=1.0, weight_mode="inverse_conditional",
                  selection="greedy", rng=None, epsilon=0.1, top_p=0.9,
                  target_mask=None, target_bonus=1.0, return_weights=False,
                  edge_weights=None):
    """One CW path.

    ``walk_length`` counts *nodes*: the returned path has at most
    ``walk_length`` entries, i.e. ``walk_length - 1`` transitions.  This is the
    convention the original ``CausalWalk.causal_walk`` used and the one the
    random-walk baselines are now aligned to.

    A node without usable neighbours terminates the path (``break``) instead of
    popping the last node and re-selecting a random start: re-selection silently
    moved a path away from the node it was sampled for, and could loop forever
    on an isolated node.

    Parameters
    ----------
    weight_mode : {'inverse_conditional', 'community_frequency', 'matched_marginal', 'uniform', 'edge_effects'}
        Which re-weighting to apply (the E3 ablation knob).  The compiled
        backend only implements the default ``inverse_conditional``.
        ``'edge_effects'`` is the IG-CW intervention arm: the per-step weight
        of a candidate ``c`` is read from a pre-computed ``edge_weights``
        mapping ``{(current, c): w}`` (default ``1.0`` for unmapped pairs), so
        the walk policy is ``pi`` re-weighted by the effect predictor instead
        of by community statistics.
    selection : {'greedy', 'prob'}
        ``greedy`` = argmax of the transition score (the proposed rule);
        ``prob`` = sample from the normalised scores, which is what turns
        ``weighted sample + node2vec bias`` into its stochastic counterpart.
    rng : numpy.random.Generator or None
        Used by the stochastic selection modes.
    epsilon : float
        Exploration rate for ``selection='epsilon_greedy'``: with probability
        ``epsilon`` the next node is drawn from the normalised scores instead of
        the argmax, which keeps a greedy walk from locking onto a hub.
    top_p : float
        Nucleus size for ``selection='top_p'``: sample among the smallest set of
        candidates whose cumulative score reaches ``top_p``.
    target_mask : array-like of bool, optional
        Nodes that belong to the prediction target (the stress side).  Their
        transition score is multiplied by ``target_bonus`` (item 4 of the
        revision plan: steer the walk towards what is being predicted).
    target_bonus : float
        Multiplier applied to target-type candidates (``>= 1``).
    return_weights : bool
        Also return the per-step causal weight of the chosen node, normalised by
        the mean weight of that step's candidate set.  The message-passing graph
        uses these as edge weights.
    edge_weights : dict[(int, int), float] or None
        Required when ``weight_mode='edge_effects'``; ignored otherwise.
    """
    walk_length = int(walk_length)
    if walk_length <= 0:
        return []

    weight_mode = str(weight_mode).lower()
    selection = str(selection).lower()
    if weight_mode not in WEIGHT_MODES:
        raise ValueError(f"unknown weight mode {weight_mode!r}; expected {WEIGHT_MODES}")
    if selection not in SELECTION_MODES:
        raise ValueError(f"unknown selection {selection!r}; expected {SELECTION_MODES}")

    if target_mask is not None:
        target_mask = np.asarray(target_mask).astype(bool)

    start = int(start)
    walk = [start]
    steps = []
    while len(walk) < walk_length:
        current = walk[-1]
        candidates = neighbor_table.get(current)
        if candidates is None or len(candidates) == 0:
            break

        candidates = [int(c) for c in candidates]
        candidate_labels = np.asarray(labels[candidates])
        candidate_contexts = np.asarray(contexts[candidates])
        if weight_mode == "edge_effects":
            if edge_weights is None:
                raise ValueError(
                    "weight_mode='edge_effects' requires an edge_weights "
                    "mapping {(u, v): w}"
                )
            weights = {int(c): float(edge_weights.get((int(current), int(c)), 1.0))
                       for c in candidates}
        elif weight_mode == "inverse_conditional":
            weights = _IMPL["community_weights"](
                candidates, candidate_labels, candidate_contexts, smoothing=smoothing
            )
        else:
            weights = weights_for(candidates, candidate_labels, candidate_contexts,
                                  mode=weight_mode, smoothing=smoothing)

        prev_node = walk[-2] if len(walk) >= 2 else None
        if selection == "greedy" and (target_mask is None or target_bonus == 1.0):
            nxt = greedy_next(neighbor_table, p, q, weights, prev_node)
        else:
            if rng is None:
                rng = np.random.default_rng()
            neighbors, scores = _IMPL["transition_scores"](neighbor_table, p, q,
                                                           weights, prev_node)
            if not neighbors:
                nxt = None
            else:
                scores = np.asarray(scores, dtype=np.float64)
                if target_mask is not None and target_bonus != 1.0:
                    bonus = np.array([target_bonus if target_mask[n] else 1.0
                                      for n in neighbors], dtype=np.float64)
                    scores = scores * bonus
                probs = score_to_prob(scores)
                if selection == "epsilon_greedy" and rng.random() >= epsilon:
                    nxt = neighbors[int(np.argmax(scores))]
                elif selection == "epsilon_greedy":
                    nxt = neighbors[int(rng.choice(len(neighbors), p=probs))]
                elif selection == "top_p":
                    order = np.argsort(-probs)
                    cumulative = np.cumsum(probs[order])
                    keep = order[: int(np.searchsorted(cumulative, top_p)) + 1]
                    local = probs[keep] / probs[keep].sum()
                    nxt = neighbors[int(rng.choice(keep, p=local))]
                else:  # 'prob'
                    nxt = neighbors[int(rng.choice(len(neighbors), p=probs))]
        if nxt is None:
            break
        chosen_weight = float(weights.get(int(nxt), 1.0))
        mean_weight = float(np.mean(list(weights.values()))) if weights else 1.0
        steps.append((int(current), int(nxt),
                      1.0 if mean_weight <= 0 else chosen_weight / mean_weight))
        walk.append(int(nxt))

    if return_weights:
        return walk, steps
    return walk


# --------------------------------------------------------------------------- #
# 5. feature perturbation (continuous features)
# --------------------------------------------------------------------------- #
def perturb_features(X, node_mask, mode="none", drop_rate=0.3, noise_scale=1.0,
                     seed=None, mask_rate=0.3):
    """Perturb continuous node features for the nodes flagged in ``node_mask``.

    The CG implementation flips binary bag-of-words entries (``0 -> 1``,
    ``1 -> 0``).  CW-HGT features are continuous (CGRNA descriptors, FastText
    embeddings), where that flip is a no-op for any value other than 0 or 1 and
    leaves a stale row buffer behind.  A mask/perturbation that preserves the
    *observability* semantics is used instead:

    ``mode='dropout'``
        independent per-node Bernoulli drop of each dimension (missing data);
    ``mode='gaussian'``
        additive Gaussian noise scaled by each feature's standard deviation;
    ``mode='none'``
        identity (default: ordinary training does not perturb features).

    Parameters
    ----------
    X : ndarray (n_nodes, n_dims)
    node_mask : array-like of bool, shape (n_nodes,)
        Which rows may be perturbed (in ``'perturb'`` context mode this is
        ``U == 1``); rows outside the mask are copied unchanged.
    drop_rate : float
        Probability of zeroing a dimension in ``'dropout'`` mode, only for the
        affected dimensions drawn independently per row.
    noise_scale : float
        Multiplier on the per-dimension standard deviation in ``'gaussian'``.
    seed : int or None
        Seed of a ``numpy.random.default_rng``; ``None`` draws fresh entropy.
    mask_rate : float
        Kept for signature compatibility with the CG observability mask; the
        dropout mode applies ``drop_rate`` per entry independently, so it is
        not used.

    Returns
    -------
    ndarray, same shape and dtype as ``X``
    """
    mode = str(mode).lower()
    if mode not in PERTURB_MODES:
        raise ValueError(f"unknown perturb mode {mode!r}; expected one of {PERTURB_MODES}")

    X = np.asarray(X)
    out_dtype = X.dtype
    X = X.astype(np.float64, copy=True)
    out = X
    if mode == "none":
        return out.astype(out_dtype, copy=False)

    mask = np.asarray(node_mask).ravel()
    if mask.size != X.shape[0]:
        raise ValueError(f"node_mask has {mask.size} entries, X has {X.shape[0]} rows")
    mask = mask.astype(bool)
    if not mask.any():
        return out.astype(out_dtype, copy=False)

    rng = np.random.default_rng(seed)
    rows = out[mask]
    if mode == "dropout":
        keep = rng.random(rows.shape) >= float(drop_rate)
        out[mask] = np.where(keep, rows, 0.0)
    else:  # gaussian
        scale = out.std(axis=0, ddof=0)
        scale[~np.isfinite(scale)] = 0.0
        noise = rng.standard_normal(rows.shape) * scale * float(noise_scale)
        out[mask] = rows + noise
    return out.astype(out_dtype, copy=False)


# --------------------------------------------------------------------------- #
# 6. CW subgraph = consecutive edges of the sampled paths
# --------------------------------------------------------------------------- #
def _iter_paths(walks):
    """Yield individual paths from any of the shapes the walkers produce.

    Accepted inputs
    ---------------
    * ``ndarray`` of shape ``(n_nodes, walk_length)`` (random-walk baselines,
      padded with ``-1``);
    * ``dict`` ``node -> path`` or ``node -> [path, ...]``;
    * ``list`` of paths, or ``list`` of ``[path, ...]`` (``multi_n > 1``).
    """
    if walks is None:
        return
    if isinstance(walks, dict):
        entries = list(walks.values())
    elif isinstance(walks, np.ndarray):
        entries = list(walks) if walks.ndim > 1 else [walks]
    else:
        entries = list(walks)
    for entry in entries:
        yield from _iter_entry(entry)


def _iter_entry(entry):
    """Yield the paths inside one element of a walk container."""
    if entry is None:
        return
    if isinstance(entry, np.ndarray):
        if entry.ndim == 1:
            yield [int(v) for v in entry if int(v) >= 0]
        else:
            for row in entry:
                yield from _iter_entry(row)
        return
    if isinstance(entry, (list, tuple)):
        if len(entry) == 0:
            return
        if isinstance(entry[0], (int, np.integer)):
            yield [int(v) for v in entry if int(v) >= 0]
        else:
            for path in entry:
                yield from _iter_entry(path)
        return
    if isinstance(entry, (int, np.integer)):
        yield [int(entry)]


def walk_edges(walks):
    """Consecutive ``(u, v)`` pairs of every sampled path."""
    src, dst = [], []
    for path in _iter_paths(walks):
        for u, v in zip(path[:-1], path[1:]):
            src.append(int(u))
            dst.append(int(v))
    return src, dst


def build_walk_adjacency(walks, original_adj, symmetrize=False, edge_values=None,
                        default_value=1.0):
    """Adjacency of the CW subgraph, built from *consecutive* path edges.

    The previous implementation connected the start node of a path to every
    later node (``A -> B, A -> C, A -> D`` for the path ``A -> B -> C -> D``),
    which turns a path into a star and can create pairs the network does not
    contain.  Only ``(u, v)`` pairs that are consecutive on a sampled path are
    kept, and only when the original adjacency already has that edge.

    Parameters
    ----------
    walks : see :func:`_iter_paths`
    original_adj : ndarray (n_nodes, n_nodes)
        Adjacency the walks were sampled on; acts as the allowed-edge mask.
    symmetrize : bool
        Add the reverse ``(v, u)`` for each kept edge.  Default ``False``:
        block directions are kept exactly as the network defines them.

    Returns
    -------
    ndarray, same shape/dtype as ``original_adj``, entries in ``{0, 1}``
    """
    adj = np.zeros_like(original_adj, dtype=np.float64)
    allowed = np.asarray(original_adj)
    n = adj.shape[0]
    edge_values = edge_values or {}

    for u, v in zip(*walk_edges(walks)):
        if not (0 <= u < n and 0 <= v < n):
            continue
        if u == v:
            continue
        if allowed[u, v] == 0:
            continue
        value = float(edge_values.get((u, v), default_value))
        # keep the strongest evidence when several paths traverse the same edge
        adj[u, v] = max(adj[u, v], value)
        if symmetrize:
            adj[v, u] = max(adj[v, u], value)
    return adj


# --------------------------------------------------------------------------- #
# 7. context variable U
# --------------------------------------------------------------------------- #
def structural_context(adj, buckets=3):
    """Structural context: degree quantile bucket, values ``1..buckets``.

    A deterministic, graph-derived grouping.  Unlike a random ``U`` it is a
    genuine (if coarse) graph context, so ``p(Y | U)`` is not degenerate by
    construction.  Ties may leave a bucket empty; the smoothed estimator in
    :func:`community_weights` is not affected because it only enumerates the
    values actually present in the candidate set.
    """
    adj = np.asarray(adj)
    degree = (adj != 0).sum(axis=1).astype(np.float64)
    buckets = int(buckets)
    if buckets <= 1 or degree.size == 0:
        return np.ones(degree.size, dtype=np.int64)
    edges = np.quantile(degree, np.linspace(0.0, 1.0, buckets + 1)[1:-1])
    return (1 + np.digitize(degree, edges)).astype(np.int64)


def make_contexts(adj, mode="structural", seed=None, buckets=3):
    """Build the context variable ``U`` and the matching perturbation mask.

    Returns
    -------
    (contexts, perturb_mask) : (ndarray[int64], ndarray[bool])
        ``perturb_mask`` flags the nodes whose features must be perturbed.  It
        is all ``False`` unless ``mode='perturb'``, which is the mode that
        mirrors CG: a node is perturbed exactly when ``U == 1``.

    Modes
    -----
    ``'structural'`` (default)
        ``U`` = degree quantile bucket of the training graph.  No feature
        perturbation, so ordinary training never depends on a synthetic
        perturbation.
    ``'perturb'``
        ``U`` drawn uniformly from ``{1, 2}``; ``U == 1`` marks the nodes whose
        features *are* perturbed.  This is the CG-faithful controlled setting.
    ``'random'``
        Legacy behaviour (random ``U``, no perturbation) kept only to reproduce
        the previously reported numbers.  A random ``U`` is not an observed
        confounder: with ``U`` independent of ``Y``, ``p(Y | U)`` collapses to
        ``p(Y)`` and the weights mostly track community frequency plus
        finite-sample noise.
    """
    mode = str(mode).lower()
    if mode not in CONTEXT_MODES:
        raise ValueError(f"unknown causal mode {mode!r}; expected one of {CONTEXT_MODES}")

    n_nodes = np.asarray(adj).shape[0]
    rng = np.random.default_rng(seed)

    if mode == "structural":
        return structural_context(adj, buckets=buckets), np.zeros(n_nodes, dtype=bool)
    if mode == "perturb":
        # Match the original seeded np.random.randint without changing the
        # global RNG state used for graph/model initialization.
        contexts = np.random.RandomState(seed).randint(1, 3, size=n_nodes).astype(np.int64)
        return contexts, contexts == 1
    contexts = rng.integers(1, 3, size=n_nodes).astype(np.int64)
    return contexts, np.zeros(n_nodes, dtype=bool)
