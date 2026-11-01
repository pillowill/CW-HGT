# c_utils.pyx
#
# Optional C acceleration for the causal-walk core.
#
# Every function here mirrors ``causal_core.py`` exactly.  That file is the
# reference implementation (and the default backend); this module exists only
# for speed and is verified against the reference by
# ``tests/test_causal_parity.py``.
#
# What changed relative to the previous version
# ---------------------------------------------
# * ``histcnd`` / ``cb_backdoor`` indexed the joint frequency table with
#   ``label - 1``; Louvain emits 0-based ids, so label 0 hit ``Nyu[-1]`` (last
#   row) and, with bounds/wraparound checks disabled, could read out of range.
#   Labels are now re-encoded to 0-based indices inside the function.
# * the weight no longer multiplies by the integer label value ``j``; it is
#   ``1 / (N * p(y_i | u_i))`` with Laplace smoothing (no division by zero).
# * ``compute_transition_probs`` appended into a shared list from a ``prange``
#   loop, so the value order was not guaranteed to match the candidate order
#   used by ``np.argmax`` in the walk.  The replacement writes into a
#   preallocated array under a plain loop and returns the aligned pair
#   ``(neighbors, scores)``.
# * the transition score is ``bias * weight`` (no ``+1``), matching the
#   manuscript and the Python reference.
#
# Build:  cd code && python setup.py build_ext --inplace
# Check:  python -c "import c_utils; print(c_utils.__file__)"

import numpy as np
cimport numpy as np
cimport cython


@cython.boundscheck(False)
@cython.wraparound(False)
def community_weights(np.ndarray[np.int64_t, ndim=1] nodes,
                      np.ndarray[np.int64_t, ndim=1] labels,
                      np.ndarray[np.int64_t, ndim=1] contexts,
                      double smoothing=1.0):
    """``w_i = 1 / (N * p_hat(y_i | u_i))`` with Laplace smoothing.

    Mirrors ``causal_core.community_weights``; returns ``{node: weight}`` in
    the input order.
    """
    cdef Py_ssize_t n = nodes.shape[0]
    cdef dict weights = {}
    if n == 0:
        return weights

    if labels.shape[0] != n or contexts.shape[0] != n:
        raise ValueError("community_weights: nodes/labels/contexts length mismatch")

    # re-encode both variables to contiguous 0-based indices
    cdef np.ndarray[np.int64_t, ndim=1] y_idx = np.unique(labels, return_inverse=True)[1].astype(np.int64)
    cdef np.ndarray[np.int64_t, ndim=1] u_idx = np.unique(contexts, return_inverse=True)[1].astype(np.int64)
    cdef Py_ssize_t n_classes = int(y_idx.max()) + 1
    cdef Py_ssize_t n_contexts = int(u_idx.max()) + 1

    cdef np.ndarray[np.float64_t, ndim=2] counts = np.zeros((n_classes, n_contexts), dtype=np.float64)
    cdef np.ndarray[np.float64_t, ndim=2] conditional
    cdef Py_ssize_t i, c, u
    cdef double col_sum, p, w

    for i in range(n):
        counts[y_idx[i], u_idx[i]] += 1.0

    # conditional[c, u] = (counts[c, u] + s) / (counts[:, u].sum() + s * C)
    conditional = np.empty((n_classes, n_contexts), dtype=np.float64)
    for u in range(n_contexts):
        col_sum = 0.0
        for c in range(n_classes):
            col_sum += counts[c, u]
        for c in range(n_classes):
            conditional[c, u] = (counts[c, u] + smoothing) / (col_sum + smoothing * n_classes)

    for i in range(n):
        p = conditional[y_idx[i], u_idx[i]]
        w = 1.0 / (n * p)
        weights[int(nodes[i])] = w

    return weights


@cython.boundscheck(False)
@cython.wraparound(False)
def transition_scores(dict neighbor_table, double p, double q, dict weights, object prev_node=None):
    """``alpha = b_pq(t, v) * w_v`` for each candidate, order preserved.

    Mirrors ``causal_core.transition_scores``.  Returns
    ``(neighbors, scores)`` with ``scores[i]`` belonging to ``neighbors[i]``.
    """
    cdef Py_ssize_t length = len(weights)
    cdef list neighbors = list(weights.keys())
    cdef np.ndarray[np.float64_t, ndim=1] scores = np.empty(length, dtype=np.float64)
    cdef Py_ssize_t idx
    cdef object node, prev_neighbors = None
    cdef double weight, bias

    if prev_node is not None:
        prev_neighbors = neighbor_table.get(int(prev_node), ())

    for idx in range(length):
        node = neighbors[idx]
        weight = <double>weights[node]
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


def cb_backdoor(list nodes, np.ndarray[np.int64_t, ndim=1] labels,
                np.ndarray[np.int64_t, ndim=1] contexts, double smoothing=1.0):
    """Deprecated alias of :func:`community_weights`.

    Kept so that older call sites keep working, but the old signature
    (``X, Y, U, yr, ur, M, classes``) and its label-magnitude weighting are
    gone.  Use ``community_weights`` in new code.
    """
    cdef np.ndarray[np.int64_t, ndim=1] node_arr = np.asarray(nodes, dtype=np.int64)
    return community_weights(node_arr, labels, contexts, smoothing)
