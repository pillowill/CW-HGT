# -*- coding: utf-8 -*-
"""
@Time ： 2024/6/5 16:49
@Auth ： He Yu
@File ：utils.py
@IDE ：PyCharm

Small helpers shared by the entry points and the analysis scripts.

The numerical parts of the causal walk used to be duplicated here (a Python
copy of the Cython ``c_utils`` functions).  They now live in ``causal_core.py``
and the names below are thin, backward-compatible shims so that the analysis
scripts (``draw_auc.py``, ``MetaRelationAttentionAnalysis.py``, ``CW_ays.py``)
keep importing.  New code should call ``causal_core`` directly.
"""
import json
import os.path

import numpy as np

import causal_core


def cal_conUs(num_nodes, seed=None, is_test=False, mode="random", adj=None, buckets=3):
    """Context variable ``U`` for every node.

    Parameters
    ----------
    num_nodes : int
    seed : int or None
    is_test : bool
        Legacy flag used by the analysis scripts, where no seed was passed.
        Treated as ``seed = 1`` so the draw stays reproducible.
    mode : {'random', 'structural', 'perturb'}
        See :func:`causal_core.make_contexts`.  ``'random'`` is the legacy
        behaviour kept for the analysis scripts; the training entry points pass
        the mode explicitly.
    adj : ndarray or None
        Required by ``mode='structural'``.
    buckets : int
        Number of degree buckets for ``mode='structural'``.

    Returns
    -------
    ndarray[int64], shape (num_nodes,), values >= 1
    """
    if is_test and seed is None:
        seed = 1
    if mode == "structural" and adj is None:
        raise ValueError("mode='structural' needs the training adjacency `adj`")
    if adj is None:
        adj = np.zeros((int(num_nodes), int(num_nodes)), dtype=np.float64)
    contexts, _ = causal_core.make_contexts(adj, mode=mode, seed=seed, buckets=buckets)
    return contexts


def get_perturbation(con_Us, X, mode="dropout", drop_rate=0.3, noise_scale=1.0, seed=None):
    """Perturb the features of the nodes with ``U == 1``.

    Replaces the old binary 0/1 flip, which is a no-op on continuous CGRNA /
    FastText features and reused one stale row buffer across nodes.  See
    :func:`causal_core.perturb_features`; pass ``mode='none'`` to disable.
    """
    contexts = np.asarray(con_Us).ravel()
    mask = contexts == 1
    return causal_core.perturb_features(
        X, mask, mode=mode, drop_rate=drop_rate, noise_scale=noise_scale, seed=seed
    )


# --------------------------------------------------------------------------- #
# Backward-compatible shims for the old causal helpers
# --------------------------------------------------------------------------- #
def cb_backdoor(nodes, labels, contexts, smoothing=1.0):
    """Deprecated: use :func:`causal_core.community_weights`.

    The old signature was ``cb_backdoor(X, Y, U, yr, ur, M, classes)`` and the
    old formula multiplied the weight by the integer community id; both are
    gone (see ``CHANGES.md``).
    """
    return causal_core.community_weights(nodes, labels, contexts, smoothing=smoothing)


def compute_transition_scores(neighbor_table, p, q, weights, prev_node=None):
    """``(neighbors, scores)`` aligned pair - use this one."""
    return causal_core.transition_scores(neighbor_table, p, q, weights, prev_node)


def compute_transition_probs(neighbor_table, p, q, w, prev_node=None):
    """Deprecated: normalised scores in ``list(w.keys())`` order.

    Kept for the analysis scripts.  The returned array is aligned with
    ``list(w.keys())``; the old implementation appended from a ``prange`` loop
    and did not guarantee that.
    """
    _, scores = causal_core.transition_scores(neighbor_table, p, q, w, prev_node)
    if scores.size == 0:
        return scores
    total = scores.sum()
    return scores if total <= 0 else scores / total


# --------------------------------------------------------------------------- #
# Miscellaneous
# --------------------------------------------------------------------------- #
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NumpyEncoder, self).default(obj)


def save_causal_walks(savePath, walk_dict, walk_len, idx):
    os.makedirs(savePath, exist_ok=True)
    with open(f"{savePath}/{idx}_saved_{walk_len}_walks.json", "w+", encoding='utf-8') as f:
        f.write(json.dumps(walk_dict, ensure_ascii=False, indent=4, cls=NumpyEncoder))


def check_duplicate_rows(array):
    structured_array = np.ascontiguousarray(array).view(
        np.dtype((np.void, array.dtype.itemsize * array.shape[1]))
    )
    _, unique_indices = np.unique(structured_array, return_index=True)
    duplicate_indices = np.setdiff1d(np.arange(array.shape[0]), unique_indices)
    if len(duplicate_indices) > 0:
        return duplicate_indices
    print("No duplicate rows found.")
    return False


def attn_arr(meta_attn_scores, n_layers):
    meta_attn_arrs = {}
    for l in range(n_layers):
        meta_attn_score = [np.max(i.cpu().numpy()) for i in meta_attn_scores[l]]
        meta_attn_arr = np.zeros(shape=(3, 3))
        meta_attn_arr[0, 0] = meta_attn_score[0]
        meta_attn_arr[0, 1] = meta_attn_score[2]
        meta_attn_arr[0, 2] = meta_attn_score[1]
        meta_attn_arr[1, 0] = meta_attn_score[6]
        meta_attn_arr[1, 1] = meta_attn_score[4]
        meta_attn_arr[1, 2] = meta_attn_score[5]
        meta_attn_arr[2, 0] = meta_attn_score[3]
        meta_attn_arr[2, 1] = meta_attn_score[7]
        meta_attn_arr[2, 2] = meta_attn_score[8]
        meta_attn_arrs[l] = meta_attn_arr
    return meta_attn_arrs


if __name__ == '__main__':
    pass
