# -*- coding: utf-8 -*-
"""Fold / seed / negative-candidate construction for every revision experiment.

All experiments share the frozen splits written here, so E1-E5 compare the same
data partitions.  Splits are stored by *position in* ``Dataset.ls_pairs``
(not by node id) plus the SHA-256 of the pair array, so a silently changed input
file invalidates the split instead of silently reusing it.

Protocols
---------
``A``  repeated k-fold cross-validation (default 5 repeats x 10 folds).
       Within each outer fold the training positives are split again into
       ``train`` / ``val``; ``val`` is used only to pick the classification
       threshold, never to fit the model.
``B``  one fixed independent hold-out (default 20 % of the positives).  The
       remaining positives get an inner k-fold for model selection; the
       hold-out is scored once.

Negative candidates
-------------------
Every fold stores a *nested* pool of unobserved pairs at 1:10 (10 negatives per
positive, sampled without replacement from pairs that are not positive).  The
1:1 / 1:5 / 1:10 settings are prefixes of that pool, so E2 changes only the
ratio and not the candidate identity.  Test negatives come from a disjoint
draw with its own seed.

Unobserved pairs are not experimentally confirmed negatives; the field name
``neg`` is shorthand, and the experiment records say "sampled negatives".
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np

DEFAULT_ROOTS = "splits"


def pairs_hash(pairs):
    arr = np.ascontiguousarray(pairs, dtype=np.int64)
    return hashlib.sha256(arr.tobytes()).hexdigest()[:32]


def _sample_pairs(rng, n, n_lnc, n_stress, forbidden):
    """``n`` distinct unobserved (lnc, stress) pairs, excluding ``forbidden``."""
    chosen = []
    seen = set()
    guard = 0
    limit = 200 * max(1, n)
    while len(chosen) < n and guard < limit:
        guard += 1
        u = int(rng.integers(0, n_lnc))
        v = int(rng.integers(0, n_stress))
        key = (u, v)
        if key in forbidden or key in seen:
            continue
        seen.add(key)
        chosen.append(key)
    if len(chosen) < n:
        raise RuntimeError(f"could only sample {len(chosen)} of {n} negatives")
    return np.asarray(chosen, dtype=np.int64)


def _split_positions(rng, positions, val_frac):
    """Split positions into (train, val) with at least one validation pair."""
    positions = np.asarray(positions, dtype=np.int64)
    shuffled = positions.copy()
    rng.shuffle(shuffled)
    n_val = max(1, int(round(len(shuffled) * val_frac)))
    if len(shuffled) - n_val < 1:
        n_val = 0
    val = np.sort(shuffled[:n_val])
    train = np.sort(shuffled[n_val:])
    return train, val


def build_protocol_a(pairs, n_lnc, n_stress, n_repeats=5, k_folds=10,
                     val_frac=0.1, neg_per_pos=10, test_neg_per_pos=1, seed_base=1000):
    """Repeated stratified k-fold over the positive pairs.

    ``test_neg_per_pos`` sizes the *stored* test-negative pool; the runner uses a
    prefix of it, so the E2 evaluation-side sweep (1:1 / 1:5 / 1:10) reuses the
    same candidates instead of drawing new ones.
    """
    n = len(pairs)
    positive_keys = {tuple(map(int, p)) for p in pairs}
    records = []
    for repeat in range(n_repeats):
        rng = np.random.default_rng(seed_base + repeat)
        order = np.arange(n)
        rng.shuffle(order)
        folds = np.array_split(order, k_folds)
        for fold in range(k_folds):
            test_idx = np.sort(folds[fold])
            rest = np.sort(np.concatenate([folds[i] for i in range(k_folds) if i != fold]))
            split_rng = np.random.default_rng(seed_base + 100 * repeat + fold)
            train_idx, val_idx = _split_positions(split_rng, rest, val_frac)

            train_keys = {tuple(map(int, pairs[i])) for i in train_idx}
            val_keys = {tuple(map(int, pairs[i])) for i in val_idx}
            test_keys = {tuple(map(int, pairs[i])) for i in test_idx}

            train_neg = _sample_pairs(split_rng, len(train_idx) * neg_per_pos,
                                      n_lnc, n_stress, positive_keys | train_keys)
            val_neg = _sample_pairs(
                np.random.default_rng(seed_base + 5 * 1000 + 100 * repeat + fold),
                max(1, len(val_idx)), n_lnc, n_stress, positive_keys,
            )
            forbidden_test = positive_keys | set(map(tuple, train_neg.tolist()))
            test_neg = _sample_pairs(
                np.random.default_rng(seed_base + 7 * 1000 + 100 * repeat + fold),
                len(test_idx) * max(1, test_neg_per_pos), n_lnc, n_stress, forbidden_test,
            )
            _assert_disjoint(train_idx, val_idx, test_idx)
            records.append({
                "protocol": "A", "repeat": repeat, "fold": fold,
                "train": train_idx, "val": val_idx, "test": test_idx,
                "train_neg": train_neg, "val_neg": val_neg, "test_neg": test_neg,
                "n_train_pos": len(train_idx), "n_val_pos": len(val_idx),
                "n_test_pos": len(test_idx),
                "seeds": {"repeat": seed_base + repeat, "fold": seed_base + 100 * repeat + fold},
                "_keys": (train_keys, val_keys, test_keys),
            })
    return records


def build_protocol_b(pairs, n_lnc, n_stress, test_frac=0.2, inner_folds=5,
                     val_frac=0.1, neg_per_pos=10, seed=2000):
    """Historical internal folds; ``test`` is NOT the independent holdout.

    Retained to load/check historical split identity. New independent-test
    runs use :func:`build_protocol_b_final` instead.
    """
    n = len(pairs)
    rng = np.random.default_rng(seed)
    order = np.arange(n)
    rng.shuffle(order)
    n_test = max(1, int(round(n * test_frac)))
    test_idx = np.sort(order[:n_test])
    pool = np.sort(order[n_test:])
    positive_keys = {tuple(map(int, p)) for p in pairs}
    folds = np.array_split(pool, inner_folds)

    records = []
    for fold in range(inner_folds):
        inner_test = np.sort(folds[fold])
        rest = np.sort(np.concatenate([folds[i] for i in range(inner_folds) if i != fold]))
        split_rng = np.random.default_rng(seed + 1 + fold)
        train_idx, val_idx = _split_positions(split_rng, rest, val_frac)

        train_neg = _sample_pairs(split_rng, len(train_idx) * neg_per_pos,
                                  n_lnc, n_stress, positive_keys)
        val_neg = _sample_pairs(
            np.random.default_rng(seed + 500 + fold), max(1, len(val_idx)),
            n_lnc, n_stress, positive_keys,
        )
        test_pos_keys = {tuple(map(int, pairs[i])) for i in test_idx}
        test_neg = _sample_pairs(
            np.random.default_rng(seed + 900 + fold), len(test_idx), n_lnc, n_stress,
            positive_keys | {tuple(map(int, p)) for p in train_neg},
        )
        _assert_disjoint(train_idx, val_idx, inner_test)
        records.append({
            "protocol": "B", "repeat": 0, "fold": fold,
            "train": train_idx, "val": val_idx, "test": inner_test,
            "test_independent": test_idx,
            "train_neg": train_neg, "val_neg": val_neg, "test_neg": test_neg,
            "n_train_pos": len(train_idx), "n_val_pos": len(val_idx),
            "n_test_pos": len(inner_test), "n_test_independent": len(test_idx),
            "seeds": {"holdout": seed, "inner_fold": seed + 1 + fold},
            "_test_independent_keys": test_pos_keys,
        })
    return records


def build_fixed_811(pairs, n_lnc, n_stress, seed=1000,
                    train_neg_per_pos=10, test_neg_per_pos=10):
    """Frozen 80/10/10 positive-edge split with disjoint negative pools.

    Validation and test each receive round(0.1 * n) positives; training gets
    the remainder. The main experiment uses 1:1 prefixes of the negative
    pools. Larger pools support the already-requested ratio sensitivity runs
    without changing positive partitions or redrawing candidate identities.
    """
    pairs = np.asarray(pairs, dtype=np.int64)
    n_hold = int(round(0.1 * len(pairs)))
    if n_hold < 1 or len(pairs) - 2 * n_hold < 1:
        raise ValueError('Not enough positive pairs for an 8:1:1 split')
    order = np.random.default_rng(seed).permutation(len(pairs))
    test = np.sort(order[:n_hold])
    val = np.sort(order[n_hold:2 * n_hold])
    train = np.sort(order[2 * n_hold:])
    used = set(map(tuple, pairs.tolist()))
    train_neg = _sample_pairs(np.random.default_rng(seed + 1),
                              len(train) * train_neg_per_pos, n_lnc, n_stress, used)
    used |= set(map(tuple, train_neg.tolist()))
    val_neg = _sample_pairs(np.random.default_rng(seed + 2), len(val),
                            n_lnc, n_stress, used)
    used |= set(map(tuple, val_neg.tolist()))
    test_neg = _sample_pairs(np.random.default_rng(seed + 3),
                             len(test) * test_neg_per_pos, n_lnc, n_stress, used)
    _assert_disjoint(train, val, test)
    return [{'protocol': 'fixed_8_1_1', 'repeat': 0, 'fold': 0,
             'train': train, 'val': val, 'test': test,
             'train_neg': train_neg, 'val_neg': val_neg, 'test_neg': test_neg,
             'n_train_pos': len(train), 'n_val_pos': len(val), 'n_test_pos': len(test),
             'seeds': {'partition': seed, 'train_neg': seed + 1,
                       'val_neg': seed + 2, 'test_neg': seed + 3}}]


def build_protocol_b_final(pairs, n_lnc, n_stress, test_frac=0.2,
                           val_frac=0.1, seed=2000):
    """Score the fixed outer holdout, rather than its internal CV folds.

    The outer positives match the historical B_independent_holdout exactly.
    Hyperparameters are fixed before this run. A validation subset of the
    remaining positives supplies the threshold and (optionally) early stopping.
    """
    rng = np.random.default_rng(seed)
    order = np.arange(len(pairs))
    rng.shuffle(order)
    n_test = max(1, int(round(len(pairs) * test_frac)))
    test = np.sort(order[:n_test])
    pool = np.sort(order[n_test:])
    train, val = _split_positions(np.random.default_rng(seed + 1), pool, val_frac)
    known = set(map(tuple, np.asarray(pairs).tolist()))
    train_neg = _sample_pairs(np.random.default_rng(seed + 2), len(train),
                              n_lnc, n_stress, known)
    used = known | set(map(tuple, train_neg.tolist()))
    val_neg = _sample_pairs(np.random.default_rng(seed + 3), len(val),
                            n_lnc, n_stress, used)
    used |= set(map(tuple, val_neg.tolist()))
    test_neg = _sample_pairs(np.random.default_rng(seed + 4), len(test),
                             n_lnc, n_stress, used)
    _assert_disjoint(train, val, test)
    return [{"protocol": "B_final", "repeat": 0, "fold": 0,
             "train": train, "val": val, "test": test,
             "test_independent": test.copy(),
             "train_neg": train_neg, "val_neg": val_neg, "test_neg": test_neg,
             "n_train_pos": len(train), "n_val_pos": len(val),
             "n_test_pos": len(test), "n_test_independent": len(test),
             "seeds": {"holdout": seed, "partition": seed + 1,
                       "train_neg": seed + 2, "val_neg": seed + 3,
                       "test_neg": seed + 4}}]


def _conditional_negatives(pos_pairs, positive_set, vary_axis, n_other, rng, max_attempts=200):
    """Negatives that share the tested node and vary the other one.

    ``vary_axis=1`` keeps the lncRNA and varies the stress (used when lncRNAs are
    held out); ``vary_axis=0`` keeps the stress and varies the lncRNA.
    """
    negatives = []
    seen = set()
    for pair in np.asarray(pos_pairs, dtype=np.int64):
        for _ in range(max_attempts):
            candidate = pair.copy()
            candidate[vary_axis] = int(rng.integers(0, n_other))
            key = (int(candidate[0]), int(candidate[1]))
            if key in positive_set or key in seen:
                continue
            seen.add(key)
            negatives.append(key)
            break
    return np.asarray(negatives, dtype=np.int64) if negatives else np.zeros((0, 2), dtype=np.int64)


def build_group_holdout(pairs, group_ids, n_lnc, n_stress, held_groups,
                        vary_axis=1, val_frac=0.1, neg_per_pos=1, seed=3000,
                        protocol="cold"):
    """One fold per held-out group of nodes (cold start, leave-one-species-out).

    The held-out group's ``l_s`` associations are removed from the training
    graph; sequence, semantic and similarity information is left untouched, so
    this is *association* transfer rather than zero-shot node generalisation.
    Test negatives keep the held-out node fixed, otherwise they would be
    trivially separable from the positives.
    """
    pairs = np.asarray(pairs, dtype=np.int64)
    group_ids = np.asarray(group_ids)
    positive_set = {tuple(map(int, p)) for p in pairs}
    records = []
    for fold, group in enumerate(held_groups):
        held = np.where(group_ids == group)[0]
        rest = np.where(group_ids != group)[0]
        if len(held) == 0 or len(rest) == 0:
            continue
        split_rng = np.random.default_rng(seed + fold)
        train_idx, val_idx = _split_positions(split_rng, rest, val_frac)
        train_neg = _sample_pairs(split_rng, max(1, len(train_idx)) * neg_per_pos,
                                  n_lnc, n_stress, positive_set)
        val_neg = _sample_pairs(np.random.default_rng(seed + 500 + fold),
                                max(1, len(val_idx)), n_lnc, n_stress, positive_set)
        test_pairs = pairs[held]
        test_neg = _conditional_negatives(
            test_pairs, positive_set, vary_axis,
            n_stress if vary_axis == 1 else n_lnc,
            np.random.default_rng(seed + 900 + fold),
        )
        _assert_disjoint(train_idx, val_idx, held)
        records.append({
            "protocol": protocol, "repeat": 0, "fold": fold,
            "group": str(group),
            "train": train_idx, "val": val_idx, "test": held,
            "train_neg": train_neg, "val_neg": val_neg, "test_neg": test_neg,
            "n_train_pos": len(train_idx), "n_val_pos": len(val_idx),
            "n_test_pos": len(held),
            "seeds": {"holdout": seed + fold},
        })
    return records


def _assert_disjoint(train, val, test):
    for name, a, b in (("train/val", train, val), ("train/test", train, test), ("val/test", val, test)):
        if len(np.intersect1d(a, b)) > 0:
            raise AssertionError(f"{name} overlap in split")


def leakage_report(pairs, record):
    """Checks E1 asks for, computed from pair identities (not positions)."""
    keys = {name: {tuple(map(int, pairs[i])) for i in rec}
            for name, rec in (("train", record["train"]), ("val", record["val"]),
                              ("test", record["test"]))}
    report = {
        "test_inter_train": len(keys["test"] & keys["train"]),
        "test_inter_val": len(keys["test"] & keys["val"]),
        "test_inter_train_neg": len(keys["test"] & set(map(tuple, record["test_neg"].tolist()))
                                  & set(map(tuple, record["train_neg"].tolist()))),
        "union_covers_all_pairs": len(keys["train"]) + len(keys["val"]) + len(keys["test"]) == len(pairs),
    }
    return report


# --------------------------------------------------------------------------- #
# persistence
# --------------------------------------------------------------------------- #
def ensure(root, name, pairs, builder, **kwargs):
    """Reuse the frozen split file when it matches the current pairs.

    Splits are written once and then shared by every experiment, so concurrent
    runs never race on the same file and a later rerun cannot silently change
    the folds.
    """
    manifest_path = os.path.join(root, name, "manifest.json")
    current = pairs_hash(pairs)
    if os.path.isfile(manifest_path):
        manifest, records = load(root, name)
        if manifest.get("pairs_sha256") != current:
            raise RuntimeError(
                f"split {name!r} was built from different positive pairs "
                f"({manifest.get('pairs_sha256')} != {current}); delete {root}/{name} to rebuild"
            )
        print(f"[splits] reusing {name} ({len(records)} folds, sha {current})")
        return records
    records = builder(pairs, **kwargs)
    save(records, pairs, root, name)
    return records


def save(records, pairs, root, name):
    directory = os.path.join(root, name)
    os.makedirs(directory, exist_ok=True)
    payload = {}
    manifest = {
        "name": name,
        "pairs": int(len(pairs)),
        "pairs_sha256": pairs_hash(pairs),
        "folds": [],
    }
    for rec in records:
        tag = f"repeat{rec['repeat']}_fold{rec['fold']}"
        for key in ("train", "val", "test", "test_independent", "train_neg", "val_neg", "test_neg"):
            if key in rec:
                payload[f"{tag}_{key}"] = rec[key]
        manifest["folds"].append({
            "tag": tag, "protocol": rec["protocol"], "repeat": rec["repeat"],
            "fold": rec["fold"], "group": rec.get("group"),
            "n_train_pos": int(rec["n_train_pos"]), "n_val_pos": int(rec["n_val_pos"]),
            "n_test_pos": int(rec["n_test_pos"]),
            "seeds": rec.get("seeds", {}),
        })
    np.savez_compressed(os.path.join(directory, "folds.npz"), **payload)
    with open(os.path.join(directory, "manifest.json"), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)
    print(f"[splits] wrote {len(records)} folds -> {directory}")
    return directory


def load(root, name):
    directory = os.path.join(root, name)
    with open(os.path.join(directory, "manifest.json"), encoding="utf-8") as handle:
        manifest = json.load(handle)
    arrays = np.load(os.path.join(directory, "folds.npz"))
    records = []
    for entry in manifest["folds"]:
        tag = entry["tag"]
        rec = dict(entry)
        for key in ("train", "val", "test", "test_independent", "train_neg", "val_neg", "test_neg"):
            lossy = f"{tag}_{key}"
            if lossy in arrays:
                rec[key] = arrays[lossy]
        records.append(rec)
    return manifest, records
