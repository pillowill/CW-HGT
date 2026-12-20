"""Recompute the external comparisons from score grids, without training libraries."""
import argparse
import numpy as np
import pandas as pd
from scipy.special import expit
from protocol import ROOT, GRAPH, JOBS


def groups(E, pool, labels):
    for s, k in sorted({(s, labels[l]) for l, s in E}):
        p = E[(E[:, 1] == s) & (labels[E[:, 0]] == k)]
        n = pool[(pool[:, 1] == s) & (labels[pool[:, 0]] == k)]
        if len(n):
            yield (tuple(p.T), tuple(n.T))

def metrics(X, Q):
    u = pr = total = 0
    for a, b in Q:
        pos = X[a]
        neg = np.sort(X[b])
        lo = neg.searchsorted(pos)
        hi = neg.searchsorted(pos, 'right')
        hits = len(pos) - np.sort(pos).searchsorted(pos)
        u += np.sum((lo + hi) / (2 * len(neg)))
        pr += np.sum(hits / (hits + len(neg) - lo))
        total += len(pos)
    return (u / total, pr / total)


def evaluate(f, name, seed, X, raw, z, species):
    E, EN, V = z["E"], z["EN"], z["V"]
    labels = species if f.startswith("loso") else np.zeros(len(species))
    q = list(groups(E, z["pool"], labels))
    def score(X, p, n):
        return metrics(X, [(tuple(p.T), tuple(n.T))])
    assert X.shape == (157, 46) and np.isfinite(X).all()
    row = dict(split=f, method=name, seed=seed, test=len(E), eligible=sum((len(p[0]) for p, n in q)))
    v = X[tuple(V.T)]
    n = X[tuple(z['VN'].T)]
    ts = np.unique(np.r_[v, n])
    tp = (v[:, None] >= ts).sum(0)
    fp = (n[:, None] >= ts).sum(0)
    th = ts[np.argmax(2 * tp / (len(v) + tp + fp))]
    tp = (X[tuple(E.T)] >= th).sum()
    fp = (X[tuple(EN.T)] >= th).sum()
    row['f1'] = 2 * tp / (len(E) + tp + fp)
    row['threshold'] = th
    row['auc'], row['ap'] = score(X, E, EN)
    row['val_auc'], row['val_ap'] = score(X, V, z['VN'])
    if q:
        row['fixed'], row['fixed_ap'] = metrics(raw.astype(float), q)
    return row


def replay(rerun):
    with np.load(GRAPH / 'relations.npz') as rel:
        species = rel['species']
    rows = []
    for split, method, seed in JOBS:
        key = f'{split}/{method}/seed{seed}'
        path = ROOT / ('rerun/' + key + '/predictions.npz' if rerun else 'results/' + key + '.npz')
        with np.load(path) as data, np.load(GRAPH / split / 'split.npz') as z:
            raw = data['full_scores']
            prob = data.get('probabilities', raw)
            np.testing.assert_allclose(expit(raw.astype(float)) if seed else raw, prob, atol=1.01e-6, rtol=0)
            rows.append(evaluate(split, method, seed, prob, raw, z, species))
    return pd.DataFrame(rows)


def summarize(runs):
    cols = ['auc', 'ap', 'f1', 'fixed', 'fixed_ap']
    folds = runs.groupby(['method', 'split']).mean(numeric_only=True).reset_index()
    summary = []
    for method, data in folds.groupby('method'):
        cv = data[data.split.str.startswith('cv')]
        lo = data[data.split.str.startswith('loso')]
        assert len(cv) == 10 and len(lo) == 8 and cv.test.sum() == lo.test.sum() == 226
        assert lo.eligible.sum() == 214 and (lo.eligible > 0).sum() == 4
        row = dict(method=method)
        for col in cols:
            row['cv_' + col] = cv[col].mean()
            row['cv_' + col + '_sd'] = cv[col].std()
            w = lo.eligible if col.startswith('fixed') else lo.test
            assert lo.loc[w > 0, col].notna().all()
            row['loso_' + col] = np.average(lo.loc[w > 0, col], weights=w[w > 0])
        summary.append(row)
    return pd.DataFrame(summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rerun', action='store_true', help='Read a complete fresh training run')
    fresh = parser.parse_args().rerun
    runs = replay(fresh)
    summary = summarize(runs)
    for name, table in [('runs', runs), ('summary', summary)]:
        if fresh:
            table.to_csv(ROOT / 'rerun' / (name + '.csv'), index=False)
        else:
            pd.testing.assert_frame_equal(table, pd.read_csv(ROOT / (name + '.csv')), check_dtype=False, atol=1e-12, rtol=1e-12)
    print(summary.round(5).to_string(index=False))
