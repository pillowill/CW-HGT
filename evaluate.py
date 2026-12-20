"""Replay held-out scores for Tables II-IV without fitting any models."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'
METHODS = ('StressDegree Similarity MHRWR MFGNN GCLMTP-RF CSGLMD Full CrossOnly '
           'RW N2V Degree Random Cosine CW noLL noLM noMM noSS noMS Conditional Uniform').split()


def ranking(pos, neg):
    # Ties earn half a win. AP groups equal scores at the same threshold.
    neg = np.sort(neg)
    left = neg.searchsorted(pos)
    right = neg.searchsorted(pos, side='right')
    hits = len(pos) - np.sort(pos).searchsorted(pos)
    return ((left + right) / (2 * len(neg))).mean(), (hits / (hits + len(neg) - left)).mean()


def evaluate(scores, split, raw=None):
    v, vn, e, en = [scores[tuple(split[k].T)] for k in ('V','VN','E','EN')]
    ts = np.unique(np.r_[v,vn])
    tp = (v[:,None] >= ts).sum(axis=0)
    fp = (vn[:,None] >= ts).sum(axis=0)
    threshold = ts[np.argmax(2 * tp / (len(v) + tp + fp))]
    tp = (e >= threshold).sum()
    f1 = 2 * tp / (len(e) + tp + (en >= threshold).sum())
    raw = scores if raw is None else raw
    count, total = 0, 0.
    for stress in np.unique(split['E'][:,1]):
        pos, neg = [raw[tuple(x[x[:,1] == stress].T)] for x in (split['E'],split['pool'])]
        if len(neg):
            total += len(pos) * ranking(pos,neg)[0]
            count += len(pos)
    return (*ranking(e,en), f1, total / count)


def pairs(x):
    return set(map(tuple,x))


def replay(root=ROOT):
    truth = pairs(np.argwhere(np.load(root/'graph/relations.npz')['LS_all']))
    assert len(truth) == 226
    seen = set()
    runs = pd.read_csv(root/'results/runs.csv')
    rows = []
    for i in range(1,11):
        key = f'cv/{i:02}'
        base = root/'graph'/key
        with np.load(base/'split.npz') as z:
            z = dict(z)
        T, V, E = (pairs(z[k]) for k in 'TVE')
        assert T | V | E == truth and len(T)+len(V)+len(E) == 226 and not seen & E
        seen.update(E)
        assert V == pairs(np.load(root/f'graph/cv/{i%10+1:02}/split.npz')['E'])
        all_pairs = np.vstack([z[k] for k in ('T','V','E','A0','A2','VN','EN')])
        assert len(pairs(all_pairs)) == len(all_pairs)
        assert np.array_equal(z['A2'][:,0],z['T'][:,0])
        pool = {(x,s) for x,_ in truth for s in range(46)} - pairs(all_pairs) | pairs(z['EN'])
        assert pool == pairs(z['pool'])
        g = np.load(base/'graph.npz')
        for adj in (g['adj'],np.load(base/'cw.npz')['cw']):
            assert pairs(np.argwhere(adj[:157,564:])) == T == pairs(np.argwhere(adj[564:,:157].T))
        X = g['lnc'].astype(float)
        X /= np.linalg.norm(X,axis=1,keepdims=True)
        W = (X @ X.T) * g['adj'][:157,:157]
        den = W.sum(1,keepdims=True)
        den[den==0] = 1
        with np.load(root/f'results/scores/{i:02}.npz') as archive:
            scores = dict(archive)
        scores['Similarity_0'] = W @ g['adj'][:157,564:] / den
        scores['StressDegree_0'] = np.broadcast_to(np.bincount(z['T'][:,1],minlength=46),(157,46))
        selected = runs[(runs.split==key) & runs.method.isin(METHODS)]
        expected_runs = set()
        for method in METHODS:
            arms = [method+str(j) for j in range(3)] if method in ('Degree','Random') else [method]
            seeds = [0] if method in ('StressDegree','Similarity','MHRWR') else [3047,3048,3049]
            expected_runs.update((method, arm, seed) for arm in arms for seed in seeds)
        assert len(selected) == len(expected_runs)
        assert set(zip(selected.method, selected.arm, selected.seed)) == expected_runs
        for run in selected.itertuples():
            k = f'{run.arm}_{run.seed}'
            metrics = evaluate(scores[k],z,scores.get('raw_'+k))
            np.testing.assert_allclose(metrics,[run.auc,run.ap,run.f1,run.fixed],rtol=0,atol=1e-10,err_msg=key+'/'+k)
            rows.append([run.method,i,*metrics])
    assert seen == truth
    df = pd.DataFrame(rows,columns=['method','fold','auc','ap','f1','fixed'])
    folds = df.groupby(['method','fold']).mean()
    assert len(folds)==10*len(METHODS)
    summary = folds.groupby('method').agg(['mean','std'])
    summary.columns = ['_'.join(col) for col in summary.columns]
    expected = pd.read_csv(root/'results/summary.csv',index_col='method')
    np.testing.assert_allclose(summary,expected.loc[summary.index,summary.columns],atol=1e-10,rtol=0)
    return summary.loc[METHODS]


if __name__ == '__main__':
    print(replay().round(4).to_string())
