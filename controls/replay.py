"""Recompute encoder and route tables from archived or fresh runs."""
import argparse, sys
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from scipy.sparse import csr_matrix
sys.path.insert(0, str(Path.cwd()))
from evaluate import evaluate
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('output', type=Path)
parser.add_argument('--fits', type=Path, help='fresh fits for all four arms')
parser.add_argument('--messages', type=Path, help='fresh HGT extraction')
args = parser.parse_args()
if bool(args.fits) != bool(args.messages):
    parser.error('Supply both fresh inputs or neither')
outdir = args.output
outdir.mkdir(parents=True, exist_ok=False)
archive = Path(__file__).resolve().parent

def signed_rank(diff):
    x = np.asarray(diff)
    x = x[x != 0]
    if not len(x):
        return 1.0
    ranks = rankdata(abs(x), method='average')
    obs = abs(np.sign(x) @ ranks)
    null = np.array(list(product([-1, 1], repeat=len(x)))) @ ranks
    return float(np.mean(abs(null) >= obs))
metrics = ['auc', 'ap', 'f1', 'fixed']
rows = []
with np.load(archive / 'gcn.npz') as grids:
    for i in range(1, 11):
        split = f'cv/{i:02}'
        with np.load(f'graph/{split}/split.npz') as data, np.load(f'results/scores/{i:02}.npz') as hgt:
            z = dict(data)
            for arm, seed in product(['GCN', 'CW-GCN', 'Full', 'CW'], range(3047, 3050)):
                key = f'{arm}_{seed}'
                if args.fits:
                    x = np.load(args.fits / split / key / 'scores.npy')
                elif arm.endswith('GCN'):
                    x = grids[f'{i:02}_{key}']
                else:
                    x = hgt[key]
                assert x.shape == (157, 46) and np.isfinite(x).all()
                rows.append([split, arm, seed, *evaluate(x, z)])
runs = pd.DataFrame(rows, columns=['split', 'method', 'seed', *metrics])
runs.to_csv(outdir / 'runs.csv', index=False)
fold = runs.groupby(['method', 'split'])[metrics].mean()
fold.to_csv(outdir / 'folds.csv')
sm = fold.groupby('method').agg(['mean', 'std'])
print(sm.round(5).to_string())
sm.to_csv(outdir / 'summary.csv')
out = []
for label, delta in [('CW-GCN - GCN', fold.loc['CW-GCN'] - fold.loc['GCN']), ('CW - Full', fold.loc['CW'] - fold.loc['Full']), ('Full - GCN', fold.loc['Full'] - fold.loc['GCN']), ('CW - CW-GCN', fold.loc['CW'] - fold.loc['CW-GCN']), ('interaction', fold.loc['CW'] - fold.loc['Full'] - fold.loc['CW-GCN'] + fold.loc['GCN'])]:
    for k, x in delta.items():
        out.append([label, k, x.mean(), (x > 1e-10).sum(), signed_rank(x.round(12))])
paired = pd.DataFrame(out, columns=['contrast', 'metric', 'diff', 'wins', 'p'])
paired.to_csv(outdir / 'paired.csv', index=False)

def read(name, keys):
    data = pd.read_csv((args.messages or archive) / (name + '.csv'))
    fields = {'model': ['CW', 'Full'], 'fold': range(1, 11), 'seed': range(3047, 3050), **keys}
    expected = pd.MultiIndex.from_product(fields.values(), names=list(fields))
    actual = data.set_index(list(fields)).index
    assert actual.is_unique and actual.sort_values().equals(expected.sort_values())
    assert not data.isna().any().any()
    return data

def codes(n):
    return [''.join(x) for x in product('LMS', repeat=n)]
r = read('rel', {'layer': range(1, 6), 'relation': codes(2)})
p = read('path', {'start': range(1, 5), 'path': codes(3)})
assert (p.end == p.start + 1).all()
au = read('audit', {})
assert au.max_error.max() < 5e-05
print('Maximum replay error:', au.max_error.max())
runs['fold'] = runs.split.str[-2:].astype(int)
test = au.merge(runs, left_on=['model', 'fold', 'seed'], right_on=['method', 'fold', 'seed'], validate='one_to_one')
assert len(test) == 60
print('auc replay error', abs(test.auc_x - test.auc_y).max())
assert np.allclose(test.auc_x, test.auc_y, atol=1e-06)
assert np.allclose(r.att_norm, r.receivers / r.edges, atol=2e-06)
assert (p.peak <= p.mass + 1e-06).all()
assert (p[p.path.str.endswith('M') & (p.end == 5)].logit_change < 1e-05).all()
for (model, f), g in p.groupby(['model', 'fold']):
    a = np.load(f'graph/cv/{f:02}/' + ('cw.npz' if model == 'CW' else 'graph.npz'))['cw' if model == 'CW' else 'adj']
    cut = [0, 157, 564, 610]
    s = {k: slice(i, j) for k, i, j in zip('LMS', cut, cut[1:])}
    for path, group in g.groupby('path'):
        x, y, z = path
        prod = csr_matrix(a[s[x], s[y]].astype('int32')) @ csr_matrix(a[s[y], s[z]].astype('int32'))
        assert (group.walks == prod.sum()).all() and (group.reached == (prod.getnnz(axis=0) > 0).sum()).all()
p['peak_gain'] = p.peak - p.peak_uniform
p['mass_gain'] = p.mass - p.uniform
p['coverage'] = p.reached / p.targets
for name, d, keys in [('relations', r, ['layer', 'relation']), ('routes', p, ['start', 'end', 'path'])]:
    idx = ['model', 'fold'] + keys
    assert d.groupby(idx).seed.nunique().eq(3).all()
    fold = d.drop(columns='seed').groupby(idx).mean().reset_index()
    fold.to_csv(outdir / (name + '_folds.csv'), index=False)
    sm = fold.drop(columns='fold').groupby(['model'] + keys).agg(['mean', 'std'])
    sm.columns = ['_'.join(x) for x in sm.columns]
    sm.reset_index().to_csv(outdir / (name + '.csv'), index=False)

    if name == 'relations':
        winners = fold.loc[fold.groupby(['model','fold','layer']).att_raw.idxmax()]
        winners.pivot(index=['model','fold'], columns='layer', values='relation').to_csv(outdir/'fold_maxima.csv')
    else:
        first = fold[fold.start == 1].copy()

first['rank'] = first.groupby(['model', 'fold']).logit_change.rank(ascending=False)
first['first'] = first['rank'] == 1
first['top3'] = first['rank'] <= 3
first.groupby(['model', 'path']).agg(
    walks=('walks', 'mean'), coverage=('coverage', 'mean'),
    logit_mean=('logit_change', 'mean'), logit_median=('logit_change', 'median'),
    logit_sd=('logit_change', 'std'), first_folds=('first', 'sum'),
    top3_folds=('top3', 'sum'), peak=('peak', 'mean'),
    uniform_peak=('peak_uniform', 'mean'), auc_drop=('auc_drop', 'mean'),
    q25=('logit_change', lambda x: x.quantile(0.25)),
    q75=('logit_change', lambda x: x.quantile(0.75)),
).to_csv(outdir / 'first_two.csv')

# Table S24: compare rankings after averaging initializations within folds.
from itertools import combinations
relations = pd.read_csv(outdir / 'relations_folds.csv')
rows = []
for (model, layer), g in relations.groupby(['model', 'layer']):
    for metric in ('att_raw', 'msg_signed', 'msg_norm'):
        mat = g.pivot(index='fold', columns='relation', values=metric)
        pairs = []
        for i, j in combinations(mat.index, 2):
            a, b = mat.loc[i], mat.loc[j]
            stats = [a.corr(b, method='spearman')]
            for k in (3, 5):
                x, y = set(a.nlargest(k).index), set(b.nlargest(k).index)
                stats.append(len(x & y) / len(x | y))
            pairs.append(stats)
        assert len(pairs) == 45
        rows.append([model, layer, metric, *np.mean(pairs, axis=0)])
pd.DataFrame(rows, columns=['model','layer','metric','spearman','J3','J5']).to_csv(outdir / 'relations_stability.csv', index=False)
