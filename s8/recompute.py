"""Recompute Table S23 from archived CW logits and compare every published CSV."""
from pathlib import Path
from itertools import combinations
import argparse
from io import StringIO
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

out = Path(__file__).resolve().parent
root = out.parent
graph = root / 'graph'
inputs = out / 'inputs'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, help='Save the recomputed CSVs in a new directory')
destination = parser.parse_args().output
with np.load(inputs/'scores.npz') as archive:
    matrices = dict(archive)
index = pd.read_csv(graph/'index.csv')
lnc = index.query('type == "lnc"').reset_index(drop=True)
stress = index.query('type == "stress"').name.to_numpy()
known = np.load(graph/'relations.npz')['LS_all']
assert known.shape == (157,46) and known.sum() == 226
source = pd.read_csv(root/'pnc_input/source_map.csv')
seeds = [3047,3048,3049]
rows, metrics = [], []
for split in ['multi'] + [f'loso/{i:02}' for i in range(1,9)]:
    folder = graph/split
    z = np.load(folder/'split.npz')
    T,V,E,N = (z[k] for k in ['T','V','E','EN'])
    assert len(T)+len(V)+len(E) == known.sum()
    assert set(map(tuple,np.vstack([T,V,E]))) == set(map(tuple,np.argwhere(known)))
    for file,key in [('graph.npz','adj'),('cw.npz','cw')]:
        a = np.load(folder/file)[key]
        np.testing.assert_array_equal(np.argwhere(a[:157,564:]),T)
        np.testing.assert_array_equal(a[:157,564:],a[564:,:157].T)
    pairs = set(map(tuple,E))
    pool = set(map(tuple,z['pool']))
    species = sorted(set(lnc.species)) if split=='multi' else [lnc.species[E[0,0]]]
    if split=='multi':
        assert [len(T),len(V),len(E),len(N)] == [130,14,82,82]
    else:
        assert set(lnc.species[E[:,0]]) == set(species)
        assert species[0] not in set(lnc.species[np.vstack([T,V])[:,0]])
    scores = []
    for seed in seeds:
        x = matrices[f"{split.replace('/', '_')}_CW_{seed}"]
        assert x.shape == known.shape and np.isfinite(x).all()
        scores.append(x)
        y = np.r_[np.ones(len(E)),np.zeros(len(N))]
        logits = x[tuple(np.vstack([E,N]).T)]
        auc, ap = roc_auc_score(y,logits), average_precision_score(y,logits)
        metrics.append(dict(split=split,seed=seed,auc=auc,ap=ap))
    mean = np.mean(scores,axis=0)
    for sp in species:
        nodes = np.flatnonzero(known.any(1) & (lnc.species==sp))
        for j in sorted(set(E[:,1])):
            hits = sum((i,j) in pairs for i in nodes)
            if split!='multi' and hits in (0,len(nodes)):
                continue
            assert len(set(mean[nodes,j]))==len(nodes)
            for rank,i in enumerate(sorted(nodes,key=lambda i:-mean[i,j]),1):
                assert (i,j) in pairs or (i,j) in pool
                src = source[(source.ID==lnc.key[i]) & (source['胁迫']==stress[j])]
                assert bool(len(src)) == bool(known[i,j])
                rows.append([split,sp,stress[j],rank,lnc.name[i],i,mean[i,j],int((i,j) in pairs),len(nodes),
                             ';'.join(src['总表行'].astype(str)), ';'.join(src['文献'].astype(str))])

r = pd.DataFrame(rows,columns=['split', 'species', 'stress', 'rank', 'lncRNA', 'local_id', 'mean_logit', 'held_out_curated_pair', 'eligible', 'source_rows', 'source_PMIDs'])
top = r[r['rank']<=10]
assert (len(r),len(top))==(1947,362)
m = pd.DataFrame(metrics)
ref = pd.read_csv(root/'results/holdouts.csv').query('arm=="CW"')
check = m.merge(ref,on=['split','seed'],validate='1:1')
assert len(check)==27
np.testing.assert_allclose(check[['auc_x','ap_x']],check[['auc_y','ap_y']],atol=1e-12,rtol=0)
joint = m.query('split=="multi"').drop(columns='split')
summary, overlap, lists = [], [], []
for (split,sp),g in r.groupby(['split','species'],sort=False):
    n = int(g.eligible.iloc[0])
    item = dict(species=sp,eligible=n,listed=min(n,10))
    orders = {}
    for t,sub in g.groupby('stress'):
        orders[t] = sub.local_id.head(10).tolist()
        p = sub.held_out_curated_pair
        item[t+'_total'],item[t+'_hits'] = p.sum(),p.head(10).sum()
        lists.append([split,sp,t,n,min(n,10),p.sum(),p.head(10).sum(),sub.lncRNA.iloc[0]])
    def compare(orders):
        prefix = next((i for i,k in enumerate(zip(*orders)) if len(set(k))>1),len(orders[0]))
        return prefix,len(set.intersection(*map(set,orders)))
    if split=='multi':
        item['prefix'],item['intersection'] = compare(list(orders.values()))
        summary.append(item)
    for a,b in combinations(orders,2):
        overlap.append([split,sp,a,b,*compare([orders[a],orders[b]])])
assert len(lists)==49

# The evidence fields come from archived CSV extracts. Only ranks and membership are recomputed.
arch = pd.read_csv(inputs/'loci.csv',float_precision='round_trip')
arch = arch.merge(r.query('split=="multi" and species=="Arabidopsis thaliana"')[['stress','lncRNA','rank','held_out_curated_pair']],
                  left_on=['stress','locus'],right_on=['stress','lncRNA'],validate='1:1').drop(columns='lncRNA')
assert len(arch)==45
arch['in_top10']=arch['rank']<=10
arch = arch.sort_values(['stress','rank'])
keys = ['species','stress','lncRNA','split']
cases = pd.read_csv(inputs/'cases.csv')[keys+['evidence']].merge(r,on=keys,validate='1:1')
assert len(cases)==11 and (cases.held_out_curated_pair==(cases.evidence=='curated')).all()
direct = cases[cases.evidence=='direct locus expression']
assert set(zip(direct.stress,direct.lncRNA))==set(map(tuple,arch.loc[arch.table_status=='direct locus response',['stress','locus']].values))
cases['in_top10']=cases['rank']<=10
tables = {'all_ranks':r,'top10':top,'joint_metrics':joint,'metrics':m,'S8A':pd.DataFrame(summary),
                   'S8B':cases,'locus_evidence':arch,'overlap':pd.DataFrame(overlap,columns=['split','species','a','b','prefix','intersection']),
                   'lists':pd.DataFrame(lists,columns=['split','species','stress','eligible','listed','total','hits','first'])}
for name, frame in tables.items():
    actual = pd.read_csv(StringIO(frame.to_csv(index=False)),float_precision='round_trip')
    expected = pd.read_csv(out/(name+'.csv'),float_precision='round_trip')
    pd.testing.assert_frame_equal(actual,expected,rtol=0,atol=1e-12)
if destination:
    destination.mkdir(parents=True,exist_ok=False)
    for name, frame in tables.items():
        frame.to_csv(destination/(name+'.csv'),index=False)
print('Verified 27 runs and all nine case-study files')
print(pd.DataFrame(tables['lists']).groupby('split')[['eligible','listed','total','hits']].sum())
print(joint[['auc','ap']].agg(['mean','std']))
print(arch[arch.in_top10][['stress','locus','rank','table_status']])
