"""Compare unique graphs; identical edge sets reuse same-device runs rather than retraining."""
from walk_length import graph,root,out,base,make,splits,seeds,torch,np,pd,tr,walk_sequence
from compact_report import replay,signed_rank
from gpu_compact_report import verify,params
from causal_core import build_walk_adjacency
import json,sys


def check(split):
    with np.load(graph/split/'graph.npz') as g,np.load(graph/split/'cw.npz') as c:
        a=g['adj'];cut=g['cut'];lab=c['labels'];ref=c['cw']
    tab={i:np.flatnonzero(row) for i,row in enumerate(a)}
    paths=np.array([walk_sequence(i,tab,lab,np.ones(len(a)),4.,3.,16,smoothing=2.,weight_mode='community_frequency',selection='greedy') for i in tab])
    edges={};last=None;mapping={}
    for length in [2,3,4,5,6,7,16]:
        w=build_walk_adjacency(paths[:,:length],a);b=a.copy();idx={}
        for t,i,j in zip(tr.mod.TYPES,cut,cut[1:]):
            b[i:j,i:j]=w[i:j,i:j];idx[t]=torch.from_numpy(np.array(np.nonzero(b[i:j,i:j]))).long()
        if length==5:np.testing.assert_array_equal(b,ref)
        if not np.array_equal(b,last):
            assert length<=7
            key=f'L{length}';edges[key]=idx;last=b
            with np.load(out/split/(key+'.npz')) as saved:
                for t in idx:np.testing.assert_array_equal(saved[t],idx[t].numpy())
        mapping[length]=key
    return edges,mapping

if __name__=='__main__':
    structure=pd.read_csv(out/'structure.csv');records=[];n=0
    for split in splits:
        edges,mapping=check(split)
        if '--graphs' in sys.argv:continue
        sizes=pd.DataFrame({'parameters':265963},index=[k for k in edges if k!='L5'])
        for seed in seeds:
            baseline=verify(split,seed,params.loc[[base]])[0]
            init=json.loads((root/'gpu_compact'/split/f'{base}_{seed}'/'run.json').read_text())['init']
            results={'L5':baseline}
            for row in replay(seed,split,sizes,gpu_dir=out,make=make,reference_edges=edges):
                name=row['model'];results[name]=row;n+=1
                assert json.loads((out/split/f'{name}_{seed}'/'run.json').read_text())['init']==init
            for length in range(2,8):
                key=mapping[length];item=results[key].copy();item.pop('model')
                records.append(dict(length=length,graph_length=int(key[1:]),**item))
    if '--graphs' in sys.argv:print('11 splits: direct walks verified through length 16');sys.exit()
    runs=pd.DataFrame(records);assert n==135 and len(runs)==198
    runs.to_csv(out/'runs.csv',index=False)
    folds=runs.drop(columns=['seed','graph_length']).groupby(['split','length']).mean().reset_index()
    folds.to_csv(out/'split_means.csv',index=False)
    tables=[];pairs=[]
    for group,sel in [('primary','split=="primary"'),('cv','split!="primary"')]:
        s=structure.query(sel).query('length<=7').groupby('length').mean(numeric_only=True).drop(columns='graph_length')
        samples=runs.query(sel).drop(columns=['split','graph_length']).set_index(['seed','length']) if group=='primary' else folds.query(sel).set_index(['split','length'])
        by=samples.groupby('length');table=s.join(by.mean()).join(by.std().add_suffix('_sd'));table.insert(0,'group',group);tables.append(table)
        print(table.iloc[:,:16].round(5).to_string())
        if group=='cv':
            for metric in samples.columns:
                v=samples[metric].unstack('length')
                for l in [2,3,4,6,7]:
                    diff=(v[l]-v[5]).round(12)
                    pairs.append(dict(length=l,metric=metric,delta=diff.mean(),higher=(diff>0).sum(),lower=(diff<0).sum(),ties=(diff==0).sum(),p=signed_rank(diff)))
    pd.concat(tables).to_csv(out/'summary.csv');pd.DataFrame(pairs).to_csv(out/'paired.csv',index=False)
