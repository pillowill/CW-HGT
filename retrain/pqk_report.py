"""Rebuild paths with the reference implementation and replay CUDA checkpoints."""
from pqk import graph,root,out,base,make,splits,seeds,torch,np,pd,tr,configs,json,sys
from compact_report import replay,signed_rank
from gpu_compact_report import verify,params
from causal_core import walk_sequence,build_walk_adjacency


def check(split,records):
    with np.load(graph/split/'graph.npz') as g:orig=g['adj'];cut=g['cut']
    edges={};seen={}
    for row in records.itertuples():
        p,q,k=configs[row.config];assert (p,q,k)==(row.p,row.q,row.k)
        with np.load(out/split/(row.config+'.npz')) as z:
            a=z['adj'];labels=z['labels'];b=z['cw'];paths=z['paths']
        tab={i:np.flatnonzero(r) for i,r in enumerate(a)}
        xx=np.array([walk_sequence(i,tab,labels,np.ones(610),p,q,5,smoothing=2.,weight_mode='community_frequency',selection='greedy') for i in tab])
        np.testing.assert_array_equal(xx,paths)
        w=build_walk_adjacency(xx,a);expected=orig.copy();idx={}
        for t,i,j in zip(tr.mod.TYPES,cut,cut[1:]):
            block=a[i:j,i:j];assert (block.sum(1)==k).all() and not block.trace()
            expected[i:j,i:j]=w[i:j,i:j];idx[t]=torch.from_numpy(np.array(np.nonzero(w[i:j,i:j]))).long()
        np.testing.assert_array_equal(b,expected)
        assert sum(x.shape[1] for x in idx.values())==row.edges
        if row.source==row.config:seen[row.source]=b;edges[row.source]=idx
        else:np.testing.assert_array_equal(b,seen[row.source])
    return edges

if __name__=='__main__':
    structure=pd.read_csv(out/'structure.csv');rows=[];count=0
    for split in splits:
        part=structure[structure.split==split];assert list(part.config)==list(configs)
        edges=check(split,part)
        if '--graphs' in sys.argv:continue
        sizes=pd.DataFrame({'parameters':265963},index=[k for k in edges if k!='default'])
        for seed in seeds:
            baseline=verify(split,seed,params.loc[[base]])[0]
            init=json.loads((root/'gpu_compact'/split/f'{base}_{seed}'/'run.json').read_text())['init']
            results={'default':baseline}
            for row in replay(seed,split,sizes,gpu_dir=out,make=make,reference_edges=edges):
                name=row['model'];results[name]=row;count+=1
                assert json.loads((out/split/f'{name}_{seed}'/'run.json').read_text())['init']==init
            for r in part.itertuples():
                item=results[r.source].copy();item.pop('model');rows.append(dict(config=r.config,source=r.source,**item))
        print('checked',split,count,flush=True)
    if '--graphs' in sys.argv:print('132 graphs verified');sys.exit()
    runs=pd.DataFrame(rows);assert count==len(list(out.rglob('run.json'))) and len(runs)==396 and not runs.duplicated(['config','split','seed']).any()
    runs.to_csv(out/'runs.csv',index=False)
    folds=runs.drop(columns=['seed','source']).groupby(['split','config']).mean().reset_index()
    folds.to_csv(out/'split_means.csv',index=False)
    tables=[];pairs=[]
    for group,sel in [('primary','split=="primary"'),('cv','split!="primary"')]:
        s=structure.query(sel).groupby('config').mean(numeric_only=True)
        samples=runs.query(sel).drop(columns=['split','source']).set_index(['seed','config']) if group=='primary' else folds.query(sel).set_index(['split','config'])
        by=samples.groupby('config');table=s.join(by.mean()).join(by.std().add_suffix('_sd')).loc[list(configs)];table.insert(0,'group',group);tables.append(table)
        print(group,table[['edges','cross_pct','cross_ref_pct','jaccard','validation_loss','auc','ap','fixed','fixed_ap','species','degree']].round(5).to_string())
        if group=='cv':
            for metric in samples.columns:
                v=samples[metric].unstack('config')
                for name in list(configs)[1:]:
                    diff=(v[name]-v['default']).round(12)
                    pairs.append(dict(config=name,metric=metric,delta=diff.mean(),higher=(diff>0).sum(),lower=(diff<0).sum(),ties=(diff==0).sum(),p=signed_rank(diff)))
    pd.concat(tables).to_csv(out/'summary.csv');pd.DataFrame(pairs).to_csv(out/'paired.csv',index=False)
