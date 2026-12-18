"""Vary greedy CW node count, keeping all cross-type training edges."""
from gpu_compact import root,make as compact_model,run,torch,splits,seeds,ProcessPoolExecutor,redirect_stdout,io
from runner import graph,np,tr,sys
from causal_core import walk_sequence,community_frequency_weights,greedy_next
import pandas as pd

out=root/'walk_length'
base='d64L2_p1'

def prepare(split):
    with np.load(graph/split/'graph.npz') as g,np.load(graph/split/'cw.npz') as c:
        a=g['adj'];cut=g['cut'];lab=c['labels'];ref=c['cw']
    tab={i:np.flatnonzero(row) for i,row in enumerate(a)}
    weights={i:community_frequency_weights(ns,lab[ns],2.) for i,ns in tab.items()}
    types=np.repeat(np.arange(3),np.diff(cut));same=types[:,None]==types
    b=a.copy();b[same]=0;states=set();rows=[]
    paths=np.array([walk_sequence(i,tab,lab,np.ones(len(a)),4.,3.,5,smoothing=2.,weight_mode='community_frequency',selection='greedy') for i in tab])
    frontier={(None,i) for i in tab};length=1
    while frontier:
        states.update(frontier);length+=1
        nxt={(v,greedy_next(tab,4.,3.,weights[v],u)) for u,v in frontier}
        if length<=5:assert set(zip(paths[:,length-2],paths[:,length-1]))-states==nxt-states
        for i,j in nxt:
            if same[i,j]:b[i,j]=1
        if length==5:np.testing.assert_array_equal(b,ref)
        assert not np.any(b>a) and np.array_equal(b[~same],a[~same])
        i,j=np.nonzero(b*same);ll=b[:157,:157];x=b.astype('int32');reach=(x[:157]@x[:,:157]>0)|ll.astype(bool);np.fill_diagonal(reach,False)
        rows.append(dict(split=split,length=length,edges=len(i),cross_pct=100*np.mean(lab[i]!=lab[j]),LL=ll.sum(),receivers=ll.any(0).sum(),reach2=reach.sum(0).mean()))
        if length==2 or rows[-1]['edges']!=rows[-2]['edges']:
            folder=out/split;folder.mkdir(exist_ok=True,parents=True)
            np.savez_compressed(folder/f'L{length}.npz',**{t:np.array(np.nonzero(b[i:j,i:j])) for t,i,j in zip(tr.mod.TYPES,cut,cut[1:])})
        frontier=nxt-states
    return rows


def make(name,seed,split):
    parts=compact_model(base,seed,split);data=parts[1]
    with np.load(out/split/(name+'.npz')) as g:
        for t in tr.mod.TYPES:data[t,t[0]+'_'+t[0],t].edge_index=torch.from_numpy(g[t]).long()
    return parts


def train(job):
    with redirect_stdout(io.StringIO()):run(job,make,output_root=out,device='cuda')
    print(*job,flush=True)

if __name__=='__main__':
    df=pd.DataFrame(row for split in splits for row in prepare(split))
    df['graph_length']=df.groupby('split').edges.transform(lambda x:df.loc[x.index,'length'].where(x.diff()!=0).ffill()).astype(int)
    df.to_csv(out/'structure.csv',index=False)
    print(df.pivot(index='length',columns='split',values='edges').ffill().astype(int).to_string())
    jobs=[(f'L{r.length}',seed,r.split) for r in df.itertuples()
          if r.length==r.graph_length and r.length!=5 for seed in seeds]
    assert len(jobs)==135
    with ProcessPoolExecutor(max_workers=3) as pool:list(pool.map(train,jobs))
