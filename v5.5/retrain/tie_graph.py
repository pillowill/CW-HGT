"""Within-type cosine breaks exact maxima only after preserving the original relation choice."""
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent;graph=root.parent/'graph';out=root/'tie'
def load(p):
    with np.load(p) as f:return dict(f)

def inputs(f):
    s=f'cv/{f:02}';g=load(graph/s/'graph.npz');w=load(graph/s/'cw.npz');cut=g['cut'];a=g['adj'];lab=w['labels'];cos=load(graph/'cosine.npz');sim=np.zeros(a.shape);typ=np.searchsorted(cut[1:],np.arange(len(a)),side='right')
    for i,b,t in zip(cut,cut[1:],['lnc','mi','stress']):
        X=g[t].astype(float);X/=np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1e-12);np.testing.assert_allclose(X@X.T,cos[t],atol=2e-6);sim[i:b,i:b]=cos[t]
    return a,lab,typ,sim,w['cw']

def generate(args,cosine=True,rep=0,cache=None):
    a,lab,typ,sim,ref=args;idx=np.arange(len(a));order=idx.copy();rng=np.random.default_rng(rep);cache={} if cache is None else cache
    if rep:
        for t in range(3):order[typ==t]=rng.permutation(idx[typ==t])
    same=typ[:,None]==typ;adj=a.copy();adj[same]=0;stats=dict(steps=0,tied=0,eligible=0,changed=0,remaining=0)
    for start in idx:
        prev=-1;u=start
        for step in range(4):
            if (prev,u) not in cache:
                v=np.flatnonzero(a[u]);_,ids,n=np.unique(lab[v],return_inverse=True,return_counts=True);p=(n.astype(float)+2)/(len(v)+2*len(n));scores=1/(len(v)*p[ids.ravel()]);
                if prev>=0:scores*=np.where(v==prev,.25,np.where(a[prev,v],1.,1/3))
                cache[prev,u]=v[scores==scores.max()]
            choices=cache[prev,u];first=choices[order[choices].argmin()];v=first;stats['steps']+=1;stats['tied']+=int(len(choices)>1)
            if cosine and typ[u]==typ[first] and len(choices)>1:
                pool=choices[typ[choices]==typ[u]];stats['eligible']+=int(len(pool)>1);best=pool[sim[u,pool]==sim[u,pool].max()];v=best[order[best].argmin()];stats['remaining']+=int(len(best)>1);stats['changed']+=int(v!=first)
            if typ[u]==typ[v]:adj[u,v]=1
            prev,u=u,v
    assert (adj<=a).all() and np.array_equal(adj[~same],a[~same]);return adj,stats

if __name__=='__main__':
    out.mkdir(exist_ok=True)
    for f in range(1,11):
        args=inputs(f);np.testing.assert_array_equal(generate(args,False)[0],args[-1]);adj,stats=generate(args);path=out/f'{f:02}.npy'
        if path.exists():np.testing.assert_array_equal(np.load(path),adj)
        else:np.save(path,adj)
        print(f,stats,int(adj.sum()))
