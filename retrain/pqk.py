"""One-factor CW graph sensitivity, using the compact GPU reference."""
from gpu_compact import root,make as compact,run,seeds,splits,torch,ProcessPoolExecutor,redirect_stdout,io
from runner import graph,np,tr,sys
from causal_core import community_frequency_weights,transition_scores,encode_labels,build_walk_adjacency
from knn_graphs import build_knn_edges
from scipy.sparse import csr_matrix
import hashlib,json,pandas as pd

out=root/'pqk_results'
base='d64L2_p1'
configs={'default':(4,3,15),**{f'p{i}':(i,3,15) for i in [1,2,8]},**{f'q{i}':(4,i,15) for i in [1,2,4,6]},**{f'k{i}':(4,3,i) for i in [5,10,20,30]}}

def prepare():
    code=root.parent/'code'
    sys.path.insert(0,str(code))
    import windows_sknetwork_compat as compat
    compat.install()
    from sknetwork.clustering import Louvain
    rows=[]
    for split in splits:
        folder=out/split;folder.mkdir(parents=True,exist_ok=True)
        with np.load(graph/split/'graph.npz') as g,np.load(graph/split/'cw.npz') as w,np.load(graph/split/'split.npz') as z:
            ref=w['cw'];original=g['adj'];cut=g['cut'];lab0=w['labels'];T=z['T'];E=z['E'];features=[torch.tensor(g[t]) for t in tr.mod.TYPES]
        types=np.repeat(np.arange(3),np.diff(cut));same=types[:,None]==types;seen={};last=None
        for name,(p,q,k) in configs.items():
            if k!=last:
                a=original.copy()
                for v,i,j in zip(features,cut,cut[1:]):
                    u,d=build_knn_edges(v,k,False);block=a[i:j,i:j];block.fill(0);block[u.numpy(),d.numpy()]=1
                    assert (block.sum(1)==k).all() and not block.trace()
                labels=encode_labels(Louvain().fit(csr_matrix(a.astype(float))).labels_)
                if k==15:
                    np.testing.assert_array_equal(a,original);np.testing.assert_array_equal(labels,lab0)
                tab={i:np.flatnonzero(r) for i,r in enumerate(a)}
                weights={v:community_frequency_weights(ns,labels[ns],2.) for v,ns in tab.items()}
                last=k
            paths=[];returns=ties=0
            for start in tab:
                path=[start]
                for step in range(4):
                    v=path[-1];prev=path[-2] if step else None
                    ns,s=transition_scores(tab,p,q,weights[v],prev);target=ns[int(np.argmax(s))]
                    ties+=int((s==s.max()).sum()>1);returns+=int(target==prev);path.append(target)
                paths.append(path)
            b=a.copy();b[same]=build_walk_adjacency(paths,a)[same]
            if name=='default':np.testing.assert_array_equal(b,ref)
            assert np.array_equal(b[~same],original[~same]) and not (b>a).any()
            np.testing.assert_array_equal(np.argwhere(b[:157,564:]),T)
            assert np.array_equal(b[:157,564:],b[564:,:157].T)
            key=seen.setdefault(hashlib.sha256(b.tobytes()).hexdigest(),name)
            f=folder/(name+'.npz')
            if f.exists():
                with np.load(f) as prev:np.testing.assert_array_equal(prev['cw'],b)
            np.savez_compressed(f,adj=a,cw=b,labels=labels,paths=paths)
            i,j=np.nonzero(b*same);ll=b[:157,:157];x=b.astype('int32');reach=(x[:157]@x[:,:157]>0)|ll.astype(bool);np.fill_diagonal(reach,False)
            rows.append(dict(split=split,config=name,source=key,p=p,q=q,k=k,communities=len(set(labels)),edges=len(i),retained_pct=100*len(i)/(610*k),cross_pct=100*np.mean(labels[i]!=labels[j]),cross_ref_pct=100*np.mean(lab0[i]!=lab0[j]),jaccard=((ref&b)*same).sum()/((ref|b)*same).sum(),LL=int(ll.sum()),receivers=ll.any(0).sum(),reach2=reach.sum(0).mean(),ties_pct=100*ties/2440,returns_pct=100*returns/1830))
    df=pd.DataFrame(rows);df.to_csv(out/'structure.csv',index=False)
    print(df.query('split!="primary"').groupby('config').mean(numeric_only=True).round(4).to_string())
    return df

def make(name,seed,split):
    parts=compact(base,seed,split);data=parts[1]
    with np.load(out/split/(name+'.npz')) as g:b=g['cw']
    for t,i,j in zip(tr.mod.TYPES,[0,157,564],[157,564,610]):
        data[t,t[0]+'_'+t[0],t].edge_index=torch.from_numpy(np.array(np.nonzero(b[i:j,i:j]))).long()
    return parts

def train(job):
    with redirect_stdout(io.StringIO()):run(job,make,output_root=out,device='cuda')
    print(*job,flush=True)

if __name__=='__main__':
    df=prepare()
    if '--train' in sys.argv:
        jobs=[(r.config,seed,r.split) for r in df.itertuples() if r.config==r.source and r.config!='default' for seed in seeds]
        print('GPU fits',len(jobs))
        with ProcessPoolExecutor(max_workers=3) as pool:list(pool.map(train,jobs))
