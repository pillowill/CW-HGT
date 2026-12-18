"""Time graph preparation, excluding file I/O. Replay the stored controls exactly."""
import os,sys,csv
from pathlib import Path
from time import perf_counter as clock
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
root=Path(__file__).resolve().parent;project=root.parent;graph=project/'graph';code=project/'code'
import numpy as np,torch
from scipy.sparse import csr_matrix,coo_matrix
from scipy.optimize import linprog
sys.path.insert(0,str(code))
import windows_sknetwork_compat as compat
compat.install()
from sknetwork.clustering import Louvain
from causal_core import encode_labels,walk_sequence,build_walk_adjacency
from knn_graphs import build_knn_edges
torch.set_num_threads(1)

def prepare(f):
    split=f'cv/{f:02}'
    with np.load(graph/split/'graph.npz') as g,np.load(root/split/'arms.npz') as h,np.load(graph/split/'cw.npz') as c:
        ref=g['adj'];cut=g['cut'];x=[torch.tensor(g[k]) for k in ('lnc','mi','stress')];controls=dict(h);cw=c['cw'];labels=c['labels']
    blocks=[(i,j,np.nonzero(ref[cut[i]:cut[i+1],cut[j]:cut[j+1]])) for i,j in [(0,1),(0,2),(1,2)]]
    start=clock();a=np.zeros_like(ref)
    for off,feat in zip(cut,x):
        u,v=build_knn_edges(feat,15,False);a[off+u.numpy(),off+v.numpy()]=1
    for i,j,(u,v) in blocks:a[cut[i]+u,cut[j]+v]=a[cut[j]+v,cut[i]+u]=1
    knn=clock()-start;np.testing.assert_array_equal(a,ref)
    start=clock();lab=encode_labels(Louvain().fit(csr_matrix(a.astype(float))).labels_);mid=clock();tab={i:np.flatnonzero(row) for i,row in enumerate(a)}
    paths=[walk_sequence(i,tab,lab,np.ones(len(a)),4.,3,5,smoothing=2.,weight_mode='community_frequency',selection='greedy') for i in tab];w=build_walk_adjacency(paths,a);b=a.copy()
    for i,j in zip(cut,cut[1:]):b[i:j,i:j]=w[i:j,i:j]
    end=clock();np.testing.assert_array_equal(lab,labels);np.testing.assert_array_equal(b,cw)
    r=dict(fold=f,graph_s=knn,louvain_s=mid-start,walk_s=end-mid,CW=end-start)
    for arm in ('Random0','Cosine','Degree0'):
        t=clock();built=[]
        for j,(i,b) in enumerate(zip(cut,cut[1:])):
            e=np.array(np.nonzero(a[i:b,i:b]));n=b-i;idx=np.flatnonzero(cw[i:b,i:b][tuple(e)]);m=len(idx);rng=np.random.default_rng(70000+100*f+10*j)
            if arm=='Random0':sel=rng.choice(e.shape[1],m,replace=False)
            if arm=='Cosine':
                # Match cv_train.controls exactly: GEMM changes the order of near-ties.
                y=torch.nn.functional.normalize(x[j].float(),dim=1);cos=(y[e[0]]*y[e[1]]).sum(1).numpy();sel=np.lexsort((np.random.default_rng(15000+j).random(len(cos)),-cos))[:m]
            if arm=='Degree0':
                rng.choice(e.shape[1],m,replace=False);target=np.concatenate([np.bincount(row[idx],minlength=n) for row in e]);ok=np.flatnonzero((target[e[0]]>0)&(target[n+e[1]]>0))
                A=coo_matrix((np.ones(len(ok)*2),(np.r_[e[0,ok],n+e[1,ok]],np.tile(np.arange(len(ok)),2))),shape=(2*n,len(ok)))
                sol=linprog(rng.random(len(ok)),A_eq=A,b_eq=target,bounds=(0,1),method='highs');assert sol.success;sel=ok[sol.x>.5]
            built.append(e[:,np.sort(sel)])
        r[arm]=clock()-t
        for j,u in enumerate(built):np.testing.assert_array_equal(u,controls[f'{arm}_{j}'])
    return r
if __name__=='__main__':
    prepare(1);rows=[prepare(f) for f in range(1,11)]
    with (root/'value/pre.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print({k:np.mean([r[k] for r in rows]) for k in rows[0]})
