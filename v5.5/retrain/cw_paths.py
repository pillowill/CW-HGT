"""Independent directed sparse propagation check and no-similarity structural reference."""
from cw_access import arms,root,graph,load,np,pd,out,csr_matrix
from itertools import product

def backbone(a,cut):
    b=a.copy()
    for i,j in zip(cut,cut[1:]):b[i:j,i:j]=0
    return b

def hop(a):
    # Each column is one lncRNA source. Discard self only when reporting reach.
    H=csr_matrix(a.T,dtype=np.int32);x=np.eye(len(a),157,dtype=np.int32)
    for k in range(1,6):
        x=np.maximum(x,H@x>0);v=x[:157].copy();np.fill_diagonal(v,0);yield k,v

if __name__=='__main__':
    rows=[];ref=pd.read_csv(out/'graphs.csv').set_index(['fold','arm']);pred=pd.read_csv(out/'score.csv');original=pd.read_csv(root/'cv/runs.csv');both=pred.merge(original,on=['arm','seed','fold'],validate='one_to_one');assert len(both)==270
    for key in ['standard','fixed','residual']:np.testing.assert_allclose(both[key+'_x'],both[key+'_y'],atol=1e-12,rtol=0)
    for f in range(1,11):
        split=f'cv/{f:02}';g=load(graph/split/'graph.npz');w=load(graph/split/'cw.npz');z=load(graph/split/'split.npz');cont=load(root/split/'arms.npz');A=g['adj'];cut=g['cut'];lab=w['labels'][:157];different=lab[:,None]!=lab;T=A[:157,564:].astype(int);E=z['E'];core=backbone(A,cut);base={};full={}
        assert not T[tuple(E.T)].any() and np.array_equal(A[564:,:157],T.T)
        for arm in ['CrossOnly',*arms]:
            a=core.copy()
            if arm!='CrossOnly':
                for j,i in enumerate(cut[:-1]):
                    u,v=cont[f'{arm}_{j}'];a[u+i,v+i]=1
            for k,H in hop(a):
                if arm=='CrossOnly':base[k]=H
                if arm=='Full':full[k]=H
                assert (H>=base[k]).all()
                if arm!='CrossOnly':assert (H<=full[k]).all()
                added=H-base[k];same=(H@T)[tuple(E.T)]>0
                rows.append(dict(fold=f,arm=arm,method=arm.rstrip('012'),hops=k,other_L=H.sum()/157,cross_L=(H*different).sum()/157,increment=added.sum()/157,cross_increment=(added*different).sum()/157,test_hit=same.sum(),test_n=len(E)))
                if arm!='CrossOnly':
                    r=ref.loc[(f,arm)]
                    if k==1:assert r.two_hop==same.sum() and r.LL_receivers==H.any(1).sum()
                    if k==5:np.testing.assert_allclose([r.other_L_5,r.cross_L_5,r.hit5],[H.sum()/157,(H*different).sum()/157,same.sum()])
    t=pd.DataFrame(rows);t.to_csv(out/'hops.csv',index=False);m=t.drop(columns='arm').groupby(['method','fold','hops']).mean().groupby(['method','hops']).mean();m.to_csv(out/'hop_summary.csv');print(m.round(3));print('270 predictions and 90 directed graph checks OK')
