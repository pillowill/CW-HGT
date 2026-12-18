"""Directed access and held-out ranking diagnostics, no training or model dependencies."""
from cv_report import root,graph,np,pd,load,groups,metrics,signed_rank
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components,shortest_path
from scipy.stats import spearmanr
out=root/'value';out.mkdir(exist_ok=True)
arms=['Full','CW','Random0','Random1','Random2','Cosine','Degree0','Degree1','Degree2']

def forced_edges(support,selected):
    # Bipartite degree-preserving exchanges are directed alternating cycles.
    n=len(selected);u,v=np.nonzero(support);used=selected[u,v]>0
    frm=np.where(used,v+n,u);to=np.where(used,u,v+n)
    comp=connected_components(csr_matrix((np.ones(len(u)),(frm,to)),shape=(2*n,2*n)),connection='strong')[1]
    frozen=np.zeros_like(selected);frozen[u,v]=used&(comp[frm]!=comp[to]);return frozen

def reach(a,lab):
    # At most five directed edges: includes shorter paths due to residual connections.
    d=shortest_path(csr_matrix(a),directed=True,unweighted=True,indices=np.arange(157))[:,:157];np.fill_diagonal(d,np.inf)
    return d<=5

def agreement(X,Y,q):
    # Equal weight per positive. Pairwise ordering agreement with full-graph scores, ties half credit.
    same=n=0
    for p,b in q:
        dx=np.sign(X[p][:,None]-X[b]);dy=np.sign(Y[p][:,None]-Y[b]);same+=((1+dx*dy)/2).mean(1).sum();n+=len(p[0])
    return same/n

def analyze(f):
    split=f'cv/{f:02}';p=root/split;g=load(graph/split/'graph.npz');w=load(graph/split/'cw.npz');z=load(graph/split/'split.npz');C=load(p/'arms.npz');E=z['E'];A=g['adj'];cut=g['cut'];lab=w['labels'];cw=w['cw'];assert np.array_equal(np.argwhere(A[:157,564:]),z['T']);T=A[:157,564:].astype(int);q=list(groups(E,z['pool'],np.zeros(157)));fullx={s:np.load(p/f'Full_{s}/scores.npy') for s in range(3047,3050)}
    records=[];types=[];score=[];masks={};lt=lab[:157];diff=lt[:,None]!=lt;source=T.sum(1)>0
    for j,(i,b) in enumerate(zip(cut,cut[1:])):masks[j]=forced_edges(A[i:b,i:b],cw[i:b,i:b])
    for arm in arms:
        info=dict(fold=f,arm=arm,method=arm.rstrip('012'));a=A.copy();tot=cross=overlap=frozen=0
        for j,(i,b,t) in enumerate(zip(cut,cut[1:],'LMS')):
            u,v=C[f'{arm}_{j}'];h=a[i:b,i:b];h[:]=0;h[u,v]=1;ref=cw[i:b,i:b];assert h.sum()==len(u) and (h<=A[i:b,i:b]).all();assert arm=='Full' or len(u)==ref.sum()
            if arm.startswith('Degree'):
                for ax in (0,1):np.testing.assert_array_equal(h.sum(ax),ref.sum(ax))
                assert (h>=masks[j]).all()
            crossmask=lab[u+i]!=lab[v+i];c=int(crossmask.sum());over=int(ref[u,v].sum());tot+=len(u);cross+=c;overlap+=over;frozen+=int(masks[j].sum())
            types.append(dict(**info,rel=t,edges=len(u),cross=c,cross_pct=100*c/len(u),sources=len(set(u)),receivers=len(set(v)),cross_receivers=len(set(v[crossmask])),community_arcs=len(set(zip(lab[u[crossmask]+i],lab[v[crossmask]+i]))),overlap=over,forced=int(masks[j].sum())))
        if arm=='CW':np.testing.assert_array_equal(a,cw)
        if arm=='Full':np.testing.assert_array_equal(a,A)
        ll=a[:157,:157];h=reach(a,lab);access=(ll.T@T)>0;reach5=(h.T@T)>0
        # Independent directed two-hop check for test-positive reachability.
        two=int(access[tuple(E.T)].sum());assert two==sum(bool((ll[:,i]&T[:,s]).any()) for i,s in E)
        if arm=='Full':fullh=h;fulltwo=access
        assert (h<=fullh).all() and (access<=fulltwo).all()
        row=dict(**info,edges=tot,total=int(a.sum()),cross_pct=100*cross/tot,overlap_pct=100*overlap/tot,forced=frozen,LL_receivers=ll.any(0).sum(),LL_cross_receivers=(ll*diff).any(0).sum(),LL_cross_pct=100*(ll*diff).sum()/ll.sum(),isolated_in=(~a[:,:157].any(0)).sum(),LL_trained_receivers=ll[source].any(0).sum(),two_hop=two,hit5=int(reach5[tuple(E.T)].sum()),other_L_5=h.sum()/157,cross_L_5=(h&diff).sum()/157,trained_L_5=h[source].sum()/157,access_pct=100*h.sum()/fullh.sum())
        records.append(row)
        for s,Y in fullx.items():
            X=np.load(p/f'{arm}_{s}/scores.npy');assert X.shape==Y.shape==(157,46);u=X.mean(1);v=X.mean(0);R=X-u[:,None]-v+X.mean();r=Y-Y.mean(1)[:,None]-Y.mean(0)+Y.mean();std=metrics(X,[(tuple(E.T),tuple(z['EN'].T))])[0]
            score.append(dict(**info,seed=s,standard=std,fixed=metrics(X,q)[0],residual=metrics(R,q)[0],agreement=agreement(X,Y,q),resid_agree=agreement(R,r,q),stress_rho=spearmanr(v,Y.mean(0)).statistic,logit_corr=np.corrcoef(X.ravel(),Y.ravel())[0,1]))
    return records,types,score

if __name__=='__main__':
    rec=[];rel=[];raw=[]
    for f in range(1,11):
        a,b,c=analyze(f);rec+=a;rel+=b;raw+=c
    scores=pd.DataFrame(raw);data=pd.DataFrame(rec);relations=pd.DataFrame(rel);assert len(scores)==270 and len(data)==90 and len(relations)==270
    def foldmean(t,by):return t.drop(columns=['arm','seed'],errors='ignore').groupby(['fold','method']+by,as_index=False).mean()
    folds=foldmean(data,[]).merge(foldmean(scores,[]),validate='one_to_one',on=['fold','method']);assert len(folds)==50
    summary=folds.drop(columns='fold').groupby('method').mean().reset_index();blocks=foldmean(relations,['rel']).drop(columns='fold').groupby(['method','rel']).mean().reset_index();stats=[]
    for key in ['cross_pct','LL_cross_pct','LL_cross_receivers','LL_receivers','isolated_in','two_hop','cross_L_5','other_L_5','fixed','standard','agreement']:
        t=folds.pivot(index='fold',columns='method',values=key)
        for method in ['Degree','Random','Cosine','Full']:
            d=(t.CW-t[method]).round(12);stats.append(dict(metric=key,reference=method,mean_delta=d.mean(),higher=(d>0).sum(),lower=(d<0).sum(),p=signed_rank(d)))
    for name,frame in [('graphs',data),('blocks',relations),('score',scores),('folds',folds),('summary',summary),('relations',blocks),('paired',pd.DataFrame(stats))]:frame.to_csv(out/(name+'.csv'),index=False)
    print(summary.round(4).T.to_string(index=True));print(blocks.round(2).to_string(index=False))
