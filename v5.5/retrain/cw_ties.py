"""Hold the full graph and Louvain partition constant; vary only exact-max tie order."""
from cv_report import root,graph,np,pd,load
out=root/'value';rows=[]
for f in range(1,11):
    split=f'cv/{f:02}';g=load(graph/split/'graph.npz');w=load(graph/split/'cw.npz');A=g['adj'];cut=g['cut'];lab=w['labels'];n=len(A);idx=np.arange(n);kind=np.searchsorted(cut[1:],idx,side='right');same=kind[:,None]==kind;ref=w['cw'].astype(bool)&same;cross=lab[:,None]!=lab;fast={};weights=[]
    for line in A:
        ns=np.flatnonzero(line);_,ids,counts=np.unique(lab[ns],return_inverse=True,return_counts=True);prob=(counts.astype(float)+2)/(len(ns)+2*len(counts));weights.append((ns,1/(len(ns)*prob[ids])))
    for rep in range(-1,11):
        # Preserve L,M,S block order, and reorder only inside each block.
        rng=np.random.default_rng(610000+100*f+rep);order=idx if rep==0 else np.concatenate([rng.permutation(idx[i:b]) if rep>0 else idx[i:b][::-1] for i,b in zip(cut,cut[1:])]);b=np.zeros_like(same);ties=0;steps=0
        for start in idx:
            prev=-1;u=start
            for step in range(4):
                if (prev,u) not in fast:
                    ns,weight=weights[u];s=weight if prev<0 else weight*np.where(ns==prev,.25,np.where(A[prev,ns],1.,1/3));fast[prev,u]=ns[s==s.max()]
                choices=fast[prev,u];ties+=int(len(choices)>1);steps+=1;v=choices[order[choices].argmin()];b[u,v]=True;prev,u=u,v
        b &= same
        if rep==0:np.testing.assert_array_equal(b,ref)
        rows.append(dict(fold=f,rep=rep,steps=steps,tied=ties,tie_pct=100*ties/steps,edges=b.sum(),cross_pct=100*(b&cross).sum()/b.sum(),jaccard=(b&ref).sum()/(b|ref).sum(),L_receivers=b[:157,:157].any(0).sum()))
t=pd.DataFrame(rows);t.to_csv(out/'ties.csv',index=False);print(t.groupby(np.sign(t.rep)).mean().round(4).to_string());print(t[t.rep>0].agg({'cross_pct':['min','max'],'jaccard':['min','max']}))
