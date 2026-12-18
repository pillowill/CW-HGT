"""Offline reporting for negative sampling, ablations, cold starts, LOSO, and CB-IPW."""
from cv_report import graph,root,load,pairs,groups,metrics,signed_rank,np,pd,json,roc_auc_score,average_precision_score
from sklearn.metrics import f1_score
from scipy.stats import spearmanr
out=root/'extended';seeds=range(3047,3050)
sp=load(graph/'relations.npz')['species'];indices=pd.read_csv(graph/'index.csv');labels=indices[indices.type=='stress'].name.to_numpy();names=indices[indices.type=='lnc'].name.to_numpy()
models=['RW','N2V','Uniform','Conditional','CW','Full'];extra=models[:4]+[a+'Dot' for a in models]+['no'+r for r in ('LL','MM','SS','LM','MS')]+[a+str(k) for k in (5,10) for a in ('CW','RW','N2V')]

def save(n,records):
    df=pd.DataFrame(records);df.to_csv(out/(n+'.csv'),index=False);return df

def summary(n,df,by,cols):
    t=df.groupby(by,sort=False)[cols].agg(['mean','std']);t.columns=['_'.join(a) for a in t.columns];return save(n,t.reset_index())

def at(X,p,n):
    y=np.r_[np.ones(len(p)),np.zeros(len(n))];s=X[tuple(np.vstack([p,n]).T)];return y,s

def standard(X,z):
    y,s=at(X,z['V'],z['VN']);ts=np.unique(s);threshold=ts[np.argmax([f1_score(y,s>=t) for t in ts])];y,s=at(X,z['E'],z['EN']);auc,ap=metrics(X,[(tuple(z['E'].T),tuple(z['EN'].T))]);np.testing.assert_allclose([auc,ap],[roc_auc_score(y,s),average_precision_score(y,s)])
    return dict(auc=auc,ap=ap,f1=f1_score(y,s>=threshold),threshold=threshold)

def decomposition(X,q,z):
    u=X.mean(1);v=X.mean(0);R=X-u[:,None]-v+X.mean();sd=np.bincount(z['T'][:,1],minlength=X.shape[1]);assert max(abs(R.mean(0)).max(),abs(R.mean(1)).max())<1e-9
    return dict(residual=metrics(R,q)[0],row=metrics(np.broadcast_to(u[:,None],X.shape),q)[0],col=metrics(np.broadcast_to(v,X.shape),[(tuple(z['E'].T),tuple(z['EN'].T))])[0],stress_pct=100*v.var()/X.var(),rho=spearmanr(sd,v).statistic,pearson=np.corrcoef(sd,v)[0,1])

def trained(split,arm,seed,z):
    old=(split=='primary' and arm in ['CW','Full','ARN','Degree']) or (split.startswith('cv/') and arm in ['CW','ARN'])
    path=(root if old else out)/split/f'{arm}_{seed}';X=np.load(path/'scores.npy');assert X.shape==(len(sp),len(labels)) and np.isfinite(X).all()
    r=json.loads((path/'run.json').read_text());h=pd.read_csv(path/'history.csv');assert len(h)==r['epochs']==min(200,r['best_epoch']+20) and h.val_loss.argmin()+1==r['best_epoch'];np.testing.assert_allclose(h.val_loss.min(),r['best_loss']);assert np.isfinite(h.values).all()
    if not old:
        assert r['split']==split and r['seed']==seed and r['arm']==arm
        neg=np.load(path/'train_neg.npy');assert not pairs(neg)&pairs(np.vstack([z[i] for i in ['T','V','E','EN','VN']]))
        if arm=='Permuted':assert pairs(neg)==pairs(z['A2']) and np.all(neg[:,0]!=z['T'][:,0])
        elif len(neg)>len(z['T']):np.testing.assert_array_equal(neg,z['train10'][:len(neg)])
        else:np.testing.assert_array_equal(neg,z['A0'])
    scores=standard(X,z);np.testing.assert_allclose(scores['auc'],r['test_auc']);scores['sim_edges']=sum(t.shape[1] for t in load(path/'intra.npz').values());return X,scores

def cv():
    records=[];reverse=[];tests=[];baseline=pd.read_csv(root/'cv/runs.csv')
    for f in range(1,11):
        split=f'cv/{f:02}';z=load(graph/split/'split.npz');E=z['E'];ld=np.bincount(z['T'][:,0],minlength=len(sp));q,qs,qd=[list(groups(E,z['pool'],g)) for g in (np.zeros(len(sp)),sp,ld)]
        reverse.append(dict(fold=f,test_degree=ld[E[:,0]].mean(),control_degree=np.average([ld[n[0]].mean() for p,n in q],weights=[len(p[0]) for p,n in q]),ascending=metrics(np.broadcast_to(-ld[:,None],(len(sp),len(labels))),q)[0]))
        for arm in ['CW','Permuted','RandomNeg','ARN','ARNRandomNeg']:
            for seed in seeds:
                X,t=trained(split,arm,seed,z);fixed,ap=metrics(X,q);rec=dict(fold=f,method=arm,seed=seed,**t,fixed=fixed,fixed_ap=ap,species=metrics(X,qs)[0],degree=metrics(X,qd)[0],**decomposition(X,q,z));records.append(rec)
                if arm in ('CW','ARN'):
                    r=baseline[(baseline.fold==f)&(baseline.arm==arm)&(baseline.seed==seed)].iloc[0];np.testing.assert_allclose([t['auc'],fixed,ap,rec['residual']],[r.standard,r.fixed,r.fixed_ap,r.residual])
    rev=save('reverse',reverse);df=save('sampling_runs',records);fold=save('sampling_folds',df.drop(columns='seed').groupby(['fold','method']).mean().reset_index());cols=['auc','ap','fixed','fixed_ap','species','degree','residual','stress_pct','row','col','rho','pearson'];s=summary('sampling',fold,['method'],cols)
    for key in cols:
        t=fold.pivot(index='fold',columns='method',values=key)
        for a,b in [('CW','RandomNeg'),('Permuted','RandomNeg'),('CW','Permuted'),('ARN','ARNRandomNeg'),('ARNRandomNeg','RandomNeg')]:
            diff=(t[a]-t[b]).round(12);tests.append(dict(metric=key,model=a,reference=b,delta=diff.mean(),higher=sum(diff>0),lower=sum(diff<0),p=signed_rank(diff)))
    save('sampling_tests',tests);print(s[['method','auc_mean','fixed_mean','fixed_ap_mean','species_mean','degree_mean','residual_mean']].round(4).to_string(index=False));print(rev.mean())

def run():
    rows=[];strict=[];shifts=[];rank=[];overlap=[];cases=[]
    for split in ['primary','cold_lnc','cold_stress','multi']+[f'loso/{i:02}' for i in range(1,9)]:
        z=load(graph/split/'split.npz');T,V,E=[z[k] for k in 'TVE'];loso=split.startswith('loso/');species=sp[E[0,0]] if loso else split;g=load(graph/split/'graph.npz');L,M,S=np.diff(g['cut']);A=g['adj'][:L,L+M:];assert pairs(np.argwhere(A))==pairs(T)
        x=g['lnc'].astype(float);x/=np.linalg.norm(x,axis=1,keepdims=True);w=(x@x.T)*g['adj'][:L,:L];den=w.sum(1,keepdims=True);den[den==0]=1
        refs={'StressDegree':np.broadcast_to(A.sum(0).astype(float),A.shape),'Similarity':w@A/den};q=list(groups(E,z['pool'],sp if loso else np.zeros(L)));cw=[]
        for arm in [*refs,'CW']+(['CB'] if loso or split=='primary' else [])+(['Full','ARN','Degree',*extra] if split=='primary' else []):
            for seed in ([0] if arm in refs else seeds):
                if seed:X,t=trained(split,arm,seed,z)
                else:X=refs[arm];t=standard(X,z)
                info=dict(split=split,group=species,method=arm,seed=seed);rec=dict(**info,train=len(T),val=len(V),test=len(E),**t)
                if q:
                    rec['conditional'],rec['conditional_ap']=metrics(X,q)
                    if loso:
                        for a,b in q:
                            auc,ap=metrics(X,[(a,b)]);strict.append(dict(**info,stress=labels[a[1][0]],n=len(a[0]),controls=len(b[0]),auc=auc,ap=ap))
                    elif split=='primary' and seed:rec.update(decomposition(X,q,z))
                if arm=='CW':
                    cw.append(X)
                    if split=='primary':
                        for k in [1,5,10]:
                            auc,ap=metrics(X,[(tuple(E.T),tuple(z['test10'][:len(E)*k].T))]);shifts.append(dict(seed=seed,ratio=k,auc=auc,ap=ap))
                rows.append(rec)
        if split=='multi' or loso:
            scores=np.mean(cw,axis=0);known=pairs(E);pool=pairs(z['pool']);valid=set(np.vstack([T,V,E])[:,0]);assert len(valid)==154
            for spname in (np.unique(sp) if not loso else [species]):
                ids=sorted(i for i in valid if sp[i]==spname);orders=[]
                for j in np.unique(E[:,1]):
                    n=sum((i,j) in known for i in ids)
                    if loso and n in [0,len(ids)]:continue
                    assert all((i,j) in known or (i,j) in pool for i in ids)
                    order=sorted(ids,key=lambda i:-scores[i,j])[:10];orders.append(order)
                    for a,i in enumerate(order,1):rank.append(dict(split=split,species=spname,stress=labels[j],rank=a,lncRNA=names[i],local_id=i,mean_logit=scores[i,j],held_out_curated_pair=int((i,j) in known)))
                if not loso:
                    match=[len(set(i))==1 for i in zip(*orders)];prefix=match.index(False) if False in match else len(match);overlap.append(dict(species=spname,eligible=len(ids),top=len(match),common_prefix=prefix,shared=len(set.intersection(*map(set,orders)))))
    df=save('runs',rows);assert not df.duplicated(['split','method','seed']).any();queries=save('strict',strict);save('rank',rank);save('overlap',overlap);summary('test_ratio',save('test_ratio_runs',shifts),['ratio'],['auc','ap']);by=summary('by_split',df,['split','group','method'],['train','val','test','sim_edges','auc','ap','f1','conditional','conditional_ap','residual','row','col','stress_pct','rho','pearson'])
    for (arm,seed),b in df[df.split.str.startswith('loso/')].groupby(['method','seed']):
        c=queries[(queries.method==arm)&(queries.seed==seed)];assert len(b)==8 and b.test.sum()==226 and len(c)==25 and c.n.sum()==214 and c.group.nunique()==4
        rec=dict(method=arm,seed=seed)
        for k,u,weight in [('standard',b,b.test),('strict',c,c.n)]:
            for metric in ['auc','ap']:rec[k+'_w_'+metric]=np.average(u[metric],weights=weight);rec[k+'_macro_'+metric]=u[metric].mean()
        cases.append(rec)
    agg=save('loso_seeds',cases);res=summary('loso',agg,['method'],list(agg.columns[2:]));print(res.filter(regex='method|_w_.*mean').round(4).to_string(index=False));print(by[by.split=='primary'][['method','auc_mean','ap_mean','f1_mean']].round(4).to_string(index=False))
if __name__=='__main__':cv();run()
