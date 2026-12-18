"""Recompute diagnostics from saved logits only; no model or training imports."""
from cv_report import root,graph,np,pd,load,metrics,groups,roc_auc_score,average_precision_score,signed_rank,json
out=root/'type_arn';out.mkdir(exist_ok=True)
ix=pd.read_csv(graph/'index.csv');species=ix[ix.type=='lnc'].species.to_numpy();names=ix[ix.type=='stress'].name.to_numpy();light=np.flatnonzero(names=='Light').item()
rows=[];details=[];folds=range(11)
for f in folds:
    split=f'cv/{f:02}' if f else 'primary';z=load(graph/split/'split.npz');a=load(graph/split/'cw.npz')['cw'];E=z['E'];N=z['EN'];assert np.array_equal(np.argwhere(a[:157,564:]),z['T'])
    has=a[:157,:157].any(0);degree=a[:157,564:].sum(1);q={k:list(groups(E,z['pool'],labels)) for k,labels in [('fixed',np.zeros(157)),('species',species),('degree',degree)]}
    def pair(X,p,n):return metrics(X,[(tuple(p.T),tuple(n.T))])[0]
    for arm in ['CW','ARN','Lonly','Sonly']+([] if f else ['Monly','LM']):
        for seed in range(3047,3050):
            d=(root if arm in ['CW','ARN'] else root/'extended')/split/f'{arm}_{seed}'
            X=np.load(d/'scores.npy');assert X.shape==(157,46) and np.isfinite(X).all()
            r=json.loads((d/'run.json').read_text());h=pd.read_csv(d/'history.csv');assert np.isfinite(h.values).all() and h.val_loss.argmin()+1==r['best_epoch'] and len(h)==r['epochs']==min(200,r['best_epoch']+20);np.testing.assert_allclose(h.val_loss.min(),r['best_loss'])
            y=np.repeat([1,0],len(E));s=X[tuple(np.vstack([E,N]).T)];v=X.mean(0);u=X.mean(1);R=X-u[:,None]-v+X.mean();assert np.max(abs(R.mean(0)))<1e-9
            row=dict(fold=f,arm=arm,seed=seed,standard=roc_auc_score(y,s),ap=average_precision_score(y,s),val=pair(X,z['V'],z['VN']),residual=metrics(R,q['fixed'])[0],stress_pct=100*v.var()/X.var(),inter_pct=100*R.var()/X.var(),corr=np.corrcoef(u,has)[0,1],light_rank=1+sum(v>v[light]),light_logit=v[light],best_epoch=r['best_epoch'])
            row['abs_corr']=abs(row['corr']);assert abs(row['standard']-r['test_auc'])<1e-12
            for k,Q in q.items():
                row[k],row[k+'_ap']=metrics(X,Q);total=0.;n=0
                for p,b in Q:
                    diff=X[p][:,None]-X[b];total+=((diff>0)+.5*(diff==0)).sum()/len(b[0]);n+=len(p[0])
                assert abs(total/n-row[k])<1e-12
            mask=N[:,1]==light;wins=X[tuple(E.T)][:,None]-X[tuple(N.T)];wins=(wins>0)+.5*(wins==0)
            assert abs(wins.mean()-row['standard'])<1e-12
            row.update(light_wins=wins[:,mask].sum(),nonlight=wins[:,~mask].mean(),pool=pair(X,E,z['pool']))
            if not f:
                for j in np.unique(N[:,1]):
                    m=N[:,1]==j;details.append(dict(arm=arm,seed=seed,stress=names[j],neg=m.sum(),wins=wins[:,m].sum(),comparisons=len(E)*m.sum(),rank=1+sum(v>v[j]),logit=v[j]))
            rows.append(row)
df=pd.DataFrame(rows);assert len(df)==138 and not df.duplicated(['fold','arm','seed']).any()
prim=df[df.fold==0];cv=df[df.fold>0];cols=list(df.columns[3:]);g=cv.groupby(['fold','arm'])[cols];fold=g.mean().join(g.std().add_prefix('sd_')).reset_index();assert len(fold)==40
summary=fold.groupby('arm')[cols].mean().join(fold.groupby('arm')[cols].std().add_prefix('fold_sd_')).join(g.std().groupby('arm').mean().add_prefix('seed_sd_')).reset_index()
primary=prim.groupby('arm')[cols].mean().join(prim.groupby('arm')[cols].std().add_prefix('seed_sd_')).reset_index();stats=[]
for k in ['standard','fixed','fixed_ap','species','degree','residual','abs_corr','stress_pct','inter_pct','sd_standard','sd_fixed','light_rank','pool']:
    t=fold.pivot(index='fold',columns='arm',values=k)
    for model,ref in [('Lonly','CW'),('Sonly','CW'),('ARN','CW'),('Lonly','ARN'),('Sonly','ARN')]:
        diff=(t[model]-t[ref]).round(12);stats.append(dict(metric=k,model=model,reference=ref,delta=diff.mean(),higher=sum(diff>0),lower=sum(diff<0),p=signed_rank(diff)))
for name,t in [('runs',df),('primary',primary),('cv',summary),('folds',fold),('paired',pd.DataFrame(stats)),('stress',pd.DataFrame(details))]:t.to_csv(out/(name+'.csv'),index=False)
for t in [primary,summary]:print(t['arm standard seed_sd_standard fixed species degree residual abs_corr stress_pct light_rank light_wins nonlight pool'.split()].round(5).to_string(index=False))
print(pd.DataFrame(stats).query('reference=="CW" and metric in ["standard","fixed","abs_corr","residual","sd_standard"] ').round(5).to_string(index=False))
