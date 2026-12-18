"""Offline fold-first comparison of deterministic original and cosine tie order."""
from tie_graph import root,graph,out,load,generate,inputs,np
from cv_report import pd,metrics,groups,signed_rank,json,roc_auc_score,average_precision_score
from scipy.sparse.csgraph import shortest_path
from scipy.sparse import csr_matrix
import sys

def structure():
    records=[];sensitivity=[];rel=[];pairs=[]
    for f in range(1,11):
        args=inputs(f);a,lab,t,sim,cw=args;z=load(graph/f'cv/{f:02}/split.npz');E=z['E'];T=a[:157,564:].astype(int);same=t[:,None]==t;cross=lab[:,None]!=lab;cache={}
        assert np.array_equal(np.argwhere(T),z['T']) and not T[tuple(E.T)].any()
        for method in ['CW','TieCos']:
            use=method=='TieCos';b,stats=generate(args,use,cache=cache);np.testing.assert_array_equal(b,np.load(out/f'{f:02}.npy') if use else cw);mask=same&(b>0);ll=b[:157,:157];ref=same&(cw>0)
            for j,typ in enumerate('LMS'):
                e=mask&(t[:,None]==j);rel.append(dict(fold=f,method=method,type=typ,n=e.sum(),cross_pct=100*cross[e].mean(),cos=sim[e].mean(),receivers=e.any(0).sum(),overlap=(e&ref).sum()))
            access=(ll.T@T)>0;hits=access[tuple(E.T)];assert sum(hits)==sum(bool((ll[:,i]&T[:,s]).any()) for i,s in E)
            for (i,s),hit in zip(E,hits):pairs.append(dict(fold=f,method=method,lnc=i,stress=s,hit=int(hit)))
            h=shortest_path(csr_matrix(b),directed=True,unweighted=True,indices=np.arange(157))[:,:157]<=5;np.fill_diagonal(h,False)
            row=dict(fold=f,method=method,**stats,edges=mask.sum(),cos=sim[mask].mean(),cross_pct=100*cross[mask].mean(),LL=ll.sum(),LL_cross=100*cross[:157,:157][ll>0].mean(),receivers=ll.any(0).sum(),cross_receivers=(ll*cross[:157,:157]).any(0).sum(),hits=hits.sum(),L5=h.sum()/157,cross5=(h&cross[:157,:157]).sum()/157,overlap=(ref&mask).sum(),jaccard=(ref&mask).sum()/(ref|mask).sum())
            js=[]
            for rep in range(1,11):
                alt,_=generate(args,use,610000+100*f+rep,cache);m=same&(alt>0);js.append((m&mask).sum()/(m|mask).sum());sensitivity.append(dict(fold=f,method=method,rep=rep,jaccard=js[-1],edges=m.sum(),cross_pct=100*cross[m].mean()))
            row['order_jaccard']=np.mean(js);records.append(row)
    df=pd.DataFrame(records);print(df.groupby('method').mean().T.round(5));print(pd.DataFrame(rel).groupby(['method','type']).mean().round(5));print(pd.DataFrame(pairs).pivot(index=['fold','lnc','stress'],columns='method',values='hit').value_counts())
    for k,v in [('structure',df),('tie_order',sensitivity),('relations',rel),('access',pairs)]:pd.DataFrame(v).to_csv(out/(k+'.csv'),index=False)

def report():
    rows=[];sp=load(graph/'relations.npz')['species'];struct=pd.read_csv(out/'structure.csv');pred=[]
    for f in range(1,11):
        split=f'cv/{f:02}';z=load(graph/split/'split.npz');E=z['E'];pool=z['pool'];degree=np.bincount(z['T'][:,0],minlength=157);queries={k:list(groups(E,pool,key)) for k,key in [('fixed',np.zeros(157)),('species',sp),('degree',degree)]}
        for method in ('CW','TieCos'):
            b=load(graph/split/'cw.npz')['cw'] if method=='CW' else np.load(out/f'{f:02}.npy');has=b[:157,:157].any(0)
            for seed in range(3047,3050):
                d=(root if method=='CW' else root/'extended')/split/f'{method}_{seed}';r=json.loads((d/'run.json').read_text());h=pd.read_csv(d/'history.csv');X=np.load(d/'scores.npy');assert X.shape==(157,46) and np.isfinite(X).all()
                assert r['arm']==method and r['neg']=='A2' and r['seed']==seed and r['split']==split and len(h)==r['epochs']==min(200,r['best_epoch']+20) and h.val_loss.argmin()+1==r['best_epoch'];np.testing.assert_allclose(h.val_loss.min(),r['best_loss']);assert np.isfinite(h.values).all()
                v=X.mean(0);u=X.mean(1);R=X-u[:,None]-v+X.mean();y=np.repeat([1,0],len(E));s=X[tuple(np.vstack([E,z['EN']]).T)]
                row=dict(fold=f,method=method,seed=seed,standard=roc_auc_score(y,s),standard_ap=average_precision_score(y,s),residual=metrics(R,queries['fixed'])[0],abs_corr=abs(np.corrcoef(u,has)[0,1]),stress_pct=100*v.var()/X.var());assert abs(row['standard']-r['test_auc'])<1e-12
                for k,Q in queries.items():
                    row[k],row[k+'_ap']=metrics(X,Q);checks=[]
                    for p,n in Q:
                        diff=X[p][:,None]-X[n];wins=((diff>0)+.5*(diff==0)).mean(1);checks.extend(wins)
                        if k=='fixed':
                            for i,j,win in zip(*p,wins):pred.append(dict(fold=f,method=method,seed=seed,lnc=i,stress=j,auc=win))
                    assert abs(np.mean(checks)-row[k])<1e-12
                rows.append(row)
    data=pd.DataFrame(rows);assert len(pred)==226*6 and len(data)==60
    means=data.drop(columns='seed').groupby(['fold','method']).mean().reset_index();summary=means.drop(columns='fold').groupby('method').agg(['mean','std']);summary.columns=['_'.join(k) for k in summary.columns];summary=summary.reset_index();paired=[]
    for frame in [means,struct]:
        for k in frame.columns[2:]:
            if k in ['steps','tied','eligible','changed','remaining','overlap','jaccard']:continue
            t=frame.pivot(index='fold',columns='method',values=k);diff=(t.TieCos-t.CW).round(12);paired.append(dict(metric=k,delta=diff.mean(),higher=sum(diff>0),lower=sum(diff<0),p=signed_rank(diff)))
    for k,v in [('runs',data),('folds',means),('summary',summary),('paired',paired),('query_scores',pred)]:pd.DataFrame(v).to_csv(out/(k+'.csv'),index=False)
    print(summary.set_index('method').T.round(5));print(pd.DataFrame(paired).round(5))
if __name__=='__main__':
    if '--report' not in sys.argv:structure()
    if '--structure' not in sys.argv:report()
