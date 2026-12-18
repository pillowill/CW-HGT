"""Fold-first CV reporting, independent of model libraries and checkpoints."""
from pathlib import Path
import json,csv
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from itertools import product
from sklearn.metrics import roc_auc_score,average_precision_score
root=Path(__file__).resolve().parent
out=root/'cv';graph=root.parent/'graph'

def load(path):
    with np.load(path) as z:return dict(z)

def pairs(x):return set(map(tuple,x))

def signed_rank(diff):
    x=np.asarray(diff);x=x[x!=0]
    if not len(x):return 1.
    ranks=rankdata(abs(x),method='average')
    obs=abs(np.sign(x)@ranks)
    null=np.array(list(product([-1,1],repeat=len(x))))@ranks
    return float(np.mean(abs(null)>=obs))

def groups(E,pool,labels):
    # Omit undefined queries; each remaining positive gets equal weight.
    for s,k in sorted({(s,labels[l]) for l,s in E}):
        p=E[(E[:,1]==s)&(labels[E[:,0]]==k)];n=pool[(pool[:,1]==s)&(labels[pool[:,0]]==k)]
        if len(n):yield tuple(p.T),tuple(n.T)

def metrics(X,Q):
    u=pr=total=0
    for a,b in Q:
        pos=X[a];neg=np.sort(X[b]);lo=neg.searchsorted(pos);hi=neg.searchsorted(pos,'right');hits=len(pos)-np.sort(pos).searchsorted(pos)
        u+=np.sum((lo+hi)/(2*len(neg)));pr+=np.sum(hits/(hits+len(neg)-lo));total+=len(pos)
    return u/total,pr/total

def one_fold(f):
    split=f'cv/{f:02}';p=root/split;g=load(graph/split/'graph.npz');c=load(graph/split/'cw.npz');z=load(graph/split/'split.npz');controls=load(p/'arms.npz');cut=g['cut'];L,M,S=np.diff(cut);a=g['adj'];A=a[:L,cut[2]:];sd=A.sum(0).astype(float);ld=A.sum(1);E=z['E'];EN=z['EN'];pool=z['pool'];sp=load(graph/'relations.npz')['species']
    assert pairs(np.argwhere(A))==pairs(z['T']) and np.array_equal(A.T,a[cut[2]:,:L]);assert np.array_equal(z['A2'][:,0],z['T'][:,0])
    parts=np.vstack([z[k] for k in ('T','E','V','A2','A0','VN','EN')]);assert len(parts)==len(pairs(parts));eligible=set(np.vstack([z[t] for t in 'TEV'])[:,0]);assert pairs(pool)=={(i,j) for i in eligible for j in range(S)}-pairs(parts)|pairs(EN)
    meta={'fold':f};count=0
    for j,(i,b,t) in enumerate(zip(cut,cut[1:],'LMS')):
        cw=controls[f'CW_{j}'];full=controls[f'Full_{j}'];np.testing.assert_array_equal(np.argwhere(c['cw'][i:b,i:b]).T,cw);np.testing.assert_array_equal(np.argwhere(a[i:b,i:b]).T,full)
        meta[t]=cw.shape[1];count+=cw.shape[1];meta['cross_'+t]=np.mean(c['labels'][i+cw[0]]!=c['labels'][i+cw[1]])
        for arm,e in controls.items():
            if not arm.endswith('_'+str(j)) or arm.startswith('Full'):continue
            assert e.shape==cw.shape and a[i+e[0],i+e[1]].all() and len(pairs(e.T))==e.shape[1]
            if arm.startswith('Degree'):np.testing.assert_array_equal(np.sort(e,axis=1),np.sort(cw,axis=1))
    inc=np.stack([c['cw'][i:b,:L].any(0) for i,b in zip(cut,cut[1:])]);meta['no_LL']=int((~inc[0]).sum());meta['edges']=count
    for j,n in enumerate(np.bincount(inc.sum(0),minlength=4)):meta['active_'+str(j)]=n
    tasks={'standard':[(tuple(E.T),tuple(EN.T))]}
    for name,y in [('fixed',np.zeros(L)),('species',sp),('degree',ld)]:
        qs=list(groups(E,pool,y));tasks[name]=qs;meta[name+'_n']=sum(len(t[0][0]) for t in qs);meta[name+'_q']=len(qs)
    x=g['lnc'].astype(float);x/=np.linalg.norm(x,axis=1,keepdims=True);w=(x@x.T)*a[:L,:L];den=w.sum(1,keepdims=True);den[den==0]=1
    base={'StressDegree':np.broadcast_to(sd,A.shape),'Similarity':w@A/den};records=[];inits={};raw=[]
    for arm in [*base,'CW','ARN','Full','Cosine',*[f'{name}{j}' for name in ('Random','Degree') for j in range(3)]]:
        for seed in ([0] if arm in base else range(3047,3050)):
            row=dict(fold=f,method=arm.rstrip('012'),arm=arm,seed=seed)
            if seed:
                d=p/f'{arm}_{seed}';r=json.loads((d/'run.json').read_text());assert (r['arm'],r['seed'],r['split'],r['neg'])==(arm,seed,split,'A2');assert inits.setdefault(seed,r['init'])==r['init']
                h=pd.read_csv(d/'history.csv');assert len(h)==r['epochs']==min(200,r['best_epoch']+20) and h.val_loss.argmin()+1==r['best_epoch'];np.testing.assert_allclose(h.val_loss.min(),r['best_loss']);assert np.isfinite(h.values).all()
                X=np.load(d/'scores.npy');kind='CW' if arm=='ARN' else arm
                with np.load(d/'intra.npz') as inp:
                    for j,t in enumerate(('lnc','mi','stress')):np.testing.assert_array_equal(inp[t],controls[f'{kind}_{j}'])
                row.update(best_epoch=r['best_epoch'],epochs=r['epochs'],edges=15*cut[-1] if arm=='Full' else count)
            else:X=base[arm]
            assert X.shape==A.shape and np.isfinite(X).all()
            for key,qs in tasks.items():row[key],row[key+'_ap']=metrics(X,qs)
            y=np.repeat([1,0],len(E));s=X[tuple(np.vstack([E,EN]).T)];np.testing.assert_allclose([row['standard'],row['standard_ap']],[roc_auc_score(y,s),average_precision_score(y,s)])
            if seed:
                assert abs(row['standard']-r['test_auc'])<1e-12
                u=X.mean(1)-X.mean();v=X.mean(0)-X.mean();R=X-X.mean()-u[:,None]-v;assert max(abs(R.mean(0)).max(),abs(R.mean(1)).max())<1e-10
                has=np.bincount(controls[kind+'_0'][1],minlength=L)>0
                row.update(residual=metrics(R,tasks['fixed'])[0],inter_pct=100*R.var()/X.var(),stress_pct=100*v.var()/X.var(),lnc_pct=100*u.var()/X.var(),corr=np.corrcoef(u,has)[0,1] if has.std() else np.nan)
                assert abs(row['inter_pct']+row['lnc_pct']+row['stress_pct']-100)<1e-7;row['abs_corr']=abs(row['corr'])
                if arm in ('CW','ARN'):
                    for i in range(L):raw.append(dict(fold=f,arm=arm,seed=seed,lnc_id=i,has_LL=int(has[i]),active=inc[:,i].sum(),marginal=u[i]))
            records.append(row)
    assert len(records)==32;return records,meta,raw,pairs(E)

if __name__=='__main__':
    rows=[];graphs=[];raw=[];tested=set()
    for f in range(1,11):
        r,g,b,e=one_fold(f);assert not tested&e;tested|=e;rows.extend(r);graphs.append(g);raw.extend(b)
    assert tested==pairs(np.argwhere(load(graph/'relations.npz')['LS_all']));data=pd.DataFrame(rows);assert (data.seed!=0).sum()==300 and not data.duplicated(['fold','arm','seed']).any()
    fold=data.drop(columns=['arm','seed']).groupby(['fold','method']).mean().reset_index();assert len(fold)==80
    summary=fold.drop(columns=['fold']).groupby('method').agg(['mean','std']);summary.columns=['_'.join(c) for c in summary.columns];summary=summary.reset_index();paired=[]
    for metric in ['standard','fixed','fixed_ap','species','degree','residual','corr','abs_corr','inter_pct']:
        tab=fold.pivot(index='fold',columns='method',values=metric)
        for arm in ['CW','ARN']:
            for ref in list(tab)+(['0.5'] if metric in ['standard','fixed','species','degree','residual'] else []):
                if arm==ref:continue
                diff=(tab[arm]-(.5 if ref=='0.5' else tab[ref])).round(12)
                if diff.isna().any():continue
                paired.append(dict(metric=metric,model=arm,reference=ref,delta=diff.mean(),higher=(diff>0).sum(),lower=(diff<0).sum(),p=signed_rank(diff)))
    for file,df in [('runs',data),('graphs',pd.DataFrame(graphs)),('marginal',pd.DataFrame(raw)),('fold_means',fold),('summary',summary),('paired',pd.DataFrame(paired))]:df.to_csv(out/(file+'.csv'),index=False)
    print(summary[['method','standard_mean','standard_std','fixed_mean','fixed_std','fixed_ap_mean','species_mean','degree_mean','residual_mean','corr_mean','abs_corr_mean','inter_pct_mean']].round(5).to_string(index=False));print(pd.DataFrame(paired).query('model=="ARN" and reference=="CW"'))
