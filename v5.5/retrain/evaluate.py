"""Evaluate saved logits without fitting, using the validation split for F1 thresholds only."""
from pathlib import Path
import numpy as np, pandas as pd,json
from sklearn.metrics import roc_auc_score,average_precision_score,f1_score
root=Path(__file__).resolve().parent;graph=root.parent/'graph';p=root/'primary'

def load(f):
    with np.load(f) as v:return dict(v)
z=load(graph/'primary/split.npz');g=load(graph/'primary/graph.npz');cut=g['cut'];L,M,S=np.diff(cut);sp=load(graph/'relations.npz')['species'];T,V,E=z['T'],z['V'],z['E'];pool=z['pool'];ld=np.bincount(T[:,0],minlength=L);sd=np.bincount(T[:,1],minlength=S)
assert len(T)==181 and len(V)==22 and len(E)==23 and len(pool)==5026

def standard(X,a,b):
    y=np.r_[np.ones(len(a)),np.zeros(len(b))];s=X[tuple(np.vstack([a,b]).T)];return y,s

def query_groups(labels):
    for group in sorted({(labels[i],s) for i,s in E}):
        key,s=group;pos=E[(labels[E[:,0]]==key)&(E[:,1]==s)];neg=pool[(labels[pool[:,0]]==key)&(pool[:,1]==s)]
        if len(neg):yield pos,neg

queries=[list(query_groups(t)) for t in (np.zeros(L),sp,ld)]
assert [sum(len(a) for a,b in q) for q in queries]==[23,22,22]

def weighted(X,q):
    return np.average([roc_auc_score(*standard(X,a,b)) for a,b in q],weights=[len(a) for a,b in q])

def evaluate(arm,seed,X):
    assert X.shape==(L,S) and np.isfinite(X).all();y,v=standard(X,V,z['VN']);ts=np.unique(v);threshold=ts[np.argmax([f1_score(y,v>=t) for t in ts])];y,s=standard(X,E,z['EN']);auc=roc_auc_score(y,s)
    delta=s[y==1,None]-s[y==0][None,:];assert abs(auc-((delta>0)+.5*(delta==0)).mean())<1e-12
    f,spm,degree=[weighted(X,q) for q in queries];return dict(model=arm,seed=seed,AUC=auc,AP=average_precision_score(y,s),F1=f1_score(y,s>=threshold),fixed_stress=f,species_stress=spm,degree_stress=degree,threshold=threshold)

if __name__=='__main__':
    labels=g['adj'][:L,cut[2]:].astype(float);assert set(map(tuple,np.argwhere(labels)))==set(map(tuple,T))
    W=load(graph/'cosine.npz')['lnc'].astype(float)*g['adj'][:L,:L];den=W.sum(axis=1,keepdims=True);sim=W@labels/np.where(den==0,1,den)
    baselines={'StressDegree':np.broadcast_to(sd,(L,S)).astype(float),'Similarity':sim};np.savez_compressed(p/'baselines.npz',**baselines)
    rows=[evaluate(k,0,x) for k,x in baselines.items()];assert rows[0]['fixed_stress']==.5
    for seed in range(3047,3050):
        seen=set()
        for arm in ('CW','Full','ARN','Degree'):
            d=p/f'{arm}_{seed}';info=json.loads((d/'run.json').read_text());assert info['arm']==arm and info['seed']==seed;seen.add(info['init'])
            hist=pd.read_csv(d/'history.csv');assert len(hist)==info['epochs']==min(200,info['best_epoch']+20) and hist.val_loss.argmin()+1==info['best_epoch'];assert np.isclose(hist.val_loss.min(),info['best_loss'])
            row=evaluate(arm,seed,np.load(d/'scores.npy'));assert abs(row['AUC']-info['test_auc'])<1e-12;row.update(best_epoch=info['best_epoch'],epochs=info['epochs']);rows.append(row)
        assert len(seen)==1
    df=pd.DataFrame(rows);df.to_csv(root/'runs.csv',index=False);summary=df.groupby('model',sort=False)[list(rows[0])[2:8]].agg(['mean','std']);summary.columns=['_'.join(v) for v in summary.columns];summary.to_csv(root/'summary.csv');print(summary.round(4).to_string())
