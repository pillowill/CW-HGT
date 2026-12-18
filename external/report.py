"""Offline score replay without model libraries."""
import sys,json
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'retrain'))
from cv_report import load,groups,metrics,pairs,np,pd,graph,roc_auc_score,average_precision_score
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.metrics import f1_score
refs=root.parent/'retrain'/'extended'
sp=load(graph/'relations.npz')['species'];index=pd.read_csv(graph/'index.csv');labels=index[index.type=='stress'].name.to_numpy()
assert np.array_equal(sp,index[index.type=='lnc'].species.to_numpy())
models=['MHRWR','MFGNN','CSGLMD','GCLMTP-RF'];runs=[];strict=[];held=[];primary=[]
if '--partial' in sys.argv:models=models[:2]
for split in ['primary']+[f'loso/{i:02}' for i in range(1,9)]:
    z=load(graph/split/'split.npz');g=load(graph/split/'graph.npz');T,V,E=[z[k] for k in 'TVE'];pool=z['pool'];loso=split!='primary'
    pos=pairs(np.vstack([T,V,E]));neg=pairs(np.vstack([z[k] for k in ['A0','VN','EN']]))
    assert len(pos)==len(neg)==226 and not pos&neg
    A=g['adj'][:157,564:];assert pairs(np.argwhere(A))==pairs(T) and np.array_equal(A.T,g['adj'][564:,:157])
    valid={l for l,s in pos};assert len(valid)==154 and pairs(pool)=={(l,s) for l in valid for s in range(46)}-pos-pairs(z.get('train10',z['A0']))-pairs(z['VN'])
    assert len(pool)==len(pairs(pool)) and pairs(z['EN'])<=pairs(pool)
    group=sp[E[0,0]] if loso else split
    if loso:
        assert (sp[E[:,0]]==group).all() and not (sp[np.r_[T[:,0],V[:,0]]]==group).any();held.extend(E)
    else:assert len(pool)==5026 and [len(T),len(V),len(E)]==[181,22,23]
    q=list(groups(E,pool,sp if loso else np.zeros(len(sp))))
    for method in models:
        for seed in ([0] if method=='MHRWR' else range(3047,3050)):
            p=root/'results'/split/method/f'seed{seed}';r=json.loads((p/'result.json').read_text());assert (r['split'],r['model'],r['seed'])==(split,method,seed)
            d=load(p/'predictions.npz');X=d['full_scores'].astype(float);P=d['probabilities'];assert X.shape==P.shape==(157,46) and all(np.isfinite(a).all() for a in d.values())
            np.testing.assert_allclose(expit(X) if seed else X,P,atol=1.01e-6,rtol=0)
            for k,a,b in zip(['train','val','test'],'TVE',['A0','VN','EN']):
                idx=np.vstack([z[a],z[b]]);np.testing.assert_array_equal(idx,d[k+'_pairs']);np.testing.assert_array_equal(d[k+'_labels'],np.repeat([1,0],len(z[a])))
                if k!='train':np.testing.assert_allclose(P[tuple(idx.T)],d[k+'_scores'],atol=1e-5,rtol=0)
            y,s=d['val_labels'],d['val_scores'];ts=np.unique(s);thr=ts[np.argmax([f1_score(y,s>=t) for t in ts])];y,s=d['test_labels'],d['test_scores']
            info=dict(split=split,group=group,method=method,seed=seed);row=dict(**info,test=len(E),auc=roc_auc_score(y,s),ap=average_precision_score(y,s),f1=f1_score(y,s>=thr),threshold=thr)
            if q:
                row['conditional'],row['conditional_ap']=metrics(X,q);row['probability_auc']=metrics(P,q)[0]
                for a,b in q:
                    y=np.r_[np.ones(len(a[0])),np.zeros(len(b[0]))];s=np.r_[X[a],X[b]];auc,ap=metrics(X,[(a,b)])
                    np.testing.assert_allclose([auc,ap],[roc_auc_score(y,s),average_precision_score(y,s)],atol=1e-12)
                    (strict if loso else primary).append(dict(**info,stress=labels[a[1][0]],n=len(a[0]),controls=len(b[0]),auc=auc,ap=ap,probability_auc=metrics(P,[(a,b)])[0]))
            if not loso:
                u=X.mean(1);v=X.mean(0);R=X-u[:,None]-v+X.mean();assert max(abs(R.mean(0)).max(),abs(R.mean(1)).max())<1e-9
                row.update(residual=metrics(R,q)[0],row=metrics(np.broadcast_to(u[:,None],X.shape),q)[0],col=metrics(np.broadcast_to(v,X.shape),[(tuple(E.T),tuple(z['EN'].T))])[0],stress_pct=100*v.var()/X.var(),rho=spearmanr(A.sum(0),v).statistic,pearson=np.corrcoef(A.sum(0),v)[0,1])
            runs.append(row)
assert len(held)==226 and pairs(held)==pos
runs=pd.DataFrame(runs);strict=pd.DataFrame(strict);primary=pd.DataFrame(primary);ref=pd.read_csv(refs/'strict.csv');keys=['split','group','stress','n','controls'];ref=ref.query('method=="CW" and seed==3047')[keys]
agg=[]
for (method,seed),u in runs.groupby(['method','seed']):
    a=u[u.split!='primary'];b=strict[(strict.method==method)&(strict.seed==seed)];c=primary[(primary.method==method)&(primary.seed==seed)]
    assert len(a)==8 and a.test.sum()==226 and len(b)==25 and b.n.sum()==214 and b.group.nunique()==4 and len(c)==7 and c.n.sum()==23
    assert len(ref.merge(b,on=keys,validate='one_to_one'))==25
    rec=dict(method=method,seed=seed,strict_probability_auc=np.average(b.probability_auc,weights=b.n))
    for kind,table,w in [('standard',a,a.test),('strict',b,b.n)]:
        for m in ['auc','ap']:
            rec[kind+'_w_'+m]=np.average(table[m],weights=w);rec[kind+'_macro_'+m]=table[m].mean()
    agg.append(rec)
print(len(runs),'runs;',len(strict),'strict queries;',c.controls.sum(),'primary controls; max conditional probability difference',abs(runs.conditional-runs.probability_auc).max())
if '--partial' in sys.argv:sys.exit()
assert len(runs)==90 and len(strict)==250 and len(primary)==70
out=root/'tables';out.mkdir(exist_ok=True)
def save(n,t):t.to_csv(out/(n+'.csv'),index=False)
def summary(t,by):
    u=t.drop(columns='seed').groupby(by).agg(['mean','std']);u.columns=['_'.join(a) for a in u.columns];return u.reset_index()
agg=pd.DataFrame(agg);by=summary(runs,['split','group','method']);lo=summary(agg,['method'])
for n,t in [('runs',runs),('strict',strict),('fixed',primary),('by_split',by),('loso_runs',agg),('loso',lo)]:save(n,t)
base=pd.read_csv(refs/'by_split.csv');allp=pd.concat([base[base.method.isin(['StressDegree','Similarity','CW','CB'])],by]);allp=allp[allp.split=='primary'];alll=pd.concat([pd.read_csv(refs/'loso.csv'),lo]);t=allp[['method','auc_mean','ap_mean','f1_mean','conditional_mean']].merge(alll[['method','standard_w_auc_mean','strict_w_auc_mean']],validate='one_to_one');assert len(t)==8
save('comparison',t);print(t.round(4).to_string(index=False))
