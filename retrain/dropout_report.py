"""Replay three sets of best checkpoints; average seeds before comparing folds."""
from itertools import combinations
from dropout_check import root, folders, jobs, variant, setup, torch, json, np, pd, sp, standard, metrics, groups, signed_rank
from runner import scores
from sklearn.metrics import average_precision_score

out=root/'dropout_comparison'


def evaluate(arm,seed,split):
    baseline,data0,z0,feat0,init=setup(arm,seed,split)
    for p,folder in folders.items():
        model,data,z,feat,digest,neg,loss=variant(arm,seed,split,rate=p)
        assert digest==init
        for t in feat: assert torch.equal(feat[t],feat0[t])
        for e in data.edge_types: assert torch.equal(data[e].edge_index,data0[e].edge_index)
        for k in z: np.testing.assert_array_equal(z[k],z0[k])
        qs=[list(groups(z['E'],z['pool'],g)) for g in (np.zeros(len(sp)),sp,np.bincount(z['T'][:,0],minlength=len(sp)))]
        d=folder/split/f'{arm}_{seed}'
        r=json.loads((d/'run.json').read_text())
        assert (r['split'],r['arm'],r['seed'],r['neg'],r['init'])==(split,arm,seed,neg,digest)
        if p!=.5: np.testing.assert_array_equal(np.load(d/'train_neg.npy'),z[neg])
        with np.load(d/'intra.npz') as a:
            for t in a.files: np.testing.assert_array_equal(a[t],data[t,t[0]+'_'+t[0],t].edge_index.numpy())
        h=pd.read_csv(d/'history.csv');assert np.isfinite(h.values).all()
        assert len(h)==min(200,r['best_epoch']+20) and h.val_loss.argmin()+1==r['best_epoch']
        model.load_state_dict(torch.load(d/'best.pt',map_location='cpu'))
        x=scores(model,data);np.testing.assert_array_equal(x,np.load(d/'scores.npy'))
        with torch.no_grad():
            emb=model.encode(data)
            val=loss(*(model.decode(emb,torch.as_tensor(z[k]).long()) for k in ['V','VN'])).item()
        assert abs(val-r['best_loss'])<1e-6 and abs(val-h.val_loss.min())<1e-6
        stat=standard(x,z);assert abs(stat['auc']-r['test_auc'])<1e-12
        fixed,ap=metrics(x,qs[0]);res=x-x.mean(0)-x.mean(1)[:,None]+x.mean()
        check=sum(len(x[a])*average_precision_score(np.r_[np.ones(len(x[a])),np.zeros(len(x[b]))],np.r_[x[a],x[b]]) for a,b in qs[0])/len(z['E'])
        assert abs(ap-check)<1e-12
        yield dict(split=split,seed=seed,dropout=p,validation_loss=val,best_epoch=r['best_epoch'],auc=stat['auc'],ap=stat['ap'],f1=stat['f1'],fixed=fixed,fixed_ap=ap,species=metrics(x,qs[1])[0],degree=metrics(x,qs[2])[0],residual=metrics(res,qs[0])[0],stress_pct=100*x.mean(0).var()/x.var())


if __name__=='__main__':
    runs=pd.DataFrame(row for job in jobs for row in evaluate(*job))
    keys=['split','seed','dropout']
    assert len(runs)==99 and not runs.duplicated(keys).any()
    previous=pd.read_csv(folders[.1]/'paired_runs.csv')
    pd.testing.assert_frame_equal(runs[runs.dropout!=.3].set_index(keys).sort_index(),previous.set_index(keys).sort_index(),atol=1e-12,rtol=0)
    out.mkdir(exist_ok=True)
    runs.to_csv(out/'paired_runs.csv',index=False)
    folds=runs[runs.split!='primary'].drop(columns='seed').groupby(['split','dropout']).mean()
    folds.to_csv(out/'folds.csv')
    rows=[];summary=[]
    for group,df in [('primary',runs[runs.split=='primary'].set_index(['seed','dropout']).drop(columns='split')),('cv',folds)]:
        for metric in df.columns:
            table=df[metric].unstack('dropout')
            assert not table.isna().any().any()
            row=dict(group=group,metric=metric)
            for rate,v in table.items():
                tag=f'0{int(rate*10)}'
                row['mean_'+tag]=v.mean();row['sd_'+tag]=v.std()
            summary.append(row)
            for a,b in combinations(table.columns,2):
                diff=(table[a]-table[b]).round(12)
                rows.append(dict(group=group,metric=metric,a=a,b=b,delta_a_minus_b=diff.mean(),higher=(diff>0).sum(),lower=(diff<0).sum(),ties=(diff==0).sum(),p=signed_rank(diff) if group=='cv' else np.nan))
    stats=pd.DataFrame(summary);stats.to_csv(out/'summary.csv',index=False)
    pairs=pd.DataFrame(rows);pairs.to_csv(out/'pairwise.csv',index=False)
    print(stats.round(6).to_string(index=False))
    print(pairs.query('group=="cv" and metric in ["validation_loss","auc","fixed","fixed_ap","ap"]').round(6).to_string(index=False))
