"""Replay saved checkpoints and compare fold-first means against v5.4 CW-HGT."""
from compact import build, count, configs, out, root, seeds, splits, torch, json
from runner import scores
from extended_report import np, pd, standard, groups, metrics, sp, signed_rank
from sklearn.metrics import average_precision_score


def replay(seed,split,params,*,gpu_dir=None,make=build,reference_edges=None):
    _,ref,split0,mask,_,_,_=build('CW',seed,split)
    for name in params.index:
        m,data,z,features,digest,neg,criterion=make(name,seed,split)
        path=(gpu_dir or (root if name=='CW' else out))/split/f'{name}_{seed}'
        r=json.loads((path/'run.json').read_text())
        assert (r['arm'],r['split'],r['seed'],r['init'],r['neg'])==(name,split,seed,digest,neg)
        assert count(m)==params.at[name,'parameters']
        for t in mask:assert torch.equal(features[t],mask[t])
        for e in data.edge_types:
            expected=ref[e].edge_index
            if reference_edges is not None and e[0]==e[2]:
                expected=reference_edges[name][e[0]]
            assert torch.equal(data[e].edge_index,expected)
        for k in z:np.testing.assert_array_equal(z[k],split0[k])
        if name!='CW':np.testing.assert_array_equal(np.load(path/'train_neg.npy'),z[neg])
        with np.load(path/'intra.npz') as g:
            for t in g.files:np.testing.assert_array_equal(g[t],data[t,t[0]+'_'+t[0],t].edge_index.numpy())
        h=pd.read_csv(path/'history.csv')
        assert len(h)==r['epochs']==min(200,r['best_epoch']+20) and h.val_loss.argmin()+1==r['best_epoch']
        assert np.isfinite(h.values).all()
        m.load_state_dict(torch.load(path/'best.pt',map_location='cpu'))
        device='cuda' if gpu_dir else 'cpu'
        if gpu_dir:
            assert r['device']=='cuda:0' and r['gpu']==torch.cuda.get_device_name()
            assert r['parameters']==count(m) and r['dropout']==[l.drop.p for l in m.hgts.gcs]
            m.to(device);data=data.to(device)
        x=np.load(path/'scores.npy')
        replayed=scores(m,data)
        if gpu_dir:np.testing.assert_allclose(replayed,x,rtol=1e-5,atol=1e-5)
        else:np.testing.assert_array_equal(replayed,x)
        with torch.no_grad():
            emb=m.encode(data)
            val=criterion(*(m.decode(emb,torch.as_tensor(z[k],device=device).long()) for k in ['V','VN'])).item()
        assert abs(val-r['best_loss'])<(1e-5 if gpu_dir else 1e-6) and abs(r['best_loss']-h.val_loss.min())<1e-6
        val=r['best_loss']
        stat=standard(x,z);assert abs(stat.pop('auc')-r['test_auc'])<1e-12
        qs=[list(groups(z['E'],z['pool'],g)) for g in (np.zeros(len(sp)),sp,np.bincount(z['T'][:,0],minlength=len(sp)))]
        fixed,ap=metrics(x,qs[0]);res=x-x.mean(0)-x.mean(1)[:,None]+x.mean()
        check=sum(len(x[a])*average_precision_score(np.r_[np.ones(len(x[a])),np.zeros(len(x[b]))],np.r_[x[a],x[b]]) for a,b in qs[0])/len(z['E'])
        assert abs(ap-check)<1e-12
        yield dict(split=split,seed=seed,model=name,validation_loss=val,best_epoch=r['best_epoch'],auc=r['test_auc'],ap=stat['ap'],f1=stat['f1'],fixed=fixed,fixed_ap=ap,species=metrics(x,qs[1])[0],degree=metrics(x,qs[2])[0],residual=metrics(res,qs[0])[0],stress_pct=100*x.mean(0).var()/x.var())


if __name__=='__main__':
    params=pd.read_csv(out/'parameters.csv').set_index('model')
    runs=pd.DataFrame(row for split in splits for seed in seeds for row in replay(seed,split,params))
    assert len(runs)==264 and not runs.duplicated(['split','model','seed']).any()
    original=pd.read_csv(root/'dropout_comparison/paired_runs.csv').query('dropout==0.5').drop(columns='dropout')
    def index(df):return df.set_index(['split','seed']).sort_index()
    pd.testing.assert_frame_equal(index(runs.query('model=="CW"').drop(columns='model')),index(original),atol=1e-12,rtol=0)
    runs.to_csv(out/'runs.csv',index=False)
    folds=runs.query('split!="primary"').drop(columns='seed').groupby(['split','model']).mean()
    folds.to_csv(out/'folds.csv')
    tables=[];pairs=[]
    for group,df in [('primary',runs.query('split=="primary"').drop(columns='split').set_index(['seed','model'])),('cv',folds)]:
        means=df.groupby('model').mean();sd=df.groupby('model').std().add_suffix('_sd')
        table=params.join(means).join(sd);table.insert(0,'group',group);tables.append(table)
        print(group,table.iloc[:,:16].round(5).to_string())
        for metric in df.columns:
            values=df[metric].unstack('model')
            for model in configs:
                if model=='CW':continue
                diff=(values[model]-values.CW).round(12)
                pairs.append(dict(group=group,model=model,metric=metric,delta=diff.mean(),higher=(diff>0).sum(),lower=(diff<0).sum(),ties=(diff==0).sum(),p=signed_rank(diff) if group=='cv' else np.nan))
    pd.concat(tables).to_csv(out/'summary.csv')
    pd.DataFrame(pairs).to_csv(out/'paired.csv',index=False)
    print('Verified',len(runs),'runs')
