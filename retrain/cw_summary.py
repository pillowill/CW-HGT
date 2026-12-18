"""Summarize elapsed times, retaining seed-wise measurements and device differences."""
from cv_report import root,np,pd,json
out=root/'value';pre=pd.read_csv(out/'pre.csv');assert list(pre.fold)==list(range(1,11))
np.testing.assert_allclose(pre.louvain_s+pre.walk_s,pre.CW)
rows=[];ref=pd.read_csv(root/'cv/runs.csv').query('fold==1').set_index(['arm','seed'])
for p in sorted((out/'timings').glob('*.json')):
    r=json.loads(p.read_text());a=r['method'];dev=r['device'];s=r['seed'];times=r.pop('epoch_seconds');x=np.load(p.with_suffix('.npy'))
    assert p.stem==f'{dev}_{a}_{s}' and x.shape==(157,46) and np.isfinite(x).all()
    assert len(times)==r['epochs']==min(200,r['best_epoch']+20) and min(times)>0 and sum(times)<=r['total_s']
    np.testing.assert_allclose(np.mean(times[1:])*1000,r['epoch_ms']);assert r['infer_ms']>0 and r['total_edges']==r['sim']+2134
    if dev=='cpu':assert r['vs_cpu_max_diff']==0 and r['epochs']==ref.loc[(a,s),'epochs']
    else:assert dev=='cuda' and r['gpu_MiB']>0
    add=0 if a=='Full' else pre['CW' if a=='ARN' else a].mean();r['pre_s']=pre.graph_s.mean()+add;r['with_pre_s']=r['pre_s']+r['total_s'];r['fold1_pre_s']=pre.graph_s.iloc[0]+(0 if a=='Full' else pre['CW' if a=='ARN' else a].iloc[0]);r['with_fold1_pre_s']=r['fold1_pre_s']+r['total_s']
    # Matched controls are conditional on CW's budgets or exact degrees.
    r['with_budget_s']=r['with_pre_s']+(pre.CW.mean() if a in ['Degree0','Random0','Cosine'] else 0)
    rows.append(r)
t=pd.DataFrame(rows);assert len(t)==36 and not t.duplicated(['device','method','seed']).any() and (t.groupby(['device','method']).size()==3).all()
t.to_csv(out/'compute.csv',index=False);b=t.groupby(['device','method']);res=b.mean().drop(columns='seed').join(b[['epoch_ms','total_s','infer_ms','gpu_MiB']].std().add_suffix('_sd'));res.to_csv(out/'cost_summary.csv');print(res[['epoch_ms','infer_ms','epochs','total_s','with_pre_s','with_fold1_pre_s','gpu_MiB','epoch_ms_sd']].round(3).to_string());print('max GPU difference vs saved CPU scores',t.vs_cpu_max_diff.max())
for dev in ['cpu','cuda']:
    a=res.loc[dev];print(dev,'reductions %',((1-a.loc['CW']/a.loc['Full'])*100)[['epoch_ms','infer_ms','total_s','with_pre_s','gpu_MiB']].round(2).to_dict());print('CW additional prep in amortized epochs',pre.CW.mean()*1000/(a.loc['Full','epoch_ms']-a.loc['CW','epoch_ms']))
