from tie_train import jobs,variant,setup,tr,torch,root,np,out
from runner import json,hashlib,csv,scores
import pandas as pd
records=[]
for arm,seed,split in jobs:
    p=root/'extended'/split/f'{arm}_{seed}';info=json.loads((p/'run.json').read_text());m,data,z,feat,init,neg,criterion=variant(arm,seed,split);_,base,_,f0,initial=setup('CW',seed,split)
    assert init==initial==info['init']==json.loads((root/split/f'CW_{seed}'/'run.json').read_text())['init'] and neg=='A2'
    assert all(torch.equal(feat[t],f0[t]) for t in tr.mod.TYPES) and not any(l.active_mean for l in m.hgts.gcs)
    for e in tr.mod.REL:
        if e[0]!=e[2]:assert torch.equal(data[e].edge_index,base[e].edge_index)
    np.testing.assert_array_equal(np.load(p/'train_neg.npy'),z['A2'])
    with np.load(p/'intra.npz') as h:
        for t in tr.mod.TYPES:np.testing.assert_array_equal(h[t],data[t,t[0]+'_'+t[0],t].edge_index.numpy())
    m.load_state_dict(torch.load(p/'best.pt',weights_only=True,map_location='cpu'));m.eval()
    with torch.no_grad():
        H=m.encode(data);v=criterion(*(m.decode(H,torch.as_tensor(z[k]).long()) for k in ['V','VN'])).item()
    assert abs(v-info['best_loss'])<1e-6;np.testing.assert_array_equal(scores(m,data),np.load(p/'scores.npy'))
    records.append(dict(split=split,seed=seed,validation=v,checkpoint=hashlib.sha256((p/'best.pt').read_bytes()).hexdigest(),scores=hashlib.sha256((p/'scores.npy').read_bytes()).hexdigest()))
assert len(records)==30;pd.DataFrame(records).to_csv(out/'verified.csv',index=False)
old=pd.read_csv(root/'cv/runs.csv').query('arm=="CW"');new=pd.read_csv(out/'runs.csv').query('method=="CW"');both=old.merge(new,on=['fold','method','seed'],validate='one_to_one');assert len(both)==30
for k in ['standard','fixed','fixed_ap','species','degree','residual','abs_corr','stress_pct']:np.testing.assert_allclose(both[k+'_x'],both[k+'_y'],atol=1e-12,rtol=0)
print('30 new models and 30 baseline rows verified')
