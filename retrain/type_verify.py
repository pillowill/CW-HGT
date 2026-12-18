"""Replay and check each layer against both original normalization branches."""
from type_arn import jobs,variant,root,setup,torch,np,tr,scope
from runner import scores,json,hashlib,csv
out=root/'type_arn';out.mkdir(exist_ok=True)
rows=[]
for arm,seed,split in jobs:
    d=root/'extended'/split/f'{arm}_{seed}';ref=root/split/f'CW_{seed}'
    m,data,z,feat,digest,neg,loss=variant(arm,seed,split)
    base,other,_,masked,digest0=setup('CW',seed,split)
    info=json.loads((d/'run.json').read_text());assert info['init']==digest==digest0==json.loads((ref/'run.json').read_text())['init']
    assert (info['arm'],info['seed'],info['split'],info['neg'])==(arm,seed,split,neg)
    assert all(torch.equal(feat[t],masked[t]) for t in tr.mod.TYPES)
    assert all(torch.equal(data[e].edge_index,other[e].edge_index) for e in tr.mod.REL)
    with np.load(ref/'intra.npz') as a,np.load(d/'intra.npz') as b:
        for t in tr.mod.TYPES:np.testing.assert_array_equal(a[t],b[t])
    np.testing.assert_array_equal(np.load(d/'train_neg.npy'),z['A0' if split=='primary' else 'A2'])
    state=torch.load(d/'best.pt',weights_only=True,map_location='cpu');m.load_state_dict(state);base.load_state_dict(state);m.eval();base.eval()
    calls=[]
    def compare(layer,args,result):
        old=base.hgts.gcs[len(calls)];old.active_mean=False;fixed=old(*args);old.active_mean=True;active=old(*args)
        for t,key in zip(tr.mod.TYPES,'LMS'):
            assert torch.equal(result[t],(active if key in arm else fixed)[t])
        calls.append(1)
    hooks=[layer.register_forward_hook(compare) for layer in m.hgts.gcs]
    with torch.no_grad():
        h=m.encode(data);val=loss(*(m.decode(h,torch.as_tensor(z[k]).long()) for k in ('V','VN'))).item()
    assert len(calls)==5 and abs(val-info['best_loss'])<1e-6
    for hk in hooks:hk.remove()
    x=scores(m,data);np.testing.assert_array_equal(x,np.load(d/'scores.npy'))
    rows.append([split,arm,seed,hashlib.sha256((d/'best.pt').read_bytes()).hexdigest(),hashlib.sha256((d/'scores.npy').read_bytes()).hexdigest(),val])
with (out/'verified.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['split','arm','seed','checkpoint_sha256','scores_sha256','validation_loss']);w.writerows(rows)
print(len(rows),'models verified: masked features, graph, negatives, initialization, 5 layers, loss, scores')
