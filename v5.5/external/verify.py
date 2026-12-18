"""Reload local checkpoints, including the forest, and replay all scores."""
from fit import jobs,root,load,inputs,propagate,Predictor,torch,np,json,joblib,graph
import hashlib,sys,platform,importlib.metadata as meta
import pandas as pd

rows=[]
for split,name,seed in jobs:
    p=root/'results'/split/name/f'seed{seed}'
    if not (p/'result.json').exists() and '--partial' in sys.argv:continue
    r=json.loads((p/'result.json').read_text());saved=load(p/'predictions.npz')
    if seed:
        h=pd.read_csv(p/'history.csv');assert np.isfinite(h.values).all()
        assert len(h)==r['epochs']==min(200,r['best_epoch']+20) and h.validation_loss.argmin()+1==r['best_epoch']
        pred=Predictor(split,name,seed);pred.model.load_state_dict(torch.load(p/'best.pt',map_location='cpu',weights_only=True));pred.model.eval()
        if name=='GCLMTP-RF':pred.rf=joblib.load(p/'best_rf.joblib')
        with torch.no_grad():
            np.testing.assert_allclose([pred.validation(),h.validation_loss.min()],r['best_loss'],atol=1e-7,rtol=0)
            check=pred.predict()
    else:
        g,z,l,s,x,a,idx,y=inputs(split);u=propagate(g,a,l,s);old=load(p/'propagation.npz')
        for k in u:np.testing.assert_array_equal(u[k],old[k])
        assert np.abs(.3*u['transition']@u['stationary']+.7*u['p0']-u['stationary']).sum(0).max()<1e-6
        X=u['full_scores'];check=dict(full_scores=X,probabilities=X,val_scores=X[tuple(saved['val_pairs'].T)],test_scores=X[tuple(saved['test_pairs'].T)])
    err=max(float(abs(check[k]-saved[k]).max()) for k in check);assert err<1e-6
    rows.append(dict(split=split,model=name,seed=seed,max_error=err))
print(len(rows),'reloaded; maximum error',max(r['max_error'] for r in rows))
if '--partial' not in sys.argv:
    assert len(rows)==90
    pd.DataFrame(rows).to_csv(root/'reloaded.csv',index=False)
    (root/'versions.json').write_text(json.dumps(dict(python=platform.python_version(),**{k:meta.version(k) for k in ['numpy','torch','dgl','torch-geometric','scikit-learn','pandas','scipy','joblib']}),indent=2))
    files=[p for p in (root/'results').rglob('*') if p.is_file()]+list(root.glob('*.py'))+list((root/'adapted').glob('*.py'))
    files.extend(graph/split/f for split in set(t[0] for t in jobs) for f in ('graph.npz','split.npz'))
    pd.DataFrame([dict(file=p.relative_to(root.parent).as_posix(),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(files)]).to_csv(root/'hashes.csv',index=False)
