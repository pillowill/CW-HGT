from extended_train import jobs,variant,graph,root,torch,np,tr
import arn_sampling
from runner import scores
import json,hashlib,csv,sys
from pathlib import Path
out=root/'extended'

def verify(job):
    arm,seed,split=job;d=out/split/f'{arm}_{seed}'
    r=json.loads((d/'run.json').read_text());assert (r['split'],r['arm'],r['seed'])==(split,arm,seed)
    prepare=arn_sampling.variant if arm=='ARNRandomNeg' else variant
    m,data,z,feat,init,neg,criterion=prepare(*job);assert neg==r['neg'] and init==r['init']
    anchor=root/('primary' if not split.startswith('cv/') else split)/f'CW_{seed}'
    assert init==json.loads((anchor/'run.json').read_text())['init']
    np.testing.assert_array_equal(np.load(d/'train_neg.npy'),z[neg]);assert np.array_equal(data['lnc','l_s','stress'].edge_index.T.numpy(),z['T'])
    with np.load(d/'intra.npz') as v:
        for t in tr.mod.TYPES:np.testing.assert_array_equal(v[t],data[t,t[0]+'_'+t[0],t].edge_index.numpy())
    if split.startswith('cv/'):
        with np.load(anchor/'intra.npz') as a,np.load(d/'intra.npz') as b:
            for t in a.files:np.testing.assert_array_equal(a[t],b[t])
        if arm=='Permuted':assert set(map(tuple,z['A2']))==set(map(tuple,z[neg])) and (z['T'][:,0]!=z[neg][:,0]).all()
        else:assert neg=='A0'
    if arm.startswith('no'):
        keep=json.loads((anchor/'run.json').read_text());expected=arm[2:];assert {k.replace('_','').upper() for k,n in r['edge_counts'].items() if not n}=={expected,expected[::-1]}
    if split=='primary' and arm.rstrip('105').removesuffix('Dot') in ['RW','N2V','Uniform','Conditional','CW','Full']:
        name=arm.rstrip('105').removesuffix('Dot');ref=(root if name in ('CW','Full') else out)/'primary'/f'{name}_{seed}'
        with np.load(ref/'intra.npz') as a,np.load(d/'intra.npz') as b:
            for t in a.files:np.testing.assert_array_equal(a[t],b[t])
    m.load_state_dict(torch.load(d/'best.pt',map_location='cpu',weights_only=True));m.eval()
    with torch.no_grad():
        h=m.encode(data);v,w=[m.decode(h,torch.as_tensor(z[k]).long()) for k in ('V','VN')];assert abs(tr.loss(v,w).item()-r['best_loss'])<1e-6
    x=scores(m,data);np.testing.assert_array_equal(x,np.load(d/'scores.npy'));assert abs(tr.auc(x[tuple(z['E'].T)],x[tuple(z['EN'].T)])-r['test_auc'])<1e-12
    return [split,arm,seed,hashlib.sha256((d/'best.pt').read_bytes()).hexdigest()]

if __name__=='__main__':
    work=jobs+arn_sampling.jobs;assert len(work)==len(set(work))==213
    if len(sys.argv)>1:work=[j for j in work if j[2].split('/')[0] in sys.argv[1:]]
    checked=[]
    for job in work:
        checked.append(verify(job))
        if len(checked)%30==0:print(len(checked),flush=True)
    with (out/('verified_'+('_'.join(sys.argv[1:]) or 'all')+'.csv')).open('w',newline='') as fp:
        writer=csv.writer(fp);writer.writerow(['split','arm','seed','sha256']);writer.writerows(checked)
    print('verified',len(checked))
