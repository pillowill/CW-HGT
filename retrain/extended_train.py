"""Controlled sampling, ablations and held-out evaluations on frozen graph610."""
from runner import run,setup,graph,root,torch,tr,np,seeds,ProcessPoolExecutor,sys
from causal_core import walk_sequence,build_walk_adjacency
from remaining import causal_bootstrap_weights
from torch.nn import functional as F
walks=['RW','N2V','Uniform','Conditional']
primary=walks+[a+'Dot' for a in walks+['CW','Full']]+['no'+r for r in ('LL','MM','SS','LM','MS')]+[a+str(k) for k in (5,10) for a in ['CW','RW','N2V']]+['CB']
loso=[f'loso/{i:02}' for i in range(1,9)]
grouped=['cold_lnc','cold_stress','multi']+loso
jobs=[(a,s,f'cv/{f:02}') for f in range(1,11) for s in seeds for a in ('RandomNeg','Permuted')]+[(a,s,'primary') for a in primary for s in seeds]+[(a,s,d) for d in grouped for a in (['CW','CB'] if d in loso else ['CW']) for s in seeds]
assert len(set(jobs))==len(jobs)==183

def variant(arm,seed,split):
    method=arm.removesuffix('Dot').rstrip('105');m,data,z,feat,init=setup('Full' if method=='Full' else 'CW',seed,split)
    if method in walks:
        with np.load(graph/split/'graph.npz') as g,np.load(graph/split/'cw.npz') as c:
            a=g['adj'];cut=g['cut'];lab=c['labels']
        tab={i:np.flatnonzero(row) for i,row in enumerate(a)};rng=np.random.default_rng(seed)
        # Separate conditional states from the feature mask drawn with seed.
        context_seed = seed + 104729 if method == 'Conditional' else seed
        ctx=np.random.RandomState(context_seed).randint(1,3,len(a))
        pq=(1.,1.) if method=='RW' else (4.,3.)
        paths=[walk_sequence(i,tab,lab,ctx,*pq,5,smoothing=1.,weight_mode='inverse_conditional' if method=='Conditional' else 'uniform',selection='prob' if method in ('RW','N2V') else 'greedy',rng=rng) for i in tab]
        w=build_walk_adjacency(paths,a);assert (w<=a).all()
        for t,i,b in zip(tr.mod.TYPES,cut,cut[1:]):data[t,t[0]+'_'+t[0],t].edge_index=torch.as_tensor(np.array(np.nonzero(w[i:b,i:b])),dtype=torch.long)
    if arm.startswith('no'):
        for e in tr.mod.REL:
            if e[1].replace('_','').upper() in (arm[2:],arm[2:][::-1]):data[e].edge_index=data[e].edge_index[:,:0]
    if arm.endswith('Dot'):m.decode=lambda h,i:(h['lnc'][i[:,0]]*h['stress'][i[:,1]]).sum(1)
    neg='A0';k=10 if arm.endswith('10') else 5 if arm.endswith('5') else 1
    if k>1:neg='ratio';z[neg]=z['train10'][:k*len(z['T'])]
    if arm=='Permuted':
        rng=np.random.default_rng(61100+int(split.split('/')[1]));neg='permuted'
        for _ in range(10000):
            z[neg]=rng.permutation(z['A2'])
            if np.all(z[neg][:,0]!=z['T'][:,0]):break
        else:raise ValueError('No derangement')
    if k==1 and arm!='CB':criterion=tr.loss
    else:
        wp,wn=[torch.tensor(t).float() for t in causal_bootstrap_weights(z['T'],z[neg])] if arm=='CB' else (torch.ones(len(z['T'])),torch.ones(len(z[neg])))
        def criterion(a,b):
            bce=F.binary_cross_entropy_with_logits(torch.cat([a,b]),torch.cat([torch.ones_like(a),torch.zeros_like(b)]),weight=torch.cat([wp,wn]))
            margin=((1-a[:,None]+b.reshape(-1,k)).relu()*(wp[:,None]+wn.reshape(-1,k))*.5).mean()
            return .5*(bce+margin)
    return m,data,z,feat,init,neg,criterion

def train(job):run(job,variant)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=int(sys.argv[1])) as pool:list(pool.map(train,jobs))
