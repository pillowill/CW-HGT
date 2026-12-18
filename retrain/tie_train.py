from runner import setup,run,root,seeds,tr,torch,np,ProcessPoolExecutor
from tie_graph import out,inputs
from causal_core import community_frequency_weights,transition_scores
jobs=[('TieCos',seed,f'cv/{f:02}') for f in range(1,11) for seed in seeds]

def reference(f):
    a,lab,t,sim,_=inputs(f);tab={i:np.flatnonzero(row) for i,row in enumerate(a)};b=a.copy();b[t[:,None]==t]=0
    weights={i:community_frequency_weights(ns,lab[ns],2.) for i,ns in tab.items()}
    for u in tab:
        prev=None
        for _ in range(4):
            ns,score=transition_scores(tab,4.,3.,weights[u],prev);choices=[v for v,s in zip(ns,score) if s==score.max()];v=choices[0]
            if t[u]==t[v]:v=max((j for j in choices if t[j]==t[u]),key=lambda j:sim[u,j]);b[u,v]=1
            prev,u=u,v
    np.testing.assert_array_equal(b,np.load(out/f'{f:02}.npy'))

def variant(arm,seed,split):
    assert arm=='TieCos';m,data,z,feat,digest=setup('CW',seed,split);a=np.load(out/(split[-2:]+'.npy'))
    for t,i,b in zip(tr.mod.TYPES,[0,157,564],[157,564,610]):data[t,t[0]+'_'+t[0],t].edge_index=torch.as_tensor(np.array(np.nonzero(a[i:b,i:b]))).long()
    return m,data,z,feat,digest,'A2',tr.loss

def train(job):run(job,variant)
if __name__=='__main__':
    for f in range(1,11):reference(f)
    print('10 graphs verified against causal_core',flush=True)
    with ProcessPoolExecutor(max_workers=8) as pool:list(pool.map(train,jobs))
