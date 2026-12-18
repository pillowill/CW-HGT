"""Re-evaluate the exploratory conditional walk with RNG-independent context labels."""
import hashlib
from pathlib import Path
import numpy as np
import torch
from runner import root,graph,setup,run,seeds,tr,ProcessPoolExecutor
from causal_core import walk_sequence,build_walk_adjacency

out=root/'finalization/conditional_independent'

def variant(arm,seed,split):
    assert arm=='Conditional' and split=='primary'
    m,data,z,features,init=setup('CW',seed,split)
    with np.load(graph/split/'graph.npz') as g,np.load(graph/split/'cw.npz') as c:
        a=g['adj'];labels=c['labels'];mask=np.random.RandomState(seed).randint(1,3,len(labels))==1
    contexts=np.random.RandomState(seed+104729).randint(1,3,len(labels))
    assert not np.array_equal(mask,contexts==1)
    tab={i:np.flatnonzero(row) for i,row in enumerate(a)}
    paths=[walk_sequence(i,tab,labels,contexts,4.,3.,5,smoothing=1.,weight_mode='inverse_conditional',selection='greedy') for i in tab]
    w=build_walk_adjacency(paths,a);assert (w<=a).all()
    for t,i,j in zip(tr.mod.TYPES,[0,157,564],[157,564,610]):
        data[t,t[0]+'_'+t[0],t].edge_index=torch.as_tensor(np.array(np.nonzero(w[i:j,i:j])),dtype=torch.long)
    neg='A0';criterion=tr.loss
    return m,data,z,features,init,neg,criterion

def train(job):run(job,variant,output_root=out,device='cuda')

if __name__=='__main__':
    out.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:list(pool.map(train,[('Conditional',seed,'primary') for seed in seeds]))
