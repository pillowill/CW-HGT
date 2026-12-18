"""Load one frozen split as PyG data. No training, full label matrix or old size constants."""
from pathlib import Path
import numpy as np
import torch
from torch_geometric.data import HeteroData

TYPES=('lnc','mi','stress')

def load_graph(split='primary',walk=True):
    folder=Path(__file__).resolve().parent/split
    data=HeteroData()
    with np.load(folder/'graph.npz') as g:
        cut=g['cut'];a=g['adj']
        for t in TYPES:data[t].x=torch.as_tensor(g[t],dtype=torch.float32)
    if walk:
        with np.load(folder/'cw.npz') as c:a=c['cw']
    for i,t in enumerate(TYPES):
        for j,u in enumerate(TYPES):
            block=a[cut[i]:cut[i+1],cut[j]:cut[j+1]]
            e=np.array(np.nonzero(block)) if i<=j else np.array(np.nonzero(block.T))[::-1].copy()
            data[t,t[0]+'_'+u[0],u].edge_index=torch.as_tensor(e,dtype=torch.long)
    with np.load(folder/'split.npz') as z:part={k:z[k] for k in z.files}
    assert np.array_equal(data['lnc','l_s','stress'].edge_index.T.numpy(),part['T'])
    return data,part
