from runner import root,graph,run,seeds,np,torch,ProcessPoolExecutor
from scipy.sparse import coo_matrix
from scipy.optimize import linprog
import sys
arms=['CW','ARN','Full','Cosine',*[f'{a}{i}' for a in ('Random','Degree') for i in range(3)]]

def controls(f):
    split=f'cv/{f:02}';p=root/split;p.mkdir(exist_ok=True,parents=True);edges={}
    with np.load(graph/split/'graph.npz') as g,np.load(graph/split/'cw.npz') as w:
        a=g['adj'];cw=w['cw'];cut=g['cut']
        for j,(t,i,b) in enumerate(zip(('lnc','mi','stress'),cut,cut[1:])):
            e=np.array(np.nonzero(a[i:b,i:b]));n=b-i;ref=np.flatnonzero(cw[i:b,i:b][tuple(e)]);m=len(ref)
            x=torch.nn.functional.normalize(torch.tensor(g[t]).float(),dim=1);cos=(x[e[0]]*x[e[1]]).sum(1).numpy()
            picks={'Full':np.arange(e.shape[1]),'CW':ref,'Cosine':np.lexsort((np.random.default_rng(15000+j).random(len(cos)),-cos))[:m]}
            target=np.concatenate([np.bincount(row[ref],minlength=n) for row in e]);ok=np.flatnonzero((target[e[0]]>0)&(target[n+e[1]]>0))
            A=coo_matrix((np.ones(len(ok)*2),(np.r_[e[0,ok],n+e[1,ok]],np.tile(np.arange(len(ok)),2))),shape=(2*n,len(ok)))
            for k in range(3):
                rng=np.random.default_rng(70000+100*f+10*j+k);picks[f'Random{k}']=rng.choice(e.shape[1],m,replace=False)
                sol=linprog(rng.random(len(ok)),A_eq=A,b_eq=target,bounds=(0,1),method='highs');assert sol.success
                ix=ok[sol.x>.5];assert all(np.array_equal(np.bincount(row[ix],minlength=n),np.bincount(row[ref],minlength=n)) for row in e);picks[f'Degree{k}']=ix
            for name,idx in picks.items():
                assert name=='Full' or len(set(idx))==m
                edges[f'{name}_{j}']=e[:,np.sort(idx)]
    dest=p/'arms.npz'
    if dest.exists():
        with np.load(dest) as old:
            for key,v in edges.items():np.testing.assert_array_equal(v,old[key])
    else:np.savez_compressed(dest,**edges)
    return split
if __name__=='__main__':
    jobs=[(arm,s,split) for split in map(controls,range(1,11)) for s in seeds for arm in arms];assert len(jobs)==300
    with ProcessPoolExecutor(max_workers=int(sys.argv[1])) as pool:list(pool.map(run,jobs))
