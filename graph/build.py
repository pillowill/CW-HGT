"""Build training-only LMS and CW graphs. No model fitting."""
from pathlib import Path
from collections import Counter
import csv,sys,argparse,tempfile
import numpy as np,torch
from scipy.sparse import csr_matrix
root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output',type=Path,help='Keep rebuilt files in a new directory')
out=parser.parse_args().output
if out is None:
    temp=tempfile.TemporaryDirectory()
    out=Path(temp.name)
else:
    out.mkdir(parents=True,exist_ok=False)
src=root.parent/'pnc_input';project=root.parent
code=project/'code'
sys.path.insert(1,str(code))
import windows_sknetwork_compat as compat
compat.install()
from sknetwork.clustering import Louvain
from causal_core import walk_sequence,encode_labels,build_walk_adjacency

def negatives(pairs, keep_axis, n_lnc, n_stress, used, rng):
    """Match the held-node frequency of positives, with unique unobserved pairs."""
    counts=Counter(int(p[keep_axis]) for p in pairs);result=[]
    for anchor,count in sorted(counts.items()):
        candidates=[(anchor,v) if keep_axis==0 else (v,anchor)
            for v in range(n_stress if keep_axis==0 else n_lnc)]
        candidates=[p for p in candidates if p not in used]
        if len(candidates)<count:raise ValueError('Insufficient conditional negative candidates')
        selected=rng.choice(len(candidates),count,replace=False)
        result.extend(candidates[i] for i in selected)
    result=np.asarray(result,dtype=np.int64).reshape(-1,2)
    used.update(map(tuple,result));return result


torch.set_num_threads(1)
def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(name,rows):
    with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def save(path,**fields):np.savez_compressed(path,**fields)
def pairs(a):return set(map(tuple,a))
def arr(ps):return np.array(sorted(ps),dtype=np.int64).reshape(-1,2)
nodes={r['ID']:r for r in read(src/'nodes.csv')};stress=read(src/'stress.csv');meta=[];features={};keys=[];maps=[];knn={};cosines={}
for t,kind in enumerate(('lnc','mi','stress')):
    z=np.load((src if t<2 else root)/(kind+'.npz'));ids=z['ids'].tolist();x=z['features'];keys.append(ids);features[kind]=x;maps.append({s:i for i,s in enumerate(ids)})
    if t==2:
        assert ids==[r['胁迫ID'] for r in stress] and z['names'].tolist()==[r['胁迫'] for r in stress]
    for i,k in enumerate(ids):
        meta.append(dict(global_id=len(meta),type=kind,local_id=i,key=k,name=nodes[k]['名称'] if t<2 else z['names'][i],species=nodes[k]['物种'] if t<2 else ''))
    y=torch.nn.functional.normalize(torch.tensor(x).float(),dim=1)
    similarity=y@y.T
    cosines[kind]=similarity.numpy().copy()
    similarity.fill_diagonal_(-torch.inf)
    neighbors=similarity.topk(15,dim=1).indices.numpy()
    b=np.zeros((len(x),len(x)),np.uint8)
    b[np.arange(len(x))[:,None],neighbors]=1
    knn[kind]=b
write('index',meta);cut=np.cumsum([0]+list(map(len,keys)));assert list(cut)==[0,157,564,610];L,M,S=map(len,keys);sp=np.array([nodes[k]['物种'] for k in keys[0]]);lm=np.zeros((L,M),np.uint8);ls=np.zeros((L,S),np.uint8);ms=np.zeros((M,S),np.uint8)
for r in read(root.parent/'psrna/mi_lnc.csv'):
    l,m=r['lnc_id'],r['mi_id'];assert nodes[l]['物种']==nodes[m]['物种']==r['species'];lm[maps[0][l],maps[1][m]]=1
for i,(kind,mat) in enumerate([('lnc',ls),('mi',ms)]):
    for r in read(src/(kind+'_stress.csv')):
        s=maps[2][r['胁迫ID']];assert stress[s]['胁迫']==r['胁迫'];mat[maps[i][r['ID']],s]=1
assert (lm.sum(),ms.sum(),ls.sum())==(198,689,226)
save(out/'relations.npz',LM=lm,MS=ms,LS_all=ls,LL=knn['lnc'],MM=knn['mi'],SS=knn['stress'],cut=cut,species=sp)
save(out/'cosine.npz',**cosines);save(out/'features.npz',**features)
zeros=np.zeros_like(ls);base=np.block([[knn['lnc'],lm,zeros],[lm.T,knn['mi'],ms],[zeros.T,ms.T,knn['stress']]])
P=np.argwhere(ls);eligible=np.flatnonzero(ls.sum(1));eligibleS=np.flatnonzero(ls.sum(0));universe={(l,s) for l in eligible for s in range(S)}-pairs(P)
blocked={(l,s) for l in range(L) if l not in eligible for s in range(S)}|pairs(P)
summary=[];queries=[]
def build(name,part,seed,axis=None,held=None):
    z={k:np.array(sorted(map(tuple,v)),int) for k,v in zip('TVE',part)};T,V,E=[z[k] for k in 'TVE'];rng=np.random.default_rng(seed);used=set(blocked)
    if axis is not None:
        for k,t in zip(('A0','VN','EN'),'TVE'):z[k]=negatives(z[t],axis,L,S,used,rng)
        z['held']=np.array(held,dtype=int);z['axis']=np.array(axis)
    else:
        by_l={l:list(rng.permutation([s for s in range(S) if (l,s) in universe])) for l in eligible}
        z['A2']=np.array([(l,by_l[l].pop()) for l,s in T]);used.update(pairs(z['A2']))
        bag=rng.permutation(arr(universe-used))
        end=len(T)+len(V)
        z['A0'],z['VN'],z['EN']=bag[:len(T)],bag[len(T):end],bag[end:end+len(E)]
        used.update(pairs(z['A0'])|pairs(z['VN']))
    z['pool']=arr((universe-used)|pairs(z['EN']));a=base.copy();l,s=T.T;a[l,s+L+M]=a[s+L+M,l]=1
    lab=encode_labels(Louvain().fit(csr_matrix(a.astype(float))).labels_);tab={i:np.flatnonzero(row) for i,row in enumerate(a)}
    paths=[walk_sequence(i,tab,lab,np.ones(len(a)),4.,3,5,smoothing=2.,weight_mode='community_frequency',selection='greedy') for i in tab]
    w=build_walk_adjacency(paths,a).astype(np.uint8);cw=a.copy()
    for i,j in zip(cut,cut[1:]):cw[i:j,i:j]=w[i:j,i:j]
    p=out/name;p.mkdir(exist_ok=True,parents=True);save(p/'split.npz',**z);save(p/'graph.npz',adj=a,cut=cut,**features);save(p/'cw.npz',cw=cw,labels=lab)
    def diag(B):
        incoming=np.stack([B[i:j,:].sum(0) for i,j in zip(cut,cut[1:])],1);active=(incoming>0).sum(1)
        return incoming,active
    inc,h=diag(a);ic,hc=diag(cw);counts=np.bincount(T[:,1],minlength=S);ld=np.bincount(T[:,0],minlength=L)
    pool=z['pool'];stats={}
    for mode,groups in [('stress',np.zeros(L,int)),('species',sp),('degree',ld)]:
        total=0;valid=0
        for (s,g),n in sorted(Counter((s,groups[l]) for l,s in E).items()):
            c=int(((pool[:,1]==s)&(groups[pool[:,0]]==g)).sum());total+=n if c else 0;valid+=int(c>0)
            queries.append(dict(split=name,mode=mode,stress=stress[s]['胁迫'],group=g,positives=n,controls=c,defined=int(c>0)))
        stats[mode+'_queries']=valid;stats[mode+'_positives']=total
    summary.append(dict(split=name,negative_seed=seed,held_species=sp[E[0,0]] if name.startswith('loso') else '',train=len(T),val=len(V),test=len(E),train_stresses=(counts>0).sum(),test_unseen_stress=(counts[E[:,1]]==0).sum(),edges=a.sum(),cw_edges=cw.sum(),cw_similarity=cw.sum()-2*(198+689+len(T)),zero_in=(h==0).sum(),cw_zero_in=(hc==0).sum(),cw_isolated=((hc==0)&(cw.sum(1)==0)).sum(),**stats))
order=np.random.default_rng(1000).permutation(P)
folds=np.array_split(order,10)
for f,test in enumerate(folds):
    valid=folds[(f+1)%10];train=arr(pairs(P)-pairs(test)-pairs(valid));build(f'cv/{f+1:02}',[train,valid,test],52001+f)
for j,items in enumerate([eligible,eligibleS]):
    v=np.random.default_rng(1000).permutation(items);group=np.split(v,[int(.8*len(v)),int(.9*len(v))]);build(['cold_lnc','cold_stress'][j],[P[np.isin(P[:,j],g)] for g in group],5000+j,j,group[-1])
for j,species in enumerate(sorted(set(sp))+['multi']):
    axis=int(species=='multi');held=np.flatnonzero(sp==species) if not axis else np.array([i for i,t in enumerate(stress) if t['胁迫'] in {'Salt','Drought','Light'}]);mask=np.isin(P[:,axis],held);rest=np.random.default_rng(1000).permutation(P[~mask]);v=max(1,round(len(rest)*.1));build(f'loso/{j+1:02}' if not axis else 'multi',[rest[v:],rest[:v],P[mask]],5002+j,axis,held)
write('splits',summary);write('queries',queries)
for f in out.rglob('*.npz'):
    name=f.relative_to(out)
    with np.load(f) as new, np.load(root/name) as frozen:
        assert set(new.files)==set(frozen.files),name
        for key in new.files:
            if name.name=='cosine.npz':
                np.testing.assert_allclose(new[key],frozen[key],atol=2e-6,rtol=0)
            else:
                np.testing.assert_array_equal(new[key],frozen[key],err_msg=f'{name}: {key}')
for name in ('index.csv','splits.csv','queries.csv'):
    assert read(out/name)==read(root/name),name
print('Rebuild matches frozen graphs and split tables:',len(summary),'splits')
