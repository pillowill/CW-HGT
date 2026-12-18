"""Independent checks on exported arrays, using NumPy only."""
import csv,hashlib,json
from collections import Counter
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent

def read(f):
    with (root/f).open(encoding='utf-8-sig',newline='') as fp:return list(csv.DictReader(fp))
def load(f):
    with np.load(root/f) as a:return dict(a)
def pairs(a):return set(map(tuple,a))
def check(a,b):np.testing.assert_array_equal(a,b)
r=load('relations.npz');x=load('features.npz');cos=load('cosine.npz');idx=read('index.csv');meta=read('splits.csv');queries=read('queries.csv');sp=r['species'];assert len(idx)==610 and len(meta)==22
lookup={t['key']:int(t['local_id']) for t in idx};assert len(lookup)==610;check(r['cut'],[0,157,564,610]);assert [int(t['global_id']) for t in idx]==list(range(610))
for src,dst,block,path in [('ID','胁迫ID','LS_all','../pnc_input/lnc_stress.csv'),('ID','胁迫ID','MS','../pnc_input/mi_stress.csv'),('lnc_id','mi_id','LM','../psrna/mi_lnc.csv')]:
    assert {(lookup[t[src]],lookup[t[dst]]) for t in read(path)}==pairs(np.argwhere(r[block]))
for i,kind in enumerate(['lnc','mi','stress']):
    lo,hi=r['cut'][i:i+2];data=load('stress.npz' if i==2 else '../pnc_input/'+kind+'.npz');check(data['ids'],[t['key'] for t in idx[lo:hi]]);check(data['features'],x[kind]);check([int(t['local_id']) for t in idx[lo:hi]],np.arange(hi-lo));assert np.isfinite(x[kind]).all()
    if i==2:
        check(data['names'],[t['name'] for t in idx[lo:hi]]);assert hashlib.sha256(x[kind].tobytes()).hexdigest()==json.loads((root/'fasttext.json').read_text())['vector_sha256']
    y=x[kind]/np.linalg.norm(x[kind],axis=1)[:,None];c=y@y.T;np.testing.assert_allclose(cos[kind],c,atol=2e-6);np.fill_diagonal(c,-np.inf);a=r[['LL','MM','SS'][i]];assert np.all(a.sum(1)==15) and not a.diagonal().any();assert np.all(np.where(a,c,np.inf).min(1)+2e-6>=np.where(a,-np.inf,c).max(1))
P=pairs(np.argwhere(r['LS_all']));U={(i,j) for i in set(i for i,j in P) for j in range(46)}-P;assert len(P)==226 and len(U)==6858
coverage={k:Counter() for k in ('cv','loso','val')};zero=[]
for t in meta:
    name=t['split'];g=load(name+'/graph.npz');z=load(name+'/split.npz');cw=load(name+'/cw.npz')['cw'];adj=g['adj'];check(g['cut'],r['cut']);assert not np.any(cw>adj);assert int(cw.sum())==int(t['cw_edges']);assert len(z['T'])==len(z['A0']) and len(z['V'])==len(z['VN']) and len(z['E'])==len(z['EN'])
    for k in x:check(g[k],x[k])
    allpos=np.vstack([z[k] for k in 'TVE']);assert len(allpos)==226 and pairs(allpos)==P and all(len(z[k]) for k in 'TVE');assert [len(z[k]) for k in 'TVE']==[int(t[k]) for k in ('train','val','test')]
    neg=[z['A0'],z['VN'],z['EN']];reserve=[z['A0'],z['VN']]
    if name=='primary':
        check(z['train10'][:len(z['T'])],z['A0']);check(z['test10'][:len(z['E'])],z['EN']);neg=[z['train10'],z['VN'],z['test10']];reserve=neg[:2];assert list(map(len,neg))==[1810,22,230]
    if name.startswith('cv/'):
        coverage['cv'].update(pairs(z['E']));coverage['val'].update(pairs(z['V']));check(z['T'][:,0],z['A2'][:,0]);neg.append(z['A2']);reserve.append(z['A2'])
    if 'held' in z:
        d=int(z['axis']);held=set(z['held']);assert not held.intersection(np.r_[z['T'][:,d],z['V'][:,d]]) and set(z['E'][:,d])<=held
        for pos,n in zip('TVE',neg):assert Counter(z[pos][:,d])==Counter(n[:,d])
        if name.startswith('cold'):assert not set(z['T'][:,d])&set(z['V'][:,d])
        if name.startswith('loso'):
            coverage['loso'].update(pairs(z['E']));assert held==set(np.where(sp==t['held_species'])[0])
        if name=='multi':assert {idx[564+i]['name'] for i in held}=={'Salt','Drought','Light'}
    N=np.vstack(neg);assert len(N)==len(pairs(N)) and pairs(N)<=U;assert pairs(z['pool'])==U-pairs(np.vstack(reserve)) and len(pairs(z['pool']))==len(z['pool'])
    for a in (adj,cw):
        assert pairs(np.argwhere(a[:157,564:]))==pairs(z['T']);check(a[:157,564:],a[564:,:157].T);check(a[:157,157:564],r['LM']);check(a[157:564,:157],r['LM'].T);check(a[157:564,564:],r['MS']);check(a[564:,157:564],r['MS'].T)
    for key,i,j in zip(['LL','MM','SS'],r['cut'],r['cut'][1:]):check(adj[i:j,i:j],r[key])
    assert int(adj.sum())==9150+2*(887+len(z['T']));assert not ((cw.sum(0)==0)&(cw.sum(1)==0)).any()
    for mode,groups in [('stress',np.zeros(157,int)),('degree',np.bincount(z['T'][:,0],minlength=157)),('species',sp)]:
        f=lambda a:Counter((idx[564+s]['name'],str(groups[l])) for l,s in a);n=f(z['E']);m=f(z['pool']);actual={(u['stress'],u['group']):(int(u['positives']),int(u['controls'])) for u in queries if u['split']==name and u['mode']==mode};assert actual=={k:(v,m[k]) for k,v in n.items()};assert sum(v for k,v in n.items() if m[k])==int(t[mode+'_positives'])
for c in coverage.values():assert c==Counter(P)
print('OK: 610 nodes, 3 cross relations, 3 cosine kNNs, 22 train-only graph pairs, all queries and negative pools, exhaustive CV and LOSO')
