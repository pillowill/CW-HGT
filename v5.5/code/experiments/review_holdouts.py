"""Frozen grouped splits for the requested generalization and case evaluations."""
from collections import Counter
from pathlib import Path
import csv
import numpy as np


def species_membership(ds, root):
    lnc_names,stress_names=ds.id_maps()
    lnc_ids={v.strip():k for k,v in lnc_names.items()}
    stress_ids={v.strip().lower():k for k,v in stress_names.items()}
    membership={};pair_membership={}
    for directory in sorted(Path(root).iterdir()):
        table=directory/(directory.name+'_lncRNA_stress.csv')
        if not table.is_file():continue
        with table.open(encoding='utf-8-sig',newline='') as f:
            for row in csv.DictReader(f):
                u=lnc_ids.get(row['nameOf_nc'].strip());v=stress_ids.get(row['stress_treatments'].strip().lower())
                if u is None or v is None or (u,v) not in ds.ls_set:continue
                assert u not in membership or membership[u]==directory.name, 'Ambiguous lncRNA species'
                assert (u,v) not in pair_membership or pair_membership[u,v]==directory.name
                membership[u]=directory.name;pair_membership[u,v]=directory.name
    assert len(membership)==ds.num_nodes['lnc'] and len(pair_membership)==len(ds.ls_pairs)
    return membership,pair_membership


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


def make_record(ds, task, group, indices, axis, fold, held_nodes, node_groups=None):
    rec={'protocol':task,'group':group,'repeat':0,'fold':fold,
         'seeds':{'partition':1000,'negatives':5000+fold},
         'heldout_axis':axis,'heldout_nodes':list(map(int,held_nodes)),
         'node_groups':node_groups}
    used=set(ds.ls_set);rng=np.random.default_rng(5000+fold)
    for subset,idx in zip(['train','val','test'],indices):
        idx=np.sort(np.asarray(idx,dtype=np.int64));assert len(idx)>0
        rec[subset]=idx;rec['n_'+subset+'_pos']=len(idx)
        rec[subset+'_neg']=negatives(ds.ls_pairs[idx],axis,ds.num_nodes['lnc'],ds.num_nodes['stress'],used,rng)
    verify_split(ds,rec)
    return rec


def verify_split(ds,rec):
    pools=[]
    for subset in ['train','val','test']:
        pos=ds.ls_pairs[rec[subset]];neg=rec[subset+'_neg']
        assert len(pos)==len(neg)
        assert Counter(pos[:,rec['heldout_axis']])==Counter(neg[:,rec['heldout_axis']])
        pools.extend([set(map(tuple,pos)),set(map(tuple,neg))])
    assert all(not a&b for i,a in enumerate(pools) for b in pools[i+1:])
    assert set.union(pools[0],pools[2],pools[4])==ds.ls_set
    axis=rec['heldout_axis'];held=set(rec['heldout_nodes'])
    for subset in ['train','val']:
        assert not held.intersection(ds.ls_pairs[rec[subset]][:,axis])
        assert not held.intersection(rec[subset+'_neg'][:,axis])
    assert set(ds.ls_pairs[rec['test']][:,axis]).issubset(held)
    if rec['node_groups'] is not None:
        for subset in ['train','val','test']:
            allowed=set(rec['node_groups'][subset])
            assert set(ds.ls_pairs[rec[subset]][:,axis]).issubset(allowed)
            assert set(rec[subset+'_neg'][:,axis]).issubset(allowed)


def build(ds,root):
    membership,pair_membership=species_membership(ds,root)
    records=[]
    for task,axis,ntype in [('lnc_cold',0,'lnc'),('stress_cold',1,'stress')]:
        n=ds.num_nodes[ntype];order=np.random.default_rng(1000).permutation(n)
        nt,nv=int(.8*n),int(.1*n)
        groups={'train':order[:nt].tolist(),'val':order[nt:nt+nv].tolist(),'test':order[nt+nv:].tolist()}
        indices=[np.flatnonzero(np.isin(ds.ls_pairs[:,axis],groups[k])) for k in ['train','val','test']]
        records.append(make_record(ds,task,task,indices,axis,len(records),groups['test'],groups))
    for species in sorted(set(membership.values())):
        held_nodes=[u for u,s in membership.items() if s==species]
        test=np.flatnonzero(np.isin(ds.ls_pairs[:,0],held_nodes))
        rest=np.flatnonzero(~np.isin(ds.ls_pairs[:,0],held_nodes))
        order=np.random.default_rng(1000).permutation(rest);nv=max(1,round(.1*len(rest)))
        indices=[order[nv:],order[:nv],test]
        records.append(make_record(ds,'loso',species,indices,0,len(records),held_nodes))
    _,stress_names=ds.id_maps()
    targets=[k for k,v in stress_names.items() if v.strip().lower() in {'salt','drought','light'}]
    assert len(targets)==3
    test=np.flatnonzero(np.isin(ds.ls_pairs[:,1],targets));rest=np.flatnonzero(~np.isin(ds.ls_pairs[:,1],targets))
    order=np.random.default_rng(1000).permutation(rest);nv=max(1,round(.1*len(rest)))
    records.append(make_record(ds,'case_hidden','Salt_Drought_Light',[order[nv:],order[:nv],test],1,len(records),targets))
    assert len(records)==11
    return records,membership,pair_membership
