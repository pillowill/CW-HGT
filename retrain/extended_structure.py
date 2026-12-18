from extended_train import root,graph,np,loso,causal_bootstrap_weights
from remaining import stress_degree_strata
from causal_core import community_frequency_weights,walk_sequence,build_walk_adjacency
import pandas as pd
out=root/'extended'
rows=[];weights=[];strata=[];audit=[];pairs=[]
for f in range(1,11):
    folder=graph/f'cv/{f:02}';g=np.load(folder/'graph.npz');a=g['adj'];cut=g['cut'];L=cut[1];c=np.load(folder/'cw.npz');lab=c['labels'];E=np.load(folder/'split.npz')['E'];tab={i:np.flatnonzero(row) for i,row in enumerate(a)}
    ref={(i,j):v for i,ns in tab.items() for j,v in community_frequency_weights(ns,lab[ns],2.).items()}
    for beta in [0,.25,.5,.75,.9,1]:
        w={k:v**beta if beta!=1 else v for k,v in ref.items()};paths=[walk_sequence(i,tab,lab,np.ones(len(a)),4.,3,5,weight_mode='edge_effects',edge_weights=w,selection='greedy') for i in tab];adj=build_walk_adjacency(paths,a)
        edges=0
        for i,j in zip(cut,cut[1:]):
            if beta==1:np.testing.assert_array_equal(adj[i:j,i:j],c['cw'][i:j,i:j])
            edges+=int(adj[i:j,i:j].sum())
        ll=adj[:L,:L];u,v=np.nonzero(ll);rows.append(dict(fold=f,beta=beta,edges=edges,LL=len(u),within=100*(lab[u]==lab[v]).mean(),receivers=len(set(v)),two_hop=sum(int((ll[:,i]*a[:L,cut[2]+s]).any()) for i,s in E)))
sp=np.load(graph/'relations.npz')['species']
for i,split in enumerate(['primary']+loso):
    z=np.load(graph/split/'split.npz');T,N,E=z['T'],z['A0'],z['E'];wp,wn=causal_bootstrap_weights(T,N);s,t=stress_degree_strata(T,T),stress_degree_strata(T,N);ess=lambda w:w.sum()**2/(w@w)
    assert np.isclose(wp.mean(),1) and np.isclose(wn.mean(),1) and not (s==0).any()
    weights.append(dict(split=split,n=len(T),ess_pos=ess(wp),ess_neg=ess(wn),max_pos=max(wp),max_neg=max(wn),zero_neg=(t==0).sum()))
    for b in range(4):
        u,v=s==b,t==b;total=u.sum()+v.sum();wtotal=wp[u].sum()+wn[v].sum();strata.append(dict(split=split,stratum=b,pos=u.sum(),neg=v.sum(),before=u.sum()/total if total else None,after=wp[u].sum()/wtotal if wtotal else None))
    if not i:continue
    rng=np.random.default_rng(9101+i);legal=set(map(tuple,z['pool']))-set(map(tuple,z['EN']));ctrl=[]
    for l,j in E:
        choices=sorted(k for k in legal if k[1]==j);pick=choices[rng.integers(len(choices))];legal.remove(pick);ctrl.append(pick);pairs.append([split,l,j,*pick])
    held=sp[E[0,0]];assert not np.isin(E[:,0],T[:,0]).any();other=(sp[np.array(ctrl)[:,0]]!=held).sum();seen=np.isin(np.array(ctrl)[:,0],T[:,0]).sum();audit.append(dict(split=split,held=held,n=len(E),other=other,seen=seen,held_auc=.5+.5*other/len(E),unseen_auc=.5+.5*seen/len(E)))
for name,data in [('sweep',rows),('weights',weights),('strata',strata),('global_audit',audit),('global_pairs',pd.DataFrame(pairs,columns=['split','positive_l','stress','control_l','control_s']))]:pd.DataFrame(data).to_csv(out/(name+'.csv'),index=False)
print(pd.DataFrame(rows).groupby('beta').agg(dict(edges='mean',LL='mean',within='mean',receivers='mean',two_hop='sum')));print(pd.DataFrame(audit)[['n','other','seen']].sum())
