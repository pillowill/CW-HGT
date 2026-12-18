"""Node-type ARN: reuse the frozen runner, replacing only the branch condition."""
import types,sys
from runner import tr,setup,root,run,seeds,ProcessPoolExecutor,torch,np
scope={'Lonly':('lnc',),'Monly':('mi',),'Sonly':('stress',),'LM':('lnc','mi')}
jobs=[(a,s,'primary') for s in seeds for a in scope]+[(a,s,f'cv/{i:02}') for i in range(1,11) for s in seeds for a in ['Lonly','Sonly']]
assert len(set(jobs))==len(jobs)==72
branch="if getattr(self,'active_mean',False):"
assert tr.model_src.count(branch)==1
layer_src=tr.model_src.split('class RelationLayer(')[1].split('class CWPyG(')[0]
ns=vars(tr.mod).copy()
exec('class ScopedLayer('+layer_src.replace(branch,'if t in self.active_types:'),ns)

def variant(arm,seed,split):
    m,data,z,features,digest=setup('CW',seed,split)
    for layer in m.hgts.gcs:
        layer.active_types=scope[arm]
        layer.forward=types.MethodType(ns['ScopedLayer'].forward,layer)
    return m,data,z,features,digest,('A0' if split=='primary' else 'A2'),tr.loss

def preflight():
    for split in ['primary','cv/01']:
        base,data,z,features,_=setup('CW',3047,split);base.eval()
        with torch.no_grad():
            for a in scope:
                m,*_=variant(a,3047,split);m.eval()
                for nodes,active in [((),False),(tr.mod.TYPES,True)]:
                    for l,r in zip(base.hgts.gcs,m.hgts.gcs):l.active_mean=active;r.active_types=nodes
                    assert torch.equal(base.encode(data)['stress'],m.encode(data)['stress'])
    print('Endpoint equivalence verified',flush=True)

def train(job):run(job,variant)
if __name__=='__main__':
    preflight()
    with ProcessPoolExecutor(max_workers=int(sys.argv[1])) as pool:list(pool.map(train,jobs))
