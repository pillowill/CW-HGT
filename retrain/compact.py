"""CW-HGT dimension/depth/head sensitivity; defaults and original runs unchanged."""
from runner import setup, root, run, seeds, ProcessPoolExecutor, torch, tr, json, csv

out=root/'compact'
configs={'CW':(128,5,2),'d128L3':(128,3,2),'d64L5':(64,5,2),'d64L3':(64,3,2),
         'd64L3H4':(64,3,4),'d64L2':(64,2,2),'d32L3':(32,3,2),'d32L2':(32,2,2)}
splits=['primary']+[f'cv/{f:02}' for f in range(1,11)]

def build(name,seed,split):
    d,layers,heads=configs[name]
    m,data,z,features,init=setup('CW',seed,split,d=d,layers=layers,heads=heads)
    assert len(m.hgts.gcs)==layers and all(l.heads==heads and l.dk*heads==d and not l.active_mean and l.drop.p==.5 for l in m.hgts.gcs)
    assert m.predictor.net[2].p==.1 and m.predictor.net[0].in_features==3*d
    return m,data,z,features,init,('A0' if split=='primary' else 'A2'),tr.loss

def count(m):return sum(t.numel() for t in m.parameters() if t.requires_grad)

def fit(job):run(job,build,output_root=out)

if __name__=='__main__':
    out.mkdir(exist_ok=True)
    rows=[]
    for name,(d,layers,heads) in configs.items():
        m,data,z,features,init,_,_=build(name,seeds[0],'primary')
        if name=='CW':
            original=count(m)
            assert init==json.loads((root/'primary/CW_3047/run.json').read_text())['init']
        with torch.no_grad():
            assert torch.isfinite(m.eval()(data,torch.tensor(z['V']).long())).all()
        row=dict(model=name,width=d,layers=layers,heads=heads,parameters=count(m),hgt_layers=count(m.hgts.gcs),reduction_pct=100*(1-count(m)/original))
        print(row,flush=True);rows.append(row)
    with (out/'parameters.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    jobs=[(name,seed,split) for name in configs if name!='CW' for split in splits for seed in seeds]
    with ProcessPoolExecutor(max_workers=11) as pool:list(pool.map(fit,jobs))
