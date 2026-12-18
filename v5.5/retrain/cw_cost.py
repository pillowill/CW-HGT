"""First-fold full training and inference; do not reuse cost runs for prediction metrics."""
from runner import setup,root,graph,tr,torch,np,seeds,sys,json
import gc,contextlib,io,platform
from time import perf_counter as clock
out=root/'value';out.mkdir(exist_ok=True);raw=out/'timings';raw.mkdir(exist_ok=True)
methods=['Full','CW','ARN','Random0','Cosine','Degree0']

def bench(dev,arm,s):
    path=raw/f'{dev}_{arm}_{s}'
    if path.with_suffix('.json').exists():return
    gpu=dev=='cuda';sync=torch.cuda.synchronize if gpu else lambda:None;gc.collect()
    if gpu:torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();sync()
    m,data,z,feat,init=setup(arm,s,'cv/01');ref=root/'cv/01'/f'{arm}_{s}';assert init==json.loads((ref/'run.json').read_text())['init']
    data=data.to(dev);m.to(dev);feat={k:v.to(dev) for k,v in feat.items()}
    with contextlib.redirect_stdout(io.StringIO()):opt=tr.optmod.Ranger(m.parameters(),lr=.005,weight_decay=.001)
    T,N,V,B=[torch.tensor(z[k],device=dev).long() for k in ['T','A2','V','VN']];best=np.inf;ep=0;times=[];sync();start=clock()
    for epoch in range(1,201):
        t=clock();m.train();opt.zero_grad();h=m.encode(data,feat);loss=tr.loss(m.decode(h,T),m.decode(h,N));loss.backward();opt.step();m.eval()
        with torch.no_grad():
            h=m.encode(data);val=tr.loss(m.decode(h,V),m.decode(h,B)).item();sync();times.append(clock()-t);assert np.isfinite(val)
            if val<best:best=val;ep=epoch;state={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
        if epoch-ep>=20:break
    sync();total=clock()-start;m.load_state_dict(state);grid=torch.cartesian_prod(torch.arange(157),torch.arange(46)).to(dev)
    with torch.no_grad():
        for i in range(5):pred=m(data,grid)
        sync();t=clock()
        for i in range(50):pred=m(data,grid)
        sync();infer=(clock()-t)*20
    peak=torch.cuda.max_memory_allocated()/2**20 if gpu else None;assert torch.isfinite(pred).all();pred=pred.cpu().numpy().reshape(157,46)
    diff=float(np.max(abs(pred-np.load(ref/'scores.npy'))));n=sum(data[e].edge_index.size(1) for e in tr.mod.REL if e[0]==e[2]);assert n==(9150 if arm=='Full' else 256)
    row=dict(device=dev,method=arm,seed=s,sim=n,total_edges=data.num_edges,epochs=epoch,best_epoch=ep,epoch_ms=1000*np.mean(times[1:]),total_s=total,infer_ms=infer,gpu_MiB=peak,vs_cpu_max_diff=diff,validation=best,epoch_seconds=times)
    np.save(path.with_suffix('.npy'),pred);path.with_suffix('.json').write_text(json.dumps(row));print(dev,arm,s,epoch,round(total,2),diff,flush=True)

if __name__=='__main__':
    assert torch.get_num_threads()==1 and torch.cuda.is_available()
    (out/'hardware.json').write_text(json.dumps(dict(cpu=platform.processor(),gpu=torch.cuda.get_device_name(),torch=torch.__version__,threads=torch.get_num_threads(),cuda=torch.version.cuda),indent=2))
    for dev in ['cpu','cuda']:
        for i,s in enumerate(seeds):
            for arm in methods[2*i:]+methods[:2*i]:bench(dev,arm,s)
