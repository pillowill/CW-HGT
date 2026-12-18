"""CUDA-only matched comparison. Run with cwhgt2; completed runs are resumable."""
from compact import root, build, run, seeds, splits, torch, ProcessPoolExecutor
from contextlib import redirect_stdout
import io

out=root/'gpu_compact'
variants={f'{model}_p{int(rate*10)}':(model,rate) for model in ['d64L3','d64L2','d32L3','CW'] for rate in ([.5] if model=='CW' else [.1,.3,.5])}

def make(name,seed,split):
    model,p=variants[name]
    parts=build(model,seed,split)
    for layer in parts[0].hgts.gcs:layer.drop.p=p
    assert parts[0].predictor.net[2].p==.1
    return parts

def train(job):
    assert torch.cuda.is_available()
    with redirect_stdout(io.StringIO()):run(job,make,output_root=out,device='cuda')
    print(*job,flush=True)

if __name__=='__main__':
    jobs=[(name,seed,split) for split in splits for name in variants for seed in seeds]
    assert len(jobs)==330
    with ProcessPoolExecutor(max_workers=3) as pool:list(pool.map(train,jobs))
