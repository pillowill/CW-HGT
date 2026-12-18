"""Reload every CV checkpoint. Test data are used only after rechecking selection."""
from runner import setup,scores,seeds,root,torch,np,tr,json,graph
from cv_train import arms,controls
import hashlib,sys

def replay(f):
    split=controls(f);n=0
    for seed in seeds:
        inputs=set();init=set()
        for arm in arms:
            d=root/split/f'{arm}_{seed}';info=json.loads((d/'run.json').read_text());model,data,z,masked,digest=setup(arm,seed,split);assert digest==info['init'];init.add(digest);inputs.add(hashlib.sha256(b''.join(x.numpy().tobytes() for x in masked.values())).hexdigest())
            model.load_state_dict(torch.load(d/'best.pt',map_location='cpu',weights_only=True));model.eval()
            with torch.no_grad():
                h=model.encode(data);v,w=[model.decode(h,torch.as_tensor(z[k]).long()) for k in ('V','VN')];loss=tr.loss(v,w).item();assert abs(loss-info['best_loss'])<1e-6
            x=scores(model,data);np.testing.assert_array_equal(x,np.load(d/'scores.npy'));n+=1
        assert len(inputs)==len(init)==1
    print('fold',f,'verified',n,flush=True);return n
if __name__=='__main__':
    folds=list(map(int,sys.argv[1:])) or range(1,11);assert sum(map(replay,folds))==len(folds)*30
