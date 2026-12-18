"""Check every best checkpoint against the original validation loss and saved logits."""
from runner import setup,scores,arms,seeds,root,torch,np,tr,json,graph
import hashlib
from pathlib import Path

def check():
    for seed in seeds:
        init=set();inputs=set()
        for arm in arms:
            d=root/'primary'/f'{arm}_{seed}';info=json.loads((d/'run.json').read_text());model,data,z,masked,digest=setup(arm,seed);assert digest==info['init'];init.add(digest);inputs.add(hashlib.sha256(b''.join(x.numpy().tobytes() for x in masked.values())).hexdigest())
            model.load_state_dict(torch.load(d/'best.pt',map_location='cpu',weights_only=True));model.eval()
            with torch.no_grad():
                h=model.encode(data);v,w=[model.decode(h,torch.as_tensor(z[k]).long()) for k in ('V','VN')];loss=tr.loss(v,w).item();assert abs(loss-info['best_loss'])<1e-6
            with np.load(d/'intra.npz') as g:
                for t in tr.mod.TYPES:np.testing.assert_array_equal(g[t],data[t,t[0]+'_'+t[0],t].edge_index.numpy())
            x=scores(model,data);np.testing.assert_array_equal(x,np.load(d/'scores.npy'));assert abs(tr.auc(x[tuple(z['E'].T)],x[tuple(z['EN'].T)])-info['test_auc'])<1e-12
        assert len(init)==len(inputs)==1
    print('12 checkpoints verified: initializations, masked inputs, graphs, validation losses, full logits and test AUC')
if __name__=='__main__':check()
