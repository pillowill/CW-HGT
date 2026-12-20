import os, sys, json, time, csv
from pathlib import Path
for env in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[env] = '1'
root = Path(__file__).resolve().parent
project = root.parent
graph = project / 'graph'
code = project / 'code'
sys.path[:0] = [str(graph), str(code)]
import train as tr
from train import torch, np
from loader import load_graph
from causal_core import perturb_features

def setup(arm, seed, split, *, d=128, layers=5, heads=2):
    data, z = load_graph(split, walk=arm != 'Full')
    data.validate()
    with np.load(graph / split / 'graph.npz') as g:
        cut = g['cut']
        mask = np.random.RandomState(seed).randint(1, 3, cut[-1]) == 1
        features = {}
        for t, i, b in zip(tr.mod.TYPES, cut, cut[1:]):
            features[t] = torch.from_numpy(perturb_features(g[t].astype('float32'), mask[i:b], mode='dropout', drop_rate=0.3, seed=seed))
            if split.startswith('cv/'):
                with np.load(root / 'inputs' / split / 'edges.npz') as controls:
                    name = 'CW' if arm == 'ARN' else arm
                    data[t, t[0] + '_' + t[0], t].edge_index = torch.as_tensor(controls[f'{name}_{t}'], dtype=torch.long)
    torch.manual_seed(seed)
    model = tr.mod.CWPyG(data, d=d, layers=layers, heads=heads)
    for layer in model.hgts.gcs:
        layer.active_mean = arm == 'ARN'
    return (model, data, z, features)

def scores(model, data):
    shape = (len(data['lnc'].x), len(data['stress'].x))
    pairs = torch.cartesian_prod(*map(torch.arange, shape))
    model.eval()
    with torch.no_grad():
        x = model(data, pairs.to(data['lnc'].x.device)).reshape(shape).cpu().numpy().astype(float)
    assert np.isfinite(x).all()
    return x

def run(job, variant, *, output_root, device):
    arm, seed, split = job
    dest = output_root / split / f'{arm}_{seed}'
    started = time.time()
    m, data, z, features, neg, criterion = variant(arm, seed, split)
    forbidden = set(map(tuple, np.vstack([z[k] for k in ('T', 'V', 'E', 'VN', 'EN')])))
    selected = set(map(tuple, z[neg]))
    if selected & forbidden or len(selected) != len(z[neg]):
        raise ValueError('Invalid training negatives')
    dest.mkdir(parents=True, exist_ok=False)
    np.save(dest / 'train_neg.npy', z[neg])
    if device == 'cuda':
        m.to(device)
        data = data.to(device)
        features = {k: v.to(device) for k, v in features.items()}
        assert all((p.is_cuda for p in m.parameters())) and all((t.is_cuda for t in data.edge_index_dict.values()))
    opt = tr.optmod.Ranger(m.parameters(), lr=0.005, weight_decay=0.001)
    T, N, V, B = [torch.as_tensor(z[k], dtype=torch.long, device=device) for k in ['T', neg, 'V', 'VN']]
    history = []
    best = float('inf')
    for epoch in range(1, 201):
        m.train()
        opt.zero_grad()
        h = m.encode(data, features)
        loss = criterion(m.decode(h, T), m.decode(h, N))
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
        m.eval()
        with torch.no_grad():
            h = m.encode(data)
            val = tr.loss(m.decode(h, V), m.decode(h, B)).item()
            assert np.isfinite(val)
            if val < best:
                ep = epoch
                best = val
                state = {k: a.clone() for k, a in m.state_dict().items()}
        history.append((epoch, loss.item(), val))
        if epoch - ep >= 20:
            break
    m.load_state_dict(state)
    x = scores(m, data)
    np.save(dest / 'scores.npy', x)
    torch.save(state, dest / 'best.pt')
    np.savez_compressed(dest / 'intra.npz', **{t: data[t, t[0] + '_' + t[0], t].edge_index.cpu().numpy() for t in data.node_types})
    with (dest / 'history.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['epoch', 'train_loss', 'val_loss'])
        w.writerows(history)
    info = dict(arm=arm, seed=seed, best_epoch=ep, epochs=epoch, best_loss=best, seconds=round(time.time() - started, 2), test_auc=tr.auc(x[tuple(z['E'].T)], x[tuple(z['EN'].T)]))
    info.update(split=split, neg=neg, edge_counts={e[1]: data[e].edge_index.shape[1] for e in data.edge_types})
    if device == 'cuda':
        info.update(device=str(loss.device), gpu=torch.cuda.get_device_name(), torch_version=torch.__version__, dropout=[l.drop.p for l in m.hgts.gcs], parameters=sum((p.numel() for p in m.parameters() if p.requires_grad)))
    (dest / 'run.json').write_text(json.dumps(info, indent=2))
    print(split, arm, seed, ep, epoch, info['seconds'], flush=True)
