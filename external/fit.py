"""Dynamic L,S,M adapter for the four frozen external implementations."""
import os, sys, json, copy, random, time
from pathlib import Path
from protocol import ROOT, GRAPH as graph, SPLITS, MODELS, JOBS
root = ROOT / 'rerun'
import argparse
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[k] = '1'
import numpy as np, torch, joblib, sklearn
from torch.nn import functional as F
from torch_geometric.data import Data
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import log_loss
if not (ROOT / 'adapted').is_dir():
    raise SystemExit('Prepare local dependencies first: python external/setup_models.py')
from adapted import CalW, gclmtp_model, csglmd_layer
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

def load(p):
    with np.load(p) as z:
        return dict(z)

def inputs(split):
    g = load(graph / split / 'graph.npz')
    z = load(graph / split / 'split.npz')
    l, m, s = map(len, [g['lnc'], g['mi'], g['stress']])
    assert [l, m, s] == [157, 407, 46]
    order = np.r_[:l, l + m:l + m + s, l:l + m]
    a = g['adj'][np.ix_(order, order)].astype('f')
    assert np.array_equal(np.argwhere(a[:l, l:l + s]), z['T'])
    assert np.array_equal(a[l:l + s, :l].T, a[:l, l:l + s])
    assert a[:l, l + s:].sum() == 198 and a[l:l + s, l + s:].sum() == 689
    x = torch.tensor(np.vstack([g['lnc'], np.pad(g['stress'], ((0, 0), (0, g['lnc'].shape[1] - g['stress'].shape[1]))), g['mi']]), dtype=torch.float32)
    idx = {}
    y = {}
    neg_key = 'A2' if split.startswith('cv/') else 'A0'
    if neg_key == 'A2':
        assert np.array_equal(z['A2'][:, 0], z['T'][:, 0])
    for part, pos, neg in zip(['train', 'val', 'test'], 'TVE', [neg_key, 'VN', 'EN']):
        idx[part] = torch.as_tensor(np.vstack([z[pos], z[neg]]).T).long() + torch.tensor([[0], [l]])
        y[part] = torch.tensor(np.repeat([1.0, 0.0], len(z[pos])), dtype=torch.float32)
    idx['grid'] = torch.cartesian_prod(torch.arange(l), torch.arange(l, l + s)).T
    return (g, z, l, s, x, a, idx, y)

def propagate(g, a, l, s, device):

    def cos(x):
        x = x.astype(float)
        x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-15)
        c = np.maximum(x @ x.T, 0)
        np.fill_diagonal(c, 1)
        return c
    b = l + s
    D, L, P = [cos(g[t]) for t in ('stress', 'lnc', 'mi')]
    dl = a[:l, l:b].T.astype(float)
    dp = a[l:b, b:].astype(float)
    lp = a[:l, b:].astype(float)
    W = CalW.W(0.1, 0.1, 0.1, D, L, P, dl, dp, lp).T
    assert W.min() >= 0 and np.allclose(W.sum(0), 1, atol=1e-12)
    p0 = np.zeros((len(a), s))
    for j in range(s):
        p0[j, j] = 0.2
        if dl[j].sum():
            p0[s:b, j] = 0.8 * dl[j] / dl[j].sum()
        if dp[j].sum():
            p0[b:, j] = 0.1 * dp[j] / dp[j].sum()
        p0[:, j] /= p0[:, j].sum()
    w = torch.from_numpy(W).to(device).double()
    start = torch.from_numpy(p0).to(device)
    p = start.clone()
    for it in range(1, 10001):
        nxt = 0.3 * (w @ p) + 0.7 * start
        delta = abs(nxt - p).sum(0)
        p = nxt
        if delta.max() <= 1e-06:
            break
    p = p.cpu().numpy()
    delta = delta.cpu().numpy()
    cpu = p0.copy()
    for _ in range(it):
        cpu = 0.3 * (W @ cpu) + 0.7 * p0
    np.testing.assert_allclose(p, cpu, atol=1e-11, rtol=1e-10)
    assert delta.max() <= 1e-06 and np.allclose(p.sum(0), 1, atol=1e-12)
    return dict(transition=W, p0=p0, stationary=p, delta=delta, iterations=it, full_scores=p[s:b])

class Predictor:

    def __init__(self, split, name, seed, device):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if name == 'MFGNN':
            import dgl
            from adapted import mfgnn_model
            dgl.seed(seed)
            dgl.random.seed(seed)
        g, z, L, S, X, A, self.idx, self.y = inputs(split)
        self.name = name
        self.X = X
        self.seed = seed
        self.shape = (L, S)
        self.rf = None
        if name == 'MFGNN':
            self.model = mfgnn_model.GIN(192, 128, 256, 0)
            u, v = z['T'].T
            self.graph = dgl.graph((np.r_[u, v + L], np.r_[v + L, u]), num_nodes=L + S)
            self.X = X[:L + S]
            lr = 0.001
        elif name == 'GCLMTP-RF':
            self.model = gclmtp_model.GCLMTP(192, 512, 256)
            self.norm = torch.tensor(gclmtp_model.lalacians_norm(A), dtype=torch.float32)
            lr = 0.0001
        else:
            assert name == 'CSGLMD'
            self.model = csglmd_layer.CSGLMD(192, 128, 64, 512, 0.1)
            lr = 0.0005
            self.data = Data(x=X, edge_index=torch.as_tensor(np.vstack(np.nonzero(A))).long())
            self.corrupt = Data(x=X[np.random.permutation(len(X))])
            self.node = torch.tensor([[1.0, 0.0]]).repeat(len(X), 1)
            self.adv = self.node.T.reshape(1, -1)
        self.model.to(device)
        self.X = self.X.to(device)
        for key in ('graph', 'data', 'corrupt', 'node', 'adv', 'norm'):
            if hasattr(self, key):
                setattr(self, key, getattr(self, key).to(device))
        if name != 'GCLMTP-RF':
            self.idx = {k: v.to(device) for k, v in self.idx.items()}
            self.y = {k: v.to(device) for k, v in self.y.items()}
        assert all((p.device.type == device for p in self.model.parameters()))
        self.opt = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=0.0005 if name == 'CSGLMD' else 0.0)

    def embed(self):
        if self.name == 'MFGNN':
            return self.model.encoder(self.graph, self.X)
        return self.model.encoder(self.X, self.norm, corrupt=False).detach().cpu().numpy()

    def pair(self, emb, k):
        i, j = self.idx[k]
        return np.concatenate([emb[i], emb[j]], axis=1)

    def supervised(self, k, batch=None):
        ids, y = (self.idx[k], self.y[k])
        if batch is not None:
            ids = ids[:, batch]
            y = y[batch]
        bce = F.binary_cross_entropy_with_logits
        if self.name == 'MFGNN':
            u = self.embed()
            return bce((u[ids[0]] * u[ids[1]]).sum(1), y)
        out, c1, c2, _, adv, _ = self.model(self.data, self.corrupt, ids)
        return bce(out.flatten(), y) + 0.5 * bce(c1, self.node) + 0.5 * bce(c2, self.node) + 0.5 * bce(adv, self.adv)

    def epoch(self):
        self.model.train()
        total = 0.0
        n = len(self.y['train'])
        batches = torch.randperm(n).split(25) if self.name == 'CSGLMD' else [None]
        for batch in batches:
            self.opt.zero_grad()
            loss = self.model(self.norm, self.X)[0] if self.name == 'GCLMTP-RF' else self.supervised('train', batch)
            assert torch.isfinite(loss)
            loss.backward()
            self.opt.step()
            total += loss.item() * (len(batch) if batch is not None else n)
        self.model.eval()
        with torch.no_grad():
            if self.name == 'GCLMTP-RF':
                self.rf = RandomForestClassifier(n_estimators=500, max_depth=7, random_state=self.seed, n_jobs=1)
                self.rf.fit(self.pair(self.embed(), 'train'), self.y['train'].numpy())
            return (total / n, self.validation())

    def validation(self):
        if self.rf is not None:
            return float(log_loss(self.y['val'].numpy(), self.rf.predict_proba(self.pair(self.embed(), 'val'))[:, 1], labels=[0, 1]))
        return self.supervised('val').item()

    def predict(self):
        out = {}
        self.model.eval()
        with torch.no_grad():
            if self.name != 'CSGLMD':
                emb = self.embed()
            for k in ('val', 'test', 'grid'):
                i, j = self.idx[k]
                if self.name == 'CSGLMD':
                    logits = self.model(self.data, self.corrupt, (i, j))[0].flatten()
                elif self.name == 'MFGNN':
                    logits = (emb @ emb.T)[i, j]
                else:
                    prob = self.rf.predict_proba(self.pair(emb, k))[:, 1]
                    q = prob.clip(1e-06, 1 - 1e-06)
                    raw = np.log(q / (1 - q))
                if self.name != 'GCLMTP-RF':
                    prob = logits.sigmoid().cpu().numpy()
                    raw = logits.cpu().numpy()
                if k == 'grid':
                    out.update(full_scores=raw.reshape(self.shape), probabilities=prob.reshape(self.shape))
                else:
                    out[k + '_scores'] = prob
        return out

def train(job, device):
    torch.use_deterministic_algorithms(True, warn_only=device == 'cuda')
    split, name, seed = job
    p = root / 'results' / split / name / f'seed{seed}'
    p.mkdir(parents=True, exist_ok=True)
    done = p / 'result.json'
    if done.exists() and (not seed or ((p / 'best.pt').exists() and (name != 'GCLMTP-RF' or (p / 'best_rf.joblib').exists()))):
        return
    t = time.time()
    g, z, L, S, X, A, idx, y = inputs(split)
    info = dict(split=split, model=name, seed=seed, device=device)
    info.update(torch_version=torch.__version__, sklearn_version=sklearn.__version__)
    if name == 'MHRWR':
        prop = propagate(g, A, L, S, device)
        np.savez_compressed(p / 'propagation.npz', **prop)
        x = prop['full_scores']
        out = dict(full_scores=x, probabilities=x)
        info.update(iterations=prop['iterations'], max_delta=float(prop['delta'].max()))
        for k in ('val', 'test'):
            out[k + '_scores'] = x[idx[k][0], idx[k][1] - L]
    else:
        pred = Predictor(split, name, seed, device)
        best = np.inf
        hist = []
        for epoch in range(1, 201):
            loss, v = pred.epoch()
            assert np.isfinite([loss, v]).all()
            hist.append([epoch, loss, v])
            if v < best:
                best = v
                ep = epoch
                state = copy.deepcopy(pred.model.state_dict())
                rf = pred.rf
            if epoch - ep >= 20:
                break
        pred.model.load_state_dict(state)
        pred.rf = rf
        with torch.no_grad():
            assert abs(pred.validation() - best) < 1e-06
        torch.save(state, p / 'best.pt')
        np.savetxt(p / 'history.csv', hist, delimiter=',', header='epoch,training_loss,validation_loss', comments='')
        if rf is not None:
            joblib.dump(rf, p / 'best_rf.joblib', compress=3)
        out = pred.predict()
        info.update(best_epoch=ep, epochs=epoch, best_loss=best)
    for k in y:
        out[k + '_pairs'] = idx[k].T.numpy() - [0, L]
        out[k + '_labels'] = y[k].numpy()
        if k != 'train':
            np.testing.assert_allclose(out['probabilities'][tuple(out[k + '_pairs'].T)], out[k + '_scores'], atol=1e-05, rtol=0)
    assert all((np.isfinite(a).all() for a in out.values()))
    np.savez_compressed(p / 'predictions.npz', **out)
    info['seconds'] = round(time.time() - t, 2)
    done.write_text(json.dumps(info, indent=2))
    print(job, info['seconds'], flush=True)
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', choices=SPLITS)
    parser.add_argument('--model', choices=MODELS)
    parser.add_argument('--device', choices=['cpu', 'cuda'])
    args = parser.parse_args()
    for job in JOBS:
        split, name, _ = job
        if (not args.split or split == args.split) and (not args.model or name == args.model):
            train(job, args.device or ('cuda' if split.startswith('cv/') else 'cpu'))
