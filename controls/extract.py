import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd() / 'retrain'))
import csv, itertools
from runner import setup, torch, np, tr
from torch_geometric.utils import softmax, scatter
T = tr.mod.TYPES
REL = tr.mod.REL
lab = 'LMS'
torch.set_num_threads(1)

def reduce(v, s, d, w, n):
    return scatter(v[s] * w.unsqueeze(-1), d, dim=0, dim_size=n, reduce='sum')

def project(layer, b, h, ms):
    i = T.index(b)
    skip = layer.skip[i].sigmoid()
    return layer.norms[i](skip * layer.a_linears[i](torch.stack(ms).mean(0).flatten(1)) + (1 - skip) * h[b])

def kv(l, j, x):
    i = j // 3
    return [torch.einsum('bhd,hde->bhe', lin[i](x).reshape(-1, l.heads, l.dk), w[j]) for lin, w in [(l.k_linears, l.relation_att), (l.v_linears, l.relation_msg)]]

def calc(l, j, q, k, v, s, d):
    logits = (q[d] * k[s]).sum(-1) * l.relation_pri[j] / l.dk ** 0.5
    att = softmax(logits, d, num_nodes=len(q))
    return (logits, att, reduce(v, s, d, att, len(q)))

@torch.no_grad()
def run(f, arm, seed):
    split = f'cv/{f:02}'
    p = fits / split / f'{arm}_{seed}'
    m, data, z, _ = setup(arm, seed, split)
    m.load_state_dict(torch.load(p / 'best.pt', map_location='cpu', weights_only=True))
    m.eval()
    edges = data.edge_index_dict
    neg = np.load(p / 'train_neg.npy')
    np.testing.assert_array_equal(neg, z['A2'])
    intra = np.load(p / 'intra.npz')
    for t in T:
        np.testing.assert_array_equal(intra[t], edges[t, t[0] + '_' + t[0], t].numpy())
    pairs = torch.tensor(np.vstack([z['E'], z['EN']]), dtype=torch.long)
    ref = np.load(p / 'scores.npy')
    out = m(data, torch.cartesian_prod(torch.arange(157), torch.arange(46))).reshape(157, 46)
    err = float(abs(out.numpy() - ref).max())
    assert err < 5e-05, err
    logits = out[pairs[:, 0], pairs[:, 1]]
    n = len(z['E'])
    assert len(logits) == 2 * n

    def auc(x):
        return ((x[:n, None] > x[n:]).float() + 0.5 * (x[:n, None] == x[n:]).float()).mean().item()
    prefix = [arm, f, seed]
    audit.writerow(prefix + [err, auc(logits)])
    layers = m.hgts.gcs
    h = {t: torch.nn.functional.gelu(m.hgts.adapt_ws[i](m.projections[i](data[t].x.float()))) for i, t in enumerate(T)}
    prev = None
    for k, l in enumerate(layers):
        rec = {}
        msg = {b: [] for b in T}
        alt = {}
        for j, (a, e, b) in enumerate(REL):
            s, d = edges[a, e, b]
            q = l.q_linears[j % 3](h[b]).reshape(-1, l.heads, l.dk)
            key, v = kv(l, j, h[a])
            raw, w, r = calc(l, j, q, key, v, s, d)
            deg = torch.bincount(d, minlength=len(q))
            active = deg > 0
            assert torch.allclose(scatter(w, d, dim=0, dim_size=len(q), reduce='sum')[active], torch.ones(int(active.sum()), 2), atol=1e-05)
            msg[b].append(r)
            rec[a, b] = (s, d, w, deg, q, j)
            rel.writerow(prefix + [k + 1, lab[j // 3] + lab[j % 3], len(s), int(active.sum()), raw.mean().item(), v.mean().item(), w.mean().item(), r.flatten(1).norm(dim=1).mean().item(), r.flatten(1).norm(dim=1)[active].mean().item()])
        result = {b: project(l, b, h, msg[b]) for b in T}
        true = l(h, edges)
        for b in T:
            torch.testing.assert_close(true[b], result[b])
        if prev:
            for i, j, u in itertools.product(range(3), repeat=3):
                a, b, c = (T[i], T[j], T[u])
                src, mid, w1, deg1, _, _ = prev[a, b]
                s, d, w2, deg2, q, rid = rec[b, c]
                count = deg1[s]
                valid = count > 0
                target = deg2[d]
                total = len(deg2)
                idx = int(valid.sum())
                reached = len(torch.unique(d[valid]))
                mass = float(w2[valid].sum() / 2 / total)
                uniform = float((1 / target[valid]).sum() / total)
                # Multiply head means along connected edges; retain the maximum per target.
                peak = scatter(w1.mean(1), mid, dim=0, dim_size=len(deg1), reduce='max')
                top = float(scatter(peak[s] * w2.mean(1), d, dim=0, dim_size=total, reduce='max').mean())
                null = float(scatter(valid.float() / count.clamp_min(1) / target, d, dim=0, dim_size=total, reduce='max').mean())
                # Change only the second-hop key/value branch.
                key, v = kv(l, rid, prev_alt[a, b])
                changed = calc(l, rid, q, key, v, s, d)[2]
                ms = list(msg[c])
                ms[j] = changed
                hh = dict(result)
                hh[c] = project(l, c, h, ms)
                for more in list(layers)[k + 1:]:
                    hh = more(hh, edges)
                pred = m.decode({t: m.hgts.out(hh[t]) for t in T}, pairs)
                delta = (pred - logits).abs().mean().item()
                if not idx:
                    assert delta < 1e-05
                paths.writerow(prefix + [k, k + 1, lab[i] + lab[j] + lab[u], int(count.sum()), reached, total, mass, uniform, top, null, delta, auc(logits) - auc(pred)])
        for a, b in rec:
            ms = list(msg[b])
            ms[T.index(a)] = torch.zeros_like(ms[0])
            alt[a, b] = project(l, b, h, ms)
        prev, prev_alt, h = (rec, alt, result)
    torch.testing.assert_close(m.decode({t: m.hgts.out(h[t]) for t in T}, pairs), logits, atol=1e-05, rtol=1e-05)
    print(*prefix, err, flush=True)
if __name__ == '__main__':
    import argparse
    from contextlib import ExitStack
    parser = argparse.ArgumentParser(description='Extract HGT message statistics on CPU')
    parser.add_argument('fits', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    fits = args.fits
    args.output.mkdir(parents=True, exist_ok=False)
    with ExitStack() as stack:

        def writer(name, fields):
            f = stack.enter_context((args.output / (name + '.csv')).open('w', newline=''))
            w = csv.writer(f)
            w.writerow(('model fold seed ' + fields).split())
            return w
        audit = writer('audit', 'max_error auc')
        rel = writer('rel', 'layer relation edges receivers att_raw msg_signed att_norm msg_norm active_norm')
        paths = writer('path', 'start end path walks reached targets mass uniform peak peak_uniform logit_change auc_drop')
        for job in itertools.product(range(1, 11), ['CW', 'Full'], [3047, 3048, 3049]):
            run(*job)
