"""Experiment registry and fold-specific graph, model and loss controls."""
from runner import setup, graph, root, tr, torch, np
from causal_core import walk_sequence, build_walk_adjacency
from causal_bootstrap import causal_bootstrap_weights
from torch.nn.functional import binary_cross_entropy_with_logits

walks = ['RW', 'N2V', 'Uniform', 'Conditional']
scopes = {'Lonly': ['lnc'], 'Monly': ['mi'], 'Sonly': ['stress'], 'LM': ['lnc', 'mi']}
controls = ['Cosine', 'TieCos'] + [f'{a}{i}' for a in ('Degree', 'Random') for i in range(3)]
structural = 'L2 L3 L4 L6 L7 p1 p2 p8 q1 q2 q4 q6 k5 k10 k20 k30'.split()
compact = [f'{m}_p{p}' for m in ('d64L3', 'd64L2', 'd32L3') for p in (1, 3, 5)]
ratios = ['M1', 'M3', 'M5', 'M7', 'R1', 'R3', 'R5', 'R10']
suites = {
    'cv': ['CW'],
    'ablation': ['Full', *walks, *controls, 'ARN', *scopes, 'RandomNeg', 'Permuted',
                 'ARNRandomNeg', 'ARNPermuted', 'CB', 'noLL', 'noMM', 'noSS', 'noLM',
                 'noMS', 'MaskLS', 'MaskMi', 'CrossOnly', 'CWdot']
                + [a + 'Dot' for a in ['Full', *walks]],
    'sensitivity': [*structural, 'drop1', 'drop3', 'd128L3', 'd64L5', *compact],
    'cold': ['CW'],
    'loso': ['CW', 'CB'],
    'ratio': [a + '-' + k for a in ('CW', 'Full', 'RW', 'N2V') for k in ratios],
    'noise': [f'{a}-noise{i}' for a in ['CW', 'Full', *walks] for i in (1, 2, 3)],
}


def walk_graph(method, seed, adj, labels):
    table = {i: np.flatnonzero(row) for i, row in enumerate(adj)}
    rng = np.random.default_rng(seed)
    conditional = method == 'Conditional'
    context_seed = seed + 104729 if conditional else seed
    ctx = np.random.RandomState(context_seed).randint(1, 3, len(adj))
    pq = (1., 1.) if method == 'RW' else (4., 3.)
    paths = [walk_sequence(i, table, labels, ctx, *pq, 5, smoothing=1.,
                           weight_mode='inverse_conditional' if conditional else 'uniform',
                           selection='prob' if method in ('RW', 'N2V') else 'greedy',
                           rng=rng) for i in table]
    return build_walk_adjacency(paths, adj)


def replace_edges(data, method, seed, split, noise, train_pairs):
    with np.load(graph / split / 'graph.npz') as g:
        cut, adj = g['cut'], g['adj']
    if noise:
        with np.load(root / 'inputs' / split / (noise + '.npz')) as g:
            adj, labels = g['adj'], g['labels']
            frozen = {t: g[('CW' if method == 'CW' else '') + t] for t in tr.mod.TYPES}
        np.testing.assert_array_equal(np.argwhere(adj[:cut[1], cut[2]:]), train_pairs)
    else:
        with np.load(graph / split / 'cw.npz') as g:
            labels = g['labels']
    if method in walks:
        w = walk_graph(method, seed, adj, labels)
    for t, i, j in zip(tr.mod.TYPES, cut, cut[1:]):
        edges = np.array(np.nonzero(w[i:j, i:j])) if method in walks else frozen[t]
        assert adj[i + edges[0], i + edges[1]].all()
        data[t, t[0] + '_' + t[0], t].edge_index = torch.from_numpy(edges).long()


def objective(z, arm, key, split):
    neg = 'A2' if split.startswith('cv/') else 'A0'
    if arm.endswith('RandomNeg'):
        neg = 'A0'
    if arm.endswith('Permuted'):
        rng = np.random.default_rng(61100 + int(split[-2:]))
        neg = 'permuted'
        for _ in range(10000):
            z[neg] = rng.permutation(z['A2'])
            if np.all(z[neg][:, 0] != z['T'][:, 0]):
                break
        else:
            raise ValueError('No derangement')
    if key in ratios:
        k = int(key[1:])
        with np.load(root / 'inputs' / split / 'design.npz') as design:
            z[key] = design[key[0]][:, :k].reshape(-1, 2)
        if k == 1:
            return key, tr.loss

        def ratio_loss(p, n):
            bce = binary_cross_entropy_with_logits(torch.cat([p, n]),
                                                   torch.cat([torch.ones_like(p), torch.zeros_like(n)]))
            return .5 * (bce + (1 - p[:, None] + n.reshape(-1, k)).relu().mean())
        return key, ratio_loss
    if arm != 'CB':
        return neg, tr.loss
    wp, wn = [torch.tensor(w).float() for w in causal_bootstrap_weights(z['T'], z[neg])]

    def weighted(p, n):
        u, v = wp.to(p.device), wn.to(n.device)
        bce = binary_cross_entropy_with_logits(torch.cat([p, n]),
                                               torch.cat([torch.ones_like(p), torch.zeros_like(n)]),
                                               weight=torch.cat([u, v]))
        return .5 * (bce + ((1 - p + n).relu() * (u + v) * .5).mean())
    return neg, weighted


def configure(arm, seed, split):
    base, _, key = arm.partition('-')
    method = base.removesuffix('Dot').removesuffix('dot')
    noise = key.startswith('noise')
    source = method if method in controls + structural + ['Full'] else 'CW'
    if noise:
        source = 'Full'
    d, depth, dropout = 128, 5, .5
    if arm.startswith('drop'):
        dropout = int(arm[-1]) / 10
    elif arm.startswith('d'):
        dims, _, p = arm.partition('_p')
        d, depth = map(int, dims[1:].split('L'))
        dropout = int(p or 5) / 10
    model, data, z, features = setup(source, seed, split, d=d, layers=depth)
    if method in walks or noise:
        replace_edges(data, method, seed, split, key if noise else '', z['T'])
    for layer in model.hgts.gcs:
        layer.drop.p = dropout
        layer.active_mean = arm.startswith('ARN')
        layer.active_types = set(scopes.get(arm, []))
    if arm.endswith(('Dot', 'dot')):
        model.decode = lambda h, i: (h['lnc'][i[:, 0]] * h['stress'][i[:, 1]]).sum(1)
    for u, rel, v in tr.mod.REL:
        remove = {'MaskLS': {u, v} != {'lnc', 'stress'}, 'CrossOnly': u == v,
                  'MaskMi': 'mi' in (u, v)}.get(arm, False)
        if arm.startswith('no'):
            remove = rel.replace('_', '').upper() in (arm[2:], arm[2:][::-1])
        if remove:
            edge = data[u, rel, v]
            edge.edge_index = edge.edge_index[:, :0]
    return model, data, z, features, *objective(z, arm, key, split)
