import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd() / 'retrain'))
import runner as r
from runner import torch, np, tr, graph
from torch_geometric.nn import GCNConv
from torch import nn

class SharedGCN(nn.Module):

    def __init__(self, edge, last):
        super().__init__()
        self.register_buffer('edge', edge, persistent=False)
        self.conv = GCNConv(128, 128, normalize=True, add_self_loops=True, cached=True)
        self.drop = nn.Dropout(0.5)
        self.last = last

    def forward(self, h, edges):
        ts = tr.mod.TYPES
        x = self.conv(torch.cat([h[t] for t in ts]), self.edge)
        if not self.last:
            x = self.drop(torch.relu(x))
        return dict(zip(ts, x.split([len(h[t]) for t in ts])))

def configure(arm, seed, split):
    assert arm in ('GCN', 'CW-GCN')
    cw = arm == 'CW-GCN'
    m, data, z, features = r.setup('CW' if cw else 'Full', seed, split)
    offsets = {'lnc': 0, 'mi': 157, 'stress': 564}
    edges = torch.cat([e + torch.tensor([[offsets[a]], [offsets[b]]]) for (a, _, b), e in data.edge_index_dict.items()], 1)
    adj = np.zeros((610, 610), bool)
    adj[tuple(edges.numpy())] = 1
    file, key = ('cw.npz', 'cw') if cw else ('graph.npz', 'adj')
    with np.load(graph / split / file) as g:
        np.testing.assert_array_equal(adj, g[key] != 0)
    assert adj.sum() == edges.shape[1] and (not adj.trace())
    for a in (adj[:157, 564:], adj[564:, :157].T):
        np.testing.assert_array_equal(np.argwhere(a), z['T'])
    m.hgts.gcs = nn.ModuleList((SharedGCN(edges, i == 4) for i in range(5)))
    return (m, data, z, features, 'A2', tr.loss)
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Fit both shared GCN controls')
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    args = parser.parse_args()
    for i in range(1, 11):
        for seed in range(3047, 3050):
            for arm in ['GCN', 'CW-GCN']:
                r.run((arm, seed, f'cv/{i:02}'), configure, output_root=args.output, device=args.device)
