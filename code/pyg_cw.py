"""PyTorch Geometric CW-HGT encoder and pair-level decoder.

Graph construction and frozen inputs are defined under ``../graph/``.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.utils import softmax, scatter

TYPES = ('lnc', 'mi', 'stress')
REL = tuple((a, a[0] + '_' + b[0], b) for a in TYPES for b in TYPES)


class Project(nn.Module):
    def __init__(self, n, d):
        super().__init__()
        self.linear = nn.Linear(n, d, bias=False)
        self.bn = nn.BatchNorm1d(d)
        self.shortcut = nn.Linear(n, d)

    def forward(self, x):
        return F.leaky_relu(self.bn(self.linear(x))) + self.shortcut(x)


class RelationLayer(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        assert d % heads == 0
        self.heads = heads
        self.dk = d // heads
        for key in ('q', 'k', 'v', 'a'):
            setattr(self, key + '_linears', nn.ModuleList(nn.Linear(d, d) for _ in TYPES))
        self.norms = nn.ModuleList(nn.LayerNorm(d) for _ in TYPES)
        self.skip = nn.Parameter(torch.ones(3))
        self.relation_pri = nn.Parameter(torch.ones(9, heads))
        for key in ('relation_att', 'relation_msg'):
            weight = nn.Parameter(torch.empty(9, heads, self.dk, self.dk))
            nn.init.xavier_uniform_(weight)
            setattr(self, key, weight)
        self.drop = nn.Dropout(dropout)

    def forward(self, h, edges):
        q, k, v = [[linears[i](h[t]).reshape(-1, self.heads, self.dk)
                    for i, t in enumerate(TYPES)]
                   for linears in (self.q_linears, self.k_linears, self.v_linears)]
        messages = {t: [] for t in TYPES}
        for j, et in enumerate(REL):
            a, b = et[0], et[2]
            i = TYPES.index(a)
            src, dst = edges[et]
            key = torch.einsum('bhd,hde->bhe', k[i], self.relation_att[j])
            val = torch.einsum('bhd,hde->bhe', v[i], self.relation_msg[j])
            score = (q[TYPES.index(b)][dst] * key[src]).sum(-1) * self.relation_pri[j] / self.dk**0.5
            att = softmax(score, dst, num_nodes=len(h[b]))
            messages[b].append(scatter(val[src] * att.unsqueeze(-1), dst, dim=0,
                                       dim_size=len(h[b]), reduce='sum'))
        out = {}
        for i, t in enumerate(TYPES):
            if getattr(self, 'active_mean', False) or t in getattr(self, 'active_types', ()):
                count = sum((torch.bincount(edges[e][1], minlength=len(h[t])) > 0).long()
                            for e in REL if e[2] == t)
                m = torch.stack(messages[t]).sum(0).flatten(1) / count.clamp_min(1)[:, None]
            else:
                m = torch.stack(messages[t]).mean(0).flatten(1)
            alpha = self.skip[i].sigmoid()
            out[t] = self.norms[i](alpha * self.drop(self.a_linears[i](m)) + (1 - alpha) * h[t])
        return out


class CWPyG(nn.Module):
    def __init__(self, data, d=128, heads=2, layers=5, dropout=0.5):
        super().__init__()
        self.projections = nn.ModuleList(Project(data[t].x.size(1), d) for t in TYPES)
        self.hgts = nn.Module()
        self.hgts.adapt_ws = nn.ModuleList(nn.Linear(d, d) for _ in TYPES)
        self.hgts.gcs = nn.ModuleList(RelationLayer(d, heads, dropout) for _ in range(layers))
        self.hgts.out = nn.Linear(d, d)
        self.predictor = nn.Module()
        # Preserve seeded initialization order: retain the original output
        # projection and initialize the expanded input projection last.
        nn.Linear(3 * d, d)
        output = nn.Linear(d, 1)
        self.predictor.net = nn.Sequential(nn.Linear(4 * d, d), nn.LeakyReLU(),
                                           nn.Dropout(0.1), output)

    def encode(self, data, features=None):
        x = data.x_dict if features is None else features
        h = {t: F.gelu(self.hgts.adapt_ws[i](self.projections[i](x[t].float())))
             for i, t in enumerate(TYPES)}
        for layer in self.hgts.gcs:
            h = layer(h, data.edge_index_dict)
        return {t: self.hgts.out(h[t]) for t in TYPES}

    def decode(self, h, pairs):
        a, b = h['lnc'][pairs[:, 0]], h['stress'][pairs[:, 1]]
        return self.predictor.net(torch.cat([a + b, a * b, a, b], dim=1)).squeeze(-1)

    def forward(self, data, pairs):
        return self.decode(self.encode(data), pairs)

