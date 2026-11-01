"""Single-relation ablations of LMS, preserving all nodes and relation types."""
from collections import Counter
import numpy as np
import torch
import dgl
from causal_core import _iter_paths

REMOVED = {
    'wo_LL': [('lnc','l_l','lnc')],
    'wo_MM': [('mi','m_m','mi')],
    'wo_SS': [('stress','s_s','stress')],
    'wo_LM': [('lnc','l_m','mi'),('mi','m_l','lnc')],
    'wo_MS': [('mi','m_s','stress'),('stress','s_m','mi')],
}


def remove_relation(hg, condition):
    graph = hg.clone()
    for et in REMOVED[condition]:
        graph = dgl.remove_edges(graph, torch.arange(graph.num_edges(et)), etype=et)
    for et in hg.canonical_etypes:
        expected = 0 if et in REMOVED[condition] else hg.num_edges(et)
        assert graph.num_edges(et) == expected
    assert graph.ntypes == hg.ntypes and graph.canonical_etypes == hg.canonical_etypes
    assert all(graph.num_nodes(t) == hg.num_nodes(t) for t in hg.ntypes)
    return graph


def inspect_graphs(ds, bundle, condition, output=None):
    """Check both the walk input and final message graph after relation removal."""
    adj, model = bundle['adj'], bundle['model']
    removed = REMOVED[condition]
    input_counts = {}
    message_counts = {}
    for et in ds.hg.canonical_etypes:
        lo,hi = ds.block[et[0]]; a,b = ds.block[et[2]]
        count = int(np.count_nonzero(adj[lo:hi,a:b]))
        input_counts[et[1]] = count
        expected = (0 if et in removed else bundle['counts']['train_pos']
                    if et[1] in ['l_s','s_l'] else ds.hg.num_edges(et))
        assert count == expected, (condition, et, count, expected)
        message_counts[et[1]] = int(model._custom_g.num_edges(et))
        if et in removed:
            assert message_counts[et[1]] == 0, 'Removed relation was restored during graph assembly'
    paths = list(_iter_paths(model.causal_walks_dict))
    assert len(paths) == len(adj)
    assert sorted(int(p[0]) for p in paths) == list(range(len(adj)))
    for path in paths:
        for u,v in zip(path,path[1:]):
            assert adj[int(u),int(v)] != 0, 'Walk traversed an absent edge'
    assert model.start_nodes == list(range(len(adj)))
    report = {'condition':condition,'removed_relations':[et[1] for et in removed],
              'input_relation_counts':input_counts,'message_relation_counts':message_counts,
              'all_nodes_preserved':True,'all_nodes_start_walks':True,
              'walks_only_use_remaining_training_edges':True,
              'removed_relations_absent_from_message_graph':True,
              'path_length_counts':dict(Counter(map(len,paths)))}
    if output is not None:
        lengths = [len(p) for p in paths]
        np.savez_compressed(output,path_nodes=np.concatenate(paths),
                            path_offsets=np.r_[0,np.cumsum(lengths)])
    return report
