"""Relation deletion must preserve nodes, features, and all other relations."""
import unittest
import torch
import dgl
from experiments.network_ablation import REMOVED,remove_relation


class TestNetworkAblation(unittest.TestCase):
    def test_delete_each_relation_without_affecting_the_original_or_other_relations(self):
        etypes=[('lnc','l_l','lnc'),('lnc','l_m','mi'),('lnc','l_s','stress'),
                ('mi','m_l','lnc'),('mi','m_m','mi'),('mi','m_s','stress'),
                ('stress','s_l','lnc'),('stress','s_m','mi'),('stress','s_s','stress')]
        graph=dgl.heterograph({et:([0],[1]) for et in etypes},
                             num_nodes_dict={'lnc':3,'mi':4,'stress':3})
        graph.ndata['h']={t:torch.arange(graph.num_nodes(t)*2).reshape(-1,2) for t in graph.ntypes}
        for condition,removed in REMOVED.items():
            with self.subTest(condition=condition):
                ablated=remove_relation(graph,condition)
                for et in etypes:
                    self.assertEqual(graph.num_edges(et),1)
                    self.assertEqual(ablated.num_edges(et),0 if et in removed else 1)
                    if et not in removed:
                        for a,b in zip(ablated.edges(etype=et),graph.edges(etype=et)):
                            torch.testing.assert_close(a,b)
                for t in graph.ntypes:
                    self.assertEqual(ablated.num_nodes(t),graph.num_nodes(t))
                    torch.testing.assert_close(ablated.nodes[t].data['h'],graph.nodes[t].data['h'])


if __name__=='__main__':unittest.main()
