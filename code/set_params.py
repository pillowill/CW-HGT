# -*- coding: utf-8 -*-
"""
@Time ： 2024/9/9 16:49
@Auth ： He Yu
@File ：set_params.py
@IDE ：PyCharm
@Function ：Command-line parameters

Defaults changed with the causal-walk corrections (see CHANGES.md):

* ``WalkLength``/``nLayers``/``nHeaders`` used to default to ``0``, which builds
  a degenerate 0-node walk and a 0-layer HGT; they now default to the
  configuration the reported models were trained with (5 / 5 / 2);
* ``n_workers`` defaults to 1: the walk is cheap per node and a process pool on
  Windows re-imports the module in every worker for no measurable gain;
* the new flags below expose the CG-faithful switches instead of hard-coding
  them: ``--causal_mode``, ``--perturb_mode``, ``--weight_smoothing``,
  ``--walk_backend``, ``--knn_noise``, ``--walk_symmetrize``.
"""
import argparse
import sys
from bulit_graphs import lnc_mi_stress_graphs, lnc_stress_graphs, mi_stress_graphs


def get_args():
    # epoch; 100; 200
    # random_seed: l-s: 12312, m-s: 123
    # 数据集 预测类型 游走类型 游走长度 epoch knn 随机种子 layers headers
    init_args = ['lnc_mi_stress_graphs', 'l_s', 'CW', 5, 200, 15, 123, 5, 2]
    parser = argparse.ArgumentParser(description='CW-GNN')
    # parameters of dataset
    parser.add_argument('--DataClass', type=str, default=init_args[0],
                        choices=['lnc_mi_stress_graphs', 'lnc_stress_graphs', 'mi_stress_graphs'])
    parser.add_argument('--random_seed', type=int, default=init_args[6])
    parser.add_argument('--pre_edge_type', type=str, default=init_args[1], choices=['l_s', 'm_s'],
                        help='to choose the prediction edge type in Graph')
    parser.add_argument('--num_lnc', type=int, default=175)
    parser.add_argument('--num_mi', type=int, default=500)
    parser.add_argument('--num_stress', type=int, default=50)
    parser.add_argument('--seed', type=int, default=3047, help='fix random seed if needed')
    parser.add_argument('--num_NegativeSample', type=int, default=1, help='construct n-times negative sample graph')
    parser.add_argument('--kNN', type=int, default=init_args[5])
    parser.add_argument('--kFold', type=int, default=10)
    parser.add_argument('--knn_noise', action='store_true',
                        help='add the k least-similar neighbours to every similarity block '
                             '(legacy "noisy kNN" graph; off = plain cosine top-k)')
    # parameters of walk algorithm
    parser.add_argument('--n_workers', type=int, default=1,
                        help='number of CPU processes for the causal walk (1 = sequential)')
    parser.add_argument('--walk_type', type=str, default=init_args[2], choices=['None', 'CW', 'N2VRW', 'RW'])
    parser.add_argument('--p', type=float, default=4)
    parser.add_argument('--q', type=int, default=3)
    parser.add_argument('--NumMultiWalk', type=int, default=1, help='the number of multi-walk')
    parser.add_argument('--WalkLength', type=int, default=init_args[3],
                        help='number of nodes in a walk (transitions = WalkLength - 1)')
    parser.add_argument('--weight_smoothing', type=float, default=1.0,
                        help='Laplace pseudo-count for p(community | context)')
    parser.add_argument('--walk_backend', type=str, default='python', choices=['python', 'cython'],
                        help='python = causal_core reference; cython = compiled c_utils (build it first)')
    parser.add_argument('--walk_symmetrize', action='store_true',
                        help='add the reverse edge for every CW path edge')
    parser.add_argument('--walk_start_type', type=str, default='all',
                        choices=['auto', 'lnc', 'mi', 'all'],
                        help='all/auto = one walk per graph node (manuscript protocol); '
                             'lnc/mi = type-specific starts for historical comparisons')
    parser.add_argument('--weight_mode', type=str, default='inverse_conditional',
                        choices=['inverse_conditional', 'community_frequency', 'uniform'],
                        help='node re-weighting used by the CW walk (ablation knob)')
    parser.add_argument('--selection', type=str, default='greedy',
                        choices=['greedy', 'prob', 'epsilon_greedy', 'top_p'],
                        help='greedy = argmax; prob = sample from scores; '
                             'epsilon_greedy = argmax with random exploration; '
                             'top_p = nucleus sampling')
    parser.add_argument('--epsilon', type=float, default=0.1,
                        help='exploration rate for --selection epsilon_greedy')
    parser.add_argument('--top_p', type=float, default=0.9,
                        help='nucleus size for --selection top_p')
    parser.add_argument('--walk_target', type=str, default='none', choices=['none', 'stress'],
                        help='bias the walk towards the prediction target (stress nodes)')
    parser.add_argument('--target_bonus', type=float, default=2.0,
                        help='score multiplier for target-type candidates when --walk_target is set')
    parser.add_argument('--subgraph_budget', type=int, default=0,
                        help='cap the CW subgraph to this many edges (same budget for every walk variant; 0 = off)')
    parser.add_argument('--edge_weight_mode', type=str, default='none', choices=['none', 'causal'],
                        help='causal = feed the per-edge causal weight to the HGT attention as a bias')
    parser.add_argument('--subgraph_mode', type=str, default='walk', choices=['walk', 'random_prune'],
                        help='walk = CW subgraph; random_prune = random edges with the same per-block counts')
    parser.add_argument('--WalkSavePath', type=str,
                        default=f'./trained_models/cache_walks/{init_args[0]}/{init_args[1]}/single_path/{init_args[2]}'
                        , help='the save path of walk, json file')
    # parameters of the context variable U and the optional feature perturbation
    parser.add_argument('--causal_mode', type=str, default='structural',
                        choices=['structural', 'perturb', 'random'],
                        help='structural: U = degree bucket of the training graph (no perturbation); '
                             'perturb: CG-faithful, U=1 marks the nodes whose features are perturbed; '
                             'random: legacy random U, kept only to reproduce the old numbers')
    parser.add_argument('--context_buckets', type=int, default=3,
                        help='number of degree buckets for --causal_mode structural')
    parser.add_argument('--perturb_mode', type=str, default='none',
                        choices=['none', 'dropout', 'gaussian'],
                        help='feature perturbation applied to the U==1 nodes (none = clean features)')
    parser.add_argument('--perturb_drop_rate', type=float, default=0.3)
    parser.add_argument('--perturb_noise', type=float, default=1.0,
                        help='noise scale (in per-feature standard deviations) for --perturb_mode gaussian')
    # parameters of GNN algorithm
    parser.add_argument('--HidDim', type=int, default=128)
    parser.add_argument('--OutDim', type=int, default=128)
    parser.add_argument('--nLayers', type=int, default=init_args[7])
    parser.add_argument('--nHeaders', type=int, default=init_args[8])
    parser.add_argument('--ModelSavePath', type=str,
                        default=f'./trained_models/{init_args[0]}/{init_args[1]}/{init_args[2]}/single_path/outer_path',
                        help='weight of cf loss')
    parser.add_argument('--isHetero', type=bool, default=True, choices=[True, False],
                        help='to help choice hetero GNN or homo GNN')
    # parameters of model training
    parser.add_argument('--epochs', type=int, default=init_args[4])
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--lr', type=float, default=0.005)
    parser.add_argument('--weight_decay', type=float, default=0.001)

    parser.add_argument('--name', type=str, default='debug', help='name for this run for logging')
    args = parser.parse_args()
    args.argv = sys.argv

    return args


if __name__ == '__main__':
    args = get_args()
