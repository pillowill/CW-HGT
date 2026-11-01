# -*- coding: utf-8 -*-
"""
@Time ： 2024/6/5 17:19
@Auth ： He Yu
@File ：main.py
@IDE ：PyCharm

DEPRECATED entry point.

This module used to be a second, divergent training loop.  Its ``test()``
rebuilt the causal-walk subgraph from the **test** graph::

    te_hg = pos_g
    adj = data.get_adj(te_hg)          # <- adjacency of the fold's test edges
    model = CW_GNN(..., adj, ...)      # <- new Louvain labels and walks on it

so even though the trained weights were reloaded, Louvain community detection,
the CW weights and the CW subgraph of that call were derived from a graph that
contains the positive pairs being predicted.  It also passed the wrong number of
positional arguments to ``CW_GNN`` and unpacked three return values from a
four-value call, i.e. it could not run against the current ``CW_GNN``.

``new_main.py`` is the single supported entry point: it builds the adjacency
from the training graph of each fold and uses it for training *and* testing,
and ``te_hg`` only supplies the pairs to be scored.

This file now forwards to ``new_main`` so that existing commands keep working:

    python main.py --DataClass lnc_mi_stress_graphs --pre_edge_type l_s
"""
import os
import runpy
import sys
import warnings

_NEW_MAIN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "new_main.py")


def main():
    warnings.warn(
        "main.py is deprecated and now forwards to new_main.py; "
        "the old test()-on-test-graph logic has been removed.",
        DeprecationWarning,
        stacklevel=2,
    )
    print("[main.py] deprecated entry point -> running new_main.py", file=sys.stderr)
    runpy.run_path(_NEW_MAIN, run_name="__main__")


if __name__ == "__main__":
    main()
