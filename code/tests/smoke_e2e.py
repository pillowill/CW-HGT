# -*- coding: utf-8 -*-
"""End-to-end smoke test of the corrected pipeline (1 fold, 1 epoch).

This is a *code* test, not an experiment: it checks that graph building, Louvain
labelling, the CW walk, CW-subgraph construction, HGT training and the per-fold
test call all still run after the corrections.  The numbers it prints are not
results.

Run from a directory that contains ``dataset/`` (the derived ``adj/`` and
``sim/`` inputs), for example::

    python <repo>/code/tests/smoke_e2e.py --epochs 1

Options after ``--`` are forwarded to ``new_main.py``.
"""
import argparse
import os
import runpy
import sys


def main():
    parser = argparse.ArgumentParser(add_help=True)
    parser.add_argument("--epochs", default="1")
    parser.add_argument("--folds", default="1")
    parser.add_argument("--walk-length", default="3")
    parser.add_argument("--layers", default="1")
    parser.add_argument("--headers", default="1")
    parser.add_argument("--causal-mode", default="structural")
    parser.add_argument("--perturb-mode", default="none")
    parser.add_argument("--walk-backend", default="python")
    parser.add_argument("--walk-type", default="CW")
    parser.add_argument("--knn-noise", action="store_true")
    parser.add_argument("--use-dgl-adj", action="store_true",
                        help="use DGL's own adj() (needs the dgl_sparse extension)")
    args = parser.parse_args()

    code_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, code_dir)

    if not os.path.isdir(os.path.join(os.getcwd(), "dataset")):
        raise SystemExit(f"no ./dataset in {os.getcwd()} - run from a directory that has one")

    if not args.use_dgl_adj:
        from tests import dgl_compat

        dgl_compat.install()
        print("[smoke] dgl_sparse workaround installed (get_adj -> NumPy)")

    sys.argv = [
        "new_main.py",
        "--DataClass", "lnc_mi_stress_graphs",
        "--pre_edge_type", "l_s",
        "--walk_type", args.walk_type,
        "--kFold", str(args.folds),
        "--epochs", str(args.epochs),
        "--WalkLength", str(args.walk_length),
        "--nLayers", str(args.layers),
        "--nHeaders", str(args.headers),
        "--causal_mode", args.causal_mode,
        "--perturb_mode", args.perturb_mode,
        "--walk_backend", args.walk_backend,
    ]
    if args.knn_noise:
        sys.argv.append("--knn_noise")

    print("[smoke] argv:", " ".join(sys.argv[1:]))
    runpy.run_path(os.path.join(code_dir, "new_main.py"), run_name="__main__")


if __name__ == "__main__":
    main()
