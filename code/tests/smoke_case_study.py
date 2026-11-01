# -*- coding: utf-8 -*-
"""Run ``CaseStudy.py`` with the dgl_sparse workaround installed.

``CaseStudy`` reads the packed adjacency through ``MYdataset.get_adj``, which
needs DGL's optional ``dgl_sparse`` extension.  This wrapper patches it (see
``tests/dgl_compat.py``) and then executes the script with ``__main__``
semantics, forwarding every argument.

Run from a directory that contains ``dataset/``::

    python <repo>/code/tests/smoke_case_study.py --case_epochs 1 --case_stress_names Salt Drought
"""
import os
import runpy
import sys

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE_DIR)

if not os.path.isdir(os.path.join(os.getcwd(), "dataset")):
    raise SystemExit(f"no ./dataset in {os.getcwd()} - run from a directory that has one")

from tests import dgl_compat  # noqa: E402

dgl_compat.install()
print("[case-smoke] dgl_sparse workaround installed (get_adj -> NumPy)")

runpy.run_path(os.path.join(CODE_DIR, "CaseStudy.py"), run_name="__main__")
