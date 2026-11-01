# -*- coding: utf-8 -*-
"""CLI bootstrap for the experiment scripts.

``set_params.get_args()`` is executed at *import time* by ``GNNs`` and
``CW_GNN``, so any script that imports the model must not leave its own
command-line flags in ``sys.argv``: ``argparse`` would reject them.

:func:`take_argv` copies the real command line and replaces ``sys.argv`` with a
neutral one before the model modules are imported.  Scripts then parse the
returned copy.
"""
from __future__ import annotations

import sys

NEUTRAL = ["experiment"]


def take_argv():
    """Return the real argv and neutralize ``sys.argv`` for ``set_params``."""
    argv = list(sys.argv)
    sys.argv[:] = NEUTRAL
    return argv
