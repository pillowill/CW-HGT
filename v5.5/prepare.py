"""Validate the frozen v5.5 release inputs and exported graph artifacts.

The source sequence/structure and association tables are already included under
pnc_input/. To regenerate graph/split artifacts, run graph/build.py in the
published environment; this script deliberately does not copy from another
checkout or silently overwrite the frozen release.
"""
from pathlib import Path
import csv
import numpy as np

root = Path(__file__).resolve().parent

def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

nodes = rows(root / "pnc_input/nodes.csv")
lnc = rows(root / "pnc_input/lnc_stress.csv")
mi = rows(root / "pnc_input/mi_stress.csv")
with np.load(root / "graph/relations.npz") as rel:
    assert rel["LS_all"].shape == (157, 46)
    assert rel["MS"].shape == (407, 46)
    assert int(rel["LS_all"].sum()) == len(lnc) == 226
    assert int(rel["MS"].sum()) == len(mi) == 689
assert len(nodes) == 564  # 157 lncRNAs + 407 miRNAs; stress nodes are separate.
assert len(rows(root / "psrna/mi_lnc.csv")) == 198
print("v5.5 frozen inputs validated: 157 lncRNAs, 407 miRNAs, 46 stresses; 226 L-S, 689 M-S, 198 L-M associations")
