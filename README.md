# CW-HGT: A Community-Guided Walk for Heterogeneous Graph Sparsification in Plant lncRNA–Abiotic Stress Association Prediction

CW-HGT uses a community-guided walk to sparsify similarity graphs before applying a heterogeneous graph transformer implemented in PyTorch Geometric (PyG).

The graph has 610 nodes (157 lncRNAs, 407 miRNAs, and 46 stress labels), 226 lncRNA–stress associations, 689 miRNA–stress associations and 198 predicted lncRNA–miRNA interactions. CW retains 253 of 9,150 directed similarity edges on the primary split.

## Contents

- `pnc_input/`: curated PncStress sequence, structure, and lncRNA–stress / miRNA–stress associations, with source mapping and checks.
- `psrna/`: lncRNA–miRNA associations used to construct the heterogeneous graph.
- `graph/`: node index, feature matrices, similarity graphs, relation matrices, frozen splits, negative pools, and independent verification code.
- `code/`: CW walk, graph utilities, model, and training primitives.
- `retrain/`: training, replay, and reporting scripts and frozen run summaries.
- `external/`: external-baseline inputs, outputs, and verification scripts.
- `s8/`: supplementary candidate-ranking tables and checks.

## Reproduce or verify

Run from the repository root. The following checks require NumPy, pandas, SciPy and scikit-learn:

```sh
python prepare.py
python pnc_input/verify.py
python graph/verify.py
python s8/check.py
```

To recompute metrics from the stored predictions without training, run these commands in order. They rewrite the corresponding result tables, so use a working copy if you want to preserve the original files.

```sh
python retrain/evaluate.py         # Primary holdout: main models and references (Table III)
python retrain/cv_report.py        # Ten-fold graph comparisons and score decomposition (Table IV)
python retrain/extended_report.py  # Ablations, sampling, cold starts and species holdouts
python external/report.py          # Four external baselines and combined comparison (Tables III and V)
```

See `external/tables/comparison.csv` for the combined comparison. For fresh training, work in a separate copy to preserve the frozen results. Use `python retrain/runner.py` for the primary models and `python retrain/cv_train.py 1` for cross-validation. The shared external training driver `python external/fit.py 1` additionally imports DGL for MFGNN. `python external/verify.py` replays checkpoints only after training, not from the distributed predictions alone. The numeric argument specifies the number of workers.

Graph generation additionally uses scikit-network. The released frozen artifacts permit verification without rerunning model training. Training scripts accept the frozen inputs in this directory and write run outputs locally; large intermediate checkpoints are intentionally not included.

## Data provenance and licensing

PncStress provides the curated stress associations. The 198 auxiliary interactions are within-species psRNATarget predictions (Schema V2, expectation score ≤ 5), not curated GreeNC interactions. See `pnc_input/nodes.csv` for sequence provenance. The PncStress and GreeNC articles are licensed under CC BY 4.0 and CC BY-NC 4.0 respectively; article licenses do not necessarily cover database exports. miRBase describes its reference data as public domain. Ranger retains its upstream Apache-2.0 notice in `code/ranger.py`.

The CW-HGT software in this repository is provided under the repository-level license. Third-party data and software retain their own terms; users are responsible for checking those terms before redistribution or commercial use.
