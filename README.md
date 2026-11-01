# CW-HGT

The model for lncRNA-abiotic stress association predictions using causal walk and heterogeneous graph transformer.

> **2026-11-01 current revision protocol:** fixed 8:1:1 positive-edge split
> (202/25/25), disjoint sampled-negative pools, all-node walk starts, and
> validation-loss early stopping with patience 20 and best-checkpoint restoration.
> The current entry explicitly uses binary perturbation U and fixed 30% feature
> masking on U=1 during training; validation and test use original features.
> The four-model entry point is `code/experiments/run_fixed_811.py --splits
> <revision-root>/splits --out <new-output-directory>`; run from a directory
> containing `dataset/`. Historical CV entry points retain their old protocols.

> **2026-10-29 — code corrections.** The causal-walk core was rewritten to match
> the C-GraphSAGE formulation it borrows from (label encoding, weight formula,
> deterministic transition scores, smoothed conditional probabilities, path
> edges instead of a star, unified walk length, cosine kNN, leave-target-out case
> study). See [CHANGES.md](CHANGES.md) for the item-by-item list, the new tests,
> and the caveats — notably that every previously reported number has to be
> regenerated with the corrected code.

## Repository structure

```
code/     Source code of the model
dataset/  lncRNA / miRNA / stress data for eight plant species
```

`dataset/` covers *Arabidopsis thaliana*, *Gossypium hirsutum*, *Hordeum vulgare*,
*Medicago truncatula*, *Oryza sativa*, *Populus trichocarpa*, *Triticum aestivum*
and *Zea mays* (per-species `*_lncRNA.fa`, `*_lncRNA_stress.csv`, `*_miRNA.fa`,
`*_miRNA_stress.csv` and `mi_lnc.txt`).

## Code layout

| Path | Role |
| --- | --- |
| `code/main.py`, `code/new_main.py` | Training / evaluation entry points; CLI arguments are defined in `code/set_params.py` |
| `code/CausalWalk.py` | Causal walk sampling over the lncRNA–miRNA–stress graph |
| `code/causal_core.py` | Pure-NumPy reference implementation of the CW numerics (no DGL/torch) |
| `code/knn_graphs.py` | Cosine top-k similarity edges; noisy variant behind a flag |
| `code/CW_GNN.py`, `code/CW_HGT.py`, `code/GNNs.py`, `code/models.py` | Graph encoder and heterogeneous graph transformer modules |
| `code/bulit_graphs/` | Heterogeneous graph construction; `code/bulit_graphs/ab_graphs/` holds the ablation variants |
| `code/c_utils.pyx`, `code/c_utils.c`, `code/setup.py` | Cython helper used by the walk sampler |
| `code/CaseStudy.py`, `code/draw_auc.py`, `code/MetaRelationAttentionAnalysis.py`, `code/CGRepresentation.py`, `code/CW_ays.py` | Analysis and plotting scripts |
| `code/tests/` | Unit tests, Cython parity tests and end-to-end smoke tests |
| `code/environment.yaml`, `code/requirements.txt` | Environment specification |

## Usage

From a working directory that contains `dataset/adj` and `dataset/sim`:

```bash
python <repo>/code/new_main.py --DataClass lnc_mi_stress_graphs --pre_edge_type l_s --walk_type CW
```

`new_main.py` is the single entry point; `main.py` is deprecated and forwards to
it. Flags that select the causal formulation (all defaults reproduce the
corrected, non-perturbing configuration):

| Flag | Default | Meaning |
| --- | --- | --- |
| `--causal_mode` | `structural` | `U` = degree bucket of the fold's training graph. `perturb` = CG-faithful (`U=1` marks perturbed nodes), `random` = legacy random `U` (reproduction only) |
| `--perturb_mode` | `none` | `none` / `dropout` / `gaussian` feature perturbation for the `U=1` nodes |
| `--weight_smoothing` | `1.0` | Laplace pseudo-count in `p(community \| context)` |
| `--walk_backend` | `python` | `python` = `causal_core` reference; `cython` = compiled `c_utils` |
| `--walk_type` | `CW` | `CW` / `RW` / `N2VRW` / `None`; `walk_length` counts nodes for all of them |
| `--knn_noise` | off | restore the legacy "k nearest + k farthest" similarity graph |
| `--walk_symmetrize` | off | add reverse edges to the CW subgraph |

The walk sampler uses the compiled `c_utils` extension; prebuilt Windows
binaries for Python 3.9 and 3.11 are included. **They were built from the
pre-correction `c_utils.pyx` and must be rebuilt** before `--walk_backend
cython` can be used:

```bash
cd code && python setup.py build_ext --inplace
python -c "import c_utils; print(c_utils.__file__)"   # confirm the new binary is loaded
```

Tests:

```bash
python -m unittest discover -s code/tests -t code -v
```
