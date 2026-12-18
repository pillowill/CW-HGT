# CW-HGT: A Community-Guided Walk for Heterogeneous Graph Sparsification in Plant lncRNA–Abiotic Stress Association Prediction

**Current manuscript:** use [v5.5](v5.5/) for the PyTorch Geometric implementation, processed data (610 nodes, 226 target associations), frozen splits and results. Run commands from that directory.

## Historical version (not used for the revised manuscript)

Official implementation, processed datasets, frozen evaluation splits, and experimental results for:

> **CW-HGT: Predicting Plant lncRNA–Abiotic Stress Associations via Causal Walk Heterogeneous Graph Transformer**  
> *(Submitted to IEEE Transactions on Computational Biology and Bioinformatics)*

---

## Overview

**CW-HGT** predicts plant lncRNA–abiotic stress associations on a three-entity **lncRNA–miRNA–stress (LMS)** heterogeneous graph using:

1. **ICFW-guided Causality-Inspired Walk (CW):** Partitions the training graph $G_{\mathrm{train}}$ via Louvain community detection, assigns inverse community-frequency weights (ICFW, $\tilde{\gamma} = 2.0$), and performs deterministic second-order greedy walks ($L_{\mathrm{walk}} = 5, p = 4, q = 3$) to sparsify the three within-type $k$NN similarity subgraphs ($10{,}875 \to 310$ directed edges, $2.85\%$) while retaining all cross-type relations in full.
2. **Meta-Path-Free HGT Encoder & Pair-Level MLP Decoder:** Performs heterogeneous mutual attention, message passing, and aggregation over the walk-induced auxiliary subgraph $A_{\mathrm{CW}}^{\mathrm{LMS}}$, followed by a two-layer pair-level MLP decoder trained with a composite BCE + pairwise margin ranking objective $\mathcal{L}(\omega)$.
3. **Optional CB-IPW Extension for Cross-Species Transfer:** Computes back-door-inspired inverse-probability pair weights $\omega_i$ over stress-degree strata $S_{\mathrm{deg}}(s)$ strictly from $G_{\mathrm{train}}$ ($\gamma = 1.0, \rho_{\max} = 5.0$) to mitigate stress-training-degree bias in eight-species leave-one-species-out (LOSO) evaluation.

---

## Repository Structure

```text
CW-HGT/
├── README.md
├── LICENSE
├── requirements.txt
├── code/                     # Core model, preprocessing, graph builders, and leakage-free runner
│   ├── bulit_graphs/         # LMS heterogeneous graph builders
│   ├── experiments/          # Leakage-free data loader, splits, early stopping, holdouts, runner
│   ├── tests/                # DGL compatibility shim and core unit tests
│   ├── causal_core.py        # Louvain community detection + ICFW + greedy second-order CW
│   ├── CausalWalk.py         # Walk interfaces (CW, RW, Node2Vec RW)
│   ├── CGRepresentation.py   # 192-D CGRNA sequence/secondary-structure feature encoder
│   ├── CW_GNN.py             # HGT encoder over walk-induced auxiliary subgraph
│   ├── CW_HGT.py             # CW-HGT model with pair-level MLP decoder
│   ├── GNNs.py               # Heterogeneous Graph Transformer layers
│   ├── data_process.py       # Dataset preprocessing and feature generation
│   ├── knn_graphs.py         # Cosine kNN similarity subgraph construction
│   ├── models.py             # Model wrappers
│   ├── new_main.py           # Training loop and composite loss
│   ├── ranger.py             # Ranger optimizer (Apache-2.0)
│   ├── set_params.py         # Default hyperparameters
│   └── utils.py              # Evaluation metrics and helpers
├── dataset/                  # Raw eight-species data + processed IDs, edge lists, features & kNN
│   ├── <Species>/            # Raw FASTA, PncStress CSV, and psRNATarget mi_lnc.txt (8 species)
│   ├── lnc_ids.csv           # 175 unique lncRNAs
│   ├── mi_ids.csv            # 500 unique miRNAs
│   ├── stress_ids.csv        # 50 abiotic stresses (49 named categories + 1 combined stress)
│   ├── adj/                  # Deduplicated edge lists (252 L–S, 940 L–M, 828 M–S)
│   └── sim/                  # Precomputed CGRNA/FastText features, similarity matrices & scripts
├── splits/                   # Frozen leakage-free splits, disjoint negative pools, and manifests
│   ├── fixed_8_1_1_seed1000/ # Primary 8:1:1 split (Tables II–IV)
│   ├── E5_lnc_cold/          # Cold-start held-out lncRNAs (Table V)
│   ├── E5_stress_cold/       # Cold-start held-out stresses (Table V)
│   └── E5_loso/              # Eight-species LOSO folds (Tables VI–VIII)
├── scripts/                  # Reproducible experiment and plotting entrypoints
│   ├── run_primary_and_decoder.py   # Primary 8:1:1 benchmark & decoder ablation
│   ├── run_similarity_baseline.py   # Parameter-free Similarity baseline
│   ├── run_walk_weight_ablation.py  # ICFW vs. Uniform vs. Conditional walk ablation
│   ├── run_lms_ablation.py          # Auxiliary subgraph ablation (w/o L-L, M-M, S-S, L-M, M-S)
│   ├── run_cb_ipw_core.py           # CB-IPW & CB-Resample core implementation
│   ├── run_loso_cb_ipw.py           # Eight-species Standard & Stress-matched LOSO
│   ├── run_coldstart_and_ratios.py  # Cold-start, multi-stress holdout, and neg-sampling ratios
│   └── plot_fig3.py                 # Generate Fig. 3 (sparsification + S_deg rebalancing)
└── results/                  # Verified JSON/CSV experimental outputs reproducing all paper tables
```

---

## Processed Dataset Summary

After sequence verification (GreeNC / miRBase), global ID mapping, and association deduplication across the eight plant species (*A. thaliana*, *G. hirsutum*, *H. vulgare*, *M. truncatula*, *O. sativa*, *P. trichocarpa*, *T. aestivum*, and *Z. mays*):

| Entity / Relation | Source | Count in Final LMS Graph |
|---|---|---:|
| lncRNAs | PncStress / GreeNC | 175 |
| miRNAs | PncStress / miRBase | 500 |
| Abiotic stresses | PncStress | 50 (49 named + 1 combined) |
| lncRNA–stress (target) | PncStress (curated) | 252 |
| miRNA–stress (auxiliary) | PncStress (curated) | 828 |
| lncRNA–miRNA (auxiliary) | psRNATarget (predicted) | 940 |
| Within-type $k$NN similarity ($k=15$) | CGRNA / FastText cosine | 10,875 directed (310 retained by CW, 2.85%) |

---

## Installation

Python 3.9–3.11 with PyTorch and DGL is recommended:

```bash
pip install -r requirements.txt
```

Install the matching `torch` and `dgl` wheels for your CUDA/CPU environment following the official PyTorch and DGL instructions.

---

## Reproducing Paper Experiments

All scripts run from the repository root using frozen splits under `splits/` and random seeds `3047, 3048, 3049`:

```bash
# 1. Primary 8:1:1 benchmark & decoder ablation (Table II, Supplementary Section S4.2)
python scripts/run_primary_and_decoder.py

# 2. Parameter-free Similarity baseline (Table II)
python scripts/run_similarity_baseline.py

# 3. Walk-weighting ablation: ICFW vs. Uniform vs. Conditional (Table IV, Table S3)
python scripts/run_walk_weight_ablation.py

# 4. LMS auxiliary-subgraph ablation (Table IV)
python scripts/run_lms_ablation.py

# 5. Cold-start, multi-stress holdout, and training negative-sampling ratios (Tables III & V)
python scripts/run_coldstart_and_ratios.py

# 6. Eight-species Standard & Stress-matched LOSO with CB-IPW / CB-Resample / Shuffled (Tables VI–VIII)
python scripts/run_loso_cb_ipw.py

# 7. Generate publication Fig. 3 (outputs results/Fig3.png and results/Fig3.pdf)
python scripts/plot_fig3.py
```

---

## Key Verified Results

Pre-computed experiment outputs matching the manuscript are archived in `results/` (see [`results/README.md`](results/README.md)):

- **Primary 8:1:1 split (Table II):** CW-HGT achieves **0.9403 ± 0.0067 AUC**, **0.8914 ± 0.0192 AP**, and **0.9231 ± 0.0000 F1** while retaining only **2.85%** (310 / 10,875) of directed within-type similarity edges (vs. full-graph HGT: 0.9333 AUC / 0.8734 AP; w/o ICFW: 0.9339 AUC / 0.8783 AP at 7.91% edges).
- **Training negative ratios (Table III):** CW-HGT reaches **0.9563 ± 0.0037 AUC** and **0.9470 ± 0.0099 AP** at 1:5.
- **Cold-start boundaries (Table V):** Held-out lncRNAs **0.9187 ± 0.0057 AUC**; held-out abiotic stresses **0.4938 ± 0.1358 AUC**; multi-stress holdout **0.4289 ± 0.0054 AUC**.
- **Eight-species LOSO transfer (Tables VI–VIII):**
  - Standard LOSO (weighted): CW-HGT **0.7482 AUC / 0.7714 AP** → CW-HGT + CB-IPW **0.7543 AUC / 0.7821 AP** (vs. CB-IPW-Shuffled: 0.7495 / 0.7724; GCLMTP-RF: 0.7534 / 0.7775).
  - Stress-matched LOSO (weighted): CW-HGT **0.5288 AUC / 0.5323 AP** → CW-HGT + CB-IPW **0.5553 AUC / 0.5461 AP** (vs. CB-IPW-Shuffled: 0.5303 / 0.5336).

---

## License

This project is released under the MIT License (see [LICENSE](LICENSE)). `code/ranger.py` is distributed under the Apache License 2.0 by its original authors.
