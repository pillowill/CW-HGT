# CW-HGT training

Run from the repository root with Python 3.10 or later. Install a CUDA-enabled PyTorch build compatible with your driver, then install NumPy and PyTorch Geometric. The frozen-input trainer uses `numpy>=1.23`, `torch>=2.0` and `torch-geometric>=2.5`. The Ranger optimizer is included. DGL, a graph rebuild and pretrained checkpoints are not required. A tested environment is Python 3.13.13, NumPy 2.3.5, PyTorch 2.11.0+cu126 and PyG 2.8.0.

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python retrain/run.py cv --folds 1 --seeds 3047 --output runs/example
```

CUDA is the default; use `--device cpu` to opt into CPU training. Jobs run sequentially. A job writes to `<output>/<split>/<arm>_<seed>/` and refuses to overwrite an existing job directory, even after an interrupted run. Use a fresh output root or select missing folds and seeds. Examples below use separate roots.

## Experiments

```bash
python retrain/run.py cv --output runs/cv
python retrain/run.py ablation --output runs/ablation
python retrain/run.py sensitivity --output runs/sensitivity
python retrain/run.py cold --output runs/cold
python retrain/run.py loso --output runs/loso
python retrain/run.py ratio --output runs/ratio
python retrain/run.py noise --output runs/noise
```

Use `--list` to show the exact arm names for one suite. `--arms`, `--folds` and `--seeds` accept space-separated values. For example:

```bash
python retrain/run.py ablation --list
python retrain/run.py ablation --arms Full RW N2V ARN noLL --folds 1 2 --seeds 3047 --output runs/controls
python retrain/run.py ratio --arms CW-M3 RW-R10 --folds 1 --output runs/ratio-example
python retrain/run.py noise --arms CW-noise1 Conditional-noise3 --folds 1 --output runs/noise-example
```

- **cv** trains CW on folds 1–10. The same splits are used for ablation, sensitivity, ratio and noise. Each split has independent training, validation and test pairs.
- **ablation** covers alternative walks and within-type graphs, degree and random controls, relation masks, normalization by active relation count, training-negative controls, stress-degree weighting (`CB`) and dot-product decoders. `MaskLS` keeps only the two directions of the lncRNA–stress relation; `MaskMi` masks all miRNA relations. Masking retains all node types.
- **sensitivity** varies walk length (`L` counts nodes), walk biases (`p`, `q`), neighborhood size (`k`), encoder dropout (`drop1`, `drop3`), width and depth. For example, `d64L3_p1` uses width 64, three layers and dropout 0.1. The reference is CW with length 5, p=4, q=3 and k=15. Only fold 7 has additional edges at length 7; `L7` runs on that fold only. Reuse `L6` on the other folds for a length-7 comparison.
- **cold** runs the named `cold_lnc`, `cold_stress` and `multi` splits. It does not accept `--folds`.
- **loso** runs leave-one-species-out folds 1–8 with CW and CB. See `graph/splits.csv` for held-out species and split counts.
- **ratio** uses nested lncRNA-matched (`M1`, `M3`, `M5`, `M7`) or random (`R1`, `R3`, `R5`, `R10`) negatives per positive for CW, Full, RW and N2V. Only the training negatives and corresponding loss change. `CW-M1` is the CW reference; `CW-R1` corresponds to `RandomNeg`.
- **noise** adds low-similarity neighbors within each node type, up to 15, 30 or 45 per node at levels 1–3, capped by available non-neighbors. Use the corresponding clean CV or ablation arm as level zero. Cross-type training edges stay fixed.

## Training protocol

Default seeds are **3047, 3048, 3049**. The trainer resets PyTorch before model construction and uses a seeded NumPy mask for feature perturbation. The Conditional walk uses a separate context seed (`seed + 104729`); the permuted control uses `61100 + fold`. Frozen split and control arrays do not change with a new model seed.

The default encoder uses width 128, five layers, two attention heads and dropout 0.5. The prediction MLP receives four consecutive blocks `[a + b, a * b, a, b]`, where `a` and `b` are the lncRNA and stress embeddings. Its hidden layer has width 128, LeakyReLU and dropout 0.1. The extra initialization draw in `code/pyg_cw.py` preserves the seeded parameter order; it is not a trainable layer.

CV uses `A2` and the named cold and LOSO splits use `A0` unless an arm overrides sampling. Each epoch uses a full-graph update with perturbed features, Ranger (learning rate 0.005, weight decay 0.001) and equal weights for binary cross-entropy with logits and the margin loss. Validation uses clean features and the standard paired loss. Training stops after 20 epochs without a strict validation improvement or at epoch 200. Scores come from the best validation checkpoint. PyTorch versions and GPU kernels can introduce numerical differences.

## Inputs and outputs

`graph/<split>/` supplies `graph.npz`, `cw.npz` and `split.npz`. `retrain/inputs/cv/NN/edges.npz` stores ordered within-type edge indices from the training graphs, checked for equality across the three seeds. `design.npz` supplies nested negative arrays; `noise1.npz` through `noise3.npz` supply perturbed graphs, labels and edge indices. Seeded walks are constructed at runtime. These inputs are paired with the supplied splits; do not mix them with a different graph or fold assignment.

Each job saves `best.pt` (model state), `history.csv` (epoch losses), `scores.npy` (157 × 46 logits), `train_neg.npy`, `intra.npz` (within-type edges) and `run.json` (configuration, epoch selection and test AUC against `E` and `EN`). The trainer does not aggregate folds or compute separate candidate-pool ranking reports.
