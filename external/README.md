# External predictors

Run from the repository root. `python external/report.py` needs only NumPy, pandas and SciPy. It reads the shared `graph/` splits and 180 frozen score grids in `external/results/`, recomputes `runs.csv` and `summary.csv` in memory, and checks both tables. No checkpoints or network access are required.

| Adaptation | Ten-fold AUC | Fixed-stress AUC | LOSO AUC | Strict LOSO AUC |
|---|---:|---:|---:|---:|
| MHRWR | .82137 | .54819 | .68621 | .50539 |
| MFGNN | .84778 | .54924 | .72390 | .54343 |
| CSGLMD | .93640 | .55654 | .76411 | .51166 |
| GCLMTP-RF | .92842 | .52159 | .76228 | .49565 |

## Protocol

Each fold uses only `T` for lncRNA–stress graph edges. Training negatives are `A2` for ten-fold CV and `A0` for leave-one-species-out (LOSO). Validation and test pairs use `V/VN` and `E/EN`. MHRWR propagates scores without negative labels (seed 0 denotes one deterministic run). The learned methods use seeds 3047–3049, Adam, at most 200 epochs and patience 20 on validation loss. GCLMTP-RF fits a 500-tree forest to embedding pairs at each epoch.

Grids index 157 lncRNAs by 46 stresses. Standard AUC, average precision and F1 use probabilities or MHRWR stationary scores. F1 uses the smallest validation threshold maximizing F1. `fixed` and `fixed_ap` rank raw scores against `pool` controls for the same stress, additionally matching the held-out species in LOSO. Undefined queries are omitted. Eligible positives receive equal weight. Strict LOSO covers 214 of 226 positives in four of eight species. Average seeds within splits, then report the ten-fold mean and sample SD or the positive-count-weighted LOSO mean.

## Retraining

The four upstream implementations are not bundled. Review the upstream terms and `setup_models.py` before use. If permitted, run the following from the repository root with Python 3.10+ and internet access:

```sh
python external/setup_models.py
```

This downloads pinned source files from the original GitHub repositories. It extracts the model definitions into the ignored local `external/adapted/` directory, removes MHRWR file output and replaces CSGLMD dataset-specific offsets with global indices. Inspect the generated files before training. No download is needed for `report.py`.

```sh
python external/fit.py --split loso/01 --model MFGNN
python external/fit.py
python external/report.py --rerun
```

The second command runs all remaining jobs. The last requires a complete run. Fresh outputs and checkpoints stay under `external/rerun/`; use a clean copy when changing environments. CV defaults to CUDA and LOSO to CPU. `--device cpu` permits CPU-only runs. Device, library and kernel changes can alter early stopping and scores.

Use the root requirements plus joblib and a compatible DGL build for MFGNN. Reference environment: Python 3.11, NumPy 1.26.4, SciPy 1.11.4, pandas 2.1.4, PyTorch 2.1.2+cu118, PyG 2.5.3, DGL 1.1.2+cu118 and scikit-learn 1.3.2. CV GCLMTP-RF used PyTorch 2.4.1+cu121 and scikit-learn 1.8.0; use `--model GCLMTP-RF` with the CV split selector in that environment. See `training.csv` for recorded devices and epochs.

## Attribution

Cite the original papers in [references.bib](references.bib). The local setup extracts the relevant components of [MHRWR](https://github.com/yangyq505/MHRWR) (transition matrix), [MFGNN](https://github.com/Chliming/MFGNN) (GIN), [CSGLMD](https://github.com/sheng-n/CSGLMD) (contrastive layers) and [GCLMTP](https://github.com/sheng-n/GCLMTP) (encoder and discriminator). The shared task adapter replaces upstream data loaders and training drivers. These scores describe adaptations, not the original benchmarks.

See the [project license](../LICENSE) for project code. Third-party code remains subject to its authors' terms. The project license does not grant additional rights to upstream components.
