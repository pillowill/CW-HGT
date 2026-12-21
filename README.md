# CW-HGT

CW-HGT: Predicting Plant lncRNA-Abiotic Stress Associations Based on Community-guided Walk Heterogeneous Graph Transformer

## Check the reported results

Run from this directory with Python assertions enabled. No GPU, network connection or training is needed. The first three commands require NumPy and pandas; add SciPy and scikit-learn for the remaining checks.

```sh
python pnc_input/verify.py
python graph/verify.py
python evaluate.py
python external/report.py
python s8/recompute.py
python controls/replay.py checked_controls
```

`evaluate.py` reconstructs the two training-free references and checks 21 methods, including Conditional, against `results/runs.csv` and `results/summary.csv`. It uses the saved fold scores under `results/scores/`, not rounded table entries. CW-HGT should yield AUC 0.9364, AP 0.9299, F1 0.8711 and fixed-stress AUC 0.5480. The last metric compares lncRNAs for the same stress; it is not the AUC on randomly sampled test pairs.

## Data and protocol

`pnc_input/` maps PncStress records to 157 lncRNAs, 407 miRNAs and 46 stresses. `psrna/mi_lnc.csv` contains within-species psRNATarget predictions, not experimentally confirmed interactions. The pipeline starts from processed inputs and does not submit sequences to an external service. See [graph construction](graph/README.md) for split files, feature regeneration and the optional fastText model.

Each of 226 known target pairs is tested once. Fold i uses the next fold for validation (10 wraps to 1) and the remaining eight for training. Only training target pairs enter the graph, in both directions. The default 1:1 training controls match the lncRNA; validation and test controls are sampled randomly from unrecorded pairs. Select the lowest threshold maximizing validation F1. Average repetitions within each fold before computing the mean and sample SD across folds. For fixed-stress AUC each eligible positive has equal weight within its fold.

## Train

Install PyTorch for your hardware and the dependencies in `requirements.txt`. For example, run one fit in a new output directory:

```sh
python retrain/run.py cv --arms CW --folds 1 --seeds 3047 --output reruns/example --device cuda
```

Omit `--folds` and `--seeds` for all ten folds and seeds 3047–3049. The PyG encoder uses five layers and two heads. The predictor concatenates the sum, elementwise product and two endpoint embeddings. Predictor selection used the same folds; the comparison is internal, not an independent evaluation. Fresh fits can vary across devices. See [training](TRAINING.md) and [external models](external/README.md) for experiment options and separate DGL requirements.

## Result files

- [GCN comparisons and two-hop analysis](controls/README.md): Table III, Section S4.1, Tables S24–S25 and Figs. S1–S3.
- Other results for Tables II–IV: `results/folds.csv`, `summary.csv` and `runs.csv` (all under `results/`). These also include sensitivity settings. `predictors.csv` compares prediction heads.
- Figure 3: sensitivity settings in `folds.csv`. Figure 4: `perturbation.csv`, `perturbation_paired.csv` and `sampling.csv`. Figure 5: `s14_graphs.csv`, `incoming.csv` (count nonempty source-type blocks per lncRNA column of `cw`) and `abs_corr` in `folds.csv` for CW and ARN.
- `holdouts.csv` and `loso.csv` use separate splits. `tie.csv` contains the tie-breaking comparison discussed in the response.
- [Supplementary Table S23](s8/README.md): candidate rankings, source mappings and the scope of the literature annotations. The numerical checks do not validate biological function.

## Sources and usage terms

See `pnc_input/nodes.csv` and `pnc_input/source_map.csv` for sequence provenance and record mappings. The PncStress and GreeNC articles are licensed under CC BY 4.0 and CC BY-NC 4.0 respectively; article licenses do not necessarily cover database exports. miRBase describes its reference data as public domain. The project license covers project code, not third-party datasets or software. See [external model sources](external/README.md#attribution) and the Ranger attribution in `code/ranger.py` for third-party components.
