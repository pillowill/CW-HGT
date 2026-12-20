# Frozen graphs

Run from the repository root, with Python assertions enabled:

```sh
python graph/verify.py
python graph/build.py
```

The NumPy verifier checks the 610 nodes, source relations, cosine neighborhoods, positive splits, unobserved controls, query counts and train-only lncRNA–stress edges in both directions. The builder regenerates the 21 splits in temporary storage from `pnc_input`, `psrna/mi_lnc.csv` and `graph/stress.npz`, using `code/causal_core.py`. It compares arrays and CSV records with the frozen release (absolute tolerance 2e-6 for cosine matrices, exact comparison elsewhere). Add `--output NEW_DIRECTORY` to retain the rebuilt files. The Windows compatibility adapter handles the scikit-network 0.33 Louvain wheel; 0.31 uses its native interface.

`cv/01`–`cv/10` partition the 226 curated pairs after shuffling with seed 1000. Each fold uses the next fold for validation, wrapping around at the end. `cold_lnc` and `cold_stress` hold out nodes on one axis. `loso/01`–`loso/08` hold out one species each (see `splits.csv`). `multi` holds out Drought, Light and Salt together. `queries.csv` records candidate counts by stress, species and training degree.

`split.npz` contains train/validation/test pairs (`T`, `V`, `E`), their unobserved controls (`A0`, `VN`, `EN`), and the ranking pool (`pool`). CV also includes lncRNA-matched training controls (`A2`). `graph.npz` contains the full training graph and features; `cw.npz` contains the walk-filtered adjacency and community labels. In PyG, call `graph.loader.load_graph('cv/01', walk=True)` with an explicit split; use `walk=False` for the full graph.

The frozen 100-dimensional stress features require no download. Optional regeneration uses the external English fastText model and Python fasttext package: `python graph/stress.py PATH_TO_cc.en.300.bin NEW_DIRECTORY`. This writes separate vectors and model metadata; it does not replace the released inputs.
