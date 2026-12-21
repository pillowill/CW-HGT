# Encoder comparisons and two-hop messages

Run from the repository root, with assertions enabled and a new output directory. The archived-score check requires NumPy, pandas and SciPy, not a GPU.

```sh
python controls/replay.py checked_controls
```

`gcn.npz` contains scores for 60 fits of GCN and CW-GCN. The HGT scores come from `results/scores/`. `folds.csv` and `paired.csv` in the output cover the two encoders on both graphs (Table III and Supplementary Section S4.1). `audit.csv` records the CPU checkpoint replay error and test AUC. `rel.csv` and `path.csv` hold per-initialization measurements for 60 HGT fits. `relations.csv`, `fold_maxima.csv`, `relations_stability.csv` and `first_two.csv` give the inputs to Figs. S1–S3 and Tables S24–S25. For display, multiply the signed relation means and route logit changes by 1,000. Coverage is a fraction. L, M and S denote lncRNA, miRNA and stress. ATT is measured before the relation-specific softmax; MSG is a signed projection mean.

To train from scratch with the PyG environment, use new directories. The first three commands generate 120 fits. Extraction runs on CPU and checks saved predictions before changing individual message routes. Training can vary by device.

```sh
python retrain/run.py cv --arms CW --output fits
python retrain/run.py ablation --arms Full --output fits
python controls/gcn.py fits
python controls/extract.py fits messages
python controls/replay.py checked_fresh --fits fits --messages messages
```
