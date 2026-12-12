# Verified Experimental Results

This directory contains the compact JSON and CSV result summaries corresponding to the manuscript and Supplementary Material:

| File | Paper / Supplementary Mapping | Contents |
|---|---|---|
| `primary_and_decoder_811.json` | Table II, Supp. Section S4.2 | Shared-backbone HGT variants (MLP vs. dot-product decoder) on the fixed 8:1:1 split |
| `external_baselines_811.csv` | Table II | External baselines (MHRWR, MFGNN, GCLMTP-RF, CSGLMD) on the fixed 8:1:1 split |
| `similarity_811.json` | Table II | Parameter-free Similarity propagation baseline on the fixed 8:1:1 split |
| `walk_weight_ablation.json` | Table IV, Fig. 3(a), Table S3 | Controlled walk-weighting comparison (`Uniform` / `w/o ICFW`, `Conditional`, `ICFW`) |
| `lms_subgraph_ablation.json` | Table IV | Auxiliary subgraph ablation (`w/o L-L`, `w/o M-M`, `w/o S-S`, `w/o L-M`, `w/o M-S`) |
| `coldstart_and_ratios_summary.json` & `.jsonl` | Tables III & V | Training negative ratios (1:5, 1:10), cold-start splits, and multi-stress holdout |
| `external_baselines_loso.csv` | Table VII | External baselines on eight-species standard LOSO transfer |
| `loso_cb_ipw_summary.json` & `.jsonl` | Tables VI–VIII, Table S1 | Eight-species standard & stress-matched LOSO for CW-HGT, CB-IPW, CB-Resample, and Shuffled |
| `multi_stress_top5.csv` | Table S4 | Multi-stress holdout top-5 unobserved candidates (`A. thaliana` and `O. sativa`) |
