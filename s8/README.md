# Table S23: ranking held-out associations

From the repository root, run `python s8/recompute.py` with NumPy, pandas and scikit-learn. Keep Python assertions enabled. The script checks all nine CSVs here and compares per-seed AUC and average precision (AP) with `results/holdouts.csv` (absolute tolerance 1e-12). Add `--output NEW_DIRECTORY` to save a separate copy. No training or spreadsheet software is required.

## Scores and candidate lists

`inputs/scores.npz` contains the unrounded 157 × 46 CW logit matrices from the CW-HGT runs for the joint holdout and eight leave-one-species-out (LOSO) splits. Keys encode the split, arm and seed, e.g. `loso_01_CW_3047`. The three seeds are 3047, 3048 and 3049. The graph index defines matrix order. The script checks that only training lncRNA–stress edges appear in either direction of each full and walk-filtered graph.

Within each species and stress, candidates are lncRNAs with at least one curated association in the full catalog. They are ranked by descending mean logit across seeds, with no ties. The joint holdout includes all eight species for each of Drought, Light and Salt, even when no curated pair is present. LOSO lists require both a held-out curated pair and an unobserved pair. Unobserved pairs are not confirmed negatives.

| Protocol | Lists | Ranked pairs | Listed at ranks 1–10 | Curated hits / curated pairs in lists |
|---|---:|---:|---:|---:|
| Joint | 24 | 462 | 132 | 24 / 82 |
| LOSO | 25 | 1,485 | 230 | 49 / 214 |

`all_ranks.csv`, `top10.csv` and `lists.csv` give complete ranks, truncated lists and counts. Short lists retain all candidates. Joint hits were 17/40 for Drought, 0/6 for Light and 7/36 for Salt. `S8A.csv` compares the three joint lists per species; `overlap.csv` gives pairwise comparisons within each split and species. `prefix` counts identical consecutive entries from rank 1; `intersection` counts shared entries regardless of order. Arabidopsis shared eight of ten candidates across the three stresses, with the same first three. Seven other species had identical truncated lists; five had fewer than ten candidates.

`metrics.csv` and its joint subset `joint_metrics.csv` score each seed separately on test pairs E versus matched controls EN. For the joint holdout (82 versus 82), mean ± sample SD was 0.401695 ± 0.013346 for AUC and 0.459212 ± 0.014716 for AP. These are not metrics of the averaged logits.

## Evidence and limits

`inputs/cases.csv` fixes the 11 examples in `S8B.csv` before reranking. The five curated examples link to record IDs and PMIDs in `pnc_input/source_map.csv`. Of five previously reviewed locus-expression examples, three Light examples remain in the top ten; the Drought examples rank 11 and 16. HID1 ranks 97/110 for abscisic acid. Its indirect evidence (doi:10.1093/plcell/koac334) does not establish a response to exogenous ABA.

`inputs/loci.csv` preserves the 45 archived Arabidopsis locus matches for Drought (doi:10.1038/s41467-023-40773-1) and Light (doi:10.1038/s41467-024-49571-9), including source sheet, row, expression values and review status. `locus_evidence.csv` adds recomputed ranks, curated status and top-ten membership. The CSV replay does not re-extract publication supplements or reassess the papers. A locus match alone cannot establish transcript identity or function. Entries marked `needs annotation review` are not counted as reviewed examples.

`S8A.csv` and `S8B.csv` supply panels A and B of Table S23. The joint holdout uses exact labels. Eight of the ten Arabidopsis Light candidates had High light links in training, including all three Light loci discussed in panel B. The index uses `Chr03G0086` for the source identifier `chr03G0086`.
