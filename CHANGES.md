# Code corrections (Causal-Walk / C-GraphSAGE alignment)

> **2026-11-01 perturbation restoration:** `run_fixed_811.py` now explicitly
> selects binary perturbation U rather than degree-bucket U. The seeded flags
> match the original `np.random.randint(1, 3, n)` sequence. Continuous training
> features on U=1 receive fixed 30% masking; validation and test use original
> features. All four core models share these feature views. The shared runner
> now passes the unperturbed view to validation observers and scoring; its
> historical configuration defaults remain available for old entry points.
> Results are in the revision root's `results_fixed_811_perturb_earlystop/`.

> **2026-11-01 author correction:** the manuscript protocol starts one walk
> from **every graph node**. The previous note below that calls 175 lncRNA
> starts the paper protocol is superseded. `all` is now the default and `auto`
> resolves to `all`. Historical type-specific results remain archived.
> The current dataset contains 725 nodes; no node was removed to force the
> manuscript's stated count of 724. A paired 200th-epoch vs validation-loss
> patience-20 comparison is implemented in `code/experiments/run_model_selection.py`.
> The independent test entry point now uses `B_independent_final`, evaluating
> the original 50 held-out positives instead of the historical internal folds.

Scope: **code and code-level tests only.** No result table, figure or response
text was produced or updated here, and no previously reported number was
re-checked against these changes.

> **Update (walk start set).** The manuscript samples **one walk per lncRNA**
> (175 paths) and afterwards splices the complete `l_s` and `m_s` blocks onto
> the resulting subgraph. The code sampled one walk per node (725 paths) and then
> spliced `l_s`/`m_s` as documented - only the start set was wrong. This is now
> corrected: `--walk_start_type auto` (default) resolves to `lnc` for `l_s`
> prediction and to `mi` for `m_s`, and the RW / Node2Vec baselines use the
> same start set so the comparison stays like-for-like. `all` reproduces the
> previous behaviour. See item 15 below and `code/experiments/describe_walk.py`
> for a printed trace of the walk, the subgraph it produces, and the graph that
> actually reaches the HGT.

All edits keep the existing design: Louvain community pseudo-labels →
CG-inspired inverse-conditional weights → Node2Vec topological bias → greedy
walk → HGT. Where the C-GraphSAGE reference implementation is itself
inconsistent with its own paper, the deviation is stated explicitly (items 2, 4).

Legend for the last column: **changes output** = the model no longer computes
what it computed before, so every reported number has to be regenerated;
**no output change** = refactor, guard or documentation.

| # | File(s) | Change | Output |
|---|---|---|---|
| 1 | `CausalWalk.py`, `causal_core.py` | Louvain ids re-encoded to contiguous `1..C`; `num_classes` replaces `max_Y`. The frequency table no longer indexes with `label - 1`. | changes output |
| 2 | `causal_core.py`, `c_utils.pyx`, `utils.py` | `w_i = 1 / (N · p̂(y_i \| u_i))`. The integer label `j` is gone from the numerator, so the weight no longer scales with an arbitrary community id. | changes output |
| 3 | `causal_core.py`, `c_utils.pyx` | `transition_scores` returns `(neighbors, scores)` from a plain loop into a preallocated array; the `prange` + `append` pair that could desynchronise candidates from scores is gone. | changes output |
| 4 | `causal_core.py`, `c_utils.pyx` | `α = bias · w` (no `+1`), matching the manuscript. Greedy walking needs no normalisation; `score_to_prob` is the opt-in stochastic variant. | changes output |
| 5 | `causal_core.py`, `c_utils.pyx` | Laplace-smoothed `p̂(y \| u) = (n(y,u)+s)/(n(u)+s·C)`; no zero-probability division. `--weight_smoothing` (default 1.0). | changes output |
| 6 | `causal_core.make_contexts`, `set_params`, `new_main.py`, `CaseStudy.py` | `U` is explicit: `structural` (degree bucket of this fold's training graph, default), `perturb` (CG-faithful: `U=1` marks nodes that *are* perturbed), `random` (legacy, reproducibility only). A random `U` is documented as *not* a confounder. | changes output |
| 7 | `causal_core.perturb_features`, `utils.get_perturbation`, `new_main.py` | Binary 0/1 flip replaced: `dropout` (per-row independent mask) or `gaussian` (per-feature σ). Fixes the no-op on continuous CGRNA/FastText values and the reused `obs_x` row buffer. Perturbation is off by default (`--perturb_mode none`) and train/test now use the same features. | changes output |
| 8 | `causal_core.build_walk_adjacency`, `CW_GNN.py`, `CW_HGT.py` | CW subgraph = consecutive path edges, each required to exist in the original adjacency. The star rule (`A→B, A→C, A→D` for `A→B→C→D`) is gone. `--walk_symmetrize` adds reverse edges. | changes output |
| 9 | `CausalWalk.py` | `walk_length` = number of nodes for CW, RW and Node2Vec; DGL `length` = `walk_length - 1`; the duplicated start node is removed; `-1` padding is clipped; tuple return of `random_walk` handled. | changes output (RW/N2VRW) |
| 10 | `causal_core.walk_sequence` | Dead end ends the path (`break`); no random start re-selection, no pop/reselect loop. | changes output |
| 11 | `main.py`, `new_main.py` | `new_main.py` is the single entry point; `main.py` now forwards to it and its `test()`-on-test-graph logic is deleted. Test scoring uses the training adjacency; `te_hg` only supplies pairs. | no output change (removes a leak path) |
| 12 | `knn_graphs.py`, three `bulit_graphs/*` | Similarity blocks are cosine top-k (the old path used Euclidean `torch.cdist` while claiming cosine, and always mixed in the k *least* similar nodes). The noisy variant is opt-in via `--knn_noise`. | changes output |
| 13 | `c_utils.pyx`, `setup.py`, `tests/test_causal_parity.py` | Cython rewritten to mirror `causal_core`; deterministic loops, no `prange`. Rebuild required — see caveat below. `set_backend('cython')` refuses a stale extension. | no output change |
| 14 | `CaseStudy.py` | Rewritten as leave-target-out retraining: delete the hidden `l_s`/`s_l` edges, rebuild the adjacency, retrain, score all candidates. The `1 - all_adj` complement graph is gone. | changes output |
| 15 | `CausalWalk.py`, `CW_GNN.py`, `set_params.py` | **Walk start set corrected to the paper's protocol:** one walk per lncRNA (`--walk_start_type lnc`, resolved by `auto`) instead of one per node; RW / Node2Vec baselines inherit the same start set. The walk itself stays unconstrained over all relation blocks, and the complete `l_s` + `m_s` blocks are still spliced onto the subgraph. | changes output |
| — | `set_params.py` | `WalkLength`/`nLayers`/`nHeaders` default to 5/5/2 (were 0); `n_workers` default 1; new flags `--causal_mode`, `--context_buckets`, `--perturb_mode`, `--perturb_drop_rate`, `--perturb_noise`, `--weight_smoothing`, `--walk_backend`, `--walk_symmetrize`, `--knn_noise`, `--walk_start_type`. | no output change |
| — | `CausalWalk.get_community_labels` | **Compatibility fix:** `sknetwork` 0.31 returns the *membership matrix* from `Louvain.fit_transform`, so the old call no longer produced labels. Falls back to `louvain.labels_`. | required to run at all |

## New files

| File | Role |
|---|---|
| `causal_core.py` | Pure-NumPy reference implementation of the CW numerics (labels, weights, transition scores, greedy walk, perturbation, CW subgraph, context variable). No DGL/torch import, so it is unit-testable in isolation. |
| `knn_graphs.py` | Cosine top-k similarity edges; legacy noisy variant kept behind a flag. |
| `tests/test_causal_core.py` | 44 unit tests for the reference implementation (no dataset needed). |
| `tests/test_causal_parity.py` | Python vs Cython parity; refuses a stale extension. |
| `tests/dgl_compat.py` | Test-only `get_adj` replacement for environments without `dgl_sparse`. |
| `tests/smoke_e2e.py` | 1-fold / 1-epoch end-to-end run of `new_main.py` (smoke test, not a result). |
| `tests/verify_walk_semantics.py` | Asserts walk length, dead-end handling and consecutive-edge subgraph on a real fold. |
| `tests/smoke_case_study.py` | Runs `CaseStudy.py` with the `dgl_sparse` workaround. |

## How to run the tests

```bash
# unit tests (no dataset required)
python -m unittest discover -s code/tests -t code -v

# from a directory that contains dataset/ (adj/ + sim/):
python <repo>/code/tests/verify_walk_semantics.py
python <repo>/code/tests/smoke_e2e.py --epochs 1 --folds 2
python <repo>/code/tests/smoke_e2e.py --epochs 1 --folds 2 --walk-type RW
python <repo>/code/tests/smoke_e2e.py --epochs 1 --folds 2 --walk-type N2VRW
python <repo>/code/tests/smoke_e2e.py --epochs 1 --folds 2 --causal-mode perturb --perturb-mode dropout
python <repo>/code/tests/smoke_e2e.py --epochs 1 --folds 2 --knn-noise
python <repo>/code/tests/smoke_case_study.py --case_epochs 1 --case_stress_names Salt Drought Light
```

Status of the last run (2026-10-29):

* 48 unit tests, `OK (skipped=4)` — the 4 skips are the Cython parity tests,
  because the committed `.pyd` is a stale build (see below);
* `verify_walk_semantics.py`: 725 paths, every path exactly 5 nodes for CW, RW
  and Node2Vec; CW subgraph 1 072 consecutive edges vs 2 678 under the old star
  rule, of which **1 430 do not exist in the network**;
* `smoke_e2e.py`: CW, RW, N2VRW, `causal_mode=perturb`, `knn_noise` all train
  and evaluate one epoch on two folds;
* `smoke_case_study.py`: 103 hidden associations (Salt/Drought/Light), 149
  remaining positives, 8 601 candidates scored.

## Caveats that block claiming new numbers

1. **`c_utils` was not rebuilt.** No MSVC toolchain is available on the machine
   this was done on (`error: Microsoft Visual C++ 14.0 or greater is required`),
   so `c_utils.c` was regenerated by Cython but `c_utils.cp311-win_amd64.pyd`
   still contains the **old** implementation. The corrected `c_utils.pyx`
   compiles (Cython transpile is clean) but the binary must be rebuilt on a
   machine with a C++ compiler before `--walk_backend cython` can be used.
   Until then the default backend is the Python reference, and
   `set_backend('cython')` raises a clear error instead of silently using the
   old code. The prebuilt `c_utils.cp39` / `cp311` binaries in the repository
   should be replaced at the same time.
2. **`sknetwork` version.** The published code only runs on releases where
   `Louvain.fit_transform` returns labels; 0.31 returns a membership matrix.
   The fallback added here should be verified against the environment used for
   the original experiments.
3. **Environment used for the smoke tests.** `conda env cwhgt-tcbb` has a
   CPU-only DGL (`Device API cuda is not enabled`); `conda env cwhgt2` has
   `dgl 1.1.2+cu118` and works with the GPU. Both are missing the
   `dgl_sparse` DLL matching torch 2.1.2, hence `tests/dgl_compat.py`.
4. **What must be regenerated.** Items 1–10, 12 and 14 change the computed
   weights, paths, subgraph or similarity graph, so every table, figure and
   case-study claim in the manuscript has to be re-run once the code is
   rebuilt; nothing can be carried over as "same number, new code".
5. **Case-study protocol choice.** Hiding *all* associations of Salt, Drought and
   Light removes 103 of 252 positives (41 %), which retrains a substantially
   different model. Use `--case_targets_csv` with an explicit
   `lncRNA_name,stress_name` list to hide a smaller curated set instead.

## Walk-component upgrades (revision plan items 1-4 and 7)

These are additive and off by default, so the protocol used for E1-E6 stays
bit-identical unless a flag is set.

| item | flag | what it does | where |
| --- | --- | --- | --- |
| 1 | `--edge_weight_mode causal` | the causal weight of each sampled path edge (normalised by that step's mean) is stored as `edata['w']` and added to the HGT attention logits as `scale * log(w)`; the scale is a learnable scalar initialised at 1 | `CW_GNN._attach_edge_weights`, `GNNs.HGTLayer` |
| 2 | `--NumMultiWalk N` | N paths per lncRNA instead of one. Only meaningful with a stochastic selection: a greedy walk is deterministic, so N identical paths add no edges | `CausalWalk.multi_causal_path` |
| 3 | `--selection epsilon_greedy` / `top_p` (+ `--epsilon`, `--top_p`) | exploration instead of pure argmax, or nucleus sampling | `causal_core.walk_sequence` |
| 4 | `--walk_target stress` (+ `--target_bonus`) | multiplies the transition score of candidates on the prediction side (stress nodes), steering the walk to what is being predicted | `causal_core.walk_sequence` |
| 7 | `--subgraph_budget N` | caps the walk-derived subgraph to N edges for **every** walk variant, so a method cannot win by keeping more edges | `CW_GNN._apply_subgraph_budget` |

Measured effect (10 folds, 200 epochs, budget 340) is recorded in
`results/RESULTS.md` section E3b: none of the four upgrades improves the
metrics significantly, and the combined configuration is slightly worse.
