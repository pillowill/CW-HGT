"""Recompute the manuscript's cold-start/LOSO candidate rankings from saved scores."""
from pathlib import Path
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
base = here.parent
index = pd.read_csv(base / 'graph/index.csv')
lnc = index.query('type == "lnc"').reset_index(drop=True)
stresses = index.query('type == "stress"').name.to_numpy()
source = pd.read_csv(base / 'pnc_input/source_map.csv')
known = np.load(base / 'graph/relations.npz')['LS_all']
assert known.shape == (157, 46) and known.sum() == 226
eligible = np.flatnonzero(known.any(1))
ranks, joint_metrics = [], []

for split in ['multi'] + [f'loso/{i:02}' for i in range(1, 9)]:
    folder = base / 'graph' / split
    z = np.load(folder / 'split.npz')
    T, V, E = z['T'], z['V'], z['E']
    heldout = set(map(tuple, E))
    pool = set(map(tuple, z['pool']))
    assert set(map(tuple, np.vstack([T, V, E]))) == set(map(tuple, np.argwhere(known)))
    for filename, key in [('graph.npz', 'adj'), ('cw.npz', 'cw')]:
        adjacency = np.load(folder / filename)[key]
        assert np.array_equal(np.argwhere(adjacency[:157, 564:]), T)
        assert np.array_equal(adjacency[:157, 564:], adjacency[564:, :157].T)
    joint = split == 'multi'
    species = lnc.species[E[0, 0]]
    if joint:
        assert set(stresses[E[:, 1]]) == {'Drought', 'Light', 'Salt'}
        assert [len(T), len(V), len(E), len(z['EN'])] == [130, 14, 82, 82]
    else:
        assert set(lnc.species[E[:, 0]]) == {species}
        assert species not in set(lnc.species[np.vstack([T, V])[:, 0]])
    scores = [np.load(base / 'retrain/extended' / split / f'CW_{seed}' / 'scores.npy')
              for seed in (3047, 3048, 3049)]
    if joint:
        for seed, matrix in zip((3047, 3048, 3049), scores):
            pos, neg = matrix[tuple(E.T)], matrix[tuple(z['EN'].T)]
            auc = ((pos[:, None] > neg) + .5 * (pos[:, None] == neg)).mean()
            ap = np.mean([(pos >= threshold).sum() /
                          ((pos >= threshold).sum() + (neg >= threshold).sum())
                          for threshold in pos])
            joint_metrics.append(dict(seed=seed, auc=auc, ap=ap))
    mean_scores = np.mean(scores, axis=0)
    for held_species in (sorted(set(lnc.species)) if joint else [species]):
        nodes = [i for i in eligible if lnc.species[i] == held_species]
        for stress_id in sorted(set(E[:, 1])):
            count = sum((i, stress_id) in heldout for i in nodes)
            if not joint and count in (0, len(nodes)):
                continue
            for rank, node in enumerate(sorted(nodes, key=lambda i: -mean_scores[i, stress_id]), 1):
                pair = (node, stress_id)
                assert pair in heldout or pair in pool
                rows = source[(source.ID == lnc.key[node]) &
                              (source['胁迫'] == stresses[stress_id])]
                assert bool(len(rows)) == bool(known[node, stress_id])
                ranks.append(dict(
                    split=split, species=held_species, stress=stresses[stress_id], rank=rank,
                    lncRNA=lnc.name[node], local_id=node, mean_logit=mean_scores[node, stress_id],
                    held_out_curated_pair=int(pair in heldout), eligible=len(nodes),
                    source_rows=';'.join(rows['总表行'].astype(str)),
                    source_PMIDs=';'.join(rows['文献'].astype(str))))

all_ranks = pd.DataFrame(ranks)
saved_all = pd.read_csv(here / 'all_ranks.csv', keep_default_na=False)
pd.testing.assert_frame_equal(all_ranks[saved_all.columns], saved_all,
                              check_dtype=False, rtol=0, atol=1e-12)
top10 = all_ranks[all_ranks['rank'] <= 10].reset_index(drop=True)
saved_top10 = pd.read_csv(here / 'top10.csv', keep_default_na=False)
pd.testing.assert_frame_equal(top10[saved_top10.columns], saved_top10,
                              check_dtype=False, rtol=0, atol=1e-12)
assert len(top10) == 362

summary = []
for species, group in all_ranks.query('split == "multi"').groupby('species'):
    row = dict(species=species, eligible=group.eligible.iloc[0],
               listed=min(10, group.eligible.iloc[0]))
    orders = []
    for stress, sub in group.groupby('stress'):
        row[stress + '_total'] = int(sub.held_out_curated_pair.sum())
        row[stress + '_hits'] = int(sub.head(10).held_out_curated_pair.sum())
        orders.append(sub.lncRNA.head(10).tolist())
    row['prefix'] = next((i for i, r in enumerate(zip(*orders)) if len(set(r)) > 1), row['listed'])
    row['intersection'] = len(set.intersection(*map(set, orders)))
    summary.append(row)
saved_summary = pd.read_csv(here / 'S8A.csv')
pd.testing.assert_frame_equal(pd.DataFrame(summary)[saved_summary.columns], saved_summary,
                              check_dtype=False, rtol=0, atol=1e-12)

# The evidence table is curated separately; verify every cited candidate's split/rank.
evidence = pd.read_csv(here / 'S8B.csv')
joined = evidence.merge(all_ranks, on=['species', 'stress', 'lncRNA', 'split'],
                        suffixes=('_evidence', '_recomputed'), validate='one_to_one')
assert len(joined) == len(evidence)
assert np.array_equal(joined['rank_evidence'].to_numpy(), joined['rank_recomputed'].to_numpy())
print('PASS: reconstructed all candidate ranks; 362 top-10 rows, S8A counts, and S8B ranks match.')
