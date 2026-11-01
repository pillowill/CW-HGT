# -*- coding: utf-8 -*-
"""
@Time ： 2024/12/11 14:29
@Auth ： He Yu
@File ：CaseStudy.py
@IDE ：PyCharm

Case study: predict held-out lncRNA-stress associations from a graph that does
not contain them.

Protocol (leave-target-out retraining)
--------------------------------------
1. select the target associations to hide (default: every lncRNA-stress pair of
   the stress terms listed in ``--case_stress_names``);
2. delete those edges (and their reverse ``s_l`` copies) from the heterogeneous
   graph and rebuild the packed adjacency from the reduced graph, so Louvain
   labels, CW weights, walks and the HGT message passing never see them;
3. train on the reduced graph, with negatives drawn from pairs that are neither
   the reduced positives nor the hidden targets;
4. score **every** candidate pair (all lncRNA x stress pairs that are not
   reduced positives) and report where the hidden targets rank.

What was wrong before
---------------------
The old script built ``case_adj = 1 - all_adj`` - the complement of the whole
725 x 725 matrix - and handed it to the model as the adjacency.  That turns
every non-edge of every block into an edge (~500k bogus edges, including
lncRNA-lncRNA and miRNA-miRNA ones), and the model then ran Louvain and the CW
walks on that graph.  At the same time training used ``all_adj``, i.e. the full
graph including the associations the case study claimed to have excluded, so the
"exclusion" was not implemented anywhere.  The candidate list was correct (it
only read the lncRNA x stress block), but the graph behind it was not.

Usage
-----
    python CaseStudy.py --DataClass lnc_mi_stress_graphs \\
        --case_stress_names Salt Drought Light --case_epochs 100
"""
import os
import sys


# --------------------------------------------------------------------------- #
# ``--case_*`` options must be removed before anything imports ``set_params``:
# ``set_params.get_args()`` runs at import time in CW_GNN/GNNs and would reject
# unknown flags.  This splitter therefore runs before the heavy imports below.
# --------------------------------------------------------------------------- #
_CASE_DEFAULTS = {
    "case_stress_names": ["Salt", "Drought", "Light"],
    "case_targets_csv": None,
    "case_epochs": 100,
    "case_out": "./案例分析/case_leave_target_out.csv",
    "case_model_out": "./定量分析/case_leave_target_out.pth",
    "case_seed": 3047,
}
_CASE_LIST_OPTS = {"--case_stress_names"}
_CASE_VALUE_OPTS = {"--case_targets_csv", "--case_epochs", "--case_out",
                    "--case_model_out", "--case_seed"}


def _split_case_args(argv):
    """Separate ``--case_*`` options from the options ``set_params`` knows."""
    extra = dict(_CASE_DEFAULTS)
    rest = [argv[0]] if argv else []
    i = 1
    while i < len(argv):
        token = argv[i]
        name, sep, inline = token.partition("=")
        if name in _CASE_LIST_OPTS:
            values = [inline] if sep else []
            if not sep:
                j = i + 1
                while j < len(argv) and not argv[j].startswith("--"):
                    values.append(argv[j])
                    j += 1
                i = j - 1
            extra[name[2:]] = values
        elif name in _CASE_VALUE_OPTS:
            if sep:
                value = inline
            else:
                value = argv[i + 1]
                i += 1
            extra[name[2:]] = value
        else:
            rest.append(token)
        i += 1

    extra["case_epochs"] = int(extra["case_epochs"])
    extra["case_seed"] = int(extra["case_seed"])
    return extra, rest


_CASE_EXTRA, _REMAINING_ARGV = _split_case_args(list(sys.argv))
sys.argv[:] = _REMAINING_ARGV

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import set_params  # noqa: E402
from bulit_graphs import lnc_mi_stress_graphs  # noqa: E402
from causal_core import make_contexts, perturb_features  # noqa: E402
from CW_GNN import CW_GNN  # noqa: E402
from new_main import compute_loss  # noqa: E402
from ranger import Ranger  # noqa: E402

LNCS = "lnc"
MI = "mi"
STRESS = "stress"
LS_ETYPE = (LNCS, "l_s", STRESS)
SL_ETYPE = (STRESS, "s_l", LNCS)


# --------------------------------------------------------------------------- #
# data selection
# --------------------------------------------------------------------------- #
def read_id_table(path, name_col, id_col):
    df = pd.read_csv(path)
    return dict(zip(df[id_col].astype(int), df[name_col].astype(str)))


def select_hidden_targets(adj_ls, stress_ids, lnc_ids, stress_names):
    """``(lnc_idx, stress_idx)`` pairs of the named stress terms present in the graph."""
    wanted = {name.strip().lower() for name in stress_names if name.strip()}
    selected_stress = [sid for sid, name in stress_ids.items() if name.strip().lower() in wanted]

    pairs = []
    for stress in selected_stress:
        rows = np.nonzero(adj_ls[:, stress])[0]
        pairs.extend((int(r), int(stress)) for r in rows)
    pairs = sorted(set(pairs))

    print(f"[case] stress terms matched: {[stress_ids[s] for s in selected_stress]}")
    print(f"[case] hidden associations: {len(pairs)}")
    for lnc, stress in pairs:
        print(f"       {lnc_ids.get(lnc, lnc)!r} -- {stress_ids[stress]!r}")
    return pairs


def read_target_csv(path):
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    lnc_col = cols.get("lncrna_name", df.columns[0])
    stress_col = cols.get("stress_name", df.columns[1])
    return [(str(a), str(b)) for a, b in zip(df[lnc_col], df[stress_col])]


# --------------------------------------------------------------------------- #
# graph surgery
# --------------------------------------------------------------------------- #
def build_reduced_graph(hg, hidden_pairs, num_lnc, num_mi, num_stress):
    """``hg`` without the hidden ``l_s`` / ``s_l`` edges."""
    import dgl

    hidden = set((int(u), int(v)) for u, v in hidden_pairs)
    ls_src, ls_dst = hg.edges(etype=LS_ETYPE)
    ls_src, ls_dst = ls_src.cpu().numpy(), ls_dst.cpu().numpy()
    keep = np.array([(int(u), int(v)) not in hidden for u, v in zip(ls_src, ls_dst)])
    if not keep.all():
        print(f"[case] removing {int((~keep).sum())} l_s edges ({int(keep.sum())} remain)")
    else:
        print("[case] warning: none of the requested pairs were present in l_s")

    keep_t = torch.from_numpy(keep)
    edge_dict = {}
    for etype in hg.canonical_etypes:
        src, dst = hg.edges(etype=etype)
        if etype in (LS_ETYPE, SL_ETYPE):
            # l_s and its mirror s_l are built from the same CSV rows in the
            # same order, so one mask filters both; each keeps its own
            # orientation (l_s = lnc -> stress, s_l = stress -> lnc).
            edge_dict[etype] = (src[keep_t], dst[keep_t])
        else:
            edge_dict[etype] = (src, dst)

    reduced = dgl.heterograph(
        edge_dict,
        num_nodes_dict={LNCS: num_lnc, MI: num_mi, STRESS: num_stress},
    )
    reduced.ndata["h"] = hg.ndata["h"]
    return reduced


def pairs_graph(pairs, num_lnc, num_mi, num_stress):
    """A heterograph holding exactly ``pairs`` as ``l_s`` (and mirrored ``s_l``)."""
    import dgl

    if len(pairs) == 0:
        src = torch.zeros(0, dtype=torch.int64)
        dst = torch.zeros(0, dtype=torch.int64)
    else:
        src = torch.tensor([int(u) for u, _ in pairs], dtype=torch.int64)
        dst = torch.tensor([int(v) for _, v in pairs], dtype=torch.int64)
    return dgl.heterograph(
        {LS_ETYPE: (src, dst), SL_ETYPE: (dst, src)},
        num_nodes_dict={LNCS: num_lnc, MI: num_mi, STRESS: num_stress},
    )


def sample_negatives(n_neg, adj_ls, forbidden, rng):
    """Uniform ``(lnc, stress)`` pairs that are neither positives nor hidden targets."""
    num_lnc, num_stress = adj_ls.shape
    negatives = []
    seen = set()
    attempts, max_attempts = 0, 100 * max(1, n_neg)
    while len(negatives) < n_neg and attempts < max_attempts:
        attempts += 1
        u = int(rng.integers(0, num_lnc))
        v = int(rng.integers(0, num_stress))
        if adj_ls[u, v] != 0 or (u, v) in forbidden or (u, v) in seen:
            continue
        seen.add((u, v))
        negatives.append((u, v))
    return negatives


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main():
    args = set_params.get_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = lnc_mi_stress_graphs.MYdataset()
    hg = data[0]
    num_lnc = hg.num_nodes(LNCS)
    num_mi = hg.num_nodes(MI)
    num_stress = hg.num_nodes(STRESS)
    node_feats = hg.ndata["h"]
    in_dims = [node_feats[LNCS].shape[1], node_feats[MI].shape[1], node_feats[STRESS].shape[1]]

    all_adj = data.get_adj(hg)
    adj_ls = all_adj[:num_lnc, num_lnc + num_mi:]

    lnc_ids = read_id_table("./dataset/lnc_ids.csv", "nameOf_nc", "lnc_id")
    stress_ids = read_id_table("./dataset/stress_ids.csv", "stress_treatments", "stress_id")

    if _CASE_EXTRA["case_targets_csv"]:
        inv_lnc = {v.strip().lower(): k for k, v in lnc_ids.items()}
        inv_stress = {v.strip().lower(): k for k, v in stress_ids.items()}
        hidden = []
        for lnc_name, stress_name in read_target_csv(_CASE_EXTRA["case_targets_csv"]):
            u = inv_lnc.get(lnc_name.strip().lower())
            v = inv_stress.get(stress_name.strip().lower())
            if u is None or v is None:
                print(f"[case] skip unknown name pair: {lnc_name!r}/{stress_name!r}")
                continue
            if adj_ls[u, v] == 0:
                print(f"[case] skip pair absent from the graph: {lnc_name!r}/{stress_name!r}")
                continue
            hidden.append((u, v))
        hidden = sorted(set(hidden))
    else:
        hidden = select_hidden_targets(adj_ls, stress_ids, lnc_ids, _CASE_EXTRA["case_stress_names"])

    if not hidden:
        raise SystemExit("[case] nothing to hide - check --case_stress_names / --case_targets_csv")

    reduced_hg = build_reduced_graph(hg, hidden, num_lnc, num_mi, num_stress)
    train_adj = data.get_adj(reduced_hg)
    train_ls = train_adj[:num_lnc, num_lnc + num_mi:]
    print(f"[case] l_s edges: {int((adj_ls != 0).sum())} -> {int((train_ls != 0).sum())}")

    # ---------------- training on the reduced graph ----------------
    seed = _CASE_EXTRA["case_seed"]
    Con_Us, perturb_mask = make_contexts(train_adj, mode=args.causal_mode, seed=seed,
                                         buckets=args.context_buckets)

    def perturbed(key, mask):
        return torch.from_numpy(
            perturb_features(node_feats[key].numpy(), mask, mode=args.perturb_mode,
                             drop_rate=args.perturb_drop_rate,
                             noise_scale=args.perturb_noise, seed=seed)
        )

    feats = {
        LNCS: perturbed(LNCS, perturb_mask[:num_lnc]),
        MI: perturbed(MI, perturb_mask[num_lnc:num_lnc + num_mi]),
        STRESS: perturbed(STRESS, perturb_mask[num_lnc + num_mi:]),
    }

    node_dict = {ntype: i for i, ntype in enumerate(hg.ntypes)}
    edge_dict = {etype: i for i, etype in enumerate(hg.etypes)}

    pos_src, pos_dst = reduced_hg.edges(etype=LS_ETYPE)
    pos_pairs = list(zip(pos_src.cpu().numpy().tolist(), pos_dst.cpu().numpy().tolist()))
    rng = np.random.default_rng(seed)
    neg_pairs = sample_negatives(len(pos_pairs), train_ls, set(hidden), rng)

    pos_g = pairs_graph(pos_pairs, num_lnc, num_mi, num_stress)
    neg_g = pairs_graph(neg_pairs, num_lnc, num_mi, num_stress)

    model = CW_GNN(in_dims, args.HidDim, args.OutDim, train_adj, Con_Us, args.p,
                   args.q, args.WalkLength, int(0.4 * args.WalkLength),
                   node_dict, edge_dict, n_layers=args.nLayers, n_headers=args.nHeaders,
                   multi_n=args.NumMultiWalk, is_hetero=args.isHetero).to(device)
    optimizer = Ranger(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    from tqdm import tqdm

    pbar = tqdm(total=_CASE_EXTRA["case_epochs"], dynamic_ncols=False)
    for epoch in range(_CASE_EXTRA["case_epochs"]):
        model.train()
        pos_score, neg_score, _ = model(train_adj, train_adj, feats, pos_g.to(device),
                                        neg_g.to(device), LS_ETYPE)
        loss = compute_loss(pos_score, neg_score)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        pbar.update(1)
        pbar.set_description(f"case epoch:{epoch},loss:{loss.item():.3f}")
    pbar.close()

    os.makedirs(os.path.dirname(_CASE_EXTRA["case_model_out"]) or ".", exist_ok=True)
    torch.save(model.state_dict(), _CASE_EXTRA["case_model_out"])

    # ---------------- score every candidate pair ----------------
    model.eval()
    candidates = [(int(u), int(v))
                  for u in range(num_lnc) for v in range(num_stress) if train_ls[u, v] == 0]
    cand_g = pairs_graph(candidates, num_lnc, num_mi, num_stress)
    empty_g = pairs_graph([], num_lnc, num_mi, num_stress)
    with torch.no_grad():
        cand_score, _, _ = model(train_adj, train_adj, feats, cand_g.to(device),
                                 empty_g.to(device), LS_ETYPE)
    scores = torch.sigmoid(cand_score).detach().cpu().numpy().reshape(-1)

    hidden_set = set(hidden)
    frame = pd.DataFrame({
        "lncRNA_id": [u for u, _ in candidates],
        "stress_id": [v for _, v in candidates],
        "score": scores,
        "is_hidden_target": [(u, v) in hidden_set for u, v in candidates],
    }).sort_values("score", ascending=False).reset_index(drop=True)
    frame["rank"] = np.arange(1, len(frame) + 1)
    frame["lncRNA_name"] = frame["lncRNA_id"].map(lnc_ids)
    frame["stress_name"] = frame["stress_id"].map(stress_ids)
    frame = frame[["rank", "lncRNA_name", "stress_name", "lncRNA_id", "stress_id",
                   "score", "is_hidden_target"]]

    os.makedirs(os.path.dirname(_CASE_EXTRA["case_out"]) or ".", exist_ok=True)
    frame.to_csv(_CASE_EXTRA["case_out"], index=False)

    n_cand = len(frame)
    print(f"\n[case] candidates scored: {n_cand}")
    for _, row in frame[frame["is_hidden_target"]].iterrows():
        print(f"[case] hidden target {row['lncRNA_name']} -- {row['stress_name']}: "
              f"rank {int(row['rank'])}/{n_cand}, score {row['score']:.4f}")
    print(f"[case] wrote {_CASE_EXTRA['case_out']}")


if __name__ == "__main__":
    main()
