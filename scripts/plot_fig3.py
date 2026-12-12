# -*- coding: utf-8 -*-
"""Generate combined, minimalist, publication-quality Fig 3 for CW-HGT-planB-v4.

Plan A layout (zero table-figure duplication):
- Panel (a): Auxiliary Sparsification vs. Performance (ICFW-guided CW vs. HGT baselines)
- Panel (b): S_deg Bias & CB-IPW Rebalancing (Unweighted vs. CB-IPW across S_deg strata)

Follows ccf-visual-composer standards:
- Times New Roman serif typography, bold titles/labels/ticks/legends
- Unified restrained Navy / Coral / Slate palette (lighter fills, darker same-hue edges)
- Large markers and readable fonts at IEEE two-column width
"""
from __future__ import annotations

import os
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.edgecolor": "#1F2937",
    "axes.linewidth": 1.1,
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
    "xtick.major.size": 4.2,
    "ytick.major.size": 4.2,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
})

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
SPLIT_CSV = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "splits", "fixed_8_1_1_seed1000", "main_samples_1to1.csv")

C_NAVY_FILL  = "#6C9BD2"; C_NAVY_EDGE  = "#1B4965"
C_CORAL_FILL = "#E87A70"; C_CORAL_EDGE = "#A62626"
C_TEAL_FILL  = "#74B9B0"; C_TEAL_EDGE  = "#1F6E65"
C_SLATE_FILL = "#B8C2CC"; C_SLATE_EDGE = "#475569"


def compute_exact_strata():
    df = pd.read_csv(SPLIT_CSV)
    tr = df[df["split"] == "train"]
    train_pos = tr[tr["label"] == 1][["lnc_id", "stress_id"]].values
    train_neg = tr[tr["label"] == 0][["lnc_id", "stress_id"]].values
    deg = Counter(int(p[1]) for p in train_pos)
    vals = sorted(deg.values())
    q1 = max(1, int(np.quantile(vals, 0.50)))
    q2 = max(q1 + 1, int(np.quantile(vals, 0.80)))
    all_pairs = np.vstack([train_pos, train_neg])
    y = np.r_[np.ones(len(train_pos), dtype=np.int64), np.zeros(len(train_neg), dtype=np.int64)]
    S = np.array([
        0 if deg.get(int(s), 0) == 0 else
        1 if deg.get(int(s), 0) <= q1 else
        2 if deg.get(int(s), 0) <= q2 else 3
        for _, s in all_pairs
    ], dtype=np.int64)
    alpha, max_ratio = 1.0, 5.0
    n_s = Counter(S.tolist())
    n_ys = Counter(zip(y.tolist(), S.tolist()))
    N = len(y)
    raw_w = np.array([
        1.0 / (N * ((n_ys[(int(yi), int(si))] + alpha) / (n_s[int(si)] + 2.0 * alpha)))
        for yi, si in zip(y, S)
    ])
    wp = raw_w[:len(train_pos)]
    wn = raw_w[len(train_pos):]
    wp = np.clip(wp / wp.mean(), 1.0 / max_ratio, max_ratio); wp = wp / wp.mean()
    wn = np.clip(wn / wn.mean(), 1.0 / max_ratio, max_ratio); wn = wn / wn.mean()
    w = np.r_[wp, wn]
    stats = []
    for b in range(4):
        pos_c = int(((S == b) & (y == 1)).sum())
        neg_c = int(((S == b) & (y == 0)).sum())
        raw_p = pos_c / (pos_c + neg_c)
        wpos = float(w[(S == b) & (y == 1)].sum())
        wneg = float(w[(S == b) & (y == 0)].sum())
        w_p = wpos / (wpos + wneg)
        stats.append({"b": b, "pos": pos_c, "neg": neg_c, "raw_p": raw_p, "w_p": w_p})
    return q1, q2, stats


def plot_fig3_combined():
    q1, q2, stats = compute_exact_strata()
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.2, 4.35),
        gridspec_kw={"width_ratios": [1.08, 1.00], "wspace": 0.28}
    )

    # ------------------------------------------------------------------
    # Panel (a): Auxiliary Sparsification vs. Ranking Performance
    # ------------------------------------------------------------------
    variants = [
        {"name": "CW-HGT",    "pct": 2.85,  "auc": 0.9403, "auc_sd": 0.0067, "ap": 0.8914, "ap_sd": 0.0192,
         "fill": C_CORAL_FILL, "edge": C_CORAL_EDGE, "lx": 2.85, "ly": 0.9555, "ha": "center"},
        {"name": "w/o ICFW",  "pct": 7.91,  "auc": 0.9339, "auc_sd": 0.0092, "ap": 0.8783, "ap_sd": 0.0223,
         "fill": C_NAVY_FILL,  "edge": C_NAVY_EDGE,  "lx": 7.91, "ly": 0.9505, "ha": "center"},
        {"name": "RW-HGT",    "pct": 15.8,  "auc": 0.9376, "auc_sd": 0.0055, "ap": 0.8827, "ap_sd": 0.0083,
         "fill": C_NAVY_FILL,  "edge": C_NAVY_EDGE,  "lx": 15.8, "ly": 0.9520, "ha": "center"},
        {"name": "N2VRW-HGT", "pct": 21.0,  "auc": 0.9317, "auc_sd": 0.0145, "ap": 0.8733, "ap_sd": 0.0224,
         "fill": C_TEAL_FILL,  "edge": C_TEAL_EDGE,  "lx": 21.0, "ly": 0.8445, "ha": "center"},
        {"name": "HGT (Full)","pct": 100.0, "auc": 0.9333, "auc_sd": 0.0112, "ap": 0.8734, "ap_sd": 0.0221,
         "fill": C_SLATE_FILL, "edge": C_SLATE_EDGE, "lx": 96.0, "ly": 0.9520, "ha": "center"},
    ]

    xs = [v["pct"] for v in variants]
    ax1.plot(xs, [v["auc"] for v in variants], color="#94A3B8", ls="--", lw=1.2, alpha=0.55, zorder=1)
    ax1.plot(xs, [v["ap"] for v in variants],  color="#94A3B8", ls=":",  lw=1.2, alpha=0.55, zorder=1)

    for v in variants:
        ms_auc = 11.2 if v["name"] == "CW-HGT" else 9.8
        ms_ap  = 10.0 if v["name"] == "CW-HGT" else 8.8
        ax1.errorbar(
            v["pct"], v["auc"], yerr=v["auc_sd"],
            fmt="o", markersize=ms_auc, markerfacecolor=v["fill"],
            markeredgecolor=v["edge"], markeredgewidth=1.8,
            ecolor=v["edge"], elinewidth=1.5, capsize=3.8, zorder=4
        )
        ax1.errorbar(
            v["pct"], v["ap"], yerr=v["ap_sd"],
            fmt="s", markersize=ms_ap, markerfacecolor="white",
            markeredgecolor=v["edge"], markeredgewidth=1.8,
            ecolor=v["edge"], elinewidth=1.4, capsize=3.5, zorder=3
        )
        ax1.text(
            v["lx"], v["ly"], v["name"],
            fontsize=9.8, fontweight="bold", color=v["edge"], ha=v["ha"], va="center"
        )

    ax1.set_xscale("log")
    ax1.set_xlim(1.7, 155)
    ax1.set_xticks([2.85, 7.91, 17.5, 50, 100])
    ax1.set_xticklabels(["2.85%", "7.9%", "17.5%", "50%", "100%"], fontsize=10.4, fontweight="bold")
    ax1.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax1.set_ylim(0.835, 0.968)
    ax1.set_yticks([0.84, 0.86, 0.88, 0.90, 0.92, 0.94, 0.96])
    ax1.tick_params(axis="y", labelsize=10.4)
    for lbl in ax1.get_yticklabels():
        lbl.set_fontweight("bold")
    ax1.set_xlabel("Retained Similarity Edges (%, log scale)", fontsize=11.2, fontweight="bold", labelpad=6)
    ax1.set_ylabel("Primary-Split Score (Mean ± SD)", fontsize=11.2, fontweight="bold", labelpad=6)
    ax1.set_title("(a) Auxiliary Sparsification vs. Performance", fontsize=12.0, fontweight="bold", pad=10)
    ax1.grid(axis="y", ls="--", alpha=0.25, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    leg_a = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_NAVY_FILL,
               markeredgecolor=C_NAVY_EDGE, markeredgewidth=1.6, markersize=8.8, label="AUC"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="white",
               markeredgecolor=C_NAVY_EDGE, markeredgewidth=1.6, markersize=8.2, label="AP"),
    ]
    ax1.legend(handles=leg_a, loc="lower right", frameon=True, framealpha=0.95,
               edgecolor="#CBD5E1", prop={"size": 10.0, "weight": "bold"}, handletextpad=0.4)

    # ------------------------------------------------------------------
    # Panel (b): S_deg Bias & CB-IPW Rebalancing
    # ------------------------------------------------------------------
    x = np.arange(4)
    w = 0.35
    raw_p = [s["raw_p"] for s in stats]
    cb_p  = [s["w_p"] for s in stats]

    ax2.axhline(0.50, color="#64748B", ls="--", lw=1.2, alpha=0.85, zorder=2)
    ax2.text(-0.42, 0.525, "Balanced (0.50)", fontsize=9.6, fontweight="bold", color="#475569")

    ax2.bar(x - w / 2, raw_p, width=w, color=C_NAVY_FILL,  edgecolor=C_NAVY_EDGE,  lw=1.6, label="Unweighted", zorder=3)
    ax2.bar(x + w / 2, cb_p,  width=w, color=C_CORAL_FILL, edgecolor=C_CORAL_EDGE, lw=1.6, label="CB-IPW",     zorder=3)

    for i, (r, c) in enumerate(zip(raw_p, cb_p)):
        if i > 0:
            ax2.text(x[i] - w / 2, r + 0.022, f"{r:.2f}", ha="center", va="bottom",
                     fontsize=9.8, fontweight="bold", color=C_NAVY_EDGE)
            ax2.text(x[i] + w / 2, c + 0.022, f"{c:.2f}", ha="center", va="bottom",
                     fontsize=9.8, fontweight="bold", color=C_CORAL_EDGE)
        else:
            ax2.text(x[0], 0.05, "No\npositives", ha="center", va="bottom",
                     fontsize=9.4, fontweight="bold", color="#475569")

    ax2.set_xticks(x)
    ax2.set_xticklabels([
        "S=0\n(d=0)",
        f"S=1\n(1–{q1})",
        f"S=2\n({q1+1}–{q2})",
        f"S=3\n(>{q2})",
    ], fontsize=10.2, fontweight="bold")
    ax2.set_ylim(0.0, 1.12)
    ax2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.tick_params(axis="y", labelsize=10.4)
    for lbl in ax2.get_yticklabels():
        lbl.set_fontweight("bold")
    ax2.set_xlabel("Stress-Degree Stratum ($S_{\\mathrm{deg}}$)", fontsize=11.2, fontweight="bold", labelpad=6)
    ax2.set_ylabel("Weighted Positive Proportion", fontsize=11.2, fontweight="bold", labelpad=6)
    ax2.set_title("(b) $S_{\\mathrm{deg}}$ Bias & CB-IPW Rebalancing", fontsize=12.0, fontweight="bold", pad=10)
    ax2.grid(axis="y", ls="--", alpha=0.25, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor="#CBD5E1",
               prop={"size": 10.0, "weight": "bold"})

    fig.subplots_adjust(left=0.07, right=0.985, top=0.90, bottom=0.16)
    for ext in ("png", "pdf"):
        out_path = os.path.join(OUT_DIR, f"Fig3.{ext}")
        fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
        print("Saved:", out_path)
    plt.close(fig)


if __name__ == "__main__":
    plot_fig3_combined()
