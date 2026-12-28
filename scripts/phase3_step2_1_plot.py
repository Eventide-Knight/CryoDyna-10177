#!/usr/bin/env python3
"""Phase 3 Step 2.1: Publication-grade 4-panel figures for 27-chain spatial boundary,
chain-selection rationale, ligand occlusion, and missing-loop/termini audit.

Outputs under 10177/phase3/step2_1/:
  - fig1_27chain_neighborhood_and_box_boundaries.png
  - fig2_ligand_occlusion_and_missing_loop_boundaries.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import numpy as np
    import pandas as pd
except ImportError:
    matplotlib = plt = mpatches = np = pd = None  # type: ignore[assignment]

sys.path.insert(0, str(Path(__file__).resolve().parent / "repro"))
from paths import enforce_safe_write_targets, get_repo_root, require_out_path_or_exit

IN_DIR = Path("10177/phase3/step2_1")
OUT_DIR = None
PDB_6CM9 = Path("projects/struct_prior/10177/6cm9_C3_rename_clean_centered.pdb")
BOX_CFG_PATH = Path("10177/trackb_prep/pockets/box_configs.json")

if plt is not None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
    })


def load_ca_6cm9():
    coords, chains, resids = [], [], []
    with open(PDB_6CM9) as f:
        for line in f:
            if line.startswith("ENDMDL"):
                break
            if line.startswith("ATOM") and line[12:16].strip() == "CA":
                coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
                chains.append(line[21])
                resids.append(int(line[22:26]))
    return np.asarray(coords, dtype=np.float64), np.asarray(chains), np.asarray(resids)


def plot_fig1(summary: dict, df_m1: pd.DataFrame, df_m2: pd.DataFrame, df_sel: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 10.5))
    fig.subplots_adjust(hspace=0.34, wspace=0.26, top=0.92, bottom=0.08, left=0.07, right=0.97)
    fig.suptitle(
        "EMPIAR-10177 (6CM9) Complete 27-Chain Context: Neighbor Interfaces, Box Boundaries & Chain Selection",
        fontsize=13, fontweight="bold", y=0.97,
    )

    # --- Panel A: Native 6CM9 neighbor BSA on P_NTD vs P_CTD & min distance to Box 1 / Box 2 ---
    ax = axes[0, 0]
    top_nb = df_m1.head(10).copy()
    y = np.arange(len(top_nb))
    ax.barh(y - 0.16, top_nb["bsa_P_NTD_A2"], height=0.30, color="#4C78A8", label="BSA with P:u1-NTD (2-138)")
    ax.barh(y + 0.16, top_nb["bsa_P_CTD_A2"], height=0.30, color="#F58518", label="BSA with P:u1-CTD (146-423)")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r['chain']} ({r['role']})" for _, r in top_nb.iterrows()], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Buried Surface Area with K+P+R in Native 6CM9 (A^2)")
    ax.set_title("(A) Top-10 Closest Neighbor Chains in 6CM9 (BSA & Box Distances)")
    ax.set_xlim(0, 2950)
    for i, (_, r) in enumerate(top_nb.iterrows()):
        b_txt = f"Box1:{r['box1_signed_dist_A']:.1f}A | Box2:{r['box2_signed_dist_A']:.1f}A"
        x_pos = max(r["bsa_P_NTD_A2"], r["bsa_P_CTD_A2"]) + 45
        color = "#B22222" if r["box1_signed_dist_A"] < 8 or r["box2_signed_dist_A"] < 12 else "#333333"
        ax.text(x_pos, i, b_txt, va="center", fontsize=7.6, color=color, fontweight="bold" if r["chain"] in ("L", "W") else "normal")
    ax.legend(loc="lower right", frameon=True, fontsize=8)
    ax.text(
        0.98, 0.30,
        "Zero BSA with K or R for ALL 24\nstripped chains in 6CM9!\nL/N/O/Q contact ONLY Chain P\n(backside scaffold, 0 atoms in Box1/2)",
        transform=ax.transAxes, ha="right", va="center", fontsize=8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF8E7", edgecolor="#D9A74A"),
    )

    # --- Panel B: 10-frame cg130_pc2 closest neighbor signed distance to Box 1 & Box 2 faces ---
    ax = axes[0, 1]
    frames_order = ["6CM9_ref"] + [f"frame_{i:02d}" for i in range(1, 11)]
    x = np.arange(len(frames_order))
    x_labels = ["6CM9"] + [f"F{i:02d}" for i in range(1, 11)]

    def series_for(ch, col):
        sub = df_m2[df_m2["chain"] == ch].set_index("frame")
        return [float(sub.loc[f, col]) for f in frames_order]

    # Box 1 closest chains: L (P2_AP1-b1), W (P3_AP1-g), N (P2_AP1-g)
    ax.plot(x, series_for("L", "aa_box1_signed_dist_A"), "o-", color="#1F77B4", lw=2.0, label="L (P2_AP1-b1) -> Box 1 face")
    ax.plot(x, series_for("W", "aa_box1_signed_dist_A"), "s--", color="#17BECF", lw=1.6, label="W (P3_AP1-g) -> Box 1 face")
    # Box 2 closest chains: W (P3_AP1-g), Y (P3_AP1-u1), L (P2_AP1-b1)
    ax.plot(x, series_for("W", "aa_box2_signed_dist_A"), "D-", color="#D62728", lw=2.0, label="W (P3_AP1-g) -> Box 2 face")
    ax.plot(x, series_for("Y", "aa_box2_signed_dist_A"), "^-", color="#FF7F0E", lw=1.8, label="Y (P3_AP1-u1) -> Box 2 face")
    ax.plot(x, series_for("L", "aa_box2_signed_dist_A"), "v:", color="#7F7F7F", lw=1.3, label="L (P2_AP1-b1) -> Box 2 face")

    ax.axhline(0.0, color="black", lw=1.2, ls="-")
    ax.axhspan(-2.5, 0.0, color="#FFCCCC", alpha=0.45)
    ax.axvspan(1.6, 4.4, color="#E8F5E9", alpha=0.45, label="Near-native F02-F04")
    ax.axvspan(4.6, 8.4, color="#FFEBEE", alpha=0.35, label="CG over-compacted F05-F08")
    ax.text(0.15, -1.6, "INSIDE BOX (<= 0 A): 0/24 chains in ALL frames", fontsize=8, color="#8B0000", fontweight="bold")
    ax.annotate("F01 extreme swing:\nW=1.74A, Y=1.87A\n(outside Box 2)", xy=(1, 1.74), xytext=(2.2, 1.2),
                arrowprops=dict(arrowstyle="->", color="#B22222", lw=1.1), fontsize=7.8, color="#B22222", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=8.5)
    ax.set_ylim(-2.5, 34.0)
    ax.set_ylabel("Signed Distance to Nearest Box Face (A)")
    ax.set_title("(B) Closest Stripped Neighbors vs Box 1/2 Across 6CM9 & 10 Frames")
    ax.legend(loc="upper right", fontsize=7.4, ncol=1, frameon=True)

    # --- Panel C: 2D Spatial Projection (X-Z / Y-Z principal plane around P2) in 6CM9 ---
    ax = axes[1, 0]
    ca_xyz, ca_ch, _ = load_ca_6cm9()
    b1_c = np.array(summary["meta"]["native_6cm9_box1_center"])
    b2_c = np.array(summary["meta"]["native_6cm9_box2_center"])

    # Project onto (Y, Z) plane since X is roughly along trimer 3-fold / radial separates nicely;
    # Use PCA of K+P+R+L+W so Box 1, Box 2, L, N, O, Q, J, W, Y separate cleanly in 2D.
    m_focus = np.isin(ca_ch, ["K", "P", "R", "L", "W", "Y"])
    mean_f = ca_xyz[m_focus].mean(axis=0)
    _, _, Vt = np.linalg.svd(ca_xyz[m_focus] - mean_f, full_matrices=False)
    basis = Vt[:2].T  # (3, 2)

    def proj(pts):
        return (pts - mean_f) @ basis

    # Plot background other chains faintly
    m_bg = ~np.isin(ca_ch, ["K", "P", "R", "L", "N", "O", "Q", "J", "M", "W", "Y"])
    bg2 = proj(ca_xyz[m_bg])
    ax.scatter(bg2[:, 0], bg2[:, 1], s=4, color="#E0E0E0", alpha=0.45, label="Other P1/P3 chains", zorder=1)

    chain_styles = [
        ("L", "#9ECAE1", 10, "L (P2_AP1-b1, BSA=4009)"),
        ("N", "#C7E9C0", 8,  "N (P2_AP1-g, BSA=689)"),
        ("O", "#FDD0A2", 10, "O (P2_Arf1-g, BSA=317)"),
        ("Q", "#DADAEB", 10, "Q (P2_AP1-s1) + J (Nef-pep)"),
        ("W", "#FCAE91", 8,  "W (P3_AP1-g, nearest Box2)"),
        ("Y", "#FCBBA1", 8,  "Y (P3_AP1-u1)"),
        ("P", "#1F77B4", 16, "P (P2_AP1-u1, CORE)"),
        ("R", "#D62728", 18, "R (P2_Nef-core, CORE)"),
        ("K", "#2CA02C", 26, "K (P2_Tetherin, CORE)"),
        ("J", "#9467BD", 26, None),
    ]
    for ch, col, sz, lbl in chain_styles:
        p2 = proj(ca_xyz[ca_ch == ch])
        zord = 4 if ch in ("K", "P", "R", "J") else 2
        ax.scatter(p2[:, 0], p2[:, 1], s=sz, color=col, alpha=0.85 if zord == 4 else 0.55, label=lbl, zorder=zord, edgecolors="none")
        cen = p2.mean(axis=0)
        if ch in ("K", "P", "R", "L", "N", "O", "Q", "J", "W", "Y"):
            ax.text(cen[0], cen[1], ch, fontsize=8.5, fontweight="bold",
                    color="black" if ch not in ("R", "P") else "white",
                    ha="center", va="center",
                    bbox=dict(boxstyle="circle,pad=0.15", facecolor=col, edgecolor="black", lw=0.6, alpha=0.9), zorder=7)

    # Mark Box 1 and Box 2 centers + projected 26A / 20A footprints
    b1_2d = proj(b1_c[None, :])[0]
    b2_2d = proj(b2_c[None, :])[0]
    ax.add_patch(mpatches.Circle(b1_2d, radius=13.0, fill=False, edgecolor="#006400", lw=2.0, ls="--", zorder=8))
    ax.add_patch(mpatches.Circle(b2_2d, radius=10.0, fill=False, edgecolor="#8B008B", lw=2.0, ls=":", zorder=8))
    ax.scatter([b1_2d[0]], [b1_2d[1]], marker="*", s=160, color="#006400", zorder=9)
    ax.scatter([b2_2d[0]], [b2_2d[1]], marker="*", s=160, color="#8B008B", zorder=9)
    ax.text(b1_2d[0] + 4, b1_2d[1] + 13.5, "Box 1 (26^3 A)", color="#006400", fontsize=8.2, fontweight="bold", zorder=9)
    ax.text(b2_2d[0] + 3, b2_2d[1] - 12.5, "Box 2 (20^3 A)", color="#8B008B", fontsize=8.2, fontweight="bold", zorder=9)

    ax.set_xlabel("Local Principal Axis 1 (A)")
    ax.set_ylabel("Local Principal Axis 2 (A)")
    ax.set_title("(C) 2D Spatial Architecture of 6CM9 Around Core K+P+R")
    ax.set_xlim(-95, 105)
    ax.set_ylim(-80, 95)
    ax.legend(loc="lower left", fontsize=6.9, ncol=2, frameon=True, framealpha=0.9)

    # --- Panel D: Chain-selection options comparison (Size vs Pocket Coverage) ---
    ax = axes[1, 1]
    opts_keep = ["R_only", "P_R_binary", "K_P_R_selected", "KPR_plus_P_scaffolds", "Protomer2_9chains", "Full_trimer_27chains"]
    sub_s = df_sel[df_sel["option"].isin(opts_keep)].copy()
    sub_s["option"] = pd.Categorical(sub_s["option"], categories=opts_keep, ordered=True)
    sub_s = sub_s.sort_values("option")

    labels_d = [
        "R only\n(1 ch, 131 aa)",
        "P+R\n(2 ch, 546 aa)",
        "K+P+R\n(3 ch, 559 aa)\n[SELECTED]",
        "K+P+R+L+N\n(5 ch, 1714 aa)",
        "Protomer 2\n(9 ch, 2194 aa)",
        "Full Trimer\n(27 ch, 6582 aa)",
    ]
    x_d = np.arange(len(sub_s))
    w = 0.28
    b1_cov = sub_s["box1_6A_wall_coverage_6cm9"].values * 100.0
    b2_cov = sub_s["box2_6A_wall_coverage_6cm9"].values * 100.0
    res_pct = sub_s["frac_trimer_res"].values * 100.0

    bars1 = ax.bar(x_d - w, b1_cov, width=w, color="#2CA02C", label="Box 1 (<=6 A wall) Coverage (%)")
    bars2 = ax.bar(x_d,     b2_cov, width=w, color="#9467BD", label="Box 2 (<=6 A wall) Coverage (%)")
    bars3 = ax.bar(x_d + w, res_pct, width=w, color="#FF7F0E", alpha=0.85, label="System Size (% of 6,582 aa)")

    for bars in (bars1, bars3):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.2)

    ax.axvspan(1.55, 2.45, color="#E8F5E9", alpha=0.55, zorder=0)
    ax.set_xticks(x_d)
    ax.set_xticklabels(labels_d, fontsize=7.8)
    ax.set_ylim(0, 130)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("(D) Chain-Selection Trade-Off: Pocket Wall Completeness vs Cost")
    ax.legend(loc="upper center", fontsize=7.5, ncol=2, frameon=True)
    ax.text(
        2.0, 52,
        "Sweet spot:\n100.0% Box1/2\nwalls at 8.5%\nsystem cost",
        ha="center", va="center", fontsize=7.8, fontweight="bold", color="#1B5E20",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#2CA02C", lw=1.2),
    )

    out_p = OUT_DIR / "fig1_27chain_neighborhood_and_box_boundaries.png"
    fig.savefig(out_p, dpi=300)
    plt.close(fig)
    print(f"Saved {out_p}")


def plot_fig2(summary: dict, df_b1_lig: pd.DataFrame, df_b2_lig: pd.DataFrame, df_gaps: pd.DataFrame, df_term: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 10.5))
    fig.subplots_adjust(hspace=0.34, wspace=0.26, top=0.92, bottom=0.08, left=0.07, right=0.97)
    fig.suptitle(
        "Phase 3 Step 2.1: Docked Ligand Occlusion Check (Zero Neighbor Clash) & Missing-Loop / Termini Boundary Audit",
        fontsize=12.8, fontweight="bold", y=0.97,
    )

    # --- Panel A: Box 1 & Box 2 docked poses min distance to 24 stripped neighbor chains ---
    ax = axes[0, 0]
    groups = [
        ("Box1 Flex5\nTop-50",   df_b1_lig[(df_b1_lig["arm"] == "box1_flex5") & (df_b1_lig["is_top50"])]["aa_min_dist_nb_A"].values, "#2CA02C"),
        ("Box1 Flex5\nPareto-109", df_b1_lig[(df_b1_lig["arm"] == "box1_flex5") & (df_b1_lig["is_pareto"])]["aa_min_dist_nb_A"].values, "#1F77B4"),
        ("Box1 Flex5\nAll 300",  df_b1_lig[df_b1_lig["arm"] == "box1_flex5"]["aa_min_dist_nb_A"].values, "#6BAED6"),
        ("Box1 Rigid\nAll 300",  df_b1_lig[df_b1_lig["arm"] == "box1_rigid"]["aa_min_dist_nb_A"].values, "#9ECAE1"),
        ("Box2 W113\nBest 129",  df_b2_lig[df_b2_lig["arm_tag"] == "box2_w113_best"]["aa_min_dist_nb_A"].values, "#9467BD"),
        ("Box2 W113\nF03 (129)", df_b2_lig[df_b2_lig["arm_tag"] == "box2_w113_f03"]["aa_min_dist_nb_A"].values, "#C5B0D5"),
        ("Box2 Rigid\nF09 (129)", df_b2_lig[df_b2_lig["arm_tag"] == "box2_rigid_f09"]["aa_min_dist_nb_A"].values, "#E377C2"),
    ]
    positions = np.arange(len(groups))
    bp = ax.boxplot(
        [g[1] for g in groups], positions=positions, widths=0.52, patch_artist=True,
        showfliers=True, flierprops=dict(marker="o", markersize=3, alpha=0.5),
        medianprops=dict(color="black", lw=1.6),
    )
    for patch, (_, _, col) in zip(bp["boxes"], groups):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)

    ax.axhline(4.5, color="#D62728", ls="--", lw=1.4, label="Direct wall contact threshold (4.5 A)")
    ax.axhline(2.0, color="#8B0000", ls=":", lw=1.4, label="Hard steric clash threshold (2.0 A)")
    ax.axhspan(0, 4.5, color="#FFCCCC", alpha=0.35)

    for i, (_, vals, _) in enumerate(groups):
        ax.text(i, float(vals.min()) - 1.3, f"min\n{vals.min():.1f}A", ha="center", va="top", fontsize=7.2, fontweight="bold", color="#1B5E20")

    ax.set_xticks(positions)
    ax.set_xticklabels([g[0] for g in groups], fontsize=7.8)
    ax.set_ylim(0, 31.5)
    ax.set_ylabel("Min Heavy-Atom Distance to 24 Stripped Chains (A)")
    ax.set_title("(A) Docked Ligand Steric Check vs 24 Stripped Neighbors (All 0 Clashes)")
    ax.legend(loc="lower right", fontsize=7.6, frameon=True)

    # --- Panel B: Missing-loop spans & truncated termini distances to Box 1 / Box 2 ---
    ax = axes[0, 1]
    f_order = ["6CM9_ref"] + [f"frame_{i:02d}" for i in range(1, 11)]
    x_f = np.arange(len(f_order))
    x_lbl = ["6CM9"] + [f"F{i:02d}" for i in range(1, 11)]
    dfg = df_gaps.set_index("frame").loc[f_order]

    ax.plot(x_f, dfg["term_R64_box1_sd_A"], "o-", color="#D62728", lw=2.0, label="R:GLU64 (NH3+, gap 27-63) -> Box 1")
    ax.plot(x_f, dfg["term_K4_box1_sd_A"],  "s-", color="#FF7F0E", lw=1.8, label="K:THR4 (NH3+, N-trunc) -> Box 1")
    ax.plot(x_f, dfg["term_K16_box1_sd_A"], "^--", color="#1F77B4", lw=1.6, label="K:SER16 (COO-, C-trunc) -> Box 1")
    ax.plot(x_f, dfg["term_R6_box2_sd_A"],  "D-", color="#9467BD", lw=2.0, label="R:SER6 (NH3+, N-trunc) -> Box 2")
    ax.plot(x_f, dfg["term_R148_box2_sd_A"], "v:", color="#2CA02C", lw=1.5, label="R:VAL148 (gap 149-179) -> Box 2")
    ax.plot(x_f, dfg["term_P138_box1_sd_A"], "x:", color="#7F7F7F", lw=1.3, label="P:GLY138 (gap 139-145) -> Box 1")

    ax.axhline(0.0, color="black", lw=1.2)
    ax.axhspan(-9.5, 0.0, color="#FFEBEE", alpha=0.55)
    ax.text(0.15, -8.5, "INSIDE DOCKING BOX (<= 0 A): Artificial charged termini / gap edges!", fontsize=7.8, color="#8B0000", fontweight="bold")
    ax.set_xticks(x_f)
    ax.set_xticklabels(x_lbl, fontsize=8.5)
    ax.set_ylim(-9.5, 29.0)
    ax.set_ylabel("Signed Distance of Terminus/Gap-Edge to Box Face (A)")
    ax.set_title("(B) Truncated Termini & Gap Edges Relative to Docking Boxes")
    ax.legend(loc="upper right", fontsize=7.3, frameon=True)

    # --- Panel C: Box 1 Flex5 Top-50 & Pareto-109 proximity to R:GLU64(NH3+) & Step 1.3 R:ACE63 cap ---
    ax = axes[1, 0]
    sub_b1 = df_term[df_term["arm"] == "box1_flex5"].copy()
    sub_other = sub_b1[~sub_b1["is_top50"] & ~sub_b1["is_pareto"]]
    sub_par = sub_b1[sub_b1["is_pareto"] & ~sub_b1["is_top50"]]
    sub_t50 = sub_b1[sub_b1["is_top50"]]

    ax.scatter(sub_other["min_dist_relaxed_cap_A"], sub_other["score"], s=20, color="#BDBDBD", alpha=0.55, label=f"Other Box1 (n={len(sub_other)})")
    ax.scatter(sub_par["min_dist_relaxed_cap_A"], sub_par["score"], s=32, color="#1F77B4", alpha=0.75, label=f"Pareto-only (n={len(sub_par)})")
    ax.scatter(sub_t50["min_dist_relaxed_cap_A"], sub_t50["score"], s=48, color="#D62728", edgecolor="black", lw=0.5, alpha=0.9, label=f"Top-50 (n={len(sub_t50)})")

    # Highlight PCB molecules
    sub_pcb = sub_b1[sub_b1["is_pcb_apolar_frag"]]
    ax.scatter(sub_pcb["min_dist_relaxed_cap_A"], sub_pcb["score"], s=58, marker="s", facecolors="none", edgecolors="#FF7F0E", lw=1.6, label=f"Apolar/PCB frags (n={len(sub_pcb)})")

    ax.axvline(2.0, color="#8B0000", ls=":", lw=1.4)
    ax.axvline(3.0, color="#D62728", ls="--", lw=1.4)
    ax.axvspan(0, 3.0, color="#FFCCCC", alpha=0.35)

    # Annotate key examples (both clashing with ACE63/ACE3 and clean deep-pocket hits)
    annots = [
        ("IPPIDB_904",   (0.7, -0.52)),
        ("IPPIDB_732",   (0.6, +0.02)),
        ("IPPIDB_846",   (0.8, -0.26)),
        ("EDRUG3D_0070", (-1.3, +0.58)),
        ("EDRUG3D_2044", (0.7, +0.52)),
        ("IPPIDB_270",   (0.4, -0.22)),
        ("EDRUG3D_2175", (0.4, -0.25)),
        ("IPPIDB_733",   (0.4, +0.25)),
    ]
    t50_idx = sub_b1.set_index("mol_id")
    for mid, (dx, dy) in annots:
        if mid in t50_idx.index:
            xv = float(t50_idx.loc[mid, "min_dist_relaxed_cap_A"])
            yv = float(t50_idx.loc[mid, "score"])
            col = "#8B0000" if xv < 3.0 else "#1B5E20"
            ax.annotate(
                mid, xy=(xv, yv), xytext=(xv + dx, yv + dy),
                fontsize=7.3, fontweight="bold", color=col,
                arrowprops=dict(arrowstyle="-", color=col, lw=0.7),
            )

    n_t50_lt2 = int((sub_t50["min_dist_relaxed_cap_A"] < 2.0).sum())
    n_t50_lt3 = int((sub_t50["min_dist_relaxed_cap_A"] < 3.0).sum())
    n_t50_lt45 = int((sub_t50["min_dist_relaxed_cap_A"] < 4.5).sum())
    pcb_min = float(sub_pcb["min_dist_relaxed_cap_A"].min())
    pcb_max = float(sub_pcb["min_dist_relaxed_cap_A"].max())
    ax.text(
        0.98, 0.04,
        f"Box1 Top-50 vs Step 1.3 ACE/NME caps:\n<2.0 A clash: {n_t50_lt2}/50 (incl. #2 IPPIDB_904, #5 IPPIDB_732)\n<3.0 A steric: {n_t50_lt3}/50 (18%) | <4.5 A: {n_t50_lt45}/50 (32%)\nAll 10 apolar/PCB frags clear caps ({pcb_min:.1f}-{pcb_max:.1f} A)",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF8E7", edgecolor="#D9A74A"),
    )

    ax.set_xlim(0.5, 17.0)
    ax.set_ylim(-15.8, -8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Min Distance of Old Pose to Step 1.3 ACE/NME Caps (A)")
    ax.set_ylabel("DSDPFlex Best Score (kcal/mol)")
    ax.set_title("(C) Box 1 Top-50 Poses Intruding Missing-Loop Space (R:ACE63 / K:ACE3)")
    ax.legend(loc="upper right", fontsize=7.4, frameon=True)

    # --- Panel D: Box 2 5 Probes + 124 Library Molecules vs Neighbors & R:SER6(NH3+) ---
    ax = axes[1, 1]
    sub_b2_n = df_b2_lig[df_b2_lig["arm_tag"] == "box2_w113_best"].copy()
    sub_b2_t = df_term[df_term["arm"] == "box2_w113_best"][["mol_id", "dist_R6_A", "nearest_charged_term_atom_A", "min_dist_relaxed_cap_A"]]
    m_b2 = sub_b2_n.merge(sub_b2_t, on="mol_id", how="left")

    non_p = m_b2[~m_b2["is_probe"]]
    probes = m_b2[m_b2["is_probe"]]

    ax.scatter(non_p["dist_R6_A"], non_p["aa_min_dist_nb_A"], s=24, color="#8DA0CB", alpha=0.65, label=f"Box 2 library (n={len(non_p)})")

    p_colors = {
        "PROBE_DLC27_CID1363752": ("#2CA02C", "DLC27 (Pos)"),
        "PROBE_D1_CID308963":     ("#1F77B4", "D1 (Pos)"),
        "PROBE_B9_CID4553981":    ("#FF7F0E", "B9 (Dimer ctrl)"),
        "PROBE_BafilomycinA1_CID6436223": ("#9467BD", "BafA1 (Macro)"),
        "PROBE_ConcanamycinA_CID6438151": ("#D62728", "CMA (Macro)"),
    }
    probe_offsets = {
        "PROBE_DLC27_CID1363752": (0.45, +1.5),
        "PROBE_D1_CID308963":     (0.35, +1.0),
        "PROBE_B9_CID4553981":    (0.35, +0.9),
        "PROBE_BafilomycinA1_CID6436223": (0.35, +0.9),
        "PROBE_ConcanamycinA_CID6438151": (-1.75, -2.0),
    }
    for _, r in probes.iterrows():
        col, lbl = p_colors.get(r["mol_id"], ("black", r["mol_id"]))
        ox, oy = probe_offsets.get(r["mol_id"], (0.25, 0.7))
        ax.scatter(r["dist_R6_A"], r["aa_min_dist_nb_A"], s=95, marker="*", color=col, edgecolor="black", lw=0.6, zorder=6, label=lbl)
        ax.annotate(
            f"{lbl.split()[0]} ({r['frame'].replace('frame_','F')})",
            xy=(r["dist_R6_A"], r["aa_min_dist_nb_A"]),
            xytext=(r["dist_R6_A"] + ox, r["aa_min_dist_nb_A"] + oy),
            fontsize=7.6, fontweight="bold", color=col,
            arrowprops=dict(arrowstyle="-", color=col, lw=0.7),
        )

    ax.axvline(4.5, color="#D62728", ls="--", lw=1.2)
    ax.axhline(4.5, color="#D62728", ls="--", lw=1.2)
    ax.axvspan(0, 4.5, color="#FFF3E0", alpha=0.45)
    ax.axhspan(0, 4.5, color="#FFCCCC", alpha=0.35)
    ax.text(
        0.98, 0.05,
        "Box 2 W113 best (129 mols):\n- 0/129 within 6 A of ANY neighbor (min 7.58 A)\n- 4/129 within 4.5 A of R:SER6 sidechain\n- 0/129 within 4.5 A of R:SER6(NH3+) N atom\n- In F09 rigid, D1 is 4.33 A from R:SER6(NH3+)",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F3E5F5", edgecolor="#8E24AA"),
    )
    ax.set_xlim(2.5, 11.5)
    ax.set_ylim(0.0, 31.0)
    ax.set_xlabel("Min Distance to Truncated N-Term R:SER6 (A)")
    ax.set_ylabel("Min Distance to Closest Stripped Neighbor Chain (A)")
    ax.set_title("(D) Box 2 Probes & Library: Neighbor Clearance vs R:SER6 Proximity")
    ax.legend(loc="upper right", fontsize=7.3, ncol=2, frameon=True)

    out_p = OUT_DIR / "fig2_ligand_occlusion_and_missing_loop_boundaries.png"
    fig.savefig(out_p, dpi=300)
    plt.close(fig)
    print(f"Saved {out_p}")


def main() -> None:
    global IN_DIR, OUT_DIR
    parser = argparse.ArgumentParser(description="Phase 3 Step 2.1 plot generator (guarded)")
    parser.add_argument("--in-dir", default="10177/phase3/step2_1", help="Input data directory")
    parser.add_argument("--out-dir", default=None, help="Required isolated output directory (protected default disabled)")
    parser.add_argument("--repo-root", default=None, help="Repository root override")
    args = parser.parse_args()

    repo_root = get_repo_root(args.repo_root)
    out_dir = require_out_path_or_exit(args.out_dir, "--out-dir", "phase3_step2_1_plot.py")
    enforce_safe_write_targets(
        [
            out_dir,
            out_dir / "fig1_27chain_neighborhood_and_box_boundaries.png",
            out_dir / "fig2_ligand_occlusion_and_missing_loop_boundaries.png",
        ],
        repo_root=repo_root,
    )
    if plt is None or np is None or pd is None:
        sys.exit("ERROR: matplotlib, numpy, pandas are required to execute phase3_step2_1_plot.py")
    IN_DIR = Path(args.in_dir)
    OUT_DIR = out_dir
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    summary = json.load(open(IN_DIR / "step2_1_summary.json"))
    df_m1 = pd.read_csv(IN_DIR / "kpr_vs_24neighbors_6cm9_contacts.csv")
    df_m2 = pd.read_csv(IN_DIR / "neighbors_vs_boxes_10frames.csv")
    df_sel = pd.read_csv(IN_DIR / "chain_selection_options_comparison.csv")
    df_b1_lig = pd.read_csv(IN_DIR / "ligands_vs_neighbors_box1.csv")
    df_b2_lig = pd.read_csv(IN_DIR / "ligands_vs_neighbors_box2.csv")
    df_gaps = pd.read_csv(IN_DIR / "missing_loops_and_termini_audit.csv")
    df_term = pd.read_csv(IN_DIR / "ligands_vs_termini_and_gaps.csv")

    plot_fig1(summary, df_m1, df_m2, df_sel)
    plot_fig2(summary, df_b1_lig, df_b2_lig, df_gaps, df_term)


if __name__ == "__main__":
    main()
