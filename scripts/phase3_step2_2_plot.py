#!/usr/bin/env python3
"""
Phase 3 Step 2.2: Generate 3 publication-quality 4-panel (300 dpi) audit figures:
  1. fig1_dsdpflex_formula_and_prot_strain.png
  2. fig2_pcb_bias_cap_fate_and_recalibration.png
  3. fig3_roc_hbond_bug_and_box2_specificity.png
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
    import numpy as np
    import pandas as pd
    from scipy import stats
except ImportError:
    matplotlib = plt = np = pd = stats = None  # type: ignore[assignment]

sys.path.insert(0, str(Path(__file__).resolve().parent / "repro"))
from paths import enforce_safe_write_targets, get_repo_root, require_out_path_or_exit

if plt is not None:
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

IN_DIR = Path("10177/phase3/step2_2")
OUT_DIR = None


def make_fig1(summary: dict, df_leg: pd.DataFrame, df_rel: pd.DataFrame):
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 10.0))
    fig.subplots_adjust(hspace=0.34, wspace=0.28)

    # Panel A: Legacy F02+F03 reported score vs dE_prot_flex (protein strain omitted in score!)
    ax = axes[0, 0]
    sub = df_leg[df_leg["frame"].isin(["frame_02", "frame_03"])].copy()
    f02 = sub[sub["frame"] == "frame_02"]
    f03 = sub[sub["frame"] == "frame_03"]
    ax.scatter(f02["reported_score"], f02["dE_prot_flex"], s=18, alpha=0.55, color="#D95F02", label="Legacy F02 (n=318)")
    ax.scatter(f03["reported_score"], f03["dE_prot_flex"], s=18, alpha=0.50, color="#1B9E77", label="Legacy F03 (n=318)")
    ax.axhline(0.0, color="#666666", lw=1.0, ls="--")
    ax.axhline(2.0, color="#B2182B", lw=1.0, ls=":", label="High strain (+2 kcal/mol)")

    annots = [
        ("frame_03", "IPPIDB_270", "IPPIDB_270 (F03 #1)\nrep=-15.25, dE_prot=+16.75!", (14, -26)),
        ("frame_02", "EDRUG3D_2175", "EDRUG3D_2175 (F02)\nrep=-13.44, dE_prot=+4.77", (22, 34)),
        ("frame_02", "IPPIDB_1925", "IPPIDB_1925 (PCB)\nrep=-10.36, dE_prot=+1.74", (45, 20)),
    ]
    for fid, mid, txt, off in annots:
        r = sub[(sub["frame"] == fid) & (sub["mol_id"] == mid)]
        if len(r):
            x, y = float(r["reported_score"].iloc[0]), float(r["dE_prot_flex"].iloc[0])
            ax.scatter([x], [y], s=55, edgecolor="black", facecolor="#E41A1C", zorder=6)
            ax.annotate(
                txt, xy=(x, y), xytext=off, textcoords="offset points",
                fontsize=7.5, fontweight="bold", color="#7F0000",
                bbox=dict(boxstyle="round,pad=0.2", fc="#FFF5F0", ec="#B2182B", lw=0.7),
                arrowprops=dict(arrowstyle="->", color="#7F0000", lw=0.9),
            )
    ax.set_xlabel("DSDPFlex Reported Score (kcal/mol; omits protein strain)")
    ax.set_ylabel("Flexible-Sidechain Strain $\\Delta E_{\\mathrm{prot}}$ (kcal/mol)")
    ax.set_title("A. DSDPFlex Omits Protein Strain in Reported Scores")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)
    ax.set_ylim(-5, 19)

    # Panel B: --no_norm (flex_ratio=1.0) vs Default (flex_ratio=0.25-0.33) ablation
    ax = axes[0, 1]
    nn = summary["nonorm_ablation_30mols"]
    groups = [
        ("legacy_frame_02_pcb_apolar", "Leg F02\nPCB (n=10)"),
        ("legacy_frame_02_top20", "Leg F02\nTop-20"),
        ("legacy_frame_03_pcb_apolar", "Leg F03\nPCB (n=10)"),
        ("relaxed_frame_02_pcb_apolar", "Rel F02\nPCB (n=10)"),
        ("relaxed_frame_02_top20", "Rel F02\nTop-20"),
        ("relaxed_frame_03_top20", "Rel F03\nTop-20"),
    ]
    x = np.arange(len(groups))
    w = 0.26
    rig_v = [-nn[k]["rigid_med"] for k, _ in groups]
    nn_v = [-nn[k]["flex_nonorm_med"] for k, _ in groups]
    def_v = [-nn[k]["flex_default_med"] for k, _ in groups]
    ax.bar(x - w, rig_v, w, color="#4E79A7", label="Rigid DSDP")
    ax.bar(x, nn_v, w, color="#59A14F", label="DSDPFlex --no_norm (1:1 prot)")
    ax.bar(x + w, def_v, w, color="#E15759", label="DSDPFlex Default ($\\gamma$=0.25-0.33)")
    for i, (k, _) in enumerate(groups):
        inf = nn[k]["inflation_def_vs_nonorm_med"]
        ax.text(x[i] + w, def_v[i] + 0.25, f"+{inf:.2f}", ha="center", va="bottom", fontsize=7.5, color="#B2182B", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in groups], fontsize=8)
    ax.set_ylabel("Median Score Magnitude (-kcal/mol, higher = stronger)")
    ax.set_title("B. flex_ratio Down-Weighting Inflates Small/Rigid Ligands")
    ax.set_ylim(0, 15.2)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)

    # Panel C: Sidechain Rotamer Outliers & Internal Clashes (<2.5 A) Legacy vs Relaxed
    ax = axes[1, 0]
    st = summary["energy_decomposition_and_strain"]
    cats = ["F02", "F03", "F04"]
    x = np.arange(len(cats))
    w = 0.20
    leg_rot = [st["box1_legacy"][f"frame_0{i}"]["rot_outlier_mean"] for i in (2, 3, 4)]
    rel_rot = [st["box1_relaxed"][f"frame_0{i}"]["rot_outlier_mean"] for i in (2, 3, 4)]
    leg_cl = [st["box1_legacy"][f"frame_0{i}"]["internal_clash_lt2p5_any_pct"] for i in (2, 3, 4)]
    rel_cl = [st["box1_relaxed"][f"frame_0{i}"]["internal_clash_lt2p5_any_pct"] for i in (2, 3, 4)]
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    b1 = ax.bar(x - 1.5 * w, leg_rot, w, color="#D95F02", label="Legacy: Mean Rotamer Outliers (/5)")
    b2 = ax.bar(x - 0.5 * w, rel_rot, w, color="#1B9E77", label="Relaxed: Mean Rotamer Outliers (/5)")
    b3 = ax2.bar(x + 0.5 * w, leg_cl, w, color="#F4A582", hatch="//", edgecolor="#B2182B", label="Legacy: Flex-Rigid Clash <2.5A (%)")
    b4 = ax2.bar(x + 1.5 * w, rel_cl, w, color="#A6DBA0", hatch="//", edgecolor="#1B7837", label="Relaxed: Flex-Rigid Clash <2.5A (%)")
    for i in range(3):
        ax.text(x[i] - 1.5 * w, leg_rot[i] + 0.06, f"{leg_rot[i]:.2f}", ha="center", fontsize=7.5)
        ax.text(x[i] - 0.5 * w, rel_rot[i] + 0.06, f"{rel_rot[i]:.2f}", ha="center", fontsize=7.5)
        ax2.text(x[i] + 0.5 * w, leg_cl[i] + 0.7, f"{leg_cl[i]:.1f}%", ha="center", fontsize=7.5, color="#B2182B")
        ax2.text(x[i] + 1.5 * w, rel_cl[i] + 0.7, f"{rel_cl[i]:.1f}%", ha="center", fontsize=7.5, color="#1B7837")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Frame 0{i}" for i in (2, 3, 4)])
    ax.set_ylabel("Mean Rotamer Outliers per Pose (out of 5 sidechains)")
    ax2.set_ylabel("Poses with Flex-Rigid Internal Clash <2.5 A (%)")
    ax.set_ylim(0, 3.3)
    ax2.set_ylim(0, 36)
    ax.set_title("C. Step 1.3 Relaxation Slashes Sidechain Distortion & Clashes")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=7.3, frameon=True, framealpha=0.92)

    # Panel D: F02 Surge Deconstruction Waterfall (300 primary molecules median)
    ax = axes[1, 1]
    l2 = st["box1_legacy"]["frame_02"]
    r2 = st["box1_relaxed"]["frame_02"]
    stages = [
        "Legacy\nRigid",
        "Legacy\nDSDPFlex\n(Reported)",
        "Legacy\nDSDPFlex\n(Net Penalized)",
        "Relaxed\nRigid\n(ACE/NME)",
        "Relaxed\nDSDPFlex\n(Reported)",
        "Relaxed\nDSDPFlex\n(Net Penalized)",
    ]
    vals = [
        -l2["rigid_med"],
        -l2["flex_rep_med"],
        -l2["net_penalized_med"],
        -r2["rigid_med"],
        -r2["flex_rep_med"],
        -r2["net_penalized_med"],
    ]
    cols = ["#4E79A7", "#E15759", "#F28E2B", "#4E79A7", "#76B7B2", "#59A14F"]
    xs = np.arange(len(stages))
    bars = ax.bar(xs, vals, width=0.58, color=cols, edgecolor="#333333", lw=0.7)
    for xi, v in zip(xs, vals):
        ax.text(xi, v + 0.18, f"-{v:.2f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax.annotate(
        "Apparent F02 surge:\n-3.44 (-2.97 paired)", xy=(1, vals[1]), xytext=(0.1, 12.6),
        fontsize=7.8, color="#B2182B", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#B2182B", lw=1.0),
    )
    ax.annotate(
        "After Relax + Strain Penalty:\npaired $\\Delta_{\\mathrm{net}}$ = -0.026!", xy=(5, vals[5]), xytext=(3.1, 12.1),
        fontsize=7.8, color="#1B7837", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="#EDF8E9", ec="#1B7837", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#1B7837", lw=1.0),
    )
    ax.set_xticks(xs)
    ax.set_xticklabels(stages, fontsize=7.6)
    ax.set_ylabel("Median Score Magnitude (-kcal/mol, 300 Box 1 mols)")
    ax.set_ylim(0, 14.2)
    ax.set_title("D. Deconstruction of Legacy Frame 02 Surge (-3.44 -> -0.03)")

    fig.suptitle("Phase 3 Step 2.2 (Fig 1): DSDPFlex Scoring Mechanics, Protein-Strain Omission & F02 Deconstruction", fontsize=12, fontweight="bold", y=0.985)
    out_p = OUT_DIR / "fig1_dsdpflex_formula_and_prot_strain.png"
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_p}")


def make_fig2(summary: dict, comp: pd.DataFrame):
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 10.0))
    fig.subplots_adjust(hspace=0.35, wspace=0.28)

    # Panel A: Global 4,275-molecule Uni-Dock Box 1 Vina Bias
    ax = axes[0, 0]
    s3 = pd.read_csv("10177/trackb_step3/analysis/merged_rdkit_flex_box1.csv")
    s3_nm = s3[(~s3["is_macrocycle"].astype(bool)) & (s3["frame_03"] < 0) & (s3["frame_04"] < 0)]
    feats = ["HeavyAtoms", "MW", "cLogP", "HBA", "TPSA", "HBD", "RotB", "QED"]
    rhos_f04 = [float(stats.spearmanr(s3_nm["frame_04"], s3_nm[f])[0]) for f in feats]
    rhos_best = [float(stats.spearmanr(s3_nm["best_score"], s3_nm[f])[0]) for f in feats]
    y = np.arange(len(feats))
    h = 0.36
    ax.barh(y - h / 2, rhos_f04, h, color="#E15759", label="Box 1 Frame 04 (n=4,275)")
    ax.barh(y + h / 2, rhos_best, h, color="#4E79A7", label="Box 1 10-Frame Best (n=4,275)")
    ax.axvline(0.0, color="black", lw=0.9)
    for yi, r4 in zip(y, rhos_f04):
        ha = "right" if r4 < 0 else "left"
        dx = -0.02 if r4 < 0 else 0.02
        ax.text(r4 + dx, yi - h / 2, f"{r4:+.2f}", va="center", ha=ha, fontsize=7.5, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(feats)
    ax.set_xlim(-0.75, 0.48)
    ax.set_xlabel("Spearman $\\rho$ with Docking Score (negative = larger feature scores BETTER)")
    ax.set_title("A. Global Vina Size & Lipophilicity Bias (Full 4,275-Mol Screen)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)

    # Panel B: LE vs Standard LLE (pKd_est - cLogP) exposing PCB hydrophobic outliers
    ax = axes[0, 1]
    prim = comp[(~comp["is_neg_ctrl"]) & (~comp["is_macrocycle"].astype(bool)) & (~comp["pains_flag"].astype(bool))].copy()
    pcb = prim[prim["is_pcb_or_apolar_outlier"]]
    other = prim[~prim["is_pcb_or_apolar_outlier"]]
    ax.scatter(other["rel_net_LE"], other["rel_net_LLE_std"], s=24, alpha=0.55, color="#4E79A7", label="Other Primary Box 1 (n=274)")
    ax.scatter(pcb["rel_net_LE"], pcb["rel_net_LLE_std"], s=65, color="#E41A1C", edgecolor="black", marker="D", zorder=5, label="PCB / Apolar Fragments (n=10)")
    ax.axhline(3.0, color="#1B7837", lw=1.0, ls="--", label="Drug-like LLE $\\geq$ 3.0")
    ax.axvline(0.30, color="#666666", lw=0.9, ls=":")

    for mid, lbl, off in [
        ("IPPIDB_1920", "IPPIDB_1920 (PCB,\nTPSA=0, LLE=0.6)", (-10, -34)),
        ("IPPIDB_1919", "IPPIDB_1919\n(PCB, LLE=-0.3)", (-72, -26)),
        ("IPPIDB_2014", "IPPIDB_2014 (LE=0.43, LLE=7.3)", (10, -4)),
        ("IPPIDB_468", "IPPIDB_468 (LE=0.41, LLE=5.8)", (14, 10)),
        ("EDRUG3D_1983", "EDRUG3D_1983 (LE=0.40, LLE=5.6)", (14, -14)),
    ]:
        if mid in prim.index:
            xv, yv = float(prim.loc[mid, "rel_net_LE"]), float(prim.loc[mid, "rel_net_LLE_std"])
            if not prim.loc[mid, "is_pcb_or_apolar_outlier"]:
                ax.scatter([xv], [yv], s=60, color="#2CA02C", edgecolor="black", zorder=6)
            ax.annotate(lbl, xy=(xv, yv), xytext=off, textcoords="offset points", fontsize=7.2,
                        fontweight="bold", arrowprops=dict(arrowstyle="->", lw=0.8, color="#333333"))
    ax.set_xlabel("Relaxed Strain-Penalized Ligand Efficiency LE (-$E_{\\mathrm{net}}$ / HA)")
    ax.set_ylabel("Standard Lipophilic Efficiency LLE ($pK_d^{\\mathrm{est}} - \\mathrm{cLogP}$)")
    ax.set_ylim(-5.6, 8.3)
    ax.set_xlim(0.06, 0.72)
    ax.set_title("B. Standard LLE Exposes Pure-Hydrophobic PCB Artifacts")
    ax.legend(loc="upper left", fontsize=7.5, frameon=True, framealpha=0.92)

    # Panel C: Step 2.1 Cap-Clash Top-50 Fate on Capped Relaxed ACE/NME Receptors
    ax = axes[1, 0]
    cf = summary["step21_cap_clash_fate_on_relaxed_acemne"]
    cf_sorted = sorted(cf, key=lambda d: -d["delta_rel_flx_vs_leg"])
    names = [d["mol_id"] for d in cf_sorted]
    leg_s = [-d["leg_flx_best"] for d in cf_sorted]
    rel_s = [-d["rel_flx_phys"] for d in cf_sorted]
    net_s = [-d["rel_net_phys"] for d in cf_sorted]
    rmsds = [d["same_frame_pose_rmsd_A"] for d in cf_sorted]
    y = np.arange(len(names))
    h = 0.27
    ax.barh(y - h, leg_s, h, color="#E15759", label="Legacy Flex5 (Uncapped)")
    ax.barh(y, rel_s, h, color="#4E79A7", label="Relaxed Flex5 (ACE/NME)")
    ax.barh(y + h, net_s, h, color="#59A14F", label="Relaxed Net (Strain-Penalized)")
    for yi, ls, rs, rm in zip(y, leg_s, rel_s, rmsds):
        rtxt = f"RMSD {rm:.1f}A" if (rm is not None and not np.isnan(rm)) else "F10 excluded"
        ax.text(ls + 0.15, yi - 0.1, f"-{ls-rs:.1f} | {rtxt}", va="center", fontsize=7.1, color="#7F0000")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 19.6)
    ax.set_xlabel("Score Magnitude (-kcal/mol)")
    ax.set_title("C. Fate of Step 2.1 R:ACE63/K:ACE3 Gap-Intruding Hits")
    ax.legend(loc="lower right", fontsize=7.5, frameon=True, framealpha=0.92)

    # Panel D: Recalibrated Physical Ensemble (Native 6CM9_ref_relaxed vs F02-F04_relaxed)
    ax = axes[1, 1]
    rec = summary["recalibrated_ensemble_vs_native_6cm9_relaxed"]
    ms = rec["median_scores_300"]
    fnames = ["6CM9_ref\n(Native)", "Frame 02\n(Relaxed)", "Frame 03\n(Relaxed)", "Frame 04\n(Relaxed)"]
    rig_m = [-ms["rel_rig_6CM9_ref"], -ms["rel_rig_F02"], -ms["rel_rig_F03"], -ms["rel_rig_F04"]]
    flx_m = [-ms["rel_flx_6CM9_ref"], -ms["rel_flx_F02"], -ms["rel_flx_F03"], -ms["rel_flx_F04"]]
    net_m = [-ms["rel_net_6CM9_ref"], -ms["rel_net_F02"], -ms["rel_net_F03"], -ms["rel_net_F04"]]
    xf = np.arange(4)
    ax.plot(xf, rig_m, "o-", lw=2.2, ms=7, color="#4E79A7", label="Relaxed Rigid DSDP")
    ax.plot(xf, flx_m, "s--", lw=2.0, ms=6.5, color="#E15759", label="Relaxed DSDPFlex (Reported)")
    ax.plot(xf, net_m, "D-", lw=2.3, ms=7, color="#2CA02C", label="Relaxed DSDPFlex (Net Penalized)")
    for i in range(4):
        ax.text(xf[i], net_m[i] - 0.35, f"-{net_m[i]:.2f}", ha="center", va="top", fontsize=7.8, color="#1B7837", fontweight="bold")
        ax.text(xf[i], flx_m[i] + 0.18, f"-{flx_m[i]:.2f}", ha="center", va="bottom", fontsize=7.6, color="#B2182B")
    box_txt = (
        "Recalibrated Single-Frame Miss Rate\n"
        "(6CM9_ref_relaxed vs 4-Frame Physical Ens.):\n"
        f"• Rigid Top-50 miss: {rec['rigid_6CM9_vs_phys4_top50']['miss_pct']:.1f}% (recall {rec['rigid_6CM9_vs_phys4_top50']['recall_pct']:.1f}%)\n"
        f"• Net-Flex Top-50 miss: {rec['flex_net_6CM9_vs_phys4_top50']['miss_pct']:.1f}% (recall {rec['flex_net_6CM9_vs_phys4_top50']['recall_pct']:.1f}%)\n"
        "• Native->F04 net gain: +2.93 kcal/mol\n"
        "(Replaces over-compacted F05 82% claim)"
    )
    ax.text(0.03, 0.96, box_txt, transform=ax.transAxes, va="top", fontsize=7.6,
            bbox=dict(boxstyle="round,pad=0.35", fc="#F7FBFF", ec="#4E79A7", lw=0.9))
    ax.set_xticks(xf)
    ax.set_xticklabels(fnames)
    ax.set_ylabel("Median Score Magnitude (-kcal/mol, 300 Box 1 mols)")
    ax.set_ylim(5.2, 12.6)
    ax.set_title("D. Physical Cryptic Pocket Confirmed vs Native 6CM9_ref")
    ax.legend(loc="lower right", frameon=True, framealpha=0.9)

    fig.suptitle("Phase 3 Step 2.2 (Fig 2): Scoring Bias, PCB/LLE Separation, Cap-Clash Fate & Physical Recalibration", fontsize=12, fontweight="bold", y=0.985)
    out_p = OUT_DIR / "fig2_pcb_bias_cap_fate_and_recalibration.png"
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_p}")


def make_fig3(summary: dict, comp: pd.DataFrame, df_hb1: pd.DataFrame):
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 10.0))
    fig.subplots_adjust(hspace=0.36, wspace=0.28)

    # Panel A: ROC-AUC = 1.000 Circularity Deconstruction (Selection Gap + Same-Family Correlation)
    ax = axes[0, 0]
    prim_nm = comp[(~comp["is_neg_ctrl"]) & (~comp["is_macrocycle"].astype(bool))]
    pos50_ids = prim_nm.sort_values("unidock_best").head(50).index
    neg18_ids = comp[comp["is_neg_ctrl"]].index
    rest_ids = prim_nm.index.difference(pos50_ids)

    ax.scatter(comp.loc[rest_ids, "unidock_best"], comp.loc[rest_ids, "rel_net_best_phys"], s=16, alpha=0.35, color="#999999", label="Other Box 1 Primary (n=234)")
    ax.scatter(comp.loc[pos50_ids, "unidock_best"], comp.loc[pos50_ids, "rel_net_best_phys"], s=32, alpha=0.85, color="#1B9E77", edgecolor="black", lw=0.4, label="Step 4 'Positives' (Uni-Dock Top-50)")
    ax.scatter(comp.loc[neg18_ids, "unidock_best"], comp.loc[neg18_ids, "rel_net_best_phys"], s=45, alpha=0.9, color="#E41A1C", marker="X", edgecolor="black", lw=0.4, label="Step 4 'Negatives' (Uni-Dock [-7,-4.5], n=18)")
    ax.axvspan(-11.05, -6.994, color="#FEE0D2", alpha=0.45, label="4.06 kcal/mol Artificial Selection Gap")
    ax.text(-9.02, -5.2, "CIRCULAR SELECTION GAP\n(4.06 kcal/mol)\nSame Vina family ->\nAUC ~ 1.00 guaranteed!", ha="center", va="center",
            fontsize=7.7, fontweight="bold", color="#7F0000", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#B2182B", lw=0.8))
    ax.set_xlabel("Selection Score: Step 3 Uni-Dock Best (kcal/mol)")
    ax.set_ylabel("Evaluation Score: Relaxed DSDPFlex Net (kcal/mol)")
    ax.set_title("A. Why Step 4 ROC-AUC = 1.000 Is Circular Selection Leakage")
    ax.legend(loc="lower right", fontsize=7.3, frameon=True, framealpha=0.92)

    # Panel B: H-bond Bug Audit (Legacy Buggy vs Strict Geometric D-H...A)
    ax = axes[0, 1]
    hb = summary["hbond_bug_audit"]["legacy_top50"]
    top_res = [r for r, _ in hb["top10_buggy_hb_res"][:8]]
    bug_map = dict(hb["top10_buggy_hb_res"])
    str_map = dict(hb["top10_strict_hb_res"])
    y = np.arange(len(top_res))
    h = 0.36
    b_vals = [bug_map.get(r, 0) for r in top_res]
    s_vals = [str_map.get(r, 0) for r in top_res]
    ax.barh(y - h / 2, b_vals, h, color="#E15759", label=f"Legacy Buggy (no H/angle): {hb['buggy_total_res_hits']} res-hits")
    ax.barh(y + h / 2, s_vals, h, color="#2CA02C", label=f"Strict D-H...A Geom: {hb['strict_total_res_hits']} res-hits")
    for yi, bv, sv in zip(y, b_vals, s_vals):
        ax.text(bv + 0.3, yi - h / 2, str(bv), va="center", fontsize=8, color="#B2182B", fontweight="bold")
        ax.text(sv + 0.3, yi + h / 2, str(sv), va="center", fontsize=8, color="#1B7837", fontweight="bold")
    fp_box = (
        f"Pair-level False Positive Rate: {hb['false_positive_pair_rate_pct']:.1f}% ({hb['false_positive_pairs']}/{hb['buggy_total_pairs']})\n"
        f"• Bad D-H..A angle / H..A > 2.5A: {hb['false_pair_reasons'].get('bad_DHA_angle_or_HA_dist', 0)}\n"
        f"• No polar HD donor: {hb['false_pair_reasons'].get('no_polar_H_donor', 0)}\n"
        f"• O...O dual-acceptor: {hb['false_pair_reasons'].get('O_O_dual_acceptor_no_H', 0)}\n"
        f"• Top-50 with 0 true H-bonds: {hb['mols_with_zero_strict_hb']}/50 (56%)"
    )
    ax.text(0.45, 0.56, fp_box, transform=ax.transAxes, va="top", fontsize=7.4,
            bbox=dict(boxstyle="round,pad=0.3", fc="#FFF5F0", ec="#E15759", lw=0.8))
    ax.set_yticks(y)
    ax.set_yticklabels(top_res, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 28)
    ax.set_xlabel("Hit Count across Legacy Box 1 Top-50")
    ax.set_title("B. H-Bond Bug Audit: 78.3% Res / 82.0% Pair False Positives")
    ax.legend(loc="lower right", fontsize=7.6, frameon=True, framealpha=0.92)

    # Panel C: Box 2 5 Probes across Relaxed ACE/NME 6 Conformations (Rigid vs W113 vs Net)
    ax = axes[1, 0]
    b2p = summary["box2_specificity_and_relaxed_audit"]["probes_legacy_vs_relaxed"]
    probe_short = [
        ("PROBE_DLC27_CID1363752", "DLC27 (+)"),
        ("PROBE_D1_CID308963", "D1 (+)"),
        ("PROBE_B9_CID4553981", "B9 (dimer ctrl)"),
        ("PROBE_BafilomycinA1_CID6436223", "BafA1 (macro)"),
        ("PROBE_ConcanamycinA_CID6438151", "CMA (macro)"),
    ]
    # Show key physical targets: 6CM9_ref, F02, F03, F09_preNVT (mean across these 4 non-flipped relaxed frames!)
    nf_rel = ["6CM9_ref", "frame_02", "frame_03", "frame_09_preNVT"]
    x = np.arange(len(probe_short))
    w = 0.25
    rig_m = [np.mean([b2p[p]["rel_w113"][f]["rig"] for f in nf_rel]) for p, _ in probe_short]
    w113_m = [np.mean([b2p[p]["rel_w113"][f]["flx"] for f in nf_rel]) for p, _ in probe_short]
    net_m = [np.mean([b2p[p]["rel_w113"][f]["net"] for f in nf_rel]) for p, _ in probe_short]
    # Clip CMA (+34) for readability and annotate exact value
    rig_plot = [min(v, 10.0) for v in rig_m]
    w113_plot = [min(v, 10.0) for v in w113_m]
    net_plot = [min(v, 10.0) for v in net_m]
    ax.bar(x - w, rig_plot, w, color="#4E79A7", label="Relaxed Rigid DSDP")
    ax.bar(x, w113_plot, w, color="#E15759", label="Relaxed W113 (Reported)")
    ax.bar(x + w, net_plot, w, color="#59A14F", label="Relaxed W113 (Net Penalized)")
    ax.axhline(0.0, color="black", lw=0.9)
    for i in range(len(probe_short)):
        if i < 4:
            ax.text(x[i], w113_plot[i] - 0.35, f"{w113_m[i]:.1f}", ha="center", va="top", fontsize=7.4, color="#7F0000", fontweight="bold")
            ax.text(x[i] + w, net_plot[i] + (0.25 if net_plot[i] > 0 else -0.35), f"{net_m[i]:.1f}", ha="center", va="bottom" if net_plot[i] > 0 else "top", fontsize=7.3, color="#1B7837")
        else:
            ax.text(x[i] - w, 9.5, f"+{rig_m[i]:.0f}", ha="center", va="top", fontsize=7.4, color="white", fontweight="bold")
            ax.text(x[i], w113_plot[i] + 0.25, f"+{w113_m[i]:.1f}", ha="center", fontsize=7.4, color="#7F0000")
            ax.text(x[i] + w, 9.5, f"+{net_m[i]:.1f}", ha="center", va="top", fontsize=7.2, color="white", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([s for _, s in probe_short], fontsize=8)
    ax.set_ylabel("Mean Score across 6CM9/F02/F03/F09_preNVT (kcal/mol)")
    ax.set_ylim(-10.2, 11.2)
    ax.set_title("C. Box 2 Relaxed ACE/NME: B9 & BafA1 Inflation Exposed")
    ax.legend(loc="upper left", fontsize=7.5, frameon=True, framealpha=0.92)

    # Panel D: Box 2 W113 Specificity Boundary — Protein Strain vs Reported Score (Relaxed F02 + F09_preNVT + 6CM9_ref)
    ax = axes[1, 1]
    b2_all = pd.read_csv(IN_DIR / "box2_specificity_and_relaxed_audit.csv")
    b2_rel = b2_all[(b2_all["receptor_set"] == "relaxed_acemne") & (b2_all["frame"].isin(["6CM9_ref", "frame_02", "frame_09_preNVT"]))]
    nonp = b2_rel[~b2_rel["mol_id"].str.startswith("PROBE_")]
    ax.scatter(nonp["reported_score"], nonp["dE_prot_flex"], s=16, alpha=0.35, color="#7F7F7F", label="124 Non-Probe Candidates (3 frames)")
    p_styles = [
        ("PROBE_DLC27_CID1363752", "DLC27 (+)", "#1B9E77", "o"),
        ("PROBE_D1_CID308963", "D1 (+)", "#386CB0", "s"),
        ("PROBE_B9_CID4553981", "B9 (dimer ctrl)", "#FF7F00", "^"),
        ("PROBE_BafilomycinA1_CID6436223", "BafA1 (macro)", "#E41A1C", "D"),
    ]
    for pid, lbl, col, mk in p_styles:
        ps = b2_rel[b2_rel["mol_id"] == pid]
        ax.scatter(ps["reported_score"], ps["dE_prot_flex"], s=75, color=col, marker=mk, edgecolor="black", lw=0.7, zorder=6, label=lbl)
    ax.axhline(2.0, color="#B2182B", lw=0.9, ls=":")
    ax.text(-9.8, 7.3, "BafA1 (-5.8..-7.9) pays +3.6..+6.3\nkcal/mol W113 clash strain!\nB9 overlaps DLC27/D1 in W113!", fontsize=7.6,
            color="#7F0000", fontweight="bold", bbox=dict(boxstyle="round,pad=0.25", fc="#FFF5F0", ec="#B2182B", lw=0.8))
    ax.set_xlabel("Box 2 W113 Reported Score (kcal/mol)")
    ax.set_ylabel("R:TRP113 Protein Strain $\\Delta E_{\\mathrm{prot}}$ (kcal/mol)")
    ax.set_xlim(-10.8, 2.5)
    ax.set_ylim(-0.5, 9.2)
    ax.set_title("D. Box 2 W113 Specificity Boundary & Strain Trade-Off")
    ax.legend(loc="lower right", fontsize=7.5, frameon=True, framealpha=0.92)

    fig.suptitle("Phase 3 Step 2.2 (Fig 3): ROC-AUC Circularity, H-Bond Bug Audit & Box 2 W113 Specificity Boundary", fontsize=12, fontweight="bold", y=0.985)
    out_p = OUT_DIR / "fig3_roc_hbond_bug_and_box2_specificity.png"
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_p}")


def main():
    global IN_DIR, OUT_DIR
    parser = argparse.ArgumentParser(description="Phase 3 Step 2.2 plot generator (guarded)")
    parser.add_argument("--in-dir", default="10177/phase3/step2_2", help="Input data directory")
    parser.add_argument("--out-dir", default=None, help="Required isolated output directory (protected default disabled)")
    parser.add_argument("--repo-root", default=None, help="Repository root override")
    args = parser.parse_args()

    repo_root = get_repo_root(args.repo_root)
    out_dir = require_out_path_or_exit(args.out_dir, "--out-dir", "phase3_step2_2_plot.py")
    enforce_safe_write_targets(
        [
            out_dir,
            out_dir / "fig1_dsdpflex_formula_and_prot_strain.png",
            out_dir / "fig2_pcb_bias_cap_fate_and_recalibration.png",
            out_dir / "fig3_roc_hbond_bug_and_box2_specificity.png",
        ],
        repo_root=repo_root,
    )
    if plt is None or np is None or pd is None:
        sys.exit("ERROR: matplotlib, numpy, pandas, scipy are required to execute phase3_step2_2_plot.py")
    IN_DIR = Path(args.in_dir)
    OUT_DIR = out_dir
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    summary = json.load(open(IN_DIR / "step2_2_audit_summary.json"))
    df_leg = pd.read_csv(IN_DIR / "dsdpflex_energy_decomp_box1_legacy.csv")
    df_rel = pd.read_csv(IN_DIR / "dsdpflex_energy_decomp_box1_relaxed.csv")
    comp = pd.read_csv(IN_DIR / "box1_legacy_vs_relaxed_comparison.csv").set_index("mol_id")
    df_hb1 = pd.read_csv(IN_DIR / "hbond_bug_audit_and_strict_3d_box1.csv")

    make_fig1(summary, df_leg, df_rel)
    make_fig2(summary, comp)
    make_fig3(summary, comp, df_hb1)
    print("ALL_FIGURES_DONE")


if __name__ == "__main__":
    main()
