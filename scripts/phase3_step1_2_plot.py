#!/usr/bin/env python3
"""Phase 3 Step 1.2: Generate publication-quality 4-panel summary figures for
CG2AT2 stereochemical/topology forensics and CHARMM36 energy & interface decomposition.

Outputs under 10177/phase3/step1_2/:
  - fig1_geometry_and_backmap_defects.png
  - fig2_charmm36_energy_and_interfaces.png
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import numpy as np
except ImportError:
    matplotlib = plt = mpatches = np = None  # type: ignore[assignment]

sys.path.insert(0, str(Path(__file__).resolve().parent / "repro"))
from paths import enforce_safe_write_targets, get_repo_root, require_out_path_or_exit

IN_DIR = Path("10177/phase3/step1_2")
OUT_DIR = None


def read_csv(path: Path):
    with open(path, "r") as f:
        return list(csv.DictReader(f))


def plot_fig1():
    geom = read_csv(IN_DIR / "geometry_per_frame.csv")
    pnvt = read_csv(IN_DIR / "geometry_post_nvt_comparison.csv")
    defects = read_csv(IN_DIR / "topology_defects_and_termini.csv")
    pkt = read_csv(IN_DIR / "pocket_sidechains_audit.csv")

    ref = geom[0]
    f_cur = geom[1:]
    frames = np.arange(1, 11)
    flabels = [f"F{i:02d}" for i in frames]

    plt.rcParams.update({"font.size": 8.8, "axes.titlesize": 10.2, "axes.labelsize": 9.2})
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 10.0), dpi=220)

    # Panel A: Ramachandran Favored %, Rotamer Outlier %, Twisted Peptides (allatom_clean vs Post-NVT vs 6CM9)
    ax = axes[0, 0]
    rama_cur = [float(r["rama_favored_pct"]) for r in f_cur]
    rama_pn = [float(r["rama_favored_pct"]) for r in pnvt]
    rot_cur = [float(r["rotamer_outlier_pct"]) for r in f_cur]
    rot_pn = [float(r["rotamer_outlier_pct"]) for r in pnvt]
    tw_cur = [int(r["twisted_pep_n"]) for r in f_cur]
    tw_pn = [int(r["twisted_pep_n"]) for r in pnvt]

    ax.axvspan(8.6, 9.4, color="#fff2cc", alpha=0.75, label="F09: Only Frame Using Post-NVT!")
    l1 = ax.plot(frames, rama_cur, "o-", color="#1f77b4", lw=2.0, label="Rama Favored % (allatom_clean)")
    l2 = ax.plot(frames, rama_pn, "o--", color="#6baed6", lw=1.6, label="Rama Favored % (CG2AT2 Post-NVT)")
    l3 = ax.axhline(float(ref["rama_favored_pct"]), color="#1f77b4", ls=":", lw=1.4, label=f"6CM9 Rama Fav ({ref['rama_favored_pct']}%)")
    l4 = ax.plot(frames, rot_cur, "s-", color="#d62728", lw=2.0, label="Rotamer Outlier % (allatom_clean)")
    l5 = ax.plot(frames, rot_pn, "s--", color="#ff9896", lw=1.6, label="Rotamer Outlier % (CG2AT2 Post-NVT)")
    l6 = ax.axhline(float(ref["rotamer_outlier_pct"]), color="#d62728", ls=":", lw=1.4, label=f"6CM9 Rot Out ({ref['rotamer_outlier_pct']}%)")
    ax.set_xticks(frames)
    ax.set_xticklabels(flabels)
    ax.set_ylim(0, 102)
    ax.set_ylabel("Percentage of Residues (%)")
    ax.set_xlabel("CG130 PC2 Frame (F01–F08, F10 = PRE-NVT Bug; F09 = Post-NVT)")
    ax.set_title("(A) Stereochemistry Collapse & Exposure of the PRE-NVT Pipeline Bug")
    ax.grid(alpha=0.25)

    ax2 = ax.twinx()
    l7 = ax2.bar(frames - 0.15, tw_cur, width=0.28, color="#7f7f7f", alpha=0.35, label="Twisted Peptides |ω|<150° (clean)")
    l8 = ax2.bar(frames + 0.15, tw_pn, width=0.28, color="#2ca02c", alpha=0.35, label="Twisted Peptides |ω|<150° (Post-NVT)")
    ax2.set_ylabel("Twisted Peptide Bonds Count", color="#555555")
    ax2.set_ylim(0, 145)
    lines = l1 + l2 + [l3] + l4 + l5 + [l6, l7, l8]
    ax.legend(lines, [l.get_label() for l in lines], fontsize=6.8, loc="upper left", ncol=2, frameon=True)

    # Panel B: MolProbity All-Atom Clashscore & Inter-chain Clashes
    ax = axes[0, 1]
    cs_cur = [float(r["clashscore_per_1000_atoms"]) for r in f_cur]
    cs_pn = [float(r["clashscore_per_1000_atoms"]) for r in pnvt]
    ic_cur = [int(r["molprobity_clashes_interchain"]) for r in f_cur]

    ax.axvspan(4.55, 8.45, color="#ffdddd", alpha=0.45, label="F05–F08 Over-Compaction Zone")
    w = 0.34
    b1 = ax.bar(frames - w / 2, cs_cur, width=w, color="#d62728", alpha=0.88, label="All-Atom Clashscore (allatom_clean)")
    b2 = ax.bar(frames + w / 2, cs_pn, width=w, color="#ff9896", edgecolor="#aa3333", lw=0.7, label="All-Atom Clashscore (CG2AT2 Post-NVT)")
    ax.axhline(10.0, color="#2ca02c", ls="--", lw=1.2, label="Good Quality Reference (Clashscore < 10)")
    for i, val in enumerate(cs_cur):
        ax.text(frames[i] - w / 2, val + 1.5, f"{val:.0f}", ha="center", va="bottom", fontsize=7.2, color="#900000", fontweight="bold")
    ax.set_xticks(frames)
    ax.set_xticklabels(flabels)
    ax.set_ylim(0, 102)
    ax.set_ylabel("MolProbity-style Clashscore (clashes ≥0.4 Å / 1000 atoms)")
    ax.set_xlabel("Frame (6CM9 Native Clashscore = 0.0)")
    ax.set_title("(B) All-Atom Steric Clashes Expose Severe F05–F08 Over-Compaction")
    ax.grid(axis="y", alpha=0.25)

    ax2 = ax.twinx()
    l_ic = ax2.plot(frames, ic_cur, "D-", color="#1f77b4", lw=1.9, markersize=5.5, label="Inter-chain Clashes ≥0.4 Å (clean)")
    ax2.set_ylabel("Inter-chain Steric Clash Count", color="#1f77b4")
    ax2.tick_params(axis="y", labelcolor="#1f77b4")
    ax2.set_ylim(0, 500)
    h1, lb1 = ax.get_legend_handles_labels()
    h2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, lb1 + lb2, fontsize=7.2, loc="upper left", frameon=True)

    # Panel C: Forensic Topology Defects & Artificial Charged Termini Proximity Heatmap
    ax = axes[1, 0]
    defect_rows = [
        "Fake bond R:148--R:180\n(31-res gap, ~23 Å Box2)",
        "Fake bond R:26--R:64\n(37-res gap, 0.7 Å Box1!)",
        "SNAPPED R:67//R:68\n(INSIDE Box1 & Box2!!)",
        "R:GLU64 NH3+ (q=+1)\n(0.0 Å Box1 anchor!)",
        "K:THR4 NH3+ (q=+1)\n(3.4–6.0 Å Box1)",
        "R:SER6 NH3+ (q=+1)\n(INSIDE Box2, 5.7–6.4 Å)",
        "PRE-NVT Bug Used\n(checked_ringed_lipid)",
    ]
    mat = np.zeros((len(defect_rows), 10), dtype=int)
    # 0 = absent/clean, 1 = present outside box, 2 = severe / inside Box1 or Box2
    for idx, fnum in enumerate(frames):
        fl = f"frame_{fnum:02d}"
        fdef = [d for d in defects if d["frame"] == fl]
        # Row 0: R:148--R:180
        if any(d["defect_class"] == "fake_peptide_bond" and "148--R:VAL180" in d["location"] for d in fdef):
            mat[0, idx] = 1
        # Row 1: R:26--R:64
        for d in fdef:
            if d["defect_class"] == "fake_peptide_bond" and "26--R:GLU64" in d["location"]:
                mat[1, idx] = 2
        # Row 2: SNAPPED R:67//R:68
        if any(d["defect_class"] == "snapped_real_peptide_bond" for d in fdef):
            mat[2, idx] = 2
        # Row 3: R:GLU64 NH3+
        for d in fdef:
            if "R:GLU64(N-term" in d["location"]:
                mat[3, idx] = 2
        # Row 4: K:THR4 NH3+
        for d in fdef:
            if "K:THR4(N-term" in d["location"]:
                mat[4, idx] = 2 if d["in_box1"] == "True" else 1
        # Row 5: R:SER6 NH3+
        for d in fdef:
            if "R:SER6(N-term" in d["location"]:
                mat[5, idx] = 2 if d["in_box2"] == "True" else 1
        # Row 6: PRE-NVT bug
        mat[6, idx] = 0 if fnum == 9 else 2

    cmap = matplotlib.colors.ListedColormap(["#e8f5e9", "#ffe082", "#e57373"])
    ax.imshow(mat, cmap=cmap, vmin=0, vmax=2, aspect="auto")
    cell_labels = {0: "OK", 1: "YES", 2: "CRIT"}
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            v = mat[r, c]
            txt = cell_labels[v]
            if r == 2 and v == 2:
                txt = "SNAP!"
            elif r == 1 and v == 2:
                txt = "WELD!"
            elif r == 6 and v == 0:
                txt = "NVT"
            elif r == 6 and v == 2:
                txt = "PRE!"
            ax.text(c, r, txt, ha="center", va="center", fontsize=7.6,
                    fontweight="bold" if v == 2 else "normal",
                    color="#7f0000" if v == 2 else ("#5d4037" if v == 1 else "#1b5e20"))
    ax.set_xticks(np.arange(10))
    ax.set_xticklabels(flabels)
    ax.set_yticks(np.arange(len(defect_rows)))
    ax.set_yticklabels(defect_rows, fontsize=7.8)
    ax.set_xlabel("Frame (Heavy Atoms: F01–05=4565, F06=4566, F07–10=4564)")
    ax.set_title("(C) CG2AT2 Topology Defects, Snapped Bonds & Pocket-Adjacent Termini")
    for x in np.arange(-0.5, 10, 1):
        ax.axvline(x, color="white", lw=1.2)
    for y in np.arange(-0.5, len(defect_rows), 1):
        ax.axhline(y, color="white", lw=1.2)

    # Panel D: Key Pocket Sidechain Rotamer Status Across 6CM9 & F01-F10
    ax = axes[1, 1]
    key_res = [
        ("K", 8, "K:TYR8 (Box1 flex5)"),
        ("R", 68, "R:PHE68 (Box1 #1 hotspot)"),
        ("R", 115, "R:TYR115 (Box1 flex5)"),
        ("P", 410, "P:ARG410 (Box1 flex5)"),
        ("P", 411, "P:TYR411 (Box1 flex5)"),
        ("R", 113, "R:TRP113 (Box2 gate)"),
    ]
    cols_d = ["6CM9_ref"] + [f"frame_{i:02d}" for i in range(1, 11)]
    col_lbls = ["6CM9"] + flabels
    rmat = np.zeros((len(key_res), len(cols_d)), dtype=int)
    rtext = [["" for _ in cols_d] for _ in key_res]
    pkt_idx = {(r["frame"], r["chain"], int(r["resid"])): r for r in pkt}
    for ri, (ch, rid, _) in enumerate(key_res):
        for ci, fl in enumerate(cols_d):
            rec = pkt_idx[(fl, ch, rid)]
            st = rec["rotamer_status"]
            rot_short = rec["rotamer_label"].split("(")[0]
            changed = (rec["rotamer_changed_vs_6cm9"] == "True")
            if fl in ("frame_05", "frame_06") and (ch, rid) == ("R", 68):
                rmat[ri, ci] = 3  # snapped + outlier
                rtext[ri][ci] = f"SNAP\n{rot_short}"
            elif st == "outlier":
                rmat[ri, ci] = 2  # rotamer outlier
                rtext[ri][ci] = f"OUT\n{rot_short}"
            elif changed:
                rmat[ri, ci] = 1  # valid rotamer flip
                rtext[ri][ci] = f"FLIP\n{rot_short}"
            else:
                rmat[ri, ci] = 0
                rtext[ri][ci] = f"OK\n{rot_short}"

    cmap_d = matplotlib.colors.ListedColormap(["#e8f5e9", "#bbdefb", "#ffcc80", "#e57373"])
    ax.imshow(rmat, cmap=cmap_d, vmin=0, vmax=3, aspect="auto")
    for r in range(rmat.shape[0]):
        for c in range(rmat.shape[1]):
            v = rmat[r, c]
            ax.text(c, r, rtext[r][c], ha="center", va="center", fontsize=6.7,
                    fontweight="bold" if v >= 2 else "normal",
                    color="#7f0000" if v == 3 else ("#bf360c" if v == 2 else ("#0d47a1" if v == 1 else "#1b5e20")))
    ax.set_xticks(np.arange(len(cols_d)))
    ax.set_xticklabels(col_lbls, fontsize=8.0)
    ax.set_yticks(np.arange(len(key_res)))
    ax.set_yticklabels([k[2] for k in key_res], fontsize=8.0)
    ax.set_xlabel("Structure (allatom_clean: F09 is Post-NVT; others PRE-NVT)")
    ax.set_title("(D) Key Docking Pocket Sidechains: Rotamer Outliers & F09 W113 Artifact")
    for x in np.arange(-0.5, len(cols_d), 1):
        ax.axvline(x, color="white", lw=1.2)
    for y in np.arange(-0.5, len(key_res), 1):
        ax.axhline(y, color="white", lw=1.2)
    patches = [
        mpatches.Patch(color="#e8f5e9", label="Favored (native well)"),
        mpatches.Patch(color="#bbdefb", label="Favored (rotamer flip)"),
        mpatches.Patch(color="#ffcc80", label="Rotamer outlier"),
        mpatches.Patch(color="#e57373", label="Snapped bond + outlier"),
    ]
    ax.legend(handles=patches, fontsize=6.8, loc="lower center", bbox_to_anchor=(0.5, -0.25), ncol=4, frameon=True)

    fig.suptitle("EMPIAR-10177 Phase 3 Step 1.2: CG2AT2 Backmapping Geometry & Topology Forensics", fontsize=12.5, fontweight="bold", y=0.985)
    plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    fig.savefig(OUT_DIR / "fig1_geometry_and_backmap_defects.png", dpi=220)
    plt.close(fig)


def plot_fig2():
    s1 = read_csv(IN_DIR / "energy_suite1_cg2at_asis.csv")
    s2 = read_csv(IN_DIR / "energy_suite2_cg2at_post_nvt.csv")
    s3 = read_csv(IN_DIR / "energy_suite3_clean6_charged.csv")
    delta = read_csv(IN_DIR / "energy_termini_bias_delta.csv")

    s3_map = {r["frame"]: r for r in s3}
    ref3 = s3_map["6CM9_ref"]
    f_cur3 = [s3_map[f"frame_{i:02d}"] for i in range(1, 11)]
    f_pn3 = [s3_map[f"frame_{i:02d}_postNVT"] for i in range(1, 11)]

    frames = np.arange(1, 11)
    flabels = [f"F{i:02d}" for i in frames]
    x_all = np.arange(11)
    lbl_all = ["6CM9"] + flabels

    plt.rcParams.update({"font.size": 8.8, "axes.titlesize": 10.2, "axes.labelsize": 9.2})
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 10.0), dpi=220)

    # Panel A: Unified 6-Segment CHARMM36 Potential Energy & Bonded Strain vs 6CM9
    ax = axes[0, 0]
    epot_cur = [float(ref3["Potential_kJ"]) / 1000.0] + [float(r["Potential_kJ"]) / 1000.0 for r in f_cur3]
    epot_pn = [float(ref3["Potential_kJ"]) / 1000.0] + [float(r["Potential_kJ"]) / 1000.0 for r in f_pn3]
    bond_cur = [float(ref3["Bonded_total_kJ"]) / 1000.0] + [float(r["Bonded_total_kJ"]) / 1000.0 for r in f_cur3]
    bond_pn = [float(ref3["Bonded_total_kJ"]) / 1000.0] + [float(r["Bonded_total_kJ"]) / 1000.0 for r in f_pn3]

    ax.axvspan(4.55, 8.45, color="#ffdddd", alpha=0.42, label="F05–F08 Over-Compaction / Snapped Bond")
    ax.axhline(0, color="#666666", lw=0.9, ls="--")
    ax.plot(x_all, epot_cur, "o-", color="#d62728", lw=2.1, label="Total Potential E_pot (allatom_clean)")
    ax.plot(x_all, epot_pn, "s--", color="#ff7f0e", lw=1.8, label="Total Potential E_pot (Post-NVT)")
    ax.plot(x_all, bond_cur, "^-", color="#1f77b4", lw=1.9, label="Bonded Strain Sum (allatom_clean)")
    ax.plot(x_all, bond_pn, "v--", color="#6baed6", lw=1.6, label="Bonded Strain Sum (Post-NVT)")
    ax.annotate("R:67//68 snapped\n(Bond +34k kJ/mol)", xy=(5.4, 93.0), xytext=(0.4, 96),
                arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.2), fontsize=7.6, color="#0d47a1", fontweight="bold")
    ax.annotate("E_pot = +41.9k\n(vs 6CM9 -9.7k)", xy=(6.0, 41.9), xytext=(0.6, 18),
                arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.2), fontsize=7.6, color="#900000", fontweight="bold")
    ax.set_xticks(x_all)
    ax.set_xticklabels(lbl_all)
    ax.set_ylim(-32, 128)
    ax.set_ylabel("CHARMM36 Energy (×10³ kJ/mol, 9,111 atoms)")
    ax.set_xlabel("Structure (Unified True 6-Segment Topology, Heavy Atoms Frozen)")
    ax.set_title("(A) Unified CHARMM36 Potential & Bonded Strain vs Native 6CM9")
    ax.legend(fontsize=7.0, loc="upper right", frameon=True)
    ax.grid(alpha=0.25)

    # Panel B: P-R Interface Interaction Energy (Screened RF Total kcal/mol & LJ-SR kcal/mol)
    ax = axes[0, 1]
    pr_rf_cur = [float(ref3["PR_Tot_RF_kcal"])] + [float(r["PR_Tot_RF_kcal"]) for r in f_cur3]
    pr_rf_pn = [float(ref3["PR_Tot_RF_kcal"])] + [float(r["PR_Tot_RF_kcal"]) for r in f_pn3]
    pr_lj_cur = [float(ref3["PR_LJ_kJ"]) / 4.184] + [float(r["PR_LJ_kJ"]) / 4.184 for r in f_cur3]

    # Symlog y-axis to cleanly display both -175 kcal/mol attractive AND +1332 kcal/mol repulsive explosion!
    ax.axvspan(4.55, 8.45, color="#ffdddd", alpha=0.42)
    ax.axvspan(1.6, 4.4, color="#e8f5e9", alpha=0.55, label="Near-Native Zone (F02–F04)")
    ax.axhline(0, color="black", lw=1.0)
    ax.axhline(float(ref3["PR_Tot_RF_kcal"]), color="#2ca02c", ls=":", lw=1.4, label=f"6CM9 E_P-R,RF ({float(ref3['PR_Tot_RF_kcal']):.1f} kcal/mol)")
    ax.plot(x_all, pr_rf_cur, "o-", color="#d62728", lw=2.1, label="E_P-R Total RF (allatom_clean)")
    ax.plot(x_all, pr_rf_pn, "s--", color="#ff7f0e", lw=1.7, label="E_P-R Total RF (Post-NVT)")
    ax.plot(x_all, pr_lj_cur, "^:", color="#8c564b", lw=1.6, label="E_P-R LJ-SR vdW (allatom_clean)")
    ax.set_yscale("symlog", linthresh=100.0)
    ax.set_xticks(x_all)
    ax.set_xticklabels(lbl_all)
    ax.set_ylim(-400, 2500)
    ax.set_ylabel("P–R Interface Energy (kcal/mol, symlog)")
    ax.set_xlabel("Structure (Negative = Attractive, Positive = Steric Repulsion)")
    ax.set_title("(B) AP-1 μ1–Nef (P–R) Interface Energy: Native Attraction vs F05–08 Wall")
    ax.legend(fontsize=7.2, loc="upper left", frameon=True)
    ax.grid(alpha=0.25)

    # Panel C: K-R & K-P Interface Interaction Energy (Screened RF Total kcal/mol)
    ax = axes[1, 0]
    kr_rf_cur = [float(ref3["KR_Tot_RF_kcal"])] + [float(r["KR_Tot_RF_kcal"]) for r in f_cur3]
    kr_rf_pn = [float(ref3["KR_Tot_RF_kcal"])] + [float(r["KR_Tot_RF_kcal"]) for r in f_pn3]
    kp_rf_cur = [float(ref3["KP_Tot_RF_kcal"])] + [float(r["KP_Tot_RF_kcal"]) for r in f_cur3]

    ax.axvspan(4.55, 9.45, color="#ffdddd", alpha=0.35, label="K–R Clash Zone (F05–F09)")
    ax.axhline(0, color="black", lw=1.0)
    ax.plot(x_all, kr_rf_cur, "o-", color="#9467bd", lw=2.1, label="E_K-R Total RF (allatom_clean)")
    ax.plot(x_all, kr_rf_pn, "s--", color="#c5b0d5", lw=1.7, label="E_K-R Total RF (Post-NVT)")
    ax.plot(x_all, kp_rf_cur, "D-", color="#1f77b4", lw=1.9, label="E_K-P Total RF (allatom_clean)")
    ax.annotate("F07 K–R clash\n+1,241 kcal/mol", xy=(7, 1241), xytext=(4.2, 1100),
                arrowprops=dict(arrowstyle="->", color="#9467bd", lw=1.1), fontsize=7.5, color="#4a148c", fontweight="bold")
    ax.annotate("F09 K–R clash\n+456 kcal/mol", xy=(9, 456), xytext=(7.8, 1150),
                arrowprops=dict(arrowstyle="->", color="#9467bd", lw=1.1), fontsize=7.4, color="#4a148c", fontweight="bold")
    ax.annotate("F10 K–P torn\n(-81 → -19)", xy=(10, -19.0), xytext=(7.8, -170),
                arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.1), fontsize=7.5, color="#0d47a1")
    ax.set_yscale("symlog", linthresh=80.0)
    ax.set_xticks(x_all)
    ax.set_xticklabels(lbl_all)
    ax.set_ylim(-260, 2200)
    ax.set_ylabel("K–R & K–P Interface Energy (kcal/mol, symlog)")
    ax.set_xlabel("Structure")
    ax.set_title("(C) Tetherin Interfaces: K–R Clash in F05–F09 & K–P Tearing in F10")
    ax.legend(fontsize=7.3, loc="upper left", frameon=True)
    ax.grid(alpha=0.25)

    # Panel D: Artificial Uncapped Termini Electrostatic Bias (Charged - ACE/NME, Screened RF kcal/mol)
    ax = axes[1, 1]
    dpr = [float(r["dPR_Coul_RF_kJ"]) / 4.184 for r in delta]
    dkr = [float(r["dKR_Coul_RF_kJ"]) / 4.184 for r in delta]
    dkp = [float(r["dKP_Coul_RF_kJ"]) / 4.184 for r in delta]
    w = 0.26
    ax.axhline(0, color="black", lw=1.0)
    ax.bar(x_all - w, dpr, width=w, color="#d62728", alpha=0.88, label="ΔE_Coul,RF (P–R): Charged − ACE/NME")
    ax.bar(x_all, dkr, width=w, color="#9467bd", alpha=0.88, label="ΔE_Coul,RF (K–R): Charged − ACE/NME")
    ax.bar(x_all + w, dkp, width=w, color="#1f77b4", alpha=0.88, label="ΔE_Coul,RF (K–P): Charged − ACE/NME")
    ax.annotate("6CM9 R:64 NH3+ vs P(+)\n+9.8 kcal/mol repulsion", xy=(0 - w, 9.76), xytext=(0.4, 11.5),
                arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.0), fontsize=7.2, color="#900000")
    ax.annotate("F06 P–R bias\n-28.8 kcal/mol", xy=(6 - w, -28.78), xytext=(3.1, -27.5),
                arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.0), fontsize=7.2, color="#900000")
    ax.annotate("F01/F09 K–R bias\n-18.3 / -16.7", xy=(1, -18.34), xytext=(1.5, -22.5),
                arrowprops=dict(arrowstyle="->", color="#9467bd", lw=1.0), fontsize=7.2, color="#4a148c")
    ax.set_xticks(x_all)
    ax.set_xticklabels(lbl_all)
    ax.set_ylim(-33, 18)
    ax.set_ylabel("Screened Electrostatic Bias ΔE_Coul,RF (kcal/mol)")
    ax.set_xlabel("Structure (Vacuum ΔE is ~4–5× Larger: up to -128 kcal/mol)")
    ax.set_title("(D) Artificial Charged Termini (NH3+/COO-) Distort Interface Electrostatics")
    ax.legend(fontsize=7.3, loc="lower right", frameon=True)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("EMPIAR-10177 Phase 3 Step 1.2: CHARMM36 Energy Decomposition, Interface Energies & Termini Bias", fontsize=12.2, fontweight="bold", y=0.985)
    plt.tight_layout(rect=[0, 0.01, 1, 0.96])
    fig.savefig(OUT_DIR / "fig2_charmm36_energy_and_interfaces.png", dpi=220)
    plt.close(fig)
    print("Saved fig1 and fig2 under", OUT_DIR)


def main():
    global IN_DIR, OUT_DIR
    parser = argparse.ArgumentParser(description="Phase 3 Step 1.2 plot generator (guarded)")
    parser.add_argument("--in-dir", default="10177/phase3/step1_2", help="Input data directory")
    parser.add_argument("--out-dir", default=None, help="Required isolated output directory (protected default disabled)")
    parser.add_argument("--repo-root", default=None, help="Repository root override")
    args = parser.parse_args()

    repo_root = get_repo_root(args.repo_root)
    out_dir = require_out_path_or_exit(args.out_dir, "--out-dir", "phase3_step1_2_plot.py")
    enforce_safe_write_targets(
        [
            out_dir,
            out_dir / "fig1_geometry_and_backmap_defects.png",
            out_dir / "fig2_charmm36_energy_and_interfaces.png",
        ],
        repo_root=repo_root,
    )
    if plt is None or np is None:
        sys.exit("ERROR: matplotlib and numpy are required to execute phase3_step1_2_plot.py")
    IN_DIR = Path(args.in_dir)
    OUT_DIR = out_dir
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_fig1()
    plot_fig2()


if __name__ == "__main__":
    main()
