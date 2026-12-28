#!/usr/bin/env python3
"""Phase 3 Step 1.3: Generate publication-quality 4-panel summary figures comparing
Before vs After explicit-solvent backbone-restrained local relaxation across
native 6CM9_ref, frame_01..10, and frame_09_preNVT.

Outputs under 10177/phase3/step1_3/:
  - fig1_relax_stereochem_and_backbone.png
  - fig2_relax_energy_and_pocket_sidechains.png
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
    import numpy as np
except ImportError:
    matplotlib = plt = np = None  # type: ignore[assignment]

sys.path.insert(0, str(Path(__file__).resolve().parent / "repro"))
from paths import enforce_safe_write_targets, get_repo_root, require_out_path_or_exit

IN_DIR = Path("10177/phase3/step1_3")
OUT_DIR = None


def read_csv(path: Path):
    with open(path) as f:
        return list(csv.DictReader(f))


def plot_fig1():
    geom = read_csv(IN_DIR / "relax_geometry_comparison.csv")
    ener = read_csv(IN_DIR / "relax_energy_comparison.csv")

    g_by = {r["frame"]: r for r in geom}
    e_by = {r["frame"]: r for r in ener}

    labels_all = ["6CM9_ref"] + [f"frame_{i:02d}" for i in range(1, 11)]
    xlabels = ["6CM9"] + [f"F{i:02d}" for i in range(1, 11)]
    x = np.arange(len(labels_all))

    plt.rcParams.update({"font.size": 8.8, "axes.titlesize": 10.2, "axes.labelsize": 9.2})
    fig, axes = plt.subplots(2, 2, figsize=(14.6, 10.2), dpi=220)

    # Panel A: Ramachandran Favored % & Rotamer Outlier % (Before -> After)
    ax = axes[0, 0]
    rama_b = [float(g_by[k]["rama_fav_before_pct"]) for k in labels_all]
    rama_a = [float(g_by[k]["rama_fav_after_pct"]) for k in labels_all]
    rot_b = [float(g_by[k]["rot_out_before_pct"]) for k in labels_all]
    rot_a = [float(g_by[k]["rot_out_after_pct"]) for k in labels_all]

    ax.axvspan(1.6, 4.4, color="#e8f5e9", alpha=0.65, label="Near-native semi-open (F02–F04)")
    ax.axvspan(4.6, 8.4, color="#ffebee", alpha=0.55, label="Over-compacted zone (F05–F08)")
    ax.plot(x, rama_b, "o--", color="#6baed6", lw=1.6, ms=5, label="Rama Fav % (Before)")
    ax.plot(x, rama_a, "o-", color="#08519c", lw=2.2, ms=6, label="Rama Fav % (After Relax)")
    ax.plot(x, rot_b, "s--", color="#fc9272", lw=1.6, ms=5, label="Rotamer Out % (Before)")
    ax.plot(x, rot_a, "s-", color="#a50f15", lw=2.2, ms=6, label="Rotamer Out % (After Relax)")
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels)
    ax.set_ylim(0, 102)
    ax.set_ylabel("Residue Percentage (%)")
    ax.set_title("(A) Stereochemical Recovery: Ramachandran Favored & Rotamer Outliers")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.2, loc="center right", ncol=2, frameon=True)

    # Panel B: Twisted Peptide Bonds & Eclipsed chi1 Sidechains (Before -> After)
    ax = axes[0, 1]
    tw_b = [int(g_by[k]["twisted_pep_before_n"]) for k in labels_all]
    tw_a = [int(g_by[k]["twisted_pep_after_n"]) for k in labels_all]
    ec_b = [int(g_by[k]["chi1_eclipsed_before_n"]) for k in labels_all]
    ec_a = [int(g_by[k]["chi1_eclipsed_after_n"]) for k in labels_all]

    w = 0.20
    ax.bar(x - 1.5 * w, tw_b, width=w, color="#9ecae1", edgecolor="#3182bd", label="Twisted |ω|<150° (Before)")
    ax.bar(x - 0.5 * w, tw_a, width=w, color="#08519c", label="Twisted |ω|<150° (After)")
    ax.bar(x + 0.5 * w, ec_b, width=w, color="#fcae91", edgecolor="#de2d26", label="Eclipsed χ1 (Before)")
    ax.bar(x + 1.5 * w, ec_a, width=w, color="#a50f15", label="Eclipsed χ1 (After)")
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels)
    ax.set_ylabel("Defect Count (per 559 residues)")
    ax.set_ylim(0, 175)
    ax.set_title("(B) Elimination of PRE-NVT Twisted Peptides & Eclipsed χ1 Barriers")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.5, loc="upper left", ncol=2, frameon=True)

    # Panel C: All-Atom MolProbity Clashscore & Inter-chain Clashes (Before -> After)
    ax = axes[1, 0]
    cs_b = [float(g_by[k]["clashscore_before"]) for k in labels_all]
    cs_a = [float(g_by[k]["clashscore_after"]) for k in labels_all]
    ic_b = [int(g_by[k]["interchain_clashes_before"]) for k in labels_all]
    ic_a = [int(g_by[k]["interchain_clashes_after"]) for k in labels_all]

    ax.axvspan(4.6, 8.4, color="#ffebee", alpha=0.55)
    w2 = 0.34
    b1 = ax.bar(x - w2 / 2, cs_b, width=w2, color="#fdae6b", edgecolor="#d94801", label="Clashscore (Before)")
    b2 = ax.bar(x + w2 / 2, cs_a, width=w2, color="#238b45", edgecolor="#00441b", label="Clashscore (After Relax)")
    for xi, val in zip(x + w2 / 2, cs_a):
        ax.text(xi, val + 1.5, f"{val:.1f}", ha="center", va="bottom", fontsize=6.8, color="#00441b", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75))
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels)
    ax.set_ylim(0, 94)
    ax.set_ylabel("All-Atom MolProbity Clashscore (/1,000 atoms)")
    ax.set_title("(C) All-Atom Clashscore & Inter-Chain Steric Clashes (Before vs After)")
    ax.grid(axis="y", alpha=0.25)

    ax2 = ax.twinx()
    l1 = ax2.plot(x, ic_b, "D--", color="#756bb1", lw=1.5, ms=5, label="Inter-chain Clashes (Before)")
    l2 = ax2.plot(x, ic_a, "D-", color="#3f007d", lw=2.0, ms=5.5, label="Inter-chain Clashes (After)")
    ax2.set_ylabel("Inter-Chain Clash Pairs (overlap ≥ 0.4 Å)", color="#3f007d")
    lines = [b1, b2] + l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], fontsize=7.5, loc="upper left", frameon=True)

    # Panel D: Backbone Fidelity (CA RMSD vs Input) & Backbone Squeeze Pressure (NPT PosRes Energy)
    ax = axes[1, 1]
    ca_core = [float(g_by[k]["ca_rmsd_vs_input_core_A"]) for k in labels_all]
    ca_all = [float(g_by[k]["ca_rmsd_vs_input_all_A"]) for k in labels_all]
    pos_npt = [float(e_by[k]["npt_avg_posres_kJ"]) for k in labels_all]

    ax.axvspan(1.6, 4.4, color="#e8f5e9", alpha=0.65)
    ax.axvspan(4.6, 8.4, color="#ffebee", alpha=0.55)
    p1 = ax.plot(x, ca_core, "o-", color="#1f77b4", lw=2.2, ms=6, label="Core Cα RMSD vs Input (Å)")
    p2 = ax.plot(x, ca_all, "s--", color="#6baed6", lw=1.6, ms=5, label="All-559 Cα RMSD vs Input (Å)")
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels)
    ax.set_ylabel("Cα RMSD vs CryoDyna Input (Å)", color="#1f77b4")
    ax.set_ylim(0, max(ca_all) * 1.45)
    ax.set_title("(D) CryoDyna Backbone Preservation & Squeeze Pressure (NPT PosRes)")
    ax.grid(alpha=0.25)

    ax2 = ax.twinx()
    p3 = ax2.bar(x, pos_npt, width=0.45, color="#fb6a4a", alpha=0.55, edgecolor="#cb181d", label="NPT Avg PosRes Energy (kJ/mol)")
    ax2.axhline(pos_npt[0], color="#cb181d", ls=":", lw=1.2, label=f"6CM9 Baseline ({pos_npt[0]:.0f} kJ/mol)")
    for xi, val in zip(x, pos_npt):
        ax2.text(xi, val + 60, f"{val/1000:.2f}k", ha="center", va="bottom", fontsize=6.7, color="#a50f15", fontweight="bold")
    ax2.set_ylabel("NPT Backbone Position-Restraint Energy (kJ/mol)", color="#cb181d")
    ax2.set_ylim(0, max(pos_npt) * 1.25)
    lines = p1 + p2 + [p3]
    ax.legend(lines, [l.get_label() for l in lines], fontsize=7.5, loc="upper left", frameon=True)

    fig.suptitle(
        "Phase 3 Step 1.3: Explicit-Solvent Backbone-Restrained Local Relax (CHARMM36 + TIP3P + 0.15 M NaCl, 6-Seg ACE/NME)",
        fontsize=11.6, fontweight="bold", y=0.992,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(OUT_DIR / "fig1_relax_stereochem_and_backbone.png", dpi=220)
    plt.close(fig)


def plot_fig2():
    ener = read_csv(IN_DIR / "relax_energy_comparison.csv")
    iface = read_csv(IN_DIR / "relax_interface_geometry_comparison.csv")
    pkt = read_csv(IN_DIR / "relax_pocket_sidechains_comparison.csv")

    e_by = {r["frame"]: r for r in ener}
    i_by = {r["frame"]: r for r in iface}

    labels_all = ["6CM9_ref"] + [f"frame_{i:02d}" for i in range(1, 11)]
    xlabels = ["6CM9"] + [f"F{i:02d}" for i in range(1, 11)]
    x = np.arange(len(labels_all))

    plt.rcParams.update({"font.size": 8.8, "axes.titlesize": 10.2, "axes.labelsize": 9.2})
    fig, axes = plt.subplots(2, 2, figsize=(14.6, 10.2), dpi=220)

    # Panel A: Total Potential Energy & Bonded Energy (Before S3 vs After Relax)
    ax = axes[0, 0]
    ep_b = [float(e_by[k]["Epot_before_s3_kJ"]) / 1000.0 for k in labels_all]
    ep_a = [float(e_by[k]["Epot_after_kJ"]) / 1000.0 for k in labels_all]
    bd_b = [float(e_by[k]["Bonded_before_s3_kJ"]) / 1000.0 for k in labels_all]
    bd_a = [float(e_by[k]["Bonded_after_kJ"]) / 1000.0 for k in labels_all]

    ax.axvspan(1.6, 4.4, color="#e8f5e9", alpha=0.65)
    ax.axvspan(4.6, 8.4, color="#ffebee", alpha=0.55)
    ax.plot(x, ep_b, "o--", color="#fc9272", lw=1.6, label="Total Epot Before (10³ kJ/mol)")
    ax.plot(x, ep_a, "o-", color="#a50f15", lw=2.2, label="Total Epot After Relax (10³ kJ/mol)")
    ax.plot(x, bd_b, "s--", color="#6baed6", lw=1.6, label="Bonded Strain Before (10³ kJ/mol)")
    ax.plot(x, bd_a, "s-", color="#08519c", lw=2.2, label="Bonded Strain After Relax (10³ kJ/mol)")
    ax.axhline(ep_a[0], color="#a50f15", ls=":", lw=1.1, alpha=0.6)
    ax.axhline(bd_a[0], color="#08519c", ls=":", lw=1.1, alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels)
    ax.set_ylabel("CHARMM36 Energy (×10³ kJ/mol)")
    ax.set_title("(A) Total Potential Energy & Bonded Strain Relief (Unified 6-Seg)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.4, loc="upper right", frameon=True)

    # Panel B: Screened Interface Energies E_P-R,RF & E_K-R,RF (Before vs After, symlog or dual view)
    ax = axes[0, 1]
    pr_b = [float(e_by[k]["PR_RF_before_s3_kcal"]) for k in labels_all]
    pr_a = [float(e_by[k]["PR_RF_after_kcal"]) for k in labels_all]
    kr_b = [float(e_by[k]["KR_RF_before_s3_kcal"]) for k in labels_all]
    kr_a = [float(e_by[k]["KR_RF_after_kcal"]) for k in labels_all]
    kp_a = [float(e_by[k]["KP_RF_after_kcal"]) for k in labels_all]

    ax.axvspan(1.6, 4.4, color="#e8f5e9", alpha=0.65)
    ax.axvspan(4.6, 8.4, color="#ffebee", alpha=0.55)
    ax.axhline(0.0, color="black", lw=1.0, ls="-")
    ax.plot(x, pr_b, "o--", color="#fcae91", lw=1.5, ms=5, label="E(P–R) Before (kcal/mol)")
    ax.plot(x, pr_a, "o-", color="#cb181d", lw=2.3, ms=6, label="E(P–R) After Relax (kcal/mol)")
    ax.plot(x, kr_b, "s--", color="#9ecae1", lw=1.5, ms=5, label="E(K–R) Before (kcal/mol)")
    ax.plot(x, kr_a, "s-", color="#08519c", lw=2.3, ms=6, label="E(K–R) After Relax (kcal/mol)")
    ax.plot(x, kp_a, "^-", color="#238b45", lw=1.8, ms=5.5, label="E(K–P) After Relax (kcal/mol)")
    ax.set_yscale("symlog", linthresh=150.0)
    ax.set_ylim(-600, 4200)
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels)
    ax.set_ylabel("Screened Interface Energy (kcal/mol, symlog)")
    ax.set_title("(B) Interface Energies (RF εr=4): Repulsion Clearance vs Residual Strain")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.2, loc="upper left", ncol=2, frameon=True)

    # Panel C: Box 2 R:PHE90 - R:TRP113 Min Heavy Dist (Before vs After) including F09_preNVT!
    ax = axes[1, 0]
    labels_b2 = ["6CM9_ref"] + [f"frame_{i:02d}" for i in range(1, 11)] + ["frame_09_preNVT"]
    xlabels_b2 = ["6CM9"] + [f"F{i:02d}" for i in range(1, 11)] + ["F09\npreNVT"]
    xb2 = np.arange(len(labels_b2))

    d_bef = [float(i_by[k]["Box2_F90_W113_min_before_A"]) for k in labels_b2]
    d_aft = [float(i_by[k]["Box2_F90_W113_min_after_A"]) for k in labels_b2]
    w113_map = {
        r["frame"]: (r["rot_before"].split("(")[0], r["rot_after"].split("(")[0], r["status_after"])
        for r in pkt if r["chain"] == "R" and int(r["resid"]) == 113
    }

    w = 0.34
    ax.bar(xb2 - w / 2, d_bef, width=w, color="#bdbdbd", edgecolor="#525252", label="F90–W113 Min Heavy Dist (Before)")
    ax.bar(xb2 + w / 2, d_aft, width=w, color="#41ab5d", edgecolor="#005a32", label="F90–W113 Min Heavy Dist (After Relax)")
    ax.axhline(d_aft[0], color="#005a32", ls=":", lw=1.2, label=f"6CM9 Relaxed ({d_aft[0]:.2f} Å)")
    for xi, k, da in zip(xb2, labels_b2, d_aft):
        rb, ra, st = w113_map[k]
        tag = f"{rb}→{ra}"
        col = "#cb181d" if ra != "t" else "#005a32"
        ax.text(xi, max(d_bef[xi], da) + 0.35, tag, ha="center", va="bottom", fontsize=6.8, color=col, fontweight="bold")
    ax.set_xticks(xb2)
    ax.set_xticklabels(xlabels_b2, fontsize=8.0)
    ax.set_ylim(0, max(max(d_bef), max(d_aft)) + 2.4)
    ax.set_ylabel("R:PHE90 – R:TRP113 Min Heavy Distance (Å)")
    ax.set_title("(C) Box 2 Gatekeeper R:TRP113: Persistence in F09 vs Uniform F09_preNVT")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.3, loc="upper left", frameon=True)

    # Panel D: Box 1 Flex5 Sidechain Local RMSD Heatmap (Before -> After) + Rotamer Cure Annotations
    ax = axes[1, 1]
    flex_order = [("K", 8, "K:TYR8"), ("R", 68, "R:PHE68"), ("R", 115, "R:TYR115"), ("P", 410, "P:ARG410"), ("P", 411, "P:TYR411"), ("R", 113, "R:TRP113 (B2)")]
    pkt_lookup = {(r["frame"], r["chain"], int(r["resid"])): r for r in pkt}
    mat = np.zeros((len(flex_order), len(labels_all)))
    for ri, (ch, rid, _) in enumerate(flex_order):
        for ci, fr in enumerate(labels_all):
            row = pkt_lookup[(fr, ch, rid)]
            mat[ri, ci] = float(row["sc_rmsd_local_A"]) if row["sc_rmsd_local_A"] else 0.0

    im = ax.imshow(mat, cmap="YlOrRd", aspect="auto", vmin=0.0, vmax=max(3.0, float(np.max(mat))))
    for ri, (ch, rid, _) in enumerate(flex_order):
        for ci, fr in enumerate(labels_all):
            row = pkt_lookup[(fr, ch, rid)]
            val = mat[ri, ci]
            sb = "O" if row["status_before"] == "outlier" else "✓"
            sa = "O" if row["status_after"] == "outlier" else "✓"
            mark = f"{val:.1f}\n{sb}→{sa}"
            txt_col = "white" if val > 2.1 else "black"
            ax.text(ci, ri, mark, ha="center", va="center", fontsize=6.6, color=txt_col, fontweight="bold" if sb == "O" else "normal")
    ax.set_xticks(np.arange(len(labels_all)))
    ax.set_xticklabels(xlabels)
    ax.set_yticks(np.arange(len(flex_order)))
    ax.set_yticklabels([f[2] for f in flex_order])
    ax.set_title("(D) Key Pocket Sidechain Local RMSD (Å) & Rotamer Status (O=Outlier, ✓=OK)")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Sidechain Local Heavy RMSD (Å)")

    fig.suptitle(
        "Phase 3 Step 1.3: CHARMM36 Energetics, Interface Repulsion Resolution & Pocket Sidechain Behavior",
        fontsize=11.6, fontweight="bold", y=0.992,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(OUT_DIR / "fig2_relax_energy_and_pocket_sidechains.png", dpi=220)
    plt.close(fig)


def main():
    global IN_DIR, OUT_DIR
    parser = argparse.ArgumentParser(description="Phase 3 Step 1.3 plot generator (guarded)")
    parser.add_argument("--in-dir", default="10177/phase3/step1_3", help="Input data directory")
    parser.add_argument("--out-dir", default=None, help="Required isolated output directory (protected default disabled)")
    parser.add_argument("--repo-root", default=None, help="Repository root override")
    args = parser.parse_args()

    repo_root = get_repo_root(args.repo_root)
    out_dir = require_out_path_or_exit(args.out_dir, "--out-dir", "phase3_step1_3_plot.py")
    enforce_safe_write_targets(
        [
            out_dir,
            out_dir / "fig1_relax_stereochem_and_backbone.png",
            out_dir / "fig2_relax_energy_and_pocket_sidechains.png",
        ],
        repo_root=repo_root,
    )
    if plt is None or np is None:
        sys.exit("ERROR: matplotlib and numpy are required to execute phase3_step1_3_plot.py")
    IN_DIR = Path(args.in_dir)
    OUT_DIR = out_dir
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_fig1()
    plot_fig2()
    print("Generated fig1_relax_stereochem_and_backbone.png and fig2_relax_energy_and_pocket_sidechains.png")


if __name__ == "__main__":
    main()
