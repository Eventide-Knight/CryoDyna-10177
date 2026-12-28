"""Phase 3 Step 1.1: Generate publication-quality 4-panel summary figures
for EMPIAR-10177 trimer asymmetry, Cryo-EM density fit, and K+P+R interface
physicochemical / interaction dynamics.

Outputs under 10177/phase3/step1_1/:
  - fig1_trimer_asymmetry_and_density.png
  - fig2_kpr_interface_physchem_and_interactions.png
"""

from __future__ import annotations

import argparse
import csv
import json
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

IN_DIR = Path("10177/phase3/step1_1")
OUT_DIR = None


def read_csv_rows(path: Path):
    with open(path, "r") as f:
        return list(csv.DictReader(f))


def plot_fig1():
    with open(IN_DIR / "asymmetry_and_density_summary.json", "r") as f:
        asym = json.load(f)
    ch_rows = read_csv_rows(IN_DIR / "trimer_protomer_comparison.csv")
    geom_rows = read_csv_rows(IN_DIR / "kpr_vs_6cm9_geometry.csv")
    fit_rows = read_csv_rows(IN_DIR / "kpr_10frame_density_fit.csv")

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10.5, "axes.labelsize": 9.5})
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.6), dpi=220)

    # Panel A: 27 chains scatter - EMD-7458 density vs cg130_pc2 MSD
    ax = axes[0, 0]
    colors = {"P1": "#1f77b4", "P2": "#d62728", "P3": "#2ca02c"}
    markers = {"P1": "o", "P2": "s", "P3": "^"}
    for pname in ["P1", "P2", "P3"]:
        sub = [r for r in ch_rows if r["protomer"] == pname]
        xs = [float(r["emd7458_heavy_mean"]) for r in sub]
        ys = [float(r["cg130_pc2_msd_A2"]) for r in sub]
        ax.scatter(xs, ys, c=colors[pname], marker=markers[pname], s=55, alpha=0.88,
                   edgecolors="black", linewidths=0.5, label=f"{pname} (9 chains)")
        for r in sub:
            if r["chain"] in ("R", "K", "P", "M", "L", "I", "a", "G", "Y", "V"):
                ax.annotate(
                    f"{r['chain']}({r['role']})",
                    (float(r["emd7458_heavy_mean"]), float(r["cg130_pc2_msd_A2"])),
                    xytext=(4, 3), textcoords="offset points", fontsize=7.5, color=colors[pname],
                )
    ax.axvline(0.011, color="#888888", ls="--", lw=1.0, alpha=0.7)
    ax.set_xlabel("Experimental EMD-7458 Mean Density at 6CM9 Heavy Atoms")
    ax.set_ylabel("CryoDyna CG130 PC2 Chain Mean MSD (Å²)")
    ax.set_title("(A) 27-Chain Density vs Mobility: P2 Is Globally Weak & Dynamic")
    ax.legend(frameon=True, fontsize=8.5, loc="upper right")
    ax.grid(alpha=0.25)

    # Panel B: Homologous 3-chain cores P1 (B/G/I) vs P2 (K/P/R) vs P3 (T/Y/a)
    ax = axes[0, 1]
    ps = asym["protomer_summary"]
    labels = ["P1 (B/G/I)", "P2 (K/P/R)", "P3 (T/Y/a)"]
    x = np.arange(3)
    w = 0.24
    emd_norm = [ps[p]["core_3chain_emd7458_mean"] / ps["P1"]["core_3chain_emd7458_mean"] for p in ["P1", "P2", "P3"]]
    rscc_core = [ps[p]["core_3chain_emd7458_local_rscc"] for p in ["P1", "P2", "P3"]]
    rscc_nef = [ps[p]["Nef_emd7458_local_rscc"] for p in ["P1", "P2", "P3"]]
    b1 = ax.bar(x - w, emd_norm, width=w, color="#4c72b0", label="EMD-7458 Core Density (rel. P1)")
    b2 = ax.bar(x, rscc_core, width=w, color="#55a868", label="EMD-7458 Core 3-Chain RSCC")
    b3 = ax.bar(x + w, rscc_nef, width=w, color="#dd8452", label="EMD-7458 Nef Local RSCC")
    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.36)
    ax.set_ylabel("Normalized Density / Local RSCC")
    ax.set_title("(B) Homologous Ternary Cores: P2 Density Is ~51% & Nef RSCC = 0.05")
    ax.legend(frameon=True, fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: 10-frame K+P+R vs Native 6CM9 RMSD & COM(P-R) distance (CG130 PC2 vs Atom PC1)
    ax = axes[1, 0]
    cg_g = [r for r in geom_rows if r["source"] == "cg130_pc2_allatom"]
    at_g = [r for r in geom_rows if r["source"] == "atom_pc1"]
    ref_g = [r for r in geom_rows if r["source"] == "6CM9_ref"][0]
    frames = np.arange(1, 11)
    cg_rmsd = [float(r["kpr_rmsd_vs_6cm9"]) for r in cg_g]
    at_rmsd = [float(r["kpr_rmsd_vs_6cm9"]) for r in at_g]
    cg_com = [float(r["com_PR_A"]) for r in cg_g]
    at_com = [float(r["com_PR_A"]) for r in at_g]

    ax.axvspan(4.6, 8.4, color="#ffcccc", alpha=0.35, label="CG F05–F08 Over-Compaction Zone")
    l1 = ax.plot(frames, cg_rmsd, "o-", color="#d62728", lw=2.0, label="CG130 PC2 vs 6CM9 RMSD (Å)")
    l2 = ax.plot(frames, at_rmsd, "s--", color="#1f77b4", lw=1.6, label="Atom PC1 vs 6CM9 RMSD (Å)")
    ax.set_xlabel("Trajectory Frame Index (1–10)")
    ax.set_ylabel("K+P+R Local Cα RMSD vs Native 6CM9 (Å)")
    ax.set_xticks(frames)
    ax.set_ylim(0, 10.5)
    ax.grid(alpha=0.25)

    ax2 = ax.twinx()
    l3 = ax2.plot(frames, cg_com, "^-", color="#8c564b", lw=1.8, alpha=0.9, label="CG130 COM(P–R) Dist (Å)")
    l4 = ax2.axhline(float(ref_g["com_PR_A"]), color="#8c564b", ls=":", lw=1.4, label=f"6CM9 Native COM(P–R) ({ref_g['com_PR_A']} Å)")
    ax2.set_ylabel("P–R Center-of-Mass Distance (Å)", color="#8c564b")
    ax2.tick_params(axis="y", labelcolor="#8c564b")
    ax2.set_ylim(24, 52)
    lines = l1 + l2 + l3 + [l4]
    labs = [l.get_label() for l in lines]
    ax.legend(lines, labs, fontsize=7.6, loc="upper left", frameon=True)
    ax.set_title("(C) CG130 PC2 vs Native 6CM9: F02–04 Near-Native, F05–08 Over-Compacted")

    # Panel D: Wrapping fraction (>1e-5) illusion vs True Local RSCC across 10 K+P+R all-atom frames
    ax = axes[1, 1]
    f10 = [r for r in fit_rows if r["frame"].startswith("frame_")]
    ref_fit = [r for r in fit_rows if r["frame"] == "6CM9_ref"][0]
    wrap_all = [100.0 * float(r["vol_matched_frac_gt_1e5"]) for r in f10]
    rscc_vol_all = [float(r["vol_matched_rscc_all"]) for r in f10]
    rscc_vol_if = [float(r["vol_matched_rscc_iface"]) for r in f10]
    rscc_emd_if = [float(r["emd_rscc_iface"]) for r in f10]

    l1 = ax.plot(frames, rscc_vol_all, "o-", color="#1f77b4", lw=2.0, label="Vol_PCA1 Local RSCC (K+P+R All)")
    l2 = ax.plot(frames, rscc_vol_if, "s-", color="#d62728", lw=2.0, label="Vol_PCA1 Local RSCC (Interface Only)")
    l3 = ax.plot(frames, rscc_emd_if, "d--", color="#2ca02c", lw=1.6, label="EMD-7458 Local RSCC (Interface Only)")
    ax.axhline(float(ref_fit["emd_rscc_iface"]), color="#2ca02c", ls=":", lw=1.2, label=f"6CM9 EMD Interface RSCC ({float(ref_fit['emd_rscc_iface']):.2f})")
    ax.axhline(0.0, color="black", lw=0.8, alpha=0.5)
    ax.set_xlabel("CG130 PC2 All-Atom Frame Index (1–10)")
    ax.set_ylabel("Local Real-Space Correlation (RSCC)")
    ax.set_xticks(frames)
    ax.set_ylim(-0.10, 0.36)
    ax.grid(alpha=0.25)

    ax2 = ax.twinx()
    l4 = ax2.plot(frames, wrap_all, "^:", color="#9467bd", lw=1.6, label="Vol >1e-5 Wrapping Rate (%)")
    ax2.set_ylabel("Density >1e-5 Wrapping Rate (%)", color="#9467bd")
    ax2.tick_params(axis="y", labelcolor="#9467bd")
    ax2.set_ylim(85, 102)
    lines = l1 + l2 + l3 + l4
    labs = [l.get_label() for l in lines]
    ax.legend(lines, labs, fontsize=7.5, loc="lower left", frameon=True)
    ax.set_title("(D) Map Fit Audit: High >1e-5 Wrapping Masks Low Interface RSCC")

    plt.suptitle("EMPIAR-10177 Phase 3 Step 1.1: Trimer Asymmetry, Density Evidence & CG130 Geometry Audit",
                 fontsize=12.5, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    plt.savefig(OUT_DIR / "fig1_trimer_asymmetry_and_density.png", dpi=220)
    plt.close()


def plot_fig2():
    rows = read_csv_rows(IN_DIR / "kpr_interface_per_frame.csv")
    ref = [r for r in rows if r["frame"] == "6CM9_P2_KPR"][0]
    f10 = [r for r in rows if r["frame"].startswith("frame_")]
    frames = np.arange(1, 11)

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10.5, "axes.labelsize": 9.5})
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.6), dpi=220)

    # Panel A: BSA evolution for P-R, K-R, K-P vs native 6CM9
    ax = axes[0, 0]
    ax.axvspan(4.6, 8.4, color="#ffcccc", alpha=0.35, label="F05–F08 Over-Compacted Zone")
    pr_bsa = [float(r["PR_bsa_A2"]) for r in f10]
    kr_bsa = [float(r["KR_bsa_A2"]) for r in f10]
    kp_bsa = [float(r["KP_bsa_A2"]) for r in f10]
    ax.plot(frames, pr_bsa, "o-", color="#d62728", lw=2.2, label="P–R (AP1-μ1 ↔ Nef) BSA")
    ax.plot(frames, kr_bsa, "s-", color="#ff7f0e", lw=2.0, label="K–R (Tetherin ↔ Nef) BSA")
    ax.plot(frames, kp_bsa, "^-", color="#1f77b4", lw=1.8, label="K–P (Tetherin ↔ AP1-μ1) BSA")
    ax.axhline(float(ref["PR_bsa_A2"]), color="#d62728", ls="--", lw=1.3, label=f"6CM9 P–R ({float(ref['PR_bsa_A2']):.0f} Å²)")
    ax.axhline(float(ref["KR_bsa_A2"]), color="#ff7f0e", ls="--", lw=1.3, label=f"6CM9 K–R ({float(ref['KR_bsa_A2']):.0f} Å²)")
    ax.axhline(float(ref["KP_bsa_A2"]), color="#1f77b4", ls="--", lw=1.3, label=f"6CM9 K–P ({float(ref['KP_bsa_A2']):.0f} Å²)")
    ax.set_xlabel("CG130 PC2 Frame Index (1–10)")
    ax.set_ylabel("Buried Surface Area, BSA (Å²)")
    ax.set_xticks(frames)
    ax.set_ylim(0, 3850)
    ax.set_title("(A) Interface Buried Surface Area (BSA): F05–07 Reach 2.65×/5.2× Native")
    ax.legend(fontsize=7.5, ncol=2, loc="upper left", frameon=True)
    ax.grid(alpha=0.25)

    # Panel B: Physicochemical character (Apolar % & Charged residue % at P-R and K-R)
    ax = axes[0, 1]
    pr_ap = [float(r["PR_apolar_pct"]) for r in f10]
    kr_ap = [float(r["KR_apolar_pct"]) for r in f10]
    pr_ch = [float(r["PR_charged_res_pct"]) for r in f10]
    pr_hy = [float(r["PR_hydrophobic_res_pct"]) for r in f10]
    ax.plot(frames, pr_ap, "o-", color="#2ca02c", lw=2.0, label="P–R Apolar Atom BSA (%)")
    ax.plot(frames, kr_ap, "s-", color="#8c564b", lw=1.8, label="K–R Apolar Atom BSA (%)")
    ax.plot(frames, pr_ch, "^--", color="#d62728", lw=1.8, label="P–R Charged Residue BSA (%)")
    ax.plot(frames, pr_hy, "d--", color="#1f77b4", lw=1.6, label="P–R Hydrophobic Residue BSA (%)")
    ax.axhline(float(ref["PR_apolar_pct"]), color="#2ca02c", ls=":", lw=1.3, label=f"6CM9 P–R Apolar ({float(ref['PR_apolar_pct']):.1f}%)")
    ax.axhline(float(ref["PR_charged_res_pct"]), color="#d62728", ls=":", lw=1.3, label=f"6CM9 P–R Charged Res ({float(ref['PR_charged_res_pct']):.1f}%)")
    ax.set_xlabel("CG130 PC2 Frame Index (1–10)")
    ax.set_ylabel("Interface Area Composition (%)")
    ax.set_xticks(frames)
    ax.set_ylim(10, 82)
    ax.set_title("(B) Amphipathic Interface Character: ~52–55% Apolar + ~35–41% Charged")
    ax.legend(fontsize=7.5, ncol=2, loc="upper right", frameon=True)
    ax.grid(alpha=0.25)

    # Panel C: Electrostatic complementarity (ESP_r) & Debye-Huckel energy
    ax = axes[1, 0]
    ax.axvspan(4.6, 8.4, color="#ffcccc", alpha=0.35)
    esp_pr = [float(r["PR_esp_comp_r"]) for r in f10]
    esp_tern = [float(r["R_vs_KP_esp_comp_r"]) for r in f10]
    dh_pr = [float(r["PR_dh_elec_kcal"]) for r in f10]

    l1 = ax.plot(frames, esp_pr, "o-", color="#1f77b4", lw=2.0, label="P–R ESP Complementarity r (neg = favorable)")
    l2 = ax.plot(frames, esp_tern, "s-", color="#9467bd", lw=1.8, label="R vs (K+P) ESP Complementarity r")
    l3 = ax.axhline(float(ref["PR_esp_comp_r"]), color="#1f77b4", ls="--", lw=1.3, label=f"6CM9 P–R ESP r ({float(ref['PR_esp_comp_r']):.2f})")
    ax.axhline(0.0, color="black", lw=0.9, alpha=0.6)
    ax.set_xlabel("CG130 PC2 Frame Index (1–10)")
    ax.set_ylabel("Surface ESP Complementarity Correlation (r)")
    ax.set_xticks(frames)
    ax.set_ylim(-0.66, 0.34)
    ax.grid(alpha=0.25)

    ax2 = ax.twinx()
    l4 = ax2.plot(frames, dh_pr, "^--", color="#d62728", lw=1.8, label="P–R Screened Coulomb E_DH (kcal/mol)")
    l5 = ax2.axhline(float(ref["PR_dh_elec_kcal"]), color="#d62728", ls=":", lw=1.2, label=f"6CM9 P–R E_DH ({float(ref['PR_dh_elec_kcal']):.2f})")
    ax2.set_ylabel("Debye-Hückel Electrostatic Energy (kcal/mol)", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")
    ax2.set_ylim(-3.6, -0.2)
    lines = l1 + l2 + [l3] + l4 + [l5]
    ax.legend(lines, [l.get_label() for l in lines], fontsize=7.2, loc="upper left", ncol=2, frameon=True)
    ax.set_title("(C) Electrostatics: Native Complementarity Collapses in F05–07 (r > 0)")

    # Panel D: Strict geometric H-bonds (stacked bars) & Salt Bridges (<=4.0 A)
    ax = axes[1, 1]
    hb_pr = np.array([int(r["HB_PR"]) for r in f10])
    hb_kr = np.array([int(r["HB_KR"]) for r in f10])
    hb_kp = np.array([int(r["HB_KP"]) for r in f10])
    sb_tot = np.array([int(r["SB4A_total"]) for r in f10])
    sb_pr = np.array([int(r["SB4A_PR"]) for r in f10])

    ax.bar(frames, hb_pr, width=0.55, color="#d62728", alpha=0.82, label="Strict H-Bonds: P–R")
    ax.bar(frames, hb_kr, width=0.55, bottom=hb_pr, color="#ff7f0e", alpha=0.82, label="Strict H-Bonds: K–R")
    ax.bar(frames, hb_kp, width=0.55, bottom=hb_pr + hb_kr, color="#1f77b4", alpha=0.82, label="Strict H-Bonds: K–P")
    ax.set_xlabel("CG130 PC2 Frame Index (1–10)")
    ax.set_ylabel("Strict Geometric Inter-Chain H-Bonds (count)")
    ax.set_xticks(frames)
    ax.set_ylim(0, 78)
    ax.grid(axis="y", alpha=0.25)

    ax2 = ax.twinx()
    l_sb1 = ax2.plot(frames, sb_tot, "ko-", lw=2.0, label="Total Salt Bridges ≤4.0 Å (K+P+R)")
    l_sb2 = ax2.plot(frames, sb_pr, "D--", color="#2ca02c", lw=1.6, label="P–R Salt Bridges ≤4.0 Å (6CM9 native = 2)")
    ax2.set_ylabel("Inter-Chain Salt Bridges ≤4.0 Å (count)")
    ax2.set_ylim(0, 9.5)
    h1, lab1 = ax.get_legend_handles_labels()
    h2, lab2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, lab1 + lab2, fontsize=7.5, loc="upper left", frameon=True)
    ax.set_title("(D) Strict Geometric H-Bond & Salt-Bridge Networks Across 10 Frames")

    plt.suptitle("EMPIAR-10177 Phase 3 Step 1.1: K+P+R Interface Physicochemistry, Electrostatics & Interactions",
                 fontsize=12.5, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    plt.savefig(OUT_DIR / "fig2_kpr_interface_physchem_and_interactions.png", dpi=220)
    plt.close()


def main():
    global IN_DIR, OUT_DIR
    parser = argparse.ArgumentParser(description="Phase 3 Step 1.1 plot generator (guarded)")
    parser.add_argument("--in-dir", default="10177/phase3/step1_1", help="Input data directory")
    parser.add_argument("--out-dir", default=None, help="Required isolated output directory (protected default disabled)")
    parser.add_argument("--repo-root", default=None, help="Repository root override")
    args = parser.parse_args()

    repo_root = get_repo_root(args.repo_root)
    out_dir = require_out_path_or_exit(args.out_dir, "--out-dir", "phase3_step1_1_plot.py")
    enforce_safe_write_targets(
        [
            out_dir,
            out_dir / "fig1_trimer_asymmetry_and_density.png",
            out_dir / "fig2_kpr_interface_physchem_and_interactions.png",
        ],
        repo_root=repo_root,
    )
    if plt is None or np is None:
        sys.exit("ERROR: matplotlib and numpy are required to execute phase3_step1_1_plot.py")
    IN_DIR = Path(args.in_dir)
    OUT_DIR = out_dir
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_fig1()
    plot_fig2()
    print("PLOTS_OK:", OUT_DIR / "fig1_trimer_asymmetry_and_density.png", OUT_DIR / "fig2_kpr_interface_physchem_and_interactions.png")


if __name__ == "__main__":
    main()
