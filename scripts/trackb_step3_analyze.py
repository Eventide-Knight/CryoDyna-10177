#!/usr/bin/env python3
"""
Step 3E: Comprehensive Quantitative Validation, Visualization & Step 4 Handoff Export
for Track B Step 3 (Route 1A Conformer Generation + Route 1B Uni-Dock Screening).

Strictly evaluates 1A + 1B only (no 2B). Produces:
  - 10177/trackb_step3/analysis/step3_summary.json
  - 10177/trackb_step3/analysis/merged_scores_{box1,box2}.csv
  - 10177/trackb_step3/analysis/step4_handoff_box1_top_candidates.csv
  - 10177/trackb_step3/analysis/step4_handoff_box2_qc_and_top.csv
  - 10177/trackb_step3/analysis/step4_handoff_clash_borderline.csv
  - 10177/trackb_step3/analysis/fig1_1a_confgen_benchmark.png
  - 10177/trackb_step3/analysis/fig2_1b_pocket_score_trajectory.png
  - 10177/trackb_step3/analysis/fig3_method_comparison_and_hits.png
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


FRAMES = [f"frame_{i:02d}" for i in range(1, 11)]


def load_score_matrix(dock_dir: Path) -> pd.DataFrame:
    """Load 10-frame score CSVs into a wide DataFrame indexed by mol_id with columns frame_01..frame_10."""
    dfs = []
    for fid in FRAMES:
        p = dock_dir / f"{fid}_scores.csv"
        if not p.exists():
            raise FileNotFoundError(f"Missing score file: {p}")
        d = pd.read_csv(p)[["mol_id", "score_kcal"]].rename(columns={"score_kcal": fid})
        dfs.append(d.set_index("mol_id"))
    mat = pd.concat(dfs, axis=1)
    return mat


def load_bench(dock_dir: Path) -> dict:
    p = dock_dir / "docking_benchmark.json"
    return json.loads(p.read_text()) if p.exists() else {}


def summarize_matrix(mat: pd.DataFrame, meta: pd.DataFrame, box_name: str) -> pd.DataFrame:
    """Compute per-molecule ensemble metrics across 10 frames."""
    df = meta.set_index("mol_id").join(mat, how="inner").copy()
    vals = df[FRAMES].values

    with np.errstate(all="ignore"):
        df["best_score"] = np.nanmin(vals, axis=1)
        df["worst_score"] = np.nanmax(vals, axis=1)
        df["mean_score"] = np.nanmean(vals, axis=1)
        df["median_score"] = np.nanmedian(vals, axis=1)
        df["std_score"] = np.nanstd(vals, axis=1)
        df["range_score"] = df["worst_score"] - df["best_score"]

        # Best frame index (1..10)
        best_idx = np.where(np.all(np.isnan(vals), axis=1), -1, np.nanargmin(np.where(np.isnan(vals), 1e9, vals), axis=1))
        df["best_frame"] = [FRAMES[i] if i >= 0 else "" for i in best_idx]

        # Open branch scores vs closed Frame 05/06
        df["closed_f05"] = df["frame_05"]
        df["closed_min_f05_f06"] = np.nanmin(df[["frame_05", "frame_06"]].values, axis=1)
        df["open_neg_pc2_best"] = np.nanmin(df[["frame_01", "frame_02", "frame_03", "frame_04"]].values, axis=1)
        df["open_pos_pc2_best"] = np.nanmin(df[["frame_07", "frame_08", "frame_09", "frame_10"]].values, axis=1)
        df["open_best"] = np.nanmin(df[["open_neg_pc2_best", "open_pos_pc2_best"]].values, axis=1)

        # Positive cryptic_gain means open frame binds stronger (more negative) than closed Frame 05
        df["cryptic_gain_vs_f05"] = df["closed_f05"] - df["best_score"]
        df["branch_pref"] = np.where(
            df["best_frame"].isin(["frame_01", "frame_02", "frame_03", "frame_04"]),
            "-PC2_open",
            np.where(
                df["best_frame"].isin(["frame_07", "frame_08", "frame_09", "frame_10"]),
                "+PC2_open",
                "closed_f05_f06",
            ),
        )
        # Ligand Efficiency LE = -score / HeavyAtoms (kcal/mol per heavy atom)
        df["best_LE"] = -df["best_score"] / df["HeavyAtoms"].clip(lower=1)
        df["f05_LE"] = -df["closed_f05"] / df["HeavyAtoms"].clip(lower=1)
        if "frame_09" in df.columns:
            df["f09_vs_other_delta"] = df["frame_09"] - np.nanmedian(
                df[[f for f in FRAMES if f != "frame_09"]].values, axis=1
            )

    df["box"] = box_name
    return df.reset_index()


def evaluate_probes(df_box: pd.DataFrame, box_name: str) -> list:
    """Compute exact per-frame scores, overall rank, no-PAINS rank, LE rank, and MW-matched rank for all 5 probes."""
    no_pains = df_box[~df_box["pains_flag"].astype(bool)].copy()
    no_pains_valid = no_pains.dropna(subset=["best_score"]).copy()

    out = []
    probes = df_box[df_box["mol_id"].str.startswith("PROBE_")]
    for _, r in probes.iterrows():
        mid = r["mol_id"]
        bs = float(r["best_score"]) if pd.notna(r["best_score"]) else None
        ble = float(r["best_LE"]) if pd.notna(r["best_LE"]) else None
        mw = float(r["MW"])

        # Overall rank among valid molecules
        valid_all = df_box.dropna(subset=["best_score"])
        rank_all = int((valid_all["best_score"] < bs).sum() + 1) if bs is not None else None
        pct_all = round(100.0 * rank_all / len(valid_all), 2) if rank_all is not None else None

        # LE rank among non-PAINS molecules
        rank_le = int((no_pains_valid["best_LE"] > ble).sum() + 1) if ble is not None else None
        pct_le = round(100.0 * rank_le / len(no_pains_valid), 2) if rank_le is not None else None

        # MW-matched rank (MW +/- 50 Da) among non-PAINS molecules
        mw_sub = no_pains_valid[(no_pains_valid["MW"] >= mw - 50) & (no_pains_valid["MW"] <= mw + 50)]
        rank_mw = int((mw_sub["best_score"] < bs).sum() + 1) if (bs is not None and len(mw_sub) > 0) else None
        pct_mw = round(100.0 * rank_mw / len(mw_sub), 2) if rank_mw is not None else None

        per_frame = {f: (round(float(r[f]), 3) if pd.notna(r[f]) else None) for f in FRAMES}
        out.append(
            {
                "mol_id": mid,
                "orig_name": r["orig_name"],
                "role": r["role"],
                "MW": mw,
                "HeavyAtoms": int(r["HeavyAtoms"]),
                "box": box_name,
                "best_score_kcal": round(bs, 3) if bs is not None else None,
                "best_frame": r["best_frame"],
                "best_LE": round(ble, 4) if ble is not None else None,
                "closed_f05_kcal": round(float(r["closed_f05"]), 3) if pd.notna(r["closed_f05"]) else None,
                "frame_09_kcal": round(float(r["frame_09"]), 3) if pd.notna(r["frame_09"]) else None,
                "rank_all_score": rank_all,
                "pct_all_score": pct_all,
                "rank_nopains_LE": rank_le,
                "pct_nopains_LE": pct_le,
                "mw_matched_pool": int(len(mw_sub)),
                "rank_mw_matched": rank_mw,
                "pct_mw_matched": pct_mw,
                "per_frame_kcal": per_frame,
            }
        )
    return out


def compare_two_methods(mat_a: pd.DataFrame, mat_b: pd.DataFrame, meta: pd.DataFrame, label_a: str, label_b: str) -> dict:
    """Compare docking score matrices of two methods (e.g., AvgFlow vs RDKit, or MCDOCK vs Flex)."""
    common = mat_a.index.intersection(mat_b.index)
    a_best = mat_a.loc[common, FRAMES].min(axis=1)
    b_best = mat_b.loc[common, FRAMES].min(axis=1)
    valid = a_best.notna() & b_best.notna()
    av = a_best[valid]
    bv = b_best[valid]

    # Cap extreme steric clashes at +10 kcal/mol for correlation stability
    av_clip = av.clip(upper=10.0)
    bv_clip = bv.clip(upper=10.0)
    pr, _ = stats.pearsonr(av_clip, bv_clip)
    sr, _ = stats.spearmanr(av, bv)

    top100_a = set(av.nsmallest(100).index)
    top100_b = set(bv.nsmallest(100).index)
    top200_a = set(av.nsmallest(200).index)
    top200_b = set(bv.nsmallest(200).index)

    # Stratified delta = score_a - score_b (negative means A finds stronger/more negative binding)
    meta_idx = meta.set_index("mol_id").loc[av.index]
    delta = av - bv

    def _strat_stats(mask):
        d = delta[mask]
        if len(d) == 0:
            return {"n": 0}
        return {
            "n": int(len(d)),
            "median_delta_a_minus_b": round(float(d.median()), 3),
            "mean_delta_a_minus_b": round(float(d.clip(-10, 10).mean()), 3),
            "pct_a_better_by_gt0.5": round(100.0 * float((d < -0.5).mean()), 2),
            "pct_b_better_by_gt0.5": round(100.0 * float((d > 0.5).mean()), 2),
        }

    return {
        "pair": f"{label_a}_vs_{label_b}",
        "n_common_valid": int(len(av)),
        "pearson_r_clipped": round(float(pr), 4),
        "spearman_rho": round(float(sr), 4),
        "top100_overlap_pct": round(100.0 * len(top100_a & top100_b) / 100.0, 1),
        "top200_overlap_pct": round(100.0 * len(top200_a & top200_b) / 200.0, 1),
        "overall": _strat_stats(pd.Series(True, index=av.index)),
        "rotb_lt7": _strat_stats(meta_idx["RotB"] < 7),
        "rotb_ge7": _strat_stats(meta_idx["RotB"] >= 7),
        "ppi_core_400_650": _strat_stats(meta_idx["stratum"] == "ppi_core_400_650"),
        "macrocycle": _strat_stats(meta_idx["is_macrocycle"].astype(bool)),
    }


def make_fig1_confgen(rdk_sum: dict, avg_sum: dict, rdk_m: pd.DataFrame, avg_m: pd.DataFrame, out_path: Path):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), dpi=200)
    plt.rcParams.update({"font.size": 10})

    # Panel A: Throughput comparison
    ax = axes[0, 0]
    labels = ["RDKit ETKDGv3\n(8 CPU cores)", "AvgFlow 52M Reflow\n(GPU Sampling)", "AvgFlow 52M Reflow\n(End-to-End)"]
    vals = [
        rdk_sum["throughput_conf_per_s"],
        avg_sum["gpu_throughput_conf_per_s"],
        avg_sum["total_conformers_generated"] / max(avg_sum["total_wall_time_s"], 1e-6),
    ]
    colors = ["#4C78A8", "#E45756", "#F58518"]
    bars = ax.bar(labels, vals, color=colors, width=0.55, edgecolor="black", linewidth=0.7)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.03, f"{v:.1f} conf/s", ha="center", va="bottom", fontweight="bold", fontsize=9)
    ax.set_ylabel("Throughput (conformers / sec)")
    ax.set_title("A. Route 1A Conformer Generation Throughput (4,428 mols × K=5)")
    ax.set_ylim(0, max(vals) * 1.2)
    ax.grid(axis="y", alpha=0.3)

    # Panel B: Diversity (Pairwise RMSD) stratified by RotB
    ax = axes[0, 1]
    bins = [(0, 3, "RotB 0–3"), (4, 6, "RotB 4–6"), (7, 9, "RotB 7–9"), (10, 50, "RotB ≥10")]
    r_means, a_means, xlabels = [], [], []
    r_ok = rdk_m[rdk_m["success"]]
    a_ok = avg_m[avg_m["success"]]
    for lo, hi, lbl in bins:
        r_means.append(r_ok[(r_ok["RotB"] >= lo) & (r_ok["RotB"] <= hi)]["mean_pairwise_rmsd"].mean())
        a_means.append(a_ok[(a_ok["RotB"] >= lo) & (a_ok["RotB"] <= hi)]["mean_pairwise_rmsd"].mean())
        xlabels.append(lbl)
    x = np.arange(len(bins))
    w = 0.35
    ax.bar(x - w / 2, r_means, w, label="RDKit ETKDGv3", color="#4C78A8", edgecolor="black", linewidth=0.6)
    ax.bar(x + w / 2, a_means, w, label="AvgFlow 52M Reflow", color="#E45756", edgecolor="black", linewidth=0.6)
    for i in range(len(bins)):
        ax.text(x[i] - w / 2, r_means[i] + 0.04, f"{r_means[i]:.2f}", ha="center", va="bottom", fontsize=8)
        ax.text(x[i] + w / 2, a_means[i] + 0.04, f"{a_means[i]:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels)
    ax.set_ylabel("Mean Intra-Mol Pairwise Heavy-Atom RMSD (Å)")
    ax.set_title("B. Conformer Diversity vs Ligand Flexibility (RotB)")
    ax.legend(frameon=True)
    ax.grid(axis="y", alpha=0.3)

    # Panel C: Success rate by chemical stratum
    ax = axes[1, 0]
    strata = ["fragment_like", "ro5_druglike", "ppi_core_400_650", "extended_650_1000", "macrocycle"]
    s_labels = ["Fragment\n(<300 Da)", "Ro5 Drug\n(300–400)", "PPI Core\n(400–650)", "Extended\n(650–1000)", "Macrocycle\n(≥12-ring)"]
    r_sr = [rdk_sum["by_stratum"].get(s, {}).get("success_rate_pct", 0) for s in strata]
    a_sr = [avg_sum["by_stratum"].get(s, {}).get("success_rate_pct", 0) for s in strata]
    x = np.arange(len(strata))
    ax.bar(x - w / 2, r_sr, w, label="RDKit ETKDGv3", color="#4C78A8", edgecolor="black", linewidth=0.6)
    ax.bar(x + w / 2, a_sr, w, label="AvgFlow 52M Reflow", color="#E45756", edgecolor="black", linewidth=0.6)
    for i in range(len(strata)):
        ax.text(x[i] - w / 2, r_sr[i] + 0.8, f"{r_sr[i]:.1f}%", ha="center", va="bottom", fontsize=7.5)
        ax.text(x[i] + w / 2, a_sr[i] + 0.8, f"{a_sr[i]:.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(s_labels, fontsize=8.5)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Conformer Generation Success Rate (%)")
    ax.set_title("C. Coverage Across Chemical Strata (PPI & Macrocycles)")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="y", alpha=0.3)

    # Panel D: MMFF94s Energy Distribution (clipped to [-50, 300] kcal/mol)
    ax = axes[1, 1]
    re_vals = r_ok["min_energy"].dropna().clip(-50, 300)
    ae_vals = a_ok["min_energy"].dropna().clip(-50, 300)
    ax.hist(re_vals, bins=45, alpha=0.55, color="#4C78A8", label=f"RDKit ETKDGv3 (med={r_ok['min_energy'].median():.1f})", density=True)
    ax.hist(ae_vals, bins=45, alpha=0.55, color="#E45756", label=f"AvgFlow + MMFF50 (med={a_ok['min_energy'].median():.1f})", density=True)
    ax.set_xlabel("Lowest-Conformer MMFF94s Internal Energy (kcal/mol)")
    ax.set_ylabel("Density")
    ax.set_title(
        f"D. Conformer Internal Energy & Chirality Retention\n"
        f"(Chiral Match: RDKit {rdk_sum['overall_chiral_match_pct']:.1f}% vs AvgFlow {avg_sum['overall_chiral_match_pct']:.1f}%)"
    )
    ax.legend(frameon=True)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def make_fig2_trajectories(
    df_b1: pd.DataFrame,
    df_b2: pd.DataFrame,
    pocket_b1: pd.DataFrame,
    pocket_b2: pd.DataFrame,
    probes_b2: list,
    out_path: Path,
):
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.8), dpi=200)
    x = np.arange(1, 11)

    # Panel A: 10-frame docking affinity trajectory (Top-100 & Median) vs Buried Volume V_bur in Box 1
    ax = axes[0, 0]
    b1_np = df_b1[~df_b1["pains_flag"].astype(bool)]
    b2_np = df_b2[~df_b2["pains_flag"].astype(bool)]

    b1_top100 = [b1_np[f].nsmallest(100).mean() for f in FRAMES]
    b1_med = [b1_np[f].median() for f in FRAMES]
    b2_top100 = [b2_np[f].nsmallest(100).mean() for f in FRAMES]
    b2_med = [b2_np[f].median() for f in FRAMES]

    l1 = ax.plot(x, b1_top100, "-o", color="#D62728", lw=2.2, label="Box 1 Top-100 Mean (kcal/mol)")
    l2 = ax.plot(x, b1_med, "--o", color="#FF9896", lw=1.6, label="Box 1 Library Median")
    l3 = ax.plot(x, b2_top100, "-s", color="#1F77B4", lw=2.0, label="Box 2 (Rigid Ctrl) Top-100 Mean")
    l4 = ax.plot(x, b2_med, "--s", color="#AEC7E8", lw=1.5, label="Box 2 Library Median")
    ax.axvspan(4.6, 6.4, color="gray", alpha=0.14, label="Closed Native State (F05–F06)")
    ax.set_xlabel("CryoDyna CG130 PC2 Frame")
    ax.set_ylabel("Uni-Dock Vina Affinity (kcal/mol, lower = stronger)")
    ax.set_xticks(x)
    ax.invert_yaxis()
    ax.grid(alpha=0.3)

    ax2 = ax.twinx()
    l5 = ax2.plot(x, pocket_b1["buried_pocket_vol_A3"].values, ":^", color="#2CA02C", lw=1.8, alpha=0.85, label="Box 1 Buried Vol $V_{bur}$ (Å³)")
    ax2.set_ylabel("Box 1 Buried Volume $V_{bur}$ (Å³)", color="#2CA02C")
    ax2.tick_params(axis="y", labelcolor="#2CA02C")
    ax2.set_ylim(0, 1650)
    ax.set_ylim(-2.8, -12.3)
    lines = l1 + l2 + l3 + l4 + l5
    ax.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=7.3, ncol=1, frameon=True, framealpha=0.9)
    ax.set_title("A. 10-Frame Docking Score Trajectory vs Pocket Opening (AvgFlow→Uni-Dock)")

    # Panel B: Box 2 QC Probe trajectories across 10 frames (highlighting Frame 09 W113 flip!)
    ax = axes[0, 1]
    probe_colors = {
        "PROBE_DLC27_CID1363752": ("#D62728", "DLC27 (Nef F90/W113 QC, $K_D$ 0.98 μM)"),
        "PROBE_D1_CID308963": ("#FF7F0E", "D1 (Nef F90/W113 QC)"),
        "PROBE_B9_CID4553981": ("#9467BD", "B9 (Dimer ref, PAINS)"),
    }
    for p in probes_b2:
        mid = p["mol_id"]
        if mid in probe_colors:
            c, lbl = probe_colors[mid]
            ys = [p["per_frame_kcal"][f] for f in FRAMES]
            ax.plot(x, ys, "-o", color=c, lw=2.0, label=f"{lbl} (best {p['best_score_kcal']:.2f})")
    ax.plot(x, b2_med, "--", color="gray", lw=1.5, label=f"Box 2 Library Median ({np.median(b2_med):.2f})")
    ax.axvline(9, color="#2CA02C", linestyle=":", lw=2.0, label="Frame 09 (R:TRP113 Flip, $V_{bur}$ ↑)")
    ax.set_xticks(x)
    ax.set_xlabel("CryoDyna Frame")
    ax.set_ylabel("Box 2 Uni-Dock Score (kcal/mol)")
    ax.invert_yaxis()
    ax.set_title("B. Box 2 Positive QC Probes (DLC27 & D1) Across 10 Frames")
    ax.legend(fontsize=7.8, frameon=True)
    ax.grid(alpha=0.3)

    # Panel C: Dynamic Box 1 vs Rigid Box 2 Cross-Frame Score Spread (Range = max - min)
    ax = axes[1, 0]
    r1 = b1_np["range_score"].dropna().clip(0, 12)
    r2 = b2_np["range_score"].dropna().clip(0, 12)
    no_f09_cols = [f for f in FRAMES if f != "frame_09"]
    r2_nof09 = (b2_np[no_f09_cols].max(axis=1) - b2_np[no_f09_cols].min(axis=1)).dropna()
    ax.hist(r1, bins=40, alpha=0.6, color="#D62728", density=True, label=f"Box 1 Dynamic PPI (med ΔE={b1_np['range_score'].median():.2f} kcal/mol)")
    ax.hist(r2, bins=40, alpha=0.5, color="#1F77B4", density=True, label=f"Box 2 All 10 Frames (med ΔE={b2_np['range_score'].median():.2f}; F09 W113-flip spike)")
    ax.hist(r2_nof09.clip(0, 12), bins=40, alpha=0.45, color="#17BECF", histtype="step", lw=1.8, density=True, label=f"Box 2 Excl. F09 (med ΔE={r2_nof09.median():.2f} kcal/mol)")
    ax.axvline(b1_np["range_score"].median(), color="#D62728", ls="--", lw=1.6)
    ax.axvline(r2_nof09.median(), color="#17BECF", ls="--", lw=1.6)
    ax.set_xlabel("Per-Molecule Cross-Frame Score Range ($E_{worst} - E_{best}$, kcal/mol)")
    ax.set_ylabel("Density")
    ax.set_title("C. Conformational Sensitivity: Dynamic Box 1 vs Rigid Box 2 (±F09)")
    ax.legend(frameon=True, fontsize=7.8)
    ax.grid(alpha=0.3)

    # Panel D: Single-Frame (Closed Frame 05) vs 10-Frame Ensemble Hit Recovery (Box 1 Top-200)
    ax = axes[1, 1]
    b1_valid = b1_np.dropna(subset=["best_score", "closed_f05"]).copy()
    ens_top200 = set(b1_valid.nsmallest(200, "best_score")["mol_id"])
    f05_top200 = set(b1_valid.nsmallest(200, "closed_f05")["mol_id"])
    # Cumulative recovery as frames are added outward from closed Frame 05
    order_frames = ["frame_05", "frame_06", "frame_04", "frame_07", "frame_03", "frame_08", "frame_02", "frame_09", "frame_01", "frame_10"]
    rec_pcts = []
    seen = []
    for fid in order_frames:
        seen.append(fid)
        sub_min = b1_valid[seen].min(axis=1)
        sub_top200 = set(b1_valid.loc[sub_min.nsmallest(200).index, "mol_id"])
        rec_pcts.append(100.0 * len(sub_top200 & ens_top200) / 200.0)
    ax.plot(np.arange(1, 11), rec_pcts, "-o", color="#D62728", lw=2.3, markersize=7)
    for idx_k, (fid, pct) in enumerate(zip(order_frames, rec_pcts), start=1):
        ax.annotate(f"{fid[-2:]}\n({pct:.0f}%)", (idx_k, pct), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.5)
    ax.set_xticks(np.arange(1, 11))
    ax.set_xlabel("Number of Frames Added (Starting from Closed Native Frame 05)")
    ax.set_ylabel("Recovery of 10-Frame Ensemble Top-200 Hits (%)")
    ax.set_ylim(0, 115)
    ax.set_title(f"D. Box 1 Ensemble Hit Recovery (Single F05 Recovers Only {rec_pcts[0]:.1f}%!)")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def make_fig3_methods_and_hits(
    df_b1_avg_flex: pd.DataFrame,
    df_b1_rdk_flex: pd.DataFrame,
    df_b1_avg_mc: pd.DataFrame,
    df_b1_rdk_mc: pd.DataFrame,
    out_path: Path,
):
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.8), dpi=200)

    # Panel A: MCDOCK Rigid (AvgFlow vs RDKit) best score in Box 1 — direct 1A impact!
    ax = axes[0, 0]
    m = df_b1_avg_mc[["mol_id", "best_score", "RotB", "is_macrocycle"]].merge(
        df_b1_rdk_mc[["mol_id", "best_score"]], on="mol_id", suffixes=("_avg", "_rdk")
    ).dropna()
    m_c = m[(m["best_score_avg"] <= 5) & (m["best_score_rdk"] <= 5)]
    normal = m_c[~m_c["is_macrocycle"].astype(bool) & (m_c["RotB"] < 7)]
    highflex = m_c[~m_c["is_macrocycle"].astype(bool) & (m_c["RotB"] >= 7)]
    macro = m_c[m_c["is_macrocycle"].astype(bool)]
    ax.scatter(normal["best_score_rdk"], normal["best_score_avg"], s=7, alpha=0.25, color="#4C78A8", label=f"RotB < 7 (n={len(normal)})")
    ax.scatter(highflex["best_score_rdk"], highflex["best_score_avg"], s=11, alpha=0.45, color="#F58518", label=f"RotB ≥ 7 (n={len(highflex)})")
    ax.scatter(macro["best_score_rdk"], macro["best_score_avg"], s=24, alpha=0.85, color="#D62728", edgecolor="black", lw=0.4, label=f"Macrocycles (n={len(macro)})")
    lims = [min(m_c["best_score_rdk"].min(), m_c["best_score_avg"].min()) - 0.5, 2.0]
    ax.plot(lims, lims, "k--", lw=1.0)
    rho, _ = stats.spearmanr(m["best_score_rdk"], m["best_score_avg"])
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("RDKit ETKDGv3 → Uni-Dock MCDOCK Rigid (kcal/mol)")
    ax.set_ylabel("AvgFlow 52M → Uni-Dock MCDOCK Rigid (kcal/mol)")
    ax.set_title(f"A. 1A Impact on MCDOCK Rigid (Box 1, Spearman ρ={rho:.3f})")
    ax.legend(fontsize=8, frameon=True)
    ax.grid(alpha=0.3)

    # Panel B: MCDOCK Rigid (Vina N_tors entropy-normalized) vs Standard Flex Balance (AvgFlow, Box 1)
    ax = axes[0, 1]
    mf = df_b1_avg_flex[["mol_id", "best_score", "RotB", "pains_flag"]].merge(
        df_b1_avg_mc[["mol_id", "best_score"]], on="mol_id", suffixes=("_flex", "_mc")
    ).dropna()
    mf["mc_entropy_norm"] = mf["best_score_mc"] / (1.0 + 0.05846 * mf["RotB"])
    mf_c = mf[(mf["best_score_flex"] <= 2) & (mf["mc_entropy_norm"] <= 2)]
    ax.scatter(mf_c["best_score_flex"], mf_c["mc_entropy_norm"], s=8, alpha=0.3, color="#2CA02C")
    lims = [min(mf_c["best_score_flex"].min(), mf_c["mc_entropy_norm"].min()) - 0.5, 2.0]
    ax.plot(lims, lims, "k--", lw=1.0)
    rho_mf, _ = stats.spearmanr(mf["best_score_flex"], mf["mc_entropy_norm"])
    rho_raw, _ = stats.spearmanr(mf["best_score_flex"], mf["best_score_mc"])
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Uni-Dock Standard Flex Balance (kcal/mol)")
    ax.set_ylabel("MCDOCK Rigid / (1 + 0.05846·RotB) (kcal/mol)")
    ax.set_title(f"B. MCDOCK (Entropy-Norm) vs Flex (ρ={rho_mf:.3f}, raw ρ={rho_raw:.3f})")
    ax.grid(alpha=0.3)

    # Panel C: Box 1 Cryptic Selectivity Scatter (Closed Frame 05 vs Best Open Frame)
    ax = axes[1, 0]
    b1 = df_b1_avg_flex[~df_b1_avg_flex["pains_flag"].astype(bool)].dropna(subset=["closed_f05", "open_best"]).copy()
    b1_c = b1[(b1["closed_f05"] <= 5) & (b1["open_best"] <= 2)]
    cryptic = b1_c[(b1_c["open_best"] <= -8.5) & (b1_c["closed_f05"] - b1_c["open_best"] >= 2.0)]
    ax.scatter(b1_c["closed_f05"], b1_c["open_best"], s=8, alpha=0.25, color="#7F7F7F", label="All non-PAINS ligands")
    ax.scatter(cryptic["closed_f05"], cryptic["open_best"], s=16, alpha=0.8, color="#D62728", label=f"Cryptic-Selective (E_open≤-8.5 & ΔE≥2, n={len(cryptic)})")
    lims = [-13.5, 3.0]
    ax.plot(lims, lims, "k--", lw=1.0, label="No selectivity (E_open = E_f05)")
    ax.set_xlim(lims)
    ax.set_ylim(-13.5, -2.0)
    ax.set_xlabel("Closed Native Frame 05 Score (kcal/mol)")
    ax.set_ylabel("Best Open Frame Score (F01–04 / F07–10, kcal/mol)")
    ax.set_title("C. Box 1 Cryptic Pocket Selectivity vs Closed Native State")
    ax.legend(fontsize=8, frameon=True)
    ax.grid(alpha=0.3)

    # Panel D: Top-200 Box 1 Non-PAINS Hits Chemical Space (MW vs LE, colored by branch preference)
    ax = axes[1, 1]
    top200 = b1.nsmallest(200, "best_score")
    branch_colors = {"-PC2_open": "#D62728", "+PC2_open": "#1F77B4", "closed_f05_f06": "#2CA02C"}
    for br, col in branch_colors.items():
        sub = top200[top200["branch_pref"] == br]
        ax.scatter(sub["MW"], sub["best_LE"], s=28, alpha=0.8, color=col, edgecolor="black", lw=0.4, label=f"{br} (n={len(sub)})")
    ax.axvspan(400, 650, color="gold", alpha=0.12, label="PPI Core Zone (400–650 Da)")
    ax.set_xlabel("Molecular Weight (Da)")
    ax.set_ylabel("Best Ligand Efficiency LE = -Score / HeavyAtoms")
    ax.set_title("D. Box 1 Top-200 Non-PAINS Hits: MW, LE & Opening Branch")
    ax.legend(fontsize=8, frameon=True)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--meta-csv", default="10177/trackb_prep/libraries/clean/tier1_master_clean.csv")
    parser.add_argument("--pocket-dir", default="10177/trackb_prep/pockets")
    parser.add_argument("--step3-dir", default="10177/trackb_step3")
    args = parser.parse_args()

    s3 = Path(args.step3_dir)
    out_dir = s3 / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(args.meta_csv)
    pocket_b1 = pd.read_csv(Path(args.pocket_dir) / "box1_per_frame.csv")
    pocket_b2 = pd.read_csv(Path(args.pocket_dir) / "box2_per_frame.csv")

    rdk_1a_sum = json.loads((s3 / "confgen_rdkit/rdkit_confgen_summary.json").read_text())
    avg_1a_sum = json.loads((s3 / "confgen_avgflow/avgflow_confgen_summary.json").read_text())
    rdk_1a_m = pd.read_csv(s3 / "confgen_rdkit/rdkit_confgen_metrics.csv")
    avg_1a_m = pd.read_csv(s3 / "confgen_avgflow/avgflow_confgen_metrics.csv")

    # Load all 8 docking matrices (2 generators x 2 modes x 2 boxes)
    mats = {}
    benches = {}
    for gen in ["rdkit", "avgflow"]:
        for mode_dir, mode_tag in [("docking_flex", "flex"), ("docking_mcdock", "mcdock")]:
            for box in ["box1", "box2"]:
                d = s3 / mode_dir / gen / box
                key = f"{gen}_{mode_tag}_{box}"
                mats[key] = load_score_matrix(d)
                benches[key] = load_bench(d)

    # Primary summarized tables (AvgFlow -> Uni-Dock Flex Balance as primary affinity table + RDKit & MCDOCK attached)
    df_b1_avg_flex = summarize_matrix(mats["avgflow_flex_box1"], meta, "box1")
    df_b2_avg_flex = summarize_matrix(mats["avgflow_flex_box2"], meta, "box2")
    df_b1_rdk_flex = summarize_matrix(mats["rdkit_flex_box1"], meta, "box1")
    df_b2_rdk_flex = summarize_matrix(mats["rdkit_flex_box2"], meta, "box2")
    df_b1_avg_mc = summarize_matrix(mats["avgflow_mcdock_box1"], meta, "box1")
    df_b2_avg_mc = summarize_matrix(mats["avgflow_mcdock_box2"], meta, "box2")
    df_b1_rdk_mc = summarize_matrix(mats["rdkit_mcdock_box1"], meta, "box1")
    df_b2_rdk_mc = summarize_matrix(mats["rdkit_mcdock_box2"], meta, "box2")

    # Save full merged tables
    df_b1_avg_flex.to_csv(out_dir / "merged_avgflow_flex_box1.csv", index=False)
    df_b2_avg_flex.to_csv(out_dir / "merged_avgflow_flex_box2.csv", index=False)
    df_b1_rdk_flex.to_csv(out_dir / "merged_rdkit_flex_box1.csv", index=False)
    df_b2_rdk_flex.to_csv(out_dir / "merged_rdkit_flex_box2.csv", index=False)

    # Probe QC evaluation
    probes_b2_avg = evaluate_probes(df_b2_avg_flex, "box2")
    probes_b2_rdk = evaluate_probes(df_b2_rdk_flex, "box2")
    probes_b1_avg = evaluate_probes(df_b1_avg_flex, "box1")

    # Method comparisons
    comparisons = {
        "box1_mcdock_avgflow_vs_rdkit": compare_two_methods(
            mats["avgflow_mcdock_box1"], mats["rdkit_mcdock_box1"], meta, "avgflow_mcdock", "rdkit_mcdock"
        ),
        "box2_mcdock_avgflow_vs_rdkit": compare_two_methods(
            mats["avgflow_mcdock_box2"], mats["rdkit_mcdock_box2"], meta, "avgflow_mcdock", "rdkit_mcdock"
        ),
        "box1_flex_avgflow_vs_rdkit": compare_two_methods(
            mats["avgflow_flex_box1"], mats["rdkit_flex_box1"], meta, "avgflow_flex", "rdkit_flex"
        ),
        "box2_flex_avgflow_vs_rdkit": compare_two_methods(
            mats["avgflow_flex_box2"], mats["rdkit_flex_box2"], meta, "avgflow_flex", "rdkit_flex"
        ),
        "box1_avgflow_mcdock_vs_flex": compare_two_methods(
            mats["avgflow_mcdock_box1"], mats["avgflow_flex_box1"], meta, "avgflow_mcdock", "avgflow_flex"
        ),
        "box2_avgflow_mcdock_vs_flex": compare_two_methods(
            mats["avgflow_mcdock_box2"], mats["avgflow_flex_box2"], meta, "avgflow_mcdock", "avgflow_flex"
        ),
    }

    # Box 1 vs Box 2 dynamic ensemble statistics (non-PAINS)
    b1_np = df_b1_avg_flex[~df_b1_avg_flex["pains_flag"].astype(bool)].dropna(subset=["best_score", "closed_f05"]).copy()
    b2_np = df_b2_avg_flex[~df_b2_avg_flex["pains_flag"].astype(bool)].dropna(subset=["best_score", "closed_f05"]).copy()

    ens_top100_b1 = set(b1_np.nsmallest(100, "best_score")["mol_id"])
    f05_top100_b1 = set(b1_np.nsmallest(100, "closed_f05")["mol_id"])
    ens_top200_b1 = set(b1_np.nsmallest(200, "best_score")["mol_id"])
    f05_top200_b1 = set(b1_np.nsmallest(200, "closed_f05")["mol_id"])

    ens_top200_b2 = set(b2_np.nsmallest(200, "best_score")["mol_id"])
    f05_top200_b2 = set(b2_np.nsmallest(200, "closed_f05")["mol_id"])

    b1_frame_stats = {}
    b2_frame_stats = {}
    for fid in FRAMES:
        b1_frame_stats[fid] = {
            "median_kcal": round(float(b1_np[fid].median()), 3),
            "top100_mean_kcal": round(float(b1_np[fid].nsmallest(100).mean()), 3),
            "best_kcal": round(float(b1_np[fid].min()), 3),
            "pct_clashing_gt0": round(100.0 * float((b1_np[fid] > 0).mean()), 2),
        }
        b2_frame_stats[fid] = {
            "median_kcal": round(float(b2_np[fid].median()), 3),
            "top100_mean_kcal": round(float(b2_np[fid].nsmallest(100).mean()), 3),
            "best_kcal": round(float(b2_np[fid].min()), 3),
            "pct_clashing_gt0": round(100.0 * float((b2_np[fid] > 0).mean()), 2),
        }

    # Branch distribution of Box 1 Top-200 hits
    b1_top200_df = b1_np.nsmallest(200, "best_score")
    branch_counts_top200 = b1_top200_df["branch_pref"].value_counts().to_dict()
    source_counts_top200 = b1_top200_df["source"].value_counts().to_dict()
    stratum_counts_top200 = b1_top200_df["stratum"].value_counts().to_dict()

    # Export Step 4 Handoff CSVs (clean, ready for Step 4 DSDP vs DSDPFlex)
    # 1. Box 1 Top Candidates: Top 200 by ensemble score + Top 100 cryptic-selective (E_open <= -8.0 & gain >= 2.0) + Top 50 by LE (MW>=250)
    b1_top_aff = b1_np.nsmallest(200, "best_score").assign(handoff_reason="box1_top200_affinity")
    b1_cryptic = b1_np[(b1_np["open_best"] <= -8.0) & (b1_np["cryptic_gain_vs_f05"] >= 2.0)].nlargest(
        100, "cryptic_gain_vs_f05"
    ).assign(handoff_reason="box1_cryptic_selective")
    b1_top_le = b1_np[b1_np["MW"] >= 250].nlargest(50, "best_LE").assign(handoff_reason="box1_top50_LE")
    handoff_b1 = pd.concat([b1_top_aff, b1_cryptic, b1_top_le]).drop_duplicates(subset=["mol_id"])
    handoff_b1.to_csv(out_dir / "step4_handoff_box1_top_candidates.csv", index=False)

    # 2. Box 2 QC Probes + Top 100 non-PAINS hits
    b2_probes_df = df_b2_avg_flex[df_b2_avg_flex["mol_id"].str.startswith("PROBE_")].assign(handoff_reason="box2_qc_probe")
    b2_top100_df = b2_np.nsmallest(100, "best_score").assign(handoff_reason="box2_top100_affinity")
    handoff_b2 = pd.concat([b2_probes_df, b2_top100_df]).drop_duplicates(subset=["mol_id"])
    handoff_b2.to_csv(out_dir / "step4_handoff_box2_qc_and_top.csv", index=False)

    # 3. Clash-Borderline Candidates for Step 4 DSDPFlex sidechain rescue evaluation:
    #    - Box 1: strong open-frame binders (open_best <= -8.5) that suffer severe penalty in closed Frame 05 (closed_f05 >= -5.5 or ΔE >= 3.0)
    #    - Box 2: molecules sensitive to Frame 09 TRP113 flip (frame_09 better than median other frames by >= 0.8 kcal/mol)
    clash_b1 = b1_np[(b1_np["open_best"] <= -8.5) & (b1_np["cryptic_gain_vs_f05"] >= 3.0)].nlargest(
        70, "cryptic_gain_vs_f05"
    ).assign(handoff_reason="box1_closed_clash_borderline")
    clash_b2 = b2_np[(b2_np["frame_09"] <= -7.5) & (b2_np["f09_vs_other_delta"] <= -0.6)].nsmallest(
        30, "f09_vs_other_delta"
    ).assign(handoff_reason="box2_f09_trp113_sensitive")
    handoff_clash = pd.concat([clash_b1, clash_b2]).drop_duplicates(subset=["mol_id"])
    handoff_clash.to_csv(out_dir / "step4_handoff_clash_borderline.csv", index=False)

    # Generate 3 publication-quality 4-panel figures
    make_fig1_confgen(rdk_1a_sum, avg_1a_sum, rdk_1a_m, avg_1a_m, out_dir / "fig1_1a_confgen_benchmark.png")
    make_fig2_trajectories(df_b1_avg_flex, df_b2_avg_flex, pocket_b1, pocket_b2, probes_b2_avg, out_dir / "fig2_1b_pocket_score_trajectory.png")
    make_fig3_methods_and_hits(df_b1_avg_flex, df_b1_rdk_flex, df_b1_avg_mc, df_b1_rdk_mc, out_dir / "fig3_method_comparison_and_hits.png")

    # Throughput summary across all 1B runs
    throughput_1b = {}
    for k, b in benches.items():
        if not b or "frames" not in b:
            continue
        fvals = list(b["frames"].values())
        wall_sum = sum(v["wall_time_s"] for v in fvals)
        gpu_sum = sum(v["gpu_kernel_time_s"] for v in fvals)
        n_total = b["num_input_ligands"] * len(fvals)
        throughput_1b[k] = {
            "total_docking_jobs": int(n_total),
            "total_wall_s": round(wall_sum, 2),
            "total_gpu_kernel_s": round(gpu_sum, 2),
            "wall_lig_per_s": round(n_total / max(wall_sum, 1e-6), 2),
            "gpu_lig_per_s": round(n_total / max(gpu_sum, 1e-6), 2) if gpu_sum > 0 else None,
        }

    summary = {
        "route_1a": {
            "rdkit_etkdgv3": {
                k: rdk_1a_sum[k]
                for k in [
                    "success_molecules", "total_molecules", "success_rate_pct", "total_conformers_generated",
                    "wall_time_s", "throughput_mol_per_s", "throughput_conf_per_s",
                    "overall_mean_pairwise_rmsd_A", "rotb_lt7_mean_pairwise_rmsd_A", "rotb_ge7_mean_pairwise_rmsd_A",
                    "overall_median_min_energy_kcal", "overall_chiral_match_pct",
                ]
            },
            "avgflow_52m_reflow": {
                k: avg_1a_sum[k]
                for k in [
                    "fallback_note", "n_steps", "mmff_polish_steps",
                    "success_molecules", "total_molecules", "success_rate_pct", "total_conformers_generated",
                    "gpu_total_time_s", "total_wall_time_s", "gpu_throughput_mol_per_s", "gpu_throughput_conf_per_s",
                    "overall_mean_pairwise_rmsd_A", "rotb_lt7_mean_pairwise_rmsd_A", "rotb_ge7_mean_pairwise_rmsd_A",
                    "overall_median_min_energy_kcal", "overall_raw_median_energy_kcal", "overall_chiral_match_pct",
                ]
            },
        },
        "route_1b_throughput": throughput_1b,
        "method_comparisons": comparisons,
        "box2_qc_probes_avgflow_flex": probes_b2_avg,
        "box2_qc_probes_rdkit_flex": probes_b2_rdk,
        "box1_probes_avgflow_flex": probes_b1_avg,
        "box1_vs_box2_ensemble_dynamics": {
            "box1_median_cross_frame_range_kcal": round(float(b1_np["range_score"].median()), 3),
            "box2_median_cross_frame_range_kcal": round(float(b2_np["range_score"].median()), 3),
            "box1_median_cross_frame_std_kcal": round(float(b1_np["std_score"].median()), 3),
            "box2_median_cross_frame_std_kcal": round(float(b2_np["std_score"].median()), 3),
            "box1_single_f05_top100_recovery_pct": round(100.0 * len(ens_top100_b1 & f05_top100_b1) / 100.0, 1),
            "box1_single_f05_top200_recovery_pct": round(100.0 * len(ens_top200_b1 & f05_top200_b1) / 200.0, 1),
            "box2_single_f05_top200_recovery_pct": round(100.0 * len(ens_top200_b2 & f05_top200_b2) / 200.0, 1),
            "box1_cryptic_selective_count_Eopen_le_m8p5_dE_ge2": int(
                ((b1_np["open_best"] <= -8.5) & (b1_np["cryptic_gain_vs_f05"] >= 2.0)).sum()
            ),
            "box1_cryptic_selective_count_Eopen_le_m8p5_dE_ge3": int(
                ((b1_np["open_best"] <= -8.5) & (b1_np["cryptic_gain_vs_f05"] >= 3.0)).sum()
            ),
            "box1_top200_branch_counts": branch_counts_top200,
            "box1_top200_source_counts": source_counts_top200,
            "box1_top200_stratum_counts": stratum_counts_top200,
            "box1_per_frame": b1_frame_stats,
            "box2_per_frame": b2_frame_stats,
        },
        "step4_handoff_counts": {
            "box1_top_candidates": int(len(handoff_b1)),
            "box2_qc_and_top": int(len(handoff_b2)),
            "clash_borderline": int(len(handoff_clash)),
        },
        "top10_box1_nopains_hits": b1_np.nsmallest(10, "best_score")[
            ["mol_id", "source", "stratum", "MW", "RotB", "Fsp3", "best_score", "best_frame", "closed_f05", "cryptic_gain_vs_f05", "best_LE"]
        ].round(3).to_dict(orient="records"),
    }

    (out_dir / "step3_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved complete Step 3 analysis -> {out_dir / 'step3_summary.json'}")
    print(json.dumps(summary["box1_vs_box2_ensemble_dynamics"], indent=2))


if __name__ == "__main__":
    main()
