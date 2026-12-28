"""Step 2 & Step 3 quantitative analysis for EMPIAR-10177:
1. Consistency check across Residue-level (atom), Bead-level (cg), and external reference (ref).
2. Per-chain / per-residue global-aligned MSD/RMSF, internal local MSD, and inter-chain opening/closing metrics.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

try:
    import numpy as np
    import biotite.structure.io.pdb as pdb
    from sklearn.decomposition import PCA
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    np = pdb = PCA = matplotlib = plt = None  # type: ignore[assignment]

sys.path.insert(0, str(Path(__file__).resolve().parent / "repro"))
from paths import enforce_safe_write_targets, get_external_paths, get_repo_root, require_out_path_or_exit

ATOM_DIR = Path("10177/atom_10177_local_0/0049_0048350")
CG_DIR = Path("10177/cg_10177_local_0/0079_0077360")
REF_DIR = get_external_paths()["shared_processed_dir"] / "train_atom"
OUT_DIR = None


def kabsch_align(mobile: np.ndarray, target: np.ndarray):
    """Align mobile (N, 3) onto target (N, 3) via Kabsch algorithm."""
    c_mob = mobile.mean(axis=0)
    c_tgt = target.mean(axis=0)
    P = mobile - c_mob
    Q = target - c_tgt
    H = P.T @ Q
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    aligned = P @ R.T + c_tgt
    return aligned


def load_backbone_traj(pdb_path: Path, atom_name: str):
    """Load (T, N, 3) coordinates and residue metadata from multi-model PDB."""
    f = pdb.PDBFile.read(str(pdb_path))
    arr = f.get_structure()
    mask = arr[0].atom_name == atom_name
    coords = arr.coord[:, mask, :].astype(np.float64)
    meta_atoms = arr[0][mask]
    chain_ids = np.array(meta_atoms.chain_id, dtype=str)
    res_ids = np.array(meta_atoms.res_id, dtype=int)
    res_names = np.array(meta_atoms.res_name, dtype=str)
    return coords, chain_ids, res_ids, res_names


def align_trajectory(coords: np.ndarray, ref_idx: int = 0):
    """Kabsch-align every frame in (T, N, 3) to frame ref_idx (and then to mean)."""
    ref = coords[ref_idx]
    aligned = np.empty_like(coords)
    for t in range(coords.shape[0]):
        aligned[t] = kabsch_align(coords[t], ref)
    mean_struct = aligned.mean(axis=0)
    aligned2 = np.empty_like(coords)
    for t in range(coords.shape[0]):
        aligned2[t] = kabsch_align(aligned[t], mean_struct)
    return aligned2


def rmsd(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=-1))))


def pearsonr(x: np.ndarray, y: np.ndarray) -> float:
    x0 = x - x.mean()
    y0 = y - y.mean()
    denom = np.linalg.norm(x0) * np.linalg.norm(y0)
    if denom == 0:
        return 0.0
    return float(np.dot(x0, y0) / denom)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    v1 = a.reshape(-1)
    v2 = b.reshape(-1)
    denom = np.linalg.norm(v1) * np.linalg.norm(v2)
    if denom == 0:
        return 0.0
    return float(np.dot(v1, v2) / denom)


def analyze_latent_consistency():
    z_atom = np.load(ATOM_DIR / "z.npy")
    z_cg = np.load(CG_DIR / "z.npy")
    z_ref = np.load(REF_DIR / "z.npy")

    pcas = {}
    for name, z in [("atom", z_atom), ("cg", z_cg), ("ref", z_ref)]:
        p = PCA(n_components=3, random_state=0)
        proj = p.fit_transform(z)
        pcas[name] = {
            "proj": proj,
            "explained_variance_ratio": [float(x) for x in p.explained_variance_ratio_],
        }

    pairs = [("atom", "cg"), ("atom", "ref"), ("cg", "ref")]
    corr_summary = {}
    for a, b in pairs:
        mat = np.zeros((3, 3))
        for i in range(3):
            for j in range(3):
                mat[i, j] = pearsonr(pcas[a]["proj"][:, i], pcas[b]["proj"][:, j])
        # Canonical correlation / linear R^2 from top-3 PCs of a -> PC1 of b
        X = pcas[a]["proj"]
        Xc = X - X.mean(axis=0)
        r2_pc1 = []
        for target_pc in range(3):
            y = pcas[b]["proj"][:, target_pc]
            y = y - y.mean()
            beta, *_ = np.linalg.lstsq(Xc, y, rcond=None)
            pred = Xc @ beta
            r2 = 1.0 - np.sum((y - pred) ** 2) / np.sum(y ** 2)
            r2_pc1.append(float(r2))
        corr_summary[f"{a}_vs_{b}"] = {
            "pc_pearson_matrix": mat.tolist(),
            "abs_diag": [float(abs(mat[i, i])) for i in range(3)],
            "top3_linear_r2_for_target_pcs": r2_pc1,
        }

    return {
        "n_particles": int(z_atom.shape[0]),
        "z_dim": int(z_atom.shape[1]),
        "explained_variance_ratio": {k: v["explained_variance_ratio"] for k, v in pcas.items()},
        "pairwise": corr_summary,
    }


def analyze_pca_trajectories():
    models = {
        "atom": (ATOM_DIR, "CA"),
        "cg": (CG_DIR, "BB"),
        "ref": (REF_DIR, "CA"),
    }

    trajs = {}
    meta = None
    for name, (d, aname) in models.items():
        trajs[name] = {}
        for pc in [1, 2, 3]:
            coords, chain_ids, res_ids, res_names = load_backbone_traj(d / f"pca-{pc}.pdb", aname)
            if meta is None:
                meta = (chain_ids, res_ids, res_names)
            aligned = align_trajectory(coords, ref_idx=0)
            disp_vec = aligned[-1] - aligned[0]  # (N, 3)
            disp_mag = np.linalg.norm(disp_vec, axis=-1)  # (N,)
            mean_struct = aligned.mean(axis=0)
            msd = np.mean(np.sum((aligned - mean_struct[None, :, :]) ** 2, axis=-1), axis=0)
            rmsf = np.sqrt(msd)
            frame_rmsd_from_0 = [rmsd(aligned[t], aligned[0]) for t in range(aligned.shape[0])]
            trajs[name][f"pca-{pc}"] = {
                "aligned": aligned,
                "disp_vec": disp_vec,
                "disp_mag": disp_mag,
                "msd": msd,
                "rmsf": rmsf,
                "end_to_end_rmsd": rmsd(aligned[-1], aligned[0]),
                "frame_rmsd_from_0": frame_rmsd_from_0,
            }

    # Align atom, cg, ref mean structures of pca-1 to the same coordinate frame before comparing 3D vectors
    ref_mean = trajs["ref"]["pca-1"]["aligned"].mean(axis=0)
    for name in ["atom", "cg", "ref"]:
        for pc in [1, 2, 3]:
            cur = trajs[name][f"pca-{pc}"]["aligned"]
            # Align frame 0 to ref_mean, apply same rotation to all frames
            c_cur = cur[0].mean(axis=0)
            c_tgt = ref_mean.mean(axis=0)
            H = (cur[0] - c_cur).T @ (ref_mean - c_tgt)
            U, _, Vt = np.linalg.svd(H)
            d = np.sign(np.linalg.det(Vt.T @ U.T))
            R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
            rot_aligned = (cur - c_cur) @ R.T + c_tgt
            trajs[name][f"pca-{pc}"]["aligned_common"] = rot_aligned
            trajs[name][f"pca-{pc}"]["disp_vec_common"] = rot_aligned[-1] - rot_aligned[0]

    # Pairwise consistency metrics
    pairs = [("atom", "cg"), ("atom", "ref"), ("cg", "ref")]
    consistency = {}
    for a, b in pairs:
        cos_mat = np.zeros((3, 3))
        mag_corr_mat = np.zeros((3, 3))
        rmsf_corr_mat = np.zeros((3, 3))
        for i in range(3):
            for j in range(3):
                va = trajs[a][f"pca-{i+1}"]["disp_vec_common"]
                vb = trajs[b][f"pca-{j+1}"]["disp_vec_common"]
                cos_mat[i, j] = cosine_sim(va, vb)
                mag_corr_mat[i, j] = pearsonr(
                    trajs[a][f"pca-{i+1}"]["disp_mag"],
                    trajs[b][f"pca-{j+1}"]["disp_mag"],
                )
                rmsf_corr_mat[i, j] = pearsonr(
                    trajs[a][f"pca-{i+1}"]["rmsf"],
                    trajs[b][f"pca-{j+1}"]["rmsf"],
                )
        consistency[f"{a}_vs_{b}"] = {
            "disp_vec_cosine_matrix": cos_mat.tolist(),
            "disp_mag_pearson_matrix": mag_corr_mat.tolist(),
            "rmsf_pearson_matrix": rmsf_corr_mat.tolist(),
        }

    # Summary spans
    spans = {
        name: {
            f"pca-{pc}": {
                "end_to_end_rmsd_A": round(trajs[name][f"pca-{pc}"]["end_to_end_rmsd"], 3),
                "max_res_disp_A": round(float(trajs[name][f"pca-{pc}"]["disp_mag"].max()), 3),
                "mean_res_rmsf_A": round(float(trajs[name][f"pca-{pc}"]["rmsf"].mean()), 3),
                "frame_rmsd_from_0": [round(x, 3) for x in trajs[name][f"pca-{pc}"]["frame_rmsd_from_0"]],
            }
            for pc in [1, 2, 3]
        }
        for name in ["atom", "cg", "ref"]
    }

    return trajs, meta, consistency, spans


def analyze_local_motion(trajs, meta):
    """Step 3: Per-chain, per-residue global MSD/RMSF, per-chain internal flexibility, and sliding-window hinge MSD."""
    chain_ids, res_ids, res_names = meta
    unique_chains = list(dict.fromkeys(chain_ids))

    # Combine pca-1..3 (30 frames) or evaluate primarily on pca-1 + combined pca-1..3 for both atom and cg
    results = {}
    for model_name in ["atom", "cg", "ref"]:
        # Stack pca-1, pca-2, pca-3 into common aligned frame (30 frames)
        all_frames = np.concatenate(
            [trajs[model_name][f"pca-{pc}"]["aligned_common"] for pc in [1, 2, 3]],
            axis=0,
        )
        all_frames = align_trajectory(all_frames, ref_idx=0)
        mean_all = all_frames.mean(axis=0)
        msd_all = np.mean(np.sum((all_frames - mean_all[None, :, :]) ** 2, axis=-1), axis=0)
        rmsf_all = np.sqrt(msd_all)

        # Also PC1-only metrics
        pc1_frames = trajs[model_name]["pca-1"]["aligned"]
        pc1_msd = trajs[model_name]["pca-1"]["msd"]
        pc1_rmsf = trajs[model_name]["pca-1"]["rmsf"]
        pc1_disp = trajs[model_name]["pca-1"]["disp_mag"]

        # Per-chain internal RMSF (aligning each chain onto itself across 30 frames) vs global-aligned RMSF
        chain_stats = []
        internal_rmsf_all = np.zeros_like(rmsf_all)
        for ch in unique_chains:
            idx = np.where(chain_ids == ch)[0]
            ch_coords = all_frames[:, idx, :]
            ch_aligned = align_trajectory(ch_coords, ref_idx=0)
            ch_mean = ch_aligned.mean(axis=0)
            ch_int_msd = np.mean(np.sum((ch_aligned - ch_mean[None, :, :]) ** 2, axis=-1), axis=0)
            ch_int_rmsf = np.sqrt(ch_int_msd)
            internal_rmsf_all[idx] = ch_int_rmsf

            # Center-of-mass displacement along PC1
            com_pc1 = pc1_frames[:, idx, :].mean(axis=1)  # (10, 3)
            com_span = float(np.linalg.norm(com_pc1[-1] - com_pc1[0]))

            chain_stats.append({
                "chain": ch,
                "n_res": int(len(idx)),
                "res_range": f"{int(res_ids[idx].min())}-{int(res_ids[idx].max())}",
                "pc1_mean_msd_A2": round(float(pc1_msd[idx].mean()), 3),
                "pc1_max_msd_A2": round(float(pc1_msd[idx].max()), 3),
                "pc1_mean_rmsf_A": round(float(pc1_rmsf[idx].mean()), 3),
                "pc1_max_disp_A": round(float(pc1_disp[idx].max()), 3),
                "pc1_com_disp_A": round(com_span, 3),
                "pca123_mean_msd_A2": round(float(msd_all[idx].mean()), 3),
                "pca123_mean_rmsf_A": round(float(rmsf_all[idx].mean()), 3),
                "internal_mean_rmsf_A": round(float(ch_int_rmsf.mean()), 3),
                "internal_max_rmsf_A": round(float(ch_int_rmsf.max()), 3),
            })

        # Sliding-window (15-residue) local internal MSD within each chain:
        # aligns each 15-res window onto itself to detect local hinge bending!
        hinge_peaks = []
        win = 15
        for ch in unique_chains:
            idx = np.where(chain_ids == ch)[0]
            if len(idx) < win:
                continue
            best_val = -1.0
            best_range = None
            for s in range(0, len(idx) - win + 1):
                w_idx = idx[s:s + win]
                w_coords = align_trajectory(all_frames[:, w_idx, :], ref_idx=0)
                w_mean = w_coords.mean(axis=0)
                w_msd = float(np.mean(np.sum((w_coords - w_mean[None, :, :]) ** 2, axis=-1)))
                if w_msd > best_val:
                    best_val = w_msd
                    best_range = (int(res_ids[w_idx[0]]), int(res_ids[w_idx[-1]]))
            hinge_peaks.append({
                "chain": ch,
                "best_15res_window": f"{best_range[0]}-{best_range[1]}",
                "local_window_msd_A2": round(best_val, 3),
            })

        # High-mobility residues (top 10% and top 20% by pca123 MSD, plus > 15 A^2 threshold)
        # Also contiguous segments where global MSD >= 16 A^2 (RMSF >= 4 A) on PC1 or PCA123
        results[model_name] = {
            "chain_stats": chain_stats,
            "hinge_peaks": hinge_peaks,
            "msd_all": msd_all,
            "rmsf_all": rmsf_all,
            "internal_rmsf_all": internal_rmsf_all,
            "pc1_msd": pc1_msd,
            "pc1_rmsf": pc1_rmsf,
            "pc1_disp": pc1_disp,
        }

    return results


def find_high_mobility_segments(chain_ids, res_ids, metric, threshold):
    """Group contiguous residues above threshold into segments."""
    segments = []
    unique_chains = list(dict.fromkeys(chain_ids))
    for ch in unique_chains:
        idx = np.where(chain_ids == ch)[0]
        vals = metric[idx]
        rids = res_ids[idx]
        in_seg = False
        start_i = None
        for k in range(len(idx)):
            if vals[k] >= threshold and not in_seg:
                in_seg = True
                start_i = k
            elif vals[k] < threshold and in_seg:
                in_seg = False
                seg_vals = vals[start_i:k]
                if k - start_i >= 5:
                    segments.append({
                        "chain": ch,
                        "res_start": int(rids[start_i]),
                        "res_end": int(rids[k - 1]),
                        "n_res": int(k - start_i),
                        "mean_val": round(float(seg_vals.mean()), 2),
                        "max_val": round(float(seg_vals.max()), 2),
                    })
        if in_seg:
            seg_vals = vals[start_i:]
            if len(idx) - start_i >= 5:
                segments.append({
                    "chain": ch,
                    "res_start": int(rids[start_i]),
                    "res_end": int(rids[-1]),
                    "n_res": int(len(idx) - start_i),
                    "mean_val": round(float(seg_vals.mean()), 2),
                    "max_val": round(float(seg_vals.max()), 2),
                })
    return segments


def plot_summary(trajs, meta, local_res):
    chain_ids, res_ids, _ = meta
    unique_chains = list(dict.fromkeys(chain_ids))

    # 1. Per-residue PC1 RMSF comparison across atom, cg, ref (protomer 1: A-I)
    p1_chains = ["A", "B", "C", "D", "E", "F", "G", "H", "I"]
    p1_mask = np.isin(chain_ids, p1_chains)
    x = np.arange(p1_mask.sum())

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    for name, color, ls in [("ref", "black", "-"), ("atom", "#1f77b4", "-"), ("cg", "#d62728", "--")]:
        axes[0].plot(x, trajs[name]["pca-1"]["rmsf"][p1_mask], label=name, color=color, linestyle=ls, linewidth=1.2, alpha=0.85)
        axes[1].plot(x, local_res[name]["rmsf_all"][p1_mask], label=name, color=color, linestyle=ls, linewidth=1.2, alpha=0.85)

    # Chain boundary markers
    offset = 0
    ticks, labels = [], []
    for ch in p1_chains:
        n = int((chain_ids == ch).sum())
        ticks.append(offset + n / 2)
        labels.append(f"{ch} ({n})")
        if offset > 0:
            axes[0].axvline(offset, color="gray", linestyle=":", alpha=0.5)
            axes[1].axvline(offset, color="gray", linestyle=":", alpha=0.5)
        offset += n

    axes[0].set_ylabel("PC1 Global-Aligned RMSF (Å)")
    axes[0].set_title("EMPIAR-10177 Protomer 1 (Chains A-I) Consistency: Residue-level vs Bead-level vs Reference")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].set_ylabel("PCA1-3 Combined RMSF (Å)")
    axes[1].set_xticks(ticks)
    axes[1].set_xticklabels(labels)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "step2_3_protomer1_rmsf_comparison.png", dpi=200)
    plt.close()

    # 2. Chain-level bar plot of PC1 MSD across all 27 chains (atom vs cg vs ref)
    fig, ax = plt.subplots(figsize=(15, 5))
    idx_ch = np.arange(len(unique_chains))
    width = 0.27
    for k, (name, color) in enumerate([("ref", "#444444"), ("atom", "#1f77b4"), ("cg", "#d62728")]):
        vals = [c["pc1_mean_msd_A2"] for c in local_res[name]["chain_stats"]]
        ax.bar(idx_ch + (k - 1) * width, vals, width=width, label=name, color=color, alpha=0.85)
    ax.set_xticks(idx_ch)
    ax.set_xticklabels(unique_chains)
    ax.set_xlabel("Chain ID (Protomer 1: A-I | Protomer 2: J-R | Protomer 3: S-a)")
    ax.set_ylabel("PC1 Mean MSD (Å²)")
    ax.set_title("Per-Chain Mean MSD along PC1 across Residue-level, Bead-level, and Reference")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "step3_chain_msd_barplot.png", dpi=200)
    plt.close()


def main():
    global OUT_DIR
    parser = argparse.ArgumentParser(description="Analyze EMPIAR-10177 motion (guarded)")
    parser.add_argument("--out-dir", default=None, help="Required isolated output directory (protected default disabled)")
    parser.add_argument("--repo-root", default=None, help="Repository root override")
    args = parser.parse_args()

    repo_root = get_repo_root(args.repo_root)
    out_dir = require_out_path_or_exit(args.out_dir, "--out-dir", "analyze_10177_motion.py")
    enforce_safe_write_targets([out_dir], repo_root=repo_root)
    if np is None or pdb is None or PCA is None or plt is None:
        sys.exit("ERROR: numpy, biotite, scikit-learn, matplotlib are required to execute analyze_10177_motion.py")
    OUT_DIR = out_dir
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    latent = analyze_latent_consistency()
    trajs, meta, consistency, spans = analyze_pca_trajectories()
    local_res = analyze_local_motion(trajs, meta)

    chain_ids, res_ids, _ = meta
    # Check inter-chain distance changes in protomer 1 to characterize opening/closing explicitly
    p1_chains = ["A", "B", "C", "D", "E", "F", "G", "H", "I"]
    p1_dist_changes = {}
    for model_name in ["atom", "cg", "ref"]:
        pc1 = trajs[model_name]["pca-1"]["aligned"]
        coms_0 = {ch: pc1[0, chain_ids == ch, :].mean(axis=0) for ch in p1_chains}
        coms_9 = {ch: pc1[-1, chain_ids == ch, :].mean(axis=0) for ch in p1_chains}
        changes = []
        for i in range(len(p1_chains)):
            for j in range(i + 1, len(p1_chains)):
                c1, c2 = p1_chains[i], p1_chains[j]
                d0 = float(np.linalg.norm(coms_0[c1] - coms_0[c2]))
                d9 = float(np.linalg.norm(coms_9[c1] - coms_9[c2]))
                changes.append({
                    "pair": f"{c1}-{c2}",
                    "d_frame1_A": round(d0, 2),
                    "d_frame10_A": round(d9, 2),
                    "delta_d_A": round(d9 - d0, 2),
                    "abs_delta_A": round(abs(d9 - d0), 2),
                })
        changes.sort(key=lambda x: x["abs_delta_A"], reverse=True)
        p1_dist_changes[model_name] = changes[:12]

    # Identify high-mobility segments (PC1 RMSF >= 3.0 A -> MSD >= 9.0 A^2, and >= 4.0 A -> MSD >= 16.0 A^2)
    segments = {
        "atom_pc1_msd_ge_9": find_high_mobility_segments(chain_ids, res_ids, local_res["atom"]["pc1_msd"], 9.0),
        "cg_pc1_msd_ge_9": find_high_mobility_segments(chain_ids, res_ids, local_res["cg"]["pc1_msd"], 9.0),
        "atom_pca123_msd_ge_9": find_high_mobility_segments(chain_ids, res_ids, local_res["atom"]["msd_all"], 9.0),
        "cg_pca123_msd_ge_9": find_high_mobility_segments(chain_ids, res_ids, local_res["cg"]["msd_all"], 9.0),
    }

    plot_summary(trajs, meta, local_res)

    # Save JSON (excluding huge arrays)
    summary = {
        "latent_consistency": latent,
        "pca_spans": spans,
        "pca_consistency": consistency,
        "chain_stats": {k: v["chain_stats"] for k, v in local_res.items()},
        "hinge_peaks": {k: v["hinge_peaks"] for k, v in local_res.items()},
        "protomer1_top_interchain_dist_changes": p1_dist_changes,
        "high_mobility_segments": segments,
    }
    with open(OUT_DIR / "motion_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("=== LATENT CONSISTENCY (|r| on PC1..3) ===")
    for k, v in latent["pairwise"].items():
        print(k, "abs_diag:", [round(x, 4) for x in v["abs_diag"]], "R2:", [round(x, 4) for x in v["top3_linear_r2_for_target_pcs"]])

    print("\n=== PCA SPANS (end-to-end RMSD in A) ===")
    for k, v in spans.items():
        print(k, {pc: d["end_to_end_rmsd_A"] for pc, d in v.items()})

    print("\n=== PCA-1..3 CONSISTENCY (atom vs cg, atom vs ref, cg vs ref) ===")
    for k, v in consistency.items():
        print(f"-- {k} --")
        print("  disp_vec_cos diag:", [round(v["disp_vec_cosine_matrix"][i][i], 4) for i in range(3)])
        print("  disp_mag_r   diag:", [round(v["disp_mag_pearson_matrix"][i][i], 4) for i in range(3)])
        print("  rmsf_r       diag:", [round(v["rmsf_pearson_matrix"][i][i], 4) for i in range(3)])

    unique_chains = list(dict.fromkeys(chain_ids))
    print("\n=== PROTOMER 1 CHAIN STATS (atom vs cg) ===")
    atom_ch = {c["chain"]: c for c in local_res["atom"]["chain_stats"]}
    cg_ch = {c["chain"]: c for c in local_res["cg"]["chain_stats"]}
    for ch in unique_chains[:9]:
        a, g = atom_ch[ch], cg_ch[ch]
        print(f"Chain {ch} ({a['n_res']:3d} res, {a['res_range']:>7s}): "
              f"atom PC1_MSD={a['pc1_mean_msd_A2']:6.2f} (max {a['pc1_max_msd_A2']:6.2f}), "
              f"cg PC1_MSD={g['pc1_mean_msd_A2']:6.2f} (max {g['pc1_max_msd_A2']:6.2f}), "
              f"intRMSF={g['internal_mean_rmsf_A']:4.2f}")

    print("\n=== PROTOMER 1 TOP INTER-CHAIN COM DIST CHANGES (cg) ===")
    for item in p1_dist_changes["cg"][:8]:
        print(item)


if __name__ == "__main__":
    main()
