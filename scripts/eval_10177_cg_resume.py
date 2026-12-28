"""Quantitative evaluation of the 130-epoch CG resume run (10177/resume_0/0049_0048350)
against Residue-level (atom), external reference (ref), and 80-epoch CG (cg80).

Checks:
1. Latent space explained variance, cluster structure (any remaining L-shape outlier?).
2. PCA-1..3 and K-means (pred.pdb) spans, max residue displacement, Chain R sanity.
3. Displacement cosine similarity, RMSF Pearson r, per-chain MSD Spearman rho vs atom & ref.
4. Core region (Chains K+P+R) local self-aligned RMSD and P-R / K-R interface opening.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

try:
    import numpy as np
    import biotite.structure.io.pdb as pdb
    from scipy.stats import spearmanr
    from sklearn.decomposition import PCA
except ImportError:
    np = pdb = spearmanr = PCA = None  # type: ignore[assignment]

sys.path.insert(0, str(Path(__file__).resolve().parent / "repro"))
from paths import enforce_safe_write_targets, get_external_paths, get_repo_root, require_out_path_or_exit

ATOM_DIR = Path("10177/atom_10177_local_0/0049_0048350")
REF_DIR = get_external_paths()["shared_processed_dir"] / "train_atom"
CG80_DIR = Path("10177/cg_10177_local_0/0079_0077360")
CG130_DIR = Path("10177/resume_0/0049_0048350")
OUT_JSON = None


def kabsch_align(mobile: np.ndarray, target: np.ndarray) -> np.ndarray:
    c_mob = mobile.mean(axis=0)
    c_tgt = target.mean(axis=0)
    P = mobile - c_mob
    Q = target - c_tgt
    U, _, Vt = np.linalg.svd(P.T @ Q)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return P @ R.T + c_tgt


def align_traj(coords: np.ndarray) -> np.ndarray:
    ref = coords[0]
    al = np.array([kabsch_align(c, ref) for c in coords])
    mean_s = al.mean(axis=0)
    return np.array([kabsch_align(c, mean_s) for c in al])


def align_to_common(coords: np.ndarray, ref_struct: np.ndarray) -> np.ndarray:
    c0 = coords[0].mean(axis=0)
    ct = ref_struct.mean(axis=0)
    U, _, Vt = np.linalg.svd((coords[0] - c0).T @ (ref_struct - ct))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return (coords - c0) @ R.T + ct


def load_bb(pdb_path: Path, atom_name: str):
    arr = pdb.PDBFile.read(str(pdb_path)).get_structure()
    mask = arr[0].atom_name == atom_name
    coords = arr.coord[:, mask, :].astype(np.float64)
    meta = arr[0][mask]
    return coords, np.array(meta.chain_id, dtype=str), np.array(meta.res_id, dtype=int)


def rmsd(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=-1))))


def pearsonr(x: np.ndarray, y: np.ndarray) -> float:
    x0 = x - x.mean()
    y0 = y - y.mean()
    denom = np.linalg.norm(x0) * np.linalg.norm(y0)
    return float(np.dot(x0, y0) / denom) if denom > 0 else 0.0


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    v1, v2 = a.reshape(-1), b.reshape(-1)
    denom = np.linalg.norm(v1) * np.linalg.norm(v2)
    return float(np.dot(v1, v2) / denom) if denom > 0 else 0.0


def traj_metrics(coords: np.ndarray, ref_common: np.ndarray, chain_ids: np.ndarray):
    al = align_traj(coords)
    al_c = align_to_common(al, ref_common)
    disp_vec = al_c[-1] - al_c[0]
    disp_mag = np.linalg.norm(disp_vec, axis=-1)
    mean_s = al.mean(axis=0)
    msd = np.mean(np.sum((al - mean_s[None, :, :]) ** 2, axis=-1), axis=0)
    rmsf = np.sqrt(msd)
    step_rmsd = [round(rmsd(al[t], al[t - 1]), 3) for t in range(1, al.shape[0])]
    from0_rmsd = [round(rmsd(al[t], al[0]), 3) for t in range(al.shape[0])]

    # Per-chain mean MSD
    unique_chains = list(dict.fromkeys(chain_ids))
    ch_msd = np.array([float(msd[chain_ids == ch].mean()) for ch in unique_chains])
    r_mask = chain_ids == "R"
    r_max_disp = float(disp_mag[r_mask].max())
    r_mean_msd = float(msd[r_mask].mean())

    # Pairwise max RMSD across all frames (good for K-means unordered frames)
    T = al.shape[0]
    max_pair_rmsd = 0.0
    max_pair = (0, 0)
    for i in range(T):
        for j in range(i + 1, T):
            d = rmsd(al[i], al[j])
            if d > max_pair_rmsd:
                max_pair_rmsd = d
                max_pair = (i, j)

    # Local K+P+R self-aligned RMSD span
    kpr_mask = np.isin(chain_ids, ["K", "P", "R"])
    kpr_al = align_traj(coords[:, kpr_mask, :])
    kpr_e2e = rmsd(kpr_al[-1], kpr_al[0])
    kpr_max_pair = max(rmsd(kpr_al[i], kpr_al[j]) for i in range(T) for j in range(i + 1, T))

    return {
        "aligned": al,
        "aligned_common": al_c,
        "disp_vec": disp_vec,
        "disp_mag": disp_mag,
        "msd": msd,
        "rmsf": rmsf,
        "ch_msd": ch_msd,
        "summary": {
            "end_to_end_rmsd_A": round(rmsd(al[-1], al[0]), 3),
            "max_pair_rmsd_A": round(max_pair_rmsd, 3),
            "max_pair_frames_1based": [max_pair[0] + 1, max_pair[1] + 1],
            "max_res_disp_A": round(float(disp_mag.max()), 3),
            "chain_R_max_disp_A": round(r_max_disp, 3),
            "chain_R_mean_msd_A2": round(r_mean_msd, 3),
            "kpr_local_e2e_rmsd_A": round(kpr_e2e, 3),
            "kpr_local_max_pair_rmsd_A": round(kpr_max_pair, 3),
            "frame_rmsd_from_0": from0_rmsd,
            "step_rmsd": step_rmsd,
        },
    }


def main():
    global OUT_JSON
    parser = argparse.ArgumentParser(description="Evaluate EMPIAR-10177 CG 130ep resume run (guarded)")
    parser.add_argument("--out-json", default=None, help="Required isolated output JSON path (protected default disabled)")
    parser.add_argument("--repo-root", default=None, help="Repository root override")
    args = parser.parse_args()

    repo_root = get_repo_root(args.repo_root)
    out_json = require_out_path_or_exit(args.out_json, "--out-json", "eval_10177_cg_resume.py")
    enforce_safe_write_targets([out_json], repo_root=repo_root)
    if np is None or pdb is None or spearmanr is None or PCA is None:
        sys.exit("ERROR: numpy, biotite, scipy, scikit-learn are required to execute eval_10177_cg_resume.py")
    OUT_JSON = out_json
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    # 1. Latent space diagnostics
    z_atom = np.load(ATOM_DIR / "z.npy")
    z_ref = np.load(REF_DIR / "z.npy")
    z_cg80 = np.load(CG80_DIR / "z.npy")
    z_cg130 = np.load(CG130_DIR / "z.npy")

    latent_info = {}
    proj = {}
    for name, z in [("atom", z_atom), ("ref", z_ref), ("cg80", z_cg80), ("cg130", z_cg130)]:
        p = PCA(n_components=3, random_state=0)
        pr = p.fit_transform(z)
        proj[name] = pr
        q = np.percentile(pr[:, 0], [1, 5, 25, 50, 75, 95, 99])
        latent_info[name] = {
            "explained_var_ratio": [round(float(x), 4) for x in p.explained_variance_ratio_],
            "pc1_percentiles_1_5_25_50_75_95_99": [round(float(x), 3) for x in q],
            "pc1_std": round(float(pr[:, 0].std()), 3),
            "pc2_std": round(float(pr[:, 1].std()), 3),
        }

    latent_corr = {}
    for target in ["atom", "ref"]:
        mat = np.zeros((3, 3))
        for i in range(3):
            for j in range(3):
                mat[i, j] = pearsonr(proj["cg130"][:, i], proj[target][:, j])
        # Linear R^2 from cg130 top-3 PCs -> target PC1
        X = proj["cg130"] - proj["cg130"].mean(axis=0)
        y = proj[target][:, 0] - proj[target][:, 0].mean()
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        r2_pc1 = float(1.0 - np.sum((y - X @ beta) ** 2) / np.sum(y ** 2))
        latent_corr[f"cg130_vs_{target}"] = {
            "pc_pearson_matrix": np.round(mat, 4).tolist(),
            "top3_to_target_pc1_R2": round(r2_pc1, 4),
        }

    # 2. Trajectory analysis
    ref_pc1_coords, chain_ids, _ = load_bb(REF_DIR / "pca-1.pdb", "CA")
    ref_common = align_traj(ref_pc1_coords).mean(axis=0)

    atom_pc1 = traj_metrics(load_bb(ATOM_DIR / "pca-1.pdb", "CA")[0], ref_common, chain_ids)
    ref_pc1 = traj_metrics(ref_pc1_coords, ref_common, chain_ids)

    cg130_results = {}
    for fname in ["pca-1", "pca-2", "pca-3", "pred"]:
        coords = load_bb(CG130_DIR / f"{fname}.pdb", "BB")[0]
        m = traj_metrics(coords, ref_common, chain_ids)
        # Also evaluate frame 2..10 (drop f1) for pca-1 just in case
        cmp = {}
        for ref_name, ref_m in [("atom_pc1", atom_pc1), ("ref_pc1", ref_pc1)]:
            # For pred (unordered K-means), use max-pair vector for cosine
            if fname == "pred":
                i, j = m["summary"]["max_pair_frames_1based"]
                v = m["aligned_common"][j - 1] - m["aligned_common"][i - 1]
            else:
                v = m["disp_vec"]
            rho, _ = spearmanr(m["ch_msd"], ref_m["ch_msd"])
            cmp[f"vs_{ref_name}"] = {
                "abs_disp_cos": round(abs(cos_sim(v, ref_m["disp_vec"])), 4),
                "rmsf_pearson_r": round(pearsonr(m["rmsf"], ref_m["rmsf"]), 4),
                "chain_msd_spearman_rho": round(float(rho), 4),
            }
        cg130_results[fname] = {
            "summary": m["summary"],
            "consistency": cmp,
        }

    # Also check cg80 pca-2 for side-by-side comparison
    cg80_pc2 = traj_metrics(load_bb(CG80_DIR / "pca-2.pdb", "BB")[0], ref_common, chain_ids)
    cg80_pc2_cmp = {}
    for ref_name, ref_m in [("atom_pc1", atom_pc1), ("ref_pc1", ref_pc1)]:
        rho, _ = spearmanr(cg80_pc2["ch_msd"], ref_m["ch_msd"])
        cg80_pc2_cmp[f"vs_{ref_name}"] = {
            "abs_disp_cos": round(abs(cos_sim(cg80_pc2["disp_vec"], ref_m["disp_vec"])), 4),
            "rmsf_pearson_r": round(pearsonr(cg80_pc2["rmsf"], ref_m["rmsf"]), 4),
            "chain_msd_spearman_rho": round(float(rho), 4),
        }

    out = {
        "latent_info": latent_info,
        "latent_corr": latent_corr,
        "atom_pc1_summary": atom_pc1["summary"],
        "ref_pc1_summary": ref_pc1["summary"],
        "cg80_pc2": {"summary": cg80_pc2["summary"], "consistency": cg80_pc2_cmp},
        "cg130": cg130_results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)

    print("=== LATENT EXPLAINED VARIANCE & PC1 QUANTILES ===")
    for k, v in latent_info.items():
        print(f"  {k:6s}: var={v['explained_var_ratio']}  pc1_q={v['pc1_percentiles_1_5_25_50_75_95_99']}")
    print("\n=== LATENT CORR (cg130 vs atom/ref) ===")
    for k, v in latent_corr.items():
        print(f"  {k}: R2(->PC1)={v['top3_to_target_pc1_R2']}  mat={v['pc_pearson_matrix']}")

    print("\n=== TRAJECTORY SUMMARY & CONSISTENCY ===")
    print("  atom_pc1:", atom_pc1["summary"]["end_to_end_rmsd_A"], "max_disp:", atom_pc1["summary"]["max_res_disp_A"],
          "R_max:", atom_pc1["summary"]["chain_R_max_disp_A"], "KPR_e2e:", atom_pc1["summary"]["kpr_local_e2e_rmsd_A"])
    print("  ref_pc1 :", ref_pc1["summary"]["end_to_end_rmsd_A"], "max_disp:", ref_pc1["summary"]["max_res_disp_A"],
          "R_max:", ref_pc1["summary"]["chain_R_max_disp_A"], "KPR_e2e:", ref_pc1["summary"]["kpr_local_e2e_rmsd_A"])
    print("  cg80_pc2:", cg80_pc2["summary"]["end_to_end_rmsd_A"], "max_disp:", cg80_pc2["summary"]["max_res_disp_A"],
          "R_max:", cg80_pc2["summary"]["chain_R_max_disp_A"], "KPR_e2e:", cg80_pc2["summary"]["kpr_local_e2e_rmsd_A"],
          "vs_atom:", cg80_pc2_cmp["vs_atom_pc1"])
    for fname in ["pca-1", "pca-2", "pca-3", "pred"]:
        s = cg130_results[fname]["summary"]
        c = cg130_results[fname]["consistency"]["vs_atom_pc1"]
        cr = cg130_results[fname]["consistency"]["vs_ref_pc1"]
        print(f"  cg130 {fname:5s}: e2e={s['end_to_end_rmsd_A']:5.2f} max_pair={s['max_pair_rmsd_A']:5.2f} "
              f"max_disp={s['max_res_disp_A']:5.2f} R_max={s['chain_R_max_disp_A']:5.2f} "
              f"KPR_e2e={s['kpr_local_e2e_rmsd_A']:5.2f} | vs_atom={c} | vs_ref={cr}")
        print(f"              from0={s['frame_rmsd_from_0']}")


if __name__ == "__main__":
    main()
