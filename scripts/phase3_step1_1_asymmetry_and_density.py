"""Phase 3 Step 1.1 (Part A): 27-chain trimer asymmetry, Cryo-EM density diagnosis,
and local density-fit verification for EMPIAR-10177 (AP-1:Arf1:tetherin-Nef).

Outputs under 10177/phase3/step1_1/:
  - asymmetry_and_density_summary.json : Complete quantitative diagnostics
  - trimer_protomer_comparison.csv     : Per-chain/per-protomer motion & density table
  - kpr_10frame_density_fit.csv        : Per-frame K+P+R local density & RSCC fit table
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

try:
    import biotite.structure.io.pdb as b_pdb
    import mrcfile
    import numpy as np
    from scipy.ndimage import map_coordinates
    from scipy.spatial.distance import cdist
except ImportError:
    b_pdb = mrcfile = np = map_coordinates = cdist = None  # type: ignore[assignment]

sys.path.insert(0, str(Path(__file__).resolve().parent / "repro"))
from paths import enforce_safe_write_targets, get_external_paths, get_repo_root, require_out_path_or_exit

_EXT = get_external_paths()
OUT_DIR = None
PDB_6CM9 = Path("data_10177/6cm9_C3_rename_clean_centered.pdb")
PDB_6CRI = _EXT["shared_meta_dir"] / "6cri_clean_centered.pdb"
STAR_PATH = Path("data_10177/dataset_trimer_61929_ptcls/preprocessed.star")
EMD_MRC = Path("data_10177/emd_7458_centered.mrc")
VOL_DIR = Path("10177/density_10177_local_1/0009_0077420")
ATOM_PC1_PDB = Path("10177/atom_10177_local_0/0049_0048350/pca-1.pdb")
REF_PC1_PDB = _EXT["shared_processed_dir"] / "train_atom/pca-1.pdb"
CG130_PC2_PDB = Path("10177/resume_0/0049_0048350/pca-2.pdb")
ALLATOM_DIR = Path("10177/local_backmap_RKP_cg130_pc2/allatom_clean")

PROTOMER_CHAINS = {
    "P1": ["A", "B", "C", "D", "E", "F", "G", "H", "I"],
    "P2": ["J", "K", "L", "M", "N", "O", "P", "Q", "R"],
    "P3": ["S", "T", "U", "V", "W", "X", "Y", "Z", "a"],
}
ROLES = ["Nef-pep", "Tetherin", "AP1-b1", "Arf1-b1", "AP1-g", "Arf1-g", "AP1-u1", "AP1-s1", "Nef-core"]
ROLE_BY_CHAIN = {
    ch: f"{pname}_{role}"
    for pname, chs in PROTOMER_CHAINS.items()
    for ch, role in zip(chs, ROLES)
}


def kabsch_align(mobile: np.ndarray, target: np.ndarray) -> Tuple[np.ndarray, float]:
    cm, ct = mobile.mean(axis=0), target.mean(axis=0)
    P, Q = mobile - cm, target - ct
    U, _, Vt = np.linalg.svd(P.T @ Q)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    aligned = P @ R.T + ct
    rmsd = float(np.sqrt(np.mean(np.sum((aligned - target) ** 2, axis=-1))))
    return aligned, rmsd


def align_traj(coords: np.ndarray, ref: np.ndarray) -> np.ndarray:
    al = np.stack([kabsch_align(coords[t], ref)[0] for t in range(coords.shape[0])], axis=0)
    mean_s = al.mean(axis=0)
    return np.stack([kabsch_align(al[t], mean_s)[0] for t in range(coords.shape[0])], axis=0)


def load_pdb_atoms(pdb_path: Path, atom_filter: str = "heavy") -> dict:
    """Parse single-model PDB atoms ('heavy', 'CA', or 'all')."""
    coords, chains, resids, resnames, anames = [], [], [], [], []
    with open(pdb_path, "r") as f:
        for line in f:
            if line.startswith("ENDMDL"):
                break
            if not line.startswith("ATOM"):
                continue
            aname = line[12:16].strip()
            rname = line[17:20].strip()
            ch = line[21]
            rid = int(line[22:26].strip())
            elem = line[76:78].strip() if len(line) >= 78 else ""
            if not elem:
                elem = "".join(c for c in aname if c.isalpha())[:1].upper()
            is_h = (elem == "H") or aname.startswith("H") or (
                len(aname) >= 2 and aname[0].isdigit() and aname[1] == "H"
            )
            if atom_filter == "heavy" and is_h:
                continue
            if atom_filter == "CA" and aname != "CA":
                continue
            coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            chains.append(ch)
            resids.append(rid)
            resnames.append(rname)
            anames.append(aname)
    return {
        "coords": np.asarray(coords, dtype=np.float64),
        "chains": np.asarray(chains, dtype="<U1"),
        "resids": np.asarray(resids, dtype=np.int32),
        "resnames": np.asarray(resnames, dtype="<U4"),
        "anames": np.asarray(anames, dtype="<U4"),
    }


def load_multimodel_backbone(pdb_path: Path, atom_name: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    f = b_pdb.PDBFile.read(str(pdb_path))
    arr = f.get_structure()
    m = arr[0].atom_name == atom_name
    return (
        arr.coord[:, m, :].astype(np.float64),
        np.array(arr[0].chain_id[m], dtype="<U1"),
        np.array(arr[0].res_id[m], dtype=np.int32),
    )


def open_mrc(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    with mrcfile.open(str(path), permissive=True) as m:
        data = np.array(m.data, dtype=np.float32)
        voxel = np.array([float(m.voxel_size.x), float(m.voxel_size.y), float(m.voxel_size.z)], dtype=np.float64)
        origin = np.array([float(m.header.origin.x), float(m.header.origin.y), float(m.header.origin.z)], dtype=np.float64)
    return data, voxel, origin


def sample_density(data: np.ndarray, voxel: np.ndarray, origin: np.ndarray, xyz: np.ndarray, order: str = "zyx") -> np.ndarray:
    """Trilinear interpolation of MRC density at Cartesian coordinates xyz."""
    idx_xyz = (xyz - origin[None, :]) / voxel[None, :]
    if order == "zyx":
        grid_coords = np.vstack([idx_xyz[:, 2], idx_xyz[:, 1], idx_xyz[:, 0]])
    else:
        grid_coords = np.vstack([idx_xyz[:, 0], idx_xyz[:, 1], idx_xyz[:, 2]])
    return map_coordinates(data, grid_coords, order=1, mode="constant", cval=0.0)


def local_rscc(
    data: np.ndarray,
    voxel: np.ndarray,
    origin: np.ndarray,
    xyz: np.ndarray,
    res_sigma_A: float = 2.5,
    mask_radius_A: float = 4.5,
) -> float:
    """Compute local Real-Space Correlation Coefficient (RSCC) between Gaussian-simulated
    atomic density and Cryo-EM map inside a local bounding box masked within mask_radius_A."""
    pad = mask_radius_A + 2.0 * res_sigma_A
    lo = np.floor((xyz.min(axis=0) - pad - origin) / voxel).astype(int)
    hi = np.ceil((xyz.max(axis=0) + pad - origin) / voxel).astype(int)
    nz, ny, nx = data.shape
    lo = np.maximum(lo, 0)
    hi = np.minimum(hi, np.array([nx - 1, ny - 1, nz - 1]))

    sub_exp = data[lo[2]:hi[2] + 1, lo[1]:hi[1] + 1, lo[0]:hi[0] + 1]
    gz = origin[2] + np.arange(lo[2], hi[2] + 1) * voxel[2]
    gy = origin[1] + np.arange(lo[1], hi[1] + 1) * voxel[1]
    gx = origin[0] + np.arange(lo[0], hi[0] + 1) * voxel[0]

    # Accumulate Gaussian density per atom onto local grid (fast separable stamp)
    sim = np.zeros_like(sub_exp, dtype=np.float64)
    mask = np.zeros_like(sub_exp, dtype=bool)
    cut_g = 3.0 * res_sigma_A
    inv2s2 = 1.0 / (2.0 * res_sigma_A * res_sigma_A)
    r_vox_g = np.ceil(cut_g / voxel).astype(int)
    r_vox_m = np.ceil(mask_radius_A / voxel).astype(int)
    snz, sny, snx = sim.shape

    for p in xyz:
        ix = int(round((p[0] - origin[0]) / voxel[0])) - lo[0]
        iy = int(round((p[1] - origin[1]) / voxel[1])) - lo[1]
        iz = int(round((p[2] - origin[2]) / voxel[2])) - lo[2]

        x0, x1 = max(0, ix - r_vox_g[0]), min(snx, ix + r_vox_g[0] + 1)
        y0, y1 = max(0, iy - r_vox_g[1]), min(sny, iy + r_vox_g[1] + 1)
        z0, z1 = max(0, iz - r_vox_g[2]), min(snz, iz + r_vox_g[2] + 1)
        if x0 >= x1 or y0 >= y1 or z0 >= z1:
            continue
        dx2 = (gx[x0:x1] - p[0]) ** 2
        dy2 = (gy[y0:y1] - p[1]) ** 2
        dz2 = (gz[z0:z1] - p[2]) ** 2
        d2 = dz2[:, None, None] + dy2[None, :, None] + dx2[None, None, :]
        sim[z0:z1, y0:y1, x0:x1] += np.exp(-d2 * inv2s2)

        mx0, mx1 = max(0, ix - r_vox_m[0]), min(snx, ix + r_vox_m[0] + 1)
        my0, my1 = max(0, iy - r_vox_m[1]), min(sny, iy + r_vox_m[1] + 1)
        mz0, mz1 = max(0, iz - r_vox_m[2]), min(snz, iz + r_vox_m[2] + 1)
        if mx0 < mx1 and my0 < my1 and mz0 < mz1:
            md2 = (
                (gz[mz0:mz1] - p[2])[:, None, None] ** 2
                + (gy[my0:my1] - p[1])[None, :, None] ** 2
                + (gx[mx0:mx1] - p[0])[None, None, :] ** 2
            )
            mask[mz0:mz1, my0:my1, mx0:mx1] |= (md2 <= mask_radius_A * mask_radius_A)

    v_exp = sub_exp[mask].astype(np.float64)
    v_sim = sim[mask].astype(np.float64)
    if v_exp.size < 10 or v_exp.std() < 1e-12 or v_sim.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(v_exp, v_sim)[0, 1])


def inspect_starfile(star_path: Path) -> dict:
    """Check particle count, uniqueness of image names (C3 symmetry expansion check),
    and Euler angle distribution in preprocessed.star."""
    cols = {}
    img_names = []
    rots, tilts, psis, classes = [], [], [], []
    with open(star_path, "r") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if s.startswith("_rln"):
                parts = s.split()
                cname = parts[0]
                cidx = int(parts[1].lstrip("#")) - 1
                cols[cname] = cidx
                continue
            if s.startswith("data_") or s.startswith("loop_"):
                continue
            parts = s.split()
            if len(parts) < len(cols):
                continue
            if "_rlnImageName" in cols:
                img_names.append(parts[cols["_rlnImageName"]])
            if "_rlnAngleRot" in cols:
                rots.append(float(parts[cols["_rlnAngleRot"]]))
            if "_rlnAngleTilt" in cols:
                tilts.append(float(parts[cols["_rlnAngleTilt"]]))
            if "_rlnAnglePsi" in cols:
                psis.append(float(parts[cols["_rlnAnglePsi"]]))
            if "_rlnClassNumber" in cols:
                classes.append(int(parts[cols["_rlnClassNumber"]]))

    rots_a = np.asarray(rots)
    tilts_a = np.asarray(tilts)
    psis_a = np.asarray(psis)
    # Check 3-fold angular sectors for Rot (-180..180)
    sec1 = int(((rots_a >= -180) & (rots_a < -60)).sum())
    sec2 = int(((rots_a >= -60) & (rots_a < 60)).sum())
    sec3 = int(((rots_a >= 60) & (rots_a <= 180)).sum())
    return {
        "n_rows": len(img_names),
        "n_unique_image_names": len(set(img_names)),
        "is_symmetry_expanded_duplicate_images": len(img_names) != len(set(img_names)),
        "rot_range_deg": [round(float(rots_a.min()), 2), round(float(rots_a.max()), 2)],
        "tilt_range_deg": [round(float(tilts_a.min()), 2), round(float(tilts_a.max()), 2)],
        "psi_range_deg": [round(float(psis_a.min()), 2), round(float(psis_a.max()), 2)],
        "rot_3fold_sector_counts": {"[-180,-60)": sec1, "[-60,60)": sec2, "[60,180]": sec3},
        "rot_sector_imbalance_max_over_min": round(max(sec1, sec2, sec3) / max(1, min(sec1, sec2, sec3)), 4),
        "unique_classes": sorted(set(classes)),
    }


def main():
    global OUT_DIR
    parser = argparse.ArgumentParser(description="Phase 3 Step 1.1 asymmetry and density analysis (guarded)")
    parser.add_argument("--out-dir", default=None, help="Required isolated output directory (protected default disabled)")
    parser.add_argument("--repo-root", default=None, help="Repository root override")
    args = parser.parse_args()

    repo_root = get_repo_root(args.repo_root)
    out_dir = require_out_path_or_exit(args.out_dir, "--out-dir", "phase3_step1_1_asymmetry_and_density.py")
    enforce_safe_write_targets(
        [
            out_dir,
            out_dir / "trimer_protomer_comparison.csv",
            out_dir / "kpr_10frame_density_fit.csv",
            out_dir / "asymmetry_and_density_summary.json",
        ],
        repo_root=repo_root,
    )
    if np is None or b_pdb is None or mrcfile is None:
        sys.exit("ERROR: biotite, mrcfile, numpy, scipy are required to execute phase3_step1_1_asymmetry_and_density.py")

    OUT_DIR = out_dir
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[1/5] Loading 6CM9 reference, trajectories, and verifying MRC axis order...")
    s6 = load_pdb_atoms(PDB_6CM9, "CA")
    s6_heavy = load_pdb_atoms(PDB_6CM9, "heavy")

    emd_data, emd_vox, emd_org = open_mrc(EMD_MRC)
    emd_std = float(emd_data.std())
    emd_mean = float(emd_data.mean())

    # Verify axis order unambiguously using 6CM9 heavy atoms
    d_zyx = sample_density(emd_data, emd_vox, emd_org, s6_heavy["coords"], order="zyx")
    d_xyz = sample_density(emd_data, emd_vox, emd_org, s6_heavy["coords"], order="xyz")
    axis_order = "zyx" if d_zyx.mean() >= d_xyz.mean() else "xyz"
    print(f"  EMD-7458 axis check: mean(zyx)={d_zyx.mean():.6f} vs mean(xyz)={d_xyz.mean():.6f} -> using '{axis_order}'")

    # 1. Check 6CM9 structural C3 symmetry across P1, P2, P3
    prot_res_info = {}
    prot_ca = {}
    for pname, chs in PROTOMER_CHAINS.items():
        m = np.isin(s6["chains"], chs)
        prot_ca[pname] = s6["coords"][m]
        per_ch = {}
        for ch, role in zip(chs, ROLES):
            mc = s6["chains"] == ch
            rids = s6["resids"][mc]
            per_ch[f"{ch}({role})"] = {
                "n_res": int(mc.sum()),
                "res_min": int(rids.min()),
                "res_max": int(rids.max()),
            }
        prot_res_info[pname] = {"total_res": int(m.sum()), "chains": per_ch}

    c3_symmetry_rmsd = {}
    for a, b in [("P1", "P2"), ("P1", "P3"), ("P2", "P3")]:
        _, rmsd = kabsch_align(prot_ca[a], prot_ca[b])
        c3_symmetry_rmsd[f"{a}_vs_{b}_CA_rmsd_A"] = round(rmsd, 4)

    # Also check 6CRI vs 6CM9 if present
    cri_comparison = None
    if PDB_6CRI.exists():
        s_cri = load_pdb_atoms(PDB_6CRI, "CA")
        if len(s_cri["coords"]) == len(s6["coords"]):
            _, glob_r = kabsch_align(s_cri["coords"], s6["coords"])
            per_prot_cri = {}
            for pname, chs in PROTOMER_CHAINS.items():
                m = np.isin(s6["chains"], chs)
                _, pr = kabsch_align(s_cri["coords"][m], s6["coords"][m])
                # Also direct unaligned shift after global alignment
                cri_al, _ = kabsch_align(s_cri["coords"], s6["coords"])
                disp = np.linalg.norm(cri_al[m] - s6["coords"][m], axis=-1)
                # Core 3-chain (Tetherin, u1, Nef)
                core_chs = [chs[1], chs[6], chs[8]]
                mc = np.isin(s6["chains"], core_chs)
                _, cr = kabsch_align(s_cri["coords"][mc], s6["coords"][mc])
                per_prot_cri[pname] = {
                    "protomer_internal_rmsd_A": round(pr, 3),
                    "core_3chain_internal_rmsd_A": round(cr, 3),
                    "global_aligned_mean_disp_A": round(float(disp.mean()), 3),
                    "global_aligned_max_disp_A": round(float(disp.max()), 3),
                }
            cri_comparison = {
                "pdb": str(PDB_6CRI),
                "global_CA_rmsd_vs_6CM9_A": round(glob_r, 3),
                "per_protomer": per_prot_cri,
            }

    # 2. Load 27-chain trajectories (atom_pc1, ref_pc1, cg130_pc2)
    print("[2/5] Analyzing 27-chain dynamics & EMD-7458 density across P1 / P2 / P3...")
    atom_pc1, ch_a, _ = load_multimodel_backbone(ATOM_PC1_PDB, "CA")
    ref_pc1, _, _ = load_multimodel_backbone(REF_PC1_PDB, "CA")
    cg130_pc2, ch_cg, _ = load_multimodel_backbone(CG130_PC2_PDB, "BB")
    assert np.array_equal(ch_a, s6["chains"]) and np.array_equal(ch_cg, s6["chains"])

    # Compute unaligned-to-MRC (native CryoDyna frame) vs global-aligned RMSFs
    # First verify whether atom_pc1 and cg130_pc2 are already in the exact EMD-7458 coordinate frame!
    atom_raw_dens = [float(sample_density(emd_data, emd_vox, emd_org, atom_pc1[t], axis_order).mean()) for t in range(10)]
    cg_raw_dens = [float(sample_density(emd_data, emd_vox, emd_org, cg130_pc2[t], axis_order).mean()) for t in range(10)]
    ref6_ca_dens = sample_density(emd_data, emd_vox, emd_org, s6["coords"], axis_order)

    # Align trajectories for motion MSD comparison
    trajs_al = {
        "atom_pc1": align_traj(atom_pc1, s6["coords"]),
        "ref_pc1": align_traj(ref_pc1, s6["coords"]),
        "cg130_pc2": align_traj(cg130_pc2, s6["coords"]),
    }
    rmsfs = {
        k: np.sqrt(np.mean(np.sum((v - v.mean(axis=0, keepdims=True)) ** 2, axis=-1), axis=0))
        for k, v in trajs_al.items()
    }

    # 3. Load 10 Volume Decoder dynamic MRC maps (vol_pca_1_000..009)
    print("[3/5] Loading 10 Volume Decoder dynamic maps (vol_pca_1_000..009.mrc)...")
    vol_frames = []
    vol_vox = vol_org = None
    for idx in range(10):
        vp = VOL_DIR / f"vol_pca_1_{idx:03d}.mrc"
        vd, vv, vo = open_mrc(vp)
        vol_frames.append(vd)
        vol_vox, vol_org = vv, vo
    vol_stack = np.stack(vol_frames, axis=0)  # (10, 256, 256, 256)
    vol_mean_map = vol_stack.mean(axis=0)
    vol_std_map = vol_stack.std(axis=0)
    vol_glob_std = float(vol_mean_map.std())

    # Check vol_pca_1 axis order with 6CM9
    vd_zyx = sample_density(vol_mean_map, vol_vox, vol_org, s6["coords"], order="zyx").mean()
    vd_xyz = sample_density(vol_mean_map, vol_vox, vol_org, s6["coords"], order="xyz").mean()
    vol_order = "zyx" if vd_zyx >= vd_xyz else "xyz"
    print(f"  Vol_pca_1 axis check: mean(zyx)={vd_zyx:.2e} vs mean(xyz)={vd_xyz:.2e} -> using '{vol_order}'")

    # Per-chain summary table (27 chains)
    emd_heavy_vals = sample_density(emd_data, emd_vox, emd_org, s6_heavy["coords"], axis_order)
    vol_mean_ca = sample_density(vol_mean_map, vol_vox, vol_org, s6["coords"], vol_order)
    vol_std_ca = sample_density(vol_std_map, vol_vox, vol_org, s6["coords"], vol_order)

    per_chain_rows = []
    for pname, chs in PROTOMER_CHAINS.items():
        for ch, role in zip(chs, ROLES):
            m_ca = s6["chains"] == ch
            m_hv = s6_heavy["chains"] == ch
            emd_v = emd_heavy_vals[m_hv]
            emd_ca = ref6_ca_dens[m_ca]
            # Per-frame vol_pca_1 density at 6CM9 static coords AND at moving atom_pc1 coords
            vol_static_per_f = [
                float(sample_density(vol_frames[t], vol_vox, vol_org, s6["coords"][m_ca], vol_order).mean())
                for t in range(10)
            ]
            vol_moving_per_f = [
                float(sample_density(vol_frames[t], vol_vox, vol_org, atom_pc1[t, m_ca], vol_order).mean())
                for t in range(10)
            ]
            rscc_emd = local_rscc(emd_data, emd_vox, emd_org, s6_heavy["coords"][m_hv], res_sigma_A=2.5, mask_radius_A=4.0)
            row = {
                "protomer": pname,
                "chain": ch,
                "role": role,
                "n_res": int(m_ca.sum()),
                "atom_pc1_msd_A2": round(float(np.mean(rmsfs["atom_pc1"][m_ca] ** 2)), 3),
                "ref_pc1_msd_A2": round(float(np.mean(rmsfs["ref_pc1"][m_ca] ** 2)), 3),
                "cg130_pc2_msd_A2": round(float(np.mean(rmsfs["cg130_pc2"][m_ca] ** 2)), 3),
                "emd7458_heavy_mean": round(float(emd_v.mean()), 6),
                "emd7458_heavy_median": round(float(np.median(emd_v)), 6),
                "emd7458_heavy_zscore_mean": round(float((emd_v.mean() - emd_mean) / emd_std), 3),
                "emd7458_frac_gt_2sigma": round(float((emd_v > emd_mean + 2.0 * emd_std).mean()), 4),
                "emd7458_frac_gt_3sigma": round(float((emd_v > emd_mean + 3.0 * emd_std).mean()), 4),
                "emd7458_local_rscc": round(rscc_emd, 4),
                "vol_pca1_mean_at_6cm9": round(float(vol_mean_ca[m_ca].mean()), 7),
                "vol_pca1_std_at_6cm9": round(float(vol_std_ca[m_ca].mean()), 7),
                "vol_pca1_cv_at_6cm9": round(float(vol_std_ca[m_ca].mean() / max(1e-12, abs(vol_mean_ca[m_ca].mean()))), 4),
                "vol_static_min_frame": round(min(vol_static_per_f), 7),
                "vol_static_max_frame": round(max(vol_static_per_f), 7),
                "vol_static_span_ratio": round((max(vol_static_per_f) - min(vol_static_per_f)) / max(1e-12, np.mean(vol_static_per_f)), 4),
                "vol_moving_mean_10f": round(float(np.mean(vol_moving_per_f)), 7),
                "vol_moving_min_frame": round(min(vol_moving_per_f), 7),
            }
            per_chain_rows.append(row)

    # Protomer-level aggregate summary (Full 9-chain & Core 3-chain Tetherin+u1+Nef)
    protomer_summary = {}
    for pname, chs in PROTOMER_CHAINS.items():
        sub_rows = [r for r in per_chain_rows if r["protomer"] == pname]
        core_chs = [chs[1], chs[6], chs[8]]  # Tetherin, AP1-u1, Nef-core
        m_full_ca = np.isin(s6["chains"], chs)
        m_core_ca = np.isin(s6["chains"], core_chs)
        m_full_hv = np.isin(s6_heavy["chains"], chs)
        m_core_hv = np.isin(s6_heavy["chains"], core_chs)
        m_nef_hv = s6_heavy["chains"] == chs[8]
        m_teth_hv = s6_heavy["chains"] == chs[1]
        m_u1_hv = s6_heavy["chains"] == chs[6]

        # Local self-aligned max pairwise RMSD of the 3-chain core across trajectories
        core_loc_rmsd = {}
        for tname, tr in trajs_al.items():
            sub_tr = align_traj(tr[:, m_core_ca, :], s6["coords"][m_core_ca])
            max_r = max(
                float(np.sqrt(np.mean(np.sum((sub_tr[i] - sub_tr[j]) ** 2, axis=-1))))
                for i in range(10) for j in range(i + 1, 10)
            )
            core_loc_rmsd[tname] = round(max_r, 3)

        # Pairwise core interface opening (u1-Nef, Tetherin-Nef, Tetherin-u1) in atom_pc1 & cg130_pc2
        pair_defs = [
            ("u1-Nef", chs[6], chs[8]),
            ("Tetherin-Nef", chs[1], chs[8]),
            ("Tetherin-u1", chs[1], chs[6]),
        ]
        pair_stats = {}
        for plabel, c1, c2 in pair_defs:
            m1, m2 = (s6["chains"] == c1), (s6["chains"] == c2)
            D0 = cdist(s6["coords"][m1], s6["coords"][m2])
            ci, cj = np.where(D0 < 10.0)
            i1, i2 = np.where(m1)[0][ci], np.where(m2)[0][cj]
            ps = {"chains": f"{c1}-{c2}", "n_ref_ca_contacts_10A": int(len(ci))}
            for tname, tr in trajs_al.items():
                d_f = np.linalg.norm(tr[:, i1, :] - tr[:, i2, :], axis=-1).mean(axis=1)
                ps[f"{tname}_min_A"] = round(float(d_f.min()), 2)
                ps[f"{tname}_max_A"] = round(float(d_f.max()), 2)
                ps[f"{tname}_span_A"] = round(float(d_f.max() - d_f.min()), 2)
            pair_stats[plabel] = ps

        protomer_summary[pname] = {
            "all_chains": chs,
            "core_3chains": core_chs,
            "full_9chain_emd7458_mean": round(float(emd_heavy_vals[m_full_hv].mean()), 6),
            "core_3chain_emd7458_mean": round(float(emd_heavy_vals[m_core_hv].mean()), 6),
            "Nef_emd7458_mean": round(float(emd_heavy_vals[m_nef_hv].mean()), 6),
            "Tetherin_emd7458_mean": round(float(emd_heavy_vals[m_teth_hv].mean()), 6),
            "AP1_u1_emd7458_mean": round(float(emd_heavy_vals[m_u1_hv].mean()), 6),
            "Nef_emd7458_local_rscc": round(local_rscc(emd_data, emd_vox, emd_org, s6_heavy["coords"][m_nef_hv]), 4),
            "core_3chain_emd7458_local_rscc": round(local_rscc(emd_data, emd_vox, emd_org, s6_heavy["coords"][m_core_hv]), 4),
            "full_9chain_atom_pc1_msd_A2": round(float(np.mean(rmsfs["atom_pc1"][m_full_ca] ** 2)), 3),
            "full_9chain_cg130_pc2_msd_A2": round(float(np.mean(rmsfs["cg130_pc2"][m_full_ca] ** 2)), 3),
            "core_3chain_local_max_rmsd_A": core_loc_rmsd,
            "core_3chain_vol_pca1_mean_at_6cm9": round(float(vol_mean_ca[m_core_ca].mean()), 7),
            "core_3chain_vol_pca1_std_at_6cm9": round(float(vol_std_ca[m_core_ca].mean()), 7),
            "Nef_vol_pca1_std_at_6cm9": round(float(vol_std_ca[s6["chains"] == chs[8]].mean()), 7),
            "core_interfaces": pair_stats,
        }

    # 4. Per-frame K+P+R local density fit (all-atom 10 frames + atom_pc1 + cg130_pc2)
    print("[4/5] Evaluating 10-frame K+P+R interface vs non-interface density fit...")
    # Identify native P-R / K-R / K-P interface residues in 6CM9 (heavy-atom dist < 4.5 A)
    m6_k = s6_heavy["chains"] == "K"
    m6_p = s6_heavy["chains"] == "P"
    m6_r = s6_heavy["chains"] == "R"
    iface_res_set = set()
    for mA, mB in [(m6_p, m6_r), (m6_k, m6_r), (m6_k, m6_p)]:
        D = cdist(s6_heavy["coords"][mA], s6_heavy["coords"][mB])
        ia, ib = np.where(D < 4.5)
        for idx in np.where(mA)[0][ia]:
            iface_res_set.add((str(s6_heavy["chains"][idx]), int(s6_heavy["resids"][idx])))
        for idx in np.where(mB)[0][ib]:
            iface_res_set.add((str(s6_heavy["chains"][idx]), int(s6_heavy["resids"][idx])))

    # Determine direction alignment between cg130_pc2 (10 frames) and atom_pc1 (10 frames) on K+P+R
    m_kpr_ca = np.isin(s6["chains"], ["K", "P", "R"])
    rmsd_mat = np.zeros((10, 10))
    for i in range(10):
        for j in range(10):
            # Direct Euclidean distance in native CryoDyna map coordinate frame!
            rmsd_mat[i, j] = float(np.sqrt(np.mean(np.sum((cg130_pc2[i, m_kpr_ca] - atom_pc1[j, m_kpr_ca]) ** 2, axis=-1))))

    kpr_fit_rows = []
    # Also evaluate 6CM9 K+P+R baseline
    m6_kpr_hv = np.isin(s6_heavy["chains"], ["K", "P", "R"])
    m6_kpr_iface = np.array(
        [(str(c), int(r)) in iface_res_set for c, r in zip(s6_heavy["chains"], s6_heavy["resids"])]
    ) & m6_kpr_hv
    m6_kpr_noniface = m6_kpr_hv & (~m6_kpr_iface)

    def eval_kpr_frame(label: str, xyz: np.ndarray, chs: np.ndarray, rids: np.ndarray, best_vol_idx: int) -> dict:
        is_if = np.array([(str(c), int(r)) in iface_res_set for c, r in zip(chs, rids)])
        is_non = ~is_if
        mK, mP, mR = (chs == "K"), (chs == "P"), (chs == "R")

        d_emd = sample_density(emd_data, emd_vox, emd_org, xyz, axis_order)
        d_vol_best = sample_density(vol_frames[best_vol_idx], vol_vox, vol_org, xyz, vol_order)
        # Also test all 10 vol_pca_1 frames to find highest RSCC / density vol frame
        vol_means = [float(sample_density(vol_frames[t], vol_vox, vol_org, xyz, vol_order).mean()) for t in range(10)]
        argmax_vol = int(np.argmax(vol_means))
        d_vol_arg = sample_density(vol_frames[argmax_vol], vol_vox, vol_org, xyz, vol_order)

        # RSCC against EMD-7458 and against matched vol_pca_1
        rscc_emd_all = local_rscc(emd_data, emd_vox, emd_org, xyz, res_sigma_A=2.5, mask_radius_A=4.0)
        rscc_emd_if = local_rscc(emd_data, emd_vox, emd_org, xyz[is_if], res_sigma_A=2.5, mask_radius_A=4.0)
        rscc_vol_matched = local_rscc(vol_frames[best_vol_idx], vol_vox, vol_org, xyz, res_sigma_A=3.0, mask_radius_A=4.5)
        rscc_vol_if = local_rscc(vol_frames[best_vol_idx], vol_vox, vol_org, xyz[is_if], res_sigma_A=3.0, mask_radius_A=4.5)
        rscc_vol_argmax = local_rscc(vol_frames[argmax_vol], vol_vox, vol_org, xyz, res_sigma_A=3.0, mask_radius_A=4.5)

        return {
            "frame": label,
            "matched_atom_vol_idx": best_vol_idx,
            "best_density_vol_idx": argmax_vol,
            "emd_mean_all": round(float(d_emd.mean()), 6),
            "emd_mean_iface": round(float(d_emd[is_if].mean()), 6),
            "emd_mean_noniface": round(float(d_emd[is_non].mean()), 6),
            "emd_mean_K": round(float(d_emd[mK].mean()), 6),
            "emd_mean_P": round(float(d_emd[mP].mean()), 6),
            "emd_mean_R": round(float(d_emd[mR].mean()), 6),
            "emd_frac_gt_2sigma_all": round(float((d_emd > emd_mean + 2.0 * emd_std).mean()), 4),
            "emd_frac_gt_2sigma_iface": round(float((d_emd[is_if] > emd_mean + 2.0 * emd_std).mean()), 4),
            "emd_rscc_all": round(rscc_emd_all, 4),
            "emd_rscc_iface": round(rscc_emd_if, 4),
            "vol_matched_mean_all": round(float(d_vol_best.mean()), 7),
            "vol_matched_mean_iface": round(float(d_vol_best[is_if].mean()), 7),
            "vol_matched_mean_noniface": round(float(d_vol_best[is_non].mean()), 7),
            "vol_matched_mean_R": round(float(d_vol_best[mR].mean()), 7),
            "vol_matched_frac_gt_1e5": round(float((d_vol_best > 1.0e-5).mean()), 4),
            "vol_matched_frac_gt_1e5_iface": round(float((d_vol_best[is_if] > 1.0e-5).mean()), 4),
            "vol_matched_rscc_all": round(rscc_vol_matched, 4),
            "vol_matched_rscc_iface": round(rscc_vol_if, 4),
            "vol_argmax_mean_all": round(float(d_vol_arg.mean()), 7),
            "vol_argmax_rscc_all": round(rscc_vol_argmax, 4),
        }

    # Baseline 6CM9 K+P+R (find closest vol frame)
    v6_means = [float(sample_density(vol_frames[t], vol_vox, vol_org, s6_heavy["coords"][m6_kpr_hv], vol_order).mean()) for t in range(10)]
    kpr_fit_rows.append(
        eval_kpr_frame(
            "6CM9_ref",
            s6_heavy["coords"][m6_kpr_hv],
            s6_heavy["chains"][m6_kpr_hv],
            s6_heavy["resids"][m6_kpr_hv],
            int(np.argmax(v6_means)),
        )
    )

    for fidx in range(1, 11):
        fp = ALLATOM_DIR / f"frame_{fidx:02d}_core_RKP_allatom.pdb"
        sf = load_pdb_atoms(fp, "heavy")
        closest_atom_idx = int(np.argmin(rmsd_mat[fidx - 1]))
        row = eval_kpr_frame(f"frame_{fidx:02d}", sf["coords"], sf["chains"], sf["resids"], closest_atom_idx)
        row["cg_vs_matched_atom_kpr_rmsd_A"] = round(float(rmsd_mat[fidx - 1, closest_atom_idx]), 3)
        kpr_fit_rows.append(row)

    # Also evaluate atom_pc1 K+P+R CA directly against vol_pca_1[t] (1-to-1 latent match!)
    atom_vol_1to1 = []
    for t in range(10):
        xyz_t = atom_pc1[t, m_kpr_ca]
        chs_t = s6["chains"][m_kpr_ca]
        rids_t = s6["resids"][m_kpr_ca]
        is_if = np.array([(str(c), int(r)) in iface_res_set for c, r in zip(chs_t, rids_t)])
        dv = sample_density(vol_frames[t], vol_vox, vol_org, xyz_t, vol_order)
        dv_r = dv[chs_t == "R"]
        dv_p = dv[chs_t == "P"]
        dv_k = dv[chs_t == "K"]
        rscc_t = local_rscc(vol_frames[t], vol_vox, vol_org, xyz_t, res_sigma_A=3.0, mask_radius_A=4.5)
        atom_vol_1to1.append({
            "atom_pc1_frame": t + 1,
            "vol_idx": t,
            "kpr_mean": round(float(dv.mean()), 7),
            "iface_mean": round(float(dv[is_if].mean()), 7),
            "K_mean": round(float(dv_k.mean()), 7),
            "P_mean": round(float(dv_p.mean()), 7),
            "R_mean": round(float(dv_r.mean()), 7),
            "frac_gt_1e5_all": round(float((dv > 1.0e-5).mean()), 4),
            "frac_gt_1e5_R": round(float((dv_r > 1.0e-5).mean()), 4),
            "rscc_kpr": round(rscc_t, 4),
        })

    # 5. Inspect STAR file
    print("[5/5] Inspecting preprocessed.star particle pose symmetry...")
    star_stats = inspect_starfile(STAR_PATH)

    # Save CSVs and JSON
    with open(OUT_DIR / "trimer_protomer_comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_chain_rows[0].keys()))
        w.writeheader()
        w.writerows(per_chain_rows)

    all_kpr_keys = list(dict.fromkeys(k for r in kpr_fit_rows for k in r.keys()))
    with open(OUT_DIR / "kpr_10frame_density_fit.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=all_kpr_keys)
        w.writeheader()
        w.writerows(kpr_fit_rows)

    summary = {
        "mrc_meta": {
            "emd_7458_shape": list(emd_data.shape),
            "emd_7458_voxel_A": [round(float(x), 4) for x in emd_vox],
            "emd_7458_mean": round(emd_mean, 7),
            "emd_7458_std": round(emd_std, 7),
            "emd_axis_order_verified": axis_order,
            "vol_pca1_shape": list(vol_mean_map.shape),
            "vol_pca1_voxel_A": [round(float(x), 4) for x in vol_vox],
            "vol_pca1_global_std": round(vol_glob_std, 7),
            "vol_axis_order_verified": vol_order,
        },
        "starfile_symmetry_audit": star_stats,
        "pdb_6cm9_c3_symmetry": {
            "protomer_residue_counts": {k: v["total_res"] for k, v in prot_res_info.items()},
            "pairwise_CA_rmsd": c3_symmetry_rmsd,
            "protomer_chain_details": prot_res_info,
        },
        "pdb_6cri_vs_6cm9": cri_comparison,
        "protomer_summary": protomer_summary,
        "per_chain_27": per_chain_rows,
        "cg130_vs_atom_pc1_kpr_native_rmsd_matrix_A": np.round(rmsd_mat, 2).tolist(),
        "atom_pc1_vs_vol_pca1_1to1_fit": atom_vol_1to1,
        "kpr_10frame_allatom_density_fit": kpr_fit_rows,
        "n_native_kpr_interface_residues": len(iface_res_set),
    }
    with open(OUT_DIR / "asymmetry_and_density_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== SUMMARY: 6CM9 C3 SYMMETRY ===")
    print("  Residues per protomer:", summary["pdb_6cm9_c3_symmetry"]["protomer_residue_counts"])
    print("  Pairwise CA RMSD:", c3_symmetry_rmsd)
    if cri_comparison:
        print("  6CRI vs 6CM9 global RMSD:", cri_comparison["global_CA_rmsd_vs_6CM9_A"], "Å")
        for p, v in cri_comparison["per_protomer"].items():
            print(f"    {p}: internal={v['protomer_internal_rmsd_A']} Å, core3={v['core_3chain_internal_rmsd_A']} Å, glob_disp={v['global_aligned_mean_disp_A']} Å")

    print("\n=== SUMMARY: STARFILE ===")
    print(" ", star_stats)

    print("\n=== SUMMARY: PROTOMER EMD-7458 DENSITY vs MOTION ===")
    for p in ["P1", "P2", "P3"]:
        s = protomer_summary[p]
        print(
            f"  {p} {s['core_3chains']}: EMD_full={s['full_9chain_emd7458_mean']:.5f}, "
            f"EMD_core3={s['core_3chain_emd7458_mean']:.5f} (Nef={s['Nef_emd7458_mean']:.5f}, Teth={s['Tetherin_emd7458_mean']:.5f}, u1={s['AP1_u1_emd7458_mean']:.5f}) | "
            f"Nef_RSCC={s['Nef_emd7458_local_rscc']:.3f} | "
            f"VolStd_Nef={s['Nef_vol_pca1_std_at_6cm9']:.2e} | "
            f"core3_locRMSD(atom/cg)={s['core_3chain_local_max_rmsd_A']['atom_pc1']}/{s['core_3chain_local_max_rmsd_A']['cg130_pc2']} Å"
        )

    print("\n=== SUMMARY: K+P+R 10-FRAME ALL-ATOM DENSITY FIT ===")
    for r in kpr_fit_rows:
        print(
            f"  {r['frame']:8s}: EMD(all/if/R)={r['emd_mean_all']:.5f}/{r['emd_mean_iface']:.5f}/{r['emd_mean_R']:.5f}, "
            f"EMD_RSCC(all/if)={r['emd_rscc_all']:.3f}/{r['emd_rscc_iface']:.3f} | "
            f"Vol[{r['matched_atom_vol_idx']}] mean={r['vol_matched_mean_all']:.2e}, >1e-5(all/if)={r['vol_matched_frac_gt_1e5']:.2%}/{r['vol_matched_frac_gt_1e5_iface']:.2%}, "
            f"RSCC(all/if)={r['vol_matched_rscc_all']:.3f}/{r['vol_matched_rscc_iface']:.3f}"
        )


if __name__ == "__main__":
    main()
