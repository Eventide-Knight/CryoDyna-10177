"""Track B Step 2: 10-frame geometric scan & box parameter solidification for EMPIAR-10177 (K+P+R).

Analyzes all 10 backmapped all-atom frames (10177/local_backmap_RKP_cg130_pc2/allatom_clean/):
  - Box 1 (Primary dynamic site): AP-1 u1 (Chain P) - Tetherin (Chain K) - HIV-1 Nef (Chain R)
    ternary interface around K:Y6/Y8/V11, R:W13/M20/E64-65/P72-78, and P:u1-CTD contact groove.
  - Box 2 (Secondary QC site): HIV-1 Nef (Chain R) SH3 RT-loop hydrophobic groove around F90/W113.

Outputs (all under 10177/trackb_prep/pockets/):
  - pocket_scan_summary.json  : Full quantitative evolution metrics across frames 01..10
  - box_configs.json          : Machine-readable per-frame Box 1 & Box 2 coordinates/sizes
  - box1_per_frame.csv        : Tabular per-frame Box 1 geometry & box coordinates
  - box2_per_frame.csv        : Tabular per-frame Box 2 geometry & box coordinates
  - trackb_step2_pocket_evolution.png : 4-panel summary plot
  - grid_vis/                 : Dummy-atom PDBs of detected cavities (frame 01, 05, 10) for ChimeraX
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy.ndimage import label
    from scipy.spatial import cKDTree
    from scipy.spatial.distance import cdist
except ImportError:
    matplotlib = plt = np = label = cKDTree = cdist = None  # type: ignore[assignment]

sys.path.insert(0, str(Path(__file__).resolve().parent / "repro"))
from paths import enforce_safe_write_targets, get_repo_root, require_out_path_or_exit

PDB_DIR = Path("10177/local_backmap_RKP_cg130_pc2/allatom_clean")
OUT_DIR = None
GRID_VIS_DIR = None

# Standard heavy-atom vdW radii (Bondi, Angstrom)
VDW_RADII = {
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "S": 1.80,
    "P": 1.80,
    "H": 1.20,
}

# Verified hotspot anchor definitions (3D-verified on local K+P+R all-atom frames)
# Note: R:W13/M20 (on N-terminal helix R:6-26) is 6.6 A from Box 2 (F90/W113) and 19-37 A from K:Y6/Y8,
# so it is tracked separately as a diagnostic rather than included in Box 1 center anchors.
BOX1_K_ANCHORS = {6, 8, 11}  # Y6, Y8, V11
BOX1_R_ANCHORS = {64, 65, 72, 73, 74, 75, 76, 77, 78}  # E64-65, P72-78 (true ternary P-K-R wall)
BOX1_R_NTERM_DIAG = {13, 20}  # W13, M20 (tracked for transparency; sits near Box 2)
BOX2_R_ANCHORS = {90, 113}  # F90, W113

PROBE_RADIUS = 1.40  # water/ligand heavy-atom accessibility probe (A)
GRID_STEP = 0.75     # 0.75 A grid resolution (voxel volume = 0.421875 A^3)

# 7 principal + body-diagonal ray directions for LIGSITE-style enclosure check
if np is not None:
    RAY_DIRS = np.array([
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 1, 1],
        [1, 1, -1],
        [1, -1, 1],
        [-1, 1, 1],
    ], dtype=np.float64)
    RAY_DIRS /= np.linalg.norm(RAY_DIRS, axis=1, keepdims=True)
else:
    RAY_DIRS = None


def parse_pdb_heavy_and_ca(pdb_path: Path) -> dict:
    """Parse heavy atoms and CA atoms from a clean backmapped PDB."""
    coords = []
    chains = []
    resids = []
    resnames = []
    anames = []
    elems = []
    vdws = []

    ca_coords = []
    ca_keys = []

    with open(pdb_path, "r") as f:
        for line in f:
            if not line.startswith("ATOM"):
                continue
            aname = line[12:16].strip()
            rname = line[17:20].strip()
            ch = line[21]
            rid = int(line[22:26].strip())
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            elem = line[76:78].strip() if len(line) >= 78 else ""
            if not elem:
                elem = "".join(c for c in aname if c.isalpha())[:1].upper()
            is_h = (elem == "H") or aname.startswith("H") or (
                len(aname) >= 2 and aname[0].isdigit() and aname[1] == "H"
            )
            if is_h:
                continue
            coords.append([x, y, z])
            chains.append(ch)
            resids.append(rid)
            resnames.append(rname)
            anames.append(aname)
            elems.append(elem)
            vdws.append(VDW_RADII.get(elem, 1.70))
            if aname == "CA":
                ca_coords.append([x, y, z])
                ca_keys.append((ch, rid, rname))

    return {
        "coords": np.asarray(coords, dtype=np.float64),
        "chains": np.asarray(chains, dtype="<U1"),
        "resids": np.asarray(resids, dtype=np.int32),
        "resnames": np.asarray(resnames, dtype="<U4"),
        "anames": np.asarray(anames, dtype="<U4"),
        "elems": np.asarray(elems, dtype="<U2"),
        "vdws": np.asarray(vdws, dtype=np.float64),
        "ca_coords": np.asarray(ca_coords, dtype=np.float64),
        "ca_keys": ca_keys,
    }


def kabsch_rmsd(mobile: np.ndarray, target: np.ndarray) -> float:
    cm, ct = mobile.mean(axis=0), target.mean(axis=0)
    P, Q = mobile - cm, target - ct
    U, _, Vt = np.linalg.svd(P.T @ Q)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    aligned = P @ R.T + ct
    return float(np.sqrt(np.mean(np.sum((aligned - target) ** 2, axis=-1))))


def select_mask(struct: dict, chain: str, resids: Set[int]) -> np.ndarray:
    return (struct["chains"] == chain) & np.isin(struct["resids"], list(resids))


def res_set_mask(struct: dict, res_set: Set[Tuple[str, int]]) -> np.ndarray:
    mask = np.zeros(len(struct["resids"]), dtype=bool)
    for ch, rid in res_set:
        mask |= (struct["chains"] == ch) & (struct["resids"] == rid)
    return mask


def min_dist_and_contacts(xyz1: np.ndarray, xyz2: np.ndarray) -> Tuple[float, float, int, int]:
    """Return (min_heavy_dist, centroid_dist, contacts_lt_4p5A, contacts_lt_6p0A)."""
    D = cdist(xyz1, xyz2)
    min_d = float(D.min())
    cen_d = float(np.linalg.norm(xyz1.mean(axis=0) - xyz2.mean(axis=0)))
    c45 = int((D < 4.5).sum())
    c60 = int((D < 6.0).sum())
    return min_d, cen_d, c45, c60


def compute_pocket_grid(
    struct: dict,
    center: np.ndarray,
    box_half: float,
    step: float = GRID_STEP,
    interfacial_chains: Tuple[Set[str], Set[str]] | None = None,
    min_enclosure_axes: int = 3,
    near_protein_cutoff: float = 6.5,
    interfacial_cutoff: float = 8.0,
) -> dict:
    """3D grid cavity analysis using exact heavy-atom vdW + probe radius & LIGSITE-style ray enclosure.

    Returns volumes (A^3), largest connected component volume, buried grid coordinates,
    interfacial cleft volume (if interfacial_chains provided), and lining residue/hydrophobic stats.
    """
    coords = struct["coords"]
    vdws = struct["vdws"]
    chains = struct["chains"]
    elems = struct["elems"]
    resids = struct["resids"]
    resnames = struct["resnames"]

    # Pre-filter protein atoms within box_half + 12 A for fast KD-tree queries
    local_mask = np.all(np.abs(coords - center[None, :]) <= (box_half + 12.0), axis=1)
    loc_xyz = coords[local_mask]
    loc_vdw = vdws[local_mask]
    loc_ch = chains[local_mask]
    loc_el = elems[local_mask]
    loc_rid = resids[local_mask]
    loc_rname = resnames[local_mask]

    tree_all = cKDTree(loc_xyz)

    # Build 3D grid inside [-box_half, +box_half]^3 around center
    n_side = int(round((2.0 * box_half) / step)) + 1
    lin = np.linspace(-box_half, box_half, n_side)
    gx, gy, gz = np.meshgrid(lin + center[0], lin + center[1], lin + center[2], indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    voxel_vol = step ** 3

    # Step 1: Identify solvent/ligand-accessible (free) grid points: dist to every atom >= vdw + PROBE_RADIUS
    # Conservative fast query with max_r = max(vdw) + PROBE_RADIUS = 3.20 A
    max_block_r = 1.80 + PROBE_RADIUS
    d_nearest, idx_nearest = tree_all.query(pts, k=1)
    maybe_free = d_nearest >= (1.50 + PROBE_RADIUS)

    # Exact per-atom vdW check on candidates where d_nearest < max_block_r
    free_mask = np.zeros(len(pts), dtype=bool)
    sure_free = d_nearest >= max_block_r
    free_mask[sure_free] = True
    border_idx = np.where(maybe_free & (~sure_free))[0]
    if len(border_idx) > 0:
        neigh_lists = tree_all.query_ball_point(pts[border_idx], r=max_block_r)
        for bi, nlist in zip(border_idx, neigh_lists):
            if not nlist:
                free_mask[bi] = True
            else:
                dists = np.linalg.norm(loc_xyz[nlist] - pts[bi], axis=1)
                if np.all(dists >= (loc_vdw[nlist] + PROBE_RADIUS)):
                    free_mask[bi] = True

    # Near-protein free points (potential surface/pocket points)
    near_free = free_mask & (d_nearest <= near_protein_cutoff)

    # Step 2: LIGSITE-style 7-axis ray enclosure check on near_free points
    # A ray axis counts as "enclosed" if protein atoms are encountered within [2.5, 11.0] A in BOTH +dir and -dir.
    near_idx = np.where(near_free)[0]
    enclosed_counts = np.zeros(len(near_idx), dtype=np.int32)
    if len(near_idx) > 0:
        cand_pts = pts[near_idx]
        # Sample points along +/- rays at 1.5 A steps from 2.5 to 10.5 A (6 steps each side)
        ray_ts = np.array([2.5, 4.0, 5.5, 7.0, 8.5, 10.0], dtype=np.float64)
        for rdir in RAY_DIRS:
            hit_pos = np.zeros(len(near_idx), dtype=bool)
            hit_neg = np.zeros(len(near_idx), dtype=bool)
            for t in ray_ts:
                if not np.all(hit_pos):
                    rem = ~hit_pos
                    dp, _ = tree_all.query(cand_pts[rem] + t * rdir[None, :], k=1)
                    hit_pos[rem] = dp <= 2.3
                if not np.all(hit_neg):
                    rem = ~hit_neg
                    dn, _ = tree_all.query(cand_pts[rem] - t * rdir[None, :], k=1)
                    hit_neg[rem] = dn <= 2.3
            enclosed_counts += (hit_pos & hit_neg).astype(np.int32)

    buried_mask = np.zeros(len(pts), dtype=bool)
    buried_mask[near_idx[enclosed_counts >= min_enclosure_axes]] = True

    # Connected components of buried_mask on the 3D grid (26-connectivity)
    buried_3d = buried_mask.reshape((n_side, n_side, n_side))
    labeled, n_comp = label(buried_3d, structure=np.ones((3, 3, 3), dtype=int))
    comp_sizes = []
    if n_comp > 0:
        counts = np.bincount(labeled.ravel())[1:]  # skip background 0
        comp_sizes = sorted([int(c) for c in counts], reverse=True)
        # Keep components with >= 25 voxels (~10.5 A^3) to filter tiny isolated noise
        valid_labels = np.where(counts >= 25)[0] + 1
        buried_clean_3d = np.isin(labeled, valid_labels)
        largest_label = int(np.argmax(counts) + 1)
        largest_3d = (labeled == largest_label)
    else:
        buried_clean_3d = buried_3d
        largest_3d = buried_3d

    buried_clean_pts = pts[buried_clean_3d.ravel()]
    largest_pts = pts[largest_3d.ravel()]

    # Step 3 (Optional): Interfacial cleft volume between two chain groups (e.g. R vs P+K)
    interfacial_pts = np.empty((0, 3), dtype=np.float64)
    interfacial_largest_vol = 0.0
    if interfacial_chains is not None:
        grpA, grpB = interfacial_chains
        mA = np.isin(loc_ch, list(grpA))
        mB = np.isin(loc_ch, list(grpB))
        if mA.any() and mB.any():
            treeA = cKDTree(loc_xyz[mA])
            treeB = cKDTree(loc_xyz[mB])
            dA, _ = treeA.query(pts, k=1)
            dB, _ = treeB.query(pts, k=1)
            cleft_mask = free_mask & (dA <= interfacial_cutoff) & (dB <= interfacial_cutoff)
            cleft_3d = cleft_mask.reshape((n_side, n_side, n_side))
            clab, cn = label(cleft_3d, structure=np.ones((3, 3, 3), dtype=int))
            if cn > 0:
                ccounts = np.bincount(clab.ravel())[1:]
                cvalid = np.where(ccounts >= 25)[0] + 1
                cleft_clean_3d = np.isin(clab, cvalid)
                interfacial_pts = pts[cleft_clean_3d.ravel()]
                interfacial_largest_vol = float(ccounts.max() * voxel_vol)

    # Step 4: Lining residues & hydrophobic wall fraction around the target cavity
    # Prefer interfacial_pts (if interfacial_chains set & non-empty) else buried_clean_pts
    ref_cav_pts = interfacial_pts if (interfacial_chains is not None and len(interfacial_pts) > 0) else buried_clean_pts
    lining_res = []
    apolar_frac = 0.0
    cav_centroid = center.copy()
    cav_span = np.zeros(3, dtype=np.float64)
    if len(ref_cav_pts) > 0:
        cav_centroid = ref_cav_pts.mean(axis=0)
        cav_span = ref_cav_pts.max(axis=0) - ref_cav_pts.min(axis=0)
        cav_tree = cKDTree(ref_cav_pts)
        d_atom_cav, _ = cav_tree.query(loc_xyz, k=1)
        lining_mask = d_atom_cav <= 4.5
        if lining_mask.any():
            lining_elems = loc_el[lining_mask]
            apolar_frac = float(np.isin(lining_elems, ["C", "S"]).mean())
            seen = sorted({(str(loc_ch[i]), int(loc_rid[i]), str(loc_rname[i])) for i in np.where(lining_mask)[0]})
            lining_res = [f"{c}:{rn}{r}" for c, r, rn in seen]

    return {
        "buried_total_vol_A3": round(float(len(buried_clean_pts) * voxel_vol), 1),
        "buried_largest_vol_A3": round(float(len(largest_pts) * voxel_vol), 1),
        "buried_n_components": int(len([c for c in comp_sizes if c >= 25])),
        "interfacial_total_vol_A3": round(float(len(interfacial_pts) * voxel_vol), 1) if interfacial_chains else None,
        "interfacial_largest_vol_A3": round(interfacial_largest_vol, 1) if interfacial_chains else None,
        "apolar_lining_frac": round(apolar_frac, 4),
        "n_lining_residues": len(lining_res),
        "lining_residues": lining_res,
        "cavity_centroid": [round(float(v), 3) for v in cav_centroid],
        "cavity_span_xyz_A": [round(float(v), 2) for v in cav_span],
        "_buried_pts": buried_clean_pts,
        "_interfacial_pts": interfacial_pts,
    }


def write_grid_pdb(pts: np.ndarray, out_path: Path, resname: str = "PKT", chain: str = "X") -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Subsample slightly if huge to keep ChimeraX crisp (<4000 points)
    if len(pts) > 4000:
        idx = np.linspace(0, len(pts) - 1, 4000, dtype=int)
        pts = pts[idx]
    with open(out_path, "w") as f:
        f.write(f"REMARK  Track B Step 2 pocket grid points ({len(pts)} points)\n")
        for i, (x, y, z) in enumerate(pts, start=1):
            serial = i % 100000
            rid = (i // 100) % 9999 + 1
            f.write(
                f"HETATM{serial:5d}  O   {resname:>3s} {chain}{rid:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00           O\n"
            )
        f.write("END\n")


def main() -> None:
    global OUT_DIR, GRID_VIS_DIR
    parser = argparse.ArgumentParser(description="Track B Step 2 pocket scan (guarded)")
    parser.add_argument("--out-dir", default=None, help="Required isolated output directory (protected default disabled)")
    parser.add_argument("--repo-root", default=None, help="Repository root override")
    args = parser.parse_args()

    repo_root = get_repo_root(args.repo_root)
    out_dir = require_out_path_or_exit(args.out_dir, "--out-dir", "scan_trackb_pockets.py")
    grid_vis_dir = out_dir / "grid_vis"
    enforce_safe_write_targets(
        [
            out_dir,
            grid_vis_dir,
            out_dir / "pocket_scan_summary.json",
            out_dir / "box_configs.json",
            out_dir / "box1_per_frame.csv",
            out_dir / "box2_per_frame.csv",
            out_dir / "trackb_step2_pocket_evolution.png",
        ],
        repo_root=repo_root,
    )
    if np is None or plt is None or cKDTree is None:
        sys.exit("ERROR: numpy, scipy, matplotlib are required to execute scan_trackb_pockets.py")
    OUT_DIR = out_dir
    GRID_VIS_DIR = grid_vis_dir
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    GRID_VIS_DIR.mkdir(parents=True, exist_ok=True)

    pdb_files = [PDB_DIR / f"frame_{i:02d}_core_RKP_allatom.pdb" for i in range(1, 11)]
    for p in pdb_files:
        if not p.exists():
            raise FileNotFoundError(f"Missing backmapped PDB: {p}")

    frames = [parse_pdb_heavy_and_ca(p) for p in pdb_files]
    f1 = frames[0]

    # Verify required hotspot residues exist in frame 1
    for ch, rset, label_name in [
        ("K", BOX1_K_ANCHORS, "Box1 Chain K"),
        ("R", BOX1_R_ANCHORS, "Box1 Chain R"),
        ("R", BOX2_R_ANCHORS, "Box2 Chain R"),
    ]:
        present = set(int(r) for r in f1["resids"][f1["chains"] == ch])
        missing = rset - present
        if missing:
            raise ValueError(f"{label_name} missing expected residues: {sorted(missing)}")

    # 1. Discover Chain P (AP-1 u1-CTD) ternary contact groove residues using Frame 05
    #    (empirically the tightest native-like closed ternary state in the PC2 trajectory)
    #    plus union across all 10 frames.
    p_near_k_f5: Set[int] = set()
    p_near_r_f5: Set[int] = set()
    p_near_kr_union: Set[int] = set()
    box2_r_groove_union: Set[int] = set()

    for idx_f, st in enumerate(frames):
        m_p = st["chains"] == "P"
        m_r = st["chains"] == "R"
        m_k_anc = select_mask(st, "K", BOX1_K_ANCHORS)
        m_r_anc = select_mask(st, "R", BOX1_R_ANCHORS)
        m_b2_anc = select_mask(st, "R", BOX2_R_ANCHORS)

        p_xyz = st["coords"][m_p]
        p_rids = st["resids"][m_p]
        d_pk = cdist(p_xyz, st["coords"][m_k_anc]).min(axis=1)
        d_pr = cdist(p_xyz, st["coords"][m_r_anc]).min(axis=1)
        pk_set = set(int(r) for r in p_rids[d_pk <= 6.0])
        pr_set = set(int(r) for r in p_rids[d_pr <= 6.0])
        if idx_f == 4:  # Frame 05 (tightest closed ternary state)
            p_near_k_f5 = pk_set
            p_near_r_f5 = pr_set
        p_near_kr_union |= (pk_set | pr_set)

        # Box 2 lining residues on Chain R within 6.0 A of F90/W113
        r_xyz = st["coords"][m_r]
        r_rids = st["resids"][m_r]
        d_rb2 = cdist(r_xyz, st["coords"][m_b2_anc]).min(axis=1)
        box2_r_groove_union |= set(int(r) for r in r_rids[d_rb2 <= 6.0])

    box1_p_anchors_yxxphi = sorted(p_near_k_f5)
    box1_p_anchors_all = sorted(p_near_k_f5 | p_near_r_f5)

    print(f"Box 1 Chain P YxxPhi contacts (f05 closed, <=6A of K:Y6/Y8/V11): {box1_p_anchors_yxxphi}")
    print(f"Box 1 Chain P R-anchor contacts (f05 closed, <=6A of R:E64-65/P72-78): {sorted(p_near_r_f5)}")
    print(f"Box 2 Chain R groove residues (union, <=6A of F90/W113): {sorted(box2_r_groove_union)}")

    # Build CA index masks for local self-aligned RMSD calculations (vs both f01 and f05 closed ref)
    ca_keys_ref = f1["ca_keys"]
    box1_res_tuples = (
        {("K", r) for r in BOX1_K_ANCHORS}
        | {("R", r) for r in BOX1_R_ANCHORS}
        | {("P", r) for r in box1_p_anchors_all}
    )
    box2_res_tuples = {("R", r) for r in box2_r_groove_union}

    box1_ca_idx = [i for i, (c, r, _) in enumerate(ca_keys_ref) if (c, r) in box1_res_tuples]
    box2_ca_idx = [i for i, (c, r, _) in enumerate(ca_keys_ref) if (c, r) in box2_res_tuples]

    f1_box1_ca = f1["ca_coords"][box1_ca_idx]
    f1_box2_ca = f1["ca_coords"][box2_ca_idx]
    f5_box1_ca = frames[4]["ca_coords"][box1_ca_idx]
    f5_box2_ca = frames[4]["ca_coords"][box2_ca_idx]

    # 2. Scan all 10 frames for Box 1 & Box 2
    box1_records = []
    box2_records = []
    box_configs = {
        "source_ensemble": str(PDB_DIR),
        "coordinate_frame": "CryoDyna_CG130_PC2_global_frame (per-frame adaptive center recommended for docking)",
        "box1_definition": {
            "name": "Box1_Ternary_PPI_Interface_P_K_R",
            "K_anchors": sorted(BOX1_K_ANCHORS),
            "R_anchors": sorted(BOX1_R_ANCHORS),
            "P_yxxphi_anchors": box1_p_anchors_yxxphi,
            "P_ternary_anchors": box1_p_anchors_all,
            "center_rule": "midpoint_weighted_centroid_of_K_R_P_ternary_anchors",
        },
        "box2_definition": {
            "name": "Box2_Nef_SH3_Hydrophobic_Groove_F90_W113",
            "R_core_anchors": sorted(BOX2_R_ANCHORS),
            "R_groove_residues": sorted(box2_r_groove_union),
            "center_rule": "centroid_of_R_F90_W113_and_core_groove_cavity_offset",
        },
        "frames": {},
    }

    box1_centers = []
    box2_centers = []

    for f_idx, st in enumerate(frames, start=1):
        m_k = select_mask(st, "K", BOX1_K_ANCHORS)
        m_r1 = select_mask(st, "R", BOX1_R_ANCHORS)
        m_p_yxx = select_mask(st, "P", set(box1_p_anchors_yxxphi))
        m_p_all = select_mask(st, "P", set(box1_p_anchors_all))
        m_r_e6465 = select_mask(st, "R", {64, 65})
        m_r_p7278 = select_mask(st, "R", {72, 73, 74, 75, 76, 77, 78})
        m_r_w13m20 = select_mask(st, "R", {13, 20})
        m_k_y6y8 = select_mask(st, "K", {6, 8})

        # Pairwise distances & contacts around Box 1
        kr_min, kr_cen, kr_c45, kr_c60 = min_dist_and_contacts(st["coords"][m_k], st["coords"][m_r1])
        pr_min, pr_cen, pr_c45, pr_c60 = min_dist_and_contacts(st["coords"][m_p_all], st["coords"][m_r1])
        kp_min, kp_cen, kp_c45, kp_c60 = min_dist_and_contacts(st["coords"][m_k], st["coords"][m_p_yxx])
        e64_p_min, _, _, _ = min_dist_and_contacts(st["coords"][m_r_e6465], st["coords"][m_p_all])
        p78_k_min, _, _, _ = min_dist_and_contacts(st["coords"][m_r_p7278], st["coords"][m_k_y6y8])
        w13_k_min, _, _, _ = min_dist_and_contacts(st["coords"][m_r_w13m20], st["coords"][m_k_y6y8])

        # Balanced 3-party geometric center for Box 1 (equal weight to K, P-interface, R-interface centroids
        # so large Chain P doesn't pull box away from the actual P/K <-> R cleft)
        c_k = st["coords"][m_k].mean(axis=0)
        c_r = st["coords"][m_r1].mean(axis=0)
        c_p = st["coords"][m_p_all].mean(axis=0)
        # Put center directly in the cleft between (K+P) and R:
        box1_center = 0.5 * (0.5 * (c_k + c_p) + c_r)
        box1_centers.append(box1_center)

        # Check span of all Box 1 anchor atoms relative to box1_center
        b1_anchor_xyz = st["coords"][m_k | m_r1 | m_p_all]
        b1_max_offset = np.max(np.abs(b1_anchor_xyz - box1_center[None, :]), axis=0)

        # Grid cavity scan inside 26x26x26 A (half=13.0 A) around Box 1 center
        b1_grid = compute_pocket_grid(
            st,
            center=box1_center,
            box_half=12.0,  # 24x24x24 A box
            step=GRID_STEP,
            interfacial_chains=({"R"}, {"P", "K"}),
            min_enclosure_axes=3,
            near_protein_cutoff=6.5,
            interfacial_cutoff=8.0,
        )

        # Local CA RMSD of Box 1 ternary pocket vs Frame 1 and vs Frame 5 (closed ref)
        b1_local_rmsd = kabsch_rmsd(st["ca_coords"][box1_ca_idx], f1_box1_ca)
        b1_local_rmsd_f5 = kabsch_rmsd(st["ca_coords"][box1_ca_idx], f5_box1_ca)

        # --- Box 2: Nef SH3 RT-loop hydrophobic groove (F90 / W113) ---
        m_f90 = select_mask(st, "R", {90})
        m_w113 = select_mask(st, "R", {113})
        m_f90_ca = m_f90 & (st["anames"] == "CA")
        m_w113_ca = m_w113 & (st["anames"] == "CA")
        m_b2_core = select_mask(st, "R", BOX2_R_ANCHORS)
        m_b2_groove = select_mask(st, "R", box2_r_groove_union)
        m_r_nterm = select_mask(st, "R", set(range(6, 27)))

        f90_w113_min, f90_w113_cen, _, _ = min_dist_and_contacts(st["coords"][m_f90], st["coords"][m_w113])
        f90_w113_ca = float(np.linalg.norm(st["coords"][m_f90_ca][0] - st["coords"][m_w113_ca][0]))
        nterm_to_b2_min = float(cdist(st["coords"][m_r_nterm], st["coords"][m_b2_core]).min())
        # Center directly on F90+W113 core groove (75% F90/W113 + 25% immediate groove shell)
        c_b2_core = st["coords"][m_b2_core].mean(axis=0)
        c_b2_groove = st["coords"][m_b2_groove].mean(axis=0)
        box2_center = 0.75 * c_b2_core + 0.25 * c_b2_groove
        box2_centers.append(box2_center)

        b2_anchor_xyz = st["coords"][m_b2_core]
        b2_max_offset = np.max(np.abs(b2_anchor_xyz - box2_center[None, :]), axis=0)

        b2_grid = compute_pocket_grid(
            st,
            center=box2_center,
            box_half=10.0,  # 20x20x20 A box
            step=GRID_STEP,
            interfacial_chains=None,
            min_enclosure_axes=3,
            near_protein_cutoff=6.5,
        )
        b2_grid_open = compute_pocket_grid(
            st,
            center=box2_center,
            box_half=10.0,
            step=GRID_STEP,
            interfacial_chains=None,
            min_enclosure_axes=2,
            near_protein_cutoff=6.5,
        )
        b2_local_rmsd = kabsch_rmsd(st["ca_coords"][box2_ca_idx], f1_box2_ca)
        b2_local_rmsd_f5 = kabsch_rmsd(st["ca_coords"][box2_ca_idx], f5_box2_ca)

        # Spatial distance & bounding-box overlap between Box 1 (24^3) and Box 2 (20^3)
        b1_b2_dist = float(np.linalg.norm(box1_center - box2_center))
        # Axis-aligned overlap volume between 24^3 box1 and 20^3 box2
        ov_dims = np.maximum(0.0, (12.0 + 10.0) - np.abs(box1_center - box2_center))
        ov_vol = float(np.prod(ov_dims))
        ov_frac_b2 = ov_vol / (20.0 ** 3)

        # Recommended box sizes: ensure >= 24 A for Box 1 (expand to 26 A if anchor span + 3 A exceeds 24 A)
        b1_req = float(np.ceil(2.0 * float(b1_max_offset.max()) + 4.0))
        b1_size = max(24.0, min(28.0, b1_req))
        b2_size = 20.0

        # Save visualization dummy PDBs for frames 1, 5, 10
        if f_idx in (1, 5, 10):
            if len(b1_grid["_interfacial_pts"]) > 0:
                write_grid_pdb(
                    b1_grid["_interfacial_pts"],
                    GRID_VIS_DIR / f"box1_interfacial_cleft_f{f_idx:02d}.pdb",
                    resname="CLF",
                    chain="X",
                )
            if len(b1_grid["_buried_pts"]) > 0:
                write_grid_pdb(
                    b1_grid["_buried_pts"],
                    GRID_VIS_DIR / f"box1_buried_pocket_f{f_idx:02d}.pdb",
                    resname="B1P",
                    chain="Y",
                )
            if len(b2_grid["_buried_pts"]) > 0:
                write_grid_pdb(
                    b2_grid["_buried_pts"],
                    GRID_VIS_DIR / f"box2_buried_groove_f{f_idx:02d}.pdb",
                    resname="B2G",
                    chain="Z",
                )

        # Strip raw point arrays before JSON serialization
        b1_grid_pub = {k: v for k, v in b1_grid.items() if not k.startswith("_")}
        b2_grid_pub = {k: v for k, v in b2_grid.items() if not k.startswith("_")}

        b1_rec = {
            "frame": f_idx,
            "pdb": str(pdb_files[f_idx - 1]),
            "center_x": round(float(box1_center[0]), 3),
            "center_y": round(float(box1_center[1]), 3),
            "center_z": round(float(box1_center[2]), 3),
            "size_x": round(b1_size, 1),
            "size_y": round(b1_size, 1),
            "size_z": round(b1_size, 1),
            "anchor_max_halfspan_A": round(float(b1_max_offset.max()), 2),
            "local_ca_rmsd_vs_f01_A": round(b1_local_rmsd, 3),
            "local_ca_rmsd_vs_f05_closed_A": round(b1_local_rmsd_f5, 3),
            "conformation_state": (
                "closed_ternary" if f_idx in (5, 6)
                else ("open_minus_PC2" if f_idx <= 4 else "open_plus_PC2")
            ),
            "dist_PR_centroid_A": round(pr_cen, 2),
            "dist_PR_min_A": round(pr_min, 2),
            "contacts_PR_4p5A": pr_c45,
            "contacts_PR_6p0A": pr_c60,
            "dist_KR_centroid_A": round(kr_cen, 2),
            "dist_KR_min_A": round(kr_min, 2),
            "contacts_KR_4p5A": kr_c45,
            "contacts_KR_6p0A": kr_c60,
            "dist_KP_centroid_A": round(kp_cen, 2),
            "dist_KP_min_A": round(kp_min, 2),
            "contacts_KP_4p5A": kp_c45,
            "dist_R_E6465_to_P_min_A": round(e64_p_min, 2),
            "dist_R_P7278_to_K_Y6Y8_min_A": round(p78_k_min, 2),
            "dist_R_W13M20_to_K_Y6Y8_min_A": round(w13_k_min, 2),
            "interfacial_cleft_vol_A3": b1_grid_pub["interfacial_total_vol_A3"],
            "interfacial_largest_vol_A3": b1_grid_pub["interfacial_largest_vol_A3"],
            "buried_pocket_vol_A3": b1_grid_pub["buried_total_vol_A3"],
            "buried_largest_vol_A3": b1_grid_pub["buried_largest_vol_A3"],
            "apolar_lining_frac": b1_grid_pub["apolar_lining_frac"],
            "n_lining_residues": b1_grid_pub["n_lining_residues"],
            "box1_to_box2_center_dist_A": round(b1_b2_dist, 2),
            "box1_box2_overlap_frac_of_box2": round(ov_frac_b2, 4),
        }
        box1_records.append(b1_rec)

        b2_rec = {
            "frame": f_idx,
            "pdb": str(pdb_files[f_idx - 1]),
            "center_x": round(float(box2_center[0]), 3),
            "center_y": round(float(box2_center[1]), 3),
            "center_z": round(float(box2_center[2]), 3),
            "size_x": round(b2_size, 1),
            "size_y": round(b2_size, 1),
            "size_z": round(b2_size, 1),
            "anchor_max_halfspan_A": round(float(b2_max_offset.max()), 2),
            "local_ca_rmsd_vs_f01_A": round(b2_local_rmsd, 3),
            "local_ca_rmsd_vs_f05_closed_A": round(b2_local_rmsd_f5, 3),
            "dist_F90_W113_CA_A": round(f90_w113_ca, 2),
            "dist_F90_W113_min_A": round(f90_w113_min, 2),
            "dist_F90_W113_centroid_A": round(f90_w113_cen, 2),
            "dist_R_nterm6_26_to_F90W113_min_A": round(nterm_to_b2_min, 2),
            "buried_pocket_vol_A3": b2_grid_pub["buried_total_vol_A3"],
            "buried_largest_vol_A3": b2_grid_pub["buried_largest_vol_A3"],
            "surface_groove_vol_ge2rays_A3": b2_grid_open["buried_total_vol_A3"],
            "apolar_lining_frac": b2_grid_pub["apolar_lining_frac"],
            "n_lining_residues": b2_grid_pub["n_lining_residues"],
        }
        box2_records.append(b2_rec)

        box_configs["frames"][f"frame_{f_idx:02d}"] = {
            "pdb": str(pdb_files[f_idx - 1]),
            "box1": {
                "center_x": b1_rec["center_x"],
                "center_y": b1_rec["center_y"],
                "center_z": b1_rec["center_z"],
                "size_x": 24.0,
                "size_y": 24.0,
                "size_z": 24.0,
                "adaptive_size_if_expanded": b1_rec["size_x"],
            },
            "box2": {
                "center_x": b2_rec["center_x"],
                "center_y": b2_rec["center_y"],
                "center_z": b2_rec["center_z"],
                "size_x": 20.0,
                "size_y": 20.0,
                "size_z": 20.0,
            },
        }

        print(
            f"Frame {f_idx:02d} | Box1: PR_cen={pr_cen:5.2f}A (c4.5={pr_c45:3d}), KR_cen={kr_cen:5.2f}A (c4.5={kr_c45:2d}), "
            f"V_cleft={b1_rec['interfacial_cleft_vol_A3']:6.1f}A3, V_bur={b1_rec['buried_pocket_vol_A3']:6.1f}A3, "
            f"locRMSD={b1_local_rmsd:4.2f}A | "
            f"Box2: F90-W113={f90_w113_cen:4.2f}A, V_bur={b2_rec['buried_pocket_vol_A3']:5.1f}A3, "
            f"locRMSD={b2_local_rmsd:4.2f}A | B1-B2={b1_b2_dist:5.2f}A"
        )

    # 3. Compute global center drift across frames (why per-frame adaptive box is essential!)
    box1_centers_arr = np.asarray(box1_centers)
    box2_centers_arr = np.asarray(box2_centers)
    b1_drift_f1_f10 = float(np.linalg.norm(box1_centers_arr[-1] - box1_centers_arr[0]))
    b2_drift_f1_f10 = float(np.linalg.norm(box2_centers_arr[-1] - box2_centers_arr[0]))
    b1_max_drift = float(cdist(box1_centers_arr, box1_centers_arr).max())
    b2_max_drift = float(cdist(box2_centers_arr, box2_centers_arr).max())

    # Also compute a "consensus static box" center & required size just for comparison
    b1_mean_c = box1_centers_arr.mean(axis=0)
    b2_mean_c = box2_centers_arr.mean(axis=0)
    box_configs["global_drift_analysis"] = {
        "box1_center_drift_f01_to_f10_A": round(b1_drift_f1_f10, 2),
        "box1_center_max_pairwise_drift_A": round(b1_max_drift, 2),
        "box2_center_drift_f01_to_f10_A": round(b2_drift_f1_f10, 2),
        "box2_center_max_pairwise_drift_A": round(b2_max_drift, 2),
        "box1_mean_center": [round(float(v), 3) for v in b1_mean_c],
        "box2_mean_center": [round(float(v), 3) for v in b2_mean_c],
        "recommendation": (
            "Use per-frame adaptive box centers from frames[frame_XX] in Uni-Dock/DSDP "
            "so Box 1 and Box 2 track rigid-body drift accurately without inflating box volume."
        ),
    }

    # Check if we should unify Box 1 size to 24 or 26 A based on anchor halfspan across frames
    max_b1_span = max(r["anchor_max_halfspan_A"] for r in box1_records)
    rec_b1_size = 24.0 if max_b1_span <= 11.5 else 26.0
    box_configs["recommended_uniform_sizes"] = {
        "box1_size_A": rec_b1_size,
        "box2_size_A": 20.0,
        "box1_max_anchor_halfspan_across_10_frames_A": round(max_b1_span, 2),
    }
    for k in box_configs["frames"]:
        box_configs["frames"][k]["box1"]["size_x"] = rec_b1_size
        box_configs["frames"][k]["box1"]["size_y"] = rec_b1_size
        box_configs["frames"][k]["box1"]["size_z"] = rec_b1_size

    # 4. Identify top candidate flexible side chains (for future Step 4 DSDPFlex reference)
    #    Choose bulky/polar lining residues in Box 1 & Box 2 that undergo largest sidechain centroid shift
    def rank_flex_candidates(res_tuples: Set[Tuple[str, int]], top_k: int = 8):
        # Align each frame onto frame 1 locally using the pocket CA atoms, then measure sidechain heavy-atom RMSF
        ca_idx = [i for i, (c, r, _) in enumerate(ca_keys_ref) if (c, r) in res_tuples]
        ref_ca = f1["ca_coords"][ca_idx]
        bulky_aa = {"TRP", "TYR", "PHE", "ARG", "LYS", "GLU", "GLN", "MET", "HIS", "LEU", "ILE", "ASP"}
        sc_trajs: Dict[Tuple[str, int, str], List[np.ndarray]] = {}
        for st in frames:
            mob_ca = st["ca_coords"][ca_idx]
            cm, ct = mob_ca.mean(axis=0), ref_ca.mean(axis=0)
            P, Q = mob_ca - cm, ref_ca - ct
            U, _, Vt = np.linalg.svd(P.T @ Q)
            d = np.sign(np.linalg.det(Vt.T @ U.T))
            R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
            aligned_xyz = (st["coords"] - cm) @ R.T + ct
            for ch, rid in sorted(res_tuples):
                m = (st["chains"] == ch) & (st["resids"] == rid) & (~np.isin(st["anames"], ["N", "CA", "C", "O"]))
                if not m.any():
                    continue
                rname = str(st["resnames"][m][0])
                if rname not in bulky_aa:
                    continue
                sc_trajs.setdefault((ch, rid, rname), []).append(aligned_xyz[m].mean(axis=0))
        ranked = []
        for (ch, rid, rname), traj in sc_trajs.items():
            arr = np.asarray(traj)
            rmsf = float(np.sqrt(np.mean(np.sum((arr - arr.mean(axis=0)) ** 2, axis=-1))))
            span = float(cdist(arr, arr).max())
            ranked.append({
                "residue": f"{ch}:{rname}{rid}",
                "chain": ch,
                "resid": rid,
                "resname": rname,
                "sidechain_centroid_rmsf_A": round(rmsf, 2),
                "sidechain_max_shift_A": round(span, 2),
            })
        ranked.sort(key=lambda x: x["sidechain_centroid_rmsf_A"], reverse=True)
        return ranked[:top_k]

    box_configs["step4_flex_sidechain_candidates"] = {
        "box1_top_dynamic_bulky": rank_flex_candidates(box1_res_tuples, top_k=8),
        "box2_top_dynamic_bulky": rank_flex_candidates(box2_res_tuples, top_k=6),
    }

    # 5. Write JSON & CSV outputs
    summary = {
        "n_frames": len(frames),
        "box1_anchors": {
            "K": sorted(BOX1_K_ANCHORS),
            "R": sorted(BOX1_R_ANCHORS),
            "R_nterm_excluded_from_center": sorted(BOX1_R_NTERM_DIAG),
            "P_yxxphi_f05_closed_6A": box1_p_anchors_yxxphi,
            "P_ternary_f05_closed_6A": box1_p_anchors_all,
            "P_ternary_union_10frames_6A": sorted(p_near_kr_union),
        },
        "box2_anchors": {
            "R_core": sorted(BOX2_R_ANCHORS),
            "R_groove_union_10frames_6A": sorted(box2_r_groove_union),
        },
        "global_drift": box_configs["global_drift_analysis"],
        "recommended_uniform_sizes": box_configs["recommended_uniform_sizes"],
        "step4_flex_sidechain_candidates": box_configs["step4_flex_sidechain_candidates"],
        "box1_frames": box1_records,
        "box2_frames": box2_records,
    }

    with open(OUT_DIR / "pocket_scan_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    with open(OUT_DIR / "box_configs.json", "w") as f:
        json.dump(box_configs, f, indent=2)

    for rows, fname in [(box1_records, "box1_per_frame.csv"), (box2_records, "box2_per_frame.csv")]:
        with open(OUT_DIR / fname, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    # 6. Generate 4-panel quantitative summary figure
    f_nums = np.arange(1, 11)
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.2), dpi=200)

    # Panel A: Box 1 inter-chain opening distances & contacts
    ax = axes[0, 0]
    ax.plot(f_nums, [r["dist_PR_centroid_A"] for r in box1_records], "o-", color="#D95F02", lw=2.2, label="P(u1)–R(Nef) centroid dist (A)")
    ax.plot(f_nums, [r["dist_KR_centroid_A"] for r in box1_records], "s-", color="#1B9E77", lw=2.2, label="K(Teth)–R(Nef) centroid dist (A)")
    ax.plot(f_nums, [r["dist_KP_centroid_A"] for r in box1_records], "^--", color="#7570B3", lw=1.8, label="K(Teth)–P(u1) centroid dist (A)")
    ax.set_xlabel("Frame (1-4: -PC2 open | 5-6: closed ternary | 7-10: +PC2 open)")
    ax.set_ylabel("Hotspot Centroid Distance (A)")
    ax.set_ylim(3.5, 25.5)
    ax.set_title("A. Box 1 Ternary Interface Opening Dynamics")
    ax.set_xticks(f_nums)
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    ax2.bar(f_nums - 0.16, [r["contacts_PR_4p5A"] for r in box1_records], width=0.3, alpha=0.25, color="#D95F02", label="P–R contacts (<4.5A)")
    ax2.bar(f_nums + 0.16, [r["contacts_KR_4p5A"] for r in box1_records], width=0.3, alpha=0.25, color="#1B9E77", label="K–R contacts (<4.5A)")
    ax2.set_ylabel("Inter-chain Heavy Contacts (<4.5 A)")
    ax2.set_ylim(0, 145)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=7.6, loc="upper left", ncol=2, framealpha=0.9)

    # Panel B: Cavity volume evolution (Box 1 interfacial cleft & buried vs Box 2 buried)
    ax = axes[0, 1]
    ax.plot(f_nums, [r["interfacial_cleft_vol_A3"] for r in box1_records], "o-", color="#E7298A", lw=2.2, label="Box 1 Interfacial Cleft Vol (R vs P+K)")
    ax.plot(f_nums, [r["buried_pocket_vol_A3"] for r in box1_records], "s--", color="#D95F02", lw=2.0, label="Box 1 Buried Pocket Vol (LIGSITE >=3/7)")
    ax.plot(f_nums, [r["buried_pocket_vol_A3"] for r in box2_records], "^-", color="#377EB8", lw=2.2, label="Box 2 Nef Groove Buried Vol (F90/W113)")
    ax.set_xlabel("Frame (1 -> 10)")
    ax.set_ylabel("Accessible Cavity Volume (A^3)")
    ax.set_title("B. Pocket & Interfacial Cleft Volume Evolution")
    ax.set_xticks(f_nums)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5, loc="best")

    # Panel C: Local structural plasticity (vs Frame 05 closed ternary ref) & global center drift
    ax = axes[1, 0]
    ax.plot(f_nums, [r["local_ca_rmsd_vs_f05_closed_A"] for r in box1_records], "o-", color="#D95F02", lw=2.2, label="Box 1 Local CA RMSD vs F05 closed (dynamic)")
    ax.plot(f_nums, [r["local_ca_rmsd_vs_f05_closed_A"] for r in box2_records], "s-", color="#377EB8", lw=2.2, label="Box 2 Local CA RMSD vs F05 closed (rigid ctrl)")
    b1_drift_series = [float(np.linalg.norm(c - box1_centers_arr[4])) for c in box1_centers_arr]
    b2_drift_series = [float(np.linalg.norm(c - box2_centers_arr[4])) for c in box2_centers_arr]
    ax.plot(f_nums, b1_drift_series, "o:", color="#D95F02", alpha=0.65, lw=1.6, label="Box 1 Global Center Drift vs F05")
    ax.plot(f_nums, b2_drift_series, "s:", color="#377EB8", alpha=0.65, lw=1.6, label="Box 2 Global Center Drift vs F05")
    ax.axvline(5, color="gray", ls="--", alpha=0.5, lw=1.0)
    ax.set_xlabel("Frame (1 -> 10; Frame 05 = closed ternary ref)")
    ax.set_ylabel("RMSD / Global Center Shift (A)")
    ax.set_ylim(-0.5, 22.5)
    ax.set_title("C. Local Plasticity vs Global Coordinate Drift")
    ax.set_xticks(f_nums)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.8, loc="upper center", framealpha=0.9)

    # Panel D: Chemical character (hydrophobic lining fraction) & Box 1 - Box 2 spatial separation
    ax = axes[1, 1]
    ax.plot(f_nums, [100.0 * r["apolar_lining_frac"] for r in box1_records], "o-", color="#E7298A", lw=2.2, label="Box 1 Apolar Lining (C/S %)")
    ax.plot(f_nums, [100.0 * r["apolar_lining_frac"] for r in box2_records], "s-", color="#377EB8", lw=2.2, label="Box 2 Apolar Lining (C/S %)")
    ax.set_xlabel("Frame (1 -> 10)")
    ax.set_ylabel("Apolar Lining Heavy-Atom Fraction (%)")
    ax.set_ylim(45, 92)
    ax.set_xticks(f_nums)
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(f_nums, [r["box1_to_box2_center_dist_A"] for r in box1_records], "d--", color="#4DAF4A", lw=2.0, label="Box 1 <-> Box 2 Center Dist (A)")
    ax2.set_ylabel("Box 1 <-> Box 2 Distance (A)", color="#2B7A2B")
    ax2.set_ylim(10.5, 25.5)
    ax.set_title("D. Pocket Hydrophobicity & Dual-Box Separation")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, fontsize=8.0, loc="upper right", framealpha=0.9)

    fig.suptitle("EMPIAR-10177 (6CM9 K+P+R) Track B Step 2: 10-Frame Dual-Site Geometric Scan", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_DIR / "trackb_step2_pocket_evolution.png", dpi=200)
    plt.close(fig)

    print(f"\nSaved pocket scan summary -> {OUT_DIR / 'pocket_scan_summary.json'}")
    print(f"Saved machine-readable box configs -> {OUT_DIR / 'box_configs.json'}")
    print(f"Box1 global center drift (f01->f10): {b1_drift_f1_f10:.2f} A (max pairwise {b1_max_drift:.2f} A)")
    print(f"Box2 global center drift (f01->f10): {b2_drift_f1_f10:.2f} A (max pairwise {b2_max_drift:.2f} A)")
    print(f"Recommended uniform sizes: Box1={rec_b1_size:.1f} A, Box2=20.0 A")


if __name__ == "__main__":
    main()
