#!/usr/bin/env python3
"""
Track B Step 4 - Part 4: Comprehensive Quantitative Ablation, 3D Interaction Analysis & Plotting.

Evaluates all 5 docking arms across all 10 CryoDyna frames:
  - Box 2: box2_rigid (DSDP) vs box2_w113 (DSDPFlex 1 res) vs box2_flex4 (DSDPFlex 4 res)
  - Box 1: box1_rigid (DSDP) vs box1_flex5 (DSDPFlex 5 res)

Delivers all 3 core quantitative validations:
  1. Box 2 non-F09 R:TRP113 rescue rate for DLC27/D1 & clashing/F09-sensitive molecules,
     plus negative-control specificity (B9, BafilomycinA1, ConcanamycinA) vs over-flex FP inflation.
  2. Box 1 CG2AT2 sidechain false-kill rate & false-positive control (locked-backbone F05/F06
     suppression, 18 MW-matched weak-binder controls, ROC-AUC, rank preservation).
  3. Top refined candidates (LE, QED, cross-engine consensus), full 3D protein-ligand key
     interaction statistics (H-bond, pi-pi, hydrophobic, salt-bridge, halogen, clash QC),
     sidechain RMSD mechanics, and 3 publication-ready 4-panel figures (300 dpi).
"""

import argparse
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

FRAMES = [f"frame_{i:02d}" for i in range(1, 11)]
NON_F09 = [f for f in FRAMES if f != "frame_09"]

POLAR_DONOR_RES = {"ARG", "LYS", "HIS", "TRP", "TYR", "SER", "THR", "ASN", "GLN", "CYS"}
AROM_RES = {"PHE", "TYR", "TRP", "HIS"}
POS_RES = {"ARG", "LYS", "HIS"}
NEG_RES = {"ASP", "GLU"}

AROM_RING_ATOMS = {
    "PHE": [["CG", "CD1", "CE1", "CZ", "CE2", "CD2"]],
    "TYR": [["CG", "CD1", "CE1", "CZ", "CE2", "CD2"]],
    "HIS": [["CG", "ND1", "CE1", "NE2", "CD2"]],
    "TRP": [
        ["CG", "CD1", "NE1", "CE2", "CD2"],
        ["CD2", "CE2", "CZ2", "CH2", "CZ3", "CE3"],
    ],
}


def load_arm_matrix(dock_root: Path, arm: str) -> pd.DataFrame:
    """Load per-frame scores CSVs into a wide mol_id x frame_01..frame_10 DataFrame + bench stats."""
    arm_dir = dock_root / arm
    frame_dfs = []
    summaries = {}
    for fid in FRAMES:
        csv_p = arm_dir / fid / f"scores_{fid}.csv"
        sum_p = arm_dir / fid / f"summary_{fid}.json"
        if not csv_p.exists():
            raise FileNotFoundError(f"Missing {csv_p}")
        df = pd.read_csv(csv_p)
        frame_dfs.append(df)
        if sum_p.exists():
            summaries[fid] = json.load(open(sum_p))
    long_df = pd.concat(frame_dfs, ignore_index=True)
    wide = long_df.pivot(index="mol_id", columns="frame", values="top1_score")[FRAMES]
    return wide, long_df, summaries


def parse_pdbqt_atoms_model0(pdbqt_path: Path, keep_h: bool = False):
    """Parse atoms of MODEL 0 (or single-model PDBQT). Returns list of dicts."""
    atoms = []
    in_model = False
    seen_model = False
    for line in pdbqt_path.open("r", errors="ignore"):
        if line.startswith("MODEL"):
            if seen_model:
                break
            seen_model = True
            in_model = True
            continue
        if line.startswith("ENDMDL"):
            if in_model:
                break
        if line.startswith(("ATOM  ", "HETATM")):
            atype = line[77:79].strip()
            if not atype:
                atype = line.split()[-1]
            if not keep_h and atype in ("H", "HD"):
                continue
            atoms.append(
                {
                    "name": line[12:16].strip(),
                    "resn": line[17:20].strip(),
                    "chain": line[21],
                    "resi": int(line[22:26]) if line[22:26].strip().lstrip("-").isdigit() else 0,
                    "x": float(line[30:38]),
                    "y": float(line[38:46]),
                    "z": float(line[46:54]),
                    "charge": float(line[70:76]) if len(line) >= 76 and line[70:76].strip() else 0.0,
                    "atype": atype,
                }
            )
    return atoms


def compute_flex_sidechain_rmsd(init_flex_pdbqt: Path, out_flex_pdbqt: Path) -> dict:
    """
    Compute per-residue heavy-atom RMSD (A) between initial flex PDBQT and
    DSDPFlex output MODEL 0 flex PDBQT (excluding CA root).
    """
    init_atoms = parse_pdbqt_atoms_model0(init_flex_pdbqt, keep_h=False)
    out_atoms = parse_pdbqt_atoms_model0(out_flex_pdbqt, keep_h=False)
    init_map = defaultdict(dict)
    out_map = defaultdict(dict)
    for a in init_atoms:
        if a["name"] == "CA":
            continue
        k = f"{a['chain']}:{a['resn']}{a['resi']}"
        init_map[k][a["name"]] = np.array([a["x"], a["y"], a["z"]])
    for a in out_atoms:
        if a["name"] == "CA":
            continue
        k = f"{a['chain']}:{a['resn']}{a['resi']}"
        out_map[k][a["name"]] = np.array([a["x"], a["y"], a["z"]])
    rmsds = {}
    for k, imap in init_map.items():
        omap = out_map.get(k, {})
        diffs = []
        for aname, xyz0 in imap.items():
            if aname in omap:
                diffs.append(np.sum((omap[aname] - xyz0) ** 2))
        if diffs:
            rmsds[k] = float(np.sqrt(np.mean(diffs)))
    return rmsds


def compute_roc_auc(pos_scores, neg_scores):
    """ROC-AUC where MORE NEGATIVE score = predicted positive (higher affinity)."""
    pos = np.asarray(pos_scores, dtype=float)
    neg = np.asarray(neg_scores, dtype=float)
    pos = pos[np.isfinite(pos)]
    neg = neg[np.isfinite(neg)]
    if len(pos) == 0 or len(neg) == 0:
        return None
    # Higher (-score) means stronger binder
    wins = 0.0
    for p in pos:
        wins += np.sum(p < neg) + 0.5 * np.sum(p == neg)
    return float(wins / (len(pos) * len(neg)))


def _build_polar_hd_bonds(atoms: list) -> dict:
    """
    Map each heavy polar donor atom index (N/O) to list of covalently bonded polar HD
    hydrogen coordinates (dist <= 1.25 A). Uses explicit HD atoms present in PDBQT.
    """
    hd_idx = [i for i, a in enumerate(atoms) if a["atype"] == "HD"]
    heavy_no = [i for i, a in enumerate(atoms) if a["atype"] in ("N", "NA", "O", "OA")]
    donor_h = defaultdict(list)
    if not hd_idx or not heavy_no:
        return donor_h
    h_xyz = np.array([[atoms[i]["x"], atoms[i]["y"], atoms[i]["z"]] for i in hd_idx])
    no_xyz = np.array([[atoms[i]["x"], atoms[i]["y"], atoms[i]["z"]] for i in heavy_no])
    dmat = np.linalg.norm(h_xyz[:, None, :] - no_xyz[None, :, :], axis=-1)
    for hi, h_atom_idx in enumerate(hd_idx):
        j_best = int(np.argmin(dmat[hi]))
        if dmat[hi, j_best] <= 1.25:
            donor_h[heavy_no[j_best]].append(h_xyz[hi])
    return donor_h


def _is_strict_hbond(d_xyz: np.ndarray, h_list: list, a_xyz: np.ndarray,
                     max_da: float = 3.5, max_ha: float = 2.5, min_angle_deg: float = 120.0) -> bool:
    """Strict geometric D-H...A H-bond check: d(D..A)<=3.5 A, d(H..A)<=2.5 A, angle(D-H..A)>=120 deg."""
    if not h_list:
        return False
    da = float(np.linalg.norm(d_xyz - a_xyz))
    if da > max_da:
        return False
    for h_xyz in h_list:
        v_hd = d_xyz - h_xyz
        v_ha = a_xyz - h_xyz
        ha = float(np.linalg.norm(v_ha))
        hd = float(np.linalg.norm(v_hd))
        if ha > max_ha or ha < 1e-6 or hd < 1e-6:
            continue
        cos_ang = float(np.clip(np.dot(v_hd, v_ha) / (hd * ha), -1.0, 1.0))
        ang_deg = math.degrees(math.acos(cos_ang))
        if ang_deg >= min_angle_deg:
            return True
    return False


def analyze_3d_interactions_single(rec_rigid_pdbqt: Path, rec_flex_pdbqt: Path, lig_pdbqt: Path):
    """
    Compute 3D protein-ligand interactions directly from merged receptor (rigid + flex MODEL 0)
    and ligand (MODEL 0) PDBQTs:
      - hbond: STRICT donor-H...acceptor geometry (d(D..A)<=3.5 A, d(H..A)<=2.5 A,
               angle(D-H..A)>=120 deg; donor must bear explicit polar HD, acceptor must be NA/OA)
      - hydrophobic: apolar C/A <-> C/A dist <= 4.0 A
      - pi_pi: aromatic residue ring centroid <-> ligand aromatic ring centroid <= 5.5 A
               (ligand aromatic atoms identified by AD4 type 'A' clustered into rings)
      - salt_bridge: Arg/Lys N or Asp/Glu O <-> oppositely polarized/charged ligand O/N <= 4.0 A
      - halogen: ligand F/Cl/Br/I <-> protein O/N <= 3.8 A
      - min_heavy_dist: closest protein-ligand heavy-atom distance (clash QC)
    """
    rec_all = parse_pdbqt_atoms_model0(rec_rigid_pdbqt, keep_h=True)
    if rec_flex_pdbqt is not None and rec_flex_pdbqt.exists():
        rec_all.extend(parse_pdbqt_atoms_model0(rec_flex_pdbqt, keep_h=True))
    lig_all = parse_pdbqt_atoms_model0(lig_pdbqt, keep_h=True)
    if not rec_all or not lig_all:
        return None

    # Build strict D-H maps before filtering to heavy atoms
    rec_dh_all = _build_polar_hd_bonds(rec_all)
    lig_dh_all = _build_polar_hd_bonds(lig_all)

    rec_heavy_orig_idx = [i for i, a in enumerate(rec_all) if a["atype"] not in ("H", "HD")]
    lig_heavy_orig_idx = [i for i, a in enumerate(lig_all) if a["atype"] not in ("H", "HD")]
    rec_atoms = [rec_all[i] for i in rec_heavy_orig_idx]
    lig_atoms = [lig_all[i] for i in lig_heavy_orig_idx]
    rec_dh = {new_i: rec_dh_all.get(orig_i, []) for new_i, orig_i in enumerate(rec_heavy_orig_idx)}
    lig_dh = {new_j: lig_dh_all.get(orig_j, []) for new_j, orig_j in enumerate(lig_heavy_orig_idx)}
    if not rec_atoms or not lig_atoms:
        return None

    rec_xyz = np.array([[a["x"], a["y"], a["z"]] for a in rec_atoms])
    lig_xyz = np.array([[a["x"], a["y"], a["z"]] for a in lig_atoms])

    # Bounding-box prefilter around ligand (+6.0 A) for speed
    lmin = lig_xyz.min(axis=0) - 6.0
    lmax = lig_xyz.max(axis=0) + 6.0
    mask = np.all((rec_xyz >= lmin) & (rec_xyz <= lmax), axis=1)
    near_orig_heavy = np.where(mask)[0]
    near_rec = [rec_atoms[i] for i in near_orig_heavy]
    near_rec_dh = [rec_dh.get(int(i), []) for i in near_orig_heavy]
    near_xyz = rec_xyz[mask]
    if len(near_rec) == 0:
        return None

    dmat = np.linalg.norm(near_xyz[:, None, :] - lig_xyz[None, :, :], axis=-1)
    min_dist = float(dmat.min())

    # Ligand aromatic clusters (connected components of AD4 'A' atoms within 1.65 A)
    lig_arom_idx = [j for j, a in enumerate(lig_atoms) if a["atype"] == "A"]
    lig_ring_centroids = []
    if lig_arom_idx:
        visited = set()
        for j in lig_arom_idx:
            if j in visited:
                continue
            comp = []
            stack = [j]
            while stack:
                cur = stack.pop()
                if cur in visited:
                    continue
                visited.add(cur)
                comp.append(cur)
                for k in lig_arom_idx:
                    if k not in visited and np.linalg.norm(lig_xyz[cur] - lig_xyz[k]) < 1.65:
                        stack.append(k)
            if len(comp) >= 5:
                lig_ring_centroids.append(lig_xyz[comp].mean(axis=0))

    # Group near receptor atoms by residue
    by_res = defaultdict(list)
    for idx, a in enumerate(near_rec):
        rkey = f"{a['chain']}:{a['resn']}{a['resi']}"
        by_res[rkey].append((idx, a))

    res_interactions = {}
    chains_contacted = set()

    for rkey, items in by_res.items():
        idxs = [i for i, _ in items]
        r_min = float(dmat[idxs].min())
        if r_min > 5.5:
            continue
        resn = items[0][1]["resn"]
        chain = items[0][1]["chain"]
        if r_min <= 4.0:
            chains_contacted.add(chain)

        itype = set()
        # Check pairwise atom contacts
        for idx, ra in items:
            rat = ra["atype"]
            rname = ra["name"]
            r_h = near_rec_dh[idx]
            for j, la in enumerate(lig_atoms):
                d = float(dmat[idx, j])
                lat = la["atype"]
                # Strict H-bond: explicit D-H...A geometry (dist <= 3.5 A, H..A <= 2.5 A, angle >= 120 deg)
                if d <= 3.5 and rat in ("N", "NA", "O", "OA") and lat in ("N", "NA", "O", "OA"):
                    rec_don_lig_acc = (lat in ("NA", "OA")) and _is_strict_hbond(near_xyz[idx], r_h, lig_xyz[j])
                    lig_don_rec_acc = (rat in ("NA", "OA")) and _is_strict_hbond(lig_xyz[j], lig_dh.get(j, []), near_xyz[idx])
                    if rec_don_lig_acc or lig_don_rec_acc:
                        itype.add("hbond")
                # Hydrophobic: C/A <-> C/A within 4.0 A
                if d <= 4.0 and rat in ("C", "A") and lat in ("C", "A"):
                    itype.add("hydrophobic")
                # Salt-bridge / ionic polar anchor
                if d <= 4.0:
                    if resn in POS_RES and rname in ("NH1", "NH2", "NE", "NZ") and lat in ("OA",) and la["charge"] < -0.25:
                        itype.add("salt_bridge")
                    if resn in NEG_RES and rname in ("OD1", "OD2", "OE1", "OE2") and lat in ("N", "NA") and la["charge"] > 0.05:
                        itype.add("salt_bridge")
                # Halogen contact
                if d <= 3.8 and lat in ("F", "Cl", "Br", "I") and rat in ("OA", "NA", "N"):
                    itype.add("halogen")

        # Pi-pi stacking
        if resn in AROM_RES and lig_ring_centroids:
            amap = {a["name"]: np.array([a["x"], a["y"], a["z"]]) for _, a in items}
            for ring_names in AROM_RING_ATOMS[resn]:
                pts = [amap[n] for n in ring_names if n in amap]
                if len(pts) >= 5:
                    rcent = np.mean(pts, axis=0)
                    for lcent in lig_ring_centroids:
                        if np.linalg.norm(rcent - lcent) <= 5.5:
                            itype.add("pi_pi")

        if itype:
            res_interactions[rkey] = {
                "chain": chain,
                "resn": resn,
                "min_dist": round(r_min, 3),
                "types": sorted(itype),
            }

    return {
        "min_heavy_dist_A": round(min_dist, 3),
        "severe_clash_lt2A": min_dist < 2.0,
        "chains_contacted": sorted(chains_contacted),
        "n_chains_contacted": len(chains_contacted),
        "ternary_KPR_bridge": {"K", "P", "R"}.issubset(chains_contacted),
        "binary_PR_bridge": {"P", "R"}.issubset(chains_contacted),
        "n_hbond_res": sum(1 for v in res_interactions.values() if "hbond" in v["types"]),
        "n_hydrophobic_res": sum(1 for v in res_interactions.values() if "hydrophobic" in v["types"]),
        "n_pipi_res": sum(1 for v in res_interactions.values() if "pi_pi" in v["types"]),
        "n_salt_res": sum(1 for v in res_interactions.values() if "salt_bridge" in v["types"]),
        "n_halogen_res": sum(1 for v in res_interactions.values() if "halogen" in v["types"]),
        "residues": res_interactions,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--step4-root", default="10177/trackb_step4")
    parser.add_argument("--step3-root", default="10177/trackb_step3")
    args = parser.parse_args()

    s4 = Path(args.step4_root)
    s3 = Path(args.step3_root)
    dock_root = s4 / "docking"
    ana_dir = s4 / "analysis"
    ana_dir.mkdir(parents=True, exist_ok=True)

    rec_cfg = json.load(open(s4 / "receptors" / "step4_receptor_configs.json"))
    lig_summary = json.load(open(s4 / "ligands" / "ligand_prep_summary.json"))

    b1_man = pd.read_csv(s4 / "ligands" / "manifest_box1_primary.csv").set_index("mol_id")
    b1_neg = pd.read_csv(s4 / "ligands" / "manifest_box1_aux_neg_ctrl.csv").set_index("mol_id")
    b2_man = pd.read_csv(s4 / "ligands" / "manifest_box2_primary.csv").set_index("mol_id")

    # Step 3 Uni-Dock RDKit Flex reference scores
    s3_b1 = pd.read_csv(s3 / "analysis" / "merged_rdkit_flex_box1.csv").set_index("mol_id")
    s3_b2 = pd.read_csv(s3 / "analysis" / "merged_rdkit_flex_box2.csv").set_index("mol_id")

    print("Loading all 5 Step 4 docking arms...")
    b2_rig, b2_rig_long, b2_rig_sum = load_arm_matrix(dock_root, "box2_rigid")
    b2_w113, b2_w113_long, b2_w113_sum = load_arm_matrix(dock_root, "box2_w113")
    b2_flx4, b2_flx4_long, b2_flx4_sum = load_arm_matrix(dock_root, "box2_flex4")
    b1_rig_all, b1_rig_long, b1_rig_sum = load_arm_matrix(dock_root, "box1_rigid")
    b1_flx5_all, b1_flx5_long, b1_flx5_sum = load_arm_matrix(dock_root, "box1_flex5")

    b1_prim_ids = b1_man.index.tolist()
    b1_neg_ids = b1_neg.index.tolist()
    b2_prim_ids = b2_man.index.tolist()

    b1_rig = b1_rig_all.loc[b1_prim_ids]
    b1_flx5 = b1_flx5_all.loc[b1_prim_ids]
    b1_rig_neg = b1_rig_all.loc[b1_neg_ids]
    b1_flx5_neg = b1_flx5_all.loc[b1_neg_ids]

    # =========================================================================
    # 0. Benchmark & Cross-Engine Consistency Audit
    # =========================================================================
    bench_summary = {}
    for arm_name, sums in [
        ("box2_rigid", b2_rig_sum),
        ("box2_w113", b2_w113_sum),
        ("box2_flex4", b2_flx4_sum),
        ("box1_rigid", b1_rig_sum),
        ("box1_flex5", b1_flx5_sum),
    ]:
        total_ok = sum(v["n_ok"] for v in sums.values())
        total_n = sum(v["n_total"] for v in sums.values())
        total_wall = sum(v["wall_time_s"] for v in sums.values())
        bench_summary[arm_name] = {
            "frames_done": len(sums),
            "tasks_ok": total_ok,
            "tasks_total": total_n,
            "success_pct": round(100.0 * total_ok / max(total_n, 1), 2),
            "total_gpu_s": round(total_wall, 1),
            "mean_lig_per_s": round(total_ok / max(total_wall, 1e-6), 3),
        }

    # Cross-engine correlation: Uni-Dock RDKit Flex vs DSDP Rigid
    common_b1 = [m for m in b1_prim_ids if m in s3_b1.index and np.isfinite(s3_b1.loc[m, "frame_04"])]
    r_b1_f04, _ = stats.pearsonr(s3_b1.loc[common_b1, "frame_04"], b1_rig.loc[common_b1, "frame_04"])
    rho_b1_f04, _ = stats.spearmanr(s3_b1.loc[common_b1, "frame_04"], b1_rig.loc[common_b1, "frame_04"])
    common_b2 = [m for m in b2_prim_ids if m in s3_b2.index and np.isfinite(s3_b2.loc[m, "frame_09"])]
    r_b2_f09, _ = stats.pearsonr(s3_b2.loc[common_b2, "frame_09"], b2_rig.loc[common_b2, "frame_09"])
    rho_b2_f09, _ = stats.spearmanr(s3_b2.loc[common_b2, "frame_09"], b2_rig.loc[common_b2, "frame_09"])

    # =========================================================================
    # 1. CRITERION 1: Box 2 Non-F09 R:TRP113 Rescue & Specificity Control
    # =========================================================================
    probes = [
        "PROBE_DLC27_CID1363752",
        "PROBE_D1_CID308963",
        "PROBE_B9_CID4553981",
        "PROBE_BafilomycinA1_CID6436223",
        "PROBE_ConcanamycinA_CID6438151",
    ]
    probe_report = {}
    for p in probes:
        pr = {}
        for tag, mat in [("rigid", b2_rig), ("w113", b2_w113), ("flex4", b2_flx4)]:
            non9 = mat.loc[p, NON_F09].values.astype(float)
            f09 = float(mat.loc[p, "frame_09"])
            pr[tag] = {
                "f09": round(f09, 3),
                "non_f09_mean": round(float(np.mean(non9)), 3),
                "non_f09_median": round(float(np.median(non9)), 3),
                "non_f09_best": round(float(np.min(non9)), 3),
                "non_f09_worst": round(float(np.max(non9)), 3),
                "non_f09_rescued_le_m7p5_cnt": int(np.sum(non9 <= -7.5)),
                "non_f09_rescued_le_m7p0_cnt": int(np.sum(non9 <= -7.0)),
                "non_f09_clash_gt0_cnt": int(np.sum(non9 > 0.0)),
                "per_frame": {fid: round(float(mat.loc[p, fid]), 3) for fid in FRAMES},
            }
        # Delta W113 vs Rigid on non-F09
        d_w113 = b2_w113.loc[p, NON_F09].values - b2_rig.loc[p, NON_F09].values
        d_flx4 = b2_flx4.loc[p, NON_F09].values - b2_rig.loc[p, NON_F09].values
        pr["delta_w113_vs_rigid_non_f09_mean"] = round(float(np.mean(d_w113)), 3)
        pr["delta_flex4_vs_rigid_non_f09_mean"] = round(float(np.mean(d_flx4)), 3)
        # Rescued to within 0.5 kcal/mol of F09 rigid reference
        f09_rig_ref = float(b2_rig.loc[p, "frame_09"])
        pr["w113_within_0p5_of_f09rig_cnt"] = int(np.sum(b2_w113.loc[p, NON_F09].values <= f09_rig_ref + 0.5))
        probe_report[p] = pr

    # Specificity gap: mean(DLC27, D1) - B9 on non-F09 frames (more negative = better positive separation)
    spec_gap = {}
    for tag, mat in [("rigid", b2_rig), ("w113", b2_w113), ("flex4", b2_flx4)]:
        pos_m = 0.5 * (mat.loc["PROBE_DLC27_CID1363752", NON_F09].mean() + mat.loc["PROBE_D1_CID308963", NON_F09].mean())
        b9_m = mat.loc["PROBE_B9_CID4553981", NON_F09].mean()
        spec_gap[tag] = {
            "pos_probes_non_f09_mean": round(float(pos_m), 3),
            "b9_neg_non_f09_mean": round(float(b9_m), 3),
            "separation_pos_minus_b9": round(float(pos_m - b9_m), 3),
            "concA_non_f09_mean": round(float(mat.loc["PROBE_ConcanamycinA_CID6438151", NON_F09].mean()), 3),
            "bafA1_non_f09_mean": round(float(mat.loc["PROBE_BafilomycinA1_CID6436223", NON_F09].mean()), 3),
        }

    # All 129 Box 2 molecules & 28 F09-TRP113 sensitive subset on non-F09 frames
    non_probe_b2 = [m for m in b2_prim_ids if not m.startswith("PROBE_")]
    sens28_ids = [m for m in b2_prim_ids if "box2_f09_trp113_sensitive" in str(b2_man.loc[m, "handoff_reasons"])]
    top100_b2_ids = [m for m in b2_prim_ids if "box2_top100_affinity" in str(b2_man.loc[m, "handoff_reasons"])]

    def calc_box2_rescue_stats(mids, label):
        rig_nf9 = b2_rig.loc[mids, NON_F09].values.astype(float)
        w113_nf9 = b2_w113.loc[mids, NON_F09].values.astype(float)
        flx4_nf9 = b2_flx4.loc[mids, NON_F09].values.astype(float)
        delta_w = w113_nf9 - rig_nf9
        delta_4 = flx4_nf9 - rig_nf9

        # Hard clashes (>0 kcal/mol) in rigid non-F09 pairs
        clash_mask = rig_nf9 > 0.0
        n_clash_pairs = int(clash_mask.sum())
        w_clash_to_neg = int((w113_nf9[clash_mask] < 0.0).sum()) if n_clash_pairs else 0
        w_clash_to_m6p5 = int((w113_nf9[clash_mask] <= -6.5).sum()) if n_clash_pairs else 0
        f4_clash_to_neg = int((flx4_nf9[clash_mask] < 0.0).sum()) if n_clash_pairs else 0

        # Blocked/penalized pairs in rigid non-F09 (rigid > -6.5 kcal/mol)
        blk_mask = rig_nf9 > -6.5
        n_blk_pairs = int(blk_mask.sum())
        w_blk_to_m7p5 = int((w113_nf9[blk_mask] <= -7.5).sum()) if n_blk_pairs else 0
        w_blk_to_m8p0 = int((w113_nf9[blk_mask] <= -8.0).sum()) if n_blk_pairs else 0
        w_blk_gain_gt1p5 = int((delta_w[blk_mask] <= -1.5).sum()) if n_blk_pairs else 0

        # Molecule-level rescue: rigid non-F09 median vs W113 non-F09 median
        mol_rig_med = np.median(rig_nf9, axis=1)
        mol_w113_med = np.median(w113_nf9, axis=1)
        mol_flx4_med = np.median(flx4_nf9, axis=1)
        mol_f09_rig = b2_rig.loc[mids, "frame_09"].values.astype(float)
        mol_clash_any = (rig_nf9 > 0.0).any(axis=1)
        mol_clash_rescued_w113 = mol_clash_any & (mol_w113_med < -6.5)

        return {
            "subset": label,
            "n_mols": len(mids),
            "n_non_f09_pairs": int(rig_nf9.size),
            "rigid_non_f09_median": round(float(np.median(rig_nf9)), 3),
            "w113_non_f09_median": round(float(np.median(w113_nf9)), 3),
            "flex4_non_f09_median": round(float(np.median(flx4_nf9)), 3),
            "f09_rigid_median": round(float(np.median(mol_f09_rig)), 3),
            "delta_w113_vs_rigid_median": round(float(np.median(delta_w)), 3),
            "delta_flex4_vs_rigid_median": round(float(np.median(delta_4)), 3),
            "rigid_clash_gt0_pairs": n_clash_pairs,
            "rigid_clash_gt0_pct": round(100.0 * n_clash_pairs / rig_nf9.size, 2),
            "w113_clash_gt0_pairs": int((w113_nf9 > 0.0).sum()),
            "w113_clash_gt0_pct": round(100.0 * (w113_nf9 > 0.0).mean(), 2),
            "flex4_clash_gt0_pairs": int((flx4_nf9 > 0.0).sum()),
            "flex4_clash_gt0_pct": round(100.0 * (flx4_nf9 > 0.0).mean(), 2),
            "w113_hard_clash_rescue_to_lt0_pct": round(100.0 * w_clash_to_neg / max(n_clash_pairs, 1), 2),
            "w113_hard_clash_rescue_to_le_m6p5_pct": round(100.0 * w_clash_to_m6p5 / max(n_clash_pairs, 1), 2),
            "flex4_hard_clash_rescue_to_lt0_pct": round(100.0 * f4_clash_to_neg / max(n_clash_pairs, 1), 2),
            "rigid_blocked_gt_m6p5_pairs": n_blk_pairs,
            "w113_blocked_rescued_le_m7p5_pct": round(100.0 * w_blk_to_m7p5 / max(n_blk_pairs, 1), 2),
            "w113_blocked_rescued_le_m8p0_pct": round(100.0 * w_blk_to_m8p0 / max(n_blk_pairs, 1), 2),
            "w113_blocked_gain_ge_1p5_pct": round(100.0 * w_blk_gain_gt1p5 / max(n_blk_pairs, 1), 2),
            "mols_with_any_rigid_clash": int(mol_clash_any.sum()),
            "mols_clash_rescued_median_lt_m6p5": int(mol_clash_rescued_w113.sum()),
            "mols_median_gain_ge_2kcal_pct": round(100.0 * np.mean((mol_w113_med - mol_rig_med) <= -2.0), 2),
            "mols_median_le_m8_rigid_pct": round(100.0 * np.mean(mol_rig_med <= -8.0), 2),
            "mols_median_le_m8_w113_pct": round(100.0 * np.mean(mol_w113_med <= -8.0), 2),
        }

    box2_rescue = {
        "all_124_non_probe": calc_box2_rescue_stats(non_probe_b2, "all_124_non_probe"),
        "top100_affinity": calc_box2_rescue_stats(top100_b2_ids, "box2_top100_affinity"),
        "f09_trp113_sensitive_28": calc_box2_rescue_stats(sens28_ids, "box2_f09_trp113_sensitive_28"),
    }

    # Measure R:TRP113 sidechain RMSD across all 10 frames for W113-only arm (probes + top 40)
    print("Computing R:TRP113 sidechain RMSD across 10 frames (box2_w113)...")
    w113_sample_mols = probes[:2] + top100_b2_ids[:40]
    w113_rmsd_by_frame = {}
    for fid in FRAMES:
        init_flx = Path(rec_cfg["frames"][fid]["flex_arms"]["box2_w113"]["flex_pdbqt"])
        vals = []
        probe_vals = {}
        for mid in w113_sample_mols:
            out_flx = dock_root / "box2_w113" / fid / "flex_poses" / f"{mid}_flex.pdbqt"
            if out_flx.exists():
                rd = compute_flex_sidechain_rmsd(init_flx, out_flx)
                if "R:TRP113" in rd:
                    vals.append(rd["R:TRP113"])
                    if mid in probes[:2]:
                        probe_vals[mid] = round(rd["R:TRP113"], 3)
        w113_rmsd_by_frame[fid] = {
            "median_A": round(float(np.median(vals)), 3) if vals else None,
            "mean_A": round(float(np.mean(vals)), 3) if vals else None,
            "iqr_25_75": [round(float(np.percentile(vals, 25)), 3), round(float(np.percentile(vals, 75)), 3)] if vals else None,
            "probes": probe_vals,
        }

    # =========================================================================
    # 2. CRITERION 2: Box 1 CG2AT2 Sidechain False-Kill Rate & False-Positive Control
    # =========================================================================
    b1_clash_ids = [m for m in b1_prim_ids if "box1_closed_clash_borderline" in str(b1_man.loc[m, "handoff_reasons"])]
    b1_top200_ids = [m for m in b1_prim_ids if "box1_top200_affinity" in str(b1_man.loc[m, "handoff_reasons"])]
    b1_crypt_ids = [m for m in b1_prim_ids if "box1_cryptic_selective" in str(b1_man.loc[m, "handoff_reasons"])]
    b1_le50_ids = [m for m in b1_prim_ids if "box1_top50_LE" in str(b1_man.loc[m, "handoff_reasons"])]

    b1_delta = b1_flx5 - b1_rig
    b1_neg_delta = b1_flx5_neg - b1_rig_neg

    # Per-frame trajectory summary for Box 1
    b1_per_frame = {}
    for fid in FRAMES:
        r_v = b1_rig[fid].values.astype(float)
        f_v = b1_flx5[fid].values.astype(float)
        d_v = f_v - r_v
        rn_v = b1_rig_neg[fid].values.astype(float)
        fn_v = b1_flx5_neg[fid].values.astype(float)
        dn_v = fn_v - rn_v
        # CG2AT2 sidechain false-kill definitions on this frame:
        # (a) hard clash rescue: rigid > 0 -> flex < 0
        hc = r_v > 0.0
        hc_resc = hc & (f_v < 0.0)
        # (b) steric false-kill of genuine binders: rigid > -8.0 AND flex <= -9.0 AND delta <= -1.5
        fk = (r_v > -8.0) & (f_v <= -9.0) & (d_v <= -1.5)
        # (c) broader significant rescue (delta <= -1.5 and flex <= -8.5)
        fk_mod = (d_v <= -1.5) & (f_v <= -8.5)
        rho_f, _ = stats.spearmanr(r_v, f_v)
        b1_per_frame[fid] = {
            "rigid_median": round(float(np.median(r_v)), 3),
            "flex5_median": round(float(np.median(f_v)), 3),
            "delta_median": round(float(np.median(d_v)), 3),
            "rigid_top50_mean": round(float(np.mean(np.sort(r_v)[:50])), 3),
            "flex5_top50_mean": round(float(np.mean(np.sort(f_v)[:50])), 3),
            "rigid_best": round(float(np.min(r_v)), 3),
            "flex5_best": round(float(np.min(f_v)), 3),
            "rigid_clash_gt0_cnt": int(hc.sum()),
            "flex5_clash_gt0_cnt": int((f_v > 0.0).sum()),
            "hard_clash_rescued_cnt": int(hc_resc.sum()),
            "cg2at2_false_kill_strict_cnt": int(fk.sum()),
            "cg2at2_false_kill_strict_pct": round(100.0 * fk.mean(), 2),
            "cg2at2_false_kill_mod_cnt": int(fk_mod.sum()),
            "cg2at2_false_kill_mod_pct": round(100.0 * fk_mod.mean(), 2),
            "spearman_rho_rig_vs_flx5": round(float(rho_f), 4),
            "aux_neg_rigid_median": round(float(np.median(rn_v)), 3),
            "aux_neg_flex5_median": round(float(np.median(fn_v)), 3),
            "aux_neg_delta_median": round(float(np.median(dn_v)), 3),
            "aux_neg_fp_le_m9_rigid_cnt": int((rn_v <= -9.0).sum()),
            "aux_neg_fp_le_m9_flex5_cnt": int((fn_v <= -9.0).sum()),
        }

    # Aggregate Box 1 Goldilocks (F03-F04 best) vs Closed (F05-F06 best) vs 10-frame best
    b1_rig_gold = b1_rig[["frame_03", "frame_04"]].min(axis=1)
    b1_flx_gold = b1_flx5[["frame_03", "frame_04"]].min(axis=1)
    b1_rig_closed = b1_rig[["frame_05", "frame_06"]].min(axis=1)
    b1_flx_closed = b1_flx5[["frame_05", "frame_06"]].min(axis=1)
    b1_rig_best10 = b1_rig.min(axis=1)
    b1_flx_best10 = b1_flx5.min(axis=1)

    b1_neg_rig_gold = b1_rig_neg[["frame_03", "frame_04"]].min(axis=1)
    b1_neg_flx_gold = b1_flx5_neg[["frame_03", "frame_04"]].min(axis=1)
    b1_neg_rig_best10 = b1_rig_neg.min(axis=1)
    b1_neg_flx_best10 = b1_flx5_neg.min(axis=1)

    # CG2AT2 false-kill rate across Goldilocks (F03-F04) and across all 10 frames
    # Molecule missed by rigid in Goldilocks (rig_gold > -9.0) or penalized >=1.5 kcal/mol,
    # rescued by flex5 into strong binding (flx_gold <= -9.5 or top-50)
    top50_rig_ids = set(b1_rig_best10.nsmallest(50).index)
    top50_flx_ids = set(b1_flx_best10.nsmallest(50).index)
    top100_rig_ids = set(b1_rig_best10.nsmallest(100).index)
    top100_flx_ids = set(b1_flx_best10.nsmallest(100).index)

    # Hard-clash rescue across all 300x10 Box 1 pairs
    b1_r_mat = b1_rig.values.astype(float)
    b1_f_mat = b1_flx5.values.astype(float)
    b1_hc_all = b1_r_mat > 0.0
    b1_hc_resc_all = b1_hc_all & (b1_f_mat < 0.0)

    # ROC-AUC: Top-50 primary hits (excluding macrocycles) vs 18 MW-matched aux weak controls
    non_mac_prim = [m for m in b1_prim_ids if not bool(b1_man.loc[m, "is_macrocycle"])]
    top50_nonmac_unidock = b1_man.loc[non_mac_prim].sort_values("best_score").head(50).index.tolist()
    auc_gold_rig = compute_roc_auc(b1_rig_gold.loc[top50_nonmac_unidock], b1_neg_rig_gold)
    auc_gold_flx = compute_roc_auc(b1_flx_gold.loc[top50_nonmac_unidock], b1_neg_flx_gold)
    auc_b10_rig = compute_roc_auc(b1_rig_best10.loc[top50_nonmac_unidock], b1_neg_rig_best10)
    auc_b10_flx = compute_roc_auc(b1_flx_best10.loc[top50_nonmac_unidock], b1_neg_flx_best10)

    rho_b1_gold, _ = stats.spearmanr(b1_rig_gold, b1_flx_gold)
    rho_b1_best10, _ = stats.spearmanr(b1_rig_best10, b1_flx_best10)

    # Stratum-level delta E in Goldilocks F03-F04 and Closed F05-F06
    b1_strata_deltas = {}
    for sname, sids, r_g, f_g, r_c, f_c in [
        ("box1_top200_affinity", b1_top200_ids, b1_rig_gold, b1_flx_gold, b1_rig_closed, b1_flx_closed),
        ("box1_cryptic_selective", b1_crypt_ids, b1_rig_gold, b1_flx_gold, b1_rig_closed, b1_flx_closed),
        ("box1_top50_LE", b1_le50_ids, b1_rig_gold, b1_flx_gold, b1_rig_closed, b1_flx_closed),
        ("box1_closed_clash_borderline", b1_clash_ids, b1_rig_gold, b1_flx_gold, b1_rig_closed, b1_flx_closed),
        ("box1_aux_neg_ctrl_18", b1_neg_ids, b1_neg_rig_gold, b1_neg_flx_gold, b1_rig_neg[["frame_05", "frame_06"]].min(axis=1), b1_flx5_neg[["frame_05", "frame_06"]].min(axis=1)),
    ]:
        dg = (f_g.loc[sids] - r_g.loc[sids]).values
        dc = (f_c.loc[sids] - r_c.loc[sids]).values
        b1_strata_deltas[sname] = {
            "n": len(sids),
            "gold_rigid_med": round(float(np.median(r_g.loc[sids])), 3),
            "gold_flex5_med": round(float(np.median(f_g.loc[sids])), 3),
            "gold_delta_med": round(float(np.median(dg)), 3),
            "closed_rigid_med": round(float(np.median(r_c.loc[sids])), 3),
            "closed_flex5_med": round(float(np.median(f_c.loc[sids])), 3),
            "closed_delta_med": round(float(np.median(dc)), 3),
            "cryptic_gap_rigid_med": round(float(np.median(r_c.loc[sids] - r_g.loc[sids])), 3),
            "cryptic_gap_flex5_med": round(float(np.median(f_c.loc[sids] - f_g.loc[sids])), 3),
        }

    # Box 1 flex sidechain RMSD across F02, F03, F04 (Goldilocks -PC2) vs F05 (Closed) on Top-60 molecules
    print("Computing Box 1 5-sidechain RMSD in F02, F03, F04, F05...")
    b1_sc_rmsd = {}
    sample_b1_60 = b1_flx_best10.nsmallest(60).index.tolist()
    for fid in ["frame_02", "frame_03", "frame_04", "frame_05"]:
        init_flx = Path(rec_cfg["frames"][fid]["flex_arms"]["box1_flex5"]["flex_pdbqt"])
        per_res = defaultdict(list)
        for mid in sample_b1_60:
            out_flx = dock_root / "box1_flex5" / fid / "flex_poses" / f"{mid}_flex.pdbqt"
            if out_flx.exists():
                rd = compute_flex_sidechain_rmsd(init_flx, out_flx)
                for rk, rv in rd.items():
                    per_res[rk].append(rv)
        b1_sc_rmsd[fid] = {
            rk: {
                "median_A": round(float(np.median(vs)), 3),
                "mean_A": round(float(np.mean(vs)), 3),
                "p90_A": round(float(np.percentile(vs, 90)), 3),
            }
            for rk, vs in sorted(per_res.items())
        }

    # False-kill summary metrics for Box 1
    # Molecules in flex5 Top-50 that were OUTSIDE rigid Top-100 (or gained >=1.5 kcal/mol to enter Top-50)
    flx_top50_rescued_from_outside_rig50 = len(top50_flx_ids - top50_rig_ids)
    flx_top50_rescued_from_outside_rig100 = len(top50_flx_ids - top100_rig_ids)
    flx_gold_fk_mols = ((b1_rig_gold > -9.0) & (b1_flx_gold <= -9.5) & ((b1_flx_gold - b1_rig_gold) <= -1.5))
    flx_b10_fk_mols = ((b1_rig_best10 > -9.0) & (b1_flx_best10 <= -9.5) & ((b1_flx_best10 - b1_rig_best10) <= -1.5))
    # Severe rigid clash (>0) in closed F05/F06 rescued in closed F05/F06 vs genuine Goldilocks gain
    f05_clash_mask = b1_rig["frame_05"] > 0.0
    f05_clash_resc = f05_clash_mask & (b1_flx5["frame_05"] < 0.0)

    box1_ablation = {
        "n_primary_mols": len(b1_prim_ids),
        "n_aux_neg_ctrl": len(b1_neg_ids),
        "goldilocks_f03_f04_rigid_median": round(float(b1_rig_gold.median()), 3),
        "goldilocks_f03_f04_flex5_median": round(float(b1_flx_gold.median()), 3),
        "goldilocks_delta_median": round(float((b1_flx_gold - b1_rig_gold).median()), 3),
        "closed_f05_f06_rigid_median": round(float(b1_rig_closed.median()), 3),
        "closed_f05_f06_flex5_median": round(float(b1_flx_closed.median()), 3),
        "closed_delta_median": round(float((b1_flx_closed - b1_rig_closed).median()), 3),
        "backbone_cryptic_gap_rigid_median": round(float((b1_rig_closed - b1_rig_gold).median()), 3),
        "backbone_cryptic_gap_flex5_median": round(float((b1_flx_closed - b1_flx_gold).median()), 3),
        "all_10frame_rigid_hard_clash_pairs": int(b1_hc_all.sum()),
        "all_10frame_hard_clash_rescued_to_lt0": int(b1_hc_resc_all.sum()),
        "all_10frame_hard_clash_rescue_pct": round(100.0 * b1_hc_resc_all.sum() / max(int(b1_hc_all.sum()), 1), 2),
        "f05_rigid_hard_clash_mols": int(f05_clash_mask.sum()),
        "f05_hard_clash_rescued_mols": int(f05_clash_resc.sum()),
        "goldilocks_cg2at2_false_kill_mols_cnt": int(flx_gold_fk_mols.sum()),
        "goldilocks_cg2at2_false_kill_mols_pct": round(100.0 * flx_gold_fk_mols.mean(), 2),
        "best10_cg2at2_false_kill_mols_cnt": int(flx_b10_fk_mols.sum()),
        "best10_cg2at2_false_kill_mols_pct": round(100.0 * flx_b10_fk_mols.mean(), 2),
        "top50_overlap_rig_vs_flx5": len(top50_rig_ids & top50_flx_ids),
        "top100_overlap_rig_vs_flx5": len(top100_rig_ids & top100_flx_ids),
        "flx_top50_new_from_outside_rig50": flx_top50_rescued_from_outside_rig50,
        "flx_top50_new_from_outside_rig100": flx_top50_rescued_from_outside_rig100,
        "spearman_rho_goldilocks": round(float(rho_b1_gold), 4),
        "spearman_rho_best10": round(float(rho_b1_best10), 4),
        "fp_control_aux_neg_gold_rigid_med": round(float(b1_neg_rig_gold.median()), 3),
        "fp_control_aux_neg_gold_flex5_med": round(float(b1_neg_flx_gold.median()), 3),
        "fp_control_aux_neg_gold_delta_med": round(float((b1_neg_flx_gold - b1_neg_rig_gold).median()), 3),
        "fp_control_aux_neg_crossing_m9p0_rigid": int((b1_neg_rig_gold <= -9.0).sum()),
        "fp_control_aux_neg_crossing_m9p0_flex5": int((b1_neg_flx_gold <= -9.0).sum()),
        "fp_control_aux_neg_crossing_m9p5_flex5": int((b1_neg_flx_gold <= -9.5).sum()),
        "fp_control_roc_auc_gold_rigid": round(auc_gold_rig, 4),
        "fp_control_roc_auc_gold_flex5": round(auc_gold_flx, 4),
        "fp_control_roc_auc_best10_rigid": round(auc_b10_rig, 4),
        "fp_control_roc_auc_best10_flex5": round(auc_b10_flx, 4),
        "strata_deltas": b1_strata_deltas,
        "per_frame": b1_per_frame,
        "sidechain_rmsd": b1_sc_rmsd,
    }

    # =========================================================================
    # 3. CRITERION 3: Top Candidates Table (LE, QED, Consensus) & 3D Interactions
    # =========================================================================
    print("Building refined candidate tables & computing 3D protein-ligand interactions...")
    # Box 1 master refined table (300 primary molecules)
    b1_tab = b1_man[[
        "source", "role", "canonical_smiles", "MW", "HeavyAtoms", "cLogP", "HBD", "HBA",
        "TPSA", "RotB", "Fsp3", "QED", "is_macrocycle", "stratum", "pains_flag", "handoff_reasons",
        "best_score", "best_frame",
    ]].rename(columns={"best_score": "unidock_best", "best_frame": "unidock_best_frame"}).copy()

    b1_tab["dsdp_rigid_best"] = b1_rig.min(axis=1)
    b1_tab["dsdp_rigid_best_frame"] = b1_rig.idxmin(axis=1)
    b1_tab["dsdp_rigid_f04"] = b1_rig["frame_04"]
    b1_tab["dsdp_rigid_f05"] = b1_rig["frame_05"]
    b1_tab["dsdpflex_best"] = b1_flx5.min(axis=1)
    b1_tab["dsdpflex_best_frame"] = b1_flx5.idxmin(axis=1)
    b1_tab["dsdpflex_f04"] = b1_flx5["frame_04"]
    b1_tab["dsdpflex_f05"] = b1_flx5["frame_05"]
    b1_tab["delta_flex_vs_rigid_best"] = b1_tab["dsdpflex_best"] - b1_tab["dsdp_rigid_best"]
    b1_tab["dsdpflex_cryptic_gain_vs_f05"] = b1_tab["dsdpflex_f05"] - b1_tab["dsdpflex_best"]
    b1_tab["dsdpflex_LE"] = -b1_tab["dsdpflex_best"] / b1_tab["HeavyAtoms"]
    b1_tab["dsdp_rigid_LE"] = -b1_tab["dsdp_rigid_best"] / b1_tab["HeavyAtoms"]
    b1_tab["dsdpflex_LLE"] = -b1_tab["dsdpflex_best"] - b1_tab["cLogP"]
    b1_tab["consensus_score"] = (b1_tab["unidock_best"] + b1_tab["dsdp_rigid_best"] + b1_tab["dsdpflex_best"]) / 3.0

    # 3D interactions on Top-50 Box 1 non-macrocycle, non-PAINS refined candidates (at each mol's dsdpflex_best_frame)
    b1_drug_sorted = b1_tab[(~b1_tab["is_macrocycle"].astype(bool)) & (~b1_tab["pains_flag"].astype(bool))].sort_values("dsdpflex_best")
    b1_top50_ids = b1_drug_sorted.head(50).index.tolist()

    b1_3d_records = {}
    b1_res_type_cnt = defaultdict(Counter)
    b1_res_total_cnt = Counter()
    b1_chain_bridge_cnt = Counter()

    for mid in b1_top50_ids:
        bf = b1_tab.loc[mid, "dsdpflex_best_frame"]
        ainfo = rec_cfg["frames"][bf]["flex_arms"]["box1_flex5"]
        lig_p = dock_root / "box1_flex5" / bf / "poses" / f"{mid}_out.pdbqt"
        flx_p = dock_root / "box1_flex5" / bf / "flex_poses" / f"{mid}_flex.pdbqt"
        inter = analyze_3d_interactions_single(Path(ainfo["rigid_pdbqt"]), flx_p, lig_p)
        if inter is not None:
            b1_3d_records[mid] = inter
            if inter["ternary_KPR_bridge"]:
                b1_chain_bridge_cnt["ternary_KPR"] += 1
            elif inter["binary_PR_bridge"]:
                b1_chain_bridge_cnt["binary_PR"] += 1
            else:
                b1_chain_bridge_cnt["single_or_other"] += 1
            for rk, rv in inter["residues"].items():
                b1_res_total_cnt[rk] += 1
                for t in rv["types"]:
                    b1_res_type_cnt[rk][t] += 1

    # Annotate 3D interaction summary onto b1_tab for Top-50
    for col in ["min_heavy_dist_A", "n_hbond_res", "n_hydrophobic_res", "n_pipi_res", "n_salt_res", "ternary_KPR_bridge", "key_hbond_residues", "key_pipi_residues"]:
        b1_tab[col] = None
    for mid, inter in b1_3d_records.items():
        b1_tab.loc[mid, "min_heavy_dist_A"] = inter["min_heavy_dist_A"]
        b1_tab.loc[mid, "n_hbond_res"] = inter["n_hbond_res"]
        b1_tab.loc[mid, "n_hydrophobic_res"] = inter["n_hydrophobic_res"]
        b1_tab.loc[mid, "n_pipi_res"] = inter["n_pipi_res"]
        b1_tab.loc[mid, "n_salt_res"] = inter["n_salt_res"]
        b1_tab.loc[mid, "ternary_KPR_bridge"] = inter["ternary_KPR_bridge"]
        hb_res = [rk for rk, rv in inter["residues"].items() if "hbond" in rv["types"]]
        pi_res = [rk for rk, rv in inter["residues"].items() if "pi_pi" in rv["types"]]
        b1_tab.loc[mid, "key_hbond_residues"] = ";".join(hb_res[:5])
        b1_tab.loc[mid, "key_pipi_residues"] = ";".join(pi_res[:5])

    b1_tab_out = b1_tab.sort_values("dsdpflex_best").reset_index()
    b1_tab_out.to_csv(ana_dir / "step4_box1_refined_all300.csv", index=False)
    b1_tab.loc[b1_top50_ids].reset_index().to_csv(ana_dir / "step4_box1_top50_refined_3d.csv", index=False)

    # Pareto-optimal high-LE leads in Box 1 (non-PAINS, non-macrocycle, dsdpflex_best <= -9.5 & LE >= 0.30 & QED >= 0.40)
    b1_pareto = b1_drug_sorted[
        (b1_drug_sorted["dsdpflex_best"] <= -9.5)
        & (b1_drug_sorted["dsdpflex_LE"] >= 0.30)
        & (b1_drug_sorted["QED"] >= 0.40)
    ].sort_values("dsdpflex_LE", ascending=False)
    b1_pareto.reset_index().to_csv(ana_dir / "step4_box1_pareto_high_le_leads.csv", index=False)

    # Box 2 refined table (129 primary molecules) + 3D interactions on Top-30 + DLC27/D1 (at rescued frame_05 AND frame_09)
    b2_tab = b2_man[[
        "source", "role", "canonical_smiles", "MW", "HeavyAtoms", "cLogP", "HBD", "HBA",
        "TPSA", "RotB", "Fsp3", "QED", "is_macrocycle", "stratum", "pains_flag", "handoff_reasons",
        "best_score", "best_frame",
    ]].rename(columns={"best_score": "unidock_best", "best_frame": "unidock_best_frame"}).copy()

    b2_tab["dsdp_rigid_f09"] = b2_rig["frame_09"]
    b2_tab["dsdp_rigid_nonf09_med"] = b2_rig[NON_F09].median(axis=1)
    b2_tab["w113_f09"] = b2_w113["frame_09"]
    b2_tab["w113_nonf09_med"] = b2_w113[NON_F09].median(axis=1)
    b2_tab["w113_best10"] = b2_w113.min(axis=1)
    b2_tab["w113_best_frame"] = b2_w113.idxmin(axis=1)
    b2_tab["flex4_nonf09_med"] = b2_flx4[NON_F09].median(axis=1)
    b2_tab["delta_w113_nonf09_med"] = b2_tab["w113_nonf09_med"] - b2_tab["dsdp_rigid_nonf09_med"]
    b2_tab["w113_best10_LE"] = -b2_tab["w113_best10"] / b2_tab["HeavyAtoms"]
    b2_tab.sort_values("w113_best10").reset_index().to_csv(ana_dir / "step4_box2_refined_all129.csv", index=False)

    b2_drug_top30 = b2_tab[
        (~b2_tab["is_macrocycle"].astype(bool))
        & (~b2_tab["pains_flag"].astype(bool))
        & (~b2_tab.index.str.startswith("PROBE_"))
    ].sort_values("w113_nonf09_med").head(30).index.tolist()
    b2_3d_eval_ids = ["PROBE_DLC27_CID1363752", "PROBE_D1_CID308963"] + b2_drug_top30

    b2_res_type_cnt = defaultdict(Counter)
    b2_res_total_cnt = Counter()
    b2_probe_3d = {}
    b2_clash_qc = []
    for mid in b2_3d_eval_ids:
        # Analyze in frame_05 (non-F09 rescued state!) under box2_w113
        fid_eval = "frame_05"
        ainfo = rec_cfg["frames"][fid_eval]["flex_arms"]["box2_w113"]
        lig_p = dock_root / "box2_w113" / fid_eval / "poses" / f"{mid}_out.pdbqt"
        flx_p = dock_root / "box2_w113" / fid_eval / "flex_poses" / f"{mid}_flex.pdbqt"
        inter = analyze_3d_interactions_single(Path(ainfo["rigid_pdbqt"]), flx_p, lig_p)
        if inter is not None:
            b2_clash_qc.append(inter["min_heavy_dist_A"])
            if mid.startswith("PROBE_"):
                b2_probe_3d[mid] = inter
            else:
                for rk, rv in inter["residues"].items():
                    b2_res_total_cnt[rk] += 1
                    for t in rv["types"]:
                        b2_res_type_cnt[rk][t] += 1

    # Summarize 3D interaction statistics
    b1_3d_summary = {
        "n_evaluated": len(b1_3d_records),
        "severe_clash_lt2A_count": sum(1 for v in b1_3d_records.values() if v["severe_clash_lt2A"]),
        "min_heavy_dist_median_A": round(float(np.median([v["min_heavy_dist_A"] for v in b1_3d_records.values()])), 3),
        "mean_hbond_res_per_hit": round(float(np.mean([v["n_hbond_res"] for v in b1_3d_records.values()])), 2),
        "mean_pipi_res_per_hit": round(float(np.mean([v["n_pipi_res"] for v in b1_3d_records.values()])), 2),
        "mean_hydrophobic_res_per_hit": round(float(np.mean([v["n_hydrophobic_res"] for v in b1_3d_records.values()])), 2),
        "mean_salt_res_per_hit": round(float(np.mean([v["n_salt_res"] for v in b1_3d_records.values()])), 2),
        "mean_halogen_res_per_hit": round(float(np.mean([v["n_halogen_res"] for v in b1_3d_records.values()])), 2),
        "chain_bridging": dict(b1_chain_bridge_cnt),
        "best_frame_distribution_top50": b1_tab.loc[b1_top50_ids, "dsdpflex_best_frame"].value_counts().to_dict(),
        "top15_hotspot_residues": [
            {
                "residue": rk,
                "total_hits": cnt,
                "pct": round(100.0 * cnt / max(len(b1_3d_records), 1), 1),
                "types": dict(b1_res_type_cnt[rk]),
            }
            for rk, cnt in b1_res_total_cnt.most_common(15)
        ],
    }

    b2_3d_summary = {
        "eval_frame": "frame_05 (non-F09 W113-rescued)",
        "n_top_evaluated": len(b2_drug_top30),
        "severe_clash_lt2A_count": sum(1 for d in b2_clash_qc if d < 2.0),
        "min_heavy_dist_median_A": round(float(np.median(b2_clash_qc)), 3) if b2_clash_qc else None,
        "top12_hotspot_residues": [
            {
                "residue": rk,
                "total_hits": cnt,
                "pct": round(100.0 * cnt / max(len(b2_drug_top30), 1), 1),
                "types": dict(b2_res_type_cnt[rk]),
            }
            for rk, cnt in b2_res_total_cnt.most_common(12)
        ],
        "probe_dlc27_f05_w113_residues": {
            k: v["types"] for k, v in b2_probe_3d.get("PROBE_DLC27_CID1363752", {}).get("residues", {}).items()
        },
        "probe_d1_f05_w113_residues": {
            k: v["types"] for k, v in b2_probe_3d.get("PROBE_D1_CID308963", {}).get("residues", {}).items()
        },
    }

    # Save master JSON summary
    master_summary = {
        "chirality_audit": lig_summary,
        "benchmark": bench_summary,
        "cross_engine_unidock_vs_dsdp_rigid": {
            "box1_frame_04_pearson_r": round(float(r_b1_f04), 4),
            "box1_frame_04_spearman_rho": round(float(rho_b1_f04), 4),
            "box2_frame_09_pearson_r": round(float(r_b2_f09), 4),
            "box2_frame_09_spearman_rho": round(float(rho_b2_f09), 4),
        },
        "criterion1_box2_w113_rescue": {
            "probes": probe_report,
            "specificity_gap": spec_gap,
            "subset_rescue": box2_rescue,
            "trp113_sidechain_rmsd_by_frame": w113_rmsd_by_frame,
        },
        "criterion2_box1_cg2at2_ablation": box1_ablation,
        "criterion3_top_candidates_and_3d_interactions": {
            "box1_top50_3d": b1_3d_summary,
            "box2_top30_f05_w113_3d": b2_3d_summary,
            "box1_pareto_high_le_count": int(len(b1_pareto)),
            "box1_top10_leads": b1_tab.loc[b1_top50_ids[:10], [
                "source", "MW", "HeavyAtoms", "QED", "unidock_best", "dsdp_rigid_best",
                "dsdpflex_best", "dsdpflex_best_frame", "dsdpflex_LE", "dsdpflex_cryptic_gain_vs_f05",
                "n_hbond_res", "n_pipi_res", "ternary_KPR_bridge",
            ]].reset_index().to_dict(orient="records"),
            "box1_top10_pareto_LE": b1_pareto.head(10)[[
                "source", "MW", "HeavyAtoms", "QED", "dsdp_rigid_best",
                "dsdpflex_best", "dsdpflex_best_frame", "dsdpflex_LE", "dsdpflex_LLE",
            ]].reset_index().to_dict(orient="records"),
        },
    }

    with (ana_dir / "step4_summary.json").open("w") as f:
        json.dump(master_summary, f, indent=2)
    print(f"Saved {ana_dir / 'step4_summary.json'}")

    # =========================================================================
    # 4. GENERATE 3 PUBLICATION-READY 4-PANEL FIGURES (300 DPI)
    # =========================================================================
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.2,
        "figure.dpi": 300,
    })
    f_idx = np.arange(1, 11)
    f_labels = [f"F{i:02d}" for i in range(1, 11)]

    # --- FIGURE 1: Box 2 R:TRP113 Rescue & Over-Flexibility Specificity ---
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))
    fig.suptitle(
        "Track B Step 4 (Criterion 1): Box 2 R:TRP113 Gatekeeper Rescue vs Over-Flexibility Specificity Control",
        fontsize=12.5, fontweight="bold", y=0.98,
    )

    # Panel A: Probes across 10 frames (DLC27, D1 vs B9)
    ax = axes[0, 0]
    for p, nm, col in [
        ("PROBE_DLC27_CID1363752", "DLC27 (Pos)", "#1f77b4"),
        ("PROBE_D1_CID308963", "D1 (Pos)", "#2ca02c"),
        ("PROBE_B9_CID4553981", "B9 (Neg/Dimer)", "#d62728"),
    ]:
        ax.plot(f_idx, b2_rig.loc[p, FRAMES].values, linestyle="--", marker="o", ms=4.5, alpha=0.65, color=col, label=f"{nm} Rigid")
        ax.plot(f_idx, b2_w113.loc[p, FRAMES].values, linestyle="-", marker="s", ms=5.5, lw=2.0, color=col, label=f"{nm} W113-Flex")
    ax.plot(f_idx, b2_flx4.loc["PROBE_B9_CID4553981", FRAMES].values, linestyle=":", marker="^", ms=5.5, lw=1.8, color="#8c1515", label="B9 Flex-4 (FP!)")
    ax.axvline(9, color="gray", linestyle="-.", alpha=0.5, lw=1.0)
    ax.text(8.85, -6.25, "F09\n(native\nopen)", fontsize=7.5, color="#444", ha="right")
    ax.set_xticks(f_idx); ax.set_xticklabels(f_labels)
    ax.set_ylabel("Docking Score (kcal/mol, lower = better)")
    ax.set_title("(A) Positive (DLC27/D1) vs Negative (B9) Probes Across 10 Frames")
    ax.invert_yaxis()
    ax.grid(alpha=0.25)
    ax.legend(ncol=2, loc="lower left", frameon=True, framealpha=0.9)

    # Panel B: 124 non-probe Box 2 molecules median & clash rate across 10 frames
    ax = axes[0, 1]
    med_r = [b2_rig.loc[non_probe_b2, fid].median() for fid in FRAMES]
    med_w = [b2_w113.loc[non_probe_b2, fid].median() for fid in FRAMES]
    med_4 = [b2_flx4.loc[non_probe_b2, fid].median() for fid in FRAMES]
    cl_r = [100.0 * (b2_rig.loc[non_probe_b2, fid] > 0).mean() for fid in FRAMES]
    cl_w = [100.0 * (b2_w113.loc[non_probe_b2, fid] > 0).mean() for fid in FRAMES]

    ax.plot(f_idx, med_r, "-o", color="#7f7f7f", lw=2.0, label="DSDP Rigid (median)")
    ax.plot(f_idx, med_w, "-s", color="#1f77b4", lw=2.2, label="DSDPFlex W113-only (median)")
    ax.plot(f_idx, med_4, "--^", color="#ff7f0e", lw=1.8, label="DSDPFlex Flex-4 (median)")
    ax.set_xticks(f_idx); ax.set_xticklabels(f_labels)
    ax.set_ylabel("Median Score of 124 Box 2 Candidates (kcal/mol)")
    ax.invert_yaxis()
    ax.grid(alpha=0.25)
    ax2 = ax.twinx()
    ax2.bar(f_idx - 0.16, cl_r, width=0.3, alpha=0.28, color="#d62728", label="Rigid Clash >0 (%)")
    ax2.bar(f_idx + 0.16, cl_w, width=0.3, alpha=0.35, color="#1f77b4", label="W113 Clash >0 (%)")
    ax2.set_ylabel("Clash Rate (Score > 0 kcal/mol, %)")
    ax2.set_ylim(0, max(max(cl_r) * 1.4, 25))
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.6, frameon=True)
    ax.set_title("(B) Box 2 10-Frame Median Affinity & Clash Collapse Under W113-Flex")

    # Panel C: Non-F09 Median Scatter (Rigid vs W113-only)
    ax = axes[1, 0]
    x_rig = b2_rig[NON_F09].median(axis=1).clip(-12, 15)
    y_w113 = b2_w113[NON_F09].median(axis=1).clip(-12, 15)
    other_ids = [m for m in non_probe_b2 if m not in sens28_ids]
    ax.scatter(x_rig.loc[other_ids], y_w113.loc[other_ids], s=26, alpha=0.65, color="#4c78a8", label=f"Box 2 Top-100 ({len(other_ids)})")
    ax.scatter(x_rig.loc[sens28_ids], y_w113.loc[sens28_ids], s=42, alpha=0.85, color="#f58518", edgecolors="k", linewidths=0.5, label=f"F09-W113 Sensitive ({len(sens28_ids)})")
    probe_offsets = {
        "PROBE_DLC27_CID1363752": (-38, -14),
        "PROBE_D1_CID308963": (-28, 10),
        "PROBE_B9_CID4553981": (12, 12),
        "PROBE_BafilomycinA1_CID6436223": (8, 8),
        "PROBE_ConcanamycinA_CID6438151": (-48, -14),
    }
    for p, nm, mk, col in [
        ("PROBE_DLC27_CID1363752", "DLC27", "*", "#006400"),
        ("PROBE_D1_CID308963", "D1", "D", "#00a86b"),
        ("PROBE_B9_CID4553981", "B9 (Neg)", "X", "#d62728"),
        ("PROBE_BafilomycinA1_CID6436223", "BafA1 (Neg)", "v", "#8c564b"),
        ("PROBE_ConcanamycinA_CID6438151", "ConcA (Neg)", "P", "#7f0000"),
    ]:
        ax.scatter(x_rig.loc[p], y_w113.loc[p], s=110 if mk == "*" else 75, marker=mk, color=col, edgecolors="k", zorder=6, label=nm)
        dx, dy = probe_offsets[p]
        ax.annotate(
            nm, (x_rig.loc[p], y_w113.loc[p]), xytext=(dx, dy),
            textcoords="offset points", fontsize=7.6, fontweight="bold", color=col,
            arrowprops=dict(arrowstyle="-", color=col, lw=0.7, alpha=0.7),
        )
    ax.plot([-11, 16], [-11, 16], "k--", alpha=0.45, lw=1.0)
    ax.set_xlim(-11.5, 16.5)
    ax.axhline(-7.5, color="#1f77b4", linestyle=":", alpha=0.5)
    ax.axvline(0.0, color="#d62728", linestyle=":", alpha=0.5)
    ax.set_xlabel("DSDP Rigid Non-F09 Median Score (kcal/mol, clipped at +15)")
    ax.set_ylabel("DSDPFlex W113-only Non-F09 Median Score (kcal/mol)")
    ax.set_title("(C) Non-F09 Median Score: Rigid vs Surgical R:TRP113 Flexibility")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=7.3, ncol=2, frameon=True)

    # Panel D: R:TRP113 sidechain RMSD across F01..F10
    ax = axes[1, 1]
    rmsd_med = [w113_rmsd_by_frame[fid]["median_A"] for fid in FRAMES]
    rmsd_p25 = [w113_rmsd_by_frame[fid]["iqr_25_75"][0] for fid in FRAMES]
    rmsd_p75 = [w113_rmsd_by_frame[fid]["iqr_25_75"][1] for fid in FRAMES]
    bar_cols = ["#e45756" if fid == "frame_09" else "#4c78a8" for fid in FRAMES]
    ax.bar(f_idx, rmsd_med, color=bar_cols, alpha=0.82, edgecolor="k", linewidth=0.6)
    ax.errorbar(
        f_idx, rmsd_med,
        yerr=[np.array(rmsd_med) - np.array(rmsd_p25), np.array(rmsd_p75) - np.array(rmsd_med)],
        fmt="none", ecolor="k", elinewidth=1.2, capsize=3,
    )
    ax.set_xticks(f_idx); ax.set_xticklabels(f_labels)
    ax.set_ylabel("R:TRP113 Sidechain Heavy-Atom RMSD (Å)")
    ax.set_title("(D) R:TRP113 Outward Swing RMSD: Non-F09 vs Native Open F09")
    ax.set_ylim(0, max(rmsd_p75) * 1.18)
    ax.grid(axis="y", alpha=0.25)
    for i, v in enumerate(rmsd_med):
        ax.text(f_idx[i], v + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(ana_dir / "fig1_step4_box2_w113_rescue.png", dpi=300)
    plt.close(fig)

    # --- FIGURE 2: Box 1 CG2AT2 False-Kill Rate & False-Positive Control ---
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))
    fig.suptitle(
        "Track B Step 4 (Criterion 2): Box 1 CG2AT2 Sidechain Ablation, Locked-Backbone Selectivity & FP Control",
        fontsize=12.5, fontweight="bold", y=0.98,
    )

    # Panel A: 10-frame trajectory comparing Uni-Dock, DSDP Rigid, DSDPFlex Box1-Flex5
    ax = axes[0, 0]
    u_top50 = [np.mean(np.sort(s3_b1.loc[common_b1, fid].dropna().values)[:50]) for fid in FRAMES]
    r_top50 = [b1_per_frame[fid]["rigid_top50_mean"] for fid in FRAMES]
    f_top50 = [b1_per_frame[fid]["flex5_top50_mean"] for fid in FRAMES]
    r_med = [b1_per_frame[fid]["rigid_median"] for fid in FRAMES]
    f_med = [b1_per_frame[fid]["flex5_median"] for fid in FRAMES]
    neg_f_med = [b1_per_frame[fid]["aux_neg_flex5_median"] for fid in FRAMES]

    ax.axvspan(2.6, 4.4, color="#2ca02c", alpha=0.10, label="Goldilocks F03–F04")
    ax.axvspan(4.6, 6.4, color="#d62728", alpha=0.08, label="Closed Native F05–F06")
    ax.plot(f_idx, u_top50, ":^", color="#9467bd", lw=1.6, label="Uni-Dock Rigid (Top-50)")
    ax.plot(f_idx, r_top50, "--o", color="#4c78a8", lw=1.9, label="DSDP Rigid (Top-50)")
    ax.plot(f_idx, f_top50, "-s", color="#1f77b4", lw=2.3, label="DSDPFlex Box1-Flex5 (Top-50)")
    ax.plot(f_idx, r_med, "--o", ms=3.5, alpha=0.6, color="#7f7f7f", label="DSDP Rigid (300 Median)")
    ax.plot(f_idx, f_med, "-s", ms=3.5, alpha=0.75, color="#ff7f0e", label="DSDPFlex Flex5 (300 Median)")
    ax.plot(f_idx, neg_f_med, "-.x", ms=4.5, color="#d62728", lw=1.6, label="Aux Weak Neg Ctrl Flex5 (18 Med)")
    ax.set_xticks(f_idx); ax.set_xticklabels(f_labels)
    ax.set_ylabel("Docking Score (kcal/mol, lower = better)")
    ax.invert_yaxis()
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=7.3, ncol=2, frameon=True)
    ax.set_title("(A) 10-Frame Trajectory: Locked Backbone Preserves F02–F04 Selectivity")

    # Panel B: Goldilocks F03-F04 Best Scatter (Rigid vs Flex5) + Aux Weak Neg Ctrl
    ax = axes[0, 1]
    non_cl_b1 = [m for m in b1_prim_ids if m not in b1_clash_ids]
    ax.scatter(b1_rig_gold.loc[non_cl_b1], b1_flx_gold.loc[non_cl_b1], s=22, alpha=0.6, color="#4c78a8", label=f"Box 1 Primary ({len(non_cl_b1)})")
    ax.scatter(b1_rig_gold.loc[b1_clash_ids], b1_flx_gold.loc[b1_clash_ids], s=34, alpha=0.8, color="#f58518", edgecolors="k", linewidths=0.4, label=f"Clash/Borderline ({len(b1_clash_ids)})")
    ax.scatter(b1_neg_rig_gold, b1_neg_flx_gold, s=46, marker="X", color="#d62728", edgecolors="k", linewidths=0.5, zorder=6, label=f"Aux Weak Neg Ctrl ({len(b1_neg_ids)})")
    lim_lo = min(b1_flx_gold.min(), b1_rig_gold.min()) - 0.4
    lim_hi = max(b1_neg_rig_gold.max(), -5.5) + 0.5
    ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi], "k--", alpha=0.5, lw=1.0)
    ax.axhline(-9.5, color="#2ca02c", linestyle=":", alpha=0.6, label="Strong Hit (-9.5)")
    ax.axvline(-9.0, color="#7f7f7f", linestyle=":", alpha=0.5)
    ax.text(
        0.04, 0.94,
        f"Spearman ρ = {rho_b1_gold:.3f}\nROC-AUC (Top50 vs Neg):\n  Rigid = {auc_gold_rig:.3f} | Flex5 = {auc_gold_flx:.3f}",
        transform=ax.transAxes, va="top", fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.9, edgecolor="#ccc"),
    )
    ax.set_xlabel("DSDP Rigid Goldilocks (F03–F04 Best, kcal/mol)")
    ax.set_ylabel("DSDPFlex Box1-Flex5 Goldilocks (F03–F04 Best, kcal/mol)")
    ax.set_title("(B) Goldilocks Rigid vs Flex5 Correlation & Negative-Control Separation")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=7.6, frameon=True)

    # Panel C: Delta E (Flex5 - Rigid) Boxplot across Strata (Goldilocks vs Closed)
    ax = axes[1, 0]
    strata_order = [
        ("Top-200\nHits", (b1_flx_gold - b1_rig_gold).loc[b1_top200_ids].values, "#4c78a8"),
        ("Cryptic\nSel (50)", (b1_flx_gold - b1_rig_gold).loc[b1_crypt_ids].values, "#72b7b2"),
        ("Top-50\nLE", (b1_flx_gold - b1_rig_gold).loc[b1_le50_ids].values, "#54a24b"),
        ("Clash/Bord\n(F03-04)", (b1_flx_gold - b1_rig_gold).loc[b1_clash_ids].values, "#f58518"),
        ("Clash/Bord\n(F05 Closed)", (b1_flx5["frame_05"] - b1_rig["frame_05"]).loc[b1_clash_ids].clip(-15, 5).values, "#e45756"),
        ("Aux Weak\nNeg Ctrl", (b1_neg_flx_gold - b1_neg_rig_gold).values, "#b279a2"),
    ]
    bp = ax.boxplot(
        [x[1] for x in strata_order],
        tick_labels=[x[0] for x in strata_order],
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="black", lw=1.6),
    )
    for patch, (_, _, col) in zip(bp["boxes"], strata_order):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    ax.axhline(0.0, color="k", linestyle="--", alpha=0.5, lw=1.0)
    ax.set_ylabel("ΔE = DSDPFlex − DSDP Rigid (kcal/mol)")
    ax.set_title("(C) Sidechain Flexibility Gain by Stratum (Targeted Relief vs Controlled Drift)")
    ax.grid(axis="y", alpha=0.25)

    # Panel D: Per-residue sidechain RMSD in Box 1 (F02, F03, F04, F05)
    ax = axes[1, 1]
    b1_res_names = ["K:TYR8", "R:PHE68", "R:TYR115", "P:ARG410", "P:TYR411"]
    x_pos = np.arange(len(b1_res_names))
    w_bar = 0.20
    for off, fid, col, lbl in [
        (-1.5 * w_bar, "frame_02", "#ff7f0e", "F02 (CG2AT2 Rescued!)"),
        (-0.5 * w_bar, "frame_03", "#4c78a8", "F03 (Goldilocks)"),
        (0.5 * w_bar, "frame_04", "#54a24b", "F04 (Goldilocks)"),
        (1.5 * w_bar, "frame_05", "#e45756", "F05 (Closed Native)"),
    ]:
        vals = [b1_sc_rmsd[fid].get(rn, {}).get("median_A", 0.0) for rn in b1_res_names]
        ax.bar(x_pos + off, vals, width=w_bar, color=col, alpha=0.85, edgecolor="k", lw=0.5, label=lbl)
    ax.set_xticks(x_pos); ax.set_xticklabels(b1_res_names)
    ax.set_ylabel("Median Sidechain Heavy-Atom RMSD (Å)")
    ax.set_ylim(0, 3.25)
    ax.set_title("(D) Induced-Fit Sidechain RMSD of 5 Box 1 Pocket Residues (Top-60)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", ncol=2, fontsize=7.6, frameon=True)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(ana_dir / "fig2_step4_box1_cg2at2_ablation_and_fp.png", dpi=300)
    plt.close(fig)

    # --- FIGURE 3: Top Candidates LE, 3D Key Interactions & Cross-Engine Consensus ---
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))
    fig.suptitle(
        "Track B Step 4 (Criterion 3): Refined Top Leads LE Landscape, 3D Key Interactions & Chirality/Consensus QC",
        fontsize=12.5, fontweight="bold", y=0.98,
    )

    # Panel A: Affinity vs Heavy Atoms with LE isolines (Box 1 300 primary)
    ax = axes[0, 0]
    ha_grid = np.linspace(15, 68, 100)
    le_label_pos = {0.20: (63.5, -12.7), 0.25: (56.0, -14.1), 0.30: (46.5, -14.1), 0.35: (39.5, -14.2), 0.40: (33.0, -14.6)}
    for le_val in [0.20, 0.25, 0.30, 0.35, 0.40]:
        ax.plot(ha_grid, -le_val * ha_grid, linestyle=":", color="gray", alpha=0.55, lw=1.0)
        lx, ly = le_label_pos[le_val]
        ax.text(lx, ly, f"LE={le_val:.2f}", fontsize=7.2, color="#444", ha="center",
                bbox=dict(boxstyle="round,pad=0.12", facecolor="white", alpha=0.75, edgecolor="none"))

    non_mac = b1_tab[~b1_tab["is_macrocycle"].astype(bool)]
    mac = b1_tab[b1_tab["is_macrocycle"].astype(bool)]
    sc = ax.scatter(non_mac["HeavyAtoms"], non_mac["dsdpflex_best"], c=non_mac["QED"], cmap="viridis", s=28, alpha=0.8, edgecolors="none", label="Non-macrocycle (color=QED)")
    ax.scatter(mac["HeavyAtoms"], mac["dsdpflex_best"], marker="D", s=34, color="#d62728", alpha=0.75, label="Macrocycle")
    # Highlight top 5 Pareto high-LE leads (clean staggered offsets)
    pareto_offsets = [(8, -14), (8, 4), (8, -2), (8, 10), (8, -10)]
    for (mid, row), (dx, dy) in zip(b1_pareto.head(5).iterrows(), pareto_offsets):
        ax.scatter(row["HeavyAtoms"], row["dsdpflex_best"], s=95, marker="*", color="#ffdf00", edgecolors="k", lw=0.7, zorder=7)
        ax.annotate(mid, (row["HeavyAtoms"], row["dsdpflex_best"]), xytext=(dx, dy), textcoords="offset points", fontsize=7.0, fontweight="bold")
    cbar = plt.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("QED", fontsize=8.5)
    ax.set_xlim(14, 68)
    ax.set_ylim(b1_tab["dsdpflex_best"].min() - 0.6, -6.5)
    ax.invert_yaxis()
    ax.set_xlabel("Heavy Atom Count (N_heavy)")
    ax.set_ylabel("DSDPFlex 10-Frame Best Score (kcal/mol)")
    ax.set_title(f"(A) Box 1 Affinity vs Size & LE (n={len(b1_pareto)} Pareto Leads)")
    ax.grid(alpha=0.2)

    # Panel B: Box 1 Top-50 3D Interaction Hotspots (stacked by type, colored labels by chain)
    ax = axes[0, 1]
    top12_b1 = b1_3d_summary["top15_hotspot_residues"][:12][::-1]
    y_pos = np.arange(len(top12_b1))
    r_labels = [x["residue"] for x in top12_b1]
    hb = np.array([x["types"].get("hbond", 0) for x in top12_b1])
    pi = np.array([x["types"].get("pi_pi", 0) for x in top12_b1])
    sb = np.array([x["types"].get("salt_bridge", 0) for x in top12_b1])
    hy = np.array([x["types"].get("hydrophobic", 0) for x in top12_b1])
    ax.barh(y_pos, hy, color="#8ecae6", alpha=0.85, label="Hydrophobic (≤4.0 Å)")
    ax.barh(y_pos, hb, left=hy, color="#219ebc", alpha=0.9, label="H-bond (≤3.5 Å)")
    ax.barh(y_pos, pi, left=hy + hb, color="#fb8500", alpha=0.9, label="π–π Stacking (≤5.5 Å)")
    ax.barh(y_pos, sb, left=hy + hb + pi, color="#d62728", alpha=0.9, label="Salt Bridge (≤4.0 Å)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(r_labels, fontsize=8.5)
    for lbl in ax.get_yticklabels():
        txt = lbl.get_text()
        if txt.startswith("K:"):
            lbl.set_color("#2ca02c"); lbl.set_fontweight("bold")
        elif txt.startswith("P:"):
            lbl.set_color("#1f77b4"); lbl.set_fontweight("bold")
        elif txt.startswith("R:"):
            lbl.set_color("#d62728"); lbl.set_fontweight("bold")
    ax.set_xlabel("Interaction Event Count Across Box 1 Top-50 Refined Hits")
    ax.set_title(
        f"(B) Box 1 Top-50 3D Hotspots (Ternary K+P+R: {b1_chain_bridge_cnt['ternary_KPR']}/50, "
        f"P+R: {b1_chain_bridge_cnt['binary_PR']+b1_chain_bridge_cnt['ternary_KPR']}/50)"
    )
    ax.legend(loc="lower right", fontsize=7.6, frameon=True)
    ax.grid(axis="x", alpha=0.25)

    # Panel C: Box 2 Top-30 (W113-rescued F05) 3D Interaction Hotspots
    ax = axes[1, 0]
    top10_b2 = b2_3d_summary["top12_hotspot_residues"][:10][::-1]
    y_pos2 = np.arange(len(top10_b2))
    r_labels2 = [x["residue"] for x in top10_b2]
    hb2 = np.array([x["types"].get("hbond", 0) for x in top10_b2])
    pi2 = np.array([x["types"].get("pi_pi", 0) for x in top10_b2])
    hy2 = np.array([x["types"].get("hydrophobic", 0) for x in top10_b2])
    ax.barh(y_pos2, hy2, color="#8ecae6", alpha=0.85, label="Hydrophobic (≤4.0 Å)")
    ax.barh(y_pos2, hb2, left=hy2, color="#219ebc", alpha=0.9, label="H-bond (≤3.5 Å)")
    ax.barh(y_pos2, pi2, left=hy2 + hb2, color="#fb8500", alpha=0.9, label="π–π Stacking (≤5.5 Å)")
    ax.set_yticks(y_pos2); ax.set_yticklabels(r_labels2, fontsize=8.5, fontweight="bold")
    for lbl in ax.get_yticklabels():
        if "TRP113" in lbl.get_text() or "PHE90" in lbl.get_text():
            lbl.set_color("#d62728")
    ax.set_xlabel("Interaction Event Count Across Box 2 Top-30 (Frame 05 W113-Rescued)")
    ax.set_title("(C) Box 2 Non-F09 W113-Rescued 3D Groove Interactions (Zero Clashes <2.0 Å)")
    ax.legend(loc="lower right", fontsize=7.6, frameon=True)
    ax.grid(axis="x", alpha=0.25)

    # Panel D: Cross-Engine Consensus (Uni-Dock vs DSDP Rigid) + Chirality Audit Bar
    ax = axes[1, 1]
    x_u = s3_b1.loc[common_b1, "frame_04"].values
    y_d = b1_rig.loc[common_b1, "frame_04"].values
    ax.scatter(x_u, y_d, s=22, alpha=0.65, color="#4c78a8", label=f"Box 1 F04 (n={len(common_b1)}, r={r_b1_f04:.3f}, ρ={rho_b1_f04:.3f})")
    x_u2 = s3_b2.loc[common_b2, "frame_09"].values
    y_d2 = b2_rig.loc[common_b2, "frame_09"].values
    ax.scatter(x_u2, y_d2, s=24, alpha=0.7, color="#f58518", marker="^", label=f"Box 2 F09 (n={len(common_b2)}, r={r_b2_f09:.3f}, ρ={rho_b2_f09:.3f})")
    ax.plot([-13, -4], [-13, -4], "k--", alpha=0.45, lw=1.0)
    ax.set_xlim(-12.8, -4.5); ax.set_ylim(-12.8, -4.5)
    ax.set_xlabel("Step 3 Uni-Dock v1.2.0 Rigid Score (kcal/mol)")
    ax.set_ylabel("Step 4 DSDP Rigid Score (kcal/mol)")
    ax.set_title("(D) Cross-Engine Validation (Uni-Dock vs DSDP) & Input Chirality Audit")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=7.8, frameon=True)
    ax.text(
        0.97, 0.05,
        f"Step 4 Input Chirality Audit (n=399):\n"
        f"• Verified 100% Stereo OK: {lig_summary['primary_stereo_verified_count']}/399 (100.0%)\n"
        f"  (386 RDKit Step3 + 13 RDKit Rescue)\n"
        f"• AvgFlow Conf0 Blocked: {lig_summary['primary_avgflow_conf0_stereo_fail_count']}/399 "
        f"({100.0 - lig_summary['primary_avgflow_conf0_stereo_ok_pct']:.1f}% flipped)",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff8e6", alpha=0.95, edgecolor="#d4a017"),
    )

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(ana_dir / "fig3_step4_top_hits_le_and_3d_interactions.png", dpi=300)
    plt.close(fig)

    print("Generated 3 figures in", ana_dir)
    print("\n=== KEY METRICS QUICK PRINT ===")
    print("Benchmark:", json.dumps(bench_summary, indent=2))
    print("Box 2 Specificity Gap (non-F09):", json.dumps(spec_gap, indent=2))
    print("Box 2 Rescue Summary:", json.dumps(box2_rescue, indent=2))
    print("Box 1 Ablation Key:", json.dumps({k: v for k, v in box1_ablation.items() if k not in ("per_frame", "strata_deltas", "sidechain_rmsd")}, indent=2))


if __name__ == "__main__":
    main()
