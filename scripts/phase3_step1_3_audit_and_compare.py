#!/usr/bin/env python3
"""Phase 3 Step 1.3 (Part B): Comprehensive Before-vs-After audit of explicit-solvent
backbone-restrained relaxation across all 12 targets (6CM9_ref, frame_01..10,
frame_09_preNVT).

Reuses exact Step 1.2 stereochemical evaluators (Lovell 2003 Ramachandran, Lovell 2000
rotamer wells, MolProbity all-atom Clashscore with exact ITP covalent bond graph) and
compares against Step 1.2 Before-Relax baselines (allatom_clean, clean6_charged,
clean6_neutral, POST-NVT) and relaxed native 6CM9_ref.

Outputs under 10177/phase3/step1_3/:
  - relax_geometry_comparison.csv
  - relax_energy_comparison.csv
  - relax_pocket_sidechains_comparison.csv
  - relax_interface_geometry_comparison.csv
  - core_RKP_relaxed_acemne_ensemble.pdb (10 MODELs for ChimeraX)
  - step1_3_audit_summary.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import numpy as np
    from scipy.spatial import cKDTree
except ImportError:
    np = None  # type: ignore[assignment]
    cKDTree = None  # type: ignore[assignment]

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "repro"))
from paths import enforce_safe_write_targets, get_repo_root, require_out_path_or_exit
import phase3_step1_2_geometry_audit as s12g
import phase3_step1_2_gmx_energy as s12e

REPO_ROOT = get_repo_root()
WORK_DIR = REPO_ROOT / "10177/local_backmap_RKP_cg130_pc2"
ALLATOM_DIR = WORK_DIR / "allatom_clean"
PDB_6CM9 = REPO_ROOT / "data_10177/6cm9_C3_rename_clean_centered.pdb"
S12_DIR = REPO_ROOT / "10177/phase3/step1_2"
RELAX_IN_DIR = REPO_ROOT / "10177/phase3/step1_3"
OUT_DIR: Optional[Path] = None

TARGET_ORDER = ["6CM9_ref"] + [f"frame_{i:02d}" for i in range(1, 11)] + ["frame_09_preNVT"]
SEG_TO_KPR = {s[0]: s[1] for s in s12e.TRUE_SEGMENTS}


def parse_clean6_itp_bonds_559(run_dir: Path) -> Tuple[List[Tuple[int, int]], int]:
    """Parse exact covalent bond graph from topol_Protein_chain_A..F.itp restricted to
    the 559 real K/P/R residues (excluding ACE/NME cap atoms), matching relaxed_kpr559.pdb."""
    top_txt = (run_dir / "topol_prot.top").read_text()
    import re
    itps = re.findall(r'#include\s+"(topol_Protein_chain_([A-F])\.itp)"', top_txt)
    bonds_559 = []
    global_559_idx = 0

    for fname, seg_let in itps:
        section = None
        local_to_559 = {}
        local_bonds = []
        for line in (run_dir / fname).read_text().splitlines():
            ls = line.strip()
            if not ls or ls.startswith(";"):
                continue
            if ls.startswith("["):
                section = ls.strip("[] ").lower()
                continue
            p = ls.split()
            if section == "atoms":
                ai = int(p[0])
                rn = p[3]
                if rn not in ("ACE", "NME"):
                    local_to_559[ai] = global_559_idx
                    global_559_idx += 1
            elif section == "bonds":
                a1, a2 = int(p[0]), int(p[1])
                local_bonds.append((a1, a2))
        for a1, a2 in local_bonds:
            if a1 in local_to_559 and a2 in local_to_559:
                bonds_559.append((local_to_559[a1], local_to_559[a2]))
    return bonds_559, global_559_idx


def build_true6_itp_info(bonds_559: List[Tuple[int, int]], n_atoms: int) -> dict:
    """Build itp_info dict for Step 1.2 audit_structure_stereochemistry matching true 6 segments."""
    chains = []
    for seg_let, ch, rs, re_end, _, _ in s12e.TRUE_SEGMENTS:
        chains.append({
            "itp": f"seg_{seg_let}",
            "orig_residues": [(ch, r) for r in range(rs, re_end + 1)],
        })
    return {"chains": chains, "bonds": bonds_559, "n_atoms": n_atoms}


def compute_interface_metrics(res_map: Dict[Tuple[str, int], dict], all_atoms: List[dict]) -> dict:
    """Compute chain COM distances, inter-chain <4.5 A heavy contacts, min heavy distances,
    and Box 2 R:F90-R:W113 heavy-atom min distance & R:67-68 / R:26-64 / R:148-180 C-N distances."""
    heavy_by_ch = {"K": [], "P": [], "R": []}
    for a in all_atoms:
        if not a["is_h"] and a["chain"] in heavy_by_ch:
            heavy_by_ch[a["chain"]].append(a["xyz"])
    arr = {c: np.array(v, dtype=np.float64) for c, v in heavy_by_ch.items()}

    def pair_stats(c1: str, c2: str):
        t1 = cKDTree(arr[c1])
        t2 = cKDTree(arr[c2])
        n_45 = len(t1.query_ball_tree(t2, 4.5))  # number of atoms in c1 with partner < 4.5
        # Exact pair count < 4.5 A
        pairs_45 = sum(len(x) for x in t1.query_ball_tree(t2, 4.5))
        dmin = float(np.min(t2.query(arr[c1], k=1)[0]))
        com_d = float(np.linalg.norm(arr[c1].mean(axis=0) - arr[c2].mean(axis=0)))
        return pairs_45, round(dmin, 3), round(com_d, 2)

    pr_n45, pr_dmin, pr_com = pair_stats("P", "R")
    kr_n45, kr_dmin, kr_com = pair_stats("K", "R")
    kp_n45, kp_dmin, kp_com = pair_stats("K", "P")

    # Box 2 F90-W113 sidechain/heavy min distance
    f90_pts = np.array([v for k, v in res_map[("R", 90)]["atoms"].items() if not k.startswith("H") and not (len(k) >= 2 and k[0].isdigit() and k[1] == "H")])
    w113_pts = np.array([v for k, v in res_map[("R", 113)]["atoms"].items() if not k.startswith("H") and not (len(k) >= 2 and k[0].isdigit() and k[1] == "H")])
    d_f90_w113 = float(np.min(np.linalg.norm(f90_pts[:, None, :] - w113_pts[None, :, :], axis=2)))
    d_f90_w113_ca = float(np.linalg.norm(res_map[("R", 90)]["atoms"]["CA"] - res_map[("R", 113)]["atoms"]["CA"]))

    # Key bond / gap distances
    d_r67_68_cn = float(np.linalg.norm(res_map[("R", 67)]["atoms"]["C"] - res_map[("R", 68)]["atoms"]["N"]))
    d_r26_64_cn = float(np.linalg.norm(res_map[("R", 26)]["atoms"]["C"] - res_map[("R", 64)]["atoms"]["N"]))
    d_r148_180_cn = float(np.linalg.norm(res_map[("R", 148)]["atoms"]["C"] - res_map[("R", 180)]["atoms"]["N"]))

    return {
        "PR_com_A": pr_com,
        "PR_contacts_lt4p5A": pr_n45,
        "PR_min_heavy_A": pr_dmin,
        "KR_com_A": kr_com,
        "KR_contacts_lt4p5A": kr_n45,
        "KR_min_heavy_A": kr_dmin,
        "KP_com_A": kp_com,
        "KP_contacts_lt4p5A": kp_n45,
        "KP_min_heavy_A": kp_dmin,
        "Box2_F90_W113_min_heavy_A": round(d_f90_w113, 3),
        "Box2_F90_W113_CA_A": round(d_f90_w113_ca, 3),
        "R67_R68_CN_A": round(d_r67_68_cn, 3),
        "R26_R64_CN_A": round(d_r26_64_cn, 3),
        "R148_R180_CN_A": round(d_r148_180_cn, 3),
    }


def sidechain_heavy_rmsd(r_before: dict, r_after: dict) -> Tuple[Optional[float], Optional[float]]:
    """Compute sidechain heavy-atom RMSD (after local backbone N/CA/C superposition AND global frame)."""
    bb = {"N", "CA", "C", "O", "OXT", "OT1", "OT2"}
    common_sc = sorted(
        a for a in r_before["atoms"]
        if a in r_after["atoms"] and a not in bb
        and not a.startswith("H") and not (len(a) >= 2 and a[0].isdigit() and a[1] == "H")
    )
    if not common_sc:
        return None, None
    p0 = np.array([r_before["atoms"][a] for a in common_sc])
    p1 = np.array([r_after["atoms"][a] for a in common_sc])
    global_rmsd = float(np.sqrt(np.mean(np.sum((p1 - p0) ** 2, axis=1))))

    # Local N, CA, C superposition
    if all(a in r_before["atoms"] and a in r_after["atoms"] for a in ("N", "CA", "C")):
        b0 = np.array([r_before["atoms"][a] for a in ("N", "CA", "C")])
        b1 = np.array([r_after["atoms"][a] for a in ("N", "CA", "C")])
        cm, ct = b1.mean(0), b0.mean(0)
        U, _, Vt = np.linalg.svd((b1 - cm).T @ (b0 - ct))
        R = Vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
        p1_loc = (p1 - cm) @ R.T + ct
        local_rmsd = float(np.sqrt(np.mean(np.sum((p1_loc - p0) ** 2, axis=1))))
    else:
        local_rmsd = global_rmsd
    return round(global_rmsd, 3), round(local_rmsd, 3)


def read_csv_by_frame(path: Path) -> Dict[str, dict]:
    with open(path) as f:
        return {r["frame"]: r for r in csv.DictReader(f)}


def write_csv(path: Path, rows: List[dict]):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    global REPO_ROOT, WORK_DIR, ALLATOM_DIR, PDB_6CM9, S12_DIR, RELAX_IN_DIR, OUT_DIR
    parser = argparse.ArgumentParser(description="Phase 3 Step 1.3 relax audit and comparison (guarded)")
    parser.add_argument("--out-dir", default=None, help="Required isolated output directory (protected default disabled)")
    parser.add_argument("--relax-dir", default=None, help="Input directory containing per_target/gmx_runs/relaxed_pdbs (defaults to 10177/phase3/step1_3)")
    parser.add_argument("--repo-root", default=None, help="Repository root override")
    args = parser.parse_args()

    repo_root = get_repo_root(args.repo_root)
    out_dir = require_out_path_or_exit(args.out_dir, "--out-dir", "phase3_step1_3_audit_and_compare.py")
    enforce_safe_write_targets(
        [
            out_dir,
            out_dir / "relax_geometry_comparison.csv",
            out_dir / "relax_energy_comparison.csv",
            out_dir / "relax_pocket_sidechains_comparison.csv",
            out_dir / "relax_interface_geometry_comparison.csv",
            out_dir / "core_RKP_relaxed_acemne_ensemble.pdb",
            out_dir / "step1_3_audit_summary.json",
        ],
        repo_root=repo_root,
    )
    if np is None or cKDTree is None:
        sys.exit("ERROR: numpy and scipy are required to execute phase3_step1_3_audit_and_compare.py")

    REPO_ROOT = repo_root
    WORK_DIR = REPO_ROOT / "10177/local_backmap_RKP_cg130_pc2"
    ALLATOM_DIR = WORK_DIR / "allatom_clean"
    PDB_6CM9 = REPO_ROOT / "data_10177/6cm9_C3_rename_clean_centered.pdb"
    S12_DIR = REPO_ROOT / "10177/phase3/step1_2"
    RELAX_IN_DIR = Path(args.relax_dir) if args.relax_dir else (REPO_ROOT / "10177/phase3/step1_3")
    OUT_DIR = out_dir
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    seg_meta = json.loads((WORK_DIR / "segment_map.json").read_text())
    orig_map = []
    for s in seg_meta["frames"][0]["segments"]:
        for r in range(s["orig_res_start"], s["orig_res_end"] + 1):
            orig_map.append((s["orig_chain_id"], r, s["segment_index"]))

    # Load Step 1.2 baselines
    s12_geom = read_csv_by_frame(S12_DIR / "geometry_per_frame.csv")
    s12_e1 = read_csv_by_frame(S12_DIR / "energy_suite1_cg2at_asis.csv")
    s12_e3 = read_csv_by_frame(S12_DIR / "energy_suite3_clean6_charged.csv")
    s12_e4 = read_csv_by_frame(S12_DIR / "energy_suite4_clean6_neutral.csv")
    with open(S12_DIR / "energy_pocket_sidechains.csv") as f:
        s12_pkt_e = {r["frame"]: r for r in csv.DictReader(f) if r["suite"] == "cg2at_asis"}

    # Parse native 6CM9_ref baseline for pocket sidechain reference
    res_6_raw, rmap_6_raw, at_6_raw = s12g.parse_pdb_kpr(PDB_6CM9)
    _, _, rot_6_raw, _ = s12g.audit_structure_stereochemistry("6CM9_ref", res_6_raw, rmap_6_raw, at_6_raw, None)

    geom_rows = []
    energy_rows = []
    pocket_rows = []
    iface_rows = []
    per_target_full = {}

    for label in TARGET_ORDER:
        res_json_path = RELAX_IN_DIR / "per_target" / f"{label}_relax_result.json"
        if not res_json_path.exists():
            raise FileNotFoundError(f"Missing relax result for {label}: {res_json_path}")
        rdata = json.loads(res_json_path.read_text())
        run_dir = RELAX_IN_DIR / "gmx_runs" / label
        rel_559_pdb = Path(rdata["relaxed_kpr559_pdb"])

        # Parse relaxed 559-res PDB & exact ITP bond graph
        res_rel, rmap_rel, at_rel = s12g.parse_pdb_kpr(rel_559_pdb)
        bonds_559, n_559 = parse_clean6_itp_bonds_559(run_dir)
        assert n_559 == len(at_rel), f"559 atom mismatch for {label}: itp={n_559} pdb={len(at_rel)}"
        itp_info = build_true6_itp_info(bonds_559, n_559)

        gsum_rel, rama_rel, rot_rel, _ = s12g.audit_structure_stereochemistry(
            f"{label}_relaxed", res_rel, rmap_rel, at_rel, itp_info
        )

        # Parse corresponding BEFORE structure
        if label == "6CM9_ref":
            res_bef, rmap_bef, at_bef = res_6_raw, rmap_6_raw, at_6_raw
            _, rama_bef, rot_bef, _ = s12g.audit_structure_stereochemistry("6CM9_ref", res_bef, rmap_bef, at_bef, None)
            cg_bb = None
            ca_bb_rmsd_rel = 0.0
            ca_bb_max_rel = 0.0
            s12_key = "6CM9_ref"
        elif label == "frame_09_preNVT":
            # Parse frame_09 MERGED/checked_ringed_lipid_de_novo.pdb mapped to K/P/R
            raw_pdb = WORK_DIR / "frame_09_cg2at/MERGED/checked_ringed_lipid_de_novo.pdb"
            skip_res = {"SOL", "HOH", "WAT", "TIP", "NA", "CL", "K", "MG", "ZN", "ION", "NA+", "CL-"}
            res_bef, rmap_bef, at_bef = [], {}, []
            cur_k, res_idx = None, -1
            for line in raw_pdb.read_text().splitlines():
                if not line.startswith("ATOM"):
                    continue
                rn = line[17:20].strip()
                if rn in skip_res:
                    continue
                rk = (line[21], line[22:27], rn)
                if rk != cur_k:
                    res_idx += 1
                    och, orid, _ = orig_map[res_idx]
                    rec = {"chain": och, "resid": orid, "resname": rn, "atoms": {}, "atom_indices": []}
                    res_bef.append(rec)
                    rmap_bef[(och, orid)] = rec
                    cur_k = rk
                else:
                    rec = res_bef[-1]
                aname = line[12:16].strip()
                x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
                elem = line[76:78].strip() if len(line) >= 78 else (aname[1] if aname[0].isdigit() else aname[0])
                is_h = (elem == "H") or aname.startswith("H") or (len(aname) >= 2 and aname[0].isdigit() and aname[1] == "H")
                idx = len(at_bef)
                xyz = np.array([x, y, z], dtype=np.float64)
                rec["atoms"][aname] = xyz
                rec["atom_indices"].append(idx)
                at_bef.append({
                    "idx": idx, "chain": rec["chain"], "resid": rec["resid"], "resname": rn,
                    "aname": aname, "elem": "H" if is_h else elem.upper(), "is_h": is_h, "xyz": xyz,
                })
            itp_f09 = s12g.parse_cg2at_itp_topology(9, orig_map)
            gsum_bef_f09pre, rama_bef, rot_bef, _ = s12g.audit_structure_stereochemistry(
                "frame_09_preNVT_before", res_bef, rmap_bef, at_bef, itp_f09
            )
            cg_bb = s12g.parse_cg_bb_by_res(WORK_DIR / "frame_09_core_cg.pdb", orig_map)
            # Kabsch CA of relaxed vs CG BB
            ca_arr = np.array([rmap_rel[(c, r)]["atoms"]["CA"] for c, r, _ in orig_map])
            bb_arr = np.array([cg_bb[(c, r)] for c, r, _ in orig_map])
            cm, ct = ca_arr.mean(0), bb_arr.mean(0)
            U, _, Vt = np.linalg.svd((ca_arr - cm).T @ (bb_arr - ct))
            Rm = Vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
            devs = np.linalg.norm((ca_arr - cm) @ Rm.T + ct - bb_arr, axis=1)
            ca_bb_rmsd_rel = round(float(np.sqrt(np.mean(devs ** 2))), 3)
            ca_bb_max_rel = round(float(np.max(devs)), 3)
            s12_key = None
        else:
            fnum = int(label.split("_")[1])
            bef_pdb = ALLATOM_DIR / f"{label}_core_RKP_allatom.pdb"
            res_bef, rmap_bef, at_bef = s12g.parse_pdb_kpr(bef_pdb)
            itp_f = s12g.parse_cg2at_itp_topology(fnum, orig_map)
            _, rama_bef, rot_bef, _ = s12g.audit_structure_stereochemistry(label, res_bef, rmap_bef, at_bef, itp_f)
            cg_bb = s12g.parse_cg_bb_by_res(WORK_DIR / f"{label}_core_cg.pdb", orig_map)
            ca_arr = np.array([rmap_rel[(c, r)]["atoms"]["CA"] for c, r, _ in orig_map])
            bb_arr = np.array([cg_bb[(c, r)] for c, r, _ in orig_map])
            # Relaxed is already Kabsch-aligned to input (which is aligned to CG BB), compute direct & optimal
            devs = np.linalg.norm(ca_arr - bb_arr, axis=1)
            ca_bb_rmsd_rel = round(float(np.sqrt(np.mean(devs ** 2))), 3)
            ca_bb_max_rel = round(float(np.max(devs)), 3)
            s12_key = label

        # Interface geometry Before vs After
        if_bef = compute_interface_metrics(rmap_bef, at_bef)
        if_rel = compute_interface_metrics(rmap_rel, at_rel)

        # Geometry comparison row
        if s12_key is not None:
            gb = s12_geom[s12_key]
            bef_rama_fav = float(gb["rama_favored_pct"])
            bef_rama_out = int(gb["rama_outlier_n"])
            bef_cis_np = int(gb["cis_nonpro_n"])
            bef_twist = int(gb["twisted_pep_n"])
            bef_rot_out = float(gb["rotamer_outlier_pct"])
            bef_chi1_ec = int(gb["chi1_eclipsed_n"])
            bef_clash = float(gb["clashscore_per_1000_atoms"])
            bef_inter_clash = int(gb["molprobity_clashes_interchain"])
            bef_ca_bb = float(gb["ca_bb_rmsd_A"])
        else:
            bef_rama_fav = gsum_bef_f09pre["rama_favored_pct"]
            bef_rama_out = gsum_bef_f09pre["rama_outlier_n"]
            bef_cis_np = gsum_bef_f09pre["cis_nonpro_n"]
            bef_twist = gsum_bef_f09pre["twisted_pep_n"]
            bef_rot_out = gsum_bef_f09pre["rotamer_outlier_pct"]
            bef_chi1_ec = gsum_bef_f09pre["chi1_eclipsed_n"]
            bef_clash = gsum_bef_f09pre["clashscore_per_1000_atoms"]
            bef_inter_clash = gsum_bef_f09pre["molprobity_clashes_interchain"]
            bef_ca_bb = None

        geom_row = {
            "frame": label,
            "wall_sec": rdata["wall_sec"],
            "n_sys_atoms": rdata["n_sys_atoms"],
            "em_final_fmax": rdata["em_final_fmax"],
            "ca_rmsd_vs_input_core_A": rdata["ca_rmsd_vs_input_core_A"],
            "ca_rmsd_vs_input_all_A": rdata["ca_rmsd_vs_input_all_A"],
            "ca_max_vs_input_core_A": rdata["ca_max_vs_input_core_A"],
            "ca_max_vs_input_all_A": rdata["ca_max_vs_input_all_A"],
            "ca_max_vs_input_res": rdata["ca_max_vs_input_res"],
            "ca_bb_rmsd_before_A": bef_ca_bb,
            "ca_bb_rmsd_after_A": ca_bb_rmsd_rel,
            "ca_bb_max_after_A": ca_bb_max_rel,
            "rama_fav_before_pct": bef_rama_fav,
            "rama_fav_after_pct": gsum_rel["rama_favored_pct"],
            "rama_out_before_n": bef_rama_out,
            "rama_out_after_n": gsum_rel["rama_outlier_n"],
            "cis_nonpro_before_n": bef_cis_np,
            "cis_nonpro_after_n": gsum_rel["cis_nonpro_n"],
            "twisted_pep_before_n": bef_twist,
            "twisted_pep_after_n": gsum_rel["twisted_pep_n"],
            "rot_out_before_pct": bef_rot_out,
            "rot_out_after_pct": gsum_rel["rotamer_outlier_pct"],
            "chi1_eclipsed_before_n": bef_chi1_ec,
            "chi1_eclipsed_after_n": gsum_rel["chi1_eclipsed_n"],
            "clashscore_before": bef_clash,
            "clashscore_after": gsum_rel["clashscore_per_1000_atoms"],
            "interchain_clashes_before": bef_inter_clash,
            "interchain_clashes_after": gsum_rel["molprobity_clashes_interchain"],
            "heavy_lt_2p0A_after": gsum_rel["heavy_lt_2p0A"],
            "inter_heavy_lt_2p5A_after": gsum_rel["inter_heavy_lt_2p5A"],
            "inter_heavy_min_after_A": gsum_rel["inter_heavy_min_A"],
            "R67_R68_CN_before_A": if_bef["R67_R68_CN_A"],
            "R67_R68_CN_after_A": if_rel["R67_R68_CN_A"],
            "R26_R64_CN_before_A": if_bef["R26_R64_CN_A"],
            "R26_R64_CN_after_A": if_rel["R26_R64_CN_A"],
            "R148_R180_CN_before_A": if_bef["R148_R180_CN_A"],
            "R148_R180_CN_after_A": if_rel["R148_R180_CN_A"],
        }
        geom_rows.append(geom_row)

        # Energy comparison row
        er = rdata["energy"]
        pr = rdata["pocket_energy"]
        e3 = s12_e3.get(s12_key) if s12_key else None
        e4 = s12_e4.get(s12_key) if s12_key else None
        pk1 = s12_pkt_e.get(s12_key) if s12_key else None

        energy_row = {
            "frame": label,
            "npt_avg_posres_kJ": rdata["npt_avg_posres_kJ"],
            "em_final_posres_kJ": rdata["em_final_posres_kJ"],
            "Epot_before_s3_kJ": float(e3["Potential_kJ"]) if e3 else None,
            "Epot_after_kJ": er["Potential_kJ"],
            "Bonded_before_s3_kJ": float(e3["Bonded_total_kJ"]) if e3 else None,
            "Bonded_after_kJ": er["Bonded_total_kJ"],
            "Bond_before_s3_kJ": float(e3["Bond_kJ"]) if e3 else None,
            "Bond_after_kJ": er["Bond_kJ"],
            "LJ_SR_before_s3_kJ": float(e3["LJ_SR_kJ"]) if e3 else None,
            "LJ_SR_after_kJ": er["LJ_SR_kJ"],
            "PR_LJ_before_s3_kJ": float(e3["PR_LJ_kJ"]) if e3 else None,
            "PR_LJ_after_kJ": er["PR_LJ_kJ"],
            "PR_RF_before_s3_kcal": float(e3["PR_Tot_RF_kcal"]) if e3 else None,
            "PR_RF_before_s4_kcal": float(e4["PR_Tot_RF_kcal"]) if e4 else None,
            "PR_RF_after_kcal": er["PR_Tot_RF_kcal"],
            "KR_LJ_before_s3_kJ": float(e3["KR_LJ_kJ"]) if e3 else None,
            "KR_LJ_after_kJ": er["KR_LJ_kJ"],
            "KR_RF_before_s3_kcal": float(e3["KR_Tot_RF_kcal"]) if e3 else None,
            "KR_RF_before_s4_kcal": float(e4["KR_Tot_RF_kcal"]) if e4 else None,
            "KR_RF_after_kcal": er["KR_Tot_RF_kcal"],
            "KP_LJ_before_s3_kJ": float(e3["KP_LJ_kJ"]) if e3 else None,
            "KP_LJ_after_kJ": er["KP_LJ_kJ"],
            "KP_RF_before_s3_kcal": float(e3["KP_Tot_RF_kcal"]) if e3 else None,
            "KP_RF_before_s4_kcal": float(e4["KP_Tot_RF_kcal"]) if e4 else None,
            "KP_RF_after_kcal": er["KP_Tot_RF_kcal"],
            "Box1_Flex5_env_LJ_before_kJ": float(pk1["Box1_Flex5_env_LJ_kJ"]) if pk1 else None,
            "Box1_Flex5_env_LJ_after_kJ": pr["Box1_Flex5_env_LJ_kJ"],
            "K_Flex_env_LJ_before_kJ": float(pk1["K_Flex_env_LJ_kJ"]) if pk1 else None,
            "K_Flex_env_LJ_after_kJ": pr["K_Flex_env_LJ_kJ"],
            "P_Flex_env_LJ_before_kJ": float(pk1["P_Flex_env_LJ_kJ"]) if pk1 else None,
            "P_Flex_env_LJ_after_kJ": pr["P_Flex_env_LJ_kJ"],
            "R_Flex_env_LJ_before_kJ": float(pk1["R_Flex_env_LJ_kJ"]) if pk1 else None,
            "R_Flex_env_LJ_after_kJ": pr["R_Flex_env_LJ_kJ"],
            "Box2_W113_env_LJ_before_kJ": float(pk1["Box2_W113_env_LJ_kJ"]) if pk1 else None,
            "Box2_W113_env_LJ_after_kJ": pr["Box2_W113_env_LJ_kJ"],
        }
        energy_rows.append(energy_row)

        # Interface geometry comparison row
        iface_rows.append({
            "frame": label,
            "PR_com_before_A": if_bef["PR_com_A"],
            "PR_com_after_A": if_rel["PR_com_A"],
            "PR_contacts_before": if_bef["PR_contacts_lt4p5A"],
            "PR_contacts_after": if_rel["PR_contacts_lt4p5A"],
            "PR_min_heavy_before_A": if_bef["PR_min_heavy_A"],
            "PR_min_heavy_after_A": if_rel["PR_min_heavy_A"],
            "KR_com_before_A": if_bef["KR_com_A"],
            "KR_com_after_A": if_rel["KR_com_A"],
            "KR_contacts_before": if_bef["KR_contacts_lt4p5A"],
            "KR_contacts_after": if_rel["KR_contacts_lt4p5A"],
            "KR_min_heavy_before_A": if_bef["KR_min_heavy_A"],
            "KR_min_heavy_after_A": if_rel["KR_min_heavy_A"],
            "KP_com_before_A": if_bef["KP_com_A"],
            "KP_com_after_A": if_rel["KP_com_A"],
            "Box2_F90_W113_min_before_A": if_bef["Box2_F90_W113_min_heavy_A"],
            "Box2_F90_W113_min_after_A": if_rel["Box2_F90_W113_min_heavy_A"],
            "Box2_F90_W113_CA_before_A": if_bef["Box2_F90_W113_CA_A"],
            "Box2_F90_W113_CA_after_A": if_rel["Box2_F90_W113_CA_A"],
        })

        # Pocket sidechain Before vs After tracking
        for ch, rid, role in s12g.KEY_POCKET_RESIDUES:
            rb = rmap_bef[(ch, rid)]
            ra = rmap_rel[(ch, rid)]
            rotb = rot_bef[(ch, rid)]
            rota = rot_rel[(ch, rid)]
            rot6 = rot_6_raw[(ch, rid)]
            sc_glob, sc_loc = sidechain_heavy_rmsd(rb, ra)
            ca_disp = round(float(np.linalg.norm(ra["atoms"]["CA"] - rb["atoms"]["CA"])), 3)
            d_chi1_rel = None
            if rotb["chi1"] is not None and rota["chi1"] is not None:
                d_chi1_rel = round(s12g.ang_diff(rotb["chi1"], rota["chi1"]), 1)
            d_chi1_6cm9 = None
            if rota["chi1"] is not None and rot6["chi1"] is not None:
                d_chi1_6cm9 = round(s12g.ang_diff(rota["chi1"], rot6["chi1"]), 1)
            pocket_rows.append({
                "frame": label,
                "chain": ch,
                "resid": rid,
                "resname": ra["resname"],
                "role": role,
                "rot_before": rotb["rotamer_label"],
                "status_before": rotb["status"],
                "rot_after": rota["rotamer_label"],
                "status_after": rota["status"],
                "chi1_before": rotb["chi1"],
                "chi2_before": rotb["chi2"],
                "chi1_after": rota["chi1"],
                "chi2_after": rota["chi2"],
                "d_chi1_relax_deg": d_chi1_rel,
                "d_chi1_after_vs_6cm9_deg": d_chi1_6cm9,
                "ca_disp_A": ca_disp,
                "sc_rmsd_global_A": sc_glob,
                "sc_rmsd_local_A": sc_loc,
            })

        per_target_full[label] = {
            "geometry": geom_row,
            "energy": energy_row,
            "interface": iface_rows[-1],
        }

    write_csv(OUT_DIR / "relax_geometry_comparison.csv", geom_rows)
    write_csv(OUT_DIR / "relax_energy_comparison.csv", energy_rows)
    write_csv(OUT_DIR / "relax_pocket_sidechains_comparison.csv", pocket_rows)
    write_csv(OUT_DIR / "relax_interface_geometry_comparison.csv", iface_rows)

    # Export 10-frame multi-MODEL relaxed ACE/NME ensemble PDB for ChimeraX
    ens_lines = []
    for fnum in range(1, 11):
        fl = f"frame_{fnum:02d}"
        p = RELAX_IN_DIR / "relaxed_pdbs" / f"{fl}_relaxed_acemne.pdb"
        ens_lines.append(f"MODEL     {fnum:4d}\n")
        for ln in p.read_text().splitlines():
            if ln.startswith(("ATOM", "TER")):
                ens_lines.append(ln + "\n")
        ens_lines.append("ENDMDL\n")
    ens_lines.append("END\n")
    (OUT_DIR / "core_RKP_relaxed_acemne_ensemble.pdb").write_text("".join(ens_lines))

    # Build summary JSON
    summary = {
        "protocol": {
            "forcefield": "CHARMM36-jul2021 + CHARMM-modified TIP3P + 0.15 M NaCl (SOD/CLA)",
            "topology": "Unified 6 true segments + 9 neutral ACE/NME caps (9,151 protein atoms)",
            "restraints": "Core backbone CA=1000, N/C/O=200 kJ/mol/nm^2; Break/weld/snap flanking residues CA=100, N/C/O=0; ACE/NME & all sidechains free",
            "schedule": "Stage 0 Pre-solv Repair EM -> Solvate (dodecahedron d=1.15 nm) -> EM1 -> 50 ps NVT (100->300 K, 1 fs) -> 100 ps NPT (300 K, 1 bar, 2 fs) -> Water-quenched Final EM",
            "targets_n": len(TARGET_ORDER),
        },
        "decision_gates_triggered": {
            "gate1_topology_fake_and_snapped_bonds": True,
            "gate2_uncapped_charged_termini_bias": True,
            "gate3_pre_nvt_bug_and_stereochem_collapse": True,
            "gate4_interface_vdw_repulsion_wall": True,
            "gate5_pocket_sidechain_artifacts_F02_F09": True,
            "decision": "5/5 gates triggered -> executed explicit-solvent backbone-restrained local relax on all 10 frames + 6CM9_ref + frame_09_preNVT controls",
        },
        "geometry_comparison": geom_rows,
        "energy_comparison": energy_rows,
        "interface_comparison": iface_rows,
        "pocket_sidechains_comparison": pocket_rows,
    }
    (OUT_DIR / "step1_3_audit_summary.json").write_text(json.dumps(summary, indent=2))

    # Print crisp terminal tables
    print("\n=== STEP 1.3 GEOMETRY BEFORE -> AFTER RELAX ===")
    hdr = f"{'Frame':<15} {'CA_core':>7} {'RamaFav':>14} {'Twist':>10} {'CisNP':>9} {'RotOut%':>14} {'Chi1Ec':>10} {'ClashSc':>13} {'R67-68':>11} {'R26-64':>11}"
    print(hdr)
    print("-" * len(hdr))
    for g in geom_rows:
        print(
            f"{g['frame']:<15} {g['ca_rmsd_vs_input_core_A']:>6.2f}A "
            f"{g['rama_fav_before_pct']:5.1f}->{g['rama_fav_after_pct']:5.1f}% "
            f"{g['twisted_pep_before_n']:3d}->{g['twisted_pep_after_n']:3d} "
            f"{g['cis_nonpro_before_n']:2d}->{g['cis_nonpro_after_n']:2d} "
            f"{g['rot_out_before_pct']:5.1f}->{g['rot_out_after_pct']:5.1f}% "
            f"{g['chi1_eclipsed_before_n']:3d}->{g['chi1_eclipsed_after_n']:3d} "
            f"{g['clashscore_before']:5.1f}->{g['clashscore_after']:5.1f} "
            f"{g['R67_R68_CN_before_A']:4.2f}->{g['R67_R68_CN_after_A']:4.2f} "
            f"{g['R26_R64_CN_before_A']:4.1f}->{g['R26_R64_CN_after_A']:4.1f}"
        )

    print("\n=== STEP 1.3 CHARMM36 ENERGY & BACKBONE SQUEEZE PRESSURE (PosRes) ===")
    hdr2 = f"{'Frame':<15} {'PosRes_NPT':>10} {'PosRes_EM':>9} {'Epot_After':>11} {'Bond_After':>10} {'PR_LJ_Bef->Aft':>18} {'PR_RF_Bef->Aft':>18} {'KR_RF_Bef->Aft':>18} {'KP_RF_Aft':>10}"
    print(hdr2)
    print("-" * len(hdr2))
    for e in energy_rows:
        prlj_b = f"{e['PR_LJ_before_s3_kJ']:+7.0f}" if e["PR_LJ_before_s3_kJ"] is not None else "    N/A"
        prrf_b = f"{e['PR_RF_before_s3_kcal']:+6.1f}" if e["PR_RF_before_s3_kcal"] is not None else "   N/A"
        krrf_b = f"{e['KR_RF_before_s3_kcal']:+6.1f}" if e["KR_RF_before_s3_kcal"] is not None else "   N/A"
        print(
            f"{e['frame']:<15} {e['npt_avg_posres_kJ']:>10.0f} {e['em_final_posres_kJ']:>9.0f} "
            f"{e['Epot_after_kJ']:>11.0f} {e['Bonded_after_kJ']:>10.0f} "
            f"{prlj_b}->{e['PR_LJ_after_kJ']:+7.0f} "
            f"{prrf_b}->{e['PR_RF_after_kcal']:+6.1f} "
            f"{krrf_b}->{e['KR_RF_after_kcal']:+6.1f} "
            f"{e['KP_RF_after_kcal']:>10.1f}"
        )

    print("\n=== KEY POCKET SIDECHAINS: F02 (K:Y8, R:F68, R:Y115, P:R410, P:Y411) & BOX2 R:W113 ===")
    print("  -- Box 2 R:TRP113 & F90-W113 Min Heavy Dist --")
    if_by_f = {r["frame"]: r for r in iface_rows}
    for r in pocket_rows:
        if (r["chain"], r["resid"]) == ("R", 113):
            ifr = if_by_f[r["frame"]]
            print(
                f"    {r['frame']:<15}: {r['rot_before']:<14}[{r['status_before'][:3]}] -> "
                f"{r['rot_after']:<14}[{r['status_after'][:3]}] (d_chi1={r['d_chi1_relax_deg']} deg, scRMSD={r['sc_rmsd_local_A']}A) | "
                f"F90-W113: {ifr['Box2_F90_W113_min_before_A']:.2f}->{ifr['Box2_F90_W113_min_after_A']:.2f} A"
            )
    print("  -- Frame 02 Box 1 Flex5 --")
    for r in pocket_rows:
        if r["frame"] in ("6CM9_ref", "frame_02", "frame_03", "frame_04") and (r["chain"], r["resid"]) in s12e.BOX1_FLEX5:
            print(
                f"    {r['frame']:<10} {r['chain']}:{r['resname']}{r['resid']:<3d}: "
                f"{r['rot_before']:<14}[{r['status_before'][:3]}] -> {r['rot_after']:<14}[{r['status_after'][:3]}] "
                f"(d_chi1={r['d_chi1_relax_deg']}, scRMSD_loc={r['sc_rmsd_local_A']}A)"
            )


if __name__ == "__main__":
    main()
