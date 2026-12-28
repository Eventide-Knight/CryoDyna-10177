#!/usr/bin/env python3
"""Phase 3 Step 2.1: Complete 27-chain spatial boundary, chain-selection rationale,
ligand occlusion, and missing-loop/termini audit for EMPIAR-10177 (PDB 6CM9).

Computes and cross-checks:
  1. Native 27-chain 6CM9 contact network & Shrake-Rupley BSA between core chains
     (K, P [split into u1-NTD 2-138 vs u1-CTD 146-423], R [N-term 6-26 vs Core 64-204])
     and all 24 stripped neighbor chains (especially same-protomer J/L/M/N/O/Q).
  2. Distance & intrusion of all 24 neighbor chains relative to Box 1 (26^3 A) and
     Box 2 (20^3 A) in:
       (a) Native full-atom 27-chain 6CM9 (using identical box-center rules),
       (b) All 10 frames of 27-chain cg130_pc2 (both direct all-bead BB+SC* in the
           shared global coordinate frame AND rigid-body all-atom projection of each
           6CM9 neighbor chain onto its frame BB beads, with per-chain fit RMSD QC),
       (c) All 10 frames of 27-chain atom_pc1 (CA-level trajectory comparison).
  3. Direct steric occlusion / binding-wall proximity check of real docked ligand poses
     against all 24 stripped neighbor chains:
       - Box 1: all 300 Step 4 candidates (DSDPFlex best frame, DSDP rigid best frame,
         plus F02/F03/F04), highlighting Top-50, Pareto-109, and PCB/apolar fragments.
       - Box 2: all 129 Step 4 candidates (DSDPFlex W113 best frame & F03/F04, plus
         DSDP rigid F09), highlighting the 5 probes (DLC27, D1, B9, BafA1, CMA).
       Evaluated under (i) same-frame rigid-body all-atom neighbors, (ii) same-frame
       CG all-beads, and (iii) local-aligned mapping onto native 27-chain 6CM9.
  4. Missing-loop gaps (R:27-63 [37aa], R:149-179 [31aa; 158-167 resolved as Chain J
     on AP1-s1 Chain Q!], P:139-145 [7aa], plus F05-06 broken bond R:67//68), artificial
     chain termini (K:4/16, P:2/423, R:6/204), and Step 1.3 ACE/NME caps vs Box 1/2 and
     all docked Top ligand poses.
  5. Quantitative comparison of candidate chain-selection subsets (R, P+R, K+P+R,
     K+P+R+nearest-neighbors, Protomer-2 9-chain, Full 27-chain).

Outputs under 10177/phase3/step2_1/:
  - kpr_vs_24neighbors_6cm9_contacts.csv
  - neighbors_vs_boxes_10frames.csv
  - ligands_vs_neighbors_box1.csv
  - ligands_vs_neighbors_box2.csv
  - missing_loops_and_termini_audit.csv
  - ligands_vs_termini_and_gaps.csv
  - chain_selection_options_comparison.csv
  - step2_1_summary.json
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from Bio.PDB import Chain, Model, PDBParser, Structure
from Bio.PDB.SASA import ShrakeRupley
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------
OUT_DIR = Path("10177/phase3/step2_1")
PDB_6CM9 = Path("projects/struct_prior/10177/6cm9_C3_rename_clean_centered.pdb")
CG130_PC2_PDB = Path("10177/resume_0/0049_0048350/pca-2.pdb")
ATOM_PC1_PDB = Path("10177/atom_10177_local_0/0049_0048350/pca-1.pdb")
ALLATOM_DIR = Path("10177/local_backmap_RKP_cg130_pc2/allatom_clean")
RELAXED_DIR = Path("10177/phase3/step1_3/relaxed_pdbs")
BOX_CFG_PATH = Path("10177/trackb_prep/pockets/box_configs.json")

STEP4_DOCK_DIR = Path("10177/trackb_step4/docking")
STEP4_ANALYSIS_DIR = Path("10177/trackb_step4/analysis")
CORE_REGION_JSON = Path("10177/motion_analysis/core_region_analysis.json")

FRAMES = [f"frame_{i:02d}" for i in range(1, 11)]
CORE_CHAINS = ("K", "P", "R")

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
PROTOMER_BY_CHAIN = {
    ch: pname
    for pname, chs in PROTOMER_CHAINS.items()
    for ch in chs
}
ALL_CHAINS = [ch for chs in PROTOMER_CHAINS.values() for ch in chs]
NEIGHBOR_CHAINS = [ch for ch in ALL_CHAINS if ch not in CORE_CHAINS]

# Known truncated termini and internal gap-edge residues in K+P+R (6 segments)
# (chain, resid, kind, charge_in_unrelaxed, description)
TERMINI_AND_GAP_EDGES = [
    ("K", 4,   "N_term_trunc",    "NH3+", "Tetherin N-term truncation (1-3 missing)"),
    ("K", 16,  "C_term_trunc",    "COO-", "Tetherin C-term truncation (17+ missing; membrane-proximal)"),
    ("P", 2,   "N_term_trunc",    "NH3+", "AP1-u1 N-term (res 1 missing)"),
    ("P", 138, "gap_P139_145_C",  "COO-", "AP1-u1 NTD-CTD linker gap left edge (139-145 missing, 7aa)"),
    ("P", 146, "gap_P139_145_N",  "NH3+", "AP1-u1 NTD-CTD linker gap right edge (139-145 missing, 7aa)"),
    ("P", 423, "C_term_native",   "COO-", "AP1-u1 native C-term"),
    ("R", 6,   "N_term_trunc",    "NH3+", "Nef N-term truncation (1-5 missing; myristoylation tail) -> IN BOX 2"),
    ("R", 26,  "gap_R27_63_C",    "COO-", "Nef flexible loop gap left edge (27-63 missing, 37aa)"),
    ("R", 64,  "gap_R27_63_N",    "NH3+", "Nef acidic-cluster gap right edge (27-63 missing; E64-65) -> BOX 1 ANCHOR"),
    ("R", 148, "gap_R149_179_C",  "COO-", "Nef internal-loop gap left edge (149-179 missing, 31aa; 158-167=Chain J)"),
    ("R", 180, "gap_R149_179_N",  "NH3+", "Nef internal-loop gap right edge (149-179 missing, 31aa; 158-167=Chain J)"),
    ("R", 204, "C_term_trunc",    "COO-", "Nef C-term truncation (205-206 missing)"),
]


# ---------------------------------------------------------------------------
# Structure & geometry helpers
# ---------------------------------------------------------------------------
def parse_pdb_single(path: Path, heavy_only: bool = True) -> dict:
    """Parse first MODEL of a PDB into numpy arrays."""
    coords, chains, resids, resnames, anames = [], [], [], [], []
    with open(path, "r") as f:
        for line in f:
            if line.startswith("ENDMDL"):
                break
            if not line.startswith(("ATOM  ", "HETATM")):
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
            if heavy_only and is_h:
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


def parse_multimodel_pdb(path: Path, atom_filter: Optional[Set[str]] = None) -> List[dict]:
    """Parse all MODEL blocks of a multi-model PDB."""
    models: List[dict] = []
    coords, chains, resids, resnames, anames = [], [], [], [], []

    def flush():
        nonlocal coords, chains, resids, resnames, anames
        if coords:
            models.append({
                "coords": np.asarray(coords, dtype=np.float64),
                "chains": np.asarray(chains, dtype="<U1"),
                "resids": np.asarray(resids, dtype=np.int32),
                "resnames": np.asarray(resnames, dtype="<U4"),
                "anames": np.asarray(anames, dtype="<U4"),
            })
            coords, chains, resids, resnames, anames = [], [], [], [], []

    with open(path, "r") as f:
        for line in f:
            if line.startswith("MODEL"):
                flush()
            elif line.startswith("ENDMDL"):
                flush()
            elif line.startswith(("ATOM  ", "HETATM")):
                aname = line[12:16].strip()
                if atom_filter is not None and aname not in atom_filter:
                    continue
                coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
                chains.append(line[21])
                resids.append(int(line[22:26].strip()))
                resnames.append(line[17:20].strip())
                anames.append(aname)
    flush()
    return models


def parse_pdbqt_model0_heavy(path: Path) -> np.ndarray:
    """Parse heavy atom coordinates of MODEL 0 in a docked PDBQT file."""
    coords = []
    seen_model = False
    in_model = False
    with open(path, "r", errors="ignore") as f:
        for line in f:
            if line.startswith("MODEL"):
                if seen_model:
                    break
                seen_model = True
                in_model = True
                continue
            if line.startswith("ENDMDL") and in_model:
                break
            if line.startswith(("ATOM  ", "HETATM")):
                atype = line[77:79].strip()
                if not atype:
                    parts = line.split()
                    atype = parts[-1] if parts else ""
                if atype in ("H", "HD"):
                    continue
                coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    return np.asarray(coords, dtype=np.float64)


def kabsch_transform(mobile: np.ndarray, target: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Find rotation R and centroids (cm, ct) mapping mobile -> target: x' = (x - cm) @ R.T + ct."""
    cm = mobile.mean(axis=0)
    ct = target.mean(axis=0)
    P = mobile - cm
    Q = target - ct
    U, _, Vt = np.linalg.svd(P.T @ Q)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    aligned = P @ R.T + ct
    rmsd = float(np.sqrt(np.mean(np.sum((aligned - target) ** 2, axis=-1))))
    return R, cm, ct, rmsd


def apply_transform(pts: np.ndarray, R: np.ndarray, cm: np.ndarray, ct: np.ndarray) -> np.ndarray:
    return (pts - cm) @ R.T + ct


def signed_dist_to_box(pts: np.ndarray, center: np.ndarray, size: np.ndarray) -> np.ndarray:
    """Signed Euclidean distance from points to an axis-aligned box.
    > 0 : outside box (exact distance to nearest face/edge/corner)
    <= 0 : inside or on box boundary (-depth to nearest face).
    """
    half = 0.5 * size
    q = np.abs(pts - center[None, :]) - half[None, :]
    outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
    inside = np.minimum(np.max(q, axis=1), 0.0)
    return outside + inside


def point_to_segment_dist(pts: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Minimum Euclidean distance from each point in pts to line segment [a, b]."""
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-12:
        return np.linalg.norm(pts - a[None, :], axis=1)
    t = np.clip(((pts - a[None, :]) @ ab) / denom, 0.0, 1.0)
    proj = a[None, :] + t[:, None] * ab[None, :]
    return np.linalg.norm(pts - proj, axis=1)


def compute_box_centers_6cm9(st6: dict, box_cfg: dict) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Box 1 and Box 2 centers on native 6CM9 using exact Step 2 formula."""
    b1_def = box_cfg["box1_definition"]
    b2_def = box_cfg["box2_definition"]

    m_k = (st6["chains"] == "K") & np.isin(st6["resids"], b1_def["K_anchors"])
    m_r1 = (st6["chains"] == "R") & np.isin(st6["resids"], b1_def["R_anchors"])
    m_p_all = (st6["chains"] == "P") & np.isin(st6["resids"], b1_def["P_ternary_anchors"])
    c_k = st6["coords"][m_k].mean(axis=0)
    c_r = st6["coords"][m_r1].mean(axis=0)
    c_p = st6["coords"][m_p_all].mean(axis=0)
    b1_center = 0.5 * (0.5 * (c_k + c_p) + c_r)

    m_b2_core = (st6["chains"] == "R") & np.isin(st6["resids"], b2_def["R_core_anchors"])
    m_b2_groove = (st6["chains"] == "R") & np.isin(st6["resids"], b2_def["R_groove_residues"])
    c_b2_core = st6["coords"][m_b2_core].mean(axis=0)
    c_b2_groove = st6["coords"][m_b2_groove].mean(axis=0)
    b2_center = 0.75 * c_b2_core + 0.25 * c_b2_groove
    return b1_center, b2_center


def compute_pairwise_bsa_6cm9(pdb_path: Path, core_chains: Sequence[str], neighbor_chains: Sequence[str]) -> Dict[str, dict]:
    """Compute Shrake-Rupley SASA and BSA between each neighbor chain and K, P, P_NTD, P_CTD, R, K+P+R."""
    parser = PDBParser(QUIET=True)
    struct = parser.get_structure("6cm9", str(pdb_path))
    model = struct[0]
    sr = ShrakeRupley(probe_radius=1.40, n_points=100)

    def make_sub_model(chain_specs: List[Tuple[str, Optional[Tuple[int, int]]]]) -> Model.Model:
        m = Model.Model(0)
        for ch_id, rng in chain_specs:
            orig_ch = model[ch_id]
            new_ch = Chain.Chain(ch_id)
            for res in orig_ch:
                rid = res.id[1]
                if rng is not None and not (rng[0] <= rid <= rng[1]):
                    continue
                new_ch.add(res.copy())
            m.add(new_ch)
        return m

    def calc_sasa(chain_specs: List[Tuple[str, Optional[Tuple[int, int]]]]) -> float:
        m = make_sub_model(chain_specs)
        sr.compute(m, level="M")
        return float(m.sasa)

    # Precompute isolated SASA for core subsets
    sasa_core = {
        "K": calc_sasa([("K", None)]),
        "P": calc_sasa([("P", None)]),
        "P_NTD": calc_sasa([("P", (2, 138))]),
        "P_CTD": calc_sasa([("P", (146, 423))]),
        "R": calc_sasa([("R", None)]),
        "KPR": calc_sasa([("K", None), ("P", None), ("R", None)]),
    }

    # Precompute heavy coordinates for quick distance pre-filter (only compute SASA if min dist < 10 A)
    chain_coords = {}
    for ch_id in ALL_CHAINS:
        pts = [atom.get_coord() for res in model[ch_id] for atom in res]
        chain_coords[ch_id] = np.asarray(pts, dtype=np.float64)
    p_ntd_pts = np.asarray([atom.get_coord() for res in model["P"] if res.id[1] <= 138 for atom in res], dtype=np.float64)
    p_ctd_pts = np.asarray([atom.get_coord() for res in model["P"] if res.id[1] >= 146 for atom in res], dtype=np.float64)
    kpr_pts = np.vstack([chain_coords["K"], chain_coords["P"], chain_coords["R"]])

    results: Dict[str, dict] = {}
    for nb in neighbor_chains:
        nb_pts = chain_coords[nb]
        d_kpr = float(cdist(nb_pts, kpr_pts).min())
        entry = {
            "bsa_K_A2": 0.0,
            "bsa_P_A2": 0.0,
            "bsa_P_NTD_A2": 0.0,
            "bsa_P_CTD_A2": 0.0,
            "bsa_R_A2": 0.0,
            "bsa_KPR_A2": 0.0,
        }
        if d_kpr < 10.0:
            sasa_nb = calc_sasa([(nb, None)])
            # Total KPR
            s_comb = calc_sasa([("K", None), ("P", None), ("R", None), (nb, None)])
            entry["bsa_KPR_A2"] = round(max(0.0, 0.5 * (sasa_core["KPR"] + sasa_nb - s_comb)), 1)
            # Individual core chains/domains
            checks = [
                ("K", [("K", None)], chain_coords["K"]),
                ("P", [("P", None)], chain_coords["P"]),
                ("P_NTD", [("P", (2, 138))], p_ntd_pts),
                ("P_CTD", [("P", (146, 423))], p_ctd_pts),
                ("R", [("R", None)], chain_coords["R"]),
            ]
            for label, spec, pts_ref in checks:
                if float(cdist(nb_pts, pts_ref).min()) < 10.0:
                    sc = calc_sasa(spec + [(nb, None)])
                    entry[f"bsa_{label}_A2"] = round(max(0.0, 0.5 * (sasa_core[label] + sasa_nb - sc)), 1)
        results[nb] = entry
    return results


def build_rigid_allatom_neighbors_for_frame(
    st6: dict,
    cg_frame: dict,
) -> Tuple[dict, Dict[str, float]]:
    """Rigid-body project each 6CM9 neighbor chain (all heavy atoms) onto its CG BB beads in cg_frame.
    Returns (combined neighbor heavy-atom dict, per-chain BB fit RMSD dict).
    """
    all_coords, all_chains, all_resids, all_resnames, all_anames = [], [], [], [], []
    fit_rmsds: Dict[str, float] = {}

    for ch in NEIGHBOR_CHAINS:
        m6_ch = st6["chains"] == ch
        m6_ca = m6_ch & (st6["anames"] == "CA")
        mcg_bb = (cg_frame["chains"] == ch) & (cg_frame["anames"] == "BB")

        ca_rids = st6["resids"][m6_ca]
        bb_rids = cg_frame["resids"][mcg_bb]
        # Verify residue ordering match
        if not np.array_equal(ca_rids, bb_rids):
            # Align by common residue id intersection
            ca_map = {int(r): xyz for r, xyz in zip(ca_rids, st6["coords"][m6_ca])}
            bb_map = {int(r): xyz for r, xyz in zip(bb_rids, cg_frame["coords"][mcg_bb])}
            common = sorted(set(ca_map) & set(bb_map))
            src = np.asarray([ca_map[r] for r in common], dtype=np.float64)
            dst = np.asarray([bb_map[r] for r in common], dtype=np.float64)
        else:
            src = st6["coords"][m6_ca]
            dst = cg_frame["coords"][mcg_bb]

        R, cm, ct, rmsd = kabsch_transform(src, dst)
        fit_rmsds[ch] = round(rmsd, 3)

        proj_xyz = apply_transform(st6["coords"][m6_ch], R, cm, ct)
        all_coords.append(proj_xyz)
        all_chains.append(st6["chains"][m6_ch])
        all_resids.append(st6["resids"][m6_ch])
        all_resnames.append(st6["resnames"][m6_ch])
        all_anames.append(st6["anames"][m6_ch])

    nb_struct = {
        "coords": np.vstack(all_coords),
        "chains": np.concatenate(all_chains),
        "resids": np.concatenate(all_resids),
        "resnames": np.concatenate(all_resnames),
        "anames": np.concatenate(all_anames),
    }
    return nb_struct, fit_rmsds


def summarize_nearest_residue(nb_struct: dict, query_xyz: np.ndarray) -> dict:
    """Compute minimum distance and contact counts from query_xyz to nb_struct."""
    D = cdist(query_xyz, nb_struct["coords"])
    min_per_nb = D.min(axis=0)
    idx_min = int(np.argmin(min_per_nb))
    min_d = float(min_per_nb[idx_min])
    ch_min = str(nb_struct["chains"][idx_min])
    rid_min = int(nb_struct["resids"][idx_min])
    rname_min = str(nb_struct["resnames"][idx_min])
    aname_min = str(nb_struct["anames"][idx_min])

    # Per-chain min distance
    ch_dists = {}
    for ch in NEIGHBOR_CHAINS:
        m = nb_struct["chains"] == ch
        if m.any():
            ch_dists[ch] = float(min_per_nb[m].min())

    chains_lt2 = sorted({str(nb_struct["chains"][i]) for i in np.where(min_per_nb < 2.0)[0]})
    chains_lt3 = sorted({str(nb_struct["chains"][i]) for i in np.where(min_per_nb < 3.0)[0]})
    chains_lt45 = sorted({str(nb_struct["chains"][i]) for i in np.where(min_per_nb < 4.5)[0]})
    res_lt45 = sorted({
        f"{nb_struct['chains'][i]}:{nb_struct['resnames'][i]}{nb_struct['resids'][i]}"
        for i in np.where(min_per_nb < 4.5)[0]
    })

    return {
        "min_dist_A": round(min_d, 3),
        "nearest_chain": ch_min,
        "nearest_role": ROLE_BY_CHAIN.get(ch_min, ch_min),
        "nearest_res": f"{ch_min}:{rname_min}{rid_min}",
        "nearest_atom": aname_min,
        "n_pairs_lt2p0": int((D < 2.0).sum()),
        "n_pairs_lt3p0": int((D < 3.0).sum()),
        "n_pairs_lt4p5": int((D < 4.5).sum()),
        "n_pairs_lt6p0": int((D < 6.0).sum()),
        "chains_lt2p0": ";".join(chains_lt2),
        "chains_lt3p0": ";".join(chains_lt3),
        "chains_lt4p5": ";".join(chains_lt45),
        "res_lt4p5": ";".join(res_lt45[:12]),
        "ch_dists": ch_dists,
    }


# ---------------------------------------------------------------------------
# Main audit pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Phase 3 Step 2.1: Complete 27-Chain Spatial Boundary & Chain-Selection Audit ===")

    box_cfg = json.load(open(BOX_CFG_PATH))
    st6 = parse_pdb_single(PDB_6CM9, heavy_only=True)
    cg_models = parse_multimodel_pdb(CG130_PC2_PDB, atom_filter=None)
    at_models = parse_multimodel_pdb(ATOM_PC1_PDB, atom_filter={"CA"})
    assert len(cg_models) == 10 and len(at_models) == 10

    b1_center_6cm9, b2_center_6cm9 = compute_box_centers_6cm9(st6, box_cfg)
    b1_size = np.array([26.0, 26.0, 26.0], dtype=np.float64)
    b2_size = np.array([20.0, 20.0, 20.0], dtype=np.float64)
    print(f"Native 6CM9 Box 1 center: {np.round(b1_center_6cm9, 3)} (26^3 A)")
    print(f"Native 6CM9 Box 2 center: {np.round(b2_center_6cm9, 3)} (20^3 A)")

    # -----------------------------------------------------------------------
    # Module 1: 27-chain 6CM9 contact network & BSA between K+P+R and 24 neighbors
    # -----------------------------------------------------------------------
    print("\n[Module 1] Computing 6CM9 24-neighbor contact network, BSA & Box boundaries...")
    bsa_map = compute_pairwise_bsa_6cm9(PDB_6CM9, CORE_CHAINS, NEIGHBOR_CHAINS)

    m6_k = st6["chains"] == "K"
    m6_p = st6["chains"] == "P"
    m6_p_ntd = m6_p & (st6["resids"] <= 138)
    m6_p_ctd = m6_p & (st6["resids"] >= 146)
    m6_r = st6["chains"] == "R"
    m6_r_nterm = m6_r & (st6["resids"] <= 26)
    m6_r_core = m6_r & (st6["resids"] >= 64)
    m6_kpr = np.isin(st6["chains"], list(CORE_CHAINS))

    b1_def = box_cfg["box1_definition"]
    b2_def = box_cfg["box2_definition"]
    m6_b1_anc = (
        ((st6["chains"] == "K") & np.isin(st6["resids"], b1_def["K_anchors"]))
        | ((st6["chains"] == "R") & np.isin(st6["resids"], b1_def["R_anchors"]))
        | ((st6["chains"] == "P") & np.isin(st6["resids"], b1_def["P_ternary_anchors"]))
    )
    m6_b2_anc = (st6["chains"] == "R") & np.isin(st6["resids"], b2_def["R_core_anchors"])

    mod1_rows = []
    for ch in NEIGHBOR_CHAINS:
        m = st6["chains"] == ch
        pts = st6["coords"][m]
        rids = st6["resids"][m]
        rnames = st6["resnames"][m]
        m_ca = m & (st6["anames"] == "CA")
        ca_pts = st6["coords"][m_ca]
        uniq_rids = sorted(set(int(r) for r in rids))

        d_k = cdist(pts, st6["coords"][m6_k])
        d_p = cdist(pts, st6["coords"][m6_p])
        d_pntd = cdist(pts, st6["coords"][m6_p_ntd])
        d_pctd = cdist(pts, st6["coords"][m6_p_ctd])
        d_r = cdist(pts, st6["coords"][m6_r])
        d_rnt = cdist(pts, st6["coords"][m6_r_nterm])
        d_rco = cdist(pts, st6["coords"][m6_r_core])
        d_kpr = cdist(pts, st6["coords"][m6_kpr])

        ca_kpr = st6["coords"][m6_kpr & (st6["anames"] == "CA")]
        ca_contacts_10 = int((cdist(ca_pts, ca_kpr) < 10.0).sum())

        sd_b1 = signed_dist_to_box(pts, b1_center_6cm9, b1_size)
        sd_b2 = signed_dist_to_box(pts, b2_center_6cm9, b2_size)
        in_b1 = sd_b1 <= 0.0
        in_b2 = sd_b2 <= 0.0
        res_in_b1 = sorted({f"{rnames[i]}{rids[i]}" for i in np.where(in_b1)[0]})
        res_in_b2 = sorted({f"{rnames[i]}{rids[i]}" for i in np.where(in_b2)[0]})

        d_b1_anc = float(cdist(pts, st6["coords"][m6_b1_anc]).min())
        d_b2_anc = float(cdist(pts, st6["coords"][m6_b2_anc]).min())
        idx_b1_min = int(np.argmin(sd_b1))
        idx_b2_min = int(np.argmin(sd_b2))

        bsa_e = bsa_map[ch]
        mod1_rows.append({
            "chain": ch,
            "protomer": PROTOMER_BY_CHAIN[ch],
            "role": ROLE_BY_CHAIN[ch],
            "n_res": len(uniq_rids),
            "res_range": f"{uniq_rids[0]}-{uniq_rids[-1]}",
            "min_dist_KPR_A": round(float(d_kpr.min()), 2),
            "contacts_lt4p5_KPR": int((d_kpr < 4.5).sum()),
            "ca_contacts_lt10_KPR": ca_contacts_10,
            "bsa_KPR_A2": bsa_e["bsa_KPR_A2"],
            "min_dist_K_A": round(float(d_k.min()), 2),
            "bsa_K_A2": bsa_e["bsa_K_A2"],
            "min_dist_P_A": round(float(d_p.min()), 2),
            "bsa_P_A2": bsa_e["bsa_P_A2"],
            "min_dist_P_NTD_A": round(float(d_pntd.min()), 2),
            "bsa_P_NTD_A2": bsa_e["bsa_P_NTD_A2"],
            "min_dist_P_CTD_A": round(float(d_pctd.min()), 2),
            "bsa_P_CTD_A2": bsa_e["bsa_P_CTD_A2"],
            "min_dist_R_A": round(float(d_r.min()), 2),
            "min_dist_R_Nterm_A": round(float(d_rnt.min()), 2),
            "min_dist_R_Core_A": round(float(d_rco.min()), 2),
            "bsa_R_A2": bsa_e["bsa_R_A2"],
            "box1_signed_dist_A": round(float(sd_b1.min()), 2),
            "box1_n_atoms_inside": int(in_b1.sum()),
            "box1_res_inside": ";".join(res_in_b1[:15]),
            "box1_nearest_res": f"{ch}:{rnames[idx_b1_min]}{rids[idx_b1_min]}",
            "box1_anchor_min_dist_A": round(d_b1_anc, 2),
            "box2_signed_dist_A": round(float(sd_b2.min()), 2),
            "box2_n_atoms_inside": int(in_b2.sum()),
            "box2_res_inside": ";".join(res_in_b2[:15]),
            "box2_nearest_res": f"{ch}:{rnames[idx_b2_min]}{rids[idx_b2_min]}",
            "box2_anchor_min_dist_A": round(d_b2_anc, 2),
        })

    df_mod1 = pd.DataFrame(mod1_rows).sort_values("min_dist_KPR_A")
    df_mod1.to_csv(OUT_DIR / "kpr_vs_24neighbors_6cm9_contacts.csv", index=False)

    # Check Arf1 GTP P-loop (res 24-32 on chains M, O, D, F, V, X) distances to Box 1 / Box 2
    arf1_gtp_info = {}
    for ch in ("M", "O", "D", "F", "V", "X"):
        m_ploop = (st6["chains"] == ch) & (st6["resids"] >= 24) & (st6["resids"] <= 32)
        if m_ploop.any():
            pts_p = st6["coords"][m_ploop]
            arf1_gtp_info[ch] = {
                "role": ROLE_BY_CHAIN[ch],
                "ploop_centroid_to_box1_center_A": round(float(np.linalg.norm(pts_p.mean(axis=0) - b1_center_6cm9)), 2),
                "ploop_min_to_box1_face_A": round(float(signed_dist_to_box(pts_p, b1_center_6cm9, b1_size).min()), 2),
                "ploop_min_to_box2_face_A": round(float(signed_dist_to_box(pts_p, b2_center_6cm9, b2_size).min()), 2),
            }

    print("  Top 8 closest neighbor chains to K+P+R in native 6CM9:")
    for _, r in df_mod1.head(8).iterrows():
        print(
            f"    {r['chain']} ({r['role']:12s}): min_KPR={r['min_dist_KPR_A']:5.2f}A, "
            f"BSA_KPR={r['bsa_KPR_A2']:6.1f} (P_NTD={r['bsa_P_NTD_A2']:5.1f}, P_CTD={r['bsa_P_CTD_A2']:5.1f}, R={r['bsa_R_A2']:5.1f}), "
            f"Box1_sd={r['box1_signed_dist_A']:6.2f}A (in={r['box1_n_atoms_inside']}), "
            f"Box2_sd={r['box2_signed_dist_A']:6.2f}A (in={r['box2_n_atoms_inside']})"
        )

    # -----------------------------------------------------------------------
    # Module 2: 10-frame cg130_pc2 (CG beads + Rigid-AA projection) & atom_pc1
    # -----------------------------------------------------------------------
    print("\n[Module 2] Scanning 24 neighbor chains vs Box 1 & Box 2 across 10 cg130_pc2 frames...")
    rigid_aa_neighbors_by_frame: Dict[str, dict] = {}
    cg_neighbors_by_frame: Dict[str, dict] = {}
    rigid_fit_rmsd_summary: Dict[str, Dict[str, float]] = {}

    mod2_rows = []
    # Also store native 6CM9 row per neighbor chain for direct comparison
    for _, r in df_mod1.iterrows():
        ch = r["chain"]
        mod2_rows.append({
            "frame": "6CM9_ref",
            "chain": ch,
            "protomer": r["protomer"],
            "role": r["role"],
            "rigid_fit_rmsd_A": 0.0,
            "aa_box1_signed_dist_A": r["box1_signed_dist_A"],
            "aa_box1_atoms_inside": r["box1_n_atoms_inside"],
            "aa_box1_nearest_res": r["box1_nearest_res"],
            "aa_box1_anchor_min_dist_A": r["box1_anchor_min_dist_A"],
            "aa_box2_signed_dist_A": r["box2_signed_dist_A"],
            "aa_box2_atoms_inside": r["box2_n_atoms_inside"],
            "aa_box2_nearest_res": r["box2_nearest_res"],
            "aa_box2_anchor_min_dist_A": r["box2_anchor_min_dist_A"],
            "cg_box1_signed_dist_A": np.nan,
            "cg_box1_beads_inside": 0,
            "cg_box2_signed_dist_A": np.nan,
            "cg_box2_beads_inside": 0,
            "aa_min_dist_KPR_A": r["min_dist_KPR_A"],
            "aa_clash_lt2p0_KPR": 0,
        })

    # Load all-atom core K+P+R per frame for KPR-neighbor distance & box anchor checks
    aa_core_by_frame: Dict[str, dict] = {}
    for idx_f, fid in enumerate(FRAMES):
        aa_core_by_frame[fid] = parse_pdb_single(ALLATOM_DIR / f"{fid}_core_RKP_allatom.pdb", heavy_only=True)
        cg_m = cg_models[idx_f]
        nb_aa, fit_rmsds = build_rigid_allatom_neighbors_for_frame(st6, cg_m)
        rigid_aa_neighbors_by_frame[fid] = nb_aa
        rigid_fit_rmsd_summary[fid] = fit_rmsds

        m_cg_nb = np.isin(cg_m["chains"], NEIGHBOR_CHAINS)
        cg_nb = {k: v[m_cg_nb] for k, v in cg_m.items()}
        cg_neighbors_by_frame[fid] = cg_nb

        f_box = box_cfg["frames"][fid]
        b1_c = np.array([f_box["box1"]["center_x"], f_box["box1"]["center_y"], f_box["box1"]["center_z"]], dtype=np.float64)
        b1_s = np.array([f_box["box1"]["size_x"], f_box["box1"]["size_y"], f_box["box1"]["size_z"]], dtype=np.float64)
        b2_c = np.array([f_box["box2"]["center_x"], f_box["box2"]["center_y"], f_box["box2"]["center_z"]], dtype=np.float64)
        b2_s = np.array([f_box["box2"]["size_x"], f_box["box2"]["size_y"], f_box["box2"]["size_z"]], dtype=np.float64)

        st_core = aa_core_by_frame[fid]
        core_tree = cKDTree(st_core["coords"])
        m_b1_anc = (
            ((st_core["chains"] == "K") & np.isin(st_core["resids"], b1_def["K_anchors"]))
            | ((st_core["chains"] == "R") & np.isin(st_core["resids"], b1_def["R_anchors"]))
            | ((st_core["chains"] == "P") & np.isin(st_core["resids"], b1_def["P_ternary_anchors"]))
        )
        m_b2_anc = (st_core["chains"] == "R") & np.isin(st_core["resids"], b2_def["R_core_anchors"])

        for ch in NEIGHBOR_CHAINS:
            m_aa = nb_aa["chains"] == ch
            pts_aa = nb_aa["coords"][m_aa]
            rids_aa = nb_aa["resids"][m_aa]
            rnames_aa = nb_aa["resnames"][m_aa]

            sd1_aa = signed_dist_to_box(pts_aa, b1_c, b1_s)
            sd2_aa = signed_dist_to_box(pts_aa, b2_c, b2_s)
            i1 = int(np.argmin(sd1_aa))
            i2 = int(np.argmin(sd2_aa))

            d1_anc = float(cdist(pts_aa, st_core["coords"][m_b1_anc]).min())
            d2_anc = float(cdist(pts_aa, st_core["coords"][m_b2_anc]).min())
            d_kpr_nn, _ = core_tree.query(pts_aa, k=1)
            kpr_min_d = float(d_kpr_nn.min())
            kpr_clash_2 = int(sum(len(x) for x in core_tree.query_ball_point(pts_aa, r=2.0))) if kpr_min_d < 2.0 else 0

            m_cg = cg_nb["chains"] == ch
            pts_cg = cg_nb["coords"][m_cg]
            sd1_cg = signed_dist_to_box(pts_cg, b1_c, b1_s)
            sd2_cg = signed_dist_to_box(pts_cg, b2_c, b2_s)

            mod2_rows.append({
                "frame": fid,
                "chain": ch,
                "protomer": PROTOMER_BY_CHAIN[ch],
                "role": ROLE_BY_CHAIN[ch],
                "rigid_fit_rmsd_A": fit_rmsds[ch],
                "aa_box1_signed_dist_A": round(float(sd1_aa.min()), 2),
                "aa_box1_atoms_inside": int((sd1_aa <= 0.0).sum()),
                "aa_box1_nearest_res": f"{ch}:{rnames_aa[i1]}{rids_aa[i1]}",
                "aa_box1_anchor_min_dist_A": round(d1_anc, 2),
                "aa_box2_signed_dist_A": round(float(sd2_aa.min()), 2),
                "aa_box2_atoms_inside": int((sd2_aa <= 0.0).sum()),
                "aa_box2_nearest_res": f"{ch}:{rnames_aa[i2]}{rids_aa[i2]}",
                "aa_box2_anchor_min_dist_A": round(d2_anc, 2),
                "cg_box1_signed_dist_A": round(float(sd1_cg.min()), 2),
                "cg_box1_beads_inside": int((sd1_cg <= 0.0).sum()),
                "cg_box2_signed_dist_A": round(float(sd2_cg.min()), 2),
                "cg_box2_beads_inside": int((sd2_cg <= 0.0).sum()),
                "aa_min_dist_KPR_A": round(kpr_min_d, 2),
                "aa_clash_lt2p0_KPR": kpr_clash_2,
            })

    df_mod2 = pd.DataFrame(mod2_rows)
    df_mod2.to_csv(OUT_DIR / "neighbors_vs_boxes_10frames.csv", index=False)

    # Also compute atom_pc1 CA-level comparison for same-protomer neighbors (J,L,M,N,O,Q) + closest cross-protomer
    atom_pc1_box_dist = {}
    for ch in ("J", "L", "M", "N", "O", "Q", "F", "X", "U", "W"):
        b1_list, b2_list = [], []
        for idx_f in range(10):
            am = at_models[idx_f]
            m_ch = am["chains"] == ch
            m_b1 = (
                ((am["chains"] == "K") & np.isin(am["resids"], b1_def["K_anchors"]))
                | ((am["chains"] == "R") & np.isin(am["resids"], b1_def["R_anchors"]))
                | ((am["chains"] == "P") & np.isin(am["resids"], b1_def["P_ternary_anchors"]))
            )
            m_b2 = (am["chains"] == "R") & np.isin(am["resids"], b2_def["R_core_anchors"])
            b1_list.append(round(float(cdist(am["coords"][m_ch], am["coords"][m_b1]).min()), 2))
            b2_list.append(round(float(cdist(am["coords"][m_ch], am["coords"][m_b2]).min()), 2))
        atom_pc1_box_dist[ch] = {
            "role": ROLE_BY_CHAIN[ch],
            "box1_anchor_CA_min_range_A": [min(b1_list), max(b1_list)],
            "box2_anchor_CA_min_range_A": [min(b2_list), max(b2_list)],
            "per_frame_box1_CA_A": b1_list,
            "per_frame_box2_CA_A": b2_list,
        }

    # Print summary of neighbors intruding or coming within 6 A of Box 1 / Box 2 across 10 frames
    df_m2_f = df_mod2[df_mod2["frame"] != "6CM9_ref"]
    near_b1 = df_m2_f[df_m2_f["aa_box1_signed_dist_A"] < 6.0].groupby("chain").agg(
        role=("role", "first"),
        min_sd=("aa_box1_signed_dist_A", "min"),
        max_atoms_in=("aa_box1_atoms_inside", "max"),
        n_frames_inside=("aa_box1_atoms_inside", lambda s: int((s > 0).sum())),
        min_anchor_dist=("aa_box1_anchor_min_dist_A", "min"),
    ).sort_values("min_sd")
    near_b2 = df_m2_f[df_m2_f["aa_box2_signed_dist_A"] < 6.0].groupby("chain").agg(
        role=("role", "first"),
        min_sd=("aa_box2_signed_dist_A", "min"),
        max_atoms_in=("aa_box2_atoms_inside", "max"),
        n_frames_inside=("aa_box2_atoms_inside", lambda s: int((s > 0).sum())),
        min_anchor_dist=("aa_box2_anchor_min_dist_A", "min"),
    ).sort_values("min_sd")
    print("  Neighbors within 6 A of Box 1 across 10 cg130_pc2 frames:")
    print(near_b1.to_string() if len(near_b1) else "    NONE")
    print("  Neighbors within 6 A of Box 2 across 10 cg130_pc2 frames:")
    print(near_b2.to_string() if len(near_b2) else "    NONE")

    all_fit_rmsds = [v for fd in rigid_fit_rmsd_summary.values() for v in fd.values()]
    print(f"  Rigid-body all-atom projection QC across 24 chains x 10 frames: median fit RMSD = {np.median(all_fit_rmsds):.3f} A, max = {max(all_fit_rmsds):.3f} A")

    # -----------------------------------------------------------------------
    # Module 3: Real docked ligand poses vs 24 stripped neighbor chains
    # -----------------------------------------------------------------------
    print("\n[Module 3] Checking real docked ligand poses vs 24 stripped neighbor chains...")

    # Precompute Kabsch maps from each frame's core KPR / P_CTD / R_Core to native 6CM9
    m6_nb = np.isin(st6["chains"], NEIGHBOR_CHAINS)
    nb6_struct = {k: v[m6_nb] for k, v in st6.items()}

    def get_ca_map(st: dict, chains_sel: Sequence[str], resid_min: Optional[int] = None, resid_max: Optional[int] = None) -> Dict[Tuple[str, int], np.ndarray]:
        m = np.isin(st["chains"], list(chains_sel)) & (st["anames"] == "CA")
        if resid_min is not None:
            m &= (st["resids"] >= resid_min)
        if resid_max is not None:
            m &= (st["resids"] <= resid_max)
        return {(str(c), int(r)): xyz for c, r, xyz in zip(st["chains"][m], st["resids"][m], st["coords"][m])}

    ca6_kpr = get_ca_map(st6, CORE_CHAINS)
    ca6_pctd = get_ca_map(st6, ("P",), 146, 423)
    ca6_rcore = get_ca_map(st6, ("R",), 64, 204)

    frame_to_6cm9_xforms: Dict[str, dict] = {}
    for fid in FRAMES:
        stc = aa_core_by_frame[fid]
        xforms = {}
        for tag, ref_map, chs, rmin, rmax in [
            ("KPR", ca6_kpr, CORE_CHAINS, None, None),
            ("P_CTD", ca6_pctd, ("P",), 146, 423),
            ("R_Core", ca6_rcore, ("R",), 64, 204),
        ]:
            cur_map = get_ca_map(stc, chs, rmin, rmax)
            common = sorted(set(ref_map) & set(cur_map))
            src = np.asarray([cur_map[k] for k in common], dtype=np.float64)
            dst = np.asarray([ref_map[k] for k in common], dtype=np.float64)
            xforms[tag] = kabsch_transform(src, dst)
        frame_to_6cm9_xforms[fid] = xforms

    # Load Box 1 & Box 2 metadata
    df_b1_all = pd.read_csv(STEP4_ANALYSIS_DIR / "step4_box1_refined_all300.csv")
    df_b1_top50 = pd.read_csv(STEP4_ANALYSIS_DIR / "step4_box1_top50_refined_3d.csv")
    df_b1_pareto = pd.read_csv(STEP4_ANALYSIS_DIR / "step4_box1_pareto_high_le_leads.csv")
    df_b2_all = pd.read_csv(STEP4_ANALYSIS_DIR / "step4_box2_refined_all129.csv")

    top50_ids = set(df_b1_top50["mol_id"].tolist())
    pareto_ids = set(df_b1_pareto["mol_id"].tolist())

    # Evaluate Box 1: all 300 candidates at (box1_flex5 best frame, box1_rigid best frame)
    b1_lig_rows = []
    for _, row in df_b1_all.iterrows():
        mid = str(row["mol_id"])
        is_top50 = mid in top50_ids
        is_pareto = mid in pareto_ids
        is_pcb_like = (float(row["TPSA"]) <= 25.0) and (float(row["cLogP"]) >= 4.5) and (int(row["HeavyAtoms"]) <= 22)

        eval_arms = [
            ("box1_flex5", str(row["dsdpflex_best_frame"]), float(row["dsdpflex_best"])),
            ("box1_rigid", str(row["dsdp_rigid_best_frame"]), float(row["dsdp_rigid_best"])),
        ]
        # For Top-50 and Pareto, also inspect frame_02, frame_03, frame_04 explicitly if not already best
        for arm, fid, score in eval_arms:
            pose_path = STEP4_DOCK_DIR / arm / fid / "poses" / f"{mid}_out.pdbqt"
            if not pose_path.exists():
                continue
            lig_xyz = parse_pdbqt_model0_heavy(pose_path)
            if len(lig_xyz) == 0:
                continue

            aa_res = summarize_nearest_residue(rigid_aa_neighbors_by_frame[fid], lig_xyz)
            cg_res = summarize_nearest_residue(cg_neighbors_by_frame[fid], lig_xyz)

            # Map pose onto native 6CM9 via KPR, P_CTD, and R_Core
            mapped_min = {}
            mapped_ch = {}
            for tag in ("KPR", "P_CTD", "R_Core"):
                R, cm, ct, _ = frame_to_6cm9_xforms[fid][tag]
                lig_6 = apply_transform(lig_xyz, R, cm, ct)
                D6 = cdist(lig_6, nb6_struct["coords"])
                idx_nb = int(np.argmin(D6.min(axis=0)))
                mapped_min[tag] = round(float(D6.min()), 3)
                mapped_ch[tag] = str(nb6_struct["chains"][idx_nb])

            b1_lig_rows.append({
                "mol_id": mid,
                "source": row["source"],
                "HeavyAtoms": int(row["HeavyAtoms"]),
                "cLogP": float(row["cLogP"]),
                "TPSA": float(row["TPSA"]),
                "is_top50": is_top50,
                "is_pareto": is_pareto,
                "is_pcb_apolar_frag": is_pcb_like,
                "arm": arm,
                "frame": fid,
                "score": round(score, 3),
                "aa_min_dist_nb_A": aa_res["min_dist_A"],
                "aa_nearest_chain": aa_res["nearest_chain"],
                "aa_nearest_role": aa_res["nearest_role"],
                "aa_nearest_res": aa_res["nearest_res"],
                "aa_pairs_lt2p0": aa_res["n_pairs_lt2p0"],
                "aa_pairs_lt3p0": aa_res["n_pairs_lt3p0"],
                "aa_pairs_lt4p5": aa_res["n_pairs_lt4p5"],
                "aa_chains_lt4p5": aa_res["chains_lt4p5"],
                "aa_res_lt4p5": aa_res["res_lt4p5"],
                "cg_min_dist_nb_A": cg_res["min_dist_A"],
                "cg_nearest_chain": cg_res["nearest_chain"],
                "map6_KPR_min_A": mapped_min["KPR"],
                "map6_KPR_chain": mapped_ch["KPR"],
                "map6_PCTD_min_A": mapped_min["P_CTD"],
                "map6_PCTD_chain": mapped_ch["P_CTD"],
                "map6_RCore_min_A": mapped_min["R_Core"],
                "map6_RCore_chain": mapped_ch["R_Core"],
            })

    df_b1_lig = pd.DataFrame(b1_lig_rows)
    df_b1_lig.to_csv(OUT_DIR / "ligands_vs_neighbors_box1.csv", index=False)

    # Evaluate Box 2: all 129 candidates at (box2_w113 best frame, box2_rigid frame_09, box2_w113 frame_03)
    b2_lig_rows = []
    # Also load frame_03 w113 score table
    df_b2_w113_f03 = pd.read_csv(STEP4_DOCK_DIR / "box2_w113" / "frame_03" / "scores_frame_03.csv").set_index("mol_id")["top1_score"].to_dict()
    for _, row in df_b2_all.iterrows():
        mid = str(row["mol_id"])
        role = str(row["role"])
        is_probe = ("probe" in role) or ("ctrl" in role and "approved" not in role) or mid.startswith("PROBE_")
        eval_arms = [
            ("box2_w113_best", "box2_w113", str(row["w113_best_frame"]), float(row["w113_best10"])),
            ("box2_rigid_f09", "box2_rigid", "frame_09", float(row["dsdp_rigid_f09"])),
            ("box2_w113_f03",  "box2_w113", "frame_03", float(df_b2_w113_f03.get(mid, np.nan))),
        ]
        for arm_tag, arm_dir, fid, score in eval_arms:
            pose_path = STEP4_DOCK_DIR / arm_dir / fid / "poses" / f"{mid}_out.pdbqt"
            if not pose_path.exists():
                continue
            lig_xyz = parse_pdbqt_model0_heavy(pose_path)
            if len(lig_xyz) == 0:
                continue

            aa_res = summarize_nearest_residue(rigid_aa_neighbors_by_frame[fid], lig_xyz)
            cg_res = summarize_nearest_residue(cg_neighbors_by_frame[fid], lig_xyz)

            mapped_min, mapped_ch = {}, {}
            for tag in ("KPR", "R_Core"):
                R, cm, ct, _ = frame_to_6cm9_xforms[fid][tag]
                lig_6 = apply_transform(lig_xyz, R, cm, ct)
                D6 = cdist(lig_6, nb6_struct["coords"])
                idx_nb = int(np.argmin(D6.min(axis=0)))
                mapped_min[tag] = round(float(D6.min()), 3)
                mapped_ch[tag] = str(nb6_struct["chains"][idx_nb])

            b2_lig_rows.append({
                "mol_id": mid,
                "source": row["source"],
                "role": role,
                "is_probe": is_probe,
                "arm_tag": arm_tag,
                "frame": fid,
                "score": round(score, 3) if not math.isnan(score) else np.nan,
                "aa_min_dist_nb_A": aa_res["min_dist_A"],
                "aa_nearest_chain": aa_res["nearest_chain"],
                "aa_nearest_role": aa_res["nearest_role"],
                "aa_nearest_res": aa_res["nearest_res"],
                "aa_pairs_lt2p0": aa_res["n_pairs_lt2p0"],
                "aa_pairs_lt3p0": aa_res["n_pairs_lt3p0"],
                "aa_pairs_lt4p5": aa_res["n_pairs_lt4p5"],
                "aa_chains_lt4p5": aa_res["chains_lt4p5"],
                "aa_res_lt4p5": aa_res["res_lt4p5"],
                "cg_min_dist_nb_A": cg_res["min_dist_A"],
                "cg_nearest_chain": cg_res["nearest_chain"],
                "map6_KPR_min_A": mapped_min["KPR"],
                "map6_KPR_chain": mapped_ch["KPR"],
                "map6_RCore_min_A": mapped_min["R_Core"],
                "map6_RCore_chain": mapped_ch["R_Core"],
            })

    df_b2_lig = pd.DataFrame(b2_lig_rows)
    df_b2_lig.to_csv(OUT_DIR / "ligands_vs_neighbors_box2.csv", index=False)

    # Quick printout of occlusion stats
    for label, sub in [
        ("Box1_Flex5_All300", df_b1_lig[df_b1_lig["arm"] == "box1_flex5"]),
        ("Box1_Flex5_Top50",  df_b1_lig[(df_b1_lig["arm"] == "box1_flex5") & (df_b1_lig["is_top50"])]),
        ("Box1_Flex5_Pareto", df_b1_lig[(df_b1_lig["arm"] == "box1_flex5") & (df_b1_lig["is_pareto"])]),
        ("Box1_Rigid_Top50",  df_b1_lig[(df_b1_lig["arm"] == "box1_rigid") & (df_b1_lig["is_top50"])]),
        ("Box2_W113_Best129", df_b2_lig[df_b2_lig["arm_tag"] == "box2_w113_best"]),
        ("Box2_Rigid_F09",    df_b2_lig[df_b2_lig["arm_tag"] == "box2_rigid_f09"]),
        ("Box2_W113_F03",     df_b2_lig[df_b2_lig["arm_tag"] == "box2_w113_f03"]),
    ]:
        n = len(sub)
        lt2 = int((sub["aa_min_dist_nb_A"] < 2.0).sum())
        lt3 = int((sub["aa_min_dist_nb_A"] < 3.0).sum())
        lt45 = int((sub["aa_min_dist_nb_A"] < 4.5).sum())
        med = float(sub["aa_min_dist_nb_A"].median())
        mn = float(sub["aa_min_dist_nb_A"].min())
        top_chs = Counter(sub["aa_nearest_chain"]).most_common(3)
        print(f"  {label:18s} (n={n:3d}): min={mn:5.2f}A, med={med:5.2f}A | <2A:{lt2:3d}, <3A:{lt3:3d}, <4.5A:{lt45:3d} | top_nb={top_chs}")

    # -----------------------------------------------------------------------
    # Module 4: Missing-loop gaps, artificial termini & ACE/NME caps vs boxes & ligands
    # -----------------------------------------------------------------------
    print("\n[Module 4] Auditing missing loops, Chain J (Nef 158-167), termini & ACE/NME boundaries...")
    gap_rows = []

    def get_atom_xyz(st: dict, ch: str, rid: int, aname: str) -> Optional[np.ndarray]:
        m = (st["chains"] == ch) & (st["resids"] == rid) & (st["anames"] == aname)
        return st["coords"][m][0] if m.any() else None

    def get_res_xyz(st: dict, ch: str, rid: int) -> np.ndarray:
        m = (st["chains"] == ch) & (st["resids"] == rid)
        return st["coords"][m]

    # Measure all 3 internal gaps + R:148->J:158 & J:167->R:180 + F05-06 R:67->68 across 6CM9, allatom, relaxed
    for state_name in ["6CM9_ref"] + FRAMES:
        if state_name == "6CM9_ref":
            st_cur = st6
            st_rx = parse_pdb_single(RELAXED_DIR / "6CM9_ref_relaxed_acemne.pdb", heavy_only=True)
            nb_cur = st6
            b1_c, b1_s = b1_center_6cm9, b1_size
            b2_c, b2_s = b2_center_6cm9, b2_size
        else:
            st_cur = aa_core_by_frame[state_name]
            st_rx = parse_pdb_single(RELAXED_DIR / f"{state_name}_relaxed_acemne.pdb", heavy_only=True)
            nb_cur = rigid_aa_neighbors_by_frame[state_name]
            fb = box_cfg["frames"][state_name]
            b1_c = np.array([fb["box1"]["center_x"], fb["box1"]["center_y"], fb["box1"]["center_z"]], dtype=np.float64)
            b1_s = np.array([fb["box1"]["size_x"], fb["box1"]["size_y"], fb["box1"]["size_z"]], dtype=np.float64)
            b2_c = np.array([fb["box2"]["center_x"], fb["box2"]["center_y"], fb["box2"]["center_z"]], dtype=np.float64)
            b2_s = np.array([fb["box2"]["size_x"], fb["box2"]["size_y"], fb["box2"]["size_z"]], dtype=np.float64)

        # Gap spans (C -> N) in unrelaxed & relaxed
        gap_defs = [
            ("R:26..64_missing37aa",  "R", 26,  "R", 64,  37),
            ("R:148..180_missing31aa", "R", 148, "R", 180, 31),
            ("P:138..146_missing7aa", "P", 138, "P", 146, 7),
            ("R:67..68_true_bond",    "R", 67,  "R", 68,  0),
        ]
        # Cross-chain links through Chain J (Nef 158-167): R:148 -> J:158 (9aa missing: 149-157), J:167 -> R:180 (12aa missing: 168-179)
        j158_n = get_atom_xyz(nb_cur, "J", 158, "N")
        j167_c = get_atom_xyz(nb_cur, "J", 167, "C")
        r148_c = get_atom_xyz(st_cur, "R", 148, "C")
        r180_n = get_atom_xyz(st_cur, "R", 180, "N")

        row_g = {"frame": state_name}
        for gname, c1, r1, c2, r2, nmiss in gap_defs:
            p1 = get_atom_xyz(st_cur, c1, r1, "C")
            p2 = get_atom_xyz(st_cur, c2, r2, "N")
            p1_rx = get_atom_xyz(st_rx, c1, r1, "C")
            p2_rx = get_atom_xyz(st_rx, c2, r2, "N")
            d_un = float(np.linalg.norm(p1 - p2)) if (p1 is not None and p2 is not None) else np.nan
            d_rx = float(np.linalg.norm(p1_rx - p2_rx)) if (p1_rx is not None and p2_rx is not None) else np.nan
            mid = 0.5 * (p1 + p2)
            row_g[f"{gname}_CN_unrelaxed_A"] = round(d_un, 2)
            row_g[f"{gname}_CN_relaxed_A"] = round(d_rx, 2)
            row_g[f"{gname}_mid_box1_sd_A"] = round(float(signed_dist_to_box(mid[None, :], b1_c, b1_s)[0]), 2)
            row_g[f"{gname}_mid_box2_sd_A"] = round(float(signed_dist_to_box(mid[None, :], b2_c, b2_s)[0]), 2)

        row_g["R148_to_J158_CN_A"] = round(float(np.linalg.norm(r148_c - j158_n)), 2) if (r148_c is not None and j158_n is not None) else np.nan
        row_g["J167_to_R180_CN_A"] = round(float(np.linalg.norm(j167_c - r180_n)), 2) if (j167_c is not None and r180_n is not None) else np.nan

        # Termini positions relative to Box 1 / Box 2
        for ch, rid, kind, _, _ in TERMINI_AND_GAP_EDGES:
            r_pts = get_res_xyz(st_cur, ch, rid)
            if len(r_pts) == 0:
                continue
            sd1 = float(signed_dist_to_box(r_pts, b1_c, b1_s).min())
            sd2 = float(signed_dist_to_box(r_pts, b2_c, b2_s).min())
            row_g[f"term_{ch}{rid}_box1_sd_A"] = round(sd1, 2)
            row_g[f"term_{ch}{rid}_box2_sd_A"] = round(sd2, 2)

        # Step 1.3 ACE/NME cap atoms inside Box 1 / Box 2
        m_cap = np.isin(st_rx["resnames"], ["ACE", "NME"])
        if m_cap.any():
            cap_pts = st_rx["coords"][m_cap]
            cap_sd1 = signed_dist_to_box(cap_pts, b1_c, b1_s)
            cap_sd2 = signed_dist_to_box(cap_pts, b2_c, b2_s)
            row_g["relaxed_caps_in_box1"] = int((cap_sd1 <= 0.0).sum())
            row_g["relaxed_caps_in_box2"] = int((cap_sd2 <= 0.0).sum())
            row_g["relaxed_caps_min_box1_sd_A"] = round(float(cap_sd1.min()), 2)
            row_g["relaxed_caps_min_box2_sd_A"] = round(float(cap_sd2.min()), 2)
        gap_rows.append(row_g)

    df_gaps = pd.DataFrame(gap_rows)
    df_gaps.to_csv(OUT_DIR / "missing_loops_and_termini_audit.csv", index=False)

    # Measure all Box 1 (300) and Box 2 (129) docked poses vs every artificial terminus / gap edge & Step 1.3 ACE/NME caps!
    relaxed_caps_by_frame: Dict[str, dict] = {}
    for fid in FRAMES:
        st_rx_f = parse_pdb_single(RELAXED_DIR / f"{fid}_relaxed_acemne.pdb", heavy_only=True)
        m_cap = np.isin(st_rx_f["resnames"], ["ACE", "NME"])
        relaxed_caps_by_frame[fid] = {k: v[m_cap] for k, v in st_rx_f.items()}

    lig_term_rows = []
    def eval_ligand_vs_termini(mol_id: str, site: str, arm: str, fid: str, score: float, lig_xyz: np.ndarray, extra_flags: dict):
        stc = aa_core_by_frame[fid]
        rec = {
            "mol_id": mol_id,
            "site": site,
            "arm": arm,
            "frame": fid,
            "score": round(score, 3) if not math.isnan(score) else np.nan,
            **extra_flags,
        }
        best_term_d = 999.0
        best_term_name = ""
        best_charged_atom_d = 999.0
        best_charged_term_name = ""

        for ch, rid, kind, chg, _ in TERMINI_AND_GAP_EDGES:
            r_pts = get_res_xyz(stc, ch, rid)
            d_res = float(cdist(lig_xyz, r_pts).min())
            rec[f"dist_{ch}{rid}_A"] = round(d_res, 2)
            if d_res < best_term_d:
                best_term_d = d_res
                best_term_name = f"{ch}:{rid}({kind})"
            # Distance specifically to artificial charged terminal backbone atom(s)
            if chg == "NH3+":
                t_anames = ["N"]
            else:
                t_anames = ["C", "O", "OXT", "OT1", "OT2"]
            m_ta = (stc["chains"] == ch) & (stc["resids"] == rid) & np.isin(stc["anames"], t_anames)
            if m_ta.any():
                d_ta = float(cdist(lig_xyz, stc["coords"][m_ta]).min())
                if d_ta < best_charged_atom_d:
                    best_charged_atom_d = d_ta
                    best_charged_term_name = f"{ch}:{rid}({chg})"

        # Distance to straight-line segment connecting missing loop R:26(C) -> R:64(N) and R:148(C) -> R:180(N)
        r26_c = get_atom_xyz(stc, "R", 26, "C")
        r64_n = get_atom_xyz(stc, "R", 64, "N")
        r148_c = get_atom_xyz(stc, "R", 148, "C")
        r180_n = get_atom_xyz(stc, "R", 180, "N")
        rec["dist_seg_R26_64_A"] = round(float(point_to_segment_dist(lig_xyz, r26_c, r64_n).min()), 2)
        rec["dist_seg_R148_180_A"] = round(float(point_to_segment_dist(lig_xyz, r148_c, r180_n).min()), 2)
        rec["nearest_term_dist_A"] = round(best_term_d, 2)
        rec["nearest_term_res"] = best_term_name
        rec["nearest_charged_term_atom_A"] = round(best_charged_atom_d, 2)
        rec["nearest_charged_term"] = best_charged_term_name

        # Distance to Step 1.3 relaxed ACE/NME caps (first physical missing-loop residue position!)
        caps = relaxed_caps_by_frame[fid]
        D_cap = cdist(lig_xyz, caps["coords"])
        idx_cap = int(np.argmin(D_cap.min(axis=0)))
        rec["min_dist_relaxed_cap_A"] = round(float(D_cap.min()), 2)
        rec["nearest_relaxed_cap"] = f"{caps['chains'][idx_cap]}:{caps['resnames'][idx_cap]}{caps['resids'][idx_cap]}"
        lig_term_rows.append(rec)

    for _, row in df_b1_all.iterrows():
        mid = str(row["mol_id"])
        is_top50 = mid in top50_ids
        is_pareto = mid in pareto_ids
        is_pcb = (float(row["TPSA"]) <= 25.0) and (float(row["cLogP"]) >= 4.5) and (int(row["HeavyAtoms"]) <= 22)
        for arm, fcol, scol in [
            ("box1_flex5", "dsdpflex_best_frame", "dsdpflex_best"),
            ("box1_rigid", "dsdp_rigid_best_frame", "dsdp_rigid_best"),
        ]:
            fid = str(row[fcol])
            pose_path = STEP4_DOCK_DIR / arm / fid / "poses" / f"{mid}_out.pdbqt"
            if pose_path.exists():
                xyz = parse_pdbqt_model0_heavy(pose_path)
                if len(xyz):
                    eval_ligand_vs_termini(mid, "Box1", arm, fid, float(row[scol]), xyz, {
                        "is_top50": is_top50, "is_pareto": is_pareto, "is_pcb_apolar_frag": is_pcb, "is_probe": False
                    })

    for _, row in df_b2_all.iterrows():
        mid = str(row["mol_id"])
        role = str(row["role"])
        is_probe = ("probe" in role) or ("ctrl" in role and "approved" not in role) or mid.startswith("PROBE_")
        for arm_tag, arm_dir, fid, sc in [
            ("box2_w113_best", "box2_w113", str(row["w113_best_frame"]), float(row["w113_best10"])),
            ("box2_rigid_f09", "box2_rigid", "frame_09", float(row["dsdp_rigid_f09"])),
        ]:
            pose_path = STEP4_DOCK_DIR / arm_dir / fid / "poses" / f"{mid}_out.pdbqt"
            if pose_path.exists():
                xyz = parse_pdbqt_model0_heavy(pose_path)
                if len(xyz):
                    eval_ligand_vs_termini(mid, "Box2", arm_tag, fid, sc, xyz, {
                        "is_top50": False, "is_pareto": False, "is_pcb_apolar_frag": False, "is_probe": is_probe
                    })

    df_lig_term = pd.DataFrame(lig_term_rows)
    df_lig_term.to_csv(OUT_DIR / "ligands_vs_termini_and_gaps.csv", index=False)

    # Print key termini proximity statistics
    print("  Box 1 Flex5 Top-50 proximity to artificial termini/gap-edges:")
    sub_t50 = df_lig_term[(df_lig_term["arm"] == "box1_flex5") & (df_lig_term["is_top50"])]
    print(f"    Any trunc/gap res < 4.5 A: {int((sub_t50['nearest_term_dist_A'] < 4.5).sum())}/50 | < 5.0 A: {int((sub_t50['nearest_term_dist_A'] < 5.0).sum())}/50")
    print(f"    Charged terminal N/O < 4.5 A: {int((sub_t50['nearest_charged_term_atom_A'] < 4.5).sum())}/50 | min={sub_t50['nearest_charged_term_atom_A'].min():.2f}A")
    print(f"    R:GLU64 < 4.5 A: {int((sub_t50['dist_R64_A'] < 4.5).sum())}/50 | K:THR4 < 4.5 A: {int((sub_t50['dist_K4_A'] < 4.5).sum())}/50 | K:SER16 < 4.5 A: {int((sub_t50['dist_K16_A'] < 4.5).sum())}/50")
    print("  Box 2 W113 best (129 mols) proximity to R:SER6(N-term) & R:GLY26:")
    sub_b2 = df_lig_term[df_lig_term["arm"] == "box2_w113_best"]
    print(f"    R:SER6 < 4.5 A: {int((sub_b2['dist_R6_A'] < 4.5).sum())}/{len(sub_b2)} | Charged N < 4.5 A: {int((sub_b2['nearest_charged_term_atom_A'] < 4.5).sum())}/{len(sub_b2)} | min R:SER6={sub_b2['dist_R6_A'].min():.2f}A")

    # -----------------------------------------------------------------------
    # Module 5: Quantitative Chain-Selection Options Comparison Table
    # -----------------------------------------------------------------------
    print("\n[Module 5] Building quantitative chain-selection options comparison...")
    core_json = json.load(open(CORE_REGION_JSON)) if CORE_REGION_JSON.exists() else {}
    # Count beads per chain in cg130_pc2
    beads_per_chain = Counter(str(c) for c in cg_models[0]["chains"])
    res_per_chain = Counter(str(c) for c in st6["chains"][st6["anames"] == "CA"])

    # Determine which neighbor chains ever come within 6 A of Box 1 or Box 2 (in 6CM9 or 10 frames)
    close_nb_6A = sorted(set(
        df_mod2[(df_mod2["aa_box1_signed_dist_A"] < 6.0) | (df_mod2["aa_box2_signed_dist_A"] < 6.0)]["chain"].tolist()
    ))
    close_nb_in_box = sorted(set(
        df_mod2[(df_mod2["aa_box1_atoms_inside"] > 0) | (df_mod2["aa_box2_atoms_inside"] > 0)]["chain"].tolist()
    ))
    # Direct P-NTD support chains (BSA with KPR > 500 A2)
    major_support_chains = df_mod1[df_mod1["bsa_KPR_A2"] >= 500.0]["chain"].tolist()

    subset_defs = [
        ("R_only",              ["R"], "Single HIV-1 Nef core"),
        ("P_R_binary",          ["P", "R"], "AP1-u1 + HIV-1 Nef binary interface"),
        ("K_P_R_selected",      ["K", "P", "R"], "Selected ternary core (Tetherin + AP1-u1 + Nef)"),
        ("KPR_plus_box_close",  sorted(set(["K", "P", "R"] + close_nb_in_box)), f"K+P+R + chains intruding Box1/2 ({','.join(close_nb_in_box) if close_nb_in_box else 'none'})"),
        ("KPR_plus_P_scaffolds", sorted(set(["K", "P", "R"] + major_support_chains)), f"K+P+R + major P-NTD support chains ({','.join(major_support_chains)})"),
        ("Protomer2_9chains",   PROTOMER_CHAINS["P2"], "Full Protomer 2 (J..R)"),
        ("Full_trimer_27chains", ALL_CHAINS, "Complete AP-1:Arf1:tetherin-Nef trimer"),
    ]

    # Compute fraction of 6CM9 heavy atoms within 6 A of Box 1 / Box 2 anchors captured by each subset
    b1_anc_pts = st6["coords"][m6_b1_anc]
    b2_anc_pts = st6["coords"][m6_b2_anc]
    d_all_b1_anc = cdist(st6["coords"], b1_anc_pts).min(axis=1)
    d_all_b2_anc = cdist(st6["coords"], b2_anc_pts).min(axis=1)
    b1_shell_6A = d_all_b1_anc <= 6.0
    b2_shell_6A = d_all_b2_anc <= 6.0
    b1_inside_6cm9 = signed_dist_to_box(st6["coords"], b1_center_6cm9, b1_size) <= 0.0
    b2_inside_6cm9 = signed_dist_to_box(st6["coords"], b2_center_6cm9, b2_size) <= 0.0

    sel_rows = []
    for name, ch_list, desc in subset_defs:
        m_sub = np.isin(st6["chains"], ch_list)
        n_res = sum(res_per_chain[c] for c in ch_list)
        n_beads = sum(beads_per_chain[c] for c in ch_list)
        b1_shell_cov = float((m_sub & b1_shell_6A).sum() / max(1, b1_shell_6A.sum()))
        b2_shell_cov = float((m_sub & b2_shell_6A).sum() / max(1, b2_shell_6A.sum()))
        b1_box_cov = float((m_sub & b1_inside_6cm9).sum() / max(1, b1_inside_6cm9.sum()))
        b2_box_cov = float((m_sub & b2_inside_6cm9).sum() / max(1, b2_inside_6cm9.sum()))
        sel_rows.append({
            "option": name,
            "chains": "+".join(ch_list),
            "n_chains": len(ch_list),
            "n_res": n_res,
            "frac_trimer_res": round(n_res / 6582.0, 4),
            "n_cg_beads": n_beads,
            "box1_6A_wall_coverage_6cm9": round(b1_shell_cov, 4),
            "box2_6A_wall_coverage_6cm9": round(b2_shell_cov, 4),
            "box1_cube_atom_coverage_6cm9": round(b1_box_cov, 4),
            "box2_cube_atom_coverage_6cm9": round(b2_box_cov, 4),
            "covers_ternary_KPR_pocket": all(c in ch_list for c in ("K", "P", "R")),
            "cg2at2_feasibility": "Fast (~3.5 min/frame)" if n_res <= 700 else ("Heavy/risky" if n_res <= 2200 else "Infeasible directly"),
            "description": desc,
        })
    df_sel = pd.DataFrame(sel_rows)
    df_sel.to_csv(OUT_DIR / "chain_selection_options_comparison.csv", index=False)

    # -----------------------------------------------------------------------
    # Build comprehensive JSON summary
    # -----------------------------------------------------------------------
    # Detailed probe audit in Box 2
    probe_summary = {}
    for _, r in df_b2_lig[df_b2_lig["is_probe"]].iterrows():
        key = f"{r['mol_id']}__{r['arm_tag']}"
        t_match = df_lig_term[(df_lig_term["mol_id"] == r["mol_id"]) & (df_lig_term["arm"] == r["arm_tag"])]
        t_rec = t_match.iloc[0].to_dict() if len(t_match) else {}
        probe_summary[key] = {
            "frame": r["frame"],
            "score": None if pd.isna(r["score"]) else float(r["score"]),
            "aa_min_dist_nb_A": float(r["aa_min_dist_nb_A"]),
            "aa_nearest_res": r["aa_nearest_res"],
            "aa_nearest_role": r["aa_nearest_role"],
            "cg_min_dist_nb_A": float(r["cg_min_dist_nb_A"]),
            "map6_RCore_min_A": float(r["map6_RCore_min_A"]),
            "map6_RCore_chain": r["map6_RCore_chain"],
            "dist_R6_SER6_A": t_rec.get("dist_R6_A"),
            "dist_R26_GLY26_A": t_rec.get("dist_R26_A"),
            "nearest_charged_term_atom_A": t_rec.get("nearest_charged_term_atom_A"),
            "nearest_charged_term": t_rec.get("nearest_charged_term"),
        }

    # Box 1 Flex5 & Rigid detailed summary
    def agg_lig_nb(sub_df: pd.DataFrame) -> dict:
        if len(sub_df) == 0:
            return {"n": 0}
        return {
            "n": int(len(sub_df)),
            "aa_min_dist_A": round(float(sub_df["aa_min_dist_nb_A"].min()), 3),
            "aa_median_dist_A": round(float(sub_df["aa_min_dist_nb_A"].median()), 3),
            "aa_p10_dist_A": round(float(sub_df["aa_min_dist_nb_A"].quantile(0.10)), 3),
            "n_clash_lt2p0A": int((sub_df["aa_min_dist_nb_A"] < 2.0).sum()),
            "n_steric_lt3p0A": int((sub_df["aa_min_dist_nb_A"] < 3.0).sum()),
            "n_contact_lt4p5A": int((sub_df["aa_min_dist_nb_A"] < 4.5).sum()),
            "n_near_lt6p0A": int((sub_df["aa_min_dist_nb_A"] < 6.0).sum()),
            "cg_min_dist_A": round(float(sub_df["cg_min_dist_nb_A"].min()), 3),
            "cg_median_dist_A": round(float(sub_df["cg_min_dist_nb_A"].median()), 3),
            "map6_KPR_min_A": round(float(sub_df["map6_KPR_min_A"].min()), 3),
            "map6_KPR_n_lt3p0A": int((sub_df["map6_KPR_min_A"] < 3.0).sum()),
            "map6_PCTD_min_A": round(float(sub_df["map6_PCTD_min_A"].min()), 3) if "map6_PCTD_min_A" in sub_df else None,
            "map6_RCore_min_A": round(float(sub_df["map6_RCore_min_A"].min()), 3),
            "nearest_chain_counts": dict(Counter(sub_df["aa_nearest_chain"]).most_common(5)),
            "clashing_or_close_examples_lt4p5A": sub_df[sub_df["aa_min_dist_nb_A"] < 4.5][
                ["mol_id", "frame", "score", "aa_min_dist_nb_A", "aa_nearest_res", "aa_nearest_role"]
            ].sort_values("aa_min_dist_nb_A").head(10).to_dict(orient="records"),
        }

    def agg_lig_term(sub_df: pd.DataFrame) -> dict:
        if len(sub_df) == 0:
            return {"n": 0}
        return {
            "n": int(len(sub_df)),
            "nearest_term_min_A": round(float(sub_df["nearest_term_dist_A"].min()), 2),
            "nearest_term_median_A": round(float(sub_df["nearest_term_dist_A"].median()), 2),
            "n_any_term_lt4p0A": int((sub_df["nearest_term_dist_A"] < 4.0).sum()),
            "n_any_term_lt4p5A": int((sub_df["nearest_term_dist_A"] < 4.5).sum()),
            "n_charged_atom_lt4p0A": int((sub_df["nearest_charged_term_atom_A"] < 4.0).sum()),
            "n_charged_atom_lt4p5A": int((sub_df["nearest_charged_term_atom_A"] < 4.5).sum()),
            "n_R64_lt4p5A": int((sub_df["dist_R64_A"] < 4.5).sum()),
            "n_K4_lt4p5A": int((sub_df["dist_K4_A"] < 4.5).sum()),
            "n_K16_lt4p5A": int((sub_df["dist_K16_A"] < 4.5).sum()),
            "n_R6_lt4p5A": int((sub_df["dist_R6_A"] < 4.5).sum()),
            "n_R26_lt4p5A": int((sub_df["dist_R26_A"] < 4.5).sum()),
            "n_R148_lt4p5A": int((sub_df["dist_R148_A"] < 4.5).sum()),
            "n_R180_lt4p5A": int((sub_df["dist_R180_A"] < 4.5).sum()),
            "n_seg_R26_64_lt4p5A": int((sub_df["dist_seg_R26_64_A"] < 4.5).sum()),
            "min_dist_relaxed_cap_A": round(float(sub_df["min_dist_relaxed_cap_A"].min()), 2),
            "n_relaxed_cap_lt2p0A": int((sub_df["min_dist_relaxed_cap_A"] < 2.0).sum()),
            "n_relaxed_cap_lt3p0A": int((sub_df["min_dist_relaxed_cap_A"] < 3.0).sum()),
            "n_relaxed_cap_lt4p5A": int((sub_df["min_dist_relaxed_cap_A"] < 4.5).sum()),
            "relaxed_cap_lt3p0_examples": sub_df[sub_df["min_dist_relaxed_cap_A"] < 3.0].sort_values("min_dist_relaxed_cap_A")[
                ["mol_id", "frame", "score", "min_dist_relaxed_cap_A", "nearest_relaxed_cap", "dist_R64_A", "dist_K4_A"]
            ].head(12).to_dict(orient="records"),
            "nearest_term_counts": dict(Counter(sub_df["nearest_term_res"]).most_common(5)),
            "closest_charged_examples": sub_df.sort_values("nearest_charged_term_atom_A")[
                ["mol_id", "frame", "score", "nearest_charged_term_atom_A", "nearest_charged_term", "dist_R64_A", "dist_K4_A", "dist_K16_A", "dist_R6_A"]
            ].head(10).to_dict(orient="records"),
        }

    summary = {
        "meta": {
            "pdb_6cm9": str(PDB_6CM9),
            "cg130_pc2_pdb": str(CG130_PC2_PDB),
            "atom_pc1_pdb": str(ATOM_PC1_PDB),
            "n_chains_total": 27,
            "core_chains": list(CORE_CHAINS),
            "n_core_res": 559,
            "n_trimer_res": 6582,
            "chain_J_identity": "HIV-1 Nef internal ExxxLL loop (res 158-167: K-G-E-N-T-S-L-L-H-P) resolved on AP1-s1 (Chain Q), lying inside Chain R missing segment 149-179!",
            "native_6cm9_box1_center": [round(float(v), 3) for v in b1_center_6cm9],
            "native_6cm9_box2_center": [round(float(v), 3) for v in b2_center_6cm9],
            "rigid_aa_projection_fit_rmsd_median_A": round(float(np.median(all_fit_rmsds)), 3),
            "rigid_aa_projection_fit_rmsd_max_A": round(float(max(all_fit_rmsds)), 3),
        },
        "native_6cm9_top_neighbor_interfaces": df_mod1[df_mod1["min_dist_KPR_A"] < 12.0].to_dict(orient="records"),
        "arf1_gtp_ploop_distances_6cm9": arf1_gtp_info,
        "neighbors_near_box1_10frames_lt6A": near_b1.reset_index().to_dict(orient="records"),
        "neighbors_near_box2_10frames_lt6A": near_b2.reset_index().to_dict(orient="records"),
        "atom_pc1_ca_neighbor_distances": atom_pc1_box_dist,
        "ligand_occlusion_summary": {
            "box1_flex5_all300": agg_lig_nb(df_b1_lig[df_b1_lig["arm"] == "box1_flex5"]),
            "box1_flex5_top50":  agg_lig_nb(df_b1_lig[(df_b1_lig["arm"] == "box1_flex5") & (df_b1_lig["is_top50"])]),
            "box1_flex5_pareto": agg_lig_nb(df_b1_lig[(df_b1_lig["arm"] == "box1_flex5") & (df_b1_lig["is_pareto"])]),
            "box1_flex5_pcb":    agg_lig_nb(df_b1_lig[(df_b1_lig["arm"] == "box1_flex5") & (df_b1_lig["is_pcb_apolar_frag"])]),
            "box1_rigid_all300": agg_lig_nb(df_b1_lig[df_b1_lig["arm"] == "box1_rigid"]),
            "box1_rigid_top50":  agg_lig_nb(df_b1_lig[(df_b1_lig["arm"] == "box1_rigid") & (df_b1_lig["is_top50"])]),
            "box2_w113_best129": agg_lig_nb(df_b2_lig[df_b2_lig["arm_tag"] == "box2_w113_best"]),
            "box2_rigid_f09":    agg_lig_nb(df_b2_lig[df_b2_lig["arm_tag"] == "box2_rigid_f09"]),
            "box2_w113_f03":     agg_lig_nb(df_b2_lig[df_b2_lig["arm_tag"] == "box2_w113_f03"]),
        },
        "box2_probes_detail": probe_summary,
        "ligand_termini_and_gap_proximity": {
            "box1_flex5_all300": agg_lig_term(df_lig_term[df_lig_term["arm"] == "box1_flex5"]),
            "box1_flex5_top50":  agg_lig_term(df_lig_term[(df_lig_term["arm"] == "box1_flex5") & (df_lig_term["is_top50"])]),
            "box1_flex5_pareto": agg_lig_term(df_lig_term[(df_lig_term["arm"] == "box1_flex5") & (df_lig_term["is_pareto"])]),
            "box1_rigid_top50":  agg_lig_term(df_lig_term[(df_lig_term["arm"] == "box1_rigid") & (df_lig_term["is_top50"])]),
            "box2_w113_best129": agg_lig_term(df_lig_term[df_lig_term["arm"] == "box2_w113_best"]),
            "box2_rigid_f09":    agg_lig_term(df_lig_term[df_lig_term["arm"] == "box2_rigid_f09"]),
        },
        "chain_selection_options": df_sel.to_dict(orient="records"),
    }

    with open(OUT_DIR / "step2_1_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nAll Step 2.1 tables and summary saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
