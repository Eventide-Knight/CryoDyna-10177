#!/usr/bin/env python3
"""
Phase 3 Step 2.2: Comprehensive Physical Rationality Audit of Rigid (Uni-Dock/DSDP)
and Flexible-Sidechain (DSDPFlex) Docking Scores.

Performs 5 coupled quantitative audits across legacy unrelaxed Step 4 results AND
Step 1.3 relaxed ACE/NME control-arm results:
  1. Exact Vina energy decomposition & DSDPFlex formula verification:
     - Separates pure ligand-protein Vina energy (and 5 sub-terms: gauss1, gauss2,
       repulsion, hydrophobic, hbond) from ligand intramolecular energy and
       flexible-sidechain protein strain dE_prot_flex = E_prot(docked) - E_prot(init).
     - Audits sidechain (chi1, chi2) rotamer outliers/eclipsed states and internal
       flex-vs-rigid clashes (<2.5 A).
     - Computes protein-strain-penalized net score: E_net = E_lig_norm + max(0, dE_prot_flex).
  2. Audit #1 (Box 1 F02 surge, PCB hydrophobic outliers, top-hit physics, ACE/NME caps):
     - Compares legacy unrelaxed F02-F04 vs Step 1.3 relaxed ACE/NME 6CM9_ref & F02-F04.
     - Quantifies MW/HeavyAtoms/cLogP/TPSA biases, RDKit MMFF94s ligand conformational strain,
       OpenBabel protonation anomalies vs physiological pH 7.4, and fate of the 9/50
       Step 2.1 R:ACE63/K:ACE3 gap-intruding poses on capped relaxed receptors.
     - Recalibrates single-frame miss rate using physical native 6CM9_ref_relaxed (replacing
       the over-compacted F05 artifact).
  3. Audit #2 (ROC-AUC = 1.000 circularity deconstruction & non-circular metrics):
     - Demonstrates selection leakage from Uni-Dock to DSDP/DSDPFlex.
     - Reports non-circular alternatives: weak-binder background drift, LLE/size-debiased
       metrics, legacy-vs-relaxed rank stability, and Box 2 literature-probe enrichment.
  4. Audit #3 (trackb_step4_analyze.py H-bond bug quantification & strict 3D interactions):
     - Runs legacy buggy H-bond detector vs strict D-H...A geometry (d(D..A)<=3.5 A,
       d(H..A)<=2.5 A, angle>=120 deg) on legacy Top-50, relaxed Top-50, and Box 2 probes/Top-30.
  5. Audit #4 (Box 2 W113 specificity boundary & relaxed ACE/NME + F09_preNVT verification):
     - Decomposes DLC27, D1, B9, BafilomycinA1, ConcanamycinA & 124 candidates across
       legacy (rigid/w113/flex4) and relaxed ACE/NME (6CM9_ref, F02-F04, F09, F09_preNVT).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from scipy import stats
from scipy.spatial import cKDTree

RDLogger.DisableLog("rdApp.*")

# Exact AutoDock Vina / DSDP constants (verified from ~/DSDP/DSDP_redocking/common.cuh)
K_GAUSS1 = -0.035579
K_GAUSS1_2 = 4.0
K_GAUSS2 = -0.005156
K_GAUSS2_2 = 0.25
K_GAUSS2_C = 3.0
K_REPULSION = 0.840245
K_HYDROPHOBIC = -0.035069
K_HBOND = -0.587439
OMEGA = 0.292300 * 0.2  # 0.05846

COV_RAD = {
    1: 0.37, 6: 0.77, 7: 0.75, 8: 0.73, 9: 0.71,
    15: 1.06, 16: 1.02, 17: 0.99, 35: 1.14, 53: 1.33,
}
ATYPE_Z = {
    "A": 6, "C": 6, "N": 7, "NA": 7, "NS": 7, "O": 8, "OA": 8, "OS": 8,
    "S": 16, "SA": 16, "P": 15, "F": 9, "Cl": 17, "Br": 35, "I": 53,
    "H": 1, "HD": 1,
}

POS_RES = {"ARG", "LYS", "HIS"}
NEG_RES = {"ASP", "GLU"}
AROM_RES = {"PHE", "TYR", "TRP", "HIS"}
AROM_RING_ATOMS = {
    "PHE": [["CG", "CD1", "CE1", "CZ", "CE2", "CD2"]],
    "TYR": [["CG", "CD1", "CE1", "CZ", "CE2", "CD2"]],
    "HIS": [["CG", "ND1", "CE1", "NE2", "CD2"]],
    "TRP": [
        ["CG", "CD1", "NE1", "CE2", "CD2"],
        ["CD2", "CE2", "CZ2", "CH2", "CZ3", "CE3"],
    ],
}

# Step 2.1 flagged gap-intruding Top-50 molecules (<3.0 A to R:ACE63 / K:ACE3)
STEP21_CAP_CLASH_IDS = [
    "IPPIDB_732", "IPPIDB_1346", "IPPIDB_904", "EDRUG3D_0070",
    "IPPIDB_846", "IPPIDB_1211", "IPPIDB_1033", "IPPIDB_1597",
    "EDRUG3D_0036", "EDRUG3D_2044",
]

PCB_AND_APOLAR_IDS = [
    "IPPIDB_1925", "IPPIDB_1920", "IPPIDB_1926", "IPPIDB_1924",
    "IPPIDB_1919", "IPPIDB_1921", "EDRUG3D_0392", "IPPIDB_1940",
    "IPPIDB_1942", "IPPIDB_1935",
]

PROBES = [
    "PROBE_DLC27_CID1363752",
    "PROBE_D1_CID308963",
    "PROBE_B9_CID4553981",
    "PROBE_BafilomycinA1_CID6436223",
    "PROBE_ConcanamycinA_CID6438151",
]


def parse_pdbqt_model0(path: Path):
    """Parse MODEL 0 atoms, exact DSDP num_tor, vina_tors (heavy rot), and reported score."""
    atoms = []
    seen_model = False
    score = None
    cur_res_block = -1
    cur_node = 0
    node_stack = [0]
    next_node = 1
    lines = []
    for line in path.open("r", errors="ignore"):
        if line.startswith("MODEL"):
            if seen_model:
                break
            seen_model = True
            continue
        if line.startswith("ENDMDL") and seen_model:
            break
        lines.append(line)
        if line.startswith("REMARK DSDP RESULT:"):
            score = float(line.split()[-1])
        elif line.startswith("BEGIN_RES"):
            cur_res_block += 1
        elif line.startswith("ROOT"):
            cur_node = next_node
            next_node += 1
            node_stack = [cur_node]
        elif line.startswith("BRANCH"):
            cur_node = next_node
            next_node += 1
            node_stack.append(cur_node)
        elif line.startswith("ENDBRANCH"):
            if len(node_stack) > 1:
                node_stack.pop()
            cur_node = node_stack[-1]
        elif line.startswith(("ATOM  ", "HETATM")):
            atype = line[77:79].strip() or line.split()[-1]
            atoms.append(
                {
                    "name": line[12:16].strip(),
                    "resn": line[17:20].strip(),
                    "chain": line[21],
                    "resi": int(line[22:26]) if line[22:26].strip().lstrip("-").isdigit() else 0,
                    "xyz": np.array(
                        [float(line[30:38]), float(line[38:46]), float(line[46:54])],
                        dtype=np.float64,
                    ),
                    "charge": float(line[70:76]) if len(line) >= 76 and line[70:76].strip() else 0.0,
                    "atype": atype,
                    "Z": ATYPE_Z.get(atype, 1),
                    "node": cur_node,
                    "res_block": cur_res_block,
                }
            )

    # Exact replica of Partial_Rigid_Small_Molecule.cu num_tor calculation
    pdbqt_tors = 0
    vina_tors = 0
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if s.startswith("BRANCH"):
            pdbqt_tors += 1
            heavy = 0
            j = i + 1
            while j < len(lines):
                sj = lines[j].strip()
                if sj.startswith(("BRANCH", "ENDBRANCH")):
                    if not (sj.startswith("ENDBRANCH") and heavy == 1):
                        vina_tors += 1
                    break
                elif sj.startswith(("ATOM", "HETATM")):
                    at = lines[j][77:79].strip() or lines[j].split()[-1]
                    if at not in ("H", "HD"):
                        heavy += 1
                j += 1
            i = j
        else:
            i += 1
    num_tor = 0.5 * (pdbqt_tors + vina_tors)
    return atoms, num_tor, vina_tors, pdbqt_tors, score


def assign_vina_types(atoms: list) -> dict:
    """Assign exact Vina atom types (radius, is_hydrophobic, is_donor, is_acceptor) + covalent neighbors."""
    n = len(atoms)
    xyz = np.array([a["xyz"] for a in atoms], dtype=np.float64)
    Z = np.array([a["Z"] for a in atoms], dtype=np.int32)
    atypes = [a["atype"] for a in atoms]
    is_donor = np.zeros(n, dtype=bool)
    is_acc = np.zeros(n, dtype=bool)
    is_hyd = np.zeros(n, dtype=bool)
    rad = np.full(n, -100.0, dtype=np.float64)

    tree = cKDTree(xyz)
    pairs = tree.query_pairs(r=2.6)
    nbrs = [[] for _ in range(n)]
    for i, j in pairs:
        if Z[i] in COV_RAD and Z[j] in COV_RAD:
            d = float(np.linalg.norm(xyz[i] - xyz[j]))
            if d < 1.1 * (COV_RAD[Z[i]] + COV_RAD[Z[j]]):
                nbrs[i].append(j)
                nbrs[j].append(i)

    for i in range(n):
        if atypes[i] == "HD":
            for j in nbrs[i]:
                if Z[j] in (7, 8):
                    is_donor[j] = True

    for i in range(n):
        at = atypes[i]
        if at in ("A", "C"):
            rad[i] = 1.9
            if not any(Z[j] not in (1, 6) for j in nbrs[i]):
                is_hyd[i] = True
        elif at in ("N", "NA", "NS"):
            rad[i] = 1.8
            if at == "NA":
                is_acc[i] = True
        elif at in ("O", "OA", "OS"):
            rad[i] = 1.7
            if at in ("OA", "OS"):
                is_acc[i] = True
        elif at == "P":
            rad[i] = 2.1
        elif at in ("S", "SA"):
            rad[i] = 2.0
        elif at == "F":
            rad[i] = 1.5
            is_hyd[i] = True
        elif at == "Cl":
            rad[i] = 1.8
            is_hyd[i] = True
        elif at == "Br":
            rad[i] = 2.0
            is_hyd[i] = True
        elif at == "I":
            rad[i] = 2.2
            is_hyd[i] = True

    heavy_idx = np.where(rad > 0)[0]
    heavy_tree = cKDTree(xyz[heavy_idx]) if len(heavy_idx) > 0 else None
    return {
        "xyz": xyz,
        "Z": Z,
        "rad": rad,
        "hyd": is_hyd,
        "don": is_donor,
        "acc": is_acc,
        "nbrs": nbrs,
        "atoms": atoms,
        "heavy_idx": heavy_idx,
        "heavy_tree": heavy_tree,
    }


def vina_inter_fast(A: dict, B: dict, excl_pairs: set | None = None):
    """Vectorized exact Vina intermolecular energy between A and B (< 8 A cutoff)."""
    idxA = A["heavy_idx"]
    idxB = B["heavy_idx"]
    if len(idxA) == 0 or len(idxB) == 0:
        return 0.0, {"g1": 0.0, "g2": 0.0, "rep": 0.0, "hyd": 0.0, "hb": 0.0}, 99.0, 0

    # Use B's prebuilt heavy_tree if B is large (rigid receptor), query from A
    pairs_i = []
    pairs_j = []
    tB = B["heavy_tree"]
    nbr_lists = tB.query_ball_point(A["xyz"][idxA], r=8.0)
    for ii, jj_list in enumerate(nbr_lists):
        if not jj_list:
            continue
        i = int(idxA[ii])
        if excl_pairs:
            for jj in jj_list:
                j = int(idxB[jj])
                if (i, j) not in excl_pairs:
                    pairs_i.append(i)
                    pairs_j.append(j)
        else:
            for jj in jj_list:
                pairs_i.append(i)
                pairs_j.append(int(idxB[jj]))

    if not pairs_i:
        return 0.0, {"g1": 0.0, "g2": 0.0, "rep": 0.0, "hyd": 0.0, "hb": 0.0}, 99.0, 0

    pi = np.asarray(pairs_i, dtype=np.int32)
    pj = np.asarray(pairs_j, dtype=np.int32)
    d = np.linalg.norm(A["xyz"][pi] - B["xyz"][pj], axis=-1)
    m = d < 8.0
    if not np.any(m):
        return 0.0, {"g1": 0.0, "g2": 0.0, "rep": 0.0, "hyd": 0.0, "hb": 0.0}, 99.0, 0
    pi, pj, d = pi[m], pj[m], d[m]

    min_d = float(d.min())
    clash_lt2p5 = int(np.sum(d < 2.5))

    sd = d - A["rad"][pi] - B["rad"][pj]
    e_g1 = float(np.sum(K_GAUSS1 * np.exp(-K_GAUSS1_2 * sd * sd)))
    dp = sd - K_GAUSS2_C
    e_g2 = float(np.sum(K_GAUSS2 * np.exp(-K_GAUSS2_2 * dp * dp)))
    e_rep = float(np.sum(K_REPULSION * np.where(sd < 0.0, sd * sd, 0.0)))

    hyd_m = A["hyd"][pi] & B["hyd"][pj]
    if np.any(hyd_m):
        sdh = sd[hyd_m]
        w_h = np.where(sdh < 0.5, 1.0, np.where(sdh < 1.5, 1.5 - sdh, 0.0))
        e_hyd = float(np.sum(K_HYDROPHOBIC * w_h))
    else:
        e_hyd = 0.0

    hb_m = (A["don"][pi] & B["acc"][pj]) | (A["acc"][pi] & B["don"][pj])
    if np.any(hb_m):
        sdb = sd[hb_m]
        w_b = np.where(sdb < -0.7, 1.0, np.where(sdb < 0.0, -sdb / 0.7, 0.0))
        e_hb = float(np.sum(K_HBOND * w_b))
    else:
        e_hb = 0.0

    tot = e_g1 + e_g2 + e_rep + e_hyd + e_hb
    return tot, {"g1": e_g1, "g2": e_g2, "rep": e_rep, "hyd": e_hyd, "hb": e_hb}, min_d, clash_lt2p5


def vina_intra_fast(A: dict) -> float:
    """Exact Vina intramolecular energy (excluding 1-2, 1-3, 1-4 covalent pairs and same rigid node)."""
    n = len(A["atoms"])
    excl = set()
    for i in range(n):
        excl.add((i, i))
        vis = {i: 0}
        q = [i]
        while q:
            u = q.pop(0)
            if vis[u] >= 3:
                continue
            for v in A["nbrs"][u]:
                if v not in vis:
                    vis[v] = vis[u] + 1
                    excl.add((i, v))
                    excl.add((v, i))
                    q.append(v)
        for j in range(i + 1, n):
            if (
                A["atoms"][i]["node"] == A["atoms"][j]["node"]
                and A["atoms"][i]["res_block"] == A["atoms"][j]["res_block"]
            ):
                excl.add((i, j))
                excl.add((j, i))

    idx = A["heavy_idx"]
    pi, pj = [], []
    for a_i in range(len(idx)):
        i = int(idx[a_i])
        for a_j in range(a_i + 1, len(idx)):
            j = int(idx[a_j])
            if (i, j) not in excl:
                pi.append(i)
                pj.append(j)
    if not pi:
        return 0.0
    pi = np.asarray(pi, dtype=np.int32)
    pj = np.asarray(pj, dtype=np.int32)
    d = np.linalg.norm(A["xyz"][pi] - A["xyz"][pj], axis=-1)
    m = d < 8.0
    if not np.any(m):
        return 0.0
    pi, pj, d = pi[m], pj[m], d[m]
    sd = d - A["rad"][pi] - A["rad"][pj]
    e = float(np.sum(K_GAUSS1 * np.exp(-K_GAUSS1_2 * sd * sd)))
    dp = sd - K_GAUSS2_C
    e += float(np.sum(K_GAUSS2 * np.exp(-K_GAUSS2_2 * dp * dp)))
    e += float(np.sum(K_REPULSION * np.where(sd < 0.0, sd * sd, 0.0)))
    hyd_m = A["hyd"][pi] & A["hyd"][pj]
    if np.any(hyd_m):
        sdh = sd[hyd_m]
        e += float(np.sum(K_HYDROPHOBIC * np.where(sdh < 0.5, 1.0, np.where(sdh < 1.5, 1.5 - sdh, 0.0))))
    hb_m = (A["don"][pi] & A["acc"][pj]) | (A["acc"][pi] & A["don"][pj])
    if np.any(hb_m):
        sdb = sd[hb_m]
        e += float(np.sum(K_HBOND * np.where(sdb < -0.7, 1.0, np.where(sdb < 0.0, -sdb / 0.7, 0.0))))
    return e


def build_flex_rigid_excl(flx_atoms: list, rig_atoms: list) -> set:
    """Build 1-2, 1-3, 1-4 covalent exclusions between flex sidechain atoms and rigid backbone atoms."""
    comb = flx_atoms + rig_atoms
    nf = len(flx_atoms)
    comb_v = assign_vina_types(comb)
    excl = set()
    for i in range(nf):
        vis = {i: 0}
        q = [i]
        while q:
            u = q.pop(0)
            if vis[u] >= 3:
                continue
            for v in comb_v["nbrs"][u]:
                if v not in vis:
                    vis[v] = vis[u] + 1
                    if v >= nf:
                        excl.add((i, v - nf))
                    q.append(v)
    return excl


def calc_dihedral_deg(p0, p1, p2, p3) -> float:
    b0 = -(p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    b1 = b1 / (np.linalg.norm(b1) + 1e-12)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    x = np.dot(v, w)
    y = np.dot(np.cross(b1, v), w)
    return float(math.degrees(math.atan2(y, x)))


def is_chi1_eclipsed(chi1_deg: float) -> bool:
    """Check if chi1 falls into eclipsed high-energy barrier zones (0+/-25 or +/-120+/-20 deg)."""
    a = ((chi1_deg + 180.0) % 360.0) - 180.0
    if abs(a) < 25.0:
        return True
    if abs(abs(a) - 120.0) < 20.0:
        return True
    return False


def is_rotamer_outlier(resn: str, chi1: float, chi2: float | None) -> bool:
    """
    Conservative Lovell/Dunbrack rotamer-zone check for our 5 flexible residue types
    (TYR, PHE, TRP, ARG, ILE): flags eclipsed chi1 OR disallowed chi2 in aromatics.
    """
    if is_chi1_eclipsed(chi1):
        return True
    if resn in ("PHE", "TYR") and chi2 is not None:
        # Aromatic ring chi2 favors ~+/-90 deg (+/-30..150 deg); <20 or >160 is coplanar eclipsed clash
        a2 = abs(((chi2 + 180.0) % 360.0) - 180.0)
        if a2 < 20.0 or a2 > 160.0:
            return True
    if resn == "TRP" and chi2 is not None:
        # Indole chi2 favors ~+/-90 deg (+/-40..145 deg); 0+/-25 or 180+/-25 eclipsed
        a2 = abs(((chi2 + 180.0) % 360.0) - 180.0)
        if a2 < 25.0 or a2 > 155.0:
            return True
    return False


def audit_flex_sidechains(rig_atoms: list, init_flx_atoms: list, out_flx_atoms: list) -> dict:
    """Compute per-residue sidechain RMSD, (chi1, chi2), eclipsed/outlier counts."""
    bb_n = {}
    for a in rig_atoms:
        if a["name"] == "N":
            bb_n[(a["chain"], a["resi"])] = a["xyz"]

    def group_res(atoms):
        d = defaultdict(dict)
        resn_map = {}
        for a in atoms:
            if a["Z"] == 1:
                continue
            key = (a["chain"], a["resi"])
            d[key][a["name"]] = a["xyz"]
            resn_map[key] = a["resn"]
        return d, resn_map

    init_map, resn_map = group_res(init_flx_atoms)
    out_map, _ = group_res(out_flx_atoms)

    n_eclipsed = 0
    n_outlier = 0
    rmsds = {}
    chis = {}
    for key, imap in init_map.items():
        omap = out_map.get(key, {})
        resn = resn_map[key]
        rlabel = f"{key[0]}:{resn}{key[1]}"
        diffs = [np.sum((omap[an] - xyz0) ** 2) for an, xyz0 in imap.items() if an != "CA" and an in omap]
        rmsds[rlabel] = float(np.sqrt(np.mean(diffs))) if diffs else 0.0

        chi1 = None
        chi2 = None
        if key in bb_n and "CA" in omap and "CB" in omap:
            cg_name = "CG1" if resn == "ILE" else "CG"
            if cg_name in omap:
                chi1 = calc_dihedral_deg(bb_n[key], omap["CA"], omap["CB"], omap[cg_name])
                if is_chi1_eclipsed(chi1):
                    n_eclipsed += 1
            cd_name = "CD1" if resn in ("PHE", "TYR", "TRP", "ILE") else "CD"
            if cg_name in omap and cd_name in omap:
                chi2 = calc_dihedral_deg(omap["CA"], omap["CB"], omap[cg_name], omap[cd_name])
            if chi1 is not None and is_rotamer_outlier(resn, chi1, chi2):
                n_outlier += 1
        chis[rlabel] = (round(chi1, 1) if chi1 is not None else None, round(chi2, 1) if chi2 is not None else None)

    return {
        "n_flex_res": len(init_map),
        "n_chi1_eclipsed": n_eclipsed,
        "n_rotamer_outlier": n_outlier,
        "mean_sc_rmsd": float(np.mean(list(rmsds.values()))) if rmsds else 0.0,
        "max_sc_rmsd": float(np.max(list(rmsds.values()))) if rmsds else 0.0,
        "per_res_rmsd": rmsds,
        "per_res_chi": chis,
    }


def _build_polar_hd_bonds(atoms: list) -> dict:
    hd_idx = [i for i, a in enumerate(atoms) if a["atype"] == "HD"]
    heavy_no = [i for i, a in enumerate(atoms) if a["atype"] in ("N", "NA", "O", "OA")]
    donor_h = defaultdict(list)
    if not hd_idx or not heavy_no:
        return donor_h
    h_xyz = np.array([atoms[i]["xyz"] for i in hd_idx])
    no_xyz = np.array([atoms[i]["xyz"] for i in heavy_no])
    dmat = np.linalg.norm(h_xyz[:, None, :] - no_xyz[None, :, :], axis=-1)
    for hi in range(len(hd_idx)):
        j_best = int(np.argmin(dmat[hi]))
        if dmat[hi, j_best] <= 1.25:
            donor_h[heavy_no[j_best]].append(h_xyz[hi])
    return donor_h


def _check_strict_hb(d_xyz, h_list, a_xyz, max_da=3.5, max_ha=2.5, min_ang=120.0):
    if not h_list:
        return False, None, None
    da = float(np.linalg.norm(d_xyz - a_xyz))
    if da > max_da:
        return False, None, None
    best_ang = -1.0
    best_ha = 99.0
    for h_xyz in h_list:
        v_hd = d_xyz - h_xyz
        v_ha = a_xyz - h_xyz
        ha = float(np.linalg.norm(v_ha))
        hd = float(np.linalg.norm(v_hd))
        if ha < 1e-6 or hd < 1e-6:
            continue
        ang = math.degrees(math.acos(float(np.clip(np.dot(v_hd, v_ha) / (hd * ha), -1.0, 1.0))))
        if ha <= max_ha and ang >= min_ang:
            return True, ha, ang
        if ang > best_ang:
            best_ang = ang
            best_ha = ha
    return False, best_ha, best_ang


def audit_3d_interactions_buggy_vs_strict(rec_rigid_pdbqt: Path, rec_flex_pdbqt: Path | None, lig_pdbqt: Path) -> dict:
    """
    Compare legacy buggy H-bond detector (heavy N/O <= 3.5 A, no H/angle) vs
    strict D-H...A geometric H-bond detector (d(D..A)<=3.5, d(H..A)<=2.5, angle>=120 deg),
    plus strict pi-pi, salt bridge, halogen, hydrophobic, chain bridging, and clash QC.
    """
    rec_all, _, _, _, _ = parse_pdbqt_model0(rec_rigid_pdbqt)
    if rec_flex_pdbqt is not None and rec_flex_pdbqt.exists():
        flx_all, _, _, _, _ = parse_pdbqt_model0(rec_flex_pdbqt)
        rec_all.extend(flx_all)
    lig_all, _, _, _, _ = parse_pdbqt_model0(lig_pdbqt)

    rec_dh_all = _build_polar_hd_bonds(rec_all)
    lig_dh_all = _build_polar_hd_bonds(lig_all)

    rec_hidx = [i for i, a in enumerate(rec_all) if a["atype"] not in ("H", "HD")]
    lig_hidx = [i for i, a in enumerate(lig_all) if a["atype"] not in ("H", "HD")]
    rec_atoms = [rec_all[i] for i in rec_hidx]
    lig_atoms = [lig_all[i] for i in lig_hidx]
    rec_dh = {ni: rec_dh_all.get(oi, []) for ni, oi in enumerate(rec_hidx)}
    lig_dh = {nj: lig_dh_all.get(oj, []) for nj, oj in enumerate(lig_hidx)}

    rec_xyz = np.array([a["xyz"] for a in rec_atoms])
    lig_xyz = np.array([a["xyz"] for a in lig_atoms])
    lmin = lig_xyz.min(axis=0) - 6.0
    lmax = lig_xyz.max(axis=0) + 6.0
    mask = np.all((rec_xyz >= lmin) & (rec_xyz <= lmax), axis=1)
    near_idx = np.where(mask)[0]
    near_rec = [rec_atoms[i] for i in near_idx]
    near_xyz = rec_xyz[near_idx]
    near_dh = [rec_dh.get(int(i), []) for i in near_idx]

    dmat = np.linalg.norm(near_xyz[:, None, :] - lig_xyz[None, :, :], axis=-1)
    min_dist = float(dmat.min())

    # Ligand aromatic rings
    lig_arom = [j for j, a in enumerate(lig_atoms) if a["atype"] == "A"]
    lig_rings = []
    visited = set()
    for j in lig_arom:
        if j in visited:
            continue
        comp, stack = [], [j]
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            comp.append(cur)
            for k in lig_arom:
                if k not in visited and np.linalg.norm(lig_xyz[cur] - lig_xyz[k]) < 1.65:
                    stack.append(k)
        if len(comp) >= 5:
            lig_rings.append(lig_xyz[comp].mean(axis=0))

    by_res = defaultdict(list)
    for ii, a in enumerate(near_rec):
        by_res[f"{a['chain']}:{a['resn']}{a['resi']}"].append((ii, a))

    buggy_hb_res = set()
    strict_hb_res = set()
    false_hb_reasons = Counter()
    pipi_res = set()
    hydro_res = set()
    salt_res = set()
    halo_res = set()
    chains_contacted = set()

    buggy_pairs = 0
    strict_pairs = 0

    for rkey, items in by_res.items():
        idxs = [i for i, _ in items]
        r_min = float(dmat[idxs].min())
        if r_min > 5.5:
            continue
        resn = items[0][1]["resn"]
        chain = items[0][1]["chain"]
        if r_min <= 4.0 and resn not in ("ACE", "NME"):
            chains_contacted.add(chain)

        for ii, ra in items:
            rat = ra["atype"]
            rname = ra["name"]
            rh = near_dh[ii]
            for j, la in enumerate(lig_atoms):
                d = float(dmat[ii, j])
                lat = la["atype"]
                if d <= 3.5 and rat in ("N", "NA", "O", "OA") and lat in ("N", "NA", "O", "OA"):
                    is_buggy = (rat in ("NA", "OA")) or (lat in ("NA", "OA"))
                    lh = lig_dh.get(j, [])
                    rec_don = (lat in ("NA", "OA")) and _check_strict_hb(near_xyz[ii], rh, lig_xyz[j])[0]
                    lig_don = (rat in ("NA", "OA")) and _check_strict_hb(lig_xyz[j], lh, near_xyz[ii])[0]
                    is_strict = rec_don or lig_don
                    if is_buggy:
                        buggy_hb_res.add(rkey)
                        buggy_pairs += 1
                    if is_strict:
                        strict_hb_res.add(rkey)
                        strict_pairs += 1
                    elif is_buggy:
                        # Classify false-positive reason
                        has_any_h = (len(rh) > 0 and lat in ("NA", "OA")) or (len(lh) > 0 and rat in ("NA", "OA"))
                        if not has_any_h:
                            if rat == "OA" and lat == "OA":
                                false_hb_reasons["O_O_dual_acceptor_no_H"] += 1
                            else:
                                false_hb_reasons["no_polar_H_donor"] += 1
                        else:
                            false_hb_reasons["bad_DHA_angle_or_HA_dist"] += 1

                if d <= 4.0 and rat in ("C", "A") and lat in ("C", "A"):
                    hydro_res.add(rkey)
                if d <= 4.0:
                    if resn in POS_RES and rname in ("NH1", "NH2", "NE", "NZ") and lat == "OA" and la["charge"] < -0.25:
                        salt_res.add(rkey)
                    if resn in NEG_RES and rname in ("OD1", "OD2", "OE1", "OE2") and lat in ("N", "NA") and la["charge"] > 0.05:
                        salt_res.add(rkey)
                if d <= 3.8 and lat in ("F", "Cl", "Br", "I") and rat in ("OA", "NA", "N"):
                    halo_res.add(rkey)

        if resn in AROM_RES and lig_rings:
            amap = {a["name"]: a["xyz"] for _, a in items}
            for rnames in AROM_RING_ATOMS[resn]:
                pts = [amap[n] for n in rnames if n in amap]
                if len(pts) >= 5:
                    rc = np.mean(pts, axis=0)
                    for lc in lig_rings:
                        if np.linalg.norm(rc - lc) <= 5.5:
                            pipi_res.add(rkey)

    return {
        "min_heavy_dist_A": round(min_dist, 3),
        "severe_clash_lt2A": min_dist < 2.0,
        "ternary_KPR_bridge": {"K", "P", "R"}.issubset(chains_contacted),
        "binary_PR_bridge": {"P", "R"}.issubset(chains_contacted),
        "n_buggy_hb_res": len(buggy_hb_res),
        "n_strict_hb_res": len(strict_hb_res),
        "n_false_hb_res": len(buggy_hb_res - strict_hb_res),
        "buggy_hb_pairs": buggy_pairs,
        "strict_hb_pairs": strict_pairs,
        "false_hb_pairs": buggy_pairs - strict_pairs,
        "false_hb_reasons": dict(false_hb_reasons),
        "buggy_hb_res_list": sorted(buggy_hb_res),
        "strict_hb_res_list": sorted(strict_hb_res),
        "n_pipi_res": len(pipi_res),
        "pipi_res_list": sorted(pipi_res),
        "n_hydro_res": len(hydro_res),
        "n_salt_res": len(salt_res),
        "n_halo_res": len(halo_res),
    }


def compute_ligand_mmff_strain_and_protonation(smiles: str, docked_pdbqt: Path) -> dict:
    """
    Audit:
      1. Ligand conformational strain dE_strain (MMFF94s docked pose - local minimized pose, kcal/mol)
         by mapping heavy-atom coordinates from docked PDBQT onto RDKit 3D mol (adding Hs, optimizing Hs only
         for docked SP energy, then full minimization).
      2. OpenBabel PDBQT protonation vs expected physiological pH 7.4 ionization alerts:
         - Carboxylic acid (pKa ~4) left neutral (-COOH with HD) instead of -COO-
         - Tetrazole (pKa ~4.9) left neutral
         - Aliphatic amine / piperazine / basic N (pKa ~8-10) left neutral instead of protonated
         - Sulfonamide / phenol checks
    """
    mol_ref = Chem.MolFromSmiles(smiles)
    if mol_ref is None:
        return {"mmff_strain_kcal": None, "ph74_alerts": "invalid_smiles", "pdbqt_net_charge": None, "pdbqt_n_hd": 0}

    lig_atoms, _, _, _, _ = parse_pdbqt_model0(docked_pdbqt)
    net_q = sum(a["charge"] for a in lig_atoms)
    n_hd = sum(1 for a in lig_atoms if a["atype"] == "HD")

    # SMARTS-based physiological pH 7.4 ionization checks
    alerts = []
    # Check if PDBQT actually has deprotonated/protonated forms by checking HD counts on O/N
    # Note: OpenBabel without -p 7.4 preserves the neutral input SMILES protonation state!
    pat_cooh = Chem.MolFromSmarts("[CX3](=O)[OX2H1]")
    pat_tetrazole = Chem.MolFromSmarts("c1nnn[nH]1")
    pat_basic_amine = Chem.MolFromSmarts("[NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$(N[a]);!$(N=*);!$(N#*)]")
    pat_guanidine = Chem.MolFromSmarts("[NX3][CX3](=[NX2])[NX3]")
    if mol_ref.HasSubstructMatch(pat_cooh):
        alerts.append("neutral_COOH_at_pH7.4")
    if mol_ref.HasSubstructMatch(pat_tetrazole):
        alerts.append("neutral_tetrazole_at_pH7.4")
    if mol_ref.HasSubstructMatch(pat_basic_amine):
        alerts.append("unprotonated_aliphatic_amine_at_pH7.4")
    if mol_ref.HasSubstructMatch(pat_guanidine):
        alerts.append("unprotonated_guanidine_at_pH7.4")

    # Compute heavy-atom internal strain via RDKit using OpenBabel-read 3D geometry?
    # Better: reconstruct docked heavy-atom PDB block, read via RDKit AssignBondOrdersFromTemplate!
    mmff_strain = None
    try:
        pdb_lines = []
        serial = 1
        for a in lig_atoms:
            if a["Z"] == 1:
                continue
            elem = {6: "C", 7: "N", 8: "O", 9: "F", 15: "P", 16: "S", 17: "Cl", 35: "Br", 53: "I"}.get(a["Z"], "C")
            pdb_lines.append(
                f"HETATM{serial:5d} {elem:>2s}{serial:<2d} UNL A   1    "
                f"{a['xyz'][0]:8.3f}{a['xyz'][1]:8.3f}{a['xyz'][2]:8.3f}  1.00  0.00          {elem:>2s}\n"
            )
            serial += 1
        pdb_lines.append("END\n")
        m_pdb = Chem.MolFromPDBBlock("".join(pdb_lines), removeHs=True, sanitize=False)
        if m_pdb is not None:
            m_bound = AllChem.AssignBondOrdersFromTemplate(mol_ref, m_pdb)
            m_h = Chem.AddHs(m_bound, addCoords=True)
            if AllChem.MMFFHasAllMoleculeParams(m_h):
                props = AllChem.MMFFGetMoleculeProperties(m_h, mmffVariant="MMFF94s")
                # Fix heavy atoms, relax only newly placed H atoms to get docked-pose energy
                ff_h = AllChem.MMFFGetMoleculeForceField(m_h, props)
                if ff_h is not None:
                    for atom in m_h.GetAtoms():
                        if atom.GetAtomicNum() > 1:
                            ff_h.MMFFAddPositionConstraint(atom.GetIdx(), 0.0, 1000.0)
                    ff_h.Minimize(maxIts=200)
                    # Evaluate unrestrained single-point energy at docked heavy-atom pose
                    ff_sp = AllChem.MMFFGetMoleculeForceField(m_h, props)
                    e_dock = ff_sp.CalcEnergy()
                    # Fully minimize local conformer
                    m_min = Chem.Mol(m_h)
                    ff_min = AllChem.MMFFGetMoleculeForceField(m_min, props)
                    ff_min.Minimize(maxIts=500)
                    e_min = ff_min.CalcEnergy()
                    mmff_strain = round(float(max(0.0, e_dock - e_min)), 3)
    except Exception:
        mmff_strain = None

    return {
        "mmff_strain_kcal": mmff_strain,
        "ph74_alerts": ";".join(alerts) if alerts else "none",
        "has_ph74_alert": len(alerts) > 0,
        "pdbqt_net_charge": round(float(net_q), 3),
        "pdbqt_n_hd": n_hd,
    }


def compute_heavy_pose_rmsd(pdbqt1: Path, pdbqt2: Path) -> float | None:
    """In-place heavy-atom RMSD (A) between two docked poses of the same ligand (same atom order)."""
    if not pdbqt1.exists() or not pdbqt2.exists():
        return None
    a1, _, _, _, _ = parse_pdbqt_model0(pdbqt1)
    a2, _, _, _, _ = parse_pdbqt_model0(pdbqt2)
    h1 = np.array([a["xyz"] for a in a1 if a["Z"] != 1])
    h2 = np.array([a["xyz"] for a in a2 if a["Z"] != 1])
    if len(h1) != len(h2) or len(h1) == 0:
        return None
    return round(float(np.sqrt(np.mean(np.sum((h1 - h2) ** 2, axis=-1)))), 3)


def decompose_flex_arm(
    arm_name: str,
    frames: list[str],
    mol_ids: list[str],
    rec_cfg: dict,
    dock_root: Path,
    rigid_arm_name: str,
    dof_flex: int,
) -> pd.DataFrame:
    """Run exact Vina energy decomposition + sidechain rotamer/clash audit for a flex arm."""
    rows = []
    for fid in frames:
        ainfo = rec_cfg["frames"][fid]["flex_arms"][arm_name]
        rig_a, _, _, _, _ = parse_pdbqt_model0(Path(ainfo["rigid_pdbqt"]))
        flx0_a, _, _, _, _ = parse_pdbqt_model0(Path(ainfo["flex_pdbqt"]))
        rig_v = assign_vina_types(rig_a)
        flx0_v = assign_vina_types(flx0_a)
        excl_fr = build_flex_rigid_excl(flx0_a, rig_a)
        e_fr0, _, min_fr0, cl_fr0 = vina_inter_fast(flx0_v, rig_v, excl_fr)
        e_ff0 = vina_intra_fast(flx0_v)
        e_prot0 = e_fr0 + e_ff0

        # Load rigid arm scores for comparison
        rig_csv = dock_root / rigid_arm_name / fid / f"scores_{fid}.csv"
        rig_map = pd.read_csv(rig_csv).set_index("mol_id")["top1_score"].to_dict() if rig_csv.exists() else {}

        for mid in mol_ids:
            lp = dock_root / arm_name / fid / "poses" / f"{mid}_out.pdbqt"
            fp = dock_root / arm_name / fid / "flex_poses" / f"{mid}_flex.pdbqt"
            if not lp.exists() or not fp.exists():
                continue
            lig_a, ntor, vtor, ptor, rep_sc = parse_pdbqt_model0(lp)
            flx_a, _, _, _, _ = parse_pdbqt_model0(fp)
            lig_v = assign_vina_types(lig_a)
            flx_v = assign_vina_types(flx_a)

            e_lr, c_lr, min_lr, _ = vina_inter_fast(lig_v, rig_v)
            e_lf, c_lf, min_lf, _ = vina_inter_fast(lig_v, flx_v)
            e_l_raw = e_lr + e_lf
            denom = 1.0 + OMEGA * ntor
            pure_norm = e_l_raw / denom
            e_l_intra = vina_intra_fast(lig_v)

            e_fr, _, min_fr, cl_fr = vina_inter_fast(flx_v, rig_v, excl_fr)
            e_ff = vina_intra_fast(flx_v)
            e_prot = e_fr + e_ff
            de_prot = e_prot - e_prot0
            net_penalized = pure_norm + max(0.0, de_prot)

            dof_lig = 6 + vtor
            flex_ratio = min(0.5 * dof_lig / max(dof_flex, 1), 0.5)

            sc_info = audit_flex_sidechains(rig_a, flx0_a, flx_a)
            rig_sc = rig_map.get(mid, np.nan)

            row = {
                "arm": arm_name,
                "frame": fid,
                "mol_id": mid,
                "reported_score": round(float(rep_sc), 4),
                "rigid_score": round(float(rig_sc), 4) if pd.notna(rig_sc) else np.nan,
                "delta_flex_vs_rigid": round(float(rep_sc - rig_sc), 4) if pd.notna(rig_sc) else np.nan,
                "pure_lig_norm": round(float(pure_norm), 4),
                "score_minus_pure": round(float(rep_sc - pure_norm), 4),
                "E_lig_inter_raw": round(float(e_l_raw), 4),
                "E_lig_rigid": round(float(e_lr), 4),
                "E_lig_flex": round(float(e_lf), 4),
                "E_gauss1": round(float(c_lr["g1"] + c_lf["g1"]), 4),
                "E_gauss2": round(float(c_lr["g2"] + c_lf["g2"]), 4),
                "E_repulsion": round(float(c_lr["rep"] + c_lf["rep"]), 4),
                "E_hydrophobic": round(float(c_lr["hyd"] + c_lf["hyd"]), 4),
                "E_hbond": round(float(c_lr["hb"] + c_lf["hb"]), 4),
                "E_lig_intra": round(float(e_l_intra), 4),
                "exact_ntor": ntor,
                "vina_heavy_tors": vtor,
                "dof_lig": dof_lig,
                "flex_ratio_gamma": round(flex_ratio, 4),
                "E_prot_init": round(float(e_prot0), 4),
                "E_prot_docked": round(float(e_prot), 4),
                "dE_prot_flex": round(float(de_prot), 4),
                "net_score_penalized": round(float(net_penalized), 4),
                "delta_net_vs_rigid": round(float(net_penalized - rig_sc), 4) if pd.notna(rig_sc) else np.nan,
                "min_lig_prot_dist_A": round(float(min(min_lr, min_lf)), 3),
                "flex_vs_rigid_min_dist_A": round(float(min_fr), 3),
                "flex_vs_rigid_clash_lt2p5_init": cl_fr0,
                "flex_vs_rigid_clash_lt2p5": cl_fr,
                "n_chi1_eclipsed": sc_info["n_chi1_eclipsed"],
                "n_rotamer_outlier": sc_info["n_rotamer_outlier"],
                "mean_sc_rmsd_A": round(sc_info["mean_sc_rmsd"], 3),
                "max_sc_rmsd_A": round(sc_info["max_sc_rmsd"], 3),
            }
            if arm_name == "box2_w113" and "R:TRP113" in sc_info["per_res_chi"]:
                row["w113_rmsd_A"] = round(sc_info["per_res_rmsd"]["R:TRP113"], 3)
                row["w113_chi1"] = sc_info["per_res_chi"]["R:TRP113"][0]
                row["w113_chi2"] = sc_info["per_res_chi"]["R:TRP113"][1]
            rows.append(row)
        print(f"  Decomposed {arm_name} | {fid}: {len(mol_ids)} mols (init E_prot={e_prot0:.2f}, init clash<2.5={cl_fr0})", flush=True)
    return pd.DataFrame(rows)


def compute_roc_auc(pos_scores, neg_scores):
    pos = np.asarray(pos_scores, dtype=float)
    neg = np.asarray(neg_scores, dtype=float)
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    wins = sum(np.sum(p < neg) + 0.5 * np.sum(p == neg) for p in pos)
    return float(wins / (len(pos) * len(neg)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="10177/phase3/step2_2")
    parser.add_argument("--use-cache", action="store_true", help="Reuse precomputed decomposition CSVs if present")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    s4_root = Path("10177/trackb_step4")
    s3_root = Path("10177/trackb_step3")
    rel_root = out_dir / "relaxed_control"

    leg_rec_cfg = json.load(open(s4_root / "receptors" / "step4_receptor_configs.json"))
    rel_rec_cfg = json.load(open(rel_root / "relaxed_receptor_configs.json"))
    debug_probe = json.load(open(out_dir / "debug_probe" / "dsdpflex_debug_probe.json"))

    b1_man = pd.read_csv(s4_root / "ligands" / "manifest_box1_primary.csv").set_index("mol_id")
    b1_neg = pd.read_csv(s4_root / "ligands" / "manifest_box1_aux_neg_ctrl.csv").set_index("mol_id")
    b2_man = pd.read_csv(s4_root / "ligands" / "manifest_box2_primary.csv").set_index("mol_id")
    b1_all_meta = pd.concat([b1_man, b1_neg])
    b1_all_meta["is_neg_ctrl"] = b1_all_meta.index.isin(b1_neg.index)

    b1_prim_ids = b1_man.index.tolist()
    b1_neg_ids = b1_neg.index.tolist()
    b1_all_ids = b1_prim_ids + b1_neg_ids
    b2_all_ids = b2_man.index.tolist()

    # =========================================================================
    # 1. Exact Vina Energy Decomposition & Protein Strain Audit
    # =========================================================================
    p_b1_leg = out_dir / "dsdpflex_energy_decomp_box1_legacy.csv"
    p_b1_rel = out_dir / "dsdpflex_energy_decomp_box1_relaxed.csv"
    p_b2_all = out_dir / "box2_specificity_and_relaxed_audit.csv"
    if args.use_cache and p_b1_leg.exists() and p_b1_rel.exists() and p_b2_all.exists():
        print("=== [1-2/5] Loading cached decomposition CSVs ===")
        df_b1_leg = pd.read_csv(p_b1_leg)
        df_b1_rel = pd.read_csv(p_b1_rel)
        df_b2_all = pd.read_csv(p_b2_all)
        df_b2_leg_w113 = df_b2_all[(df_b2_all["receptor_set"] == "legacy") & (df_b2_all["arm"] == "box2_w113")].copy()
        df_b2_leg_flx4 = df_b2_all[(df_b2_all["receptor_set"] == "legacy") & (df_b2_all["arm"] == "box2_flex4")].copy()
        df_b2_rel_w113 = df_b2_all[(df_b2_all["receptor_set"] == "relaxed_acemne") & (df_b2_all["arm"] == "box2_w113")].copy()
    else:
        print("=== [1/5] Decomposing Box 1 Legacy vs Relaxed ACE/NME ===")
        df_b1_leg = decompose_flex_arm(
            "box1_flex5", ["frame_02", "frame_03", "frame_04", "frame_05"],
            b1_all_ids, leg_rec_cfg, s4_root / "docking", "box1_rigid", dof_flex=12
        )
        df_b1_leg.to_csv(p_b1_leg, index=False)

        df_b1_rel = decompose_flex_arm(
            "box1_flex5", ["6CM9_ref", "frame_02", "frame_03", "frame_04"],
            b1_all_ids, rel_rec_cfg, rel_root / "docking", "box1_rigid", dof_flex=12
        )
        df_b1_rel.to_csv(p_b1_rel, index=False)

        print("=== [2/5] Decomposing Box 2 Legacy (w113 & flex4) vs Relaxed ACE/NME (w113) ===")
        df_b2_leg_w113 = decompose_flex_arm(
            "box2_w113", ["frame_02", "frame_03", "frame_04", "frame_05", "frame_09"],
            b2_all_ids, leg_rec_cfg, s4_root / "docking", "box2_rigid", dof_flex=2
        )
        df_b2_leg_flx4 = decompose_flex_arm(
            "box2_flex4", ["frame_03", "frame_05", "frame_09"],
            b2_all_ids, leg_rec_cfg, s4_root / "docking", "box2_rigid", dof_flex=8
        )
        df_b2_rel_w113 = decompose_flex_arm(
            "box2_w113", ["6CM9_ref", "frame_02", "frame_03", "frame_04", "frame_09", "frame_09_preNVT"],
            b2_all_ids, rel_rec_cfg, rel_root / "docking", "box2_rigid", dof_flex=2
        )
        df_b2_all = pd.concat([
            df_b2_leg_w113.assign(receptor_set="legacy"),
            df_b2_leg_flx4.assign(receptor_set="legacy"),
            df_b2_rel_w113.assign(receptor_set="relaxed_acemne"),
        ], ignore_index=True)
        df_b2_all.to_csv(p_b2_all, index=False)

    # =========================================================================
    # 2. Box 1 Master Comparison (Legacy vs Relaxed ACE/NME, PCB, Caps, MMFF Strain, Protonation)
    # =========================================================================
    print("=== [3/5] Building Box 1 Legacy vs Relaxed Comparison, MMFF Strain & pH 7.4 Audit ===")
    piv_leg_rep = df_b1_leg.pivot(index="mol_id", columns="frame", values="reported_score")
    piv_leg_rig = df_b1_leg.pivot(index="mol_id", columns="frame", values="rigid_score")
    piv_leg_dep = df_b1_leg.pivot(index="mol_id", columns="frame", values="dE_prot_flex")
    piv_leg_net = df_b1_leg.pivot(index="mol_id", columns="frame", values="net_score_penalized")

    piv_rel_rep = df_b1_rel.pivot(index="mol_id", columns="frame", values="reported_score")
    piv_rel_rig = df_b1_rel.pivot(index="mol_id", columns="frame", values="rigid_score")
    piv_rel_dep = df_b1_rel.pivot(index="mol_id", columns="frame", values="dE_prot_flex")
    piv_rel_net = df_b1_rel.pivot(index="mol_id", columns="frame", values="net_score_penalized")

    # Load legacy all-10-frame Step 4 refined table for cross-reference
    leg_ref300 = pd.read_csv(s4_root / "analysis" / "step4_box1_refined_all300.csv").set_index("mol_id")
    leg_top50_df = pd.read_csv(s4_root / "analysis" / "step4_box1_top50_refined_3d.csv").set_index("mol_id")
    leg_top50_ids = leg_top50_df.index.tolist()

    comp = b1_all_meta[[
        "source", "canonical_smiles", "MW", "HeavyAtoms", "cLogP", "HBD", "HBA",
        "TPSA", "RotB", "Fsp3", "QED", "is_macrocycle", "stratum", "pains_flag", "is_neg_ctrl",
        "best_score", "best_frame",
    ]].rename(columns={"best_score": "unidock_best", "best_frame": "unidock_best_frame"}).copy()

    for fid in ["frame_02", "frame_03", "frame_04", "frame_05"]:
        comp[f"leg_rig_{fid}"] = piv_leg_rig[fid]
        comp[f"leg_flx_{fid}"] = piv_leg_rep[fid]
        comp[f"leg_dEp_{fid}"] = piv_leg_dep[fid]
        comp[f"leg_net_{fid}"] = piv_leg_net[fid]
    for fid in ["6CM9_ref", "frame_02", "frame_03", "frame_04"]:
        comp[f"rel_rig_{fid}"] = piv_rel_rig[fid]
        comp[f"rel_flx_{fid}"] = piv_rel_rep[fid]
        comp[f"rel_dEp_{fid}"] = piv_rel_dep[fid]
        comp[f"rel_net_{fid}"] = piv_rel_net[fid]

    # Aggregates over physical near-native frames (F02-F04) and native+F02-F04
    f234 = ["frame_02", "frame_03", "frame_04"]
    f_phys = ["6CM9_ref", "frame_02", "frame_03", "frame_04"]
    comp["leg_rig_best_f234"] = piv_leg_rig[f234].min(axis=1)
    comp["leg_flx_best_f234"] = piv_leg_rep[f234].min(axis=1)
    comp["leg_flx_best_f234_frame"] = piv_leg_rep[f234].idxmin(axis=1)
    comp["leg_net_best_f234"] = piv_leg_net[f234].min(axis=1)

    comp["rel_rig_best_phys"] = piv_rel_rig[f_phys].min(axis=1)
    comp["rel_rig_best_phys_frame"] = piv_rel_rig[f_phys].idxmin(axis=1)
    comp["rel_flx_best_phys"] = piv_rel_rep[f_phys].min(axis=1)
    comp["rel_flx_best_phys_frame"] = piv_rel_rep[f_phys].idxmin(axis=1)
    comp["rel_net_best_phys"] = piv_rel_net[f_phys].min(axis=1)
    comp["rel_net_best_phys_frame"] = piv_rel_net[f_phys].idxmin(axis=1)

    comp["rel_rig_best_f234"] = piv_rel_rig[f234].min(axis=1)
    comp["rel_flx_best_f234"] = piv_rel_rep[f234].min(axis=1)
    comp["rel_net_best_f234"] = piv_rel_net[f234].min(axis=1)

    comp["leg_delta_f02"] = comp["leg_flx_frame_02"] - comp["leg_rig_frame_02"]
    comp["rel_delta_f02"] = comp["rel_flx_frame_02"] - comp["rel_rig_frame_02"]
    comp["shift_rel_vs_leg_flx_f234"] = comp["rel_flx_best_f234"] - comp["leg_flx_best_f234"]
    comp["shift_rel_vs_leg_rig_f234"] = comp["rel_rig_best_f234"] - comp["leg_rig_best_f234"]

    comp["rel_rig_LE"] = -comp["rel_rig_best_phys"] / comp["HeavyAtoms"]
    comp["rel_flx_LE"] = -comp["rel_flx_best_phys"] / comp["HeavyAtoms"]
    comp["rel_net_LE"] = -comp["rel_net_best_phys"] / comp["HeavyAtoms"]
    # Standard medicinal chemistry LLE = pKd_est - cLogP, where pKd_est = -dG / 1.364 (298 K)
    comp["rel_rig_pKd_est"] = -comp["rel_rig_best_phys"] / 1.364
    comp["rel_rig_LLE_std"] = comp["rel_rig_pKd_est"] - comp["cLogP"]
    comp["rel_net_LLE_std"] = (-comp["rel_net_best_phys"] / 1.364) - comp["cLogP"]

    comp["is_pcb_or_apolar_outlier"] = comp.index.isin(PCB_AND_APOLAR_IDS)
    comp["is_step21_cap_clash"] = comp.index.isin(STEP21_CAP_CLASH_IDS)
    comp["is_legacy_top50"] = comp.index.isin(leg_top50_ids)

    # Identify Relaxed Top-50 (non-PAINS, non-macrocycle, primary 300) by rel_flx_best_phys AND by rel_net_best_phys
    prim_drug = comp[(~comp["is_neg_ctrl"]) & (~comp["is_macrocycle"].astype(bool)) & (~comp["pains_flag"].astype(bool))]
    rel_flx_top50_ids = prim_drug.sort_values("rel_flx_best_phys").head(50).index.tolist()
    rel_net_top50_ids = prim_drug.sort_values("rel_net_best_phys").head(50).index.tolist()
    rel_rig_top50_ids = prim_drug.sort_values("rel_rig_best_phys").head(50).index.tolist()
    comp["is_relaxed_flx_top50"] = comp.index.isin(rel_flx_top50_ids)
    comp["is_relaxed_net_top50"] = comp.index.isin(rel_net_top50_ids)

    # Compute pose RMSD (legacy vs relaxed) on same best frame for Step 2.1 cap-clash & key hits
    pose_rmsd_map = {}
    mmff_strain_leg_map = {}
    mmff_strain_rel_map = {}
    ph74_alert_map = {}
    ph74_flag_map = {}

    audit_mols = sorted(set(leg_top50_ids) | set(rel_net_top50_ids[:30]) | set(PCB_AND_APOLAR_IDS) | set(STEP21_CAP_CLASH_IDS))
    for mid in audit_mols:
        smi = comp.loc[mid, "canonical_smiles"]
        bf_leg = leg_ref300.loc[mid, "dsdpflex_best_frame"] if mid in leg_ref300.index else comp.loc[mid, "leg_flx_best_f234_frame"]
        lp_leg = s4_root / "docking" / "box1_flex5" / bf_leg / "poses" / f"{mid}_out.pdbqt"
        bf_rel = comp.loc[mid, "rel_flx_best_phys_frame"]
        lp_rel = rel_root / "docking" / "box1_flex5" / bf_rel / "poses" / f"{mid}_out.pdbqt"

        st_l = compute_ligand_mmff_strain_and_protonation(smi, lp_leg)
        st_r = compute_ligand_mmff_strain_and_protonation(smi, lp_rel)
        mmff_strain_leg_map[mid] = st_l["mmff_strain_kcal"]
        mmff_strain_rel_map[mid] = st_r["mmff_strain_kcal"]
        ph74_alert_map[mid] = st_l["ph74_alerts"]
        ph74_flag_map[mid] = st_l["has_ph74_alert"]

        # Same-frame RMSD if bf_leg in f234
        if bf_leg in f234:
            lp_rel_same = rel_root / "docking" / "box1_flex5" / bf_leg / "poses" / f"{mid}_out.pdbqt"
            pose_rmsd_map[mid] = compute_heavy_pose_rmsd(lp_leg, lp_rel_same)

    comp["mmff_strain_leg_kcal"] = pd.Series(mmff_strain_leg_map)
    comp["mmff_strain_rel_kcal"] = pd.Series(mmff_strain_rel_map)
    comp["ph74_alerts"] = pd.Series(ph74_alert_map)
    comp["has_ph74_alert"] = pd.Series(ph74_flag_map)
    comp["same_frame_pose_rmsd_leg_vs_rel_A"] = pd.Series(pose_rmsd_map)

    comp.reset_index().to_csv(out_dir / "box1_legacy_vs_relaxed_comparison.csv", index=False)

    # =========================================================================
    # 3. H-bond Bug Audit & Strict 3D Interactions (Box 1 & Box 2)
    # =========================================================================
    print("=== [4/5] Running Legacy Buggy vs Strict Geometric D-H...A 3D Interaction Audit ===")
    hb_b1_rows = []
    leg_buggy_res_cnt = Counter()
    leg_strict_res_cnt = Counter()
    leg_false_reasons = Counter()
    for mid in leg_top50_ids:
        bf = leg_top50_df.loc[mid, "dsdpflex_best_frame"]
        ainfo = leg_rec_cfg["frames"][bf]["flex_arms"]["box1_flex5"]
        lp = s4_root / "docking" / "box1_flex5" / bf / "poses" / f"{mid}_out.pdbqt"
        fp = s4_root / "docking" / "box1_flex5" / bf / "flex_poses" / f"{mid}_flex.pdbqt"
        res = audit_3d_interactions_buggy_vs_strict(Path(ainfo["rigid_pdbqt"]), fp, lp)
        for rk in res["buggy_hb_res_list"]:
            leg_buggy_res_cnt[rk] += 1
        for rk in res["strict_hb_res_list"]:
            leg_strict_res_cnt[rk] += 1
        for k, v in res["false_hb_reasons"].items():
            leg_false_reasons[k] += v
        hb_b1_rows.append({
            "set": "legacy_top50", "mol_id": mid, "frame": bf,
            "score": float(leg_top50_df.loc[mid, "dsdpflex_best"]),
            "min_heavy_dist_A": res["min_heavy_dist_A"],
            "ternary_KPR": res["ternary_KPR_bridge"],
            "n_buggy_hb_res": res["n_buggy_hb_res"],
            "n_strict_hb_res": res["n_strict_hb_res"],
            "n_false_hb_res": res["n_false_hb_res"],
            "buggy_hb_pairs": res["buggy_hb_pairs"],
            "strict_hb_pairs": res["strict_hb_pairs"],
            "false_hb_pairs": res["false_hb_pairs"],
            "n_pipi_res": res["n_pipi_res"],
            "n_salt_res": res["n_salt_res"],
            "n_hydro_res": res["n_hydro_res"],
            "buggy_hb_res": ";".join(res["buggy_hb_res_list"]),
            "strict_hb_res": ";".join(res["strict_hb_res_list"]),
        })

    rel_strict_res_cnt = Counter()
    for mid in rel_net_top50_ids:
        bf = comp.loc[mid, "rel_net_best_phys_frame"]
        ainfo = rel_rec_cfg["frames"][bf]["flex_arms"]["box1_flex5"]
        lp = rel_root / "docking" / "box1_flex5" / bf / "poses" / f"{mid}_out.pdbqt"
        fp = rel_root / "docking" / "box1_flex5" / bf / "flex_poses" / f"{mid}_flex.pdbqt"
        res = audit_3d_interactions_buggy_vs_strict(Path(ainfo["rigid_pdbqt"]), fp, lp)
        for rk in res["strict_hb_res_list"]:
            rel_strict_res_cnt[rk] += 1
        hb_b1_rows.append({
            "set": "relaxed_net_top50", "mol_id": mid, "frame": bf,
            "score": float(comp.loc[mid, "rel_net_best_phys"]),
            "min_heavy_dist_A": res["min_heavy_dist_A"],
            "ternary_KPR": res["ternary_KPR_bridge"],
            "n_buggy_hb_res": res["n_buggy_hb_res"],
            "n_strict_hb_res": res["n_strict_hb_res"],
            "n_false_hb_res": res["n_false_hb_res"],
            "buggy_hb_pairs": res["buggy_hb_pairs"],
            "strict_hb_pairs": res["strict_hb_pairs"],
            "false_hb_pairs": res["false_hb_pairs"],
            "n_pipi_res": res["n_pipi_res"],
            "n_salt_res": res["n_salt_res"],
            "n_hydro_res": res["n_hydro_res"],
            "buggy_hb_res": ";".join(res["buggy_hb_res_list"]),
            "strict_hb_res": ";".join(res["strict_hb_res_list"]),
        })
    df_hb_b1 = pd.DataFrame(hb_b1_rows)
    df_hb_b1.to_csv(out_dir / "hbond_bug_audit_and_strict_3d_box1.csv", index=False)

    # Box 2 probes 3D audit (legacy F03/F05/F09 + relaxed 6CM9_ref/F03/F09_preNVT)
    hb_b2_rows = []
    for rset, rcfg, droot, frames_check in [
        ("legacy", leg_rec_cfg, s4_root / "docking", ["frame_03", "frame_05", "frame_09"]),
        ("relaxed_acemne", rel_rec_cfg, rel_root / "docking", ["6CM9_ref", "frame_03", "frame_09", "frame_09_preNVT"]),
    ]:
        for fid in frames_check:
            ainfo = rcfg["frames"][fid]["flex_arms"]["box2_w113"]
            for p in PROBES:
                lp = droot / "box2_w113" / fid / "poses" / f"{p}_out.pdbqt"
                fp = droot / "box2_w113" / fid / "flex_poses" / f"{p}_flex.pdbqt"
                if not lp.exists():
                    continue
                res = audit_3d_interactions_buggy_vs_strict(Path(ainfo["rigid_pdbqt"]), fp, lp)
                hb_b2_rows.append({
                    "receptor_set": rset, "arm": "box2_w113", "frame": fid, "mol_id": p,
                    "min_heavy_dist_A": res["min_heavy_dist_A"],
                    "n_buggy_hb_res": res["n_buggy_hb_res"],
                    "n_strict_hb_res": res["n_strict_hb_res"],
                    "n_false_hb_res": res["n_false_hb_res"],
                    "n_pipi_res": res["n_pipi_res"],
                    "n_hydro_res": res["n_hydro_res"],
                    "strict_hb_res": ";".join(res["strict_hb_res_list"]),
                    "pipi_res": ";".join(res["pipi_res_list"]),
                })
    pd.DataFrame(hb_b2_rows).to_csv(out_dir / "hbond_bug_audit_and_strict_3d_box2.csv", index=False)

    # =========================================================================
    # 4. Assemble Comprehensive Summary JSON (All Numbers Verified for Report & Plots)
    # =========================================================================
    print("=== [5/5] Compiling Master Audit Summary JSON ===")

    # (A) DSDPFlex formula & strain statistics
    strain_stats = {}
    for label, sub_df in [("box1_legacy", df_b1_leg), ("box1_relaxed", df_b1_rel)]:
        strain_stats[label] = {}
        for fid, g in sub_df.groupby("frame"):
            g_prim = g[g["mol_id"].isin(b1_prim_ids)]
            g_neg = g[g["mol_id"].isin(b1_neg_ids)]
            strain_stats[label][fid] = {
                "n_prim": int(len(g_prim)),
                "rigid_med": round(float(g_prim["rigid_score"].median()), 3),
                "flex_rep_med": round(float(g_prim["reported_score"].median()), 3),
                "pure_lig_med": round(float(g_prim["pure_lig_norm"].median()), 3),
                "score_minus_pure_med": round(float(g_prim["score_minus_pure"].median()), 3),
                "delta_flex_vs_rig_med": round(float(g_prim["delta_flex_vs_rigid"].median()), 3),
                "dE_prot_med": round(float(g_prim["dE_prot_flex"].median()), 3),
                "dE_prot_p90": round(float(g_prim["dE_prot_flex"].quantile(0.9)), 3),
                "dE_prot_max": round(float(g_prim["dE_prot_flex"].max()), 3),
                "dE_prot_gt2_pct": round(100.0 * (g_prim["dE_prot_flex"] > 2.0).mean(), 1),
                "dE_prot_gt5_pct": round(100.0 * (g_prim["dE_prot_flex"] > 5.0).mean(), 1),
                "net_penalized_med": round(float(g_prim["net_score_penalized"].median()), 3),
                "delta_net_vs_rig_med": round(float(g_prim["delta_net_vs_rigid"].median()), 3),
                "rot_outlier_any_pct": round(100.0 * (g_prim["n_rotamer_outlier"] > 0).mean(), 1),
                "rot_outlier_mean": round(float(g_prim["n_rotamer_outlier"].mean()), 2),
                "chi1_eclipsed_any_pct": round(100.0 * (g_prim["n_chi1_eclipsed"] > 0).mean(), 1),
                "internal_clash_lt2p5_any_pct": round(100.0 * (g_prim["flex_vs_rigid_clash_lt2p5"] > 0).mean(), 1),
                "neg18_rig_med": round(float(g_neg["rigid_score"].median()), 3),
                "neg18_flx_med": round(float(g_neg["reported_score"].median()), 3),
                "neg18_delta_med": round(float(g_neg["delta_flex_vs_rigid"].median()), 3),
                "neg18_dE_prot_med": round(float(g_neg["dE_prot_flex"].median()), 3),
                "neg18_net_med": round(float(g_neg["net_score_penalized"].median()), 3),
            }

    # (B) PCB & F02 surge audit
    pcb_df = comp.loc[PCB_AND_APOLAR_IDS]
    f02_leg_pcb = df_b1_leg[(df_b1_leg["frame"] == "frame_02") & (df_b1_leg["mol_id"].isin(PCB_AND_APOLAR_IDS))]
    f02_rel_pcb = df_b1_rel[(df_b1_rel["frame"] == "frame_02") & (df_b1_rel["mol_id"].isin(PCB_AND_APOLAR_IDS))]
    pcb_audit = {
        "n_pcb_apolar": len(PCB_AND_APOLAR_IDS),
        "legacy_f02_rig_med": round(float(f02_leg_pcb["rigid_score"].median()), 3),
        "legacy_f02_flx_med": round(float(f02_leg_pcb["reported_score"].median()), 3),
        "legacy_f02_delta_med": round(float(f02_leg_pcb["delta_flex_vs_rigid"].median()), 3),
        "legacy_f02_dE_prot_med": round(float(f02_leg_pcb["dE_prot_flex"].median()), 3),
        "legacy_f02_net_med": round(float(f02_leg_pcb["net_score_penalized"].median()), 3),
        "legacy_f02_gamma_med": round(float(f02_leg_pcb["flex_ratio_gamma"].median()), 3),
        "legacy_f02_hbond_energy_med": round(float(f02_leg_pcb["E_hbond"].median()), 3),
        "relaxed_f02_rig_med": round(float(f02_rel_pcb["rigid_score"].median()), 3),
        "relaxed_f02_flx_med": round(float(f02_rel_pcb["reported_score"].median()), 3),
        "relaxed_f02_delta_med": round(float(f02_rel_pcb["delta_flex_vs_rigid"].median()), 3),
        "relaxed_f02_dE_prot_med": round(float(f02_rel_pcb["dE_prot_flex"].median()), 3),
        "relaxed_f02_net_med": round(float(f02_rel_pcb["net_score_penalized"].median()), 3),
        "relaxed_6cm9_rig_med": round(float(pcb_df["rel_rig_6CM9_ref"].median()), 3),
        "relaxed_6cm9_flx_med": round(float(pcb_df["rel_flx_6CM9_ref"].median()), 3),
        "relaxed_net_LLE_std_med": round(float(pcb_df["rel_net_LLE_std"].median()), 3),
        "per_mol": [
            {
                "mol_id": m,
                "HA": int(comp.loc[m, "HeavyAtoms"]),
                "cLogP": round(float(comp.loc[m, "cLogP"]), 2),
                "TPSA": round(float(comp.loc[m, "TPSA"]), 1),
                "leg_rig_f02": round(float(comp.loc[m, "leg_rig_frame_02"]), 3),
                "leg_flx_f02": round(float(comp.loc[m, "leg_flx_frame_02"]), 3),
                "leg_dEp_f02": round(float(comp.loc[m, "leg_dEp_frame_02"]), 3),
                "leg_net_f02": round(float(comp.loc[m, "leg_net_frame_02"]), 3),
                "rel_rig_f02": round(float(comp.loc[m, "rel_rig_frame_02"]), 3),
                "rel_flx_f02": round(float(comp.loc[m, "rel_flx_frame_02"]), 3),
                "rel_dEp_f02": round(float(comp.loc[m, "rel_dEp_frame_02"]), 3),
                "rel_net_f02": round(float(comp.loc[m, "rel_net_frame_02"]), 3),
                "rel_net_LLE_std": round(float(comp.loc[m, "rel_net_LLE_std"]), 2),
            }
            for m in PCB_AND_APOLAR_IDS
        ],
    }

    # (C) Step 2.1 cap-clash 9/50 molecules fate on ACE/NME relaxed receptors
    cap_fate = []
    for m in STEP21_CAP_CLASH_IDS:
        bf_leg = leg_top50_df.loc[m, "dsdpflex_best_frame"] if m in leg_top50_df.index else comp.loc[m, "leg_flx_best_f234_frame"]
        cap_fate.append({
            "mol_id": m,
            "leg_best_frame": bf_leg,
            "leg_flx_best": round(float(leg_ref300.loc[m, "dsdpflex_best"]), 3),
            "leg_rig_f234": round(float(comp.loc[m, "leg_rig_best_f234"]), 3),
            "rel_rig_phys": round(float(comp.loc[m, "rel_rig_best_phys"]), 3),
            "rel_flx_phys": round(float(comp.loc[m, "rel_flx_best_phys"]), 3),
            "rel_net_phys": round(float(comp.loc[m, "rel_net_best_phys"]), 3),
            "rel_flx_best_frame": comp.loc[m, "rel_flx_best_phys_frame"],
            "delta_rel_flx_vs_leg": round(float(comp.loc[m, "rel_flx_best_phys"] - leg_ref300.loc[m, "dsdpflex_best"]), 3),
            "same_frame_pose_rmsd_A": comp.loc[m, "same_frame_pose_rmsd_leg_vs_rel_A"],
            "mmff_strain_leg": comp.loc[m, "mmff_strain_leg_kcal"],
            "ph74_alerts": comp.loc[m, "ph74_alerts"],
        })

    # (D) Physical bias correlations on primary 300 (non-macrocycle)
    prim300 = comp.loc[b1_prim_ids]
    prim_nm = prim300[~prim300["is_macrocycle"].astype(bool)]
    bias_corr = {}
    for col in ["leg_flx_best_f234", "rel_rig_best_phys", "rel_flx_best_phys", "rel_net_best_phys"]:
        bias_corr[col] = {
            feat: round(float(stats.spearmanr(prim_nm[col], prim_nm[feat])[0]), 4)
            for feat in ["HeavyAtoms", "MW", "cLogP", "TPSA", "HBD", "HBA", "RotB", "QED"]
        }

    # (E) Recalibrated single-frame miss rate: 6CM9_ref_relaxed vs physical 4-frame ensemble (6CM9_ref + F02-F04)
    # Using BOTH rigid DSDP and strain-penalized DSDPFlex!
    def calc_recall(single_s: pd.Series, ens_s: pd.Series, k: int):
        top_ens = set(ens_s.nsmallest(k).index)
        top_single = set(single_s.nsmallest(k).index)
        hit = len(top_ens & top_single)
        return {
            "k": k, "overlap": hit, "recall_pct": round(100.0 * hit / k, 1),
            "miss_pct": round(100.0 * (k - hit) / k, 1),
            "single_topK_mean": round(float(single_s.nsmallest(k).mean()), 3),
            "ens_topK_mean": round(float(ens_s.nsmallest(k).mean()), 3),
        }

    recalibrated_ensemble = {
        "rigid_6CM9_vs_phys4_top50": calc_recall(prim300["rel_rig_6CM9_ref"], prim300["rel_rig_best_phys"], 50),
        "rigid_6CM9_vs_phys4_top100": calc_recall(prim300["rel_rig_6CM9_ref"], prim300["rel_rig_best_phys"], 100),
        "flex_rep_6CM9_vs_phys4_top50": calc_recall(prim300["rel_flx_6CM9_ref"], prim300["rel_flx_best_phys"], 50),
        "flex_net_6CM9_vs_phys4_top50": calc_recall(prim300["rel_net_6CM9_ref"], prim300["rel_net_best_phys"], 50),
        "best_frame_counts_rel_rig_300": prim300["rel_rig_best_phys_frame"].value_counts().to_dict(),
        "best_frame_counts_rel_flx_300": prim300["rel_flx_best_phys_frame"].value_counts().to_dict(),
        "best_frame_counts_rel_net_300": prim300["rel_net_best_phys_frame"].value_counts().to_dict(),
        "median_scores_300": {
            "rel_rig_6CM9_ref": round(float(prim300["rel_rig_6CM9_ref"].median()), 3),
            "rel_rig_F02": round(float(prim300["rel_rig_frame_02"].median()), 3),
            "rel_rig_F03": round(float(prim300["rel_rig_frame_03"].median()), 3),
            "rel_rig_F04": round(float(prim300["rel_rig_frame_04"].median()), 3),
            "rel_flx_6CM9_ref": round(float(prim300["rel_flx_6CM9_ref"].median()), 3),
            "rel_flx_F02": round(float(prim300["rel_flx_frame_02"].median()), 3),
            "rel_flx_F03": round(float(prim300["rel_flx_frame_03"].median()), 3),
            "rel_flx_F04": round(float(prim300["rel_flx_frame_04"].median()), 3),
            "rel_net_6CM9_ref": round(float(prim300["rel_net_6CM9_ref"].median()), 3),
            "rel_net_F02": round(float(prim300["rel_net_frame_02"].median()), 3),
            "rel_net_F03": round(float(prim300["rel_net_frame_03"].median()), 3),
            "rel_net_F04": round(float(prim300["rel_net_frame_04"].median()), 3),
        },
    }

    # (F) ROC-AUC circularity audit & non-circular metrics
    top50_unidock_nm = prim_nm.sort_values("unidock_best").head(50).index.tolist()
    neg18 = comp.loc[b1_neg_ids]
    rho_leg_vs_rel_rig = float(stats.spearmanr(prim300["leg_rig_best_f234"], prim300["rel_rig_best_phys"])[0])
    rho_leg_vs_rel_flx = float(stats.spearmanr(prim300["leg_flx_best_f234"], prim300["rel_flx_best_phys"])[0])
    rho_leg_vs_rel_net = float(stats.spearmanr(prim300["leg_flx_best_f234"], prim300["rel_net_best_phys"])[0])

    roc_audit = {
        "selection_gap_unidock": {
            "pos50_unidock_min_max": [round(float(comp.loc[top50_unidock_nm, "unidock_best"].min()), 3), round(float(comp.loc[top50_unidock_nm, "unidock_best"].max()), 3)],
            "neg18_unidock_min_max": [round(float(neg18["unidock_best"].min()), 3), round(float(neg18["unidock_best"].max()), 3)],
            "gap_kcal_mol": round(float(neg18["unidock_best"].min() - comp.loc[top50_unidock_nm, "unidock_best"].max()), 3),
        },
        "circular_auc_legacy_f34_rig": round(compute_roc_auc(comp.loc[top50_unidock_nm, ["leg_rig_frame_03", "leg_rig_frame_04"]].min(axis=1), neg18[["leg_rig_frame_03", "leg_rig_frame_04"]].min(axis=1)), 4),
        "circular_auc_relaxed_phys_rig": round(compute_roc_auc(comp.loc[top50_unidock_nm, "rel_rig_best_phys"], neg18["rel_rig_best_phys"]), 4),
        "circular_auc_relaxed_phys_flx": round(compute_roc_auc(comp.loc[top50_unidock_nm, "rel_flx_best_phys"], neg18["rel_flx_best_phys"]), 4),
        "circular_auc_relaxed_phys_net": round(compute_roc_auc(comp.loc[top50_unidock_nm, "rel_net_best_phys"], neg18["rel_net_best_phys"]), 4),
        "noncircular_neg18_drift_monitor": {
            "legacy_f02_delta_med": round(float((neg18["leg_flx_frame_02"] - neg18["leg_rig_frame_02"]).median()), 3),
            "legacy_f03_delta_med": round(float((neg18["leg_flx_frame_03"] - neg18["leg_rig_frame_03"]).median()), 3),
            "relaxed_6cm9_delta_med": round(float((neg18["rel_flx_6CM9_ref"] - neg18["rel_rig_6CM9_ref"]).median()), 3),
            "relaxed_f02_delta_med": round(float((neg18["rel_flx_frame_02"] - neg18["rel_rig_frame_02"]).median()), 3),
            "relaxed_f03_delta_med": round(float((neg18["rel_flx_frame_03"] - neg18["rel_rig_frame_03"]).median()), 3),
            "relaxed_f04_delta_med": round(float((neg18["rel_flx_frame_04"] - neg18["rel_rig_frame_04"]).median()), 3),
            "relaxed_phys_flx_cross_m9p5_cnt": int((neg18["rel_flx_best_phys"] <= -9.5).sum()),
            "relaxed_phys_net_cross_m9p5_cnt": int((neg18["rel_net_best_phys"] <= -9.5).sum()),
        },
        "noncircular_rank_stability_leg_vs_rel": {
            "spearman_rig": round(rho_leg_vs_rel_rig, 4),
            "spearman_flx": round(rho_leg_vs_rel_flx, 4),
            "spearman_leg_flx_vs_rel_net": round(rho_leg_vs_rel_net, 4),
            "top50_overlap_leg_flx_vs_rel_flx": len(set(leg_top50_ids) & set(rel_flx_top50_ids)),
            "top50_overlap_leg_flx_vs_rel_net": len(set(leg_top50_ids) & set(rel_net_top50_ids)),
            "top50_overlap_rel_rig_vs_rel_net": len(set(rel_rig_top50_ids) & set(rel_net_top50_ids)),
        },
    }

    # (G) H-bond bug audit summary
    hb_leg = df_hb_b1[df_hb_b1["set"] == "legacy_top50"]
    hb_rel = df_hb_b1[df_hb_b1["set"] == "relaxed_net_top50"]
    hbond_audit = {
        "legacy_top50": {
            "n_mols": int(len(hb_leg)),
            "buggy_total_res_hits": int(hb_leg["n_buggy_hb_res"].sum()),
            "strict_total_res_hits": int(hb_leg["n_strict_hb_res"].sum()),
            "false_positive_res_hits": int(hb_leg["n_false_hb_res"].sum()),
            "false_positive_res_rate_pct": round(100.0 * hb_leg["n_false_hb_res"].sum() / max(int(hb_leg["n_buggy_hb_res"].sum()), 1), 1),
            "buggy_mean_hb_res": round(float(hb_leg["n_buggy_hb_res"].mean()), 2),
            "strict_mean_hb_res": round(float(hb_leg["n_strict_hb_res"].mean()), 2),
            "buggy_total_pairs": int(hb_leg["buggy_hb_pairs"].sum()),
            "strict_total_pairs": int(hb_leg["strict_hb_pairs"].sum()),
            "false_positive_pairs": int(hb_leg["false_hb_pairs"].sum()),
            "false_positive_pair_rate_pct": round(100.0 * hb_leg["false_hb_pairs"].sum() / max(int(hb_leg["buggy_hb_pairs"].sum()), 1), 1),
            "false_pair_reasons": dict(leg_false_reasons),
            "mols_with_zero_strict_hb": int((hb_leg["n_strict_hb_res"] == 0).sum()),
            "mols_with_zero_buggy_hb": int((hb_leg["n_buggy_hb_res"] == 0).sum()),
            "top10_buggy_hb_res": leg_buggy_res_cnt.most_common(10),
            "top10_strict_hb_res": leg_strict_res_cnt.most_common(10),
        },
        "relaxed_net_top50": {
            "n_mols": int(len(hb_rel)),
            "strict_mean_hb_res": round(float(hb_rel["n_strict_hb_res"].mean()), 2),
            "mols_with_zero_strict_hb": int((hb_rel["n_strict_hb_res"] == 0).sum()),
            "ternary_KPR_bridge_cnt": int(hb_rel["ternary_KPR"].sum()),
            "severe_clash_lt2A_cnt": int((hb_rel["min_heavy_dist_A"] < 2.0).sum()),
            "top10_strict_hb_res": rel_strict_res_cnt.most_common(10),
        },
    }

    # (H) Box 2 specificity & relaxed ACE/NME + F09_preNVT summary
    box2_audit = {"probes_legacy_vs_relaxed": {}, "subset_summary": {}}
    for p in PROBES:
        pr = {}
        for tag, sub in [
            ("leg_w113", df_b2_leg_w113[df_b2_leg_w113["mol_id"] == p]),
            ("leg_flex4", df_b2_leg_flx4[df_b2_leg_flx4["mol_id"] == p]),
            ("rel_w113", df_b2_rel_w113[df_b2_rel_w113["mol_id"] == p]),
        ]:
            pr[tag] = {
                row["frame"]: {
                    "rig": row["rigid_score"],
                    "flx": row["reported_score"],
                    "pure": row["pure_lig_norm"],
                    "dE_prot": row["dE_prot_flex"],
                    "net": row["net_score_penalized"],
                    "w113_rmsd": row.get("w113_rmsd_A", None),
                    "w113_chi1": row.get("w113_chi1", None),
                    "rot_out": int(row["n_rotamer_outlier"]),
                    "clash_int": int(row["flex_vs_rigid_clash_lt2p5"]),
                }
                for _, row in sub.iterrows()
            }
        box2_audit["probes_legacy_vs_relaxed"][p] = pr

    # Per-frame medians and probe ranks in relaxed Box 2 (out of 129)
    for fid in ["6CM9_ref", "frame_02", "frame_03", "frame_04", "frame_09", "frame_09_preNVT"]:
        sub = df_b2_rel_w113[df_b2_rel_w113["frame"] == fid].set_index("mol_id")
        nonp = sub[~sub.index.str.startswith("PROBE_")]
        # MW-matched rank of DLC27 (MW 342) and D1 (MW 314) among non-probe with MW in [250, 420]
        mw_sub = b2_man.loc[nonp.index]
        mw_ids = mw_sub[(mw_sub["MW"] >= 250) & (mw_sub["MW"] <= 420)].index.tolist()
        box2_audit["subset_summary"][f"rel_{fid}"] = {
            "nonprobe_rig_med": round(float(nonp["rigid_score"].median()), 3),
            "nonprobe_w113_med": round(float(nonp["reported_score"].median()), 3),
            "nonprobe_w113_dE_prot_med": round(float(nonp["dE_prot_flex"].median()), 3),
            "nonprobe_w113_net_med": round(float(nonp["net_score_penalized"].median()), 3),
            "nonprobe_rig_clash_gt0_pct": round(100.0 * (nonp["rigid_score"] > 0.0).mean(), 2),
            "nonprobe_w113_clash_gt0_pct": round(100.0 * (nonp["reported_score"] > 0.0).mean(), 2),
            "w113_rot_outlier_pct": round(100.0 * (nonp["n_rotamer_outlier"] > 0).mean(), 1),
            "pos_minus_b9_rig": round(float(0.5 * (sub.loc["PROBE_DLC27_CID1363752", "rigid_score"] + sub.loc["PROBE_D1_CID308963", "rigid_score"]) - sub.loc["PROBE_B9_CID4553981", "rigid_score"]), 3),
            "pos_minus_b9_w113": round(float(0.5 * (sub.loc["PROBE_DLC27_CID1363752", "reported_score"] + sub.loc["PROBE_D1_CID308963", "reported_score"]) - sub.loc["PROBE_B9_CID4553981", "reported_score"]), 3),
            "pos_minus_b9_net": round(float(0.5 * (sub.loc["PROBE_DLC27_CID1363752", "net_score_penalized"] + sub.loc["PROBE_D1_CID308963", "net_score_penalized"]) - sub.loc["PROBE_B9_CID4553981", "net_score_penalized"]), 3),
            "n_mw_matched_pool": len(mw_ids),
            "dlc27_w113_mw_pct": round(100.0 * (nonp.loc[mw_ids, "reported_score"] < sub.loc["PROBE_DLC27_CID1363752", "reported_score"]).mean(), 1) if mw_ids else None,
            "d1_w113_mw_pct": round(100.0 * (nonp.loc[mw_ids, "reported_score"] < sub.loc["PROBE_D1_CID308963", "reported_score"]).mean(), 1) if mw_ids else None,
        }

    # (I) Top-15 physically validated leads on relaxed ACE/NME receptors (ranked by net_score_penalized)
    prim_drug_full = comp[(~comp["is_neg_ctrl"]) & (~comp["is_macrocycle"].astype(bool)) & (~comp["pains_flag"].astype(bool))]
    phys_top15 = prim_drug_full.sort_values("rel_net_best_phys").head(15)
    top15_clean = []
    for m, row in phys_top15.iterrows():
        top15_clean.append({
            "mol_id": m,
            "source": row["source"],
            "MW": round(float(row["MW"]), 1),
            "HA": int(row["HeavyAtoms"]),
            "cLogP": round(float(row["cLogP"]), 2),
            "TPSA": round(float(row["TPSA"]), 1),
            "QED": round(float(row["QED"]), 3),
            "rel_rig_best": round(float(row["rel_rig_best_phys"]), 3),
            "rel_flx_best": round(float(row["rel_flx_best_phys"]), 3),
            "rel_net_best": round(float(row["rel_net_best_phys"]), 3),
            "best_frame": row["rel_net_best_phys_frame"],
            "rel_net_LE": round(float(row["rel_net_LE"]), 3),
            "rel_net_LLE_std": round(float(row["rel_net_LLE_std"]), 2),
            "leg_flx_best": round(float(leg_ref300.loc[m, "dsdpflex_best"]), 3) if m in leg_ref300.index else None,
            "mmff_strain_rel": row["mmff_strain_rel_kcal"] if pd.notna(row["mmff_strain_rel_kcal"]) else None,
            "ph74_alerts": row["ph74_alerts"] if pd.notna(row["ph74_alerts"]) else "none",
        })

    # (J) --no_norm ablation summary (if present)
    nonorm_summary = {}
    nn_csv = out_dir / "nonorm_ablation" / "nonorm_ablation_scores.csv"
    if nn_csv.exists():
        nn_df = pd.read_csv(nn_csv)
        for (rset, fid, grp), g in nn_df.groupby(["receptor_set", "frame", "group"]):
            col_def = f"{'leg' if rset == 'legacy' else 'rel'}_flx_{fid}"
            col_rig = f"{'leg' if rset == 'legacy' else 'rel'}_rig_{fid}"
            mids = g["mol_id"].tolist()
            def_s = comp.loc[mids, col_def].values
            rig_s = comp.loc[mids, col_rig].values
            nn_s = g["nonorm_score"].values
            nonorm_summary[f"{rset}_{fid}_{grp}"] = {
                "n": len(mids),
                "rigid_med": round(float(np.median(rig_s)), 3),
                "flex_default_med": round(float(np.median(def_s)), 3),
                "flex_nonorm_med": round(float(np.median(nn_s)), 3),
                "delta_def_vs_rig_med": round(float(np.median(def_s - rig_s)), 3),
                "delta_nonorm_vs_rig_med": round(float(np.median(nn_s - rig_s)), 3),
                "inflation_def_vs_nonorm_med": round(float(np.median(nn_s - def_s)), 3),
            }

    # Protonation & MMFF strain summary across legacy Top-50
    t50_sub = comp.loc[leg_top50_ids]
    strain_vals = t50_sub["mmff_strain_leg_kcal"].dropna()
    ph74_cnts = Counter()
    for s in t50_sub["ph74_alerts"].dropna():
        if s != "none":
            for part in s.split(";"):
                ph74_cnts[part] += 1

    # Debug probe concise summary
    dbg_concise = {}
    for k, v in debug_probe.items():
        dbg_concise[k] = {
            "flex_ratio": v["dock_default"].get("flex_ratio_line", [""])[0],
            "dock_def_score": v["dock_default"]["scores"][0] if v["dock_default"]["scores"] else None,
            "dock_def_lp": v["dock_default"].get("ligand_protein", [None])[0],
            "dock_def_il": v["dock_default"].get("intra_ligand", [None])[0],
            "dock_def_ip": v["dock_default"].get("intra_protein", [None])[0],
            "dock_nonorm_score": v["dock_nonorm"]["scores"][0] if v["dock_nonorm"]["scores"] else None,
            "dock_nonorm_lp": v["dock_nonorm"].get("ligand_protein", [None])[0],
            "dock_nonorm_ip": v["dock_nonorm"].get("intra_protein", [None])[0],
            "dock_ligonly_score": v["dock_ligonly"]["scores"][0] if v["dock_ligonly"]["scores"] else None,
        }

    master_summary = {
        "dsdpflex_debug_formula_verification": dbg_concise,
        "nonorm_ablation_30mols": nonorm_summary,
        "energy_decomposition_and_strain": strain_stats,
        "pcb_and_f02_surge_audit": pcb_audit,
        "step21_cap_clash_fate_on_relaxed_acemne": cap_fate,
        "scoring_bias_spearman_correlations": bias_corr,
        "legacy_top50_mmff_strain_and_ph74": {
            "n_evaluated_strain": int(len(strain_vals)),
            "strain_median_kcal": round(float(strain_vals.median()), 2) if len(strain_vals) else None,
            "strain_p90_kcal": round(float(strain_vals.quantile(0.9)), 2) if len(strain_vals) else None,
            "strain_max_kcal": round(float(strain_vals.max()), 2) if len(strain_vals) else None,
            "strain_gt10_cnt": int((strain_vals > 10.0).sum()),
            "ph74_alert_any_cnt": int(t50_sub["has_ph74_alert"].sum()),
            "ph74_alert_breakdown": dict(ph74_cnts),
        },
        "recalibrated_ensemble_vs_native_6cm9_relaxed": recalibrated_ensemble,
        "roc_auc_circularity_and_noncircular_metrics": roc_audit,
        "hbond_bug_audit": hbond_audit,
        "box2_specificity_and_relaxed_audit": box2_audit,
        "relaxed_net_top15_clean_leads": top15_clean,
    }

    (out_dir / "step2_2_audit_summary.json").write_text(json.dumps(master_summary, indent=2))
    print(f"\nSaved {out_dir / 'step2_2_audit_summary.json'}")
    print("\n=== KEY HEADLINE METRICS ===")
    print("F02 Legacy vs Relaxed (300 prim):", json.dumps({
        "leg_F02": strain_stats["box1_legacy"]["frame_02"],
        "rel_F02": strain_stats["box1_relaxed"]["frame_02"],
    }, indent=2))
    print("H-bond bug audit (Legacy Top-50):", json.dumps(hbond_audit["legacy_top50"], indent=2))
    print("Recalibrated 6CM9_ref_relaxed vs phys4:", json.dumps(recalibrated_ensemble, indent=2))


if __name__ == "__main__":
    main()
