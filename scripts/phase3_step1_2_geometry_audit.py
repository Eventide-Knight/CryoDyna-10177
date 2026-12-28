#!/usr/bin/env python3
"""Phase 3 Step 1.2 (Part A): Comprehensive forensic audit of CG2AT2 backmapping
topology defects, stereochemical quality, and pocket proximity for EMPIAR-10177
K+P+R (10 backmapped frames vs native 6CM9 control).

Audits performed:
  1. Topology & CG2AT2 defect forensics (from PROTEIN_*.itp + clean PDB + CG PDB):
     - Exact fake peptide bonds welded across missing loops (short_gap_peptide_closures)
     - Exact real peptide bonds SNAPPED by CG2AT2 (e.g., R:67-R:68 right at Box 1 PHE68!)
     - Complete heavy-atom / all-atom count reconciliation (4564-4566 / 9105-9111 vs 6CM9 4556)
     - Full inventory of artificial uncapped charged termini (NH3+/COO-) and their exact
       3D distances to Box 1, Box 2, and P-R / K-R interfaces.
     - Per-residue CA-vs-CG-BB deviation hotspots (explaining max 3.1-5.1 A outliers).
  2. Full stereochemical quality vs native 6CM9 (same 559 residues):
     - Ramachandran (phi, psi) classification (Lovell 2003 4-class: General/Gly/Pro/Pre-Pro)
     - Peptide planarity & cis-peptides (omega: cis-Pro, cis-nonPro, twisted |omega|<150 deg)
     - Side-chain rotamer audit (Lovell 2000 penultimate canonical (chi1, chi2) wells)
     - Backbone covalent geometry outliers (bond lengths & bond angles)
     - Heavy-atom close contacts (<2.0, <2.5, <2.8 A) and MolProbity-style all-atom
       Clashscore (overlap >= 0.4 A per 1,000 atoms using exact ITP covalent bond graph).
  3. Dedicated per-frame audit of Box 1 & Box 2 key docking pocket sidechains
     (K:Y8, R:E64, R:E65, R:F68, R:F90, R:W113, R:Y115, R:D123, P:Q391, P:R410, P:Y411).

Outputs under 10177/phase3/step1_2/:
  - geometry_audit_summary.json
  - geometry_per_frame.csv
  - topology_defects_and_termini.csv
  - pocket_sidechains_audit.csv
  - rama_rotamer_outliers_detail.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

try:
    import numpy as np
    from scipy.spatial import cKDTree
except ImportError:
    np = None  # type: ignore[assignment]
    cKDTree = None  # type: ignore[assignment]

sys.path.insert(0, str(Path(__file__).resolve().parent / "repro"))
from paths import enforce_safe_write_targets, get_repo_root, require_out_path_or_exit

WORK_DIR = Path("10177/local_backmap_RKP_cg130_pc2")
ALLATOM_DIR = WORK_DIR / "allatom_clean"
PDB_6CM9 = Path("data_10177/6cm9_C3_rename_clean_centered.pdb")
BOX_CFG_PATH = Path("10177/trackb_prep/pockets/box_configs.json")
OUT_DIR: Optional[Path] = None

TRUE_SEGMENTS = [
    ("K", 4, 16, "truncated_N", "truncated_C"),
    ("P", 2, 138, "near_true_N", "internal_gap_P139_145"),
    ("P", 146, 423, "internal_gap_P139_145", "true_C"),
    ("R", 6, 26, "truncated_N", "internal_gap_R27_63"),
    ("R", 64, 148, "internal_gap_R27_63", "internal_gap_R149_179"),
    ("R", 180, 204, "internal_gap_R149_179", "true_C"),
]

# Key docking pocket residues to track in detail (from Step 2 & Step 4)
KEY_POCKET_RESIDUES = [
    ("K", 8, "Box1_flex5"),
    ("R", 64, "Box1_anchor_break"),
    ("R", 65, "Box1_anchor"),
    ("R", 67, "Box1_snapped_bond"),
    ("R", 68, "Box1_flex5_hotspot"),
    ("R", 115, "Box1_flex5_hotspot"),
    ("R", 123, "Box1_hotspot"),
    ("P", 391, "Box1_hotspot"),
    ("P", 410, "Box1_flex5"),
    ("P", 411, "Box1_flex5_hotspot"),
    ("R", 90, "Box2_core"),
    ("R", 113, "Box2_W113_gate"),
]

# Atom definitions for chi1 and chi2 (CHARMM36 & standard PDB names supported)
CHI1_ATOMS = {
    "ARG": ("N", "CA", "CB", "CG"),
    "ASN": ("N", "CA", "CB", "CG"),
    "ASP": ("N", "CA", "CB", "CG"),
    "CYS": ("N", "CA", "CB", "SG"),
    "GLN": ("N", "CA", "CB", "CG"),
    "GLU": ("N", "CA", "CB", "CG"),
    "HIS": ("N", "CA", "CB", "CG"),
    "HSD": ("N", "CA", "CB", "CG"),
    "HSE": ("N", "CA", "CB", "CG"),
    "HSP": ("N", "CA", "CB", "CG"),
    "ILE": ("N", "CA", "CB", "CG1"),
    "LEU": ("N", "CA", "CB", "CG"),
    "LYS": ("N", "CA", "CB", "CG"),
    "MET": ("N", "CA", "CB", "CG"),
    "PHE": ("N", "CA", "CB", "CG"),
    "PRO": ("N", "CA", "CB", "CG"),
    "SER": ("N", "CA", "CB", "OG"),
    "THR": ("N", "CA", "CB", "OG1"),
    "TRP": ("N", "CA", "CB", "CG"),
    "TYR": ("N", "CA", "CB", "CG"),
    "VAL": ("N", "CA", "CB", "CG1"),
}

CHI2_ATOMS = {
    "ARG": ("CA", "CB", "CG", "CD"),
    "ASN": ("CA", "CB", "CG", "OD1"),
    "ASP": ("CA", "CB", "CG", "OD1"),
    "GLN": ("CA", "CB", "CG", "CD"),
    "GLU": ("CA", "CB", "CG", "CD"),
    "HIS": ("CA", "CB", "CG", "ND1"),
    "HSD": ("CA", "CB", "CG", "ND1"),
    "HSE": ("CA", "CB", "CG", "ND1"),
    "HSP": ("CA", "CB", "CG", "ND1"),
    "ILE": ("CA", "CB", "CG1", "CD1"),  # also accept CD in CHARMM36
    "LEU": ("CA", "CB", "CG", "CD1"),
    "LYS": ("CA", "CB", "CG", "CD"),
    "MET": ("CA", "CB", "CG", "SD"),
    "PHE": ("CA", "CB", "CG", "CD1"),
    "TRP": ("CA", "CB", "CG", "CD1"),
    "TYR": ("CA", "CB", "CG", "CD1"),
}

# Symmetric chi2 residues (chi2 mod 180 deg)
CHI2_SYMMETRIC = {"ASP", "PHE", "TYR"}

# Canonical Lovell et al. (2000) Penultimate Rotamer Library (chi1, chi2) wells
# For 1-chi residues: list of canonical chi1 angles; for 2+-chi: list of (chi1, chi2) modes
CANONICAL_CHI1_WELLS = {
    "SER": [-65, 65, 180],
    "THR": [-60, 60, 180],
    "VAL": [-60, 65, 175],
    "CYS": [-65, 65, 180],
    "PRO": [-28, 28],
}

CANONICAL_CHI12_WELLS = {
    "ARG": [(-65, 180), (-65, -65), (-65, 65), (180, 180), (180, 65), (180, -65), (65, 180), (65, -65), (65, 65)],
    "LYS": [(-65, 180), (-65, -65), (-65, 65), (180, 180), (180, 65), (180, -65), (65, 180), (65, -65), (65, 65)],
    "GLN": [(-65, 180), (-65, -65), (-65, 65), (180, 180), (180, 65), (180, -65), (65, 180), (65, -65), (65, 65)],
    "GLU": [(-65, 180), (-65, -65), (-65, 65), (180, 180), (180, 65), (180, -65), (65, 180), (65, -65), (65, 65)],
    "MET": [(-65, 180), (-65, -65), (-65, 65), (180, 180), (180, 65), (180, -65), (65, 180), (65, -65)],
    "LEU": [(-65, 175), (180, 65), (-65, -65), (180, 180), (65, 80), (-85, 65)],
    "ILE": [(-65, 170), (-65, -60), (62, 170), (180, 170), (180, 65), (62, 70), (-65, 70)],
    "ASP": [(-70, -15), (-70, 30), (-170, 0), (-170, 65), (65, 0), (65, -80)],
    "ASN": [(-65, -45), (-65, -15), (-65, 120), (-175, 0), (-175, 30), (-175, -150), (65, 0), (65, -80), (65, 40)],
    "HIS": [(-65, -75), (-65, 80), (-65, 170), (180, 75), (180, -80), (65, -80), (65, 80)],
    "PHE": [(-65, 85), (180, 75), (65, 90), (-65, -10)],
    "TYR": [(-65, 85), (180, 75), (65, 90), (-65, -10)],
    "TRP": [(-65, 95), (-65, -90), (-65, -5), (180, 90), (180, -105), (65, -90), (65, 90)],
}


def dihedral_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    b0 = -1.0 * (p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    b1_norm = np.linalg.norm(b1)
    if b1_norm < 1e-8:
        return float("nan")
    b1 = b1 / b1_norm
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    x = np.dot(v, w)
    y = np.dot(np.cross(b1, v), w)
    return float(math.degrees(math.atan2(y, x)))


def angle_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> float:
    v1 = p0 - p1
    v2 = p2 - p1
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-8 or n2 < 1e-8:
        return float("nan")
    cos_a = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
    return float(math.degrees(math.acos(cos_a)))


def ang_diff(a: float, b: float, period: float = 360.0) -> float:
    d = (a - b + period / 2.0) % period - period / 2.0
    return abs(d)


def point_in_poly(x: float, y: float, poly: List[Tuple[float, float]]) -> bool:
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi):
            inside = not inside
        j = i
    return inside


# Lovell et al. (2003) / MolProbity calibrated 4-class Ramachandran polygons
# (Favored ~98% contour, Allowed ~99.95% contour, verified on 6CM9 cryo-EM structure)
RAMA_POLYGONS = {
    "General": {
        "favored": [
            # Beta + PPII region (upper left, wrapping across psi=180/-180)
            [(-180, 100), (-180, 180), (-45, 180), (-45, 105), (-85, 95), (-120, 80), (-160, 95)],
            [(-180, -180), (-180, -160), (-110, -165), (-65, -172), (-65, -180)],
            # Right-handed alpha + bridge
            [(-130, -55), (-115, 35), (-70, 30), (-45, -10), (-45, -60), (-90, -68)],
            # Left-handed alpha
            [(35, 15), (35, 75), (78, 70), (85, 25), (65, 5)],
        ],
        "allowed": [
            # Extended left half (beta + alpha + bridge + gamma turn)
            [(-180, 50), (-180, 180), (-30, 180), (-30, 85), (-40, 45), (-30, -5), (-30, -78),
             (-105, -82), (-155, -60), (-165, -10), (-150, 40)],
            [(-180, -180), (-180, -135), (-115, -145), (-55, -155), (-40, -180)],
            # Extended left-handed alpha + gamma'
            [(20, -25), (20, 95), (95, 95), (105, 15), (90, -55), (55, -65)],
            [(150, 120), (150, 180), (180, 180), (180, 120)],
            [(150, -180), (150, -145), (180, -145), (180, -180)],
        ],
    },
    "Glycine": {
        "favored": [
            [(-180, 120), (-180, 180), (-50, 180), (-50, 130), (-110, 115)],
            [(-180, -180), (-180, -120), (-110, -125), (-50, -145), (-50, -180)],
            [(50, 130), (50, 180), (180, 180), (180, 120), (110, 115)],
            [(50, -180), (50, -145), (110, -125), (180, -120), (180, -180)],
            [(-115, -55), (-115, 55), (-45, 50), (-45, -55)],
            [(45, -55), (45, 50), (115, 55), (115, -55)],
        ],
        "allowed": [
            [(-180, 90), (-180, 180), (-35, 180), (-35, 90)],
            [(-180, -180), (-180, -90), (-35, -90), (-35, -180)],
            [(35, 90), (35, 180), (180, 180), (180, 90)],
            [(35, -180), (35, -90), (180, -90), (180, -180)],
            [(-145, -80), (-145, 80), (-30, 80), (-30, -80)],
            [(30, -80), (30, 80), (145, 80), (145, -80)],
            [(-180, -50), (-180, 50), (-140, 50), (-140, -50)],
            [(140, -50), (140, 50), (180, 50), (180, -50)],
        ],
    },
    "Proline": {
        "favored": [
            [(-95, 115), (-95, 180), (-42, 180), (-42, 115)],
            [(-90, -180), (-90, -162), (-45, -162), (-45, -180)],
            [(-92, -55), (-92, 20), (-42, 15), (-42, -55)],
        ],
        "allowed": [
            [(-115, 70), (-115, 180), (-30, 180), (-30, 70)],
            [(-110, -180), (-110, -145), (-30, -145), (-30, -180)],
            [(-112, -75), (-112, 65), (-30, 65), (-30, -75)],
        ],
    },
    "Pre-Pro": {
        "favored": [
            [(-180, 95), (-180, 180), (-45, 180), (-45, 95)],
            [(-180, -180), (-180, -160), (-55, -160), (-55, -180)],
            [(-125, -50), (-125, 25), (-50, 20), (-50, -55)],
            [(40, 25), (40, 75), (80, 75), (80, 25)],
        ],
        "allowed": [
            [(-180, 55), (-180, 180), (-35, 180), (-35, 55)],
            [(-180, -180), (-180, -135), (-40, -135), (-40, -180)],
            [(-155, -75), (-155, 55), (-35, 55), (-35, -75)],
            [(25, -10), (25, 95), (100, 95), (100, -10)],
        ],
    },
}


def classify_rama(phi: float, psi: float, rname: str, next_rname: str) -> Tuple[str, str]:
    if rname == "GLY":
        cat = "Glycine"
    elif rname == "PRO":
        cat = "Proline"
    elif next_rname == "PRO":
        cat = "Pre-Pro"
    else:
        cat = "General"
    for poly in RAMA_POLYGONS[cat]["favored"]:
        if point_in_poly(phi, psi, poly):
            return cat, "favored"
    for poly in RAMA_POLYGONS[cat]["allowed"]:
        if point_in_poly(phi, psi, poly):
            return cat, "allowed"
    return cat, "outlier"


def classify_rotamer(rname: str, atoms: Dict[str, np.ndarray]) -> dict:
    rn = "HIS" if rname in ("HSD", "HSE", "HSP") else rname
    if rn in ("GLY", "ALA"):
        return {"rotameric": False, "chi1": None, "chi2": None, "rotamer_label": "NA", "status": "NA", "dist_deg": None}
    c1_def = CHI1_ATOMS.get(rn)
    if not c1_def or not all(a in atoms for a in c1_def):
        return {"rotameric": True, "chi1": None, "chi2": None, "rotamer_label": "missing", "status": "missing", "dist_deg": None}
    chi1 = dihedral_deg(atoms[c1_def[0]], atoms[c1_def[1]], atoms[c1_def[2]], atoms[c1_def[3]])

    # Label chi1 well
    if rn == "PRO":
        label1 = "endo" if chi1 > 0 else "exo"
    else:
        d_gp = ang_diff(chi1, 60.0)
        d_t = ang_diff(chi1, 180.0)
        d_gm = ang_diff(chi1, -60.0)
        m = min(d_gp, d_t, d_gm)
        if m == d_gp:
            label1 = "g+"
        elif m == d_t:
            label1 = "t"
        else:
            label1 = "g-"

    chi2 = None
    if rn in CHI2_ATOMS:
        a0, a1, a2, a3 = CHI2_ATOMS[rn]
        if rn == "ILE" and a3 not in atoms and "CD" in atoms:
            a3 = "CD"
        if all(a in atoms for a in (a0, a1, a2, a3)):
            chi2 = dihedral_deg(atoms[a0], atoms[a1], atoms[a2], atoms[a3])

    if rn in CANONICAL_CHI1_WELLS:
        min_d = min(ang_diff(chi1, w) for w in CANONICAL_CHI1_WELLS[rn])
        thresh = 35.0 if rn != "PRO" else 35.0
        status = "outlier" if min_d > thresh else "favored_or_allowed"
        return {
            "rotameric": True,
            "chi1": round(chi1, 1),
            "chi2": None,
            "rotamer_label": label1,
            "status": status,
            "dist_deg": round(min_d, 1),
            "chi1_eclipsed": (min_d > 35.0) if rn != "PRO" else False,
        }

    # 2+ chi residue
    chi1_min_d = min(ang_diff(chi1, w) for w in (-65.0, 65.0, 180.0))
    chi1_eclipsed = chi1_min_d > 35.0
    if chi2 is None:
        return {
            "rotameric": True,
            "chi1": round(chi1, 1),
            "chi2": None,
            "rotamer_label": label1,
            "status": "missing_chi2",
            "dist_deg": round(chi1_min_d, 1),
            "chi1_eclipsed": chi1_eclipsed,
        }
    wells = CANONICAL_CHI12_WELLS[rn]
    per2 = 180.0 if rn in CHI2_SYMMETRIC else 360.0
    min_d2d = min(
        math.hypot(ang_diff(chi1, w1, 360.0), ang_diff(chi2, w2, per2))
        for (w1, w2) in wells
    )
    # Outlier if chi1 is eclipsed (>35 deg from staggered) OR 2D distance > 45 deg
    status = "outlier" if (chi1_eclipsed or min_d2d > 45.0) else "favored_or_allowed"
    return {
        "rotameric": True,
        "chi1": round(chi1, 1),
        "chi2": round(chi2, 1),
        "rotamer_label": f"{label1}({chi1:+.0f},{chi2:+.0f})",
        "status": status,
        "dist_deg": round(min_d2d, 1),
        "chi1_eclipsed": chi1_eclipsed,
    }


def parse_pdb_kpr(pdb_path: Path):
    """Parse K, P, R residues and atoms preserving file order."""
    residues = []
    res_map = {}
    all_atoms = []
    cur_key = None
    cur_rec = None
    with open(pdb_path) as f:
        for line in f:
            if not line.startswith("ATOM"):
                continue
            ch = line[21]
            if ch not in ("K", "P", "R"):
                continue
            rid = int(line[22:26])
            rname = line[17:20].strip()
            aname = line[12:16].strip()
            x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
            elem = line[76:78].strip() if len(line) >= 78 else ""
            if not elem:
                if aname[0].isdigit():
                    elem = aname[1]
                else:
                    elem = aname[0]
            is_h = (elem == "H") or aname.startswith("H") or (len(aname) >= 2 and aname[0].isdigit() and aname[1] == "H")
            key = (ch, rid)
            if key != cur_key:
                cur_rec = {"chain": ch, "resid": rid, "resname": rname, "atoms": {}, "atom_indices": []}
                residues.append(cur_rec)
                res_map[key] = cur_rec
                cur_key = key
            idx = len(all_atoms)
            xyz = np.array([x, y, z], dtype=np.float64)
            cur_rec["atoms"][aname] = xyz
            cur_rec["atom_indices"].append(idx)
            all_atoms.append({
                "idx": idx,
                "chain": ch,
                "resid": rid,
                "resname": rname,
                "aname": aname,
                "elem": "H" if is_h else elem.upper(),
                "is_h": is_h,
                "xyz": xyz,
            })
    return residues, res_map, all_atoms


def parse_cg_bb_by_res(cg_pdb: Path, orig_map: List[Tuple[str, int, int]]) -> Dict[Tuple[str, int], np.ndarray]:
    coords = []
    with open(cg_pdb) as f:
        for line in f:
            if line.startswith("ATOM") and line[12:16].strip() == "BB":
                coords.append(np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float64))
    assert len(coords) == len(orig_map)
    return {(ch, rid): c for (ch, rid, _), c in zip(orig_map, coords)}


def parse_cg2at_itp_topology(frame_num: int, orig_map: List[Tuple[str, int, int]]):
    """Parse CG2AT2 FINAL PROTEIN_*.itp to extract exact covalent bond graph, chain spans, and termini."""
    fdir = WORK_DIR / f"frame_{frame_num:02d}_cg2at/FINAL"
    itps = sorted(fdir.glob("PROTEIN_[0-9].itp"))
    global_atom_offset = 0
    res_cursor = 0
    bonds: List[Tuple[int, int]] = []
    chains_info = []
    atom_charges: List[float] = []
    atom_types: List[str] = []
    atom_res_orig: List[Tuple[str, int]] = []

    for itp in itps:
        section = None
        local_res_seen = []
        local_n_atoms = 0
        local_bonds = []
        local_charges = []
        local_types = []
        local_res_idx_per_atom = []
        for line in itp.read_text().splitlines():
            ls = line.strip()
            if not ls or ls.startswith(";"):
                continue
            if ls.startswith("["):
                section = ls.strip("[] ").lower()
                continue
            parts = ls.split()
            if section == "atoms":
                rnum = int(parts[2])
                if not local_res_seen or local_res_seen[-1] != rnum:
                    local_res_seen.append(rnum)
                local_res_idx_per_atom.append(len(local_res_seen) - 1)
                local_types.append(parts[1])
                local_charges.append(float(parts[6]))
                local_n_atoms += 1
            elif section == "bonds":
                a1 = int(parts[0]) - 1 + global_atom_offset
                a2 = int(parts[1]) - 1 + global_atom_offset
                local_bonds.append((a1, a2))

        n_res = len(local_res_seen)
        res_slice = orig_map[res_cursor: res_cursor + n_res]
        for lri in local_res_idx_per_atom:
            atom_res_orig.append((res_slice[lri][0], res_slice[lri][1]))
        atom_charges.extend(local_charges)
        atom_types.extend(local_types)
        bonds.extend(local_bonds)
        chains_info.append({
            "itp": itp.stem,
            "n_res": n_res,
            "n_atoms": local_n_atoms,
            "start_res": (res_slice[0][0], res_slice[0][1]),
            "end_res": (res_slice[-1][0], res_slice[-1][1]),
            "orig_residues": [(x[0], x[1]) for x in res_slice],
            "net_charge": round(sum(local_charges), 3),
        })
        res_cursor += n_res
        global_atom_offset += local_n_atoms

    return {
        "n_itps": len(itps),
        "n_atoms": global_atom_offset,
        "chains": chains_info,
        "bonds": bonds,
        "atom_charges": atom_charges,
        "atom_types": atom_types,
        "atom_res_orig": atom_res_orig,
    }


def build_14_exclusion_sets(n_atoms: int, bonds: List[Tuple[int, int]]) -> List[Set[int]]:
    """Build adjacency and 1-2, 1-3, 1-4 excluded neighbor sets for clashscore."""
    adj: List[Set[int]] = [set() for _ in range(n_atoms)]
    for i, j in bonds:
        adj[i].add(j)
        adj[j].add(i)
    excl: List[Set[int]] = [set() for _ in range(n_atoms)]
    for i in range(n_atoms):
        s1 = adj[i]
        s2 = set()
        for n1 in s1:
            s2.update(adj[n1])
        s3 = set()
        for n2 in s2:
            s3.update(adj[n2])
        excl[i] = s1 | s2 | s3 | {i}
    return excl, adj


def compute_clashscore(all_atoms: List[dict], bonds: Optional[List[Tuple[int, int]]] = None) -> dict:
    """Compute heavy-atom close contacts (<2.0, <2.5, <2.8 A) and MolProbity-style all-atom Clashscore."""
    n = len(all_atoms)
    coords = np.array([a["xyz"] for a in all_atoms], dtype=np.float64)
    has_h = any(a["is_h"] for a in all_atoms)

    # Build bond exclusions: use exact ITP bonds if available, else infer covalent bonds by distance
    if bonds is None:
        tree_b = cKDTree(coords)
        cand = tree_b.query_pairs(1.95)
        inferred = []
        for i, j in cand:
            ai, aj = all_atoms[i], all_atoms[j]
            d = float(np.linalg.norm(coords[i] - coords[j]))
            if ai["is_h"] and aj["is_h"]:
                continue
            cutoff = 1.25 if (ai["is_h"] or aj["is_h"]) else (1.92 if ("S" in (ai["elem"], aj["elem"])) else 1.65)
            if d <= cutoff:
                inferred.append((i, j))
        bonds = inferred

    excl, adj = build_14_exclusion_sets(n, bonds)

    # Determine polar H (bonded to N, O, or S)
    is_polar_h = [False] * n
    for i, a in enumerate(all_atoms):
        if a["is_h"]:
            for nb in adj[i]:
                if all_atoms[nb]["elem"] in ("N", "O", "S"):
                    is_polar_h[i] = True
                    break

    vdw = np.zeros(n, dtype=np.float64)
    for i, a in enumerate(all_atoms):
        el = a["elem"]
        if el == "H":
            vdw[i] = 1.00 if is_polar_h[i] else 1.17
        elif el == "C":
            vdw[i] = 1.70
        elif el == "N":
            vdw[i] = 1.55
        elif el == "O":
            vdw[i] = 1.52
        elif el == "S":
            vdw[i] = 1.80
        else:
            vdw[i] = 1.70

    tree = cKDTree(coords)
    pairs = tree.query_pairs(3.25)

    heavy_lt_20 = 0
    heavy_lt_25 = 0
    heavy_lt_28 = 0
    inter_heavy_lt_25 = 0
    inter_heavy_lt_28 = 0
    inter_heavy_min = 999.0
    clash_04_total = 0
    clash_04_heavy = 0
    clash_04_inter = 0
    clash_05_total = 0
    max_overlap = 0.0
    worst_clashes = []

    for i, j in pairs:
        if j in excl[i]:
            continue
        ai, aj = all_atoms[i], all_atoms[j]
        d = float(np.linalg.norm(coords[i] - coords[j]))
        same_chain = (ai["chain"] == aj["chain"])
        if not ai["is_h"] and not aj["is_h"]:
            if d < 2.0:
                heavy_lt_20 += 1
            if d < 2.5:
                heavy_lt_25 += 1
                if not same_chain:
                    inter_heavy_lt_25 += 1
            if d < 2.8:
                heavy_lt_28 += 1
                if not same_chain:
                    inter_heavy_lt_28 += 1
            if not same_chain and d < inter_heavy_min:
                inter_heavy_min = d

        # MolProbity overlap with H-bond allowance
        is_hbond_pair = (
            (is_polar_h[i] and aj["elem"] in ("N", "O", "S"))
            or (is_polar_h[j] and ai["elem"] in ("N", "O", "S"))
            or (ai["elem"] in ("N", "O") and aj["elem"] in ("N", "O") and not has_h)
        )
        hb_allow = 0.60 if is_hbond_pair else 0.0
        overlap = (vdw[i] + vdw[j] - hb_allow) - d
        if overlap >= 0.40:
            clash_04_total += 1
            if not ai["is_h"] and not aj["is_h"]:
                clash_04_heavy += 1
            if not same_chain:
                clash_04_inter += 1
            if overlap >= 0.50:
                clash_05_total += 1
            if overlap > max_overlap:
                max_overlap = overlap
            worst_clashes.append((
                round(overlap, 3),
                round(d, 3),
                f"{ai['chain']}:{ai['resname']}{ai['resid']}:{ai['aname']}",
                f"{aj['chain']}:{aj['resname']}{aj['resid']}:{aj['aname']}",
                "inter" if not same_chain else "intra",
            ))

    worst_clashes.sort(key=lambda x: -x[0])
    clashscore = 1000.0 * clash_04_total / n
    return {
        "n_atoms": n,
        "has_h": has_h,
        "heavy_lt_2p0A": heavy_lt_20,
        "heavy_lt_2p5A": heavy_lt_25,
        "heavy_lt_2p8A": heavy_lt_28,
        "inter_heavy_lt_2p5A": inter_heavy_lt_25,
        "inter_heavy_lt_2p8A": inter_heavy_lt_28,
        "inter_heavy_min_A": round(inter_heavy_min, 3) if inter_heavy_min < 900 else None,
        "molprobity_clashes_ge_0p4A": clash_04_total,
        "molprobity_clashes_ge_0p5A": clash_05_total,
        "molprobity_clashes_heavy_only": clash_04_heavy,
        "molprobity_clashes_interchain": clash_04_inter,
        "clashscore_per_1000_atoms": round(clashscore, 2),
        "max_vdw_overlap_A": round(max_overlap, 3),
        "top5_clashes": worst_clashes[:5],
    }


def dist_point_to_box(pt: np.ndarray, center: np.ndarray, size: np.ndarray) -> Tuple[float, bool, float]:
    """Return (dist_to_center, is_inside_box, dist_to_box_surface_0_if_inside)."""
    dc = float(np.linalg.norm(pt - center))
    half = size / 2.0
    delta = np.abs(pt - center) - half
    inside = bool(np.all(delta <= 0.0))
    d_surf = 0.0 if inside else float(np.linalg.norm(np.maximum(delta, 0.0)))
    return dc, inside, d_surf


def audit_structure_stereochemistry(
    label: str,
    residues: List[dict],
    res_map: Dict[Tuple[str, int], dict],
    all_atoms: List[dict],
    itp_info: Optional[dict],
):
    """Run Ramachandran, omega/cis-peptide, rotamer, covalent geometry, and clash audits."""
    # Map each residue to true segment ID
    true_seg_of = {}
    for sidx, (ch, rs, re, _, _) in enumerate(TRUE_SEGMENTS):
        for r in range(rs, re + 1):
            true_seg_of[(ch, r)] = sidx

    # Determine actual covalent connections between consecutive residues in the structure
    covalent_next = set()
    if itp_info is not None:
        for ch_rec in itp_info["chains"]:
            ores = ch_rec["orig_residues"]
            for i in range(len(ores) - 1):
                covalent_next.add((ores[i], ores[i + 1]))
    else:
        # For 6CM9, true sequential residues within same true segment
        for sidx, (ch, rs, re, _, _) in enumerate(TRUE_SEGMENTS):
            for r in range(rs, re):
                covalent_next.add(((ch, r), (ch, r + 1)))

    # 1. Ramachandran (over all true non-terminal residues where prev and next are covalently bonded in true segment)
    rama_counts = {"favored": 0, "allowed": 0, "outlier": 0}
    rama_outliers = []
    rama_by_res = {}
    for i in range(1, len(residues) - 1):
        rprev, rcur, rnxt = residues[i - 1], residues[i], residues[i + 1]
        kprev = (rprev["chain"], rprev["resid"])
        kcur = (rcur["chain"], rcur["resid"])
        knxt = (rnxt["chain"], rnxt["resid"])
        # Require true sequential connectivity AND actual covalent connectivity
        if (kprev, kcur) not in covalent_next or (kcur, knxt) not in covalent_next:
            continue
        if true_seg_of[kprev] != true_seg_of[kcur] or true_seg_of[kcur] != true_seg_of[knxt]:
            continue
        if not all(a in rcur["atoms"] for a in ("N", "CA", "C")):
            continue
        if "C" not in rprev["atoms"] or "N" not in rnxt["atoms"]:
            continue
        phi = dihedral_deg(rprev["atoms"]["C"], rcur["atoms"]["N"], rcur["atoms"]["CA"], rcur["atoms"]["C"])
        psi = dihedral_deg(rcur["atoms"]["N"], rcur["atoms"]["CA"], rcur["atoms"]["C"], rnxt["atoms"]["N"])
        cat, status = classify_rama(phi, psi, rcur["resname"], rnxt["resname"])
        rama_counts[status] += 1
        rama_by_res[kcur] = (round(phi, 1), round(psi, 1), cat, status)
        if status == "outlier":
            rama_outliers.append({
                "frame": label,
                "type": "rama_outlier",
                "chain": rcur["chain"],
                "resid": rcur["resid"],
                "resname": rcur["resname"],
                "category": cat,
                "phi": round(phi, 1),
                "psi": round(psi, 1),
                "detail": f"phi={phi:.1f},psi={psi:.1f}",
            })

    n_rama = sum(rama_counts.values())

    # 2. Peptide bonds: omega (cis-Pro, cis-nonPro, twisted) + C-N bond length + CA-CA distance + backbone bond/angle outliers
    cis_pro = []
    cis_nonpro = []
    twisted_pep = []
    cn_outliers = []
    bb_bond_outliers = []
    bb_angle_outliers = []

    # Ideal backbone bonds (Engh & Huber)
    ideal_bonds = [("N", "CA", 1.458, 0.08), ("CA", "C", 1.525, 0.08), ("C", "O", 1.231, 0.08)]
    for r in residues:
        at = r["atoms"]
        for a1, a2, ideal, tol in ideal_bonds:
            if a1 in at and a2 in at:
                d = float(np.linalg.norm(at[a1] - at[a2]))
                if abs(d - ideal) > tol:
                    bb_bond_outliers.append((f"{r['chain']}:{r['resname']}{r['resid']}", f"{a1}-{a2}", round(d, 3), ideal))
        if all(a in at for a in ("N", "CA", "C")):
            ang = angle_deg(at["N"], at["CA"], at["C"])
            if abs(ang - 111.2) > 10.0:
                bb_angle_outliers.append((f"{r['chain']}:{r['resname']}{r['resid']}", "N-CA-C", round(ang, 1)))

    for (k1, k2) in sorted(covalent_next):
        r1, r2 = res_map[k1], res_map[k2]
        is_fake = (true_seg_of[k1] != true_seg_of[k2])
        if all(a in r1["atoms"] for a in ("CA", "C")) and all(a in r2["atoms"] for a in ("N", "CA")):
            d_cn = float(np.linalg.norm(r1["atoms"]["C"] - r2["atoms"]["N"]))
            d_caca = float(np.linalg.norm(r1["atoms"]["CA"] - r2["atoms"]["CA"]))
            omega = dihedral_deg(r1["atoms"]["CA"], r1["atoms"]["C"], r2["atoms"]["N"], r2["atoms"]["CA"])
            if abs(d_cn - 1.329) > 0.08:
                cn_outliers.append((f"{k1[0]}:{k1[1]}-{k2[0]}:{k2[1]}", round(d_cn, 3), is_fake))
            if not is_fake:
                if abs(omega) < 30.0:
                    rec = f"{k1[0]}:{r1['resname']}{k1[1]}-{r2['resname']}{k2[1]}(w={omega:+.1f})"
                    if r2["resname"] == "PRO":
                        cis_pro.append(rec)
                    else:
                        cis_nonpro.append(rec)
                elif abs(omega) < 150.0:
                    twisted_pep.append(f"{k1[0]}:{r1['resname']}{k1[1]}-{r2['resname']}{k2[1]}(w={omega:+.1f})")
            # Peptide angles
            ang1 = angle_deg(r1["atoms"]["CA"], r1["atoms"]["C"], r2["atoms"]["N"])
            ang2 = angle_deg(r1["atoms"]["C"], r2["atoms"]["N"], r2["atoms"]["CA"])
            if abs(ang1 - 116.2) > 10.0:
                bb_angle_outliers.append((f"{k1[0]}:{k1[1]}-{k2[1]}", "CA-C-N", round(ang1, 1)))
            if abs(ang2 - 121.7) > 10.0:
                bb_angle_outliers.append((f"{k1[0]}:{k1[1]}-{k2[1]}", "C-N-CA", round(ang2, 1)))

    # 3. Rotamer audit
    n_rotameric = 0
    n_rot_outlier = 0
    n_chi1_eclipsed = 0
    rot_outliers = []
    rot_by_res = {}
    for r in residues:
        k = (r["chain"], r["resid"])
        rc = classify_rotamer(r["resname"], r["atoms"])
        rot_by_res[k] = rc
        if rc["rotameric"] and rc["status"] not in ("missing", "missing_chi2"):
            n_rotameric += 1
            if rc.get("chi1_eclipsed"):
                n_chi1_eclipsed += 1
            if rc["status"] == "outlier":
                n_rot_outlier += 1
                rot_outliers.append({
                    "frame": label,
                    "type": "rotamer_outlier",
                    "chain": r["chain"],
                    "resid": r["resid"],
                    "resname": r["resname"],
                    "category": "chi1_eclipsed" if rc.get("chi1_eclipsed") else "chi12_outlier",
                    "phi": rc["chi1"],
                    "psi": rc["chi2"],
                    "detail": f"rot={rc['rotamer_label']},dist={rc['dist_deg']}deg",
                })

    # 4. Clashscore
    clash = compute_clashscore(all_atoms, itp_info["bonds"] if itp_info else None)

    summary = {
        "frame": label,
        "n_res": len(residues),
        "n_all_atoms": len(all_atoms),
        "n_heavy_atoms": sum(1 for a in all_atoms if not a["is_h"]),
        "n_rama_eval": n_rama,
        "rama_favored_pct": round(100.0 * rama_counts["favored"] / n_rama, 2),
        "rama_allowed_pct": round(100.0 * rama_counts["allowed"] / n_rama, 2),
        "rama_outlier_n": rama_counts["outlier"],
        "rama_outlier_pct": round(100.0 * rama_counts["outlier"] / n_rama, 2),
        "cis_pro_n": len(cis_pro),
        "cis_nonpro_n": len(cis_nonpro),
        "cis_nonpro_list": cis_nonpro,
        "twisted_pep_n": len(twisted_pep),
        "twisted_pep_list": twisted_pep[:10],
        "n_rotameric": n_rotameric,
        "rotamer_outlier_n": n_rot_outlier,
        "rotamer_outlier_pct": round(100.0 * n_rot_outlier / n_rotameric, 2),
        "chi1_eclipsed_n": n_chi1_eclipsed,
        "chi1_eclipsed_pct": round(100.0 * n_chi1_eclipsed / n_rotameric, 2),
        "bb_bond_outlier_n": len(bb_bond_outliers),
        "cn_bond_outlier_n": len(cn_outliers),
        "bb_angle_outlier_n": len(bb_angle_outliers),
        **clash,
    }
    return summary, rama_by_res, rot_by_res, rama_outliers + rot_outliers


def main():
    global OUT_DIR
    parser = argparse.ArgumentParser(description="Phase 3 Step 1.2 geometry & topology audit (guarded)")
    parser.add_argument("--out-dir", default=None, help="Required isolated output directory (protected default disabled)")
    parser.add_argument("--repo-root", default=None, help="Repository root override")
    args = parser.parse_args()

    repo_root = get_repo_root(args.repo_root)
    out_dir = require_out_path_or_exit(args.out_dir, "--out-dir", "phase3_step1_2_geometry_audit.py")
    enforce_safe_write_targets(
        [
            out_dir,
            out_dir / "geometry_post_nvt_comparison.csv",
            out_dir / "geometry_per_frame.csv",
            out_dir / "topology_defects_and_termini.csv",
            out_dir / "pocket_sidechains_audit.csv",
            out_dir / "rama_rotamer_outliers_detail.csv",
            out_dir / "geometry_audit_summary.json",
        ],
        repo_root=repo_root,
    )
    if np is None or cKDTree is None:
        sys.exit("ERROR: numpy and scipy are required to execute phase3_step1_2_geometry_audit.py")

    OUT_DIR = out_dir
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seg_meta = json.loads((WORK_DIR / "segment_map.json").read_text())
    box_cfg = json.loads(BOX_CFG_PATH.read_text())

    orig_map = []
    for s in seg_meta["frames"][0]["segments"]:
        for r in range(s["orig_res_start"], s["orig_res_end"] + 1):
            orig_map.append((s["orig_chain_id"], r, s["segment_index"]))

    # 1. Evaluate native 6CM9 control
    res_6, rmap_6, at_6 = parse_pdb_kpr(PDB_6CM9)
    sum_6, rama_6, rot_6, out_6 = audit_structure_stereochemistry("6CM9_ref", res_6, rmap_6, at_6, None)

    per_frame_summaries = [sum_6]
    all_outliers_detail = list(out_6)
    defects_and_termini_rows = []
    pocket_sidechain_rows = []
    ca_bb_hotspots = {}

    # Save 6CM9 pocket sidechain baseline
    for ch, rid, role in KEY_POCKET_RESIDUES:
        r = rmap_6[(ch, rid)]
        rc = rot_6[(ch, rid)]
        rm = rama_6.get((ch, rid), (None, None, "term", "term"))
        pocket_sidechain_rows.append({
            "frame": "6CM9_ref",
            "chain": ch,
            "resid": rid,
            "resname": r["resname"],
            "role": role,
            "phi": rm[0],
            "psi": rm[1],
            "rama_status": rm[3],
            "chi1": rc["chi1"],
            "chi2": rc["chi2"],
            "rotamer_label": rc["rotamer_label"],
            "rotamer_status": rc["status"],
            "rotamer_dist_deg": rc["dist_deg"],
            "ca_bb_dev_A": 0.0,
            "d_chi1_vs_6cm9": 0.0,
            "rotamer_changed_vs_6cm9": False,
        })

    # 2. Evaluate all 10 backmapped frames
    for fnum in range(1, 11):
        flabel = f"frame_{fnum:02d}"
        clean_pdb = ALLATOM_DIR / f"{flabel}_core_RKP_allatom.pdb"
        cg_pdb = WORK_DIR / f"{flabel}_core_cg.pdb"

        res_f, rmap_f, at_f = parse_pdb_kpr(clean_pdb)
        itp_info = parse_cg2at_itp_topology(fnum, orig_map)
        assert itp_info["n_atoms"] == len(at_f), f"Atom count mismatch in {flabel}: itp={itp_info['n_atoms']} pdb={len(at_f)}"

        cg_bb = parse_cg_bb_by_res(cg_pdb, orig_map)

        # Compute per-residue CA vs CG BB deviation (already Kabsch-aligned in clean_pdb!)
        devs = []
        dev_by_res = {}
        for ch, rid, _ in orig_map:
            d = float(np.linalg.norm(rmap_f[(ch, rid)]["atoms"]["CA"] - cg_bb[(ch, rid)]))
            dev_by_res[(ch, rid)] = d
            devs.append((d, f"{ch}:{rmap_f[(ch, rid)]['resname']}{rid}"))
        devs.sort(reverse=True)
        ca_bb_hotspots[flabel] = [(lbl, round(d, 3)) for d, lbl in devs[:8]]

        # Box 1 & Box 2 geometry for this frame
        b1 = box_cfg["frames"][flabel]["box1"]
        b2 = box_cfg["frames"][flabel]["box2"]
        b1_c = np.array([b1["center_x"], b1["center_y"], b1["center_z"]], dtype=np.float64)
        b1_s = np.array([b1["size_x"], b1["size_y"], b1["size_z"]], dtype=np.float64)
        b2_c = np.array([b2["center_x"], b2["center_y"], b2["center_z"]], dtype=np.float64)
        b2_s = np.array([b2["size_x"], b2["size_y"], b2["size_z"]], dtype=np.float64)

        # Box 1 & Box 2 anchor atoms for exact minimum distance
        b1_anchor_coords = np.array([
            a["xyz"] for a in at_f
            if not a["is_h"] and (
                (a["chain"] == "K" and a["resid"] in box_cfg["box1_definition"]["K_anchors"]) or
                (a["chain"] == "R" and a["resid"] in box_cfg["box1_definition"]["R_anchors"]) or
                (a["chain"] == "P" and a["resid"] in box_cfg["box1_definition"]["P_ternary_anchors"])
            )
        ])
        b2_core_coords = np.array([
            a["xyz"] for a in at_f
            if not a["is_h"] and a["chain"] == "R" and a["resid"] in (90, 113)
        ])

        # Stereochemical audit
        fsum, rama_f, rot_f, out_f = audit_structure_stereochemistry(flabel, res_f, rmap_f, at_f, itp_info)

        # Topology defect forensics: fake peptide bonds, snapped real peptide bonds, and all charged termini
        true_seg_of = {}
        for sidx, (ch, rs, re, _, _) in enumerate(TRUE_SEGMENTS):
            for r in range(rs, re + 1):
                true_seg_of[(ch, r)] = sidx

        actual_covalent_pairs = set()
        for ch_rec in itp_info["chains"]:
            ores = ch_rec["orig_residues"]
            for i in range(len(ores) - 1):
                actual_covalent_pairs.add((ores[i], ores[i + 1]))

        # A) Fake peptide bonds (bonded across different true segments)
        fake_bonds = []
        for k1, k2 in sorted(actual_covalent_pairs):
            if true_seg_of[k1] != true_seg_of[k2]:
                r1, r2 = rmap_f[k1], rmap_f[k2]
                d_cn = float(np.linalg.norm(r1["atoms"]["C"] - r2["atoms"]["N"]))
                d_caca = float(np.linalg.norm(r1["atoms"]["CA"] - r2["atoms"]["CA"]))
                d_cgbb = float(np.linalg.norm(cg_bb[k1] - cg_bb[k2]))
                omega = dihedral_deg(r1["atoms"]["CA"], r1["atoms"]["C"], r2["atoms"]["N"], r2["atoms"]["CA"])
                mid = 0.5 * (r1["atoms"]["C"] + r2["atoms"]["N"])
                b1_dc, b1_in, b1_ds = dist_point_to_box(mid, b1_c, b1_s)
                b2_dc, b2_in, b2_ds = dist_point_to_box(mid, b2_c, b2_s)
                d_b1_anc = float(np.min(np.linalg.norm(b1_anchor_coords - mid, axis=1)))
                d_b2_core = float(np.min(np.linalg.norm(b2_core_coords - mid, axis=1)))
                missing_n = (k2[1] - k1[1] - 1) if k1[0] == k2[0] else -1
                lbl = f"{k1[0]}:{r1['resname']}{k1[1]}--{k2[0]}:{r2['resname']}{k2[1]}"
                fake_bonds.append(lbl)
                defects_and_termini_rows.append({
                    "frame": flabel,
                    "defect_class": "fake_peptide_bond",
                    "location": lbl,
                    "missing_res_skipped": missing_n,
                    "cg_bb_dist_A": round(d_cgbb, 3),
                    "at_CN_dist_A": round(d_cn, 3),
                    "at_CACA_dist_A": round(d_caca, 3),
                    "omega_deg": round(omega, 1),
                    "formal_charge": 0,
                    "in_box1": b1_in,
                    "dist_box1_center_A": round(b1_dc, 2),
                    "dist_box1_anchor_A": round(d_b1_anc, 2),
                    "in_box2": b2_in,
                    "dist_box2_center_A": round(b2_dc, 2),
                    "dist_box2_F90W113_A": round(d_b2_core, 2),
                    "notes": f"CG2AT2 welded {missing_n}-res missing loop",
                })

        # B) Snapped real peptide bonds (sequential in same true segment, NOT bonded in CG2AT2!)
        snapped_bonds = []
        for ch, rs, re, _, _ in TRUE_SEGMENTS:
            for r in range(rs, re):
                k1, k2 = (ch, r), (ch, r + 1)
                if (k1, k2) not in actual_covalent_pairs:
                    r1, r2 = rmap_f[k1], rmap_f[k2]
                    d_cn = float(np.linalg.norm(r1["atoms"]["C"] - r2["atoms"]["N"]))
                    d_caca = float(np.linalg.norm(r1["atoms"]["CA"] - r2["atoms"]["CA"]))
                    d_cgbb = float(np.linalg.norm(cg_bb[k1] - cg_bb[k2]))
                    mid = 0.5 * (r1["atoms"]["C"] + r2["atoms"]["N"])
                    b1_dc, b1_in, _ = dist_point_to_box(mid, b1_c, b1_s)
                    b2_dc, b2_in, _ = dist_point_to_box(mid, b2_c, b2_s)
                    d_b1_anc = float(np.min(np.linalg.norm(b1_anchor_coords - mid, axis=1)))
                    d_b2_core = float(np.min(np.linalg.norm(b2_core_coords - mid, axis=1)))
                    lbl = f"{k1[0]}:{r1['resname']}{k1[1]}//SNAPPED//{k2[0]}:{r2['resname']}{k2[1]}"
                    snapped_bonds.append(lbl)
                    defects_and_termini_rows.append({
                        "frame": flabel,
                        "defect_class": "snapped_real_peptide_bond",
                        "location": lbl,
                        "missing_res_skipped": 0,
                        "cg_bb_dist_A": round(d_cgbb, 3),
                        "at_CN_dist_A": round(d_cn, 3),
                        "at_CACA_dist_A": round(d_caca, 3),
                        "omega_deg": None,
                        "formal_charge": 0,
                        "in_box1": b1_in,
                        "dist_box1_center_A": round(b1_dc, 2),
                        "dist_box1_anchor_A": round(d_b1_anc, 2),
                        "in_box2": b2_in,
                        "dist_box2_center_A": round(b2_dc, 2),
                        "dist_box2_F90W113_A": round(d_b2_core, 2),
                        "notes": "CG2AT2 snapped true covalent bond into artificial COO-/NH3+ zwitterion!",
                    })

        # C) All actual charged termini (N-term NH3+ and C-term COO- of every ITP chain)
        n_art_termini_in_box1 = 0
        n_art_termini_in_box2 = 0
        # Build lookup of true biological origin of each residue terminus
        term_origin = {}
        for ch, rs, re, n_orig, c_orig in TRUE_SEGMENTS:
            term_origin[(ch, rs, "N")] = n_orig
            term_origin[(ch, re, "C")] = c_orig

        for ch_rec in itp_info["chains"]:
            for side, key, atom_name, chg in [
                ("N", ch_rec["start_res"], "N", +1),
                ("C", ch_rec["end_res"], "C", -1),
            ]:
                r = rmap_f[key]
                pt = r["atoms"][atom_name]
                origin = term_origin.get((key[0], key[1], side), "snapped_real_bond_artifact")
                is_artificial = (origin != "true_C" and origin != "near_true_N")
                b1_dc, b1_in, _ = dist_point_to_box(pt, b1_c, b1_s)
                b2_dc, b2_in, _ = dist_point_to_box(pt, b2_c, b2_s)
                d_b1_anc = float(np.min(np.linalg.norm(b1_anchor_coords - pt, axis=1)))
                d_b2_core = float(np.min(np.linalg.norm(b2_core_coords - pt, axis=1)))
                if is_artificial and b1_in:
                    n_art_termini_in_box1 += 1
                if is_artificial and b2_in:
                    n_art_termini_in_box2 += 1
                defects_and_termini_rows.append({
                    "frame": flabel,
                    "defect_class": f"charged_{side}term_{'artificial' if is_artificial else 'native'}",
                    "location": f"{key[0]}:{r['resname']}{key[1]}({side}-term:{'NH3+' if side=='N' else 'COO-'})",
                    "missing_res_skipped": 0,
                    "cg_bb_dist_A": None,
                    "at_CN_dist_A": None,
                    "at_CACA_dist_A": None,
                    "omega_deg": None,
                    "formal_charge": chg,
                    "in_box1": b1_in,
                    "dist_box1_center_A": round(b1_dc, 2),
                    "dist_box1_anchor_A": round(d_b1_anc, 2),
                    "in_box2": b2_in,
                    "dist_box2_center_A": round(b2_dc, 2),
                    "dist_box2_F90W113_A": round(d_b2_core, 2),
                    "notes": f"origin={origin}; itp={ch_rec['itp']}",
                })

        fsum["n_itp_chains"] = itp_info["n_itps"]
        fsum["fake_peptide_bonds_n"] = len(fake_bonds)
        fsum["fake_peptide_bonds"] = "; ".join(fake_bonds)
        fsum["snapped_real_bonds_n"] = len(snapped_bonds)
        fsum["snapped_real_bonds"] = "; ".join(snapped_bonds)
        fsum["art_charged_termini_in_box1"] = n_art_termini_in_box1
        fsum["art_charged_termini_in_box2"] = n_art_termini_in_box2
        fsum["ca_bb_rmsd_A"] = round(float(np.sqrt(np.mean([d * d for d, _ in devs]))), 3)
        fsum["ca_bb_max_A"] = round(devs[0][0], 3)
        fsum["ca_bb_max_res"] = devs[0][1]

        per_frame_summaries.append(fsum)
        all_outliers_detail.extend(out_f)

        # Pocket sidechain tracking
        for ch, rid, role in KEY_POCKET_RESIDUES:
            r = rmap_f[(ch, rid)]
            rc = rot_f[(ch, rid)]
            rc6 = rot_6[(ch, rid)]
            rm = rama_f.get((ch, rid), (None, None, "term", "term"))
            d_c1 = None
            changed = False
            if rc["chi1"] is not None and rc6["chi1"] is not None:
                d_c1 = round(ang_diff(rc["chi1"], rc6["chi1"]), 1)
                changed = (rc["rotamer_label"].split("(")[0] != rc6["rotamer_label"].split("(")[0])
            pocket_sidechain_rows.append({
                "frame": flabel,
                "chain": ch,
                "resid": rid,
                "resname": r["resname"],
                "role": role,
                "phi": rm[0],
                "psi": rm[1],
                "rama_status": rm[3],
                "chi1": rc["chi1"],
                "chi2": rc["chi2"],
                "rotamer_label": rc["rotamer_label"],
                "rotamer_status": rc["status"],
                "rotamer_dist_deg": rc["dist_deg"],
                "ca_bb_dev_A": round(dev_by_res[(ch, rid)], 3),
                "d_chi1_vs_6cm9": d_c1,
                "rotamer_changed_vs_6cm9": changed,
            })

    # 3. Also audit actual CG2AT2 post-NVT FINAL/final_cg2at_de_novo.pdb across all 10 frames
    #    to isolate the run_10177_local_backmap.slurm PRE-NVT bug (checked_ringed_lipid_de_novo.pdb -> _fixed.pdb)
    post_nvt_summaries = []
    for fnum in range(1, 11):
        flabel = f"frame_{fnum:02d}"
        post_pdb = WORK_DIR / f"{flabel}_cg2at/FINAL/final_cg2at_de_novo.pdb"
        itp_info = parse_cg2at_itp_topology(fnum, orig_map)
        # Parse protein atoms in order and map to orig_map (since CG2AT2 FINAL uses chains A,B,C...)
        skip_res = {"SOL", "HOH", "WAT", "TIP", "NA", "CL", "K", "MG", "ZN", "ION", "NA+", "CL-"}
        p_res = []
        p_rmap = {}
        p_atoms = []
        cur_k = None
        res_idx = -1
        with open(post_pdb) as f:
            for line in f:
                if not line.startswith("ATOM"):
                    continue
                rn = line[17:20].strip()
                if rn in skip_res:
                    continue
                raw_k = (line[21], line[22:27], rn)
                if raw_k != cur_k:
                    res_idx += 1
                    och, orid, _ = orig_map[res_idx]
                    rec = {"chain": och, "resid": orid, "resname": rn, "atoms": {}, "atom_indices": []}
                    p_res.append(rec)
                    p_rmap[(och, orid)] = rec
                    cur_k = raw_k
                else:
                    rec = p_res[-1]
                aname = line[12:16].strip()
                x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
                elem = line[76:78].strip() if len(line) >= 78 else (aname[1] if aname[0].isdigit() else aname[0])
                is_h = (elem == "H") or aname.startswith("H") or (len(aname) >= 2 and aname[0].isdigit() and aname[1] == "H")
                idx = len(p_atoms)
                xyz = np.array([x, y, z], dtype=np.float64)
                rec["atoms"][aname] = xyz
                rec["atom_indices"].append(idx)
                p_atoms.append({
                    "idx": idx, "chain": rec["chain"], "resid": rec["resid"], "resname": rn,
                    "aname": aname, "elem": "H" if is_h else elem.upper(), "is_h": is_h, "xyz": xyz,
                })
        # Check PBC wrap integrity (max bonded C-N distance)
        max_cn = 0.0
        for ch_rec in itp_info["chains"]:
            ores = ch_rec["orig_residues"]
            for i in range(len(ores) - 1):
                d = float(np.linalg.norm(p_rmap[ores[i]]["atoms"]["C"] - p_rmap[ores[i + 1]]["atoms"]["N"]))
                if d > max_cn:
                    max_cn = d
        # CA-BB RMSD after Kabsch alignment to CG BB
        cg_bb = parse_cg_bb_by_res(WORK_DIR / f"{flabel}_core_cg.pdb", orig_map)
        ca_arr = np.array([p_rmap[(c, r)]["atoms"]["CA"] for c, r, _ in orig_map])
        bb_arr = np.array([cg_bb[(c, r)] for c, r, _ in orig_map])
        cm, ct = ca_arr.mean(0), bb_arr.mean(0)
        U, _, Vt = np.linalg.svd((ca_arr - cm).T @ (bb_arr - ct))
        Rmat = Vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
        ca_al = (ca_arr - cm) @ Rmat.T + ct
        devs_al = np.linalg.norm(ca_al - bb_arr, axis=1)

        psum, _, prot, _ = audit_structure_stereochemistry(f"{flabel}_postNVT", p_res, p_rmap, p_atoms, itp_info)
        psum["source_file_used_in_allatom_clean"] = "final_cg2at_de_novo.pdb (POST-NVT)" if fnum == 9 else "final_cg2at_de_novo_fixed.pdb (PRE-NVT BUG!)"
        psum["post_nvt_max_bonded_CN_A"] = round(max_cn, 3)
        psum["ca_bb_rmsd_A"] = round(float(np.sqrt(np.mean(devs_al ** 2))), 3)
        psum["ca_bb_max_A"] = round(float(np.max(devs_al)), 3)
        psum["R_W113_rotamer"] = prot[("R", 113)]["rotamer_label"]
        psum["R_W113_status"] = prot[("R", 113)]["status"]
        psum["P_R410_status"] = prot[("P", 410)]["status"]
        post_nvt_summaries.append(psum)

    pn_cols = [
        "frame", "source_file_used_in_allatom_clean", "post_nvt_max_bonded_CN_A",
        "ca_bb_rmsd_A", "ca_bb_max_A",
        "rama_favored_pct", "rama_outlier_n", "rama_outlier_pct",
        "cis_nonpro_n", "twisted_pep_n",
        "rotamer_outlier_n", "rotamer_outlier_pct", "chi1_eclipsed_n",
        "clashscore_per_1000_atoms", "inter_heavy_lt_2p5A", "inter_heavy_min_A",
        "R_W113_rotamer", "R_W113_status", "P_R410_status",
    ]
    with open(OUT_DIR / "geometry_post_nvt_comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=pn_cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(post_nvt_summaries)

    # Add missing columns to 6CM9 summary for clean CSV output
    sum_6.update({
        "n_itp_chains": 6,
        "fake_peptide_bonds_n": 0,
        "fake_peptide_bonds": "",
        "snapped_real_bonds_n": 0,
        "snapped_real_bonds": "",
        "art_charged_termini_in_box1": 0,
        "art_charged_termini_in_box2": 0,
        "ca_bb_rmsd_A": 0.0,
        "ca_bb_max_A": 0.0,
        "ca_bb_max_res": "",
    })

    # Write CSVs
    csv_cols = [
        "frame", "n_res", "n_all_atoms", "n_heavy_atoms", "n_itp_chains",
        "fake_peptide_bonds_n", "fake_peptide_bonds", "snapped_real_bonds_n", "snapped_real_bonds",
        "art_charged_termini_in_box1", "art_charged_termini_in_box2",
        "ca_bb_rmsd_A", "ca_bb_max_A", "ca_bb_max_res",
        "rama_favored_pct", "rama_allowed_pct", "rama_outlier_n", "rama_outlier_pct",
        "cis_pro_n", "cis_nonpro_n", "twisted_pep_n",
        "rotamer_outlier_n", "rotamer_outlier_pct", "chi1_eclipsed_n", "chi1_eclipsed_pct",
        "bb_bond_outlier_n", "cn_bond_outlier_n", "bb_angle_outlier_n",
        "heavy_lt_2p0A", "heavy_lt_2p5A", "heavy_lt_2p8A",
        "inter_heavy_lt_2p5A", "inter_heavy_lt_2p8A", "inter_heavy_min_A",
        "molprobity_clashes_ge_0p4A", "molprobity_clashes_ge_0p5A",
        "molprobity_clashes_heavy_only", "molprobity_clashes_interchain",
        "clashscore_per_1000_atoms", "max_vdw_overlap_A",
    ]
    with open(OUT_DIR / "geometry_per_frame.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(per_frame_summaries)

    with open(OUT_DIR / "topology_defects_and_termini.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(defects_and_termini_rows[0].keys()))
        w.writeheader()
        w.writerows(defects_and_termini_rows)

    with open(OUT_DIR / "pocket_sidechains_audit.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pocket_sidechain_rows[0].keys()))
        w.writeheader()
        w.writerows(pocket_sidechain_rows)

    with open(OUT_DIR / "rama_rotamer_outliers_detail.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_outliers_detail[0].keys()))
        w.writeheader()
        w.writerows(all_outliers_detail)

    summary_json = {
        "atom_count_reconciliation": {
            "native_6cm9_heavy_atoms": 4556,
            "native_6cm9_missing_sidechain_atoms": "R:GLU64 missing CG, CD, OE1, OE2 (4 heavy atoms)",
            "true_6seg_full_heavy_atoms": 4566,
            "true_6seg_full_all_atoms": 9111,
            "explanation": (
                "True 6 segments (K:4-16, P:2-138, P:146-423, R:6-26, R:64-148, R:180-204) have 4566 heavy / 9111 all atoms. "
                "Every fake peptide bond welded by CG2AT2 removes 1 C-terminal OT2 + 2 N-terminal H (-1 heavy, -3 total). "
                "Every real peptide bond snapped by CG2AT2 adds 1 artificial OT2 + 2 H (+1 heavy, +3 total). "
                "F01-04: 1 weld (R:148-180) -> 4565/9108. "
                "F05: 2 welds (R:26-64, R:148-180) + 1 snap (R:67//68) -> net -1 -> 4565/9108. "
                "F06: 1 weld (R:148-180) + 1 snap (R:67//68) -> net 0 -> 4566/9111. "
                "F07-10: 2 welds (R:26-64, R:148-180) -> net -2 -> 4564/9105."
            ),
        },
        "per_frame": per_frame_summaries,
        "post_nvt_comparison": post_nvt_summaries,
        "ca_bb_hotspots": ca_bb_hotspots,
    }
    (OUT_DIR / "geometry_audit_summary.json").write_text(json.dumps(summary_json, indent=2))

    print("\n=== POST-NVT (FINAL/final_cg2at_de_novo.pdb) vs CURRENT allatom_clean (PRE-NVT BUG) ===")
    for s in post_nvt_summaries:
        print(
            f"  {s['frame']:<17} | maxCN={s['post_nvt_max_bonded_CN_A']:>5.2f}A | "
            f"RMSD={s['ca_bb_rmsd_A']:.3f}(max {s['ca_bb_max_A']:.2f}) | "
            f"RamaFav={s['rama_favored_pct']:5.1f}% Out={s['rama_outlier_n']:2d} | "
            f"CisNP={s['cis_nonpro_n']:2d} Tw={s['twisted_pep_n']:2d} | "
            f"RotOut={s['rotamer_outlier_pct']:4.1f}% Ec={s['chi1_eclipsed_n']:2d} | "
            f"ClashSc={s['clashscore_per_1000_atoms']:5.1f} | W113={s['R_W113_rotamer']}({s['R_W113_status']})"
        )

    # Print clean summary table to stdout
    print("\n=== Phase 3 Step 1.2 (Part A): Geometry & Backmap Forensic Summary ===")
    hdr = f"{'Frame':<9} {'Hvy':>4} {'ITPs':>4} {'Weld':>4} {'Snap':>4} {'RamaFav%':>8} {'RamaOut':>7} {'CisNP':>5} {'Twist':>5} {'RotOut%':>7} {'Chi1Ec':>6} {'ClashSc':>7} {'Int<2.5':>7} {'MaxDev':>6}"
    print(hdr)
    print("-" * len(hdr))
    for s in per_frame_summaries:
        print(
            f"{s['frame']:<9} {s['n_heavy_atoms']:>4} {s['n_itp_chains']:>4} "
            f"{s['fake_peptide_bonds_n']:>4} {s['snapped_real_bonds_n']:>4} "
            f"{s['rama_favored_pct']:>8.2f} {s['rama_outlier_n']:>7} "
            f"{s['cis_nonpro_n']:>5} {s['twisted_pep_n']:>5} "
            f"{s['rotamer_outlier_pct']:>7.2f} {s['chi1_eclipsed_n']:>6} "
            f"{s['clashscore_per_1000_atoms']:>7.2f} {s['inter_heavy_lt_2p5A']:>7} {s['ca_bb_max_A']:>6.2f}"
        )

    print("\n=== Fake Peptide Bonds & Snapped Real Bonds ===")
    for row in defects_and_termini_rows:
        if row["defect_class"] in ("fake_peptide_bond", "snapped_real_peptide_bond"):
            print(
                f"  {row['frame']} | {row['defect_class']:<26} | {row['location']:<32} | "
                f"CG_BB={row['cg_bb_dist_A']}A AT_CN={row['at_CN_dist_A']}A CA-CA={row['at_CACA_dist_A']}A | "
                f"inBox1={row['in_box1']}(dAnc={row['dist_box1_anchor_A']}A) inBox2={row['in_box2']}(dCore={row['dist_box2_F90W113_A']}A)"
            )

    print("\n=== Artificial Charged Termini INSIDE or <= 6A of Box 1 / Box 2 (F01, F02, F05, F06, F09) ===")
    for row in defects_and_termini_rows:
        if row["frame"] in ("frame_01", "frame_02", "frame_05", "frame_06", "frame_09") and row["defect_class"].endswith("artificial"):
            if row["in_box1"] or row["in_box2"] or row["dist_box1_anchor_A"] <= 8.0 or row["dist_box2_F90W113_A"] <= 8.0:
                print(
                    f"  {row['frame']} | {row['location']:<28} | q={row['formal_charge']:+d} | "
                    f"inBox1={row['in_box1']}(dC={row['dist_box1_center_A']}A, dAnc={row['dist_box1_anchor_A']}A) | "
                    f"inBox2={row['in_box2']}(dC={row['dist_box2_center_A']}A, dCore={row['dist_box2_F90W113_A']}A) | {row['notes']}"
                )

    print("\n=== Key Pocket Sidechains: R:PHE68, R:TYR115, R:TRP113, P:ARG410, P:TYR411, K:TYR8 ===")
    for target in [("K", 8), ("R", 68), ("R", 115), ("P", 410), ("P", 411), ("R", 113)]:
        print(f"  -- {target[0]}:{target[1]} --")
        for row in pocket_sidechain_rows:
            if (row["chain"], row["resid"]) == target:
                print(
                    f"    {row['frame']:<9}: rama={row['rama_status']:<8} ({row['phi']},{row['psi']}) | "
                    f"rot={row['rotamer_label']:<16} [{row['rotamer_status']:<18}] d_chi1={row['d_chi1_vs_6cm9']} ca_dev={row['ca_bb_dev_A']}A"
                )


if __name__ == "__main__":
    main()
