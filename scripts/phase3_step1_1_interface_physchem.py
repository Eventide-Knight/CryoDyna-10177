"""Phase 3 Step 1.1 (Part B): Quantitative per-frame physicochemical & interaction
analysis of the EMPIAR-10177 K+P+R (Tetherin + AP-1 u1 + HIV-1 Nef) interfaces
across all 10 backmapped all-atom frames vs native 6CM9 reference (P1/P2/P3).

Metrics computed per frame (and on native 6CM9 K+P+R, B+G+I, T+Y+a):
  1. Pairwise (P-R, K-R, K-P) & ternary (R vs K+P) heavy-atom (<4.5 A, <4.0 A) and residue contacts.
  2. Shrake-Rupley SASA & Buried Surface Area (BSA = 0.5 * (SASA_A + SASA_B - SASA_AB),
     plus total dSASA = 2*BSA) with atom-level apolar (C/S) vs polar (N/O) breakdown
     and residue-class (hydrophobic / polar-neutral / pos-charged / neg-charged) breakdown.
  3. Interface surface electrostatic potential (Debye-Huckel screened Coulomb, eps=78.5,
     150 mM salt kappa=0.127 A^-1) using standard physiological pH 7.4 CHARMM36 partial charges,
     interface net formal charge per partner, and cross-interface electrostatic complementarity.
  4. Strict geometric inter-chain H-bonds (explicit H: d(D..A)<=3.5 A, d(H..A)<=2.5 A,
     angle(D-H..A)>=120 deg, excluding non-acceptor protonated amines/guanidiniums)
     and salt bridges (ASP/GLU OD/OE to LYS NZ / ARG NE/NH1/NH2 <=4.0 A and <=5.0 A).
  5. Box 1 local pocket wall physicochemical composition & net charge per frame.

Outputs under 10177/phase3/step1_1/:
  - interface_physchem_summary.json
  - kpr_interface_per_frame.csv
  - kpr_hbonds_persistence.csv
  - kpr_saltbridges_persistence.csv
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
from Bio.PDB import PDBParser
from Bio.PDB.SASA import ShrakeRupley
from scipy.spatial.distance import cdist

OUT_DIR = Path("10177/phase3/step1_1")
PDB_6CM9 = Path("data_10177/6cm9_C3_rename_clean_centered.pdb")
ALLATOM_DIR = Path("10177/local_backmap_RKP_cg130_pc2/allatom_clean")
BOX_CFG_PATH = Path("10177/trackb_prep/pockets/box_configs.json")

# Residue physicochemical classes
HYDROPHOBIC_RES = {"ALA", "VAL", "ILE", "LEU", "MET", "PHE", "TRP", "PRO"}
POLAR_NEUTRAL_RES = {"SER", "THR", "ASN", "GLN", "TYR", "CYS", "GLY", "HIS"}
POS_CHARGED_RES = {"LYS", "ARG"}
NEG_CHARGED_RES = {"ASP", "GLU"}
FORMAL_CHARGE = {"LYS": +1.0, "ARG": +1.0, "ASP": -1.0, "GLU": -1.0}

# Heavy-atom partial charge table (united/heavy-group CHARMM36 physiological pH 7.4)
# Backbone group neutral: N+HN (-0.16), CA+HA (+0.16), C (+0.51), O (-0.51)
# Charged sidechain functional groups carry exact net formal charge (+1/-1) so electrostatic
# potentials are physically accurate and directly comparable between 6CM9 (heavy-only) and 10 all-atom frames.
HEAVY_PARTIAL_CHARGES: Dict[Tuple[str, str], float] = {
    # Backbone (wildcard "*")
    ("*", "N"): -0.16,
    ("*", "CA"): 0.16,
    ("*", "C"): 0.51,
    ("*", "O"): -0.51,
    ("*", "OT1"): -0.51,
    ("*", "OT2"): -0.51,
    ("*", "OXT"): -0.51,
    # Charged sidechains
    ("ARG", "CD"): 0.20,
    ("ARG", "NE"): -0.26,
    ("ARG", "CZ"): 0.64,
    ("ARG", "NH1"): 0.21,  # NH1 (-0.80) + 2*HH (+0.92) -> +0.12; adjusted with NE/CD to exact +1.00
    ("ARG", "NH2"): 0.21,
    ("LYS", "CE"): 0.21,
    ("LYS", "NZ"): 0.79,   # NZ (-0.30) + 3*HZ (+0.99) + CE(+0.21) -> exact +1.00
    ("ASP", "CB"): -0.10,
    ("ASP", "CG"): 0.62,
    ("ASP", "OD1"): -0.76,
    ("ASP", "OD2"): -0.76,  # exact -1.00
    ("GLU", "CG"): -0.10,
    ("GLU", "CD"): 0.62,
    ("GLU", "OE1"): -0.76,
    ("GLU", "OE2"): -0.76,  # exact -1.00
    # Polar uncharged sidechains (net 0)
    ("SER", "CB"): 0.23,
    ("SER", "OG"): -0.23,   # OG(-0.66)+HG(+0.43)
    ("THR", "CB"): 0.23,
    ("THR", "OG1"): -0.23,
    ("TYR", "CZ"): 0.11,
    ("TYR", "OH"): -0.11,   # OH(-0.54)+HH(+0.43)
    ("ASN", "CG"): 0.55,
    ("ASN", "OD1"): -0.55,
    ("ASN", "ND2"): 0.00,   # ND2(-0.62)+2*HD(+0.62)
    ("GLN", "CD"): 0.55,
    ("GLN", "OE1"): -0.55,
    ("GLN", "NE2"): 0.00,
    ("HIS", "ND1"): -0.34,
    ("HIS", "CE1"): 0.34,
    ("HIS", "NE2"): 0.00,
    ("TRP", "NE1"): 0.00,
    ("CYS", "CB"): 0.05,
    ("CYS", "SG"): -0.05,
}

# Atoms that CANNOT act as H-bond acceptors (protonated full-valence nitrogens)
NON_ACCEPTOR_ATOMS = {
    ("LYS", "NZ"),
    ("ARG", "NE"),
    ("ARG", "NH1"),
    ("ARG", "NH2"),
    ("TRP", "NE1"),
    ("ASN", "ND2"),
    ("GLN", "NE2"),
}

# Salt-bridge functional atoms
ACIDIC_ATOMS = {("ASP", "OD1"), ("ASP", "OD2"), ("GLU", "OE1"), ("GLU", "OE2")}
BASIC_ATOMS = {("LYS", "NZ"), ("ARG", "NE"), ("ARG", "NH1"), ("ARG", "NH2")}


def res_class(rname: str) -> str:
    if rname in HYDROPHOBIC_RES:
        return "hydrophobic"
    if rname in POS_CHARGED_RES:
        return "pos_charged"
    if rname in NEG_CHARGED_RES:
        return "neg_charged"
    return "polar_neutral"


def get_heavy_charge(rname: str, aname: str) -> float:
    if (rname, aname) in HEAVY_PARTIAL_CHARGES:
        return HEAVY_PARTIAL_CHARGES[(rname, aname)]
    if ("*", aname) in HEAVY_PARTIAL_CHARGES:
        return HEAVY_PARTIAL_CHARGES[("*", aname)]
    return 0.0


def parse_pdb_all(pdb_path: Path, keep_chains: Set[str] | None = None) -> dict:
    """Parse all atoms (heavy + H) from a PDB file, optionally filtering chains."""
    coords, chains, resids, resnames, anames, elems, is_h_list = [], [], [], [], [], [], []
    with open(pdb_path, "r") as f:
        for line in f:
            if line.startswith("ENDMDL"):
                break
            if not line.startswith("ATOM"):
                continue
            ch = line[21]
            if keep_chains is not None and ch not in keep_chains:
                continue
            aname = line[12:16].strip()
            rname = line[17:20].strip()
            rid = int(line[22:26].strip())
            elem = line[76:78].strip() if len(line) >= 78 else ""
            if not elem:
                elem = "".join(c for c in aname if c.isalpha())[:1].upper()
            is_h = (elem == "H") or aname.startswith("H") or (
                len(aname) >= 2 and aname[0].isdigit() and aname[1] == "H"
            )
            coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            chains.append(ch)
            resids.append(rid)
            resnames.append(rname)
            anames.append(aname)
            elems.append("H" if is_h else elem)
            is_h_list.append(is_h)

    return {
        "coords": np.asarray(coords, dtype=np.float64),
        "chains": np.asarray(chains, dtype="<U1"),
        "resids": np.asarray(resids, dtype=np.int32),
        "resnames": np.asarray(resnames, dtype="<U4"),
        "anames": np.asarray(anames, dtype="<U4"),
        "elems": np.asarray(elems, dtype="<U2"),
        "is_h": np.asarray(is_h_list, dtype=bool),
    }


def extract_heavy(st: dict) -> dict:
    m = ~st["is_h"]
    return {k: v[m] for k, v in st.items()}


def compute_sasa_heavy(pdb_path: Path, keep_chains: List[str], n_points: int = 500) -> Dict[Tuple[str, int, str], float]:
    """Compute per-heavy-atom SASA (A^2) for a subset of chains using Biopython ShrakeRupley."""
    parser = PDBParser(QUIET=True)
    struct = parser.get_structure("s", str(pdb_path))
    model = next(struct.get_models())
    # Remove unwanted chains and all hydrogens for exact heavy-atom comparability with 6CM9
    keep_set = set(keep_chains)
    for ch in list(model.get_chains()):
        if ch.id not in keep_set:
            model.detach_child(ch.id)
            continue
        for res in list(ch.get_residues()):
            for atom in list(res.get_atoms()):
                aname = atom.get_name().strip()
                elem = (atom.element or "").strip().upper()
                is_h = (elem == "H") or aname.startswith("H") or (
                    len(aname) >= 2 and aname[0].isdigit() and aname[1] == "H"
                )
                if is_h:
                    res.detach_child(atom.id)

    sr = ShrakeRupley(probe_radius=1.40, n_points=n_points)
    sr.compute(model, level="A")
    sasa_map = {}
    for ch in model.get_chains():
        for res in ch.get_residues():
            rid = int(res.id[1])
            for atom in res.get_atoms():
                sasa_map[(ch.id, rid, atom.get_name().strip())] = float(atom.sasa)
    return sasa_map


def analyze_interface_pair(
    hv: dict,
    sasa_mono: Dict[Tuple[str, int, str], float],
    sasa_comp: Dict[Tuple[str, int, str], float],
    chains_A: List[str],
    chains_B: List[str],
) -> dict:
    """Compute contacts, BSA, apolar/polar & residue-class composition, and electrostatic
    complementarity between partner A and partner B."""
    mA = np.isin(hv["chains"], chains_A)
    mB = np.isin(hv["chains"], chains_B)
    idxA = np.where(mA)[0]
    idxB = np.where(mB)[0]

    # 1. Heavy-atom and residue contacts
    D = cdist(hv["coords"][idxA], hv["coords"][idxB])
    a45, b45 = np.where(D < 4.5)
    a40, b40 = np.where(D < 4.0)
    res_pairs_45 = set()
    for ia, ib in zip(a45, b45):
        ga, gb = idxA[ia], idxB[ib]
        res_pairs_45.add(
            ((str(hv["chains"][ga]), int(hv["resids"][ga]), str(hv["resnames"][ga])),
             (str(hv["chains"][gb]), int(hv["resids"][gb]), str(hv["resnames"][gb])))
        )

    # 2. Buried Surface Area (dSASA per atom in A and B)
    dsasa_A = 0.0
    dsasa_B = 0.0
    apolar_dsasa = 0.0
    polar_dsasa = 0.0
    class_dsasa = Counter()
    res_dsasa_A = defaultdict(float)
    res_dsasa_B = defaultdict(float)
    iface_atoms_A = []
    iface_atoms_B = []

    for side_label, idxs, res_acc, atom_acc in [
        ("A", idxA, res_dsasa_A, iface_atoms_A),
        ("B", idxB, res_dsasa_B, iface_atoms_B),
    ]:
        for gi in idxs:
            key = (str(hv["chains"][gi]), int(hv["resids"][gi]), str(hv["anames"][gi]))
            ds = max(0.0, sasa_mono.get(key, 0.0) - sasa_comp.get(key, 0.0))
            if ds <= 1e-6:
                continue
            if side_label == "A":
                dsasa_A += ds
            else:
                dsasa_B += ds
            elem = str(hv["elems"][gi])
            if elem in ("C", "S"):
                apolar_dsasa += ds
            else:
                polar_dsasa += ds
            rname = str(hv["resnames"][gi])
            class_dsasa[res_class(rname)] += ds
            res_acc[(str(hv["chains"][gi]), int(hv["resids"][gi]), rname)] += ds
            if ds >= 0.5:
                atom_acc.append(gi)

    total_dsasa = dsasa_A + dsasa_B
    bsa = 0.5 * total_dsasa
    apolar_pct = 100.0 * apolar_dsasa / max(1e-9, total_dsasa)
    polar_pct = 100.0 * polar_dsasa / max(1e-9, total_dsasa)

    # Interface residues defined by dSASA >= 1.0 A^2
    if_res_A = [k for k, v in res_dsasa_A.items() if v >= 1.0]
    if_res_B = [k for k, v in res_dsasa_B.items() if v >= 1.0]
    net_q_A = sum(FORMAL_CHARGE.get(r[2], 0.0) for r in if_res_A)
    net_q_B = sum(FORMAL_CHARGE.get(r[2], 0.0) for r in if_res_B)

    # 3. Screened Coulomb Electrostatic Potential (Debye-Huckel, eps=78.5, 150 mM kappa=0.127 A^-1)
    # Evaluate partner A's potential at partner B's interface atoms (and vice versa), plus complementarity
    q_all = np.array([get_heavy_charge(str(rn), str(an)) for rn, an in zip(hv["resnames"], hv["anames"])], dtype=np.float64)
    k_coul = 332.0637 / 78.5  # kcal*A/(mol*e^2) in water
    kappa = 0.127  # A^-1 (150 mM monovalent salt, Debye length ~7.87 A)

    if len(iface_atoms_A) >= 3 and len(iface_atoms_B) >= 3:
        pts_if = hv["coords"][iface_atoms_A + iface_atoms_B]
        # Potential from ALL heavy atoms of A at interface points (softened min dist 1.5 A to avoid self singularity)
        d_to_A = np.maximum(1.5, cdist(pts_if, hv["coords"][idxA]))
        phi_from_A = k_coul * ((np.exp(-kappa * d_to_A) / d_to_A) @ q_all[idxA])
        d_to_B = np.maximum(1.5, cdist(pts_if, hv["coords"][idxB]))
        phi_from_B = k_coul * ((np.exp(-kappa * d_to_B) / d_to_B) @ q_all[idxB])

        # Exclude self-side atoms when averaging surface ESP on each partner
        nA_if = len(iface_atoms_A)
        esp_A_on_B = float(phi_from_A[nA_if:].mean())
        esp_B_on_A = float(phi_from_B[:nA_if].mean())
        esp_self_A = float(phi_from_A[:nA_if].mean())
        esp_self_B = float(phi_from_B[nA_if:].mean())

        if phi_from_A.std() > 1e-9 and phi_from_B.std() > 1e-9:
            esp_comp_r = float(np.corrcoef(phi_from_A, phi_from_B)[0, 1])
        else:
            esp_comp_r = float("nan")

        # Cross-interface Debye-Huckel electrostatic interaction energy between all atoms of A and B
        D_AB = np.maximum(1.5, D)
        qA = q_all[idxA]
        qB = q_all[idxB]
        nzA = np.abs(qA) > 1e-6
        nzB = np.abs(qB) > 1e-6
        D_nz = D_AB[np.ix_(nzA, nzB)]
        e_dh = float(k_coul * np.sum((qA[nzA][:, None] * qB[nzB][None, :]) * np.exp(-kappa * D_nz) / D_nz))
    else:
        esp_A_on_B = esp_B_on_A = esp_self_A = esp_self_B = esp_comp_r = e_dh = 0.0

    # Top contributing residues by dSASA
    top_res_A = sorted(res_dsasa_A.items(), key=lambda x: x[1], reverse=True)[:8]
    top_res_B = sorted(res_dsasa_B.items(), key=lambda x: x[1], reverse=True)[:8]

    return {
        "heavy_contacts_4p5A": int(len(a45)),
        "heavy_contacts_4p0A": int(len(a40)),
        "res_pairs_4p5A": int(len(res_pairs_45)),
        "n_iface_res_A": len(if_res_A),
        "n_iface_res_B": len(if_res_B),
        "bsa_A2": round(bsa, 1),
        "total_dsasa_A2": round(total_dsasa, 1),
        "dsasa_A_A2": round(dsasa_A, 1),
        "dsasa_B_A2": round(dsasa_B, 1),
        "apolar_bsa_A2": round(0.5 * apolar_dsasa, 1),
        "polar_bsa_A2": round(0.5 * polar_dsasa, 1),
        "apolar_pct": round(apolar_pct, 2),
        "polar_pct": round(polar_pct, 2),
        "res_class_pct": {
            k: round(100.0 * class_dsasa[k] / max(1e-9, total_dsasa), 2)
            for k in ["hydrophobic", "polar_neutral", "pos_charged", "neg_charged"]
        },
        "net_formal_charge_A": round(net_q_A, 1),
        "net_formal_charge_B": round(net_q_B, 1),
        "esp_self_A_kcal_mol_e": round(esp_self_A, 4),
        "esp_self_B_kcal_mol_e": round(esp_self_B, 4),
        "esp_A_at_B_kcal_mol_e": round(esp_A_on_B, 4),
        "esp_B_at_A_kcal_mol_e": round(esp_B_on_A, 4),
        "esp_complementarity_r": round(esp_comp_r, 4) if not math.isnan(esp_comp_r) else None,
        "dh_elec_energy_kcal_mol": round(e_dh, 3),
        "top_bsa_res_A": [(f"{c}:{rn}{ri}", round(v, 1)) for (c, ri, rn), v in top_res_A],
        "top_bsa_res_B": [(f"{c}:{rn}{ri}", round(v, 1)) for (c, ri, rn), v in top_res_B],
    }


def detect_strict_hbonds_and_saltbridges(st: dict) -> Tuple[List[dict], List[dict], List[dict]]:
    """Detect inter-chain:
      1) Strict geometric H-bonds (requires explicit H: d(D..A)<=3.5, d(H..A)<=2.5, angle(D-H..A)>=120)
      2) Salt bridges (heavy ACIDIC..BASIC <= 4.0 A) and ion pairs (<= 5.0 A).
    """
    coords = st["coords"]
    chains = st["chains"]
    resids = st["resids"]
    resnames = st["resnames"]
    anames = st["anames"]
    elems = st["elems"]
    is_h = st["is_h"]

    # Build residue-local D-H covalent bonds (d < 1.25 A, D in N/O/S)
    res_to_idx = defaultdict(list)
    for i in range(len(coords)):
        res_to_idx[(str(chains[i]), int(resids[i]))].append(i)

    dh_pairs = []  # (donor_idx, h_idx)
    acceptors = []
    acidic_idx = []
    basic_idx = []

    for key, idxs in res_to_idx.items():
        h_idxs = [i for i in idxs if is_h[i]]
        heavy_pol = [i for i in idxs if (not is_h[i]) and elems[i] in ("N", "O", "S")]
        for hi in h_idxs:
            if not heavy_pol:
                continue
            dvec = np.linalg.norm(coords[heavy_pol] - coords[hi], axis=-1)
            j = int(np.argmin(dvec))
            if dvec[j] < 1.25:
                dh_pairs.append((heavy_pol[j], hi))

        for i in idxs:
            if is_h[i]:
                continue
            rn, an, el = str(resnames[i]), str(anames[i]), str(elems[i])
            if el in ("N", "O", "S") and (rn, an) not in NON_ACCEPTOR_ATOMS:
                # Also exclude N-terminal NH3+ (if bonded to 3 H)
                n_h_bound = sum(1 for d_i, _ in dh_pairs if d_i == i)
                if not (el == "N" and n_h_bound >= 3):
                    acceptors.append(i)
            if (rn, an) in ACIDIC_ATOMS:
                acidic_idx.append(i)
            if (rn, an) in BASIC_ATOMS:
                basic_idx.append(i)

    # 1. Strict geometric inter-chain H-bonds
    hbonds = []
    if dh_pairs and acceptors:
        d_idxs = np.array([p[0] for p in dh_pairs], dtype=int)
        h_idxs = np.array([p[1] for p in dh_pairs], dtype=int)
        a_idxs = np.array(acceptors, dtype=int)

        D_da = cdist(coords[d_idxs], coords[a_idxs])
        D_ha = cdist(coords[h_idxs], coords[a_idxs])
        cand_i, cand_j = np.where((D_da <= 3.5) & (D_ha <= 2.5))
        for ci, cj in zip(cand_i, cand_j):
            di, hi, ai = int(d_idxs[ci]), int(h_idxs[ci]), int(a_idxs[cj])
            if chains[di] == chains[ai]:
                continue
            v_hd = coords[di] - coords[hi]
            v_ha = coords[ai] - coords[hi]
            cos_ang = float(np.dot(v_hd, v_ha) / (np.linalg.norm(v_hd) * np.linalg.norm(v_ha) + 1e-12))
            ang = float(np.degrees(np.arccos(np.clip(cos_ang, -1.0, 1.0))))
            if ang >= 120.0:
                pair_ch = "-".join(sorted([str(chains[di]), str(chains[ai])]))
                hbonds.append({
                    "pair": pair_ch,
                    "donor": f"{chains[di]}:{resnames[di]}{resids[di]}.{anames[di]}",
                    "hydrogen": str(anames[hi]),
                    "acceptor": f"{chains[ai]}:{resnames[ai]}{resids[ai]}.{anames[ai]}",
                    "donor_res": f"{chains[di]}:{resnames[di]}{resids[di]}",
                    "acceptor_res": f"{chains[ai]}:{resnames[ai]}{resids[ai]}",
                    "d_DA_A": round(float(D_da[ci, cj]), 2),
                    "d_HA_A": round(float(D_ha[ci, cj]), 2),
                    "angle_DHA_deg": round(ang, 1),
                })

    # 2. Salt bridges (<=4.0 A) & longer-range ion pairs (<=5.0 A), deduplicated per residue pair (min dist)
    sb_best: Dict[Tuple[str, str], dict] = {}
    ip_best: Dict[Tuple[str, str], dict] = {}
    if acidic_idx and basic_idx:
        a_arr = np.array(acidic_idx, dtype=int)
        b_arr = np.array(basic_idx, dtype=int)
        D_sb = cdist(coords[a_arr], coords[b_arr])
        ii, jj = np.where(D_sb <= 5.0)
        for ci, cj in zip(ii, jj):
            ai, bi = int(a_arr[ci]), int(b_arr[cj])
            if chains[ai] == chains[bi]:
                continue
            dist = float(D_sb[ci, cj])
            r_acid = f"{chains[ai]}:{resnames[ai]}{resids[ai]}"
            r_base = f"{chains[bi]}:{resnames[bi]}{resids[bi]}"
            pair_ch = "-".join(sorted([str(chains[ai]), str(chains[bi])]))
            rec = {
                "pair": pair_ch,
                "acidic_res": r_acid,
                "basic_res": r_base,
                "atom_pair": f"{anames[ai]}-{anames[bi]}",
                "dist_A": round(dist, 2),
            }
            rk = (r_acid, r_base)
            if rk not in ip_best or dist < ip_best[rk]["dist_A"]:
                ip_best[rk] = rec
            if dist <= 4.0:
                if rk not in sb_best or dist < sb_best[rk]["dist_A"]:
                    sb_best[rk] = rec

    return hbonds, list(sb_best.values()), list(ip_best.values())


def analyze_box1_local_wall(hv: dict, center: np.ndarray, half_size: float = 13.0) -> dict:
    """Characterize physicochemical composition of heavy atoms inside the 26 A Box 1 cube."""
    in_box = np.all(np.abs(hv["coords"] - center[None, :]) <= half_size, axis=-1)
    idxs = np.where(in_box)[0]
    res_set = set((str(hv["chains"][i]), int(hv["resids"][i]), str(hv["resnames"][i])) for i in idxs)
    n_apolar = int(np.isin(hv["elems"][idxs], ["C", "S"]).sum())
    n_polar = int(len(idxs) - n_apolar)
    cls_cnt = Counter(res_class(r[2]) for r in res_set)
    net_q_by_ch = defaultdict(float)
    for c, _, rn in res_set:
        net_q_by_ch[c] += FORMAL_CHARGE.get(rn, 0.0)
    return {
        "n_heavy_atoms": int(len(idxs)),
        "n_residues": len(res_set),
        "apolar_atom_pct": round(100.0 * n_apolar / max(1, len(idxs)), 2),
        "polar_atom_pct": round(100.0 * n_polar / max(1, len(idxs)), 2),
        "res_class_counts": dict(cls_cnt),
        "net_formal_charge_total": round(sum(net_q_by_ch.values()), 1),
        "net_formal_charge_by_chain": {c: round(net_q_by_ch.get(c, 0.0), 1) for c in ["K", "P", "R"]},
    }


def evaluate_structure(
    label: str,
    pdb_path: Path,
    ch_k: str,
    ch_p: str,
    ch_r: str,
    box1_center: np.ndarray | None = None,
) -> dict:
    st_all = parse_pdb_all(pdb_path, keep_chains={ch_k, ch_p, ch_r})
    hv = extract_heavy(st_all)

    # SASA monomer maps + pairwise/ternary complex maps
    sasa_k = compute_sasa_heavy(pdb_path, [ch_k])
    sasa_p = compute_sasa_heavy(pdb_path, [ch_p])
    sasa_r = compute_sasa_heavy(pdb_path, [ch_r])
    sasa_mono = {}
    sasa_mono.update(sasa_k)
    sasa_mono.update(sasa_p)
    sasa_mono.update(sasa_r)

    sasa_pr = compute_sasa_heavy(pdb_path, [ch_p, ch_r])
    sasa_kr = compute_sasa_heavy(pdb_path, [ch_k, ch_r])
    sasa_kp = compute_sasa_heavy(pdb_path, [ch_k, ch_p])
    sasa_kpr = compute_sasa_heavy(pdb_path, [ch_k, ch_p, ch_r])

    # Pairwise interfaces + ternary Nef vs (Tetherin + AP1-u1)
    pr_res = analyze_interface_pair(hv, sasa_mono, sasa_pr, [ch_p], [ch_r])
    kr_res = analyze_interface_pair(hv, sasa_mono, sasa_kr, [ch_k], [ch_r])
    kp_res = analyze_interface_pair(hv, sasa_mono, sasa_kp, [ch_k], [ch_p])
    # For ternary R vs (K+P), monomer SASA of (K+P) is sasa_kp and monomer SASA of R is sasa_r
    sasa_kp_plus_r = {}
    sasa_kp_plus_r.update(sasa_kp)
    sasa_kp_plus_r.update(sasa_r)
    tern_res = analyze_interface_pair(hv, sasa_kp_plus_r, sasa_kpr, [ch_k, ch_p], [ch_r])

    hbonds, saltbridges, ionpairs = detect_strict_hbonds_and_saltbridges(st_all)
    hb_by_pair = Counter(h["pair"] for h in hbonds)
    sb_by_pair = Counter(s["pair"] for s in saltbridges)
    ip_by_pair = Counter(s["pair"] for s in ionpairs)

    out = {
        "label": label,
        "chains": {"Tetherin": ch_k, "AP1_u1": ch_p, "Nef": ch_r},
        "has_explicit_H": bool(st_all["is_h"].any()),
        "n_heavy_atoms": int(len(hv["coords"])),
        "n_all_atoms": int(len(st_all["coords"])),
        "interfaces": {
            "P-R": pr_res,
            "K-R": kr_res,
            "K-P": kp_res,
            "R_vs_KP": tern_res,
        },
        "hbonds_strict_total": len(hbonds),
        "hbonds_by_pair": {
            "P-R": hb_by_pair.get("-".join(sorted([ch_p, ch_r])), 0),
            "K-R": hb_by_pair.get("-".join(sorted([ch_k, ch_r])), 0),
            "K-P": hb_by_pair.get("-".join(sorted([ch_k, ch_p])), 0),
        },
        "saltbridges_4A_total": len(saltbridges),
        "saltbridges_by_pair": {
            "P-R": sb_by_pair.get("-".join(sorted([ch_p, ch_r])), 0),
            "K-R": sb_by_pair.get("-".join(sorted([ch_k, ch_r])), 0),
            "K-P": sb_by_pair.get("-".join(sorted([ch_k, ch_p])), 0),
        },
        "ionpairs_5A_total": len(ionpairs),
        "ionpairs_by_pair": {
            "P-R": ip_by_pair.get("-".join(sorted([ch_p, ch_r])), 0),
            "K-R": ip_by_pair.get("-".join(sorted([ch_k, ch_r])), 0),
            "K-P": ip_by_pair.get("-".join(sorted([ch_k, ch_p])), 0),
        },
        "hbonds_list": hbonds,
        "saltbridges_list": saltbridges,
        "ionpairs_list": ionpairs,
    }
    if box1_center is not None:
        out["box1_local_wall"] = analyze_box1_local_wall(hv, box1_center)
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(BOX_CFG_PATH, "r") as f:
        box_cfg = json.load(f)

    results = []
    # 1. Native 6CM9 baselines (P2 K+P+R, plus P1 B+G+I and P3 T+Y+a for C3 verification)
    print("[1/3] Evaluating native 6CM9 reference cores (P2 K+P+R, P1 B+G+I, P3 T+Y+a)...")
    ref_p2 = evaluate_structure("6CM9_P2_KPR", PDB_6CM9, "K", "P", "R")
    ref_p1 = evaluate_structure("6CM9_P1_BGI", PDB_6CM9, "B", "G", "I")
    ref_p3 = evaluate_structure("6CM9_P3_TYa", PDB_6CM9, "T", "Y", "a")
    results.extend([ref_p2, ref_p1, ref_p3])

    # 2. All 10 backmapped all-atom frames
    print("[2/3] Evaluating all 10 backmapped K+P+R frames (Shrake-Rupley SASA, ESP, strict H-bonds, salt bridges)...")
    frame_results = []
    for fidx in range(1, 11):
        flabel = f"frame_{fidx:02d}"
        fp = ALLATOM_DIR / f"{flabel}_core_RKP_allatom.pdb"
        b1 = box_cfg["frames"][flabel]["box1"]
        b1_center = np.array([b1["center_x"], b1["center_y"], b1["center_z"]], dtype=np.float64)
        res = evaluate_structure(flabel, fp, "K", "P", "R", box1_center=b1_center)
        frame_results.append(res)
        pr = res["interfaces"]["P-R"]
        kr = res["interfaces"]["K-R"]
        kp = res["interfaces"]["K-P"]
        print(
            f"  {flabel}: BSA(P-R/K-R/K-P)={pr['bsa_A2']:6.1f}/{kr['bsa_A2']:5.1f}/{kp['bsa_A2']:5.1f} A^2 | "
            f"Apolar%(P-R/K-R)={pr['apolar_pct']:4.1f}/{kr['apolar_pct']:4.1f} | "
            f"HB(P-R/K-R/K-P)={res['hbonds_by_pair']['P-R']:2d}/{res['hbonds_by_pair']['K-R']:2d}/{res['hbonds_by_pair']['K-P']:2d} | "
            f"SB4A(P-R/K-R/K-P)={res['saltbridges_by_pair']['P-R']}/{res['saltbridges_by_pair']['K-R']}/{res['saltbridges_by_pair']['K-P']} | "
            f"ESP_r(P-R)={pr['esp_complementarity_r']}"
        )

    # 3. Persistence tables across 10 frames for H-bonds and salt bridges
    print("[3/3] Aggregating persistence tables and writing CSV/JSON outputs...")
    hb_persist = defaultdict(lambda: {"frames": [], "d_DA": [], "ang": [], "pair": ""})
    sb_persist = defaultdict(lambda: {"frames": [], "dists": [], "pair": "", "in_6cm9_4A": False})

    ref_sb_keys = {(s["acidic_res"], s["basic_res"]) for s in ref_p2["saltbridges_list"]}
    ref_ip_keys = {(s["acidic_res"], s["basic_res"]) for s in ref_p2["ionpairs_list"]}

    for res in frame_results:
        fl = res["label"]
        seen_hb = set()
        for h in res["hbonds_list"]:
            k = (h["pair"], h["donor_res"], h["acceptor_res"])
            if k not in seen_hb:
                hb_persist[k]["frames"].append(fl)
                seen_hb.add(k)
            hb_persist[k]["d_DA"].append(h["d_DA_A"])
            hb_persist[k]["ang"].append(h["angle_DHA_deg"])
            hb_persist[k]["pair"] = h["pair"]
        for s in res["saltbridges_list"]:
            k = (s["pair"], s["acidic_res"], s["basic_res"])
            sb_persist[k]["frames"].append(fl)
            sb_persist[k]["dists"].append(s["dist_A"])
            sb_persist[k]["pair"] = s["pair"]
            sb_persist[k]["in_6cm9_4A"] = (s["acidic_res"], s["basic_res"]) in ref_sb_keys

    # Also ensure any 6CM9 native salt bridge not seen in 10 frames is recorded!
    for s in ref_p2["saltbridges_list"]:
        k = (s["pair"], s["acidic_res"], s["basic_res"])
        if k not in sb_persist:
            sb_persist[k] = {"frames": [], "dists": [], "pair": s["pair"], "in_6cm9_4A": True}

    hb_rows = []
    for (pair, d_res, a_res), v in sorted(hb_persist.items(), key=lambda x: (-len(x[1]["frames"]), x[0])):
        hb_rows.append({
            "pair": pair,
            "donor_res": d_res,
            "acceptor_res": a_res,
            "n_frames_present": len(v["frames"]),
            "occupancy_pct": round(100.0 * len(v["frames"]) / 10.0, 1),
            "mean_d_DA_A": round(float(np.mean(v["d_DA"])), 2),
            "mean_angle_deg": round(float(np.mean(v["ang"])), 1),
            "frames": ",".join(v["frames"]),
        })

    sb_rows = []
    for (pair, acid, base), v in sorted(sb_persist.items(), key=lambda x: (-len(x[1]["frames"]), not x[1]["in_6cm9_4A"], x[0])):
        sb_rows.append({
            "pair": pair,
            "acidic_res": acid,
            "basic_res": base,
            "in_6cm9_native_4A": v["in_6cm9_4A"],
            "in_6cm9_native_5A": (acid, base) in ref_ip_keys,
            "n_frames_present_4A": len(v["frames"]),
            "occupancy_pct": round(100.0 * len(v["frames"]) / 10.0, 1),
            "mean_dist_A": round(float(np.mean(v["dists"])), 2) if v["dists"] else None,
            "frames": ",".join(v["frames"]),
        })

    # Write flat per-frame CSV
    flat_rows = []
    for res in [ref_p2, ref_p1, ref_p3] + frame_results:
        pr = res["interfaces"]["P-R"]
        kr = res["interfaces"]["K-R"]
        kp = res["interfaces"]["K-P"]
        rn = res["interfaces"]["R_vs_KP"]
        bw = res.get("box1_local_wall", {})
        flat_rows.append({
            "frame": res["label"],
            "PR_contacts_4p5A": pr["heavy_contacts_4p5A"],
            "PR_res_pairs_4p5A": pr["res_pairs_4p5A"],
            "PR_bsa_A2": pr["bsa_A2"],
            "PR_apolar_pct": pr["apolar_pct"],
            "PR_polar_pct": pr["polar_pct"],
            "PR_hydrophobic_res_pct": pr["res_class_pct"]["hydrophobic"],
            "PR_charged_res_pct": round(pr["res_class_pct"]["pos_charged"] + pr["res_class_pct"]["neg_charged"], 2),
            "PR_netQ_P": pr["net_formal_charge_A"],
            "PR_netQ_R": pr["net_formal_charge_B"],
            "PR_esp_comp_r": pr["esp_complementarity_r"],
            "PR_dh_elec_kcal": pr["dh_elec_energy_kcal_mol"],
            "KR_contacts_4p5A": kr["heavy_contacts_4p5A"],
            "KR_bsa_A2": kr["bsa_A2"],
            "KR_apolar_pct": kr["apolar_pct"],
            "KR_esp_comp_r": kr["esp_complementarity_r"],
            "KR_dh_elec_kcal": kr["dh_elec_energy_kcal_mol"],
            "KP_contacts_4p5A": kp["heavy_contacts_4p5A"],
            "KP_bsa_A2": kp["bsa_A2"],
            "KP_apolar_pct": kp["apolar_pct"],
            "KP_dh_elec_kcal": kp["dh_elec_energy_kcal_mol"],
            "R_vs_KP_bsa_A2": rn["bsa_A2"],
            "R_vs_KP_apolar_pct": rn["apolar_pct"],
            "R_vs_KP_esp_comp_r": rn["esp_complementarity_r"],
            "R_vs_KP_dh_elec_kcal": rn["dh_elec_energy_kcal_mol"],
            "HB_total": res["hbonds_strict_total"],
            "HB_PR": res["hbonds_by_pair"]["P-R"],
            "HB_KR": res["hbonds_by_pair"]["K-R"],
            "HB_KP": res["hbonds_by_pair"]["K-P"],
            "SB4A_total": res["saltbridges_4A_total"],
            "SB4A_PR": res["saltbridges_by_pair"]["P-R"],
            "SB4A_KR": res["saltbridges_by_pair"]["K-R"],
            "SB4A_KP": res["saltbridges_by_pair"]["K-P"],
            "IP5A_total": res["ionpairs_5A_total"],
            "Box1_apolar_atom_pct": bw.get("apolar_atom_pct"),
            "Box1_netQ_total": bw.get("net_formal_charge_total"),
            "Box1_netQ_P": bw.get("net_formal_charge_by_chain", {}).get("P"),
            "Box1_netQ_R": bw.get("net_formal_charge_by_chain", {}).get("R"),
            "Box1_netQ_K": bw.get("net_formal_charge_by_chain", {}).get("K"),
        })

    with open(OUT_DIR / "kpr_interface_per_frame.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(flat_rows[0].keys()))
        w.writeheader()
        w.writerows(flat_rows)

    with open(OUT_DIR / "kpr_hbonds_persistence.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(hb_rows[0].keys()) if hb_rows else ["pair"])
        w.writeheader()
        w.writerows(hb_rows)

    with open(OUT_DIR / "kpr_saltbridges_persistence.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sb_rows[0].keys()) if sb_rows else ["pair"])
        w.writeheader()
        w.writerows(sb_rows)

    summary = {
        "native_6cm9_refs": {
            "P2_KPR": ref_p2,
            "P1_BGI": ref_p1,
            "P3_TYa": ref_p3,
        },
        "frames_10": frame_results,
        "hbonds_persistence": hb_rows,
        "saltbridges_persistence": sb_rows,
    }
    with open(OUT_DIR / "interface_physchem_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== NATIVE 6CM9 REFERENCE COMPARISON (P2 vs P1 vs P3) ===")
    for ref in [ref_p2, ref_p1, ref_p3]:
        pr, kr, kp = ref["interfaces"]["P-R"], ref["interfaces"]["K-R"], ref["interfaces"]["K-P"]
        print(
            f"  {ref['label']:12s}: BSA(P-R/K-R/K-P)={pr['bsa_A2']:.1f}/{kr['bsa_A2']:.1f}/{kp['bsa_A2']:.1f} A^2, "
            f"Apolar%(P-R/K-R/K-P)={pr['apolar_pct']:.1f}/{kr['apolar_pct']:.1f}/{kp['apolar_pct']:.1f}, "
            f"SB4A(P-R/K-R/K-P)={ref['saltbridges_by_pair']['P-R']}/{ref['saltbridges_by_pair']['K-R']}/{ref['saltbridges_by_pair']['K-P']}, "
            f"PR_netQ(P/R)={pr['net_formal_charge_A']}/{pr['net_formal_charge_B']}, ESP_r={pr['esp_complementarity_r']}"
        )

    print(f"\n=== TOP PERSISTENT STRICT H-BONDS (out of {len(hb_rows)} unique pairs) ===")
    for r in hb_rows[:15]:
        print(f"  [{r['pair']}] {r['donor_res']} -> {r['acceptor_res']}: {r['n_frames_present']}/10 ({r['occupancy_pct']}%) d={r['mean_d_DA_A']} A ang={r['mean_angle_deg']} deg")

    print(f"\n=== ALL SALT BRIDGES (<=4.0 A, native 6CM9 + 10 frames) ===")
    for r in sb_rows:
        print(f"  [{r['pair']}] {r['acidic_res']} <-> {r['basic_res']}: 6CM9_4A={r['in_6cm9_native_4A']} | 10f={r['n_frames_present_4A']}/10 ({r['frames']})")


if __name__ == "__main__":
    main()
