"""Topology and coordinate routines shared with the original 10177 run."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

TRUE_SEGMENTS = [
    ("A", "K", 4, 16, True, True),     # truncated N, truncated C
    ("B", "P", 2, 138, False, True),   # near-true N (keep NH3+), internal gap C (139-145)
    ("C", "P", 146, 423, True, False), # internal gap N (139-145), true C (keep COO-)
    ("D", "R", 6, 26, True, True),     # truncated N, internal gap C (27-63)
    ("E", "R", 64, 148, True, True),   # internal gap N (27-63), internal gap C (149-179)
    ("F", "R", 180, 204, True, False), # internal gap N (149-179), true C (keep COO-)
]


def parse_fmax_from_log(log_path: Path) -> Tuple[Optional[float], Optional[int]]:
    txt = log_path.read_text()
    m = re.search(r"Maximum force\s*=\s*([0-9.eE+-]+)\s+on atom\s+(\d+)", txt)
    if m:
        return float(m.group(1)), int(m.group(2))
    return None, None


def rebuild_6cm9_glu64_atoms(pdb_6cm9: Path, template_pdb: Path) -> Dict[str, np.ndarray]:
    def get_res(p, ch, rid):
        d = {}
        for line in p.read_text().splitlines():
            if line.startswith("ATOM") and line[21] == ch and int(line[22:26]) == rid:
                d[line[12:16].strip()] = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
        return d

    ref = get_res(pdb_6cm9, "R", 64)
    tpl = get_res(template_pdb, "R", 64)
    anchors = ["N", "CA", "C", "CB"]
    P = np.array([tpl[a] for a in anchors])
    Q = np.array([ref[a] for a in anchors])
    cm, ct = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - cm).T @ (Q - ct))
    R = Vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    return {a: (tpl[a] - cm) @ R.T + ct for a in ("CG", "CD", "OE1", "OE2")}


def build_ace_atoms(res_atoms_dict: Dict[str, np.ndarray]) -> List[Tuple[str, np.ndarray]]:
    """Build geometric CHARMM36 ACE cap (CH3, C, O) attached to N-terminal N."""
    pN = res_atoms_dict["N"]
    pCA = res_atoms_dict["CA"]
    pC = res_atoms_dict["C"]
    u = pN - pCA
    u = u / (np.linalg.norm(u) + 1e-12)
    v = pC - pCA
    v_perp = v - np.dot(v, u) * u
    vn = np.linalg.norm(v_perp)
    if vn < 1e-6:
        v_perp = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        v_perp = v_perp - np.dot(v_perp, u) * u
        vn = np.linalg.norm(v_perp)
    v_perp = v_perp / vn
    a58 = np.radians(58.0)
    pC_ace = pN + 1.33 * (np.cos(a58) * u - np.sin(a58) * v_perp)
    w = pC_ace - pN
    w = w / (np.linalg.norm(w) + 1e-12)
    a64 = np.radians(64.0)
    a59 = np.radians(59.0)
    pCH3 = pC_ace + 1.52 * (np.cos(a64) * w + np.sin(a64) * v_perp)
    pO_ace = pC_ace + 1.23 * (np.cos(a59) * w - np.sin(a59) * v_perp)
    return [("CH3", pCH3), ("C", pC_ace), ("O", pO_ace)]


def build_nme_atoms(res_atoms_dict: Dict[str, np.ndarray]) -> List[Tuple[str, np.ndarray]]:
    """Build geometric CHARMM36 NME cap (N, CH3) attached to C-terminal C."""
    pCA = res_atoms_dict["CA"]
    pC = res_atoms_dict["C"]
    pO = res_atoms_dict["O"]
    u = pC - pCA
    u = u / (np.linalg.norm(u) + 1e-12)
    o = pO - pC
    o_perp = o - np.dot(o, u) * u
    on = np.linalg.norm(o_perp)
    if on < 1e-6:
        o_perp = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        o_perp = o_perp - np.dot(o_perp, u) * u
        on = np.linalg.norm(o_perp)
    o_perp = o_perp / on
    a64 = np.radians(64.0)
    pN_nme = pC + 1.33 * (np.cos(a64) * u - np.sin(a64) * o_perp)
    w = pN_nme - pC
    w = w / (np.linalg.norm(w) + 1e-12)
    a58 = np.radians(58.0)
    pCH3 = pN_nme + 1.46 * (np.cos(a58) * w + np.sin(a58) * o_perp)
    return [("N", pN_nme), ("CH3", pCH3)]


def discover_neutral_ter_choices(probe_dir: Path, clean_pdb: Path) -> str:
    """Return exact pdb2gmx -ter indices selecting [ None ] for ACE/NME capped ends and NH3+/COO- for native ends."""
    # Verified against charmm36-jul2021.ff (aminoacids.{n,c}.tdb):
    #   start: 0=NH3+, 6=None (for ACE)
    #   end:   0=COO-, 5=None (for NME)
    choices = []
    for _, _, _, _, cap_n, cap_c in TRUE_SEGMENTS:
        choices.append("6" if cap_n else "0")
        choices.append("5" if cap_c else "0")
    print(f"  [pdb2gmx -ter ACE/NME choices for 6 segments]: {choices} (n={len(choices)})", flush=True)
    return "\n".join(choices) + "\n"


# Residues adjacent to internal missing-loop breaks, fake welds, truncated ends,
# or the snapped R:67-68 bond in F05/F06 (given softer CA=100, free N/C/O during relax)
BREAK_FLANK_RES = {
    ("K", 4), ("K", 16),
    ("P", 137), ("P", 138), ("P", 146), ("P", 147),
    ("R", 6), ("R", 25), ("R", 26),
    ("R", 64), ("R", 65), ("R", 66), ("R", 67), ("R", 68), ("R", 69),
    ("R", 147), ("R", 148), ("R", 180), ("R", 181),
}

SEG_TO_KPR = {s[0]: s[1] for s in TRUE_SEGMENTS}


def build_relax_posre_itps(run_dir: Path):
    """Create POSRES_REPAIR and POSRES_BB position-restraint ITP files for segments A..F."""
    for itp in sorted(run_dir.glob("topol_Protein_chain_*.itp")):
        seg_letter = itp.stem.split("_")[-1]
        orig_ch = SEG_TO_KPR[seg_letter]
        rep_name = f"posre_repair_{seg_letter}.itp"
        bb_name = f"posre_bb_{seg_letter}.itp"
        rep_lines = ["[ position_restraints ]\n", "; ai funct fcx fcy fcz\n"]
        bb_lines = ["[ position_restraints ]\n", "; ai funct fcx fcy fcz\n"]

        in_atoms = False
        for line in itp.read_text().splitlines():
            ls = line.strip()
            if not ls or ls.startswith(";"):
                continue
            if ls.startswith("["):
                in_atoms = (ls.strip("[] ").lower() == "atoms")
                continue
            if not in_atoms:
                continue
            p = ls.split()
            ai = int(p[0])
            rnum = int(p[2])
            rname = p[3]
            aname = p[4]
            if rname in ("ACE", "NME"):
                continue
            if aname not in ("N", "CA", "C", "O"):
                continue
            is_flank = (orig_ch, rnum) in BREAK_FLANK_RES
            if not is_flank:
                rep_lines.append(f"{ai:6d}     1    5000    5000    5000\n")
                if aname == "CA":
                    bb_lines.append(f"{ai:6d}     1    1000    1000    1000\n")
                else:
                    bb_lines.append(f"{ai:6d}     1     200     200     200\n")
            else:
                # Break/weld/snap flanking residues: free during repair EM; soft CA=100 during relax
                if aname == "CA":
                    bb_lines.append(f"{ai:6d}     1     100     100     100\n")

        (run_dir / rep_name).write_text("".join(rep_lines))
        (run_dir / bb_name).write_text("".join(bb_lines))
        txt = itp.read_text()
        if "POSRES_REPAIR" not in txt:
            txt += f'\n#ifdef POSRES_REPAIR\n#include "{rep_name}"\n#endif\n'
        if "POSRES_BB" not in txt:
            txt += f'\n#ifdef POSRES_BB\n#include "{bb_name}"\n#endif\n'
        itp.write_text(txt)


def parse_clean6_atom_meta(run_dir: Path) -> List[Tuple[str, int, str, str, str]]:
    """Return list of (orig_chain, resid, resname, aname, seg_letter) in exact topology order."""
    top_txt = (run_dir / "topol_prot.top").read_text()
    itps = re.findall(r'#include\s+"(topol_Protein_chain_([A-F])\.itp)"', top_txt)
    out = []
    for fname, seg_let in itps:
        orig_ch = SEG_TO_KPR[seg_let]
        in_atoms = False
        for line in (run_dir / fname).read_text().splitlines():
            ls = line.strip()
            if not ls or ls.startswith(";"):
                continue
            if ls.startswith("["):
                in_atoms = (ls.strip("[] ").lower() == "atoms")
                continue
            if in_atoms:
                p = ls.split()
                out.append((orig_ch, int(p[2]), p[3], p[4], seg_let))
    return out


def parse_pdb_coords(pdb_path: Path) -> List[Tuple[str, np.ndarray]]:
    """Return list of (raw_line, xyz) for ATOM records."""
    rows = []
    for line in pdb_path.read_text().splitlines():
        if line.startswith("ATOM"):
            xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float64)
            rows.append((line, xyz))
    return rows


def parse_input_ca_map(src_pdb: Path, is_cg2at_raw: bool, orig_map: List[Tuple[str, int]]) -> Dict[Tuple[str, int], np.ndarray]:
    ca = {}
    if not is_cg2at_raw:
        for line in src_pdb.read_text().splitlines():
            if line.startswith("ATOM") and line[21] in ("K", "P", "R") and line[12:16].strip() == "CA":
                ca[(line[21], int(line[22:26]))] = np.array(
                    [float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float64
                )
    else:
        skip = {"SOL", "HOH", "WAT", "TIP", "NA", "CL", "K", "MG", "ZN", "ION", "NA+", "CL-"}
        cur_k = None
        res_idx = -1
        for line in src_pdb.read_text().splitlines():
            if not line.startswith("ATOM"):
                continue
            rn = line[17:20].strip()
            if rn in skip:
                continue
            rk = (line[21], line[22:27], rn)
            if rk != cur_k:
                res_idx += 1
                cur_k = rk
            if line[12:16].strip() == "CA":
                och, orid = orig_map[res_idx]
                ca[(och, orid)] = np.array(
                    [float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float64
                )
    return ca


def kabsch_transform(P: np.ndarray, Q: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (R, cm, ct) mapping P -> (P - cm) @ R.T + ct to best-fit Q."""
    cm = P.mean(axis=0)
    ct = Q.mean(axis=0)
    U, _, Vt = np.linalg.svd((P - cm).T @ (Q - ct))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, cm, ct


def write_aligned_pdbs(
    atom_meta: List[Tuple[str, int, str, str, str]],
    coords_A: np.ndarray,
    dst_acemne: Path,
    dst_kpr559: Path,
):
    lines_cap = []
    lines_559 = []
    ser_cap = 1
    ser_559 = 1
    prev_seg_cap = None
    prev_seg_559 = None

    for (och, rid, rn, an, seg_let), (x, y, z) in zip(atom_meta, coords_A):
        an_fmt = f" {an:<3s}" if len(an) < 4 else f"{an:<4s}"
        elem = "H" if (an.startswith("H") or (len(an) >= 2 and an[0].isdigit() and an[1] == "H")) else an[0]

        if prev_seg_cap is not None and seg_let != prev_seg_cap:
            lines_cap.append("TER\n")
        prev_seg_cap = seg_let
        lines_cap.append(
            f"ATOM  {ser_cap:5d} {an_fmt} {rn:>3s} {och}{rid:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {elem:>2s}\n"
        )
        ser_cap += 1

        if rn not in ("ACE", "NME"):
            if prev_seg_559 is not None and seg_let != prev_seg_559:
                lines_559.append("TER\n")
            prev_seg_559 = seg_let
            lines_559.append(
                f"ATOM  {ser_559:5d} {an_fmt} {rn:>3s} {och}{rid:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {elem:>2s}\n"
            )
            ser_559 += 1

    lines_cap.append("TER\nEND\n")
    lines_559.append("TER\nEND\n")
    dst_acemne.write_text("".join(lines_cap))
    dst_kpr559.write_text("".join(lines_559))


def _rodrigues(pts: np.ndarray, origin: np.ndarray, axis: np.ndarray, angle_rad: float) -> np.ndarray:
    k = axis / (np.linalg.norm(axis) + 1e-12)
    v = pts - origin
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return origin + v * c + np.cross(k, v) * s + np.outer(v @ k, k) * (1.0 - c)


def write_clean6_acemne_clashfree_pdb(
    src_pdb: Path,
    dst_pdb: Path,
    is_6cm9: bool,
    rebuilt_r64: Optional[Dict[str, np.ndarray]],
    is_cg2at_final: bool,
    orig_map: Optional[List[Tuple[str, int]]],
):
    """Build 6-segment ACE/NME-capped heavy-atom PDB with pre-separation of CG2AT2
    welded fake peptide junctions (R:148-180, R:26-64) and clash-free cap rotation."""
    res_atoms: Dict[Tuple[str, int], Tuple[str, List[Tuple[str, np.ndarray]]]] = {}
    if not is_cg2at_final:
        for line in src_pdb.read_text().splitlines():
            if not line.startswith("ATOM"):
                continue
            ch = line[21]
            if ch not in ("K", "P", "R"):
                continue
            rid = int(line[22:26])
            rn = line[17:20].strip()
            an = line[12:16].strip()
            elem = line[76:78].strip() if len(line) >= 78 else (an[1] if an[0].isdigit() else an[0])
            if elem == "H" or an.startswith("H") or (len(an) >= 2 and an[0].isdigit() and an[1] == "H"):
                continue
            if an in ("OT2", "OXT"):
                continue
            if an == "OT1":
                an = "O"
            if rn == "ILE" and an == "CD":
                an = "CD1"
            if rn in ("HIS", "HSE", "HSP"):
                rn = "HSD"
            xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float64)
            res_atoms.setdefault((ch, rid), (rn, []))[1].append((an, xyz))
    else:
        skip = {"SOL", "HOH", "WAT", "TIP", "NA", "CL", "K", "MG", "ZN", "ION", "NA+", "CL-"}
        cur_k = None
        res_idx = -1
        for line in src_pdb.read_text().splitlines():
            if not line.startswith("ATOM"):
                continue
            rn = line[17:20].strip()
            if rn in skip:
                continue
            rk = (line[21], line[22:27], rn)
            if rk != cur_k:
                res_idx += 1
                cur_k = rk
            och, orid = orig_map[res_idx]
            an = line[12:16].strip()
            elem = line[76:78].strip() if len(line) >= 78 else (an[1] if an[0].isdigit() else an[0])
            if elem == "H" or an.startswith("H") or (len(an) >= 2 and an[0].isdigit() and an[1] == "H"):
                continue
            if an in ("OT2", "OXT"):
                continue
            if an == "OT1":
                an = "O"
            if rn == "ILE" and an == "CD":
                an = "CD1"
            if rn in ("HIS", "HSE", "HSP"):
                rn = "HSD"
            xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float64)
            res_atoms.setdefault((och, orid), (rn, []))[1].append((an, xyz))

    if is_6cm9 and rebuilt_r64 is not None:
        _, alist = res_atoms[("R", 64)]
        existing = {a for a, _ in alist}
        for an in ("CG", "CD", "OE1", "OE2"):
            if an not in existing:
                alist.append((an, rebuilt_r64[an].copy()))

    # 1. Pre-separate any welded internal gap (C--N < 4.8 A) before adding ACE/NME caps
    def shift_res(key: Tuple[str, int], vec: np.ndarray):
        if key not in res_atoms:
            return
        rn, alist = res_atoms[key]
        res_atoms[key] = (rn, [(an, xyz + vec) for an, xyz in alist])

    for ch1, r1, ch2, r2 in [("P", 138, "P", 146), ("R", 26, "R", 64), ("R", 148, "R", 180)]:
        d1 = dict(res_atoms[(ch1, r1)][1])
        d2 = dict(res_atoms[(ch2, r2)][1])
        v = d2["N"] - d1["C"]
        dist = float(np.linalg.norm(v))
        if dist < 4.8:
            u = v / (dist + 1e-8)
            delta = (5.4 - dist) / 2.0
            shift_res((ch1, r1), -delta * u)
            shift_res((ch1, r1 - 1), -0.45 * delta * u)
            shift_res((ch2, r2), +delta * u)
            shift_res((ch2, r2 + 1), +0.45 * delta * u)
            new_d = float(np.linalg.norm(dict(res_atoms[(ch2, r2)][1])["N"] - dict(res_atoms[(ch1, r1)][1])["C"]))
            print(f"  [pre-separate] Welded gap {ch1}:{r1}--{ch2}:{r2}: C-N {dist:.2f} A -> {new_d:.2f} A", flush=True)

    # Collect all real protein heavy-atom coordinates for clash-free cap orientation
    all_real_xyz = []
    all_real_res = []
    for seg_ch, orig_ch, rs, re_end, _, _ in TRUE_SEGMENTS:
        for rid in range(rs, re_end + 1):
            for an, xyz in res_atoms[(orig_ch, rid)][1]:
                all_real_xyz.append(xyz)
                all_real_res.append((orig_ch, rid))
    all_real_arr = np.array(all_real_xyz, dtype=np.float64)

    placed_cap_xyz: List[np.ndarray] = []

    def optimize_cap(cap_atoms: List[Tuple[str, np.ndarray]], anchor_key: Tuple[str, int], origin: np.ndarray, axis: np.ndarray) -> List[Tuple[str, np.ndarray]]:
        # The archived reference used unrotated caps. Both paths are checked
        # against the original pre-pdb2gmx files in run.prepare().
        if is_6cm9:
            return cap_atoms
        other_mask = np.array([k != anchor_key for k in all_real_res], dtype=bool)
        env = all_real_arr[other_mask]
        if placed_cap_xyz:
            env = np.vstack([env, np.array(placed_cap_xyz, dtype=np.float64)])
        base_pts = np.array([p for _, p in cap_atoms], dtype=np.float64)
        best_pts = base_pts
        best_min = -1.0
        for deg in range(0, 360, 15):
            cand = _rodrigues(base_pts, origin, axis, np.radians(deg))
            dmin = float(np.min(np.linalg.norm(cand[:, None, :] - env[None, :, :], axis=2)))
            if dmin > best_min:
                best_min = dmin
                best_pts = cand
        for p in best_pts:
            placed_cap_xyz.append(p)
        return [(an, p) for (an, _), p in zip(cap_atoms, best_pts)]

    lines = []
    serial = 1
    for seg_ch, orig_ch, rs, re_end, cap_n, cap_c in TRUE_SEGMENTS:
        if cap_n:
            first_dict = dict(res_atoms[(orig_ch, rs)][1])
            raw_ace = build_ace_atoms(first_dict)
            opt_ace = optimize_cap(raw_ace, (orig_ch, rs), first_dict["N"], first_dict["N"] - first_dict["CA"])
            for an, (x, y, z) in opt_ace:
                an_fmt = f" {an:<3s}" if len(an) < 4 else f"{an:<4s}"
                lines.append(
                    f"ATOM  {serial:5d} {an_fmt} ACE {seg_ch}{rs - 1:4d}    "
                    f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           {an[0]}\n"
                )
                serial += 1
        for rid in range(rs, re_end + 1):
            rn, alist = res_atoms[(orig_ch, rid)]
            for an, (x, y, z) in alist:
                an_fmt = f" {an:<3s}" if len(an) < 4 else f"{an:<4s}"
                lines.append(
                    f"ATOM  {serial:5d} {an_fmt} {rn:>3s} {seg_ch}{rid:4d}    "
                    f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           {an[0]}\n"
                )
                serial += 1
        if cap_c:
            last_dict = dict(res_atoms[(orig_ch, re_end)][1])
            raw_nme = build_nme_atoms(last_dict)
            opt_nme = optimize_cap(raw_nme, (orig_ch, re_end), last_dict["C"], last_dict["C"] - last_dict["CA"])
            for an, (x, y, z) in opt_nme:
                an_fmt = f" {an:<3s}" if len(an) < 4 else f"{an:<4s}"
                lines.append(
                    f"ATOM  {serial:5d} {an_fmt} NME {seg_ch}{re_end + 1:4d}    "
                    f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           {an[0]}\n"
                )
                serial += 1
        lines.append("TER\n")
    lines.append("END\n")
    dst_pdb.write_text("".join(lines))


def _dihedral_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    b0 = -(p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    n1 = float(np.linalg.norm(b1))
    if n1 < 1e-12:
        return float("nan")
    b1 = b1 / n1
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    x = float(np.dot(v, w))
    y = float(np.dot(np.cross(b1, v), w))
    return float(np.degrees(np.arctan2(y, x)))


def stereochemistry(pdb: Path) -> dict:
    """The 527 non-Gly determinants in the original reference are all positive."""
    atoms, names = {}, {}
    for line, xyz in parse_pdb_coords(pdb):
        name = line[17:20].strip()
        if name in ("ACE", "NME"):
            continue
        key = (line[21], int(line[22:26]))
        atom = line[12:16].strip()
        if (key, atom) in atoms or not np.isfinite(xyz).all():
            raise ValueError(f"Duplicate/invalid atom {key} {atom}")
        atoms[key, atom] = xyz
        names[key] = name
    inverted, cis, twisted = [], [], []
    n = 0
    for _, chain, start, end, _, _ in TRUE_SEGMENTS:
        for rid in range(start, end + 1):
            site = (chain, rid)
            ca = atoms[site, "CA"]
            if names[site] != "GLY":
                det = np.linalg.det([atoms[site, a] - ca for a in ("N", "C", "CB")])
                if det < 0:
                    inverted.append(f"{chain}:{rid}")
                n += 1
            if rid == end:
                continue
            nxt = (chain, rid + 1)
            angle = abs(_dihedral_deg(ca, atoms[site, "C"], atoms[nxt, "N"], atoms[nxt, "CA"]))
            if not np.isfinite(angle):
                raise ValueError(f"Undefined omega at {site}")
            if angle < 30:
                if names[nxt] != "PRO":
                    cis.append(f"{chain}:{rid}-{rid+1}")
            elif angle < 150:
                twisted.append(f"{chain}:{rid}-{rid+1}")
    if n != 527 or len(names) != 559:
        raise ValueError("Unexpected number of residues")
    return dict(inverted=inverted, nonpro_cis=cis, twisted=twisted)
