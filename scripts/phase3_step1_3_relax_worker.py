#!/usr/bin/env python3
"""Phase 3 Step 1.3 (Part A): Explicit-solvent, backbone-restrained local relaxation
worker for EMPIAR-10177 K+P+R (12 targets: native 6CM9_ref + frame_01..10 from
allatom_clean + frame_09_preNVT control).

Protocol per target (CHARMM36-jul2021 + CHARMM-modified TIP3P + 0.15 M NaCl):
  1. Reconstruct unified true 6-segment topology (K:4-16, P:2-138, P:146-423,
     R:6-26, R:64-148, R:180-204) with 9 neutral ACE/NME caps on all truncated
     and internal-missing-loop ends (retaining native NH3+ on P:SER2 and native
     COO- on P:GLN423, R:LYS204). Eliminates all CG2AT2 fake welds (R:148-180,
     R:26-64) and restores snapped covalent peptide bond R:GLY67-R:PHE68 in F05/06.
  2. Stage 0 Pre-solvation Repair EM (RF eps_r=4, POSRES_REPAIR: core N/CA/C/O
     k=5000 kJ/mol/nm^2; break/weld/snapped-junction flanking residues + ACE/NME
     + all sidechains free) to heal R:67-68 and separate uncapped ACE/NME cleanly
     before solvation.
  3. Solvate in dodecahedron box (d=1.15 nm) with CHARMM TIP3P water + 0.15 M
     NaCl (SOD/CLA) neutralizing ions.
  4. Stage 1 Solvated EM (steep, max 5000 steps, emtol=500, PME, POSRES_BB).
  5. Stage 2 Solvated NVT heating & equilibration (50 ps, dt=1 fs, 100->300 K
     ramp over 20 ps + 30 ps at 300 K, v-rescale, h-bonds, PME, POSRES_BB).
  6. Stage 3 Solvated NPT local sidechain/interface relax (100 ps, dt=2 fs,
     300 K v-rescale, 1 bar c-rescale, h-bonds, PME, POSRES_BB).
  7. Stage 4 Quenched Final EM in explicit solvent (steep, max 4000 steps,
     emtol=200, PME, POSRES_BB) to remove 300 K thermal noise while preserving
     hydrated sidechain orientations.
  8. Extract whole protein, verify zero PBC wrap, Kabsch-align 559 CA atoms back
     into exact input CryoDyna coordinate frame, export ACE/NME-capped and 559-res
     K/P/R PDBs, and run Step 1.2-identical CHARMM36 single-point energy
     decomposition (7-group vacuum + 3-group RF eps_r=4/eps_rf=78.5).

POSRES_BB hierarchy:
  - Core non-break residues: CA = 1000 kJ/mol/nm^2, N/C/O = 200 kJ/mol/nm^2
  - Break/weld/snap flanking residues (K:4, K:16, P:137-138, P:146-147,
    R:6, R:25-26, R:64-69, R:147-148, R:180-181): CA = 100 kJ/mol/nm^2, N/C/O = 0
  - All ACE/NME caps, all sidechains, all H: 0 (100% free)

Usage:
  python scripts/phase3_step1_3_relax_worker.py --target-idx 0
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

# Reuse exact topology/cap builders and energy parsing from Step 1.2
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "repro"))
from paths import enforce_safe_write_targets, get_external_paths, get_repo_root, require_out_path_or_exit
import phase3_step1_2_gmx_energy as s12e

REPO_ROOT = get_repo_root()
WORK_DIR = REPO_ROOT / "10177/local_backmap_RKP_cg130_pc2"
ALLATOM_DIR = WORK_DIR / "allatom_clean"
PDB_6CM9 = REPO_ROOT / "data_10177/6cm9_C3_rename_clean_centered.pdb"
FF_SRC = WORK_DIR / "frame_01_cg2at/FINAL/charmm36-jul2021.ff"
OUT_DIR: Optional[Path] = None
GMX_BIN = str(get_external_paths(REPO_ROOT)["gmx_safe"])
KJ_TO_KCAL = 1.0 / 4.184

# 12 ordered targets for Slurm array 0..11
TARGETS = [
    ("6CM9_ref", PDB_6CM9, True, False),
    ("frame_01", ALLATOM_DIR / "frame_01_core_RKP_allatom.pdb", False, False),
    ("frame_02", ALLATOM_DIR / "frame_02_core_RKP_allatom.pdb", False, False),
    ("frame_03", ALLATOM_DIR / "frame_03_core_RKP_allatom.pdb", False, False),
    ("frame_04", ALLATOM_DIR / "frame_04_core_RKP_allatom.pdb", False, False),
    ("frame_05", ALLATOM_DIR / "frame_05_core_RKP_allatom.pdb", False, False),
    ("frame_06", ALLATOM_DIR / "frame_06_core_RKP_allatom.pdb", False, False),
    ("frame_07", ALLATOM_DIR / "frame_07_core_RKP_allatom.pdb", False, False),
    ("frame_08", ALLATOM_DIR / "frame_08_core_RKP_allatom.pdb", False, False),
    ("frame_09", ALLATOM_DIR / "frame_09_core_RKP_allatom.pdb", False, False),
    ("frame_10", ALLATOM_DIR / "frame_10_core_RKP_allatom.pdb", False, False),
    ("frame_09_preNVT", WORK_DIR / "frame_09_cg2at/MERGED/checked_ringed_lipid_de_novo.pdb", False, True),
]

# Residues adjacent to internal missing-loop breaks, fake welds, truncated ends,
# or the snapped R:67-68 bond in F05/F06 (given softer CA=100, free N/C/O during relax)
BREAK_FLANK_RES = {
    ("K", 4), ("K", 16),
    ("P", 137), ("P", 138), ("P", 146), ("P", 147),
    ("R", 6), ("R", 25), ("R", 26),
    ("R", 64), ("R", 65), ("R", 66), ("R", 67), ("R", 68), ("R", 69),
    ("R", 147), ("R", 148), ("R", 180), ("R", 181),
}

SEG_TO_KPR = {s[0]: s[1] for s in s12e.TRUE_SEGMENTS}


def run_gmx(
    args: List[str],
    cwd: Path,
    gmxlib: str,
    ntomp: int = 4,
    stdin_text: Optional[str] = None,
) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["GMXLIB"] = gmxlib
    env["GMX_MAXBACKUP"] = "-1"
    env["GMX_SAFE_NTOMP"] = str(ntomp)
    env["OMP_NUM_THREADS"] = str(ntomp)
    cmd = [GMX_BIN] + args
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        input=stdin_text,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"GROMACS failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"CWD: {cwd}\nSTDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
        )
    return proc


def write_relax_mdps(mdp_dir: Path):
    mdp_dir.mkdir(parents=True, exist_ok=True)
    # 0. Pre-solvation repair EM (RF eps_r=4, heals R:67-68 snap & ACE/NME caps)
    (mdp_dir / "em_repair.mdp").write_text("""define                   = -DPOSRES_REPAIR
integrator               = steep
nsteps                   = 2500
emtol                    = 250.0
emstep                   = 0.005
cutoff-scheme            = Verlet
pbc                      = xyz
rlist                    = 1.2
coulombtype              = Reaction-Field
rcoulomb                 = 1.2
epsilon_r                = 4.0
epsilon_rf               = 78.5
vdwtype                  = Cut-off
vdw-modifier             = Force-switch
rvdw-switch              = 1.0
rvdw                     = 1.2
DispCorr                 = no
""")
    # Dummy MDP for genion
    (mdp_dir / "ions.mdp").write_text("""integrator               = steep
nsteps                   = 10
cutoff-scheme            = Verlet
pbc                      = xyz
coulombtype              = cutoff
rcoulomb                 = 1.0
rvdw                     = 1.0
""")
    # 1. Solvated EM (PME + CHARMM36 Force-switch + POSRES_BB)
    (mdp_dir / "em_solv.mdp").write_text("""define                   = -DPOSRES_BB
integrator               = steep
nsteps                   = 5000
emtol                    = 500.0
emstep                   = 0.005
cutoff-scheme            = Verlet
pbc                      = xyz
rlist                    = 1.2
coulombtype              = PME
rcoulomb                 = 1.2
fourierspacing           = 0.14
vdwtype                  = Cut-off
vdw-modifier             = Force-switch
rvdw-switch              = 1.0
rvdw                     = 1.2
DispCorr                 = no
""")
    # 2. Solvated NVT 50 ps (dt=1 fs, 100->300 K annealing over 20 ps, then 300 K)
    (mdp_dir / "nvt.mdp").write_text("""define                   = -DPOSRES_BB
integrator               = md
dt                       = 0.001
nsteps                   = 50000
nstxout                  = 0
nstvout                  = 0
nstfout                  = 0
nstlog                   = 5000
nstenergy                = 1000
nstxout-compressed       = 0
continuation             = no
constraint_algorithm     = lincs
constraints              = h-bonds
lincs_iter               = 1
lincs_order              = 4
cutoff-scheme            = Verlet
pbc                      = xyz
rlist                    = 1.2
coulombtype              = PME
rcoulomb                 = 1.2
fourierspacing           = 0.14
vdwtype                  = Cut-off
vdw-modifier             = Force-switch
rvdw-switch              = 1.0
rvdw                     = 1.2
DispCorr                 = no
tcoupl                   = V-rescale
tc-grps                  = Protein Non-Protein
tau_t                    = 0.1     0.1
ref_t                    = 300     300
annealing                = single  single
annealing_npoints        = 2       2
annealing_time           = 0 20    0 20
annealing_temp           = 100 300 100 300
pcoupl                   = no
gen_vel                  = yes
gen_temp                 = 100
gen_seed                 = 20261221
""")
    # 3. Solvated NPT 100 ps (dt=2 fs, 300 K, 1 bar c-rescale, POSRES_BB)
    (mdp_dir / "npt.mdp").write_text("""define                   = -DPOSRES_BB
integrator               = md
dt                       = 0.002
nsteps                   = 50000
nstxout                  = 0
nstvout                  = 0
nstfout                  = 0
nstlog                   = 5000
nstenergy                = 1000
nstxout-compressed       = 5000
continuation             = yes
constraint_algorithm     = lincs
constraints              = h-bonds
lincs_iter               = 1
lincs_order              = 4
cutoff-scheme            = Verlet
pbc                      = xyz
rlist                    = 1.2
coulombtype              = PME
rcoulomb                 = 1.2
fourierspacing           = 0.14
vdwtype                  = Cut-off
vdw-modifier             = Force-switch
rvdw-switch              = 1.0
rvdw                     = 1.2
DispCorr                 = no
tcoupl                   = V-rescale
tc-grps                  = Protein Non-Protein
tau_t                    = 0.1     0.1
ref_t                    = 300     300
pcoupl                   = C-rescale
pcoupltype               = isotropic
tau_p                    = 2.0
ref_p                    = 1.0
compressibility          = 4.5e-5
refcoord_scaling         = com
gen_vel                  = no
""")
    # 4. Water-quenched final EM (removes 300 K thermal bond/angle strain)
    (mdp_dir / "em_final.mdp").write_text("""define                   = -DPOSRES_BB
integrator               = steep
nsteps                   = 4000
emtol                    = 200.0
emstep                   = 0.005
cutoff-scheme            = Verlet
pbc                      = xyz
rlist                    = 1.2
coulombtype              = PME
rcoulomb                 = 1.2
fourierspacing           = 0.14
vdwtype                  = Cut-off
vdw-modifier             = Force-switch
rvdw-switch              = 1.0
rvdw                     = 1.2
DispCorr                 = no
""")
    # 5. Step 1.2-identical single-point CHARMM36 vacuum (7 groups) & RF (3 groups)
    (mdp_dir / "sp_vac_7g.mdp").write_text(f"""integrator               = steep
nsteps                   = 0
emtol                    = 10.0
emstep                   = 0.001
nstenergy                = 1
nstlog                   = 1
cutoff-scheme            = Verlet
pbc                      = xyz
rlist                    = 1.2
coulombtype              = Cut-off
rcoulomb                 = 1.2
epsilon_r                = 1.0
vdwtype                  = Cut-off
vdw-modifier             = Force-switch
rvdw-switch              = 1.0
rvdw                     = 1.2
DispCorr                 = no
energygrps               = {' '.join(s12e.SUBGROUPS)}
""")
    (mdp_dir / "sp_rf_3g.mdp").write_text("""integrator               = steep
nsteps                   = 0
emtol                    = 10.0
emstep                   = 0.001
nstenergy                = 1
nstlog                   = 1
cutoff-scheme            = Verlet
pbc                      = xyz
rlist                    = 1.2
coulombtype              = Reaction-Field
rcoulomb                 = 1.2
epsilon_r                = 4.0
epsilon_rf               = 78.5
vdwtype                  = Cut-off
vdw-modifier             = Force-switch
rvdw-switch              = 1.0
rvdw                     = 1.2
DispCorr                 = no
energygrps               = Chain_K Chain_P Chain_R
""")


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


def extract_edr_stats(edr_path: Path, cwd: Path, gmxlib: str, terms: List[str], begin_ps: Optional[float] = None) -> Dict[str, float]:
    """Query gmx energy menu and extract average (or step-0) values for requested exact term names."""
    env = {**os.environ, "GMXLIB": gmxlib, "GMX_MAXBACKUP": "-1"}
    proc = subprocess.run(
        [GMX_BIN, "energy", "-f", str(edr_path)],
        cwd=str(cwd),
        input="0\n",
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    menu = proc.stdout + "\n" + proc.stderr
    # Parse menu items (GROMACS uses hyphens in menu e.g. "Position-Rest." and spaces in XVG legends)
    num_by_norm = {}
    for line in menu.splitlines():
        for m in re.finditer(r"\b(\d+)\s+([A-Za-z0-9_.\-:()]+)", line):
            num = int(m.group(1))
            name = m.group(2).strip()
            if 1 <= num <= 400 and name and name not in ("End", "Select", "select"):
                norm = re.sub(r"[\s\-]+", "", name).lower()
                num_by_norm[norm] = num
    sel = []
    for t in terms:
        norm = re.sub(r"[\s\-]+", "", t).lower()
        if norm in num_by_norm:
            sel.append(str(num_by_norm[norm]))
    if not sel:
        return {}
    xvg = cwd / f"{edr_path.stem}_stats.xvg"
    cmd = ["energy", "-f", str(edr_path), "-o", str(xvg)]
    if begin_ps is not None:
        cmd += ["-b", str(begin_ps)]
    run_gmx(cmd, cwd=cwd, gmxlib=gmxlib, ntomp=1, stdin_text="\n".join(sel) + "\n0\n")

    legends = []
    rows = []
    for line in xvg.read_text().splitlines():
        m = re.match(r'@\s+s(\d+)\s+legend\s+"([^"]+)"', line)
        if m:
            legends.append(m.group(2))
        elif line and not line.startswith(("#", "@")):
            parts = line.split()
            rows.append([float(x) for x in parts[1:]])
    arr = np.array(rows, dtype=np.float64)
    return {leg: round(float(arr[:, i].mean()), 2) for i, leg in enumerate(legends)}


def verify_and_fix_pbc_whole(
    run_dir: Path,
    tpr_name: str,
    gro_name: str,
    out_pdb: Path,
    ref_repair_pdb: Path,
    atom_meta: List[Tuple[str, int, str, str, str]],
    gmxlib: str,
) -> float:
    """Extract Protein from gro_name with -pbc whole; verify no segment jumped across PBC."""
    run_gmx(
        ["trjconv", "-s", tpr_name, "-f", gro_name, "-o", str(out_pdb), "-pbc", "whole"],
        cwd=run_dir, gmxlib=gmxlib, ntomp=1, stdin_text="Protein\n",
    )

    def seg_coms(pdb_p: Path) -> Dict[str, np.ndarray]:
        pts = parse_pdb_coords(pdb_p)
        assert len(pts) == len(atom_meta), f"Atom count mismatch: {len(pts)} vs {len(atom_meta)}"
        by_s = {}
        for (_, xyz), (_, _, _, _, sl) in zip(pts, atom_meta):
            by_s.setdefault(sl, []).append(xyz)
        return {k: np.mean(v, axis=0) for k, v in by_s.items()}

    def max_inter_seg_dist_err(c_ref: Dict[str, np.ndarray], c_cur: Dict[str, np.ndarray]) -> float:
        segs = sorted(c_ref.keys())
        err = 0.0
        for i in range(len(segs)):
            for j in range(i + 1, len(segs)):
                d0 = float(np.linalg.norm(c_ref[segs[i]] - c_ref[segs[j]]))
                d1 = float(np.linalg.norm(c_cur[segs[i]] - c_cur[segs[j]]))
                err = max(err, abs(d1 - d0))
        return err

    c_ref = seg_coms(ref_repair_pdb)
    c_cur = seg_coms(out_pdb)
    err = max_inter_seg_dist_err(c_ref, c_cur)
    if err > 8.0:
        print(f"  [warn] Detected PBC segment jump ({err:.2f} A), running -pbc cluster...", flush=True)
        run_gmx(
            ["trjconv", "-s", tpr_name, "-f", gro_name, "-o", str(out_pdb), "-pbc", "cluster"],
            cwd=run_dir, gmxlib=gmxlib, ntomp=1, stdin_text="Protein\nProtein\n",
        )
        c_cur = seg_coms(out_pdb)
        err = max_inter_seg_dist_err(c_ref, c_cur)
        if err > 8.0:
            raise RuntimeError(f"PBC segment separation still {err:.2f} A after -pbc cluster!")
    return round(err, 3)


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
    for seg_ch, orig_ch, rs, re_end, _, _ in s12e.TRUE_SEGMENTS:
        for rid in range(rs, re_end + 1):
            for an, xyz in res_atoms[(orig_ch, rid)][1]:
                all_real_xyz.append(xyz)
                all_real_res.append((orig_ch, rid))
    all_real_arr = np.array(all_real_xyz, dtype=np.float64)

    placed_cap_xyz: List[np.ndarray] = []

    def optimize_cap(cap_atoms: List[Tuple[str, np.ndarray]], anchor_key: Tuple[str, int], origin: np.ndarray, axis: np.ndarray) -> List[Tuple[str, np.ndarray]]:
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
    for seg_ch, orig_ch, rs, re_end, cap_n, cap_c in s12e.TRUE_SEGMENTS:
        if cap_n:
            first_dict = dict(res_atoms[(orig_ch, rs)][1])
            raw_ace = s12e.build_ace_atoms(first_dict)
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
            raw_nme = s12e.build_nme_atoms(last_dict)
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


def main():
    global REPO_ROOT, WORK_DIR, ALLATOM_DIR, PDB_6CM9, FF_SRC, OUT_DIR, GMX_BIN
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-idx", type=int, required=True, help="Target index 0..11")
    ap.add_argument("--out-dir", default=None, help="Required isolated output directory (protected default disabled)")
    ap.add_argument("--repo-root", default=None, help="Repository root override")
    ap.add_argument("--ntomp", type=int, default=int(os.environ.get("GMX_SAFE_NTOMP", "4")))
    ap.add_argument("--use-gpu", action="store_true", default=True)
    ap.add_argument("--force", action="store_true", help="Re-run even if result JSON exists")
    args = ap.parse_args()

    repo_root = get_repo_root(args.repo_root)
    out_dir = require_out_path_or_exit(args.out_dir, "--out-dir", "phase3_step1_3_relax_worker.py")
    label, src_pdb, is_6cm9, is_cg2at_raw = TARGETS[args.target_idx]
    run_dir_plan = out_dir / "gmx_runs" / label
    mdp_dir_plan = run_dir_plan / "mdp"
    gmxlib_plan = Path(os.environ.get("GMX_LOCAL_FF_PARENT", str(out_dir / "gmx_runs")))
    enforce_safe_write_targets(
        [
            out_dir,
            out_dir / "relaxed_pdbs",
            out_dir / "relaxed_pdbs" / f"{label}_relaxed_acemne.pdb",
            out_dir / "relaxed_pdbs" / f"{label}_relaxed_kpr559.pdb",
            out_dir / "per_target",
            out_dir / "per_target" / f"{label}_relax_result.json",
            out_dir / "gmx_runs",
            run_dir_plan,
            run_dir_plan / "clean6_acemne.pdb",
            mdp_dir_plan,
            mdp_dir_plan / "em_repair.mdp",
            mdp_dir_plan / "ions.mdp",
            mdp_dir_plan / "em_solv.mdp",
            mdp_dir_plan / "nvt.mdp",
            mdp_dir_plan / "npt.mdp",
            mdp_dir_plan / "em_final.mdp",
            mdp_dir_plan / "sp_vac_7g.mdp",
            mdp_dir_plan / "sp_rf_3g.mdp",
            gmxlib_plan,
            gmxlib_plan / "charmm36-jul2021.ff",
        ],
        repo_root=repo_root,
    )
    if np is None:
        sys.exit("ERROR: numpy is required to execute phase3_step1_3_relax_worker.py")

    REPO_ROOT = repo_root
    WORK_DIR = REPO_ROOT / "10177/local_backmap_RKP_cg130_pc2"
    ALLATOM_DIR = WORK_DIR / "allatom_clean"
    PDB_6CM9 = REPO_ROOT / "data_10177/6cm9_C3_rename_clean_centered.pdb"
    FF_SRC = WORK_DIR / "frame_01_cg2at/FINAL/charmm36-jul2021.ff"
    OUT_DIR = out_dir
    GMX_BIN = str(get_external_paths(REPO_ROOT)["gmx_safe"])
    t0 = time.time()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "relaxed_pdbs").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "per_target").mkdir(parents=True, exist_ok=True)
    run_dir = OUT_DIR / "gmx_runs" / label
    run_dir.mkdir(parents=True, exist_ok=True)

    result_json = OUT_DIR / "per_target" / f"{label}_relax_result.json"
    if result_json.exists() and not args.force:
        print(f"[skip] {label} already completed: {result_json}", flush=True)
        return

    gmxlib = os.environ.get("GMX_LOCAL_FF_PARENT", str(OUT_DIR / "gmx_runs"))
    ff_link = Path(gmxlib) / "charmm36-jul2021.ff"
    if not ff_link.exists():
        Path(gmxlib).mkdir(parents=True, exist_ok=True)
        try:
            os.symlink(FF_SRC, ff_link)
        except FileExistsError:
            pass
    # Also ensure s12e uses the same gmxlib for extract_edr_terms
    os.environ["GMX_LOCAL_FF_PARENT"] = gmxlib

    mdp_dir = run_dir / "mdp"
    write_relax_mdps(mdp_dir)

    seg_meta = json.loads((WORK_DIR / "segment_map.json").read_text())
    orig_map = []
    for s in seg_meta["frames"][0]["segments"]:
        for r in range(s["orig_res_start"], s["orig_res_end"] + 1):
            orig_map.append((s["orig_chain_id"], r))

    rebuilt_r64 = s12e.rebuild_6cm9_glu64_atoms(PDB_6CM9, ALLATOM_DIR / "frame_02_core_RKP_allatom.pdb")
    ter_stdin = s12e.discover_neutral_ter_choices(run_dir, run_dir / "clean6_acemne.pdb")

    print(f"=== [{args.target_idx:02d}/11] Starting Step 1.3 Explicit-Solvent Relax: {label} ===", flush=True)
    print(f"  Source PDB: {src_pdb}", flush=True)
    print(f"  GMXLIB: {gmxlib} | ntomp={args.ntomp}", flush=True)

    # 1. Build clean 6-segment ACE/NME-capped heavy-atom PDB with welded-gap pre-separation & clash-free caps
    write_clean6_acemne_clashfree_pdb(
        src_pdb, run_dir / "clean6_acemne.pdb",
        is_6cm9=is_6cm9, rebuilt_r64=rebuilt_r64,
        is_cg2at_final=is_cg2at_raw, orig_map=orig_map,
    )
    run_gmx(
        ["pdb2gmx", "-f", "clean6_acemne.pdb", "-o", "init.gro", "-p", "topol.top",
         "-ff", "charmm36-jul2021", "-water", "tip3p", "-ignh", "-ter"],
        cwd=run_dir, gmxlib=gmxlib, ntomp=1, stdin_text=ter_stdin,
    )
    shutil.copy2(run_dir / "topol.top", run_dir / "topol_prot.top")
    build_relax_posre_itps(run_dir)
    atom_meta = parse_clean6_atom_meta(run_dir)
    n_prot_atoms = len(atom_meta)
    print(f"  Topology built: {n_prot_atoms} protein atoms (6 true segments, 9 ACE/NME caps).", flush=True)

    # 2. Stage 0: Pre-solvation Repair EM (heals R:67-68 & relaxes ACE/NME caps)
    run_gmx(["editconf", "-f", "init.gro", "-o", "init_bigbox.gro", "-box", "30", "30", "30", "-c"],
            cwd=run_dir, gmxlib=gmxlib, ntomp=1)
    run_gmx(["grompp", "-f", str(mdp_dir / "em_repair.mdp"), "-c", "init_bigbox.gro",
             "-r", "init_bigbox.gro", "-p", "topol_prot.top", "-o", "em_repair.tpr", "-maxwarn", "3"],
            cwd=run_dir, gmxlib=gmxlib, ntomp=1)
    run_gmx(["mdrun", "-s", "em_repair.tpr", "-deffnm", "em_repair", "-nb", "cpu", "-ntmpi", "1", "-ntomp", str(args.ntomp)],
            cwd=run_dir, gmxlib=gmxlib, ntomp=args.ntomp)
    rep_fmax, _ = s12e.parse_fmax_from_log(run_dir / "em_repair.log")
    if rep_fmax is None or not np.isfinite(rep_fmax) or rep_fmax > 5e4:
        raise RuntimeError(f"Stage 0 em_repair failed to reach finite force (Fmax={rep_fmax}) for {label}!")
    run_gmx(["editconf", "-f", "em_repair.gro", "-o", "em_repair.pdb"],
            cwd=run_dir, gmxlib=gmxlib, ntomp=1)
    print(f"  [Stage 0] Pre-solvation repair EM done: Fmax={rep_fmax} kJ/mol/nm ({time.time()-t0:.1f}s)", flush=True)

    # 3. Solvate (dodecahedron d=1.15 nm) + 0.15 M NaCl (SOD/CLA)
    run_gmx(["editconf", "-f", "em_repair.gro", "-o", "box.gro", "-bt", "dodecahedron", "-d", "1.15", "-c"],
            cwd=run_dir, gmxlib=gmxlib, ntomp=1)
    run_gmx(["solvate", "-cp", "box.gro", "-cs", "spc216.gro", "-p", "topol.top", "-o", "solv.gro"],
            cwd=run_dir, gmxlib=gmxlib, ntomp=1)
    run_gmx(["grompp", "-f", str(mdp_dir / "ions.mdp"), "-c", "solv.gro", "-p", "topol.top",
             "-o", "ions.tpr", "-maxwarn", "3"],
            cwd=run_dir, gmxlib=gmxlib, ntomp=1)
    run_gmx(["genion", "-s", "ions.tpr", "-o", "solv_ions.gro", "-p", "topol.top",
             "-pname", "SOD", "-nname", "CLA", "-neutral", "-conc", "0.15"],
            cwd=run_dir, gmxlib=gmxlib, ntomp=1, stdin_text="SOL\n")

    # Parse solvent/ion counts from topol.top
    top_tail = (run_dir / "topol.top").read_text()
    n_sol = sum(int(m) for m in re.findall(r"^\s*SOL\s+(\d+)", top_tail, re.M))
    n_sod = sum(int(m) for m in re.findall(r"^\s*SOD\s+(\d+)", top_tail, re.M))
    n_cla = sum(int(m) for m in re.findall(r"^\s*CLA\s+(\d+)", top_tail, re.M))
    n_sys_atoms = n_prot_atoms + 3 * n_sol + n_sod + n_cla
    print(f"  [Solvated] SOL={n_sol}, SOD={n_sod}, CLA={n_cla}, Total atoms={n_sys_atoms} ({time.time()-t0:.1f}s)", flush=True)

    # 4. Stage 1: Solvated EM (CPU AVX-512)
    run_gmx(["grompp", "-f", str(mdp_dir / "em_solv.mdp"), "-c", "solv_ions.gro",
             "-r", "solv_ions.gro", "-p", "topol.top", "-o", "em_solv.tpr", "-maxwarn", "3"],
            cwd=run_dir, gmxlib=gmxlib, ntomp=1)
    run_gmx(["mdrun", "-s", "em_solv.tpr", "-deffnm", "em_solv", "-nb", "cpu", "-ntmpi", "1", "-ntomp", str(args.ntomp)],
            cwd=run_dir, gmxlib=gmxlib, ntomp=args.ntomp)
    ems_fmax, _ = s12e.parse_fmax_from_log(run_dir / "em_solv.log")
    if ems_fmax is None or not np.isfinite(ems_fmax) or ems_fmax > 5e4:
        raise RuntimeError(f"Stage 1 em_solv failed to reach finite force (Fmax={ems_fmax}) for {label}!")
    print(f"  [Stage 1] Solvated EM done: Fmax={ems_fmax} kJ/mol/nm ({time.time()-t0:.1f}s)", flush=True)

    # 5. Stage 2: Solvated NVT 50 ps (GPU)
    gpu_flags = ["-nb", "gpu", "-pme", "gpu"] if args.use_gpu else ["-nb", "cpu"]
    run_gmx(["grompp", "-f", str(mdp_dir / "nvt.mdp"), "-c", "em_solv.gro",
             "-r", "solv_ions.gro", "-p", "topol.top", "-o", "nvt.tpr", "-maxwarn", "3"],
            cwd=run_dir, gmxlib=gmxlib, ntomp=1)
    run_gmx(["mdrun", "-s", "nvt.tpr", "-deffnm", "nvt", "-ntmpi", "1", "-ntomp", str(args.ntomp)] + gpu_flags,
            cwd=run_dir, gmxlib=gmxlib, ntomp=args.ntomp)
    print(f"  [Stage 2] NVT 50 ps (100->300 K) done ({time.time()-t0:.1f}s)", flush=True)

    # 6. Stage 3: Solvated NPT 100 ps (GPU)
    run_gmx(["grompp", "-f", str(mdp_dir / "npt.mdp"), "-c", "nvt.gro", "-t", "nvt.cpt",
             "-r", "solv_ions.gro", "-p", "topol.top", "-o", "npt.tpr", "-maxwarn", "3"],
            cwd=run_dir, gmxlib=gmxlib, ntomp=1)
    run_gmx(["mdrun", "-s", "npt.tpr", "-deffnm", "npt", "-ntmpi", "1", "-ntomp", str(args.ntomp)] + gpu_flags,
            cwd=run_dir, gmxlib=gmxlib, ntomp=args.ntomp)
    npt_stats = extract_edr_stats(
        run_dir / "npt.edr", run_dir, gmxlib,
        ["Temperature", "Pressure", "Density", "Position Rest.", "Potential"],
        begin_ps=50.0,
    )
    print(f"  [Stage 3] NPT 100 ps done: {npt_stats} ({time.time()-t0:.1f}s)", flush=True)

    # 7. Stage 4: Water-quenched Final EM (CPU AVX-512)
    run_gmx(["grompp", "-f", str(mdp_dir / "em_final.mdp"), "-c", "npt.gro",
             "-r", "solv_ions.gro", "-p", "topol.top", "-o", "em_final.tpr", "-maxwarn", "3"],
            cwd=run_dir, gmxlib=gmxlib, ntomp=1)
    run_gmx(["mdrun", "-s", "em_final.tpr", "-deffnm", "em_final", "-nb", "cpu", "-ntmpi", "1", "-ntomp", str(args.ntomp)],
            cwd=run_dir, gmxlib=gmxlib, ntomp=args.ntomp)
    emf_fmax, _ = s12e.parse_fmax_from_log(run_dir / "em_final.log")
    emf_stats = extract_edr_stats(run_dir / "em_final.edr", run_dir, gmxlib, ["Position Rest.", "Potential"])
    # Last frame of em_final Position Rest.
    print(f"  [Stage 4] Final quenched EM done: Fmax={emf_fmax} kJ/mol/nm ({time.time()-t0:.1f}s)", flush=True)

    # 8. Extract whole protein, verify zero PBC split, align back to exact input CryoDyna frame
    pbc_err = verify_and_fix_pbc_whole(
        run_dir, "em_final.tpr", "em_final.gro",
        run_dir / "prot_final_whole.pdb", run_dir / "em_repair.pdb",
        atom_meta, gmxlib,
    )
    # Also extract end-of-NPT snapshot for optional diagnostics
    verify_and_fix_pbc_whole(
        run_dir, "npt.tpr", "npt.gro",
        run_dir / "prot_npt_whole.pdb", run_dir / "em_repair.pdb",
        atom_meta, gmxlib,
    )

    # Kabsch-align 559 CA atoms back onto exact input coordinates
    in_ca_map = parse_input_ca_map(src_pdb, is_cg2at_raw, orig_map)
    rel_pts = parse_pdb_coords(run_dir / "prot_final_whole.pdb")
    rel_xyz = np.array([xyz for _, xyz in rel_pts], dtype=np.float64)

    p_ca = []
    q_ca = []
    ca_keys = []
    for idx, (och, rid, rn, an, _) in enumerate(atom_meta):
        if rn not in ("ACE", "NME") and an == "CA":
            p_ca.append(rel_xyz[idx])
            q_ca.append(in_ca_map[(och, rid)])
            ca_keys.append((och, rid))
    p_ca_arr = np.array(p_ca, dtype=np.float64)
    q_ca_arr = np.array(q_ca, dtype=np.float64)
    Rmat, cm, ct = kabsch_transform(p_ca_arr, q_ca_arr)
    aligned_xyz = (rel_xyz - cm) @ Rmat.T + ct

    ca_diffs = np.linalg.norm(((p_ca_arr - cm) @ Rmat.T + ct) - q_ca_arr, axis=1)
    core_mask = np.array([k not in BREAK_FLANK_RES for k in ca_keys], dtype=bool)
    ca_rmsd_all = float(np.sqrt(np.mean(ca_diffs ** 2)))
    ca_rmsd_core = float(np.sqrt(np.mean(ca_diffs[core_mask] ** 2)))
    ca_max_all = float(np.max(ca_diffs))
    ca_max_core = float(np.max(ca_diffs[core_mask]))
    ca_max_res = f"{ca_keys[int(np.argmax(ca_diffs))][0]}:{ca_keys[int(np.argmax(ca_diffs))][1]}"

    dst_acemne = OUT_DIR / "relaxed_pdbs" / f"{label}_relaxed_acemne.pdb"
    dst_kpr559 = OUT_DIR / "relaxed_pdbs" / f"{label}_relaxed_kpr559.pdb"
    write_aligned_pdbs(atom_meta, aligned_xyz, dst_acemne, dst_kpr559)

    # 9. Step 1.2-identical CHARMM36 single-point energy decomposition on protein-only relaxed structure
    sp_dir = run_dir / "sp_eval"
    sp_dir.mkdir(parents=True, exist_ok=True)
    for f in run_dir.glob("topol_Protein_chain_*.itp"):
        shutil.copy2(f, sp_dir / f.name)
    shutil.copy2(run_dir / "topol_prot.top", sp_dir / "topol.top")
    shutil.copy2(run_dir / "prot_final_whole.pdb", sp_dir / "prot.pdb")

    run_gmx(["editconf", "-f", "prot.pdb", "-o", "box.gro", "-box", "30", "30", "30", "-c"],
            cwd=sp_dir, gmxlib=gmxlib, ntomp=1)
    s12e.write_ndx(sp_dir / "index.ndx", [(och, rid) for och, rid, _, _, _ in atom_meta])

    run_gmx(["grompp", "-f", str(mdp_dir / "sp_vac_7g.mdp"), "-c", "box.gro", "-p", "topol.top",
             "-n", "index.ndx", "-o", "sp_vac.tpr", "-maxwarn", "2"],
            cwd=sp_dir, gmxlib=gmxlib, ntomp=1)
    run_gmx(["mdrun", "-s", "sp_vac.tpr", "-deffnm", "sp_vac", "-nb", "cpu", "-ntmpi", "1", "-ntomp", "1"],
            cwd=sp_dir, gmxlib=gmxlib, ntomp=1)
    evac = s12e.extract_edr_terms(sp_dir / "sp_vac.edr", sp_dir)
    sp_fmax, sp_fmax_atom = s12e.parse_fmax_from_log(sp_dir / "sp_vac.log")
    sp_fmax_str = ""
    if sp_fmax_atom is not None and 1 <= sp_fmax_atom <= len(atom_meta):
        oc, orid, orn, oan, _ = atom_meta[sp_fmax_atom - 1]
        sp_fmax_str = f"{oc}:{orn}{orid}:{oan}"

    run_gmx(["grompp", "-f", str(mdp_dir / "sp_rf_3g.mdp"), "-c", "box.gro", "-p", "topol.top",
             "-n", "index.ndx", "-o", "sp_rf.tpr", "-maxwarn", "2"],
            cwd=sp_dir, gmxlib=gmxlib, ntomp=1)
    run_gmx(["mdrun", "-s", "sp_rf.tpr", "-deffnm", "sp_rf", "-nb", "cpu", "-ntmpi", "1", "-ntomp", "1"],
            cwd=sp_dir, gmxlib=gmxlib, ntomp=1)
    erf = s12e.extract_edr_terms(sp_dir / "sp_rf.edr", sp_dir)

    def g(d, k):
        return round(d.get(k, 0.0), 2)

    pr_lj = s12e.sum_group_pair(evac, "LJ-SR", s12e.CHAIN_SUBGROUPS["P"], s12e.CHAIN_SUBGROUPS["R"])
    pr_c_vac = s12e.sum_group_pair(evac, "Coul-SR", s12e.CHAIN_SUBGROUPS["P"], s12e.CHAIN_SUBGROUPS["R"])
    kr_lj = s12e.sum_group_pair(evac, "LJ-SR", s12e.CHAIN_SUBGROUPS["K"], s12e.CHAIN_SUBGROUPS["R"])
    kr_c_vac = s12e.sum_group_pair(evac, "Coul-SR", s12e.CHAIN_SUBGROUPS["K"], s12e.CHAIN_SUBGROUPS["R"])
    kp_lj = s12e.sum_group_pair(evac, "LJ-SR", s12e.CHAIN_SUBGROUPS["K"], s12e.CHAIN_SUBGROUPS["P"])
    kp_c_vac = s12e.sum_group_pair(evac, "Coul-SR", s12e.CHAIN_SUBGROUPS["K"], s12e.CHAIN_SUBGROUPS["P"])

    pr_c_rf = round(erf.get("Coul-SR:Chain_P-Chain_R", erf.get("Coul-SR:Chain_R-Chain_P", 0.0)), 2)
    kr_c_rf = round(erf.get("Coul-SR:Chain_K-Chain_R", erf.get("Coul-SR:Chain_R-Chain_K", 0.0)), 2)
    kp_c_rf = round(erf.get("Coul-SR:Chain_K-Chain_P", erf.get("Coul-SR:Chain_P-Chain_K", 0.0)), 2)

    bonded_sum = round(
        evac.get("Bond", 0.0) + evac.get("U-B", 0.0) + evac.get("Proper Dih.", 0.0)
        + evac.get("Improper Dih.", 0.0) + evac.get("CMAP Dih.", 0.0), 2
    )

    env_for_flex5 = s12e.REST_NONPOCKET_SUBGROUPS + s12e.W113_SUBGROUPS
    env_for_w113 = s12e.REST_NONPOCKET_SUBGROUPS + s12e.FLEX5_SUBGROUPS

    # Get final step Position Rest. from em_final_stats.xvg
    posres_em_final = None
    xvg_emf = run_dir / "em_final_stats.xvg"
    if xvg_emf.exists():
        legs, last_row = [], None
        for ln in xvg_emf.read_text().splitlines():
            m = re.match(r'@\s+s(\d+)\s+legend\s+"([^"]+)"', ln)
            if m:
                legs.append(m.group(2))
            elif ln and not ln.startswith(("#", "@")):
                last_row = [float(x) for x in ln.split()[1:]]
        if last_row and "Position Rest." in legs:
            posres_em_final = round(last_row[legs.index("Position Rest.")], 2)

    result = {
        "frame": label,
        "source_pdb": str(src_pdb),
        "n_prot_atoms": n_prot_atoms,
        "n_sol": n_sol,
        "n_sod": n_sod,
        "n_cla": n_cla,
        "n_sys_atoms": n_sys_atoms,
        "wall_sec": round(time.time() - t0, 1),
        "em_repair_fmax": rep_fmax,
        "em_solv_fmax": ems_fmax,
        "em_final_fmax": emf_fmax,
        "npt_avg_temp_K": npt_stats.get("Temperature"),
        "npt_avg_press_bar": npt_stats.get("Pressure"),
        "npt_avg_density_kg_m3": npt_stats.get("Density"),
        "npt_avg_posres_kJ": npt_stats.get("Position Rest."),
        "em_final_posres_kJ": posres_em_final,
        "pbc_interseg_err_A": pbc_err,
        "ca_rmsd_vs_input_all_A": round(ca_rmsd_all, 3),
        "ca_rmsd_vs_input_core_A": round(ca_rmsd_core, 3),
        "ca_max_vs_input_all_A": round(ca_max_all, 3),
        "ca_max_vs_input_core_A": round(ca_max_core, 3),
        "ca_max_vs_input_res": ca_max_res,
        "energy": {
            "suite": "relaxed_clean6_acemne",
            "frame": label,
            "n_atoms": n_prot_atoms,
            "Potential_kJ": g(evac, "Potential"),
            "Bonded_total_kJ": bonded_sum,
            "Bond_kJ": g(evac, "Bond"),
            "UB_Angle_kJ": g(evac, "U-B"),
            "ProperDih_kJ": g(evac, "Proper Dih."),
            "ImproperDih_kJ": g(evac, "Improper Dih."),
            "CMAP_kJ": g(evac, "CMAP Dih."),
            "LJ14_kJ": g(evac, "LJ-14"),
            "Coul14_kJ": g(evac, "Coulomb-14"),
            "LJ_SR_kJ": g(evac, "LJ (SR)"),
            "Coul_SR_kJ": g(evac, "Coulomb (SR)"),
            "Fmax_kJ_mol_nm": round(sp_fmax, 1) if sp_fmax is not None else None,
            "Fmax_atom": sp_fmax_str,
            "PR_LJ_kJ": pr_lj,
            "PR_Coul_vac_kJ": pr_c_vac,
            "PR_Tot_vac_kJ": round(pr_lj + pr_c_vac, 2),
            "PR_Coul_RF_kJ": pr_c_rf,
            "PR_Tot_RF_kJ": round(pr_lj + pr_c_rf, 2),
            "PR_Tot_RF_kcal": round((pr_lj + pr_c_rf) * KJ_TO_KCAL, 2),
            "KR_LJ_kJ": kr_lj,
            "KR_Coul_vac_kJ": kr_c_vac,
            "KR_Tot_vac_kJ": round(kr_lj + kr_c_vac, 2),
            "KR_Coul_RF_kJ": kr_c_rf,
            "KR_Tot_RF_kJ": round(kr_lj + kr_c_rf, 2),
            "KR_Tot_RF_kcal": round((kr_lj + kr_c_rf) * KJ_TO_KCAL, 2),
            "KP_LJ_kJ": kp_lj,
            "KP_Coul_vac_kJ": kp_c_vac,
            "KP_Tot_vac_kJ": round(kp_lj + kp_c_vac, 2),
            "KP_Coul_RF_kJ": kp_c_rf,
            "KP_Tot_RF_kJ": round(kp_lj + kp_c_rf, 2),
            "KP_Tot_RF_kcal": round((kp_lj + kp_c_rf) * KJ_TO_KCAL, 2),
        },
        "pocket_energy": {
            "suite": "relaxed_clean6_acemne",
            "frame": label,
            "Box1_Flex5_env_LJ_kJ": s12e.sum_group_pair(evac, "LJ-SR", s12e.FLEX5_SUBGROUPS, env_for_flex5),
            "Box1_Flex5_env_Coul_kJ": s12e.sum_group_pair(evac, "Coul-SR", s12e.FLEX5_SUBGROUPS, env_for_flex5),
            "Box1_Flex5_self_LJ_kJ": s12e.sum_group_pair(evac, "LJ-SR", s12e.FLEX5_SUBGROUPS, s12e.FLEX5_SUBGROUPS),
            "Box1_Flex5_self_Coul_kJ": s12e.sum_group_pair(evac, "Coul-SR", s12e.FLEX5_SUBGROUPS, s12e.FLEX5_SUBGROUPS),
            "Box2_W113_env_LJ_kJ": s12e.sum_group_pair(evac, "LJ-SR", s12e.W113_SUBGROUPS, env_for_w113),
            "Box2_W113_env_Coul_kJ": s12e.sum_group_pair(evac, "Coul-SR", s12e.W113_SUBGROUPS, env_for_w113),
            "R_Flex_env_LJ_kJ": s12e.sum_group_pair(evac, "LJ-SR", ["R_Flex"], [x for x in s12e.SUBGROUPS if x != "R_Flex"]),
            "P_Flex_env_LJ_kJ": s12e.sum_group_pair(evac, "LJ-SR", ["P_Flex"], [x for x in s12e.SUBGROUPS if x != "P_Flex"]),
            "K_Flex_env_LJ_kJ": s12e.sum_group_pair(evac, "LJ-SR", ["K_Flex"], [x for x in s12e.SUBGROUPS if x != "K_Flex"]),
        },
        "relaxed_acemne_pdb": str(dst_acemne),
        "relaxed_kpr559_pdb": str(dst_kpr559),
    }

    # Clean up bulky solvated .trr/.xtc/.gro intermediate files? Keep em_final.gro, npt.gro, topol*, sp_eval
    for big in ["npt.xtc", "npt.cpt", "nvt.cpt", "solv.gro"]:
        p = run_dir / big
        if p.exists():
            p.unlink()

    result_json.write_text(json.dumps(result, indent=2))
    print(
        f"=== [DONE] {label}: wall={result['wall_sec']}s | CA_RMSD(core)={result['ca_rmsd_vs_input_core_A']}A | "
        f"PosRes(NPT/EM)={result['npt_avg_posres_kJ']}/{result['em_final_posres_kJ']} kJ | "
        f"Epot={result['energy']['Potential_kJ']} kJ | PR_RF={result['energy']['PR_Tot_RF_kcal']} | "
        f"KR_RF={result['energy']['KR_Tot_RF_kcal']} kcal/mol ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
