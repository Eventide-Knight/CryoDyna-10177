#!/usr/bin/env python3
"""Phase 3 Step 1.2 (Part B): GROMACS (CHARMM36-jul2021) single-point potential energy
decomposition and interface interaction energy analysis (E_P-R, E_K-R, E_K-P) across:
  Suite 1 (cg2at_asis):     Exact current allatom_clean PDBs + exact CG2AT2 topol_final.top
                            (9 PRE-NVT + F09 POST-NVT, including fake/snapped bonds), plus
                            Fmax offending atom & Box1_Flex5 / Box2_W113 local energy audit.
  Suite 2 (cg2at_post_nvt): Actual CG2AT2 post-NVT FINAL/final_cg2at_de_novo.pdb + topol_final.top
                            across all 10 frames (quantifies the PRE-NVT pipeline bug impact).
  Suite 3 (clean6_charged): Unified true 6-segment CHARMM36 topology (9,111 atoms / 4,566 heavy,
                            NH3+/COO- termini, heavy-atom-frozen H-only minimization) for
                            native 6CM9 control + all 10 allatom_clean frames + 10 post-NVT frames
                            (strictly apples-to-apples energy & interface comparison vs 6CM9).
  Suite 4 (clean6_neutral): Same unified 6-segment heavy-atom coordinates with neutral NH2/CT2
                            caps on all internal missing-loop breaks & truncated chain ends
                            (directly quantifies artificial charged-terminus electrostatic bias).

Optimized with 7 non-overlapping energy groups (giving Chain_K/P/R interface energies,
Box1_Flex5/Box2_W113 local energies, AND step-0 Fmax in a single steep nsteps=0 pass)
plus parallel ProcessPoolExecutor across frames.

Outputs under 10177/phase3/step1_2/:
  - gmx_energy_summary.json
  - energy_suite1_cg2at_asis.csv
  - energy_suite2_cg2at_post_nvt.csv
  - energy_suite3_clean6_charged.csv
  - energy_suite4_clean6_neutral.csv
  - energy_termini_bias_delta.csv
  - energy_pocket_sidechains.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

sys.path.insert(0, str(Path(__file__).resolve().parent / "repro"))
from paths import enforce_safe_write_targets, get_external_paths, get_repo_root, require_out_path_or_exit

REPO_ROOT = get_repo_root()
WORK_DIR = REPO_ROOT / "10177/local_backmap_RKP_cg130_pc2"
ALLATOM_DIR = WORK_DIR / "allatom_clean"
PDB_6CM9 = REPO_ROOT / "data_10177/6cm9_C3_rename_clean_centered.pdb"
FF_SRC = WORK_DIR / "frame_01_cg2at/FINAL/charmm36-jul2021.ff"
OUT_DIR: Optional[Path] = None
GMX_WORK: Optional[Path] = None
GMX_BIN = str(get_external_paths(REPO_ROOT)["gmx_safe"])
MAX_WORKERS = int(os.environ.get("GMX_PY_WORKERS", "8"))

TRUE_SEGMENTS = [
    ("A", "K", 4, 16, True, True),     # truncated N, truncated C
    ("B", "P", 2, 138, False, True),   # near-true N (keep NH3+), internal gap C (139-145)
    ("C", "P", 146, 423, True, False), # internal gap N (139-145), true C (keep COO-)
    ("D", "R", 6, 26, True, True),     # truncated N, internal gap C (27-63)
    ("E", "R", 64, 148, True, True),   # internal gap N (27-63), internal gap C (149-179)
    ("F", "R", 180, 204, True, False), # internal gap N (149-179), true C (keep COO-)
]

BOX1_FLEX5 = {("K", 8), ("R", 68), ("R", 115), ("P", 410), ("P", 411)}
BOX2_W113 = {("R", 113)}

# 7 mutually exclusive energy groups that partition K, P, R AND isolate Box1_Flex5 & Box2_W113
SUBGROUPS = ["K_Flex", "K_Rest", "P_Flex", "P_Rest", "R_Flex", "R_W113", "R_Rest"]
CHAIN_SUBGROUPS = {
    "K": ["K_Flex", "K_Rest"],
    "P": ["P_Flex", "P_Rest"],
    "R": ["R_Flex", "R_W113", "R_Rest"],
}
FLEX5_SUBGROUPS = ["K_Flex", "P_Flex", "R_Flex"]
W113_SUBGROUPS = ["R_W113"]
REST_NONPOCKET_SUBGROUPS = ["K_Rest", "P_Rest", "R_Rest"]

KJ_TO_KCAL = 1.0 / 4.184


def get_gmxlib() -> str:
    local_ff = Path(os.environ.get("GMX_LOCAL_FF_PARENT", str(GMX_WORK)))
    return str(local_ff)


def run_cmd(cmd: List[str], cwd: Path, stdin_text: Optional[str] = None) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["GMXLIB"] = get_gmxlib()
    env["GMX_MAXBACKUP"] = "-1"
    env["GMX_SAFE_NTOMP"] = "1"
    env["OMP_NUM_THREADS"] = "1"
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
            f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"CWD: {cwd}\nSTDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}"
        )
    return proc


def write_mdp_files(mdp_dir: Path):
    mdp_dir.mkdir(parents=True, exist_ok=True)
    # 1. Single-point CHARMM36 vacuum (steep nsteps=0 gives exact step-0 energy, ALL 7 energygrps, AND Fmax!)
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
energygrps               = {' '.join(SUBGROUPS)}
""")
    # 2. Single-point dielectric-screened interface energy (eps_r = 4.0, Reaction-Field eps_rf = 78.5)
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
    # 3. Single-point vac 3-group (for Suites 3 & 4)
    (mdp_dir / "sp_vac_3g.mdp").write_text("""integrator               = steep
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
energygrps               = Chain_K Chain_P Chain_R
""")
    # 4. Heavy-atom-restrained H-only minimization (for fair 6CM9 vs frames comparison)
    (mdp_dir / "em_honly.mdp").write_text("""define                   = -DPOSRES_HEAVY
integrator               = steep
nsteps                   = 400
emtol                    = 100.0
emstep                   = 0.002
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


def parse_xvg_terms(xvg: Path) -> Dict[str, float]:
    legends = []
    vals = None
    for line in xvg.read_text().splitlines():
        m = re.match(r'@\s+s(\d+)\s+legend\s+"([^"]+)"', line)
        if m:
            legends.append(m.group(2))
        elif line and not line.startswith(("#", "@")):
            parts = line.split()
            vals = [float(x) for x in parts[1:]]
            break
    if vals is None or len(legends) != len(vals):
        raise RuntimeError(f"Failed parsing XVG {xvg}: legends={len(legends)} vals={vals}")
    return dict(zip(legends, vals))


def extract_edr_terms(edr_path: Path, cwd: Path) -> Dict[str, float]:
    """Query gmx energy menu and extract all step-0 energy terms (in kJ/mol)."""
    xvg = cwd / (edr_path.stem + "_terms.xvg")
    if xvg.exists() and xvg.stat().st_size > 100:
        return parse_xvg_terms(xvg)
    env = {**os.environ, "GMXLIB": get_gmxlib(), "GMX_MAXBACKUP": "-1"}
    proc = subprocess.run(
        [GMX_BIN, "energy", "-f", str(edr_path)],
        cwd=str(cwd),
        input="0\n",
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    menu_text = proc.stdout + "\n" + proc.stderr
    # Include parentheses () so LJ-(SR) and Coulomb-(SR) are captured!
    pairs = re.findall(r"\b(\d+)\s+([A-Za-z0-9_.\-:()]+)", menu_text)
    term_map = {}
    for num_s, name in pairs:
        num = int(num_s)
        if 1 <= num <= 400 and name not in ("End", "Select", "select"):
            term_map[num] = name
    want_prefixes = (
        "Bond", "U-B", "Proper-Dih.", "Improper-Dih.", "CMAP-Dih.",
        "LJ-14", "Coulomb-14", "LJ-(SR)", "Coulomb-(SR)", "Coul.-recip.", "Potential",
        "Coul-SR:", "LJ-SR:",
    )
    sel_nums = [num for num, name in sorted(term_map.items()) if name.startswith(want_prefixes)]
    if not sel_nums:
        raise RuntimeError(f"Could not parse gmx energy menu from {edr_path}:\n{menu_text[-1000:]}")
    sel_input = "\n".join(str(n) for n in sel_nums) + "\n0\n"
    run_cmd([GMX_BIN, "energy", "-f", str(edr_path), "-o", str(xvg)], cwd=cwd, stdin_text=sel_input)
    return parse_xvg_terms(xvg)


def parse_fmax_from_log(log_path: Path) -> Tuple[Optional[float], Optional[int]]:
    txt = log_path.read_text()
    m = re.search(r"Maximum force\s*=\s*([0-9.eE+-]+)\s+on atom\s+(\d+)", txt)
    if m:
        return float(m.group(1)), int(m.group(2))
    return None, None


def write_ndx(ndx_path: Path, atom_res_list: List[Tuple[str, int]]):
    groups = {k: [] for k in ["System", "Chain_K", "Chain_P", "Chain_R"] + SUBGROUPS}
    for idx1, (ch, rid) in enumerate(atom_res_list, start=1):
        groups["System"].append(idx1)
        groups[f"Chain_{ch}"].append(idx1)
        if (ch, rid) in BOX1_FLEX5:
            groups[f"{ch}_Flex"].append(idx1)
        elif (ch, rid) in BOX2_W113:
            groups["R_W113"].append(idx1)
        else:
            groups[f"{ch}_Rest"].append(idx1)
    lines = []
    for gname, idxs in groups.items():
        lines.append(f"[ {gname} ]\n")
        for i in range(0, len(idxs), 15):
            lines.append(" ".join(str(x) for x in idxs[i:i + 15]) + "\n")
    ndx_path.write_text("".join(lines))


def sum_group_pair(edr: Dict[str, float], prefix: str, gset1: List[str], gset2: List[str]) -> float:
    total = 0.0
    same_set = (gset1 == gset2)
    seen = set()
    for a in gset1:
        for b in gset2:
            key_pair = tuple(sorted((a, b))) if same_set else (a, b)
            if same_set and key_pair in seen:
                continue
            seen.add(key_pair)
            k1 = f"{prefix}:{a}-{b}"
            k2 = f"{prefix}:{b}-{a}"
            if k1 in edr:
                total += edr[k1]
            elif k2 in edr:
                total += edr[k2]
    return round(total, 2)


def parse_itp_atom_metadata(fnum: int, orig_map: List[Tuple[str, int]]) -> List[Tuple[str, int, str, str]]:
    fdir = WORK_DIR / f"frame_{fnum:02d}_cg2at/FINAL"
    itps = sorted(fdir.glob("PROTEIN_[0-9].itp"))
    res_cursor = 0
    out = []
    for itp in itps:
        section = None
        local_res = []
        raw_atoms = []
        for line in itp.read_text().splitlines():
            ls = line.strip()
            if not ls or ls.startswith(";"):
                continue
            if ls.startswith("["):
                section = ls.strip("[] ").lower()
                continue
            if section == "atoms":
                p = ls.split()
                rnum = int(p[2])
                if not local_res or local_res[-1] != rnum:
                    local_res.append(rnum)
                raw_atoms.append((len(local_res) - 1, p[3], p[4]))
        res_slice = orig_map[res_cursor: res_cursor + len(local_res)]
        for lri, rn, an in raw_atoms:
            och, orid = res_slice[lri]
            out.append((och, orid, rn, an))
        res_cursor += len(local_res)
    return out


def strip_solvent_pdb(src_pdb: Path, dst_pdb: Path):
    skip = {"SOL", "HOH", "WAT", "TIP", "NA", "CL", "K", "MG", "ZN", "ION", "NA+", "CL-"}
    out = []
    for line in src_pdb.read_text().splitlines():
        if line.startswith("ATOM"):
            if line[17:20].strip() in skip:
                continue
            out.append(line + "\n")
        elif line.startswith("TER"):
            out.append(line + "\n")
    out.append("END\n")
    dst_pdb.write_text("".join(out))


def worker_cg2at_frame(args):
    suite_name, use_post_nvt, fnum, orig_map, mdp_dir = args
    flabel = f"frame_{fnum:02d}"
    run_dir = GMX_WORK / suite_name / flabel
    run_dir.mkdir(parents=True, exist_ok=True)
    src_final = WORK_DIR / f"{flabel}_cg2at/FINAL"

    for itp in src_final.glob("PROTEIN_[0-9].itp"):
        shutil.copy2(itp, run_dir / itp.name)
    top_txt = (src_final / "topol_final.top").read_text()
    top_txt = re.sub(
        r'#include\s+"[^"]*charmm36-jul2021\.ff/forcefield\.itp"',
        '#include "charmm36-jul2021.ff/forcefield.itp"',
        top_txt,
    )
    (run_dir / "topol.top").write_text(top_txt)

    src_pdb = (src_final / "final_cg2at_de_novo.pdb") if use_post_nvt else (ALLATOM_DIR / f"{flabel}_core_RKP_allatom.pdb")
    strip_solvent_pdb(src_pdb, run_dir / "prot.pdb")
    run_cmd([GMX_BIN, "editconf", "-f", "prot.pdb", "-o", "box.gro", "-box", "30", "30", "30", "-c"], cwd=run_dir)

    atom_meta = parse_itp_atom_metadata(fnum, orig_map)
    write_ndx(run_dir / "index.ndx", [(c, r) for c, r, _, _ in atom_meta])

    # 1) Combined 7-group vac single-point + Fmax
    run_cmd([GMX_BIN, "grompp", "-f", str(mdp_dir / "sp_vac_7g.mdp"), "-c", "box.gro", "-p", "topol.top", "-n", "index.ndx", "-o", "sp_vac.tpr", "-maxwarn", "2"], cwd=run_dir)
    run_cmd([GMX_BIN, "mdrun", "-s", "sp_vac.tpr", "-deffnm", "sp_vac"], cwd=run_dir)
    evac = extract_edr_terms(run_dir / "sp_vac.edr", run_dir)
    fmax_val, fmax_atom = parse_fmax_from_log(run_dir / "sp_vac.log")
    fmax_res_str = ""
    if fmax_atom is not None and 1 <= fmax_atom <= len(atom_meta):
        oc, orid, orn, oan = atom_meta[fmax_atom - 1]
        fmax_res_str = f"{oc}:{orn}{orid}:{oan}"

    # 2) 3-group screened RF (eps_r=4, RF=78.5)
    run_cmd([GMX_BIN, "grompp", "-f", str(mdp_dir / "sp_rf_3g.mdp"), "-c", "box.gro", "-p", "topol.top", "-n", "index.ndx", "-o", "sp_rf.tpr", "-maxwarn", "2"], cwd=run_dir)
    run_cmd([GMX_BIN, "mdrun", "-s", "sp_rf.tpr", "-deffnm", "sp_rf"], cwd=run_dir)
    erf = extract_edr_terms(run_dir / "sp_rf.edr", run_dir)

    def g(d, k):
        return round(d.get(k, 0.0), 2)

    pr_lj = sum_group_pair(evac, "LJ-SR", CHAIN_SUBGROUPS["P"], CHAIN_SUBGROUPS["R"])
    pr_c_vac = sum_group_pair(evac, "Coul-SR", CHAIN_SUBGROUPS["P"], CHAIN_SUBGROUPS["R"])
    kr_lj = sum_group_pair(evac, "LJ-SR", CHAIN_SUBGROUPS["K"], CHAIN_SUBGROUPS["R"])
    kr_c_vac = sum_group_pair(evac, "Coul-SR", CHAIN_SUBGROUPS["K"], CHAIN_SUBGROUPS["R"])
    kp_lj = sum_group_pair(evac, "LJ-SR", CHAIN_SUBGROUPS["K"], CHAIN_SUBGROUPS["P"])
    kp_c_vac = sum_group_pair(evac, "Coul-SR", CHAIN_SUBGROUPS["K"], CHAIN_SUBGROUPS["P"])

    pr_c_rf = round(erf.get("Coul-SR:Chain_P-Chain_R", erf.get("Coul-SR:Chain_R-Chain_P", 0.0)), 2)
    kr_c_rf = round(erf.get("Coul-SR:Chain_K-Chain_R", erf.get("Coul-SR:Chain_R-Chain_K", 0.0)), 2)
    kp_c_rf = round(erf.get("Coul-SR:Chain_K-Chain_P", erf.get("Coul-SR:Chain_P-Chain_K", 0.0)), 2)

    bonded_sum = round(
        evac.get("Bond", 0.0) + evac.get("U-B", 0.0) + evac.get("Proper Dih.", 0.0)
        + evac.get("Improper Dih.", 0.0) + evac.get("CMAP Dih.", 0.0), 2
    )

    row = {
        "suite": suite_name,
        "frame": flabel,
        "n_atoms": len(atom_meta),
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
        "Fmax_kJ_mol_nm": round(fmax_val, 1) if fmax_val is not None else None,
        "Fmax_atom": fmax_res_str,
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
    }

    # Pocket sidechains interaction with Rest + W113
    env_for_flex5 = REST_NONPOCKET_SUBGROUPS + W113_SUBGROUPS
    env_for_w113 = REST_NONPOCKET_SUBGROUPS + FLEX5_SUBGROUPS
    pkt = {
        "suite": suite_name,
        "frame": flabel,
        "Box1_Flex5_env_LJ_kJ": sum_group_pair(evac, "LJ-SR", FLEX5_SUBGROUPS, env_for_flex5),
        "Box1_Flex5_env_Coul_kJ": sum_group_pair(evac, "Coul-SR", FLEX5_SUBGROUPS, env_for_flex5),
        "Box1_Flex5_self_LJ_kJ": sum_group_pair(evac, "LJ-SR", FLEX5_SUBGROUPS, FLEX5_SUBGROUPS),
        "Box1_Flex5_self_Coul_kJ": sum_group_pair(evac, "Coul-SR", FLEX5_SUBGROUPS, FLEX5_SUBGROUPS),
        "Box2_W113_env_LJ_kJ": sum_group_pair(evac, "LJ-SR", W113_SUBGROUPS, env_for_w113),
        "Box2_W113_env_Coul_kJ": sum_group_pair(evac, "Coul-SR", W113_SUBGROUPS, env_for_w113),
        "R_Flex_env_LJ_kJ": sum_group_pair(evac, "LJ-SR", ["R_Flex"], [g for g in SUBGROUPS if g != "R_Flex"]),
        "P_Flex_env_LJ_kJ": sum_group_pair(evac, "LJ-SR", ["P_Flex"], [g for g in SUBGROUPS if g != "P_Flex"]),
        "K_Flex_env_LJ_kJ": sum_group_pair(evac, "LJ-SR", ["K_Flex"], [g for g in SUBGROUPS if g != "K_Flex"]),
    }
    print(f"  [done] {suite_name}/{flabel}: Epot={row['Potential_kJ']:.0f} kJ/mol, PR_RF={row['PR_Tot_RF_kcal']:.1f} kcal/mol, Fmax={row['Fmax_kJ_mol_nm']}", flush=True)
    return fnum, row, pkt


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


def write_clean6_heavy_pdb(src_pdb: Path, dst_pdb: Path, is_6cm9: bool, rebuilt_r64: Optional[Dict[str, np.ndarray]], is_cg2at_final: bool, orig_map: Optional[List[Tuple[str, int]]], add_ace_nme: bool = False):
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
            xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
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
            xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            res_atoms.setdefault((och, orid), (rn, []))[1].append((an, xyz))

    if is_6cm9 and rebuilt_r64 is not None:
        rn, alist = res_atoms[("R", 64)]
        existing = {a for a, _ in alist}
        for an in ("CG", "CD", "OE1", "OE2"):
            if an not in existing:
                alist.append((an, rebuilt_r64[an]))

    lines = []
    serial = 1
    for seg_ch, orig_ch, rs, re_end, cap_n, cap_c in TRUE_SEGMENTS:
        if add_ace_nme and cap_n:
            first_dict = dict(res_atoms[(orig_ch, rs)][1])
            for an, (x, y, z) in build_ace_atoms(first_dict):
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
        if add_ace_nme and cap_c:
            last_dict = dict(res_atoms[(orig_ch, re_end)][1])
            for an, (x, y, z) in build_nme_atoms(last_dict):
                an_fmt = f" {an:<3s}" if len(an) < 4 else f"{an:<4s}"
                lines.append(
                    f"ATOM  {serial:5d} {an_fmt} NME {seg_ch}{re_end + 1:4d}    "
                    f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           {an[0]}\n"
                )
                serial += 1
        lines.append("TER\n")
    lines.append("END\n")
    dst_pdb.write_text("".join(lines))


def build_heavy_posre_itps(run_dir: Path, is_6cm9: bool = False):
    for itp in sorted(run_dir.glob("topol_Protein_chain_*.itp")):
        seg_letter = itp.stem.split("_")[-1]
        posre_name = f"posre_heavy_{seg_letter}.itp"
        posre_lines = ["[ position_restraints ]\n", "; ai funct fcx fcy fcz\n"]
        in_atoms = False
        for line in itp.read_text().splitlines():
            ls = line.strip()
            if not ls or ls.startswith(";"):
                continue
            if ls.startswith("["):
                in_atoms = (ls.strip("[] ").lower() == "atoms")
                continue
            if in_atoms:
                p = ls.split()
                ai = int(p[0])
                rnum = int(p[2])
                rname = p[3]
                aname = p[4]
                mass = float(p[7]) if len(p) >= 8 else (1.0 if aname.startswith("H") else 12.0)
                if mass < 2.0:
                    continue
                if rname in ("ACE", "NME"):
                    continue  # allow newly placed ACE/NME caps to relax locally
                if is_6cm9 and seg_letter == "E" and rnum == 64 and aname in ("CG", "CD", "OE1", "OE2"):
                    continue
                posre_lines.append(f"{ai:6d}     1  1000000  1000000  1000000\n")
        (run_dir / posre_name).write_text("".join(posre_lines))
        txt = itp.read_text()
        if "POSRES_HEAVY" not in txt:
            txt += f'\n#ifdef POSRES_HEAVY\n#include "{posre_name}"\n#endif\n'
            itp.write_text(txt)


def parse_clean6_atom_res(run_dir: Path) -> List[Tuple[str, int]]:
    seg_to_kpr = {s[0]: s[1] for s in TRUE_SEGMENTS}
    top_txt = (run_dir / "topol.top").read_text()
    itps = re.findall(r'#include\s+"(topol_Protein_chain_([A-F])\.itp)"', top_txt)
    out = []
    for fname, seg_let in itps:
        orig_ch = seg_to_kpr[seg_let]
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
                out.append((orig_ch, int(p[2])))
    return out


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


def worker_clean6_target(args):
    order_idx, suite_name, neutral_breaks, label, src_pdb, is_6cm9, is_post, mdp_dir, rebuilt_r64, orig_map, ter_stdin = args
    run_dir = GMX_WORK / suite_name / label
    run_dir.mkdir(parents=True, exist_ok=True)
    cached_vac = run_dir / "sp_vac_terms.xvg"
    cached_rf = run_dir / "sp_rf_terms.xvg"
    if cached_vac.exists() and cached_rf.exists() and (run_dir / "sp_vac.log").exists() and (run_dir / "topol.top").exists():
        atom_res = parse_clean6_atom_res(run_dir)
        evac = parse_xvg_terms(cached_vac)
        erf = parse_xvg_terms(cached_rf)
        fmax_val, _ = parse_fmax_from_log(run_dir / "sp_vac.log")
    else:
        write_clean6_heavy_pdb(src_pdb, run_dir / "clean6_heavy.pdb", is_6cm9, rebuilt_r64, is_post, orig_map, add_ace_nme=neutral_breaks)

        cmd = [GMX_BIN, "pdb2gmx", "-f", "clean6_heavy.pdb", "-o", "init.gro", "-p", "topol.top", "-ff", "charmm36-jul2021", "-water", "none", "-ignh"]
        if neutral_breaks:
            cmd.append("-ter")
            run_cmd(cmd, cwd=run_dir, stdin_text=ter_stdin)
        else:
            run_cmd(cmd, cwd=run_dir)

        run_cmd([GMX_BIN, "editconf", "-f", "init.gro", "-o", "box.gro", "-box", "30", "30", "30", "-c"], cwd=run_dir)
        build_heavy_posre_itps(run_dir, is_6cm9=is_6cm9)

        run_cmd([GMX_BIN, "grompp", "-f", str(mdp_dir / "em_honly.mdp"), "-c", "box.gro", "-r", "box.gro", "-p", "topol.top", "-o", "em_honly.tpr", "-maxwarn", "3"], cwd=run_dir)
        run_cmd([GMX_BIN, "mdrun", "-s", "em_honly.tpr", "-deffnm", "em_honly"], cwd=run_dir)

        atom_res = parse_clean6_atom_res(run_dir)
        write_ndx(run_dir / "index.ndx", atom_res)

        run_cmd([GMX_BIN, "grompp", "-f", str(mdp_dir / "sp_vac_3g.mdp"), "-c", "em_honly.gro", "-p", "topol.top", "-n", "index.ndx", "-o", "sp_vac.tpr", "-maxwarn", "2"], cwd=run_dir)
        run_cmd([GMX_BIN, "mdrun", "-s", "sp_vac.tpr", "-deffnm", "sp_vac"], cwd=run_dir)
        evac = extract_edr_terms(run_dir / "sp_vac.edr", run_dir)
        fmax_val, _ = parse_fmax_from_log(run_dir / "sp_vac.log")

        run_cmd([GMX_BIN, "grompp", "-f", str(mdp_dir / "sp_rf_3g.mdp"), "-c", "em_honly.gro", "-p", "topol.top", "-n", "index.ndx", "-o", "sp_rf.tpr", "-maxwarn", "2"], cwd=run_dir)
        run_cmd([GMX_BIN, "mdrun", "-s", "sp_rf.tpr", "-deffnm", "sp_rf"], cwd=run_dir)
        erf = extract_edr_terms(run_dir / "sp_rf.edr", run_dir)

    def g(d, k):
        return round(d.get(k, 0.0), 2)

    def pair_e(d, g1, g2):
        lj = d.get(f"LJ-SR:{g1}-{g2}", d.get(f"LJ-SR:{g2}-{g1}", 0.0))
        co = d.get(f"Coul-SR:{g1}-{g2}", d.get(f"Coul-SR:{g2}-{g1}", 0.0))
        return round(lj, 2), round(co, 2), round(lj + co, 2)

    pr_lj, pr_c_vac, pr_tot_vac = pair_e(evac, "Chain_P", "Chain_R")
    kr_lj, kr_c_vac, kr_tot_vac = pair_e(evac, "Chain_K", "Chain_R")
    kp_lj, kp_c_vac, kp_tot_vac = pair_e(evac, "Chain_K", "Chain_P")

    _, pr_c_rf, pr_tot_rf = pair_e(erf, "Chain_P", "Chain_R")
    _, kr_c_rf, kr_tot_rf = pair_e(erf, "Chain_K", "Chain_R")
    _, kp_c_rf, kp_tot_rf = pair_e(erf, "Chain_K", "Chain_P")

    bonded_sum = round(
        evac.get("Bond", 0.0) + evac.get("U-B", 0.0) + evac.get("Proper Dih.", 0.0)
        + evac.get("Improper Dih.", 0.0) + evac.get("CMAP Dih.", 0.0), 2
    )
    row = {
        "suite": suite_name,
        "frame": label,
        "n_atoms": len(atom_res),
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
        "Fmax_kJ_mol_nm": round(fmax_val, 1) if fmax_val is not None else None,
        "PR_LJ_kJ": pr_lj,
        "PR_Coul_vac_kJ": pr_c_vac,
        "PR_Tot_vac_kJ": pr_tot_vac,
        "PR_Coul_RF_kJ": pr_c_rf,
        "PR_Tot_RF_kJ": pr_tot_rf,
        "PR_Tot_RF_kcal": round(pr_tot_rf * KJ_TO_KCAL, 2),
        "KR_LJ_kJ": kr_lj,
        "KR_Coul_vac_kJ": kr_c_vac,
        "KR_Tot_vac_kJ": kr_tot_vac,
        "KR_Coul_RF_kJ": kr_c_rf,
        "KR_Tot_RF_kJ": kr_tot_rf,
        "KR_Tot_RF_kcal": round(kr_tot_rf * KJ_TO_KCAL, 2),
        "KP_LJ_kJ": kp_lj,
        "KP_Coul_vac_kJ": kp_c_vac,
        "KP_Tot_vac_kJ": kp_tot_vac,
        "KP_Coul_RF_kJ": kp_c_rf,
        "KP_Tot_RF_kJ": kp_tot_rf,
        "KP_Tot_RF_kcal": round(kp_tot_rf * KJ_TO_KCAL, 2),
    }
    print(f"  [done] {suite_name}/{label}: Epot={row['Potential_kJ']:.0f} kJ/mol, Bond={row['Bond_kJ']:.0f}, PR_RF={row['PR_Tot_RF_kcal']:.1f} kcal/mol", flush=True)
    return order_idx, row


def write_csv(path: Path, rows: List[dict]):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    global REPO_ROOT, WORK_DIR, ALLATOM_DIR, PDB_6CM9, FF_SRC, OUT_DIR, GMX_WORK, GMX_BIN
    parser = argparse.ArgumentParser(description="Phase 3 Step 1.2 CHARMM36 GROMACS energy audit (guarded)")
    parser.add_argument("--out-dir", default=None, help="Required isolated output directory (protected default disabled)")
    parser.add_argument("--repo-root", default=None, help="Repository root override")
    args = parser.parse_args()

    repo_root = get_repo_root(args.repo_root)
    out_dir = require_out_path_or_exit(args.out_dir, "--out-dir", "phase3_step1_2_gmx_energy.py")
    gmx_work = out_dir / "gmx_work"
    mdp_dir_plan = gmx_work / "mdp"
    enforce_safe_write_targets(
        [
            out_dir,
            gmx_work,
            gmx_work / "charmm36-jul2021.ff",
            mdp_dir_plan,
            mdp_dir_plan / "sp_vac_7g.mdp",
            mdp_dir_plan / "sp_rf_3g.mdp",
            mdp_dir_plan / "sp_vac_3g.mdp",
            mdp_dir_plan / "em_honly.mdp",
            gmx_work / "suite1",
            gmx_work / "suite2",
            gmx_work / "suite3",
            gmx_work / "suite4",
            out_dir / "energy_suite1_cg2at_asis.csv",
            out_dir / "energy_suite2_cg2at_post_nvt.csv",
            out_dir / "energy_suite3_clean6_charged.csv",
            out_dir / "energy_suite4_clean6_neutral.csv",
            out_dir / "energy_termini_bias_delta.csv",
            out_dir / "energy_pocket_sidechains.csv",
            out_dir / "gmx_energy_summary.json",
        ],
        repo_root=repo_root,
    )
    if np is None:
        sys.exit("ERROR: numpy is required to execute phase3_step1_2_gmx_energy.py")

    REPO_ROOT = repo_root
    WORK_DIR = REPO_ROOT / "10177/local_backmap_RKP_cg130_pc2"
    ALLATOM_DIR = WORK_DIR / "allatom_clean"
    PDB_6CM9 = REPO_ROOT / "data_10177/6cm9_C3_rename_clean_centered.pdb"
    FF_SRC = WORK_DIR / "frame_01_cg2at/FINAL/charmm36-jul2021.ff"
    OUT_DIR = out_dir
    GMX_WORK = gmx_work
    GMX_BIN = str(get_external_paths(REPO_ROOT)["gmx_safe"])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    GMX_WORK.mkdir(parents=True, exist_ok=True)
    ff_dst = GMX_WORK / "charmm36-jul2021.ff"
    if not ff_dst.exists():
        os.symlink(FF_SRC, ff_dst)

    mdp_dir = GMX_WORK / "mdp"
    write_mdp_files(mdp_dir)

    seg_meta = json.loads((WORK_DIR / "segment_map.json").read_text())
    orig_map = []
    for s in seg_meta["frames"][0]["segments"]:
        for r in range(s["orig_res_start"], s["orig_res_end"] + 1):
            orig_map.append((s["orig_chain_id"], r))

    rebuilt_r64 = rebuild_6cm9_glu64_atoms(PDB_6CM9, ALLATOM_DIR / "frame_02_core_RKP_allatom.pdb")

    print(f"=== Running 4 CHARMM36 Energy Suites with {MAX_WORKERS} parallel workers (GMXLIB={get_gmxlib()}) ===", flush=True)

    # Suite 1 & Suite 2 (reuse CSV if already completed!)
    s1_csv = OUT_DIR / "energy_suite1_cg2at_asis.csv"
    s2_csv = OUT_DIR / "energy_suite2_cg2at_post_nvt.csv"
    pkt_csv = OUT_DIR / "energy_pocket_sidechains.csv"
    if s1_csv.exists() and s2_csv.exists() and pkt_csv.exists():
        print("  [cache] Reusing completed Suite 1 & Suite 2 CSVs.", flush=True)
        with open(s1_csv) as f:
            s1_rows = list(csv.DictReader(f))
        with open(s2_csv) as f:
            s2_rows = list(csv.DictReader(f))
        with open(pkt_csv) as f:
            pkt_all = list(csv.DictReader(f))
        s1_pkt = [r for r in pkt_all if r["suite"] == "cg2at_asis"]
        s2_pkt = [r for r in pkt_all if r["suite"] == "cg2at_post_nvt"]
    else:
        tasks_12 = (
            [("cg2at_asis", False, fnum, orig_map, mdp_dir) for fnum in range(1, 11)]
            + [("cg2at_post_nvt", True, fnum, orig_map, mdp_dir) for fnum in range(1, 11)]
        )
        s1_res, s2_res = {}, {}
        with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futs = [ex.submit(worker_cg2at_frame, t) for t in tasks_12]
            for fut in as_completed(futs):
                fnum, row, pkt = fut.result()
                if row["suite"] == "cg2at_asis":
                    s1_res[fnum] = (row, pkt)
                else:
                    s2_res[fnum] = (row, pkt)

        s1_rows = [s1_res[i][0] for i in range(1, 11)]
        s1_pkt = [s1_res[i][1] for i in range(1, 11)]
        s2_rows = [s2_res[i][0] for i in range(1, 11)]
        s2_pkt = [s2_res[i][1] for i in range(1, 11)]
        write_csv(s1_csv, s1_rows)
        write_csv(s2_csv, s2_rows)
        write_csv(pkt_csv, s1_pkt + s2_pkt)

    # Discover ACE/NME neutral termini choices once
    probe_dir = GMX_WORK / "probe_ter"
    probe_dir.mkdir(parents=True, exist_ok=True)
    write_clean6_heavy_pdb(PDB_6CM9, probe_dir / "clean6_heavy_acemne.pdb", True, rebuilt_r64, False, orig_map, add_ace_nme=True)
    ter_stdin = discover_neutral_ter_choices(probe_dir, probe_dir / "clean6_heavy_acemne.pdb")

    # Suite 3 (21 targets: 6CM9 + 10 allatom_clean + 10 postNVT) + Suite 4 (11 targets: 6CM9 + 10 allatom_clean)
    targets_s3 = [("6CM9_ref", PDB_6CM9, True, False)]
    for fnum in range(1, 11):
        targets_s3.append((f"frame_{fnum:02d}", ALLATOM_DIR / f"frame_{fnum:02d}_core_RKP_allatom.pdb", False, False))
    for fnum in range(1, 11):
        targets_s3.append((f"frame_{fnum:02d}_postNVT", WORK_DIR / f"frame_{fnum:02d}_cg2at/FINAL/final_cg2at_de_novo.pdb", False, True))

    targets_s4 = targets_s3[:11]

    tasks_34 = []
    for idx, (lbl, sp, is6, isp) in enumerate(targets_s3):
        tasks_34.append((idx, "clean6_charged", False, lbl, sp, is6, isp, mdp_dir, rebuilt_r64, orig_map, None))
    for idx, (lbl, sp, is6, isp) in enumerate(targets_s4):
        tasks_34.append((idx, "clean6_neutral", True, lbl, sp, is6, isp, mdp_dir, rebuilt_r64, orig_map, ter_stdin))

    s3_res, s4_res = {}, {}
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = [ex.submit(worker_clean6_target, t) for t in tasks_34]
        for fut in as_completed(futs):
            idx, row = fut.result()
            if row["suite"] == "clean6_charged":
                s3_res[idx] = row
            else:
                s4_res[idx] = row

    s3_rows = [s3_res[i] for i in range(len(targets_s3))]
    s4_rows = [s4_res[i] for i in range(len(targets_s4))]
    write_csv(OUT_DIR / "energy_suite3_clean6_charged.csv", s3_rows)
    write_csv(OUT_DIR / "energy_suite4_clean6_neutral.csv", s4_rows)

    # Compute exact termini electrostatic bias Delta = Charged - Neutral
    s3_by_f = {r["frame"]: r for r in s3_rows}
    delta_rows = []
    for r4 in s4_rows:
        fr = r4["frame"]
        r3 = s3_by_f[fr]
        delta_rows.append({
            "frame": fr,
            "PR_Coul_vac_charged_kJ": r3["PR_Coul_vac_kJ"],
            "PR_Coul_vac_neutral_kJ": r4["PR_Coul_vac_kJ"],
            "dPR_Coul_vac_kJ": round(r3["PR_Coul_vac_kJ"] - r4["PR_Coul_vac_kJ"], 2),
            "PR_Coul_RF_charged_kJ": r3["PR_Coul_RF_kJ"],
            "PR_Coul_RF_neutral_kJ": r4["PR_Coul_RF_kJ"],
            "dPR_Coul_RF_kJ": round(r3["PR_Coul_RF_kJ"] - r4["PR_Coul_RF_kJ"], 2),
            "KR_Coul_vac_charged_kJ": r3["KR_Coul_vac_kJ"],
            "KR_Coul_vac_neutral_kJ": r4["KR_Coul_vac_kJ"],
            "dKR_Coul_vac_kJ": round(r3["KR_Coul_vac_kJ"] - r4["KR_Coul_vac_kJ"], 2),
            "KR_Coul_RF_charged_kJ": r3["KR_Coul_RF_kJ"],
            "KR_Coul_RF_neutral_kJ": r4["KR_Coul_RF_kJ"],
            "dKR_Coul_RF_kJ": round(r3["KR_Coul_RF_kJ"] - r4["KR_Coul_RF_kJ"], 2),
            "KP_Coul_vac_charged_kJ": r3["KP_Coul_vac_kJ"],
            "KP_Coul_vac_neutral_kJ": r4["KP_Coul_vac_kJ"],
            "dKP_Coul_vac_kJ": round(r3["KP_Coul_vac_kJ"] - r4["KP_Coul_vac_kJ"], 2),
            "KP_Coul_RF_charged_kJ": r3["KP_Coul_RF_kJ"],
            "KP_Coul_RF_neutral_kJ": r4["KP_Coul_RF_kJ"],
            "dKP_Coul_RF_kJ": round(r3["KP_Coul_RF_kJ"] - r4["KP_Coul_RF_kJ"], 2),
        })
    write_csv(OUT_DIR / "energy_termini_bias_delta.csv", delta_rows)

    summary = {
        "units": "kJ/mol (interface RF totals also provided in kcal/mol; 1 kcal = 4.184 kJ)",
        "forcefield": "CHARMM36-jul2021 (GROMACS 2026.0)",
        "suite1_cg2at_asis": s1_rows,
        "suite2_cg2at_post_nvt": s2_rows,
        "suite3_clean6_charged": s3_rows,
        "suite4_clean6_neutral": s4_rows,
        "termini_bias_delta": delta_rows,
        "pocket_sidechains": s1_pkt + s2_pkt,
    }
    (OUT_DIR / "gmx_energy_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== DONE: All 4 CHARMM36 energy suites completed cleanly! ===", flush=True)


if __name__ == "__main__":
    main()
