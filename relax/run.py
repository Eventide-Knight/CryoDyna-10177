"""Rebuild the historical capped system, then optionally run the 150 ps protocol."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import structure as model

ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((ROOT / "manifest.json").read_text())
GMX_BIN = os.environ.get("GMX", "gmx")


def verify(path, expected):
    # Normalize line endings for text files obtained on Windows.
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Wrong version or changed contents: {path}")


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
    env["OMP_NUM_THREADS"] = str(ntomp)
    if args[0] == "mdrun":
        args = args + ["-pin", "off"]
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
    with (cwd / "commands.log").open("a") as log:
        print(cmd, proc.stdout, proc.stderr, file=log)
    if proc.returncode != 0:
        raise RuntimeError(
            f"GROMACS failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"CWD: {cwd}\nSTDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
        )
    return proc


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
        pts = model.parse_pdb_coords(pdb_p)
        if len(pts) != len(atom_meta):
            raise ValueError("Protein atom count mismatch")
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


def prepare(label, folder, reference=None):
    meta = MANIFEST["targets"][label]
    is_ref = label == "6CM9_ref"
    if is_ref and not reference:
        raise ValueError("6CM9_ref requires the separately supplied KPR reference")
    src = Path(reference) if is_ref else ROOT / "inputs" / (label + ".pdb")
    verify(src, meta["input_sha256"])
    order = [(ch, r) for _, ch, a, b, _, _ in model.TRUE_SEGMENTS for r in range(a, b+1)]
    raw = label == "frame_09_preNVT"
    if set(model.parse_input_ca_map(src, raw, order)) != set(order):
        raise ValueError("Unexpected residue mapping")
    rebuilt = None
    if is_ref:
        tpl = ROOT / "inputs/frame_02.pdb"
        verify(tpl, MANIFEST["targets"]["frame_02"]["input_sha256"])
        rebuilt = model.rebuild_6cm9_glu64_atoms(src, tpl)
    for name, digest in MANIFEST["parameters"].items():
        verify(ROOT / "mdp" / name, digest)
    folder.mkdir(parents=True, exist_ok=False)
    dest = folder / "clean6_acemne.pdb"
    model.write_clean6_acemne_clashfree_pdb(src, dest, is_ref, rebuilt, raw, order)
    verify(dest, meta["prepared_sha256"])
    print(label, meta["stage"], "prepared coordinates verified", flush=True)
    return src, raw, order


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["prepare", "topology", "run"])
    ap.add_argument("--target", choices=list(MANIFEST["targets"]), default="frame_02")
    ap.add_argument("--reference", type=Path, help="Optional exact local KPR reference")
    ap.add_argument("--out", type=Path, required=True, help="New directory only")
    ap.add_argument("--ff", type=Path, help="Path to charmm36-jul2021.ff")
    ap.add_argument("--ntomp", type=int, default=4)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    label = args.target
    run_dir = args.out.absolute()
    if args.ntomp < 1 or run_dir.exists() or run_dir.is_symlink():
        ap.error("Use positive threads and a fresh output directory")
    if args.mode != "prepare":
        if not args.ff or args.ff.name != "charmm36-jul2021.ff":
            ap.error("--ff must point to charmm36-jul2021.ff")
        if not shutil.which(GMX_BIN):
            ap.error("Set GMX to the absolute path to gmx, or put gmx on PATH")
        for name, digest in MANIFEST["forcefield"].items():
            verify(args.ff / name, digest)
        gmxlib = str(args.ff.absolute().parent)
    t0 = time.time()
    src_pdb, is_cg2at_raw, orig_map = prepare(label, run_dir, args.reference)
    if args.mode == "prepare":
        return
    mdp_dir = ROOT / "mdp"
    ter_stdin = model.discover_neutral_ter_choices(run_dir, run_dir / "clean6_acemne.pdb")
    run_gmx(
        ["pdb2gmx", "-f", "clean6_acemne.pdb", "-o", "init.gro", "-p", "topol.top",
         "-ff", "charmm36-jul2021", "-water", "tip3p", "-ignh", "-ter"],
        cwd=run_dir, gmxlib=gmxlib, ntomp=1, stdin_text=ter_stdin,
    )
    shutil.copy2(run_dir / "topol.top", run_dir / "topol_prot.top")
    model.build_relax_posre_itps(run_dir)
    atom_meta = model.parse_clean6_atom_meta(run_dir)
    n_prot_atoms = len(atom_meta)
    caps = {(s, name) for _, _, name, _, s in atom_meta if name in ("ACE", "NME")}
    expected = {(s, name) for s, _, _, _, n, c in model.TRUE_SEGMENTS
                for name, keep in (("ACE", n), ("NME", c)) if keep}
    if n_prot_atoms != 9151 or caps != expected or len({a[-1] for a in atom_meta}) != 6:
        raise ValueError("Unexpected protein topology")
    print(f"Topology verified: {n_prot_atoms} atoms, 6 segments, {len(caps)} caps", flush=True)
    if args.mode == "topology":
        return

    # Pre-solvation minimization
    run_gmx(["editconf", "-f", "init.gro", "-o", "init_bigbox.gro", "-box", "30", "30", "30", "-c"],
            cwd=run_dir, gmxlib=gmxlib, ntomp=1)
    run_gmx(["grompp", "-f", str(mdp_dir / "em_repair.mdp"), "-c", "init_bigbox.gro",
             "-r", "init_bigbox.gro", "-p", "topol_prot.top", "-o", "em_repair.tpr", "-maxwarn", "3"],
            cwd=run_dir, gmxlib=gmxlib, ntomp=1)
    run_gmx(["mdrun", "-s", "em_repair.tpr", "-deffnm", "em_repair", "-nb", "cpu", "-ntmpi", "1", "-ntomp", str(args.ntomp)],
            cwd=run_dir, gmxlib=gmxlib, ntomp=args.ntomp)
    rep_fmax, _ = model.parse_fmax_from_log(run_dir / "em_repair.log")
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

    # 4. Stage 1: Solvated EM (CPU)
    run_gmx(["grompp", "-f", str(mdp_dir / "em_solv.mdp"), "-c", "solv_ions.gro",
             "-r", "solv_ions.gro", "-p", "topol.top", "-o", "em_solv.tpr", "-maxwarn", "3"],
            cwd=run_dir, gmxlib=gmxlib, ntomp=1)
    run_gmx(["mdrun", "-s", "em_solv.tpr", "-deffnm", "em_solv", "-nb", "cpu", "-ntmpi", "1", "-ntomp", str(args.ntomp)],
            cwd=run_dir, gmxlib=gmxlib, ntomp=args.ntomp)
    ems_fmax, _ = model.parse_fmax_from_log(run_dir / "em_solv.log")
    if ems_fmax is None or not np.isfinite(ems_fmax) or ems_fmax > 5e4:
        raise RuntimeError(f"Stage 1 em_solv failed to reach finite force (Fmax={ems_fmax}) for {label}!")
    print(f"  [Stage 1] Solvated EM done: Fmax={ems_fmax} kJ/mol/nm ({time.time()-t0:.1f}s)", flush=True)

    # 5. Stage 2: Solvated NVT 50 ps (GPU)
    gpu_flags = ["-nb", "gpu", "-pme", "gpu"] if not args.cpu else ["-nb", "cpu"]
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
    # 7. Stage 4: Water-quenched Final EM (CPU)
    run_gmx(["grompp", "-f", str(mdp_dir / "em_final.mdp"), "-c", "npt.gro",
             "-r", "solv_ions.gro", "-p", "topol.top", "-o", "em_final.tpr", "-maxwarn", "3"],
            cwd=run_dir, gmxlib=gmxlib, ntomp=1)
    run_gmx(["mdrun", "-s", "em_final.tpr", "-deffnm", "em_final", "-nb", "cpu", "-ntmpi", "1", "-ntomp", str(args.ntomp)],
            cwd=run_dir, gmxlib=gmxlib, ntomp=args.ntomp)
    emf_fmax, _ = model.parse_fmax_from_log(run_dir / "em_final.log")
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
    in_ca_map = model.parse_input_ca_map(src_pdb, is_cg2at_raw, orig_map)
    rel_pts = model.parse_pdb_coords(run_dir / "prot_final_whole.pdb")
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
    Rmat, cm, ct = model.kabsch_transform(p_ca_arr, q_ca_arr)
    aligned_xyz = (rel_xyz - cm) @ Rmat.T + ct

    ca_diffs = np.linalg.norm(((p_ca_arr - cm) @ Rmat.T + ct) - q_ca_arr, axis=1)
    core_mask = np.array([k not in model.BREAK_FLANK_RES for k in ca_keys], dtype=bool)
    ca_rmsd_all = float(np.sqrt(np.mean(ca_diffs ** 2)))
    ca_rmsd_core = float(np.sqrt(np.mean(ca_diffs[core_mask] ** 2)))
    ca_max_all = float(np.max(ca_diffs))
    ca_max_core = float(np.max(ca_diffs[core_mask]))
    ca_max_res = f"{ca_keys[int(np.argmax(ca_diffs))][0]}:{ca_keys[int(np.argmax(ca_diffs))][1]}"

    dst_acemne = run_dir / f"{label}_relaxed_acemne.pdb"
    dst_kpr559 = run_dir / f"{label}_relaxed_kpr559.pdb"
    model.write_aligned_pdbs(atom_meta, aligned_xyz, dst_acemne, dst_kpr559)
    if emf_fmax is None or not np.isfinite(emf_fmax):
        raise ValueError("Missing finite final force")
    em_log = (run_dir / "em_final.log").read_text()
    qc = model.stereochemistry(dst_acemne)
    result = dict(frame=label, protein_atoms=n_prot_atoms, em_final_fmax=emf_fmax,
                  em_converged=emf_fmax < 200 and "converged to Fmax < 200" in em_log
                  and "did not converge" not in em_log,
                  ca_rmsd_vs_input_all_A=ca_rmsd_all, ca_rmsd_vs_input_core_A=ca_rmsd_core,
                  max_displacement_A=ca_max_all, max_core_displacement_A=ca_max_core,
                  max_displacement_residue=ca_max_res, pbc_error_A=pbc_err,
                  counts={k: len(v) for k, v in qc.items()}, residues=qc)
    (run_dir / "qc.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Run finished. Local checks only:", result["counts"])


if __name__ == "__main__":
    main()
