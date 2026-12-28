"""Post-process and verify local CG2AT2 backmapped all-atom frames for EMPIAR-10177 core region (K, P, R).

1. Strips solvent/ions and restores original 6CM9 chain IDs (K, P, R) and residue numbers
   using segment_map.json.
2. Computes backbone fidelity (C-alpha vs input CG BB RMSD) and steric clash statistics
   (inter-residue heavy-atom pairs < 1.5 A).
3. Writes clean per-frame all-atom PDBs (ready for downstream docking) and a combined
   multi-model ensemble PDB, plus backmap_verification.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

try:
    import numpy as np
    from scipy.spatial import cKDTree
except ImportError:
    np = cKDTree = None  # type: ignore[assignment]

sys.path.insert(0, str(Path(__file__).resolve().parent / "repro"))
from paths import enforce_safe_write_targets, get_repo_root


def kabsch_align(mobile: np.ndarray, target: np.ndarray):
    cm, ct = mobile.mean(axis=0), target.mean(axis=0)
    P, Q = mobile - cm, target - ct
    U, _, Vt = np.linalg.svd(P.T @ Q)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return P @ R.T + ct, R, cm, ct


def load_cg_bb(cg_pdb: Path):
    coords = []
    with open(cg_pdb) as f:
        for line in f:
            if line.startswith("ATOM") and line[12:16].strip() == "BB":
                coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    return np.array(coords, dtype=np.float64)


def parse_backmapped_protein(at_pdb: Path):
    """Parse protein ATOM records grouped sequentially by residue (in file order)."""
    skip_res = {"SOL", "HOH", "WAT", "TIP", "NA", "CL", "K", "MG", "ZN", "ION", "NA+", "CL-"}
    residues = []
    cur_key = None
    cur_atoms = []
    with open(at_pdb) as f:
        for line in f:
            if not line.startswith("ATOM"):
                continue
            rname = line[17:20].strip()
            if rname in skip_res:
                continue
            ch = line[21]
            rid = line[22:27]
            key = (ch, rid, rname)
            if key != cur_key:
                if cur_atoms:
                    residues.append((cur_key, cur_atoms))
                cur_key = key
                cur_atoms = [line]
            else:
                cur_atoms.append(line)
    if cur_atoms:
        residues.append((cur_key, cur_atoms))
    return residues


def restore_and_verify_frame(frame_info: dict, at_pdb: Path, clean_out_pdb: Path):
    cg_pdb = Path(frame_info["cg_pdb"])
    segments = frame_info["segments"]
    expected_res = frame_info["total_res"]

    cg_bb = load_cg_bb(cg_pdb)
    residues = parse_backmapped_protein(at_pdb)
    if len(residues) != expected_res:
        raise ValueError(
            f"Residue count mismatch in {at_pdb}: got {len(residues)}, expected {expected_res}"
        )

    # Build ordered list of (orig_chain, orig_resid) matching segment_map
    orig_mapping = []
    for seg in segments:
        orig_ch = seg["orig_chain_id"]
        for r in range(seg["orig_res_start"], seg["orig_res_end"] + 1):
            orig_mapping.append((orig_ch, r, seg["segment_index"]))
    assert len(orig_mapping) == expected_res

    # Extract CA coords and all-atom coords to compute alignment back onto CG BB coordinate frame
    ca_coords = []
    all_coords = []
    atom_meta = []  # (orig_ch, orig_rid, seg_idx, line, is_heavy, res_linear_idx)
    for idx, ((_, _, _), atom_lines) in enumerate(residues):
        orig_ch, orig_rid, seg_idx = orig_mapping[idx]
        found_ca = None
        for line in atom_lines:
            aname = line[12:16].strip()
            x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
            all_coords.append([x, y, z])
            elem = line[76:78].strip() if len(line) >= 78 else ""
            is_h = (elem == "H") or aname.startswith("H") or (len(aname) >= 2 and aname[0].isdigit() and aname[1] == "H")
            atom_meta.append((orig_ch, orig_rid, seg_idx, line, not is_h, idx))
            if aname == "CA":
                found_ca = [x, y, z]
        if found_ca is None:
            raise ValueError(f"Missing CA in residue index {idx} ({orig_ch}:{orig_rid}) of {at_pdb}")
        ca_coords.append(found_ca)

    ca_coords = np.array(ca_coords, dtype=np.float64)
    all_coords = np.array(all_coords, dtype=np.float64)

    # Align all-atom structure back onto CG BB frame (removes GROMACS editconf box centering offset!)
    ca_aligned, R, cm, ct = kabsch_align(ca_coords, cg_bb)
    all_aligned = (all_coords - cm) @ R.T + ct
    ca_bb_rmsd = float(np.sqrt(np.mean(np.sum((ca_aligned - cg_bb) ** 2, axis=-1))))
    ca_bb_max = float(np.max(np.linalg.norm(ca_aligned - cg_bb, axis=-1)))

    # Check steric clashes among non-adjacent-residue heavy atoms (< 1.5 A and < 2.0 A)
    heavy_idx = [i for i, m in enumerate(atom_meta) if m[4]]
    heavy_xyz = all_aligned[heavy_idx]
    heavy_res = np.array([atom_meta[i][5] for i in heavy_idx])
    heavy_seg = np.array([atom_meta[i][2] for i in heavy_idx])
    heavy_aname = [atom_meta[i][3][12:16].strip() for i in heavy_idx]
    tree = cKDTree(heavy_xyz)
    pairs_20 = tree.query_pairs(2.0)
    severe_clashes_15 = 0
    mild_clashes_20 = 0
    loop_closure_bonds = 0
    for i, j in pairs_20:
        # Exclude same residue or covalently bonded sequential neighbors in same segment
        if heavy_seg[i] == heavy_seg[j] and abs(heavy_res[i] - heavy_res[j]) <= 1:
            continue
        dist = float(np.linalg.norm(heavy_xyz[i] - heavy_xyz[j]))
        # Detect intentional C-N peptide bond formed by CG2AT2 across a short (<5 A) missing-loop gap
        if (
            abs(heavy_res[i] - heavy_res[j]) == 1
            and {heavy_aname[i], heavy_aname[j]} == {"C", "N"}
            and 1.2 <= dist <= 1.55
        ):
            loop_closure_bonds += 1
            continue
        if dist < 1.5:
            severe_clashes_15 += 1
        elif dist < 2.0:
            mild_clashes_20 += 1

    # Write clean PDB with restored original chain IDs, residue IDs, and CG-aligned coordinates
    out_lines = []
    serial = 1
    prev_seg = None
    for (orig_ch, orig_rid, seg_idx, line, _, _), (x, y, z) in zip(atom_meta, all_aligned):
        if prev_seg is not None and seg_idx != prev_seg:
            out_lines.append("TER\n")
        new_line = (
            f"{line[:6]}{serial:5d}{line[11:21]}{orig_ch}{orig_rid:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}{line[54:]}"
        )
        out_lines.append(new_line)
        serial += 1
        prev_seg = seg_idx
    out_lines.append("TER\n")

    with open(clean_out_pdb, "w") as f:
        f.write(f"TITLE     EMPIAR-10177 LOCAL BACKMAPPED CORE (K+P+R) FRAME {frame_info['frame']}\n")
        f.writelines(out_lines)
        f.write("END\n")

    return {
        "frame": frame_info["frame"],
        "clean_pdb": str(clean_out_pdb),
        "n_res": len(residues),
        "n_all_atoms": len(atom_meta),
        "n_heavy_atoms": len(heavy_idx),
        "ca_vs_cg_bb_rmsd_A": round(ca_bb_rmsd, 3),
        "ca_vs_cg_bb_max_A": round(ca_bb_max, 3),
        "severe_clashes_lt_1p5A": severe_clashes_15,
        "mild_clashes_1p5_2p0A": mild_clashes_20,
        "short_gap_peptide_closures": loop_closure_bonds,
    }, out_lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work_dir", type=Path, required=True)
    parser.add_argument("--repo-root", default=None, help="Repository root override")
    args = parser.parse_args()

    repo_root = get_repo_root(args.repo_root)
    clean_dir = args.work_dir / "allatom_clean"
    ensemble_path = args.work_dir / "core_RKP_allatom_ensemble.pdb"
    report_path = args.work_dir / "backmap_verification.json"
    enforce_safe_write_targets([args.work_dir, clean_dir, ensemble_path, report_path], repo_root=repo_root)
    if np is None or cKDTree is None:
        sys.exit("ERROR: numpy and scipy are required to execute verify_backmap_10177.py")

    meta_path = args.work_dir / "segment_map.json"
    with open(meta_path) as f:
        meta = json.load(f)

    clean_dir.mkdir(parents=True, exist_ok=True)

    results = []
    with open(ensemble_path, "w") as ens_f:
        for finfo in meta["frames"]:
            fnum = finfo["frame"]
            run_dir = args.work_dir / f"frame_{fnum:02d}_cg2at"
            cand1 = run_dir / "FINAL" / "final_cg2at_de_novo_fixed.pdb"
            cand2 = run_dir / "FINAL" / "final_cg2at_de_novo.pdb"
            at_pdb = cand1 if cand1.exists() else cand2
            if not at_pdb.exists():
                print(f"[SKIP] Frame {fnum:02d}: no FINAL pdb found in {run_dir}")
                continue
            clean_pdb = clean_dir / f"frame_{fnum:02d}_core_RKP_allatom.pdb"
            stats, out_lines = restore_and_verify_frame(finfo, at_pdb, clean_pdb)
            results.append(stats)

            ens_f.write(f"MODEL     {fnum:4d}\n")
            ens_f.writelines(out_lines)
            ens_f.write("ENDMDL\n")
            print(
                f"  Frame {fnum:02d}: {stats['n_res']} res, {stats['n_all_atoms']} atoms "
                f"({stats['n_heavy_atoms']} heavy) | CA-BB RMSD={stats['ca_vs_cg_bb_rmsd_A']:.3f} A "
                f"(max {stats['ca_vs_cg_bb_max_A']:.2f} A) | clashes(<1.5A)={stats['severe_clashes_lt_1p5A']}, "
                f"(1.5-2.0A)={stats['mild_clashes_1p5_2p0A']}"
            )
        ens_f.write("END\n")

    report = {
        "source_cg_pdb": meta["input_pdb"],
        "target_chains": meta["target_chains"],
        "n_frames_verified": len(results),
        "ensemble_pdb": str(ensemble_path),
        "frames": results,
    }
    report_path = args.work_dir / "backmap_verification.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nVerified {len(results)} frames -> {ensemble_path}")
    print(f"Report saved to {report_path}")


if __name__ == "__main__":
    main()
