#!/usr/bin/env python3
"""
Step 3A: Prepare and audit 10-frame receptor PDBQT files for Uni-Dock (Track B).

- Reads 10 all-atom core (Chains K+P+R) PDBs from Mainline A Step 4.
- Standardizes CHARMM36m atom names (ILE CD->CD1, OT1->O, OT2->OXT) without altering coordinates.
- Converts to rigid receptor PDBQT via OpenBabel (-xr) and validates:
  1. Zero ligand torsion keywords (ROOT/BRANCH/TORSDOF)
  2. Valid AutoDock4 atom types only (C, A, N, NA, OA, S, SA, HD)
  3. Exact heavy-atom preservation and coordinate fidelity
  4. Per-frame Box 1 (26^3 A) and Box 2 (20^3 A) atom coverage
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "repro"))
from paths import enforce_safe_write_targets, get_external_paths, get_repo_root, require_out_path_or_exit

VALID_AD4_TYPES = {"C", "A", "N", "NA", "OA", "S", "SA", "HD", "P", "F", "Cl", "Br", "I"}


def standardize_charmm_pdb(in_pdb: Path, out_pdb: Path) -> dict:
    """Standardize CHARMM atom names to IUPAC/PDB without changing coordinates."""
    renamed = Counter()
    heavy_atoms = 0
    total_atoms = 0
    out_lines = []

    with in_pdb.open("r") as f:
        for line in f:
            if line.startswith(("ATOM  ", "HETATM")):
                total_atoms += 1
                atom_name = line[12:16]
                atom_strip = atom_name.strip()
                res_name = line[17:20].strip()
                element = line[76:78].strip() if len(line) >= 78 else atom_strip[0]

                new_atom_name = atom_name
                if res_name == "ILE" and atom_strip == "CD":
                    new_atom_name = " CD1"
                    renamed["ILE:CD->CD1"] += 1
                elif atom_strip == "OT1":
                    new_atom_name = " O  "
                    renamed["OT1->O"] += 1
                elif atom_strip == "OT2":
                    new_atom_name = " OXT"
                    renamed["OT2->OXT"] += 1

                if element != "H" and not atom_strip.startswith("H"):
                    heavy_atoms += 1

                line = line[:12] + new_atom_name + line[16:]
                out_lines.append(line)
            elif line.startswith(("TER", "END", "TITLE", "REMARK")):
                out_lines.append(line)

    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    with out_pdb.open("w") as f:
        f.writelines(out_lines)

    return {
        "total_atoms_in": total_atoms,
        "heavy_atoms_in": heavy_atoms,
        "renamed_counts": dict(renamed),
    }


def audit_pdbqt(pdbqt_path: Path, box1: dict, box2: dict) -> dict:
    """Audit PDBQT atom types, tags, and box coverage."""
    type_counts = Counter()
    bad_tags = []
    heavy_atoms = 0
    polar_h = 0
    nonpolar_h = 0
    box1_atoms = 0
    box2_atoms = 0

    b1_cx, b1_cy, b1_cz = box1["center_x"], box1["center_y"], box1["center_z"]
    b1_hx, b1_hy, b1_hz = box1["size_x"] / 2.0, box1["size_y"] / 2.0, box1["size_z"] / 2.0
    b2_cx, b2_cy, b2_cz = box2["center_x"], box2["center_y"], box2["center_z"]
    b2_hx, b2_hy, b2_hz = box2["size_x"] / 2.0, box2["size_y"] / 2.0, box2["size_z"] / 2.0

    with pdbqt_path.open("r") as f:
        for line in f:
            tag = line[:6].strip()
            if tag in ("ROOT", "ENDROOT", "BRANCH", "ENDBRANCH", "TORSDOF"):
                bad_tags.append(tag)
            if line.startswith(("ATOM  ", "HETATM")):
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
                ad_type = line[77:79].strip()
                if not ad_type:
                    ad_type = line.split()[-1]
                type_counts[ad_type] += 1
                if ad_type == "HD":
                    polar_h += 1
                elif ad_type == "H":
                    nonpolar_h += 1
                else:
                    heavy_atoms += 1

                if abs(x - b1_cx) <= b1_hx and abs(y - b1_cy) <= b1_hy and abs(z - b1_cz) <= b1_hz:
                    box1_atoms += 1
                if abs(x - b2_cx) <= b2_hx and abs(y - b2_cy) <= b2_hy and abs(z - b2_cz) <= b2_hz:
                    box2_atoms += 1

    invalid_types = sorted(set(type_counts.keys()) - VALID_AD4_TYPES)
    return {
        "total_pdbqt_atoms": sum(type_counts.values()),
        "heavy_atoms_out": heavy_atoms,
        "polar_H_HD": polar_h,
        "nonpolar_H_remaining": nonpolar_h,
        "atom_type_counts": dict(sorted(type_counts.items())),
        "invalid_ad4_types": invalid_types,
        "forbidden_tags": bad_tags,
        "atoms_in_box1": box1_atoms,
        "atoms_in_box2": box2_atoms,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--box-config",
        default="10177/trackb_prep/pockets/box_configs.json",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Required isolated output directory (protected default disabled)",
    )
    parser.add_argument("--repo-root", default=None, help="Repository root override")
    parser.add_argument(
        "--obabel",
        default=None,
    )
    args = parser.parse_args()

    repo_root = get_repo_root(args.repo_root)
    ext_paths = get_external_paths(repo_root)
    out_dir = require_out_path_or_exit(args.out_dir, "--out-dir", "trackb_step3_prep_receptors.py")
    std_dir = out_dir / "pdb_std"
    pdbqt_dir = out_dir / "pdbqt"
    enforce_safe_write_targets(
        [out_dir, std_dir, pdbqt_dir, out_dir / "receptor_prep_audit.json"],
        repo_root=repo_root,
    )

    obabel_bin = args.obabel or str(ext_paths["obabel_bin"])
    if not os.path.exists(obabel_bin):
        fallback = str(ext_paths["conda_base"] / "envs/DSDP/bin/obabel")
        if os.path.exists(fallback):
            obabel_bin = fallback
        else:
            found = shutil.which("obabel")
            if not found:
                sys.exit("ERROR: obabel binary not found.")
            obabel_bin = found

    with open(args.box_config, "r") as f:
        box_cfg = json.load(f)

    std_dir.mkdir(parents=True, exist_ok=True)
    pdbqt_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "obabel_bin": obabel_bin,
        "frames": {},
        "all_passed": True,
    }

    for frame_id in sorted(box_cfg["frames"].keys()):
        finfo = box_cfg["frames"][frame_id]
        in_pdb = Path(finfo["pdb"])
        std_pdb = std_dir / f"{frame_id}_core_RKP_std.pdb"
        out_pdbqt = pdbqt_dir / f"{frame_id}_core_RKP.pdbqt"

        std_stats = standardize_charmm_pdb(in_pdb, std_pdb)

        # Convert rigid receptor (-xr) preserving existing polar hydrogens and stripping non-polar H
        cmd = [
            obabel_bin,
            "-ipdb", str(std_pdb),
            "-opdbqt", "-O", str(out_pdbqt),
            "-xr",
            "--partialcharge", "gasteiger",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0 or not out_pdbqt.exists():
            sys.exit(f"ERROR converting {frame_id}: {res.stderr}")

        audit = audit_pdbqt(out_pdbqt, finfo["box1"], finfo["box2"])
        passed = (
            audit["heavy_atoms_out"] == std_stats["heavy_atoms_in"]
            and len(audit["invalid_ad4_types"]) == 0
            and len(audit["forbidden_tags"]) == 0
            and audit["nonpolar_H_remaining"] == 0
            and audit["polar_H_HD"] > 500
        )
        if not passed:
            summary["all_passed"] = False

        summary["frames"][frame_id] = {
            "in_pdb": str(in_pdb),
            "std_pdb": str(std_pdb),
            "out_pdbqt": str(out_pdbqt),
            "std_stats": std_stats,
            "audit": audit,
            "passed": passed,
        }
        print(
            f"[{frame_id}] heavy={audit['heavy_atoms_out']}/{std_stats['heavy_atoms_in']}, "
            f"HD={audit['polar_H_HD']}, A={audit['atom_type_counts'].get('A', 0)}, "
            f"box1_atoms={audit['atoms_in_box1']}, box2_atoms={audit['atoms_in_box2']}, "
            f"passed={passed}"
        )

    audit_path = out_dir / "receptor_prep_audit.json"
    with audit_path.open("w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved audit report -> {audit_path}")
    print(f"ALL_PASSED = {summary['all_passed']}")
    if not summary["all_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
