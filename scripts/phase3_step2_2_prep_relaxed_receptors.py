#!/usr/bin/env python3
"""
Phase 3 Step 2.2 - Part 1: Prepare Relaxed ACE/NME Receptor PDBQTs (Rigid + Flexible)
for Controlled Comparison Against Legacy Unrelaxed Step 4 Receptors.

Targets (from Phase 3 Step 1.3 explicit-solvent backbone-restrained relaxation):
  - 6CM9_ref         (native physical gold standard; Box 1 + Box 2)
  - frame_02         (CG130-PC2 near-native; tests legacy F02 -2.5~-3.5 surge & PCB hits)
  - frame_03         (CG130-PC2 Goldilocks; Box 1 + Box 2)
  - frame_04         (CG130-PC2 Goldilocks; Box 1 + Box 2)
  - frame_09         (POST-NVT relaxed; Box 2 W113 comparison)
  - frame_09_preNVT  (PRE-NVT unified causal control; Box 2 W113 comparison)

Strictly keeps all 9 neutral ACE/NME terminal caps in the rigid receptor to block
artificial missing-loop cavities (R:27-63, K:1-3) and remove artificial NH3+/COO- charges.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

# Reuse exact flex splitting logic from trackb_step4_prep_receptors.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "repro"))
from paths import enforce_safe_write_targets, get_external_paths, get_repo_root, require_out_path_or_exit  # noqa: E402
try:
    import trackb_step4_prep_receptors as s4_rec  # noqa: E402
except ImportError:
    s4_rec = None  # type: ignore[assignment]

VALID_AD4_TYPES = {"C", "A", "N", "NA", "OA", "S", "SA", "HD", "P", "F", "Cl", "Br", "I"}

TARGETS = [
    ("6CM9_ref", ["box1", "box2"], ["box1_flex5", "box2_w113"]),
    ("frame_02", ["box1", "box2"], ["box1_flex5", "box2_w113"]),
    ("frame_03", ["box1", "box2"], ["box1_flex5", "box2_w113"]),
    ("frame_04", ["box1", "box2"], ["box1_flex5", "box2_w113"]),
    ("frame_09", ["box2"], ["box2_w113"]),
    ("frame_09_preNVT", ["box2"], ["box2_w113"]),
]


def standardize_relaxed_charmm_pdb(in_pdb: Path, out_pdb: Path) -> dict:
    """Standardize CHARMM residue/atom names (HSD/HSE/HSP->HIS, ILE:CD->CD1, OT1/2) keeping ACE/NME intact."""
    renamed = Counter()
    heavy_atoms = 0
    total_atoms = 0
    cap_heavy = 0
    out_lines = []

    with in_pdb.open("r") as f:
        for line in f:
            if line.startswith(("ATOM  ", "HETATM")):
                total_atoms += 1
                atom_name = line[12:16]
                atom_strip = atom_name.strip()
                res_name = line[17:20].strip()
                element = line[76:78].strip() if len(line) >= 78 else ""
                if not element:
                    element = "".join(c for c in atom_strip if c.isalpha())[:1].upper()

                new_res_name = res_name
                if res_name in ("HSD", "HSE", "HSP"):
                    new_res_name = "HIS"
                    renamed[f"{res_name}->HIS"] += 1

                new_atom_name = atom_name
                if new_res_name == "ILE" and atom_strip == "CD":
                    new_atom_name = " CD1"
                    renamed["ILE:CD->CD1"] += 1
                elif atom_strip == "OT1":
                    new_atom_name = " O  "
                    renamed["OT1->O"] += 1
                elif atom_strip == "OT2":
                    new_atom_name = " OXT"
                    renamed["OT2->OXT"] += 1

                is_h = (element == "H") or atom_strip.startswith("H") or (
                    len(atom_strip) >= 2 and atom_strip[0].isdigit() and atom_strip[1] == "H"
                )
                if not is_h:
                    heavy_atoms += 1
                    if new_res_name in ("ACE", "NME"):
                        cap_heavy += 1

                line = line[:12] + new_atom_name + line[16:17] + f"{new_res_name:>3s}" + line[20:]
                out_lines.append(line)
            elif line.startswith(("TER", "END", "TITLE", "REMARK")):
                out_lines.append(line)

    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out_pdb.write_text("".join(out_lines))
    return {
        "total_atoms_in": total_atoms,
        "heavy_atoms_in": heavy_atoms,
        "cap_heavy_in": cap_heavy,
        "renamed_counts": dict(renamed),
    }


def compute_anchor_boxes(pdb_path: Path, box_cfg: dict) -> dict:
    """Compute exact Step 2 anchor-based Box 1 (26^3 A) and Box 2 (20^3 A) centers on a PDB."""
    k_anc = set(box_cfg["box1_definition"]["K_anchors"])
    r1_anc = set(box_cfg["box1_definition"]["R_anchors"])
    p_anc = set(box_cfg["box1_definition"]["P_ternary_anchors"])
    b2_core = set(box_cfg["box2_definition"]["R_core_anchors"])
    b2_grv = set(box_cfg["box2_definition"]["R_groove_residues"])

    k_pts, r1_pts, p_pts, b2c_pts, b2g_pts = [], [], [], [], []
    with pdb_path.open("r") as f:
        for line in f:
            if not line.startswith("ATOM"):
                continue
            aname = line[12:16].strip()
            rname = line[17:20].strip()
            if rname in ("ACE", "NME"):
                continue
            elem = line[76:78].strip() if len(line) >= 78 else ""
            if not elem:
                elem = "".join(c for c in aname if c.isalpha())[:1].upper()
            if elem == "H" or aname.startswith("H") or (len(aname) >= 2 and aname[0].isdigit() and aname[1] == "H"):
                continue
            ch = line[21]
            rid = int(line[22:26].strip())
            xyz = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            if ch == "K" and rid in k_anc:
                k_pts.append(xyz)
            if ch == "R" and rid in r1_anc:
                r1_pts.append(xyz)
            if ch == "P" and rid in p_anc:
                p_pts.append(xyz)
            if ch == "R" and rid in b2_core:
                b2c_pts.append(xyz)
            if ch == "R" and rid in b2_grv:
                b2g_pts.append(xyz)

    c_k = np.mean(k_pts, axis=0)
    c_r = np.mean(r1_pts, axis=0)
    c_p = np.mean(p_pts, axis=0)
    b1_c = 0.5 * (0.5 * (c_k + c_p) + c_r)
    b2_c = 0.75 * np.mean(b2c_pts, axis=0) + 0.25 * np.mean(b2g_pts, axis=0)

    def mk_box(c, size):
        half = size / 2.0
        return {
            "center_x": round(float(c[0]), 3),
            "center_y": round(float(c[1]), 3),
            "center_z": round(float(c[2]), 3),
            "size_x": float(size),
            "size_y": float(size),
            "size_z": float(size),
            "box_min": [round(float(c[i] - half), 3) for i in range(3)],
            "box_max": [round(float(c[i] + half), 3) for i in range(3)],
        }

    return {"box1": mk_box(b1_c, 26.0), "box2": mk_box(b2_c, 20.0)}


def audit_pdbqt_full(pdbqt_path: Path) -> dict:
    type_counts = Counter()
    bad_tags = []
    heavy = 0
    polar_h = 0
    nonpolar_h = 0
    cap_heavy = 0
    for line in pdbqt_path.open():
        tag = line[:6].strip()
        if tag in ("ROOT", "ENDROOT", "BRANCH", "ENDBRANCH", "TORSDOF"):
            bad_tags.append(tag)
        if line.startswith(("ATOM  ", "HETATM")):
            resn = line[17:20].strip()
            atype = line[77:79].strip() or line.split()[-1]
            type_counts[atype] += 1
            if atype == "HD":
                polar_h += 1
            elif atype == "H":
                nonpolar_h += 1
            else:
                heavy += 1
                if resn in ("ACE", "NME"):
                    cap_heavy += 1
    invalid = sorted(set(type_counts.keys()) - VALID_AD4_TYPES)
    return {
        "total_atoms": sum(type_counts.values()),
        "heavy_atoms": heavy,
        "cap_heavy": cap_heavy,
        "polar_H_HD": polar_h,
        "nonpolar_H": nonpolar_h,
        "invalid_ad4_types": invalid,
        "forbidden_tags": bad_tags,
        "atom_type_counts": dict(sorted(type_counts.items())),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--relaxed-dir", default="10177/phase3/step1_3/relaxed_pdbs")
    parser.add_argument("--box-config", default="10177/trackb_prep/pockets/box_configs.json")
    parser.add_argument("--out-dir", default=None, help="Required isolated receptor output directory (protected default disabled)")
    parser.add_argument(
        "--config-out",
        default=None,
        help="Optional config JSON output path (defaults inside --out-dir/relaxed_receptor_configs.json, never out_dir.parent)",
    )
    parser.add_argument("--repo-root", default=None, help="Repository root override")
    parser.add_argument(
        "--obabel",
        default=None,
    )
    parser.add_argument("--flex-margin", type=float, default=4.0)
    args = parser.parse_args()

    repo_root = get_repo_root(args.repo_root)
    ext_paths = get_external_paths(repo_root)
    out_dir = require_out_path_or_exit(args.out_dir, "--out-dir", "phase3_step2_2_prep_relaxed_receptors.py")
    cfg_path = Path(args.config_out) if args.config_out else (out_dir / "relaxed_receptor_configs.json")

    std_dir = out_dir / "pdb_std"
    full_dir = out_dir / "full_pdbqt"
    planned_targets = [out_dir, std_dir, full_dir, cfg_path]
    for target, _, arms_needed in TARGETS:
        planned_targets.append(std_dir / f"{target}_relaxed_acemne_std.pdb")
        planned_targets.append(full_dir / f"{target}_relaxed_acemne.pdbqt")
        for arm in arms_needed:
            planned_targets.append(out_dir / arm)
            planned_targets.append(out_dir / arm / f"{target}_rigid.pdbqt")
            planned_targets.append(out_dir / arm / f"{target}_flex.pdbqt")

    # Enforce write guard BEFORE checking obabel/numpy or creating any directory (S3-01 / S3-10)
    enforce_safe_write_targets(planned_targets, repo_root=repo_root)

    if np is None or s4_rec is None:
        sys.exit("ERROR: numpy is required to execute phase3_step2_2_prep_relaxed_receptors.py")

    obabel_bin = args.obabel or str(ext_paths["obabel_bin"])
    if not os.path.exists(obabel_bin):
        obabel_bin = str(ext_paths["conda_base"] / "envs/DSDP/bin/obabel")
    if not os.path.exists(obabel_bin):
        sys.exit(f"ERROR: obabel not found at {obabel_bin}")

    rel_dir = Path(args.relaxed_dir)
    std_dir.mkdir(parents=True, exist_ok=True)
    full_dir.mkdir(parents=True, exist_ok=True)

    box_cfg = json.load(open(args.box_config))

    config = {
        "source_relaxed_dir": str(rel_dir),
        "flex_margin_A": args.flex_margin,
        "flex_arms_spec": {
            k: {
                "box": v["box"],
                "description": v["description"],
                "residues": [f"{ch}:{rn}{ri}" for ch, ri, rn in v["residues"]],
            }
            for k, v in s4_rec.FLEX_CONFIGS.items()
            if k in ("box1_flex5", "box2_w113")
        },
        "frames": {},
        "all_passed": True,
    }

    for target, boxes_needed, arms_needed in TARGETS:
        in_pdb = rel_dir / f"{target}_relaxed_acemne.pdb"
        if not in_pdb.exists():
            sys.exit(f"ERROR: missing {in_pdb}")

        std_pdb = std_dir / f"{target}_relaxed_acemne_std.pdb"
        full_pdbqt = full_dir / f"{target}_relaxed_acemne.pdbqt"

        std_stats = standardize_relaxed_charmm_pdb(in_pdb, std_pdb)
        cmd = [
            obabel_bin,
            "-ipdb", str(std_pdb),
            "-opdbqt", "-O", str(full_pdbqt),
            "-xr",
            "--partialcharge", "gasteiger",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0 or not full_pdbqt.exists():
            sys.exit(f"ERROR obabel failed on {target}: {res.stderr}")

        audit = audit_pdbqt_full(full_pdbqt)
        passed = (
            audit["heavy_atoms"] == std_stats["heavy_atoms_in"]
            and audit["cap_heavy"] == std_stats["cap_heavy_in"]
            and len(audit["invalid_ad4_types"]) == 0
            and len(audit["forbidden_tags"]) == 0
            and audit["nonpolar_H"] == 0
            and audit["polar_H_HD"] > 500
        )
        if not passed:
            config["all_passed"] = False

        # Compute anchor boxes on relaxed PDB and compare with legacy Step 2 boxes
        calc_boxes = compute_anchor_boxes(std_pdb, box_cfg)
        legacy_key = "frame_09" if target == "frame_09_preNVT" else target
        boxes_out = {}
        box_shifts = {}
        for bname in ("box1", "box2"):
            if legacy_key in box_cfg["frames"]:
                lb = box_cfg["frames"][legacy_key][bname]
                lc = np.array([lb["center_x"], lb["center_y"], lb["center_z"]])
                cc = np.array([calc_boxes[bname]["center_x"], calc_boxes[bname]["center_y"], calc_boxes[bname]["center_z"]])
                shift = round(float(np.linalg.norm(cc - lc)), 3)
                box_shifts[bname] = shift
                if shift <= 2.5:
                    # Exact legacy Step 2 box coordinates for 1:1 controlled comparison
                    boxes_out[bname] = {
                        "center_x": lb["center_x"],
                        "center_y": lb["center_y"],
                        "center_z": lb["center_z"],
                        "size_x": lb["size_x"],
                        "size_y": lb["size_y"],
                        "size_z": lb["size_z"],
                        "box_min": [
                            round(lb["center_x"] - lb["size_x"] / 2.0, 3),
                            round(lb["center_y"] - lb["size_y"] / 2.0, 3),
                            round(lb["center_z"] - lb["size_z"] / 2.0, 3),
                        ],
                        "box_max": [
                            round(lb["center_x"] + lb["size_x"] / 2.0, 3),
                            round(lb["center_y"] + lb["size_y"] / 2.0, 3),
                            round(lb["center_z"] + lb["size_z"] / 2.0, 3),
                        ],
                        "source": "legacy_step2_1to1",
                    }
                else:
                    # Different coordinate origin (e.g. frame_09_preNVT in CG2AT2 box frame):
                    # use exact Step 2 anchor center formula on this PDB!
                    boxes_out[bname] = dict(calc_boxes[bname], source=f"anchor_formula_origin_shift_{shift}A")
            else:
                # 6CM9_ref native gold standard: exact Step 2 anchor center formula
                box_shifts[bname] = 0.0
                boxes_out[bname] = dict(calc_boxes[bname], source="anchor_formula_6cm9_ref")

        frame_entry = {
            "in_pdb": str(in_pdb),
            "full_rigid_pdbqt": str(full_pdbqt),
            "std_stats": std_stats,
            "audit": audit,
            "passed": passed,
            "anchor_center_shift_after_relax_A": box_shifts,
            "boxes": boxes_out,
            "flex_arms": {},
        }

        for arm in arms_needed:
            spec = s4_rec.FLEX_CONFIGS[arm]
            bname = spec["box"]
            binfo = boxes_out[bname]
            out_rig = out_dir / arm / f"{target}_rigid.pdbqt"
            out_flx = out_dir / arm / f"{target}_flex.pdbqt"
            split_info = s4_rec.split_receptor_pdbqt(full_pdbqt, spec["residues"], out_rig, out_flx)

            # Compute grid box encompassing ligbox + flex heavy atoms + margin (identical to Step 4)
            lig_min = np.array(binfo["box_min"], dtype=float)
            lig_max = np.array(binfo["box_max"], dtype=float)
            fcoords = split_info["flex_heavy_coords"]
            flx_min = fcoords.min(axis=0) - args.flex_margin
            flx_max = fcoords.max(axis=0) + args.flex_margin
            grid_min = np.minimum(lig_min, flx_min)
            grid_max = np.maximum(lig_max, flx_max)

            frame_entry["flex_arms"][arm] = {
                "box": bname,
                "rigid_pdbqt": str(out_rig),
                "flex_pdbqt": str(out_flx),
                "full_atoms": split_info["full_atoms"],
                "rigid_atoms": split_info["rigid_atoms"],
                "flex_atoms": split_info["flex_atoms"],
                "total_active_torsions": split_info["total_active_torsions"],
                "ligbox_min": [round(float(x), 3) for x in lig_min],
                "ligbox_max": [round(float(x), 3) for x in lig_max],
                "box_min": [round(float(x), 3) for x in grid_min],
                "box_max": [round(float(x), 3) for x in grid_max],
                "grid_span_A": [round(float(grid_max[i] - grid_min[i]), 3) for i in range(3)],
            }

        config["frames"][target] = frame_entry
        print(
            f"[{target:15s}] passed={passed} heavy={audit['heavy_atoms']} (cap={audit['cap_heavy']}) "
            f"HD={audit['polar_H_HD']} shift_B1={box_shifts['box1']:.2f}A shift_B2={box_shifts['box2']:.2f}A "
            f"arms={arms_needed}"
        )

    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(config, indent=2))
    print(f"\nSaved {cfg_path} (all_passed={config['all_passed']})")
    if not config["all_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
