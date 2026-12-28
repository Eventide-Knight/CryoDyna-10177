#!/usr/bin/env python3
"""
Track B Step 4 - Part 2: Prepare Controlled Rigid + Flexible Receptor PDBQTs for DSDPFlex.

Strictly locks 100% of protein backbone (N, HN, C, O in rigid; CA fixed as ROOT in flex)
and opens ONLY the selected 1-5 pocket-lining side chains per experimental arm:
  - box2_w113  : [R:TRP113] (1 res, 2 active torsions) - causal single-residue gatekeeper test
  - box2_flex4 : [R:TRP113, R:ILE11, R:TRP13, R:PHE90] (4 res, 8 active torsions) - Box 2 groove panel
  - box1_flex5 : [K:TYR8, R:PHE68, R:TYR115, P:ARG410, P:TYR411] (5 res, 15 active torsions) - Box 1 ternary wall panel

Generates AutoDockTools-identical rigid/flex PDBQT pairs for all 10 frames and computes
both `--ligbox_min/max` (exact Step 2 Box 1/2 bounds, matching rigid DSDP 1:1) and
`--box_min/max` (grid box encompassing ligbox + flexible sidechain coords + 4.0 A margin).
"""

import argparse
import json
import sys
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

sys.path.insert(0, str(Path(__file__).resolve().parent / "repro"))
from paths import enforce_safe_write_targets, get_repo_root, require_out_path_or_exit

BACKBONE_KEEP_IN_RIGID = {"N", "HN", "H", "H1", "H2", "H3", "C", "O", "OXT", "OT1", "OT2"}

FLEX_CONFIGS = {
    "box2_w113": {
        "box": "box2",
        "description": "Single gatekeeper R:TRP113 only (causal test for non-F09 rescue)",
        "residues": [
            ("R", 113, "TRP"),
        ],
    },
    "box2_flex4": {
        "box": "box2",
        "description": "4 groove-lining bulky residues from box_configs.json R_groove_residues",
        "residues": [
            ("R", 113, "TRP"),
            ("R", 11, "ILE"),
            ("R", 13, "TRP"),
            ("R", 90, "PHE"),
        ],
    },
    "box1_flex5": {
        "box": "box1",
        "description": "5 ternary-cleft pocket-lining bulky residues spanning Chains K, P, R",
        "residues": [
            ("K", 8, "TYR"),
            ("R", 68, "PHE"),
            ("R", 115, "TYR"),
            ("P", 410, "ARG"),
            ("P", 411, "TYR"),
        ],
    },
}


def renumber_atom_line(line: str, serial: int) -> str:
    """Replace PDBQT atom serial (columns 7-11) preserving all other columns."""
    return f"{line[:6]}{serial:5d}{line[11:]}"


def build_flex_residue_block(resn: str, chain: str, resi: int, atom_map: dict, start_serial: int, start_tor_idx: int):
    """
    Build an AutoDockTools-standard BEGIN_RES ... END_RES PDBQT block.
    Returns (lines, next_serial, next_tor_idx, used_atom_names, active_torsions_count, heavy_coords).
    """
    if "CA" not in atom_map:
        raise ValueError(f"Missing CA in {chain}:{resn}{resi}")

    lines = [f"BEGIN_RES {resn:>3s} {chain}{resi:4d}\n"]
    used = set()
    serial = start_serial
    tor_idx = start_tor_idx
    heavy_coords = []

    def emit_atom(aname: str):
        nonlocal serial
        if aname not in atom_map:
            raise ValueError(f"Missing required atom {aname} in {chain}:{resn}{resi}")
        raw = atom_map[aname]
        s = serial
        serial += 1
        used.add(aname)
        atype = raw[77:79].strip() or raw.split()[-1]
        if atype not in ("H", "HD"):
            heavy_coords.append([float(raw[30:38]), float(raw[38:46]), float(raw[46:54])])
        lines.append(renumber_atom_line(raw, s))
        return s

    def emit_optional(anames):
        for a in anames:
            if a in atom_map and a not in used:
                emit_atom(a)

    if resn == "TRP":
        n_tor = 2
        lines.append(f"REMARK  {n_tor} active torsions:\n")
        lines.append("REMARK  status: ('A' for Active; 'I' for Inactive)\n")
        lines.append(f"REMARK  {tor_idx:3d}  A    between atoms: CA   and  CB  \n")
        lines.append(f"REMARK  {tor_idx+1:3d}  A    between atoms: CB   and  CG  \n")
        tor_idx += n_tor
        lines.append("ROOT\n")
        s_ca = emit_atom("CA")
        lines.append("ENDROOT\n")
        s_cb_next = serial
        lines.append(f"BRANCH {s_ca:3d} {s_cb_next:3d}\n")
        s_cb = emit_atom("CB")
        s_cg_next = serial
        lines.append(f"BRANCH {s_cb:3d} {s_cg_next:3d}\n")
        emit_atom("CG")
        for a in ["CD1", "NE1", "HE1", "CE2", "CD2", "CE3", "CZ3", "CH2", "CZ2"]:
            emit_atom(a)
        lines.append(f"ENDBRANCH {s_cb:3d} {s_cg_next:3d}\n")
        lines.append(f"ENDBRANCH {s_ca:3d} {s_cb_next:3d}\n")

    elif resn == "PHE":
        n_tor = 2
        lines.append(f"REMARK  {n_tor} active torsions:\n")
        lines.append("REMARK  status: ('A' for Active; 'I' for Inactive)\n")
        lines.append(f"REMARK  {tor_idx:3d}  A    between atoms: CA   and  CB  \n")
        lines.append(f"REMARK  {tor_idx+1:3d}  A    between atoms: CB   and  CG  \n")
        tor_idx += n_tor
        lines.append("ROOT\n")
        s_ca = emit_atom("CA")
        lines.append("ENDROOT\n")
        s_cb_next = serial
        lines.append(f"BRANCH {s_ca:3d} {s_cb_next:3d}\n")
        s_cb = emit_atom("CB")
        s_cg_next = serial
        lines.append(f"BRANCH {s_cb:3d} {s_cg_next:3d}\n")
        for a in ["CG", "CD1", "CE1", "CZ", "CD2", "CE2"]:
            emit_atom(a)
        lines.append(f"ENDBRANCH {s_cb:3d} {s_cg_next:3d}\n")
        lines.append(f"ENDBRANCH {s_ca:3d} {s_cb_next:3d}\n")

    elif resn == "TYR":
        has_hh = "HH" in atom_map
        n_tor = 3 if has_hh else 2
        lines.append(f"REMARK  {n_tor} active torsions:\n")
        lines.append("REMARK  status: ('A' for Active; 'I' for Inactive)\n")
        lines.append(f"REMARK  {tor_idx:3d}  A    between atoms: CA   and  CB  \n")
        lines.append(f"REMARK  {tor_idx+1:3d}  A    between atoms: CB   and  CG  \n")
        if has_hh:
            lines.append(f"REMARK  {tor_idx+2:3d}  A    between atoms: CZ   and  OH  \n")
        tor_idx += n_tor
        lines.append("ROOT\n")
        s_ca = emit_atom("CA")
        lines.append("ENDROOT\n")
        s_cb_next = serial
        lines.append(f"BRANCH {s_ca:3d} {s_cb_next:3d}\n")
        s_cb = emit_atom("CB")
        s_cg_next = serial
        lines.append(f"BRANCH {s_cb:3d} {s_cg_next:3d}\n")
        emit_atom("CG")
        emit_atom("CD1")
        emit_atom("CE1")
        s_cz = emit_atom("CZ")
        emit_atom("CE2")
        emit_atom("CD2")
        if has_hh:
            s_oh_next = serial
            lines.append(f"BRANCH {s_cz:3d} {s_oh_next:3d}\n")
            emit_atom("OH")
            emit_atom("HH")
            lines.append(f"ENDBRANCH {s_cz:3d} {s_oh_next:3d}\n")
        else:
            emit_atom("OH")
        lines.append(f"ENDBRANCH {s_cb:3d} {s_cg_next:3d}\n")
        lines.append(f"ENDBRANCH {s_ca:3d} {s_cb_next:3d}\n")

    elif resn == "ILE":
        n_tor = 2
        lines.append(f"REMARK  {n_tor} active torsions:\n")
        lines.append("REMARK  status: ('A' for Active; 'I' for Inactive)\n")
        lines.append(f"REMARK  {tor_idx:3d}  A    between atoms: CA   and  CB  \n")
        lines.append(f"REMARK  {tor_idx+1:3d}  A    between atoms: CB   and  CG1 \n")
        tor_idx += n_tor
        lines.append("ROOT\n")
        s_ca = emit_atom("CA")
        lines.append("ENDROOT\n")
        s_cb_next = serial
        lines.append(f"BRANCH {s_ca:3d} {s_cb_next:3d}\n")
        s_cb = emit_atom("CB")
        emit_atom("CG2")
        s_cg1_next = serial
        lines.append(f"BRANCH {s_cb:3d} {s_cg1_next:3d}\n")
        emit_atom("CG1")
        emit_atom("CD1")
        lines.append(f"ENDBRANCH {s_cb:3d} {s_cg1_next:3d}\n")
        lines.append(f"ENDBRANCH {s_ca:3d} {s_cb_next:3d}\n")

    elif resn == "ARG":
        n_tor = 4
        lines.append(f"REMARK  {n_tor} active torsions:\n")
        lines.append("REMARK  status: ('A' for Active; 'I' for Inactive)\n")
        lines.append(f"REMARK  {tor_idx:3d}  A    between atoms: CA   and  CB  \n")
        lines.append(f"REMARK  {tor_idx+1:3d}  A    between atoms: CB   and  CG  \n")
        lines.append(f"REMARK  {tor_idx+2:3d}  A    between atoms: CG   and  CD  \n")
        lines.append(f"REMARK  {tor_idx+3:3d}  A    between atoms: CD   and  NE  \n")
        lines.append("REMARK       I    between atoms: NE   and  CZ  \n")
        lines.append("REMARK       I    between atoms: CZ   and  NH1 \n")
        lines.append("REMARK       I    between atoms: CZ   and  NH2 \n")
        tor_idx += n_tor
        lines.append("ROOT\n")
        s_ca = emit_atom("CA")
        lines.append("ENDROOT\n")
        s_cb_next = serial
        lines.append(f"BRANCH {s_ca:3d} {s_cb_next:3d}\n")
        s_cb = emit_atom("CB")
        s_cg_next = serial
        lines.append(f"BRANCH {s_cb:3d} {s_cg_next:3d}\n")
        s_cg = emit_atom("CG")
        s_cd_next = serial
        lines.append(f"BRANCH {s_cg:3d} {s_cd_next:3d}\n")
        s_cd = emit_atom("CD")
        s_ne_next = serial
        lines.append(f"BRANCH {s_cd:3d} {s_ne_next:3d}\n")
        emit_atom("NE")
        emit_optional(["HE"])
        emit_atom("CZ")
        emit_atom("NH1")
        emit_optional(["HH11", "HH12", "1HH1", "2HH1"])
        emit_atom("NH2")
        emit_optional(["HH21", "HH22", "1HH2", "2HH2"])
        lines.append(f"ENDBRANCH {s_cd:3d} {s_ne_next:3d}\n")
        lines.append(f"ENDBRANCH {s_cg:3d} {s_cd_next:3d}\n")
        lines.append(f"ENDBRANCH {s_cb:3d} {s_cg_next:3d}\n")
        lines.append(f"ENDBRANCH {s_ca:3d} {s_cb_next:3d}\n")
    else:
        raise NotImplementedError(f"Unsupported flexible residue type: {resn}")

    lines.append(f"END_RES {resn:>3s} {chain}{resi:4d}\n")

    # Verify every non-backbone atom of this residue was accounted for
    expected_side = set(atom_map.keys()) - BACKBONE_KEEP_IN_RIGID
    if used != expected_side:
        missing = sorted(expected_side - used)
        extra = sorted(used - expected_side)
        raise ValueError(f"Atom accounting mismatch for {chain}:{resn}{resi}: missing={missing}, extra={extra}")

    return lines, serial, tor_idx, used, n_tor, heavy_coords


def split_receptor_pdbqt(full_pdbqt: Path, flex_spec: list, out_rigid: Path, out_flex: Path):
    """Split full receptor PDBQT into rigid + flex PDBQTs with strict atom conservation."""
    target_keys = {(ch, resi): resn for ch, resi, resn in flex_spec}
    res_atoms = {k: {} for k in target_keys}

    rigid_lines = []
    full_atom_count = 0
    rigid_atom_count = 0

    with full_pdbqt.open("r") as f:
        for line in f:
            if line.startswith(("ATOM  ", "HETATM")):
                full_atom_count += 1
                ch = line[21]
                resi = int(line[22:26])
                resn = line[17:20].strip()
                aname = line[12:16].strip()
                key = (ch, resi)
                if key in target_keys:
                    if resn != target_keys[key]:
                        raise ValueError(f"Residue name mismatch at {key}: expected {target_keys[key]}, got {resn}")
                    res_atoms[key][aname] = line
                    if aname in BACKBONE_KEEP_IN_RIGID:
                        rigid_lines.append(line)
                        rigid_atom_count += 1
                else:
                    rigid_lines.append(line)
                    rigid_atom_count += 1
            elif line.startswith(("TER", "REMARK", "END")):
                rigid_lines.append(line)

    flex_lines = []
    serial = 1
    tor_idx = 1
    total_tors = 0
    all_flex_heavy = []

    for ch, resi, resn in flex_spec:
        block, serial, tor_idx, used, n_tor, hcoords = build_flex_residue_block(
            resn, ch, resi, res_atoms[(ch, resi)], serial, tor_idx
        )
        flex_lines.extend(block)
        total_tors += n_tor
        all_flex_heavy.extend(hcoords)

    flex_atom_count = serial - 1
    if rigid_atom_count + flex_atom_count != full_atom_count:
        raise ValueError(
            f"Atom conservation failed: rigid({rigid_atom_count}) + flex({flex_atom_count}) != full({full_atom_count})"
        )

    out_rigid.parent.mkdir(parents=True, exist_ok=True)
    out_flex.parent.mkdir(parents=True, exist_ok=True)
    out_rigid.write_text("".join(rigid_lines))
    out_flex.write_text("".join(flex_lines))

    return {
        "full_atoms": full_atom_count,
        "rigid_atoms": rigid_atom_count,
        "flex_atoms": flex_atom_count,
        "total_active_torsions": total_tors,
        "flex_heavy_coords": np.array(all_flex_heavy),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--box-config", default="10177/trackb_prep/pockets/box_configs.json")
    parser.add_argument("--step3-pdbqt-dir", default="10177/trackb_step3/receptors/pdbqt")
    parser.add_argument("--out-dir", default=None, help="Required isolated output directory (protected default disabled)")
    parser.add_argument("--repo-root", default=None, help="Repository root override")
    parser.add_argument("--flex-padding", type=float, default=4.0)
    args = parser.parse_args()

    repo_root = get_repo_root(args.repo_root)
    out_dir = require_out_path_or_exit(args.out_dir, "--out-dir", "trackb_step4_prep_receptors.py")
    planned = [out_dir, out_dir / "step4_receptor_configs.json"] + [out_dir / arm for arm in FLEX_CONFIGS]
    enforce_safe_write_targets(planned, repo_root=repo_root)
    if np is None:
        sys.exit("ERROR: numpy is required to execute trackb_step4_prep_receptors.py")

    box_cfg = json.load(open(args.box_config))
    step3_dir = Path(args.step3_pdbqt_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    master = {
        "source_box_config": args.box_config,
        "flex_padding_A": args.flex_padding,
        "flex_arms": {},
        "frames": {},
    }

    for arm_name, arm_info in FLEX_CONFIGS.items():
        master["flex_arms"][arm_name] = {
            "box": arm_info["box"],
            "description": arm_info["description"],
            "residues": [f"{ch}:{resn}{resi}" for ch, resi, resn in arm_info["residues"]],
            "n_residues": len(arm_info["residues"]),
        }

    for frame_id in sorted(box_cfg["frames"].keys()):
        finfo = box_cfg["frames"][frame_id]
        full_pdbqt = step3_dir / f"{frame_id}_core_RKP.pdbqt"
        if not full_pdbqt.exists():
            sys.exit(f"ERROR: missing {full_pdbqt}")

        frame_entry = {
            "full_rigid_pdbqt": str(full_pdbqt),
            "boxes": {},
            "flex_arms": {},
        }

        for bname in ("box1", "box2"):
            b = finfo[bname]
            cx, cy, cz = b["center_x"], b["center_y"], b["center_z"]
            hx, hy, hz = b["size_x"] / 2.0, b["size_y"] / 2.0, b["size_z"] / 2.0
            frame_entry["boxes"][bname] = {
                "center": [round(cx, 3), round(cy, 3), round(cz, 3)],
                "size": [round(b["size_x"], 3), round(b["size_y"], 3), round(b["size_z"], 3)],
                "box_min": [round(cx - hx, 3), round(cy - hy, 3), round(cz - hz, 3)],
                "box_max": [round(cx + hx, 3), round(cy + hy, 3), round(cz + hz, 3)],
            }

        for arm_name, arm_info in FLEX_CONFIGS.items():
            bname = arm_info["box"]
            arm_dir = out_dir / arm_name
            out_rigid = arm_dir / f"{frame_id}_{arm_name}_rigid.pdbqt"
            out_flex = arm_dir / f"{frame_id}_{arm_name}_flex.pdbqt"

            stats = split_receptor_pdbqt(full_pdbqt, arm_info["residues"], out_rigid, out_flex)
            lig_min = np.array(frame_entry["boxes"][bname]["box_min"])
            lig_max = np.array(frame_entry["boxes"][bname]["box_max"])
            fcoords = stats["flex_heavy_coords"]
            flex_min = fcoords.min(axis=0) - args.flex_padding
            flex_max = fcoords.max(axis=0) + args.flex_padding
            grid_min = np.minimum(lig_min, flex_min)
            grid_max = np.maximum(lig_max, flex_max)

            frame_entry["flex_arms"][arm_name] = {
                "rigid_pdbqt": str(out_rigid),
                "flex_pdbqt": str(out_flex),
                "full_atoms": stats["full_atoms"],
                "rigid_atoms": stats["rigid_atoms"],
                "flex_atoms": stats["flex_atoms"],
                "total_active_torsions": stats["total_active_torsions"],
                "ligbox_min": [round(float(x), 3) for x in lig_min],
                "ligbox_max": [round(float(x), 3) for x in lig_max],
                "box_min": [round(float(x), 3) for x in grid_min],
                "box_max": [round(float(x), 3) for x in grid_max],
                "grid_size": [round(float(x), 3) for x in (grid_max - grid_min)],
            }

        master["frames"][frame_id] = frame_entry
        print(
            f"[{frame_id}] "
            + " | ".join(
                f"{arm}: flex_atoms={frame_entry['flex_arms'][arm]['flex_atoms']},"
                f"tors={frame_entry['flex_arms'][arm]['total_active_torsions']},"
                f"grid={frame_entry['flex_arms'][arm]['grid_size']}"
                for arm in FLEX_CONFIGS
            )
        )

    cfg_path = out_dir / "step4_receptor_configs.json"
    with cfg_path.open("w") as f:
        json.dump(master, f, indent=2)
    print(f"\nSaved {cfg_path} (10 frames x {len(FLEX_CONFIGS)} flex arms = ALL VERIFIED).")


if __name__ == "__main__":
    main()
