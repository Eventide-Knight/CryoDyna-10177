#!/usr/bin/env python3
"""Isolated Step 3.2 dynamic 3D audit of legacy Box 1 Top-50 poses overlaid on relaxed ACE/NME caps.

Replaces hardcoded 10-case STEP21_CAP_CLASH_IDS in frozen phase3_step2_2_audit_all.py L87-91.
Pure Python 3.10 standard library (no numpy/pandas/scipy required).

Real 3D coordinate sources (per S3-05):
  1. 10177/trackb_step4/analysis/step4_box1_top50_refined_3d.csv (cross-checked against
     10177/phase3/step2_1/ligands_vs_termini_and_gaps.csv) for legacy box1_flex5 Top-50 mol_id + best frame.
  2. 10177/trackb_step4/docking/box1_flex5/<frame>/poses/<mol_id>_out.pdbqt first MODEL 0 heavy atoms.
  3. 10177/phase3/step1_3/relaxed_pdbs/<frame>_relaxed_acemne.pdb 23 ACE/NME heavy atoms.
  4. NEVER reads `is_step21_cap_clash` from box1_legacy_vs_relaxed_comparison.csv as truth.
  5. Raises explicit InsufficientEvidenceError ("证据不足") if any source PDBQT/PDB is missing.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import assert_safe_write_targets, default_isolated_out_dir, enforce_safe_write_targets, get_repo_root

_CANONICAL_UINT_RE = re.compile(r"^(?:0|[1-9]\d*)$")


class InsufficientEvidenceError(RuntimeError):
    """Raised when required 3D coordinate sources (legacy PDBQT or relaxed PDB) are missing."""


def _r4(d: Decimal) -> float:
    return float(d.quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP))


def parse_pdbqt_model0_with_header(path: Path) -> Tuple[int, int, List[Tuple[float, float, float, str]]]:
    """Strictly parse the first MODEL block from a ligand PDBQT and verify literal MODEL 0 & block_order=1."""
    atoms: List[Tuple[float, float, float, str]] = []
    seen_model = False
    in_model = False
    first_model_id: Optional[int] = None
    block_order = 0
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("MODEL"):
                if seen_model:
                    break
                seen_model = True
                in_model = True
                block_order = 1
                parts = line.split()
                if len(parts) != 2 or parts[0] != "MODEL" or not _CANONICAL_UINT_RE.match(parts[1]):
                    raise InsufficientEvidenceError(
                        f"证据不足: invalid MODEL header '{line.strip()}' in {path}"
                    )
                first_model_id = int(parts[1])
                if first_model_id != 0 or parts[1] != "0":
                    raise InsufficientEvidenceError(
                        f"证据不足: expected first MODEL block literal id 0 (block_order=1), "
                        f"got '{line.strip()}' in {path}"
                    )
            elif line.startswith("ENDMDL") and in_model:
                break
            elif line.startswith(("ATOM", "HETATM")):
                if not seen_model:
                    raise InsufficientEvidenceError(
                        f"证据不足: missing MODEL header before ATOM/HETATM records in {path}"
                    )
                aname = line[12:16].strip()
                atype = line[77:79].strip() if len(line) >= 79 else ""
                is_h = (atype in ("H", "HD", "HS")) or aname.startswith("H") or (
                    len(aname) >= 2 and aname[0].isdigit() and aname[1] == "H"
                )
                if is_h:
                    continue
                atoms.append((float(line[30:38]), float(line[38:46]), float(line[46:54]), aname))
    if not seen_model or first_model_id is None:
        raise InsufficientEvidenceError(f"证据不足: missing MODEL header in {path}")
    if not atoms:
        raise InsufficientEvidenceError(f"证据不足: no heavy atoms parsed from MODEL 0 in {path}")
    return first_model_id, block_order, atoms


def _parse_pdbqt_model0_heavy(path: Path) -> List[Tuple[float, float, float, str]]:
    _, _, atoms = parse_pdbqt_model0_with_header(path)
    return atoms


def _parse_relaxed_acemne_caps(path: Path) -> List[Tuple[float, float, float, str]]:
    caps: List[Tuple[float, float, float, str]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.startswith(("ATOM", "HETATM")):
                continue
            rn = line[17:20].strip()
            if rn not in ("ACE", "NME"):
                continue
            an = line[12:16].strip()
            el = line[76:78].strip() if len(line) >= 78 else an[0]
            if el == "H" or an.startswith("H") or (len(an) >= 2 and an[0].isdigit() and an[1] == "H"):
                continue
            label = f"{line[21]}:{rn}{int(line[22:26].strip())}"
            caps.append((float(line[30:38]), float(line[38:46]), float(line[46:54]), label))
    if len(caps) != 23:
        raise InsufficientEvidenceError(
            f"证据不足: expected 23 ACE/NME heavy cap atoms in {path}, found {len(caps)}"
        )
    return caps


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Isolated 3D audit of legacy Box 1 Top-50 vs relaxed ACE/NME caps.")
    p.add_argument("--repo-root", default=None, help="Repository root override")
    p.add_argument(
        "--out-dir",
        default=None,
        help="Isolated output directory (defaults to a fresh /tmp/cryodyna_repro_cap_* directory)",
    )
    p.add_argument("--legacy-dock-root", default=None, help="Optional override for legacy box1_flex5 docking root")
    p.add_argument("--relaxed-pdb-dir", default=None, help="Optional override for relaxed_pdbs dir")
    return p


def planned_write_targets(out_dir: Path) -> List[Path]:
    return [
        out_dir,
        out_dir / "cap_overlay_audit.csv",
        out_dir / "cap_overlay_summary.json",
    ]


def resolve_and_guard_targets(args: argparse.Namespace) -> Tuple[Path, Path]:
    repo_root = get_repo_root(args.repo_root)
    out_dir = Path(args.out_dir) if args.out_dir else default_isolated_out_dir("cryodyna_repro_cap")
    enforce_safe_write_targets(planned_write_targets(out_dir), repo_root=repo_root)
    return repo_root, out_dir


def run_cap_overlay_audit(
    repo_root: Path,
    out_dir: Path,
    legacy_dock_root: Optional[Path] = None,
    relaxed_pdb_dir: Optional[Path] = None,
) -> dict:
    assert_safe_write_targets(planned_write_targets(out_dir), repo_root=repo_root)
    top50_csv = repo_root / "10177/trackb_step4/analysis/step4_box1_top50_refined_3d.csv"
    step21_csv = repo_root / "10177/phase3/step2_1/ligands_vs_termini_and_gaps.csv"
    comp_csv = repo_root / "10177/phase3/step2_2/box1_legacy_vs_relaxed_comparison.csv"
    decomp_leg_csv = repo_root / "10177/phase3/step2_2/dsdpflex_energy_decomp_box1_legacy.csv"
    decomp_rel_csv = repo_root / "10177/phase3/step2_2/dsdpflex_energy_decomp_box1_relaxed.csv"

    dock_root = legacy_dock_root if legacy_dock_root is not None else (repo_root / "10177/trackb_step4/docking/box1_flex5")
    rel_dir = relaxed_pdb_dir if relaxed_pdb_dir is not None else (repo_root / "10177/phase3/step1_3/relaxed_pdbs")

    for req in (top50_csv, step21_csv, comp_csv, decomp_leg_csv, decomp_rel_csv):
        if not req.is_file():
            raise InsufficientEvidenceError(f"证据不足: missing required input CSV {req}")

    with top50_csv.open(encoding="utf-8") as f:
        top50_rows = list(csv.DictReader(f))
    if len(top50_rows) != 50:
        raise InsufficientEvidenceError(f"证据不足: expected 50 rows in {top50_csv}, found {len(top50_rows)}")

    # Cross-check Top-50 (mol_id, frame) against Step 2.1 ligands_vs_termini_and_gaps.csv
    with step21_csv.open(encoding="utf-8") as f:
        s21_top50 = {
            r["mol_id"]: r["frame"]
            for r in csv.DictReader(f)
            if r["site"] == "Box1" and r["arm"] == "box1_flex5" and r["is_top50"].strip().lower() == "true"
        }
    top50_map = {r["mol_id"]: r["dsdpflex_best_frame"] for r in top50_rows}
    if s21_top50 != top50_map:
        raise InsufficientEvidenceError(
            "证据不足: mismatch between step4_box1_top50_refined_3d.csv and ligands_vs_termini_and_gaps.csv"
        )

    # Display-only supplementary metrics (NEVER read is_step21_cap_clash!)
    with comp_csv.open(encoding="utf-8") as f:
        comp_display = {
            r["mol_id"]: {
                "same_frame_pose_rmsd_A": (
                    None if r["same_frame_pose_rmsd_leg_vs_rel_A"].strip() in ("", "nan", "NaN")
                    else round(float(r["same_frame_pose_rmsd_leg_vs_rel_A"]), 3)
                ),
                "shift_rel_vs_leg_flx_f234": round(float(r["shift_rel_vs_leg_flx_f234"]), 4),
                "rel_net_best_frame": r["rel_net_best_phys_frame"],
            }
            for r in csv.DictReader(f)
        }
    with decomp_leg_csv.open(encoding="utf-8") as f:
        dec_leg = {(r["frame"], r["mol_id"]): r for r in csv.DictReader(f)}
    with decomp_rel_csv.open(encoding="utf-8") as f:
        dec_rel = {(r["frame"], r["mol_id"]): r for r in csv.DictReader(f)}

    caps_cache: Dict[str, List[Tuple[float, float, float, str]]] = {}
    audit_rows: List[dict] = []

    for row in top50_rows:
        mid = row["mol_id"]
        frame = row["dsdpflex_best_frame"]
        pose_p = dock_root / frame / "poses" / f"{mid}_out.pdbqt"
        cap_p = rel_dir / f"{frame}_relaxed_acemne.pdb"
        if not pose_p.is_file():
            raise InsufficientEvidenceError(f"证据不足: missing legacy pose 3D coordinate file {pose_p}")
        if not cap_p.is_file():
            raise InsufficientEvidenceError(f"证据不足: missing relaxed ACE/NME 3D coordinate file {cap_p}")

        pdbqt_model_id, block_order, lig_atoms = parse_pdbqt_model0_with_header(pose_p)
        if frame not in caps_cache:
            caps_cache[frame] = _parse_relaxed_acemne_caps(cap_p)
        cap_atoms = caps_cache[frame]

        best_d2 = float("inf")
        best_cap = ""
        for lx, ly, lz, _ in lig_atoms:
            for cx, cy, cz, clab in cap_atoms:
                d2 = (lx - cx) ** 2 + (ly - cy) ** 2 + (lz - cz) ** 2
                if d2 < best_d2:
                    best_d2 = d2
                    best_cap = clab
        dmin = math.sqrt(best_d2)

        disp = comp_display.get(mid, {})
        same_fr_rep_diff = None
        same_fr_net_diff = None
        if (frame, mid) in dec_leg and (frame, mid) in dec_rel:
            same_fr_rep_diff = _r4(
                Decimal(dec_rel[(frame, mid)]["reported_score"]) - Decimal(dec_leg[(frame, mid)]["reported_score"])
            )
            same_fr_net_diff = _r4(
                Decimal(dec_rel[(frame, mid)]["net_score_penalized"]) - Decimal(dec_leg[(frame, mid)]["net_score_penalized"])
            )

        audit_rows.append({
            "mol_id": mid,
            "legacy_best_frame": frame,
            "pdbqt_model_id": pdbqt_model_id,
            "block_order": block_order,
            "min_dist_to_relaxed_cap_A": round(dmin, 3),
            "nearest_cap": best_cap,
            "lt_3p0_A": dmin < 3.0,
            "lt_2p0_A": dmin < 2.0,
            "same_frame_relaxed_minus_legacy_reported": same_fr_rep_diff,
            "same_frame_relaxed_minus_legacy_net": same_fr_net_diff,
            "same_frame_pose_rmsd_A": disp.get("same_frame_pose_rmsd_A"),
            "rel_net_best_frame": disp.get("rel_net_best_frame", ""),
            "legacy_pose_pdbqt": str(pose_p),
            "relaxed_cap_pdb": str(cap_p),
        })

    audit_rows.sort(key=lambda r: (r["min_dist_to_relaxed_cap_A"], r["mol_id"]))
    lt3 = [r for r in audit_rows if r["lt_3p0_A"]]
    lt2 = [r for r in audit_rows if r["lt_2p0_A"]]

    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "cap_overlay_audit.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(audit_rows[0].keys()))
        w.writeheader()
        w.writerows(audit_rows)

    by_id = {r["mol_id"]: r for r in audit_rows}
    summary = {
        "revision": "step3_2_repro_dynamic_3d_coordinates",
        "disclaimer": (
            "Counterfactual overlay of uncapped legacy Step 4 Top-50 MODEL 0 poses onto Step 1.3 "
            "relaxed ACE/NME caps; NOT an actual collision during uncapped legacy docking."
        ),
        "n_top50_checked": len(audit_rows),
        "all_pdbqt_model_id_zero": all(r["pdbqt_model_id"] == 0 for r in audit_rows),
        "all_block_order_one": all(r["block_order"] == 1 for r in audit_rows),
        "n_lt_3p0_A": len(lt3),
        "n_lt_2p0_A": len(lt2),
        "lt_3p0_members_sorted": [
            {"mol_id": r["mol_id"], "min_dist_A": r["min_dist_to_relaxed_cap_A"], "nearest_cap": r["nearest_cap"]}
            for r in lt3
        ],
        "lt_2p0_ids": [r["mol_id"] for r in lt2],
        "counterexample_IPPIDB_1430": by_id["IPPIDB_1430"],
    }
    (out_dir / "cap_overlay_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def main() -> int:
    args = build_parser().parse_args()
    repo_root, out_dir = resolve_and_guard_targets(args)
    try:
        summary = run_cap_overlay_audit(
            repo_root,
            out_dir,
            legacy_dock_root=Path(args.legacy_dock_root) if args.legacy_dock_root else None,
            relaxed_pdb_dir=Path(args.relaxed_pdb_dir) if args.relaxed_pdb_dir else None,
        )
    except InsufficientEvidenceError as exc:
        print(str(exc), file=sys.stderr)
        return 4
    print(
        f"REPRO_CAP_OVERLAY_OK out_dir={out_dir} "
        f"lt3={summary['n_lt_3p0_A']} lt2={summary['n_lt_2p0_A']} "
        f"ids={[m['mol_id'] for m in summary['lt_3p0_members_sorted']]}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
