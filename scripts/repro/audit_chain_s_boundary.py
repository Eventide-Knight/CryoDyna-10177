#!/usr/bin/env python3
"""Isolated Step 3.2 boundary audit reading Chain S (158-167) spatial-distance candidate.

Replaces frozen phase3_step2_1_chain_and_boundary_audit.py L974-994 (which read Chain J).
Pure Python 3.10 standard library (no numpy/pandas/scipy required).
Explicitly marks Chain S (158-167) as spatial-distance candidate only, NOT domain-swap proof.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import assert_safe_write_targets, default_isolated_out_dir, enforce_safe_write_targets, get_repo_root


def _dist(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _locate_6cm9_pdb(repo_root: Path) -> Path:
    candidates = [
        repo_root / "projects/struct_prior/10177/6cm9_C3_rename_clean_centered.pdb",
        repo_root / "data_10177/6cm9_C3_rename_clean_centered.pdb",
    ]
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(f"6CM9 PDB not found in any candidate path: {candidates}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Isolated Chain S (158-167) spatial-distance boundary audit.")
    p.add_argument("--repo-root", default=None, help="Repository root override")
    p.add_argument(
        "--out-dir",
        default=None,
        help="Isolated output directory (defaults to a fresh /tmp/cryodyna_repro_chain_s_* directory)",
    )
    return p


def planned_write_targets(out_dir: Path) -> List[Path]:
    return [
        out_dir,
        out_dir / "chain_s_boundary_audit.csv",
        out_dir / "chain_s_boundary_summary.json",
    ]


def resolve_and_guard_targets(args: argparse.Namespace) -> Tuple[Path, Path]:
    repo_root = get_repo_root(args.repo_root)
    out_dir = Path(args.out_dir) if args.out_dir else default_isolated_out_dir("cryodyna_repro_chain_s")
    enforce_safe_write_targets(planned_write_targets(out_dir), repo_root=repo_root)
    return repo_root, out_dir


def run_chain_s_audit(repo_root: Path, out_dir: Path) -> dict:
    assert_safe_write_targets(planned_write_targets(out_dir), repo_root=repo_root)
    pdb_path = _locate_6cm9_pdb(repo_root)
    wanted = {
        ("R", 148, "C"),
        ("R", 180, "N"),
        ("S", 158, "N"),
        ("S", 167, "C"),
        ("J", 158, "N"),
        ("J", 167, "C"),
    }
    atoms: Dict[Tuple[str, int, str], Tuple[float, float, float]] = {}
    with pdb_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("ENDMDL"):
                break
            if not line.startswith("ATOM"):
                continue
            ch = line[21]
            rid = int(line[22:26].strip())
            an = line[12:16].strip()
            k = (ch, rid, an)
            if k in wanted:
                atoms[k] = (float(line[30:38]), float(line[38:46]), float(line[46:54]))

    missing = sorted(wanted - set(atoms))
    if missing:
        raise ValueError(f"Missing expected atoms in {pdb_path}: {missing}")

    d_r148_s158 = round(_dist(atoms[("R", 148, "C")], atoms[("S", 158, "N")]), 2)
    d_s167_r180 = round(_dist(atoms[("S", 167, "C")], atoms[("R", 180, "N")]), 2)
    d_r148_j158 = round(_dist(atoms[("R", 148, "C")], atoms[("J", 158, "N")]), 2)
    d_j167_r180 = round(_dist(atoms[("J", 167, "C")], atoms[("R", 180, "N")]), 2)

    rows = [
        {
            "source_pdb": str(pdb_path),
            "candidate_chain": "S",
            "candidate_res_range": "158-167",
            "R148_C_to_cand158_N_A": d_r148_s158,
            "cand167_C_to_R180_N_A": d_s167_r180,
            "classification": "spatial_distance_candidate_only_not_domain_swap_proof",
        },
        {
            "source_pdb": str(pdb_path),
            "candidate_chain": "J",
            "candidate_res_range": "158-167",
            "R148_C_to_cand158_N_A": d_r148_j158,
            "cand167_C_to_R180_N_A": d_j167_r180,
            "classification": "legacy_script_L974_994_comparison_only_wrong_protomer",
        },
    ]

    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "chain_s_boundary_audit.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = {
        "revision": "step3_2_repro_chain_s_boundary",
        "source_pdb": str(pdb_path),
        "R148_C_to_S158_N_A": d_r148_s158,
        "S167_C_to_R180_N_A": d_s167_r180,
        "legacy_comparison_R148_C_to_J158_N_A": d_r148_j158,
        "legacy_comparison_J167_C_to_R180_N_A": d_j167_r180,
        "classification": "spatial_distance_candidate_only_not_domain_swap_proof",
        "note": (
            "Chain S (158-167) is geometrically closer to the Chain R 148..180 gap than Chain J, "
            "but this is a spatial-distance candidate only and NOT domain-swap proof. "
            "Frozen phase3_step2_1_chain_and_boundary_audit.py L974-994 remains read-only."
        ),
    }
    (out_dir / "chain_s_boundary_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def main() -> int:
    args = build_parser().parse_args()
    repo_root, out_dir = resolve_and_guard_targets(args)
    summary = run_chain_s_audit(repo_root, out_dir)
    print(
        f"REPRO_CHAIN_S_OK out_dir={out_dir} "
        f"R148->S158={summary['R148_C_to_S158_N_A']}A "
        f"S167->R180={summary['S167_C_to_R180_N_A']}A"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
