#!/usr/bin/env python3
"""Isolated Step 3.2 revision of ranking stats, pure-score residuals, and cited-case pose QC.

Pure Python 3.10 standard library (no numpy/pandas/scipy required).
Fixes two documented Step 2.3.4 handoff瑕疵 while keeping historical audit原件 untouched:
  1. Replaces legacy `model_index=1` with explicit `pdbqt_model_id=0` and `block_order=1`
     across all 66 cited-case pose binding rows (clarifying `MODEL 0 = top1`).
  2. Renames residual audit to `audit_pure_score_residuals_and_debug`, explicitly separating
     `reported_score vs pure_lig_norm` residuals from `reported_score vs heuristic_net` diffs
     with Decimal ROUND_HALF_UP 4-decimal formatting (exact median 0.16875 -> 0.1688,
     pure max 0.7827, net max 15.0832, 21/21 --rescore missing gnina).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import time
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import assert_safe_write_targets, default_isolated_out_dir, enforce_safe_write_targets, get_repo_root

_CANONICAL_UINT_RE = re.compile(r"^(?:0|[1-9]\d*)$")


class PoseHeaderEvidenceError(RuntimeError):
    """Raised when a ligand PDBQT pose has missing, invalid, or non-0 first MODEL header."""

PROBE_IDS = [
    "PROBE_DLC27_CID1363752",
    "PROBE_D1_CID308963",
    "PROBE_B9_CID4553981",
    "PROBE_ConcanamycinA_CID6438151",
    "PROBE_BafilomycinA1_CID6436223",
]

CHIMERAX_CITED_BOX1_IDS = [
    "EDRUG3D_1983",
    "IPPIDB_468",
    "IPPIDB_2014",
    "IPPIDB_270",
    "IPPIDB_904",
    "IPPIDB_846",
    "IPPIDB_732",
    "IPPIDB_1920",
    "EDRUG3D_2175",
]


def _r4_dec(val: Decimal) -> Decimal:
    return val.quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)


def _as_bool(raw: Any) -> bool:
    return str(raw).strip().lower() in ("true", "1", "yes")


def _is_blank(raw: Any) -> bool:
    s = str(raw).strip().lower()
    return s in ("", "nan", "none", "null")


def _median_decimal(vals: Sequence[Decimal]) -> Decimal:
    s = sorted(vals)
    n = len(s)
    if n == 0:
        raise ValueError("Empty sequence for median")
    if n % 2 == 1:
        return s[n // 2]
    return (s[n // 2 - 1] + s[n // 2]) / Decimal(2)


def _spearman_rho(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Exact tie-aware Spearman rank correlation in pure stdlib."""
    def _ranks(arr: Sequence[float]) -> List[float]:
        indexed = sorted(enumerate(arr), key=lambda kv: kv[1])
        ranks = [0.0] * len(arr)
        i = 0
        n = len(indexed)
        while i < n:
            j = i
            while j + 1 < n and indexed[j + 1][1] == indexed[i][1]:
                j += 1
            avg_r = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                ranks[indexed[k][0]] = avg_r
            i = j + 1
        return ranks

    rx = _ranks(xs)
    ry = _ranks(ys)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return num / (dx * dy) if dx > 0 and dy > 0 else 0.0


def parse_pdbqt_first_block(
    path: Path,
    heavy_only: bool = True,
    require_model_header: bool = False,
    expected_model_id: Optional[int] = 0,
) -> Tuple[Optional[int], List[dict]]:
    """Parse the first MODEL block from a PDBQT file and return (pdbqt_model_id, atom_records).

    When `require_model_header=True` (ligand/flex pose PDBQTs), strictly validates that:
      - a `MODEL <int>` header appears before any ATOM/HETATM record,
      - the token parses as an exact integer (never silently defaulted to 0),
      - if `expected_model_id` is not None, the literal first-block MODEL id matches it,
      - the parsed block is non-empty.
    Raises PoseHeaderEvidenceError ("证据不足: ...") on any header defect.
    """
    atoms: List[dict] = []
    in_model = False
    seen_model = False
    first_model_id: Optional[int] = None
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("MODEL"):
                if seen_model:
                    break
                in_model = True
                seen_model = True
                parts = line.split()
                if len(parts) != 2 or parts[0] != "MODEL" or not _CANONICAL_UINT_RE.match(parts[1]):
                    if require_model_header:
                        raise PoseHeaderEvidenceError(
                            f"证据不足: invalid MODEL header '{line.strip()}' in {path}"
                        )
                    first_model_id = None
                else:
                    first_model_id = int(parts[1])
                    if require_model_header and expected_model_id is not None and (
                        first_model_id != expected_model_id or parts[1] != str(expected_model_id)
                    ):
                        raise PoseHeaderEvidenceError(
                            f"证据不足: expected first MODEL block literal id {expected_model_id} "
                            f"(block_order=1), got '{line.strip()}' in {path}"
                        )
            elif line.startswith("ENDMDL") and in_model:
                break
            elif line.startswith(("ATOM", "HETATM")):
                if require_model_header and not seen_model:
                    raise PoseHeaderEvidenceError(
                        f"证据不足: missing MODEL header before ATOM/HETATM records in {path}"
                    )
                aname = line[12:16].strip()
                rname = line[17:20].strip()
                ch = line[21]
                rid_s = line[22:26].strip()
                rid = int(rid_s) if rid_s and (rid_s.isdigit() or (rid_s[0] == "-" and rid_s[1:].isdigit())) else 0
                atype = line[77:79].strip() if len(line) >= 79 else ""
                is_h = (atype in ("H", "HD", "HS")) or aname.startswith("H") or (
                    len(aname) >= 2 and aname[0].isdigit() and aname[1] == "H"
                )
                if heavy_only and is_h:
                    continue
                atoms.append({
                    "x": float(line[30:38]),
                    "y": float(line[38:46]),
                    "z": float(line[46:54]),
                    "chain": ch,
                    "resid": rid,
                    "resname": rname,
                    "aname": aname,
                    "atype": atype,
                })
    if require_model_header:
        if not seen_model or first_model_id is None:
            raise PoseHeaderEvidenceError(f"证据不足: missing MODEL header in {path}")
        if not atoms:
            raise PoseHeaderEvidenceError(f"证据不足: empty first MODEL block in {path}")
    return first_model_id, atoms


def _min_dist_pair(
    lig_atoms: List[dict],
    rec_atoms: List[dict],
    clash_cutoff: float = 2.0,
) -> Tuple[float, int, str]:
    c2 = clash_cutoff * clash_cutoff
    best_d2 = float("inf")
    best_lig: Optional[dict] = None
    best_rec: Optional[dict] = None
    n_lt = 0
    for la in lig_atoms:
        lx, ly, lz = la["x"], la["y"], la["z"]
        for ra in rec_atoms:
            dx = lx - ra["x"]
            dy = ly - ra["y"]
            dz = lz - ra["z"]
            d2 = dx * dx + dy * dy + dz * dz
            if d2 < c2:
                n_lt += 1
            if d2 < best_d2:
                best_d2 = d2
                best_lig = la
                best_rec = ra
    dmin = math.sqrt(best_d2)
    pair = (
        f"{best_lig['aname']}({best_lig['atype']})--"
        f"{best_rec['chain']}:{best_rec['resname']}{best_rec['resid']}.{best_rec['aname']}"
        if (best_lig and best_rec)
        else ""
    )
    return dmin, n_lt, pair


def _topk_ids(rows: Sequence[dict], key_fn, k: int = 50) -> List[str]:
    ordered = sorted(rows, key=lambda r: (key_fn(r), r["mol_id"]))
    return [r["mol_id"] for r in ordered[:k]]


def compute_historical_4conf_table(rows_b1: List[dict]) -> Tuple[List[dict], dict]:
    frames_4 = ["6CM9_ref", "frame_02", "frame_03", "frame_04"]
    rows_300 = [r for r in rows_b1 if not _as_bool(r["is_neg_ctrl"])]
    rows_284 = [r for r in rows_300 if (not _as_bool(r["is_macrocycle"])) and (not _as_bool(r["pains_flag"]))]
    if len(rows_300) != 300 or len(rows_284) != 284:
        raise RuntimeError(f"Expected 300/284 pools, got {len(rows_300)}/{len(rows_284)}")

    out_rows: List[dict] = []
    lookup: Dict[Tuple[str, str, str], dict] = {}
    for pool_name, pool in [("pool_300", rows_300), ("pool_284", rows_284)]:
        for score_kind, prefix in [("rigid", "rel_rig"), ("flex_reported", "rel_flx"), ("heuristic_net", "rel_net")]:
            cols_4 = [f"{prefix}_{f}" for f in frames_4]
            ens_top50 = set(_topk_ids(pool, lambda r, c=cols_4: min(float(r[k]) for k in c), 50))
            ens_top100 = set(_topk_ids(pool, lambda r, c=cols_4: min(float(r[k]) for k in c), 100))
            for f in frames_4:
                col = f"{prefix}_{f}"
                s_top50 = set(_topk_ids(pool, lambda r, k=col: float(r[k]), 50))
                s_top100 = set(_topk_ids(pool, lambda r, k=col: float(r[k]), 100))
                ov50 = len(s_top50 & ens_top50)
                ov100 = len(s_top100 & ens_top100)
                out_rows.append({
                    "scope_label": "HISTORICAL_4CONF_REPRODUCTION_ONLY",
                    "pool": pool_name,
                    "pool_size": len(pool),
                    "single_ref_frame": f,
                    "score_type": score_kind,
                    "top50_overlap_vs_4conf": ov50,
                    "top50_fixed_pool_non_overlap_pct": round((50 - ov50) / 50.0 * 100.0, 2),
                    "top100_overlap_vs_4conf": ov100,
                    "top100_fixed_pool_non_overlap_pct": round((100 - ov100) / 100.0 * 100.0, 2),
                })
                lookup[(pool_name, f, score_kind)] = {"ov50": ov50, "ov100": ov100}
    return out_rows, lookup


def compute_single_factor_attribution(rows_b1: List[dict], leg_top50_ids: List[str]) -> dict:
    rows_300 = [r for r in rows_b1 if not _as_bool(r["is_neg_ctrl"])]
    rows_284 = [r for r in rows_300 if (not _as_bool(r["is_macrocycle"])) and (not _as_bool(r["pains_flag"]))]
    f3 = ["frame_02", "frame_03", "frame_04"]
    f4 = ["6CM9_ref", "frame_02", "frame_03", "frame_04"]

    def min_cols(r: dict, prefix: str, frames: Sequence[str]) -> float:
        return min(float(r[f"{prefix}_{fr}"]) for fr in frames)

    def pair_stats(pool: List[dict], fn1, fn2) -> dict:
        v1 = [fn1(r) for r in pool]
        v2 = [fn2(r) for r in pool]
        t1 = set(_topk_ids(pool, fn1, 50))
        t2 = set(_topk_ids(pool, fn2, 50))
        return {
            "n": len(pool),
            "spearman_rho": round(_spearman_rho(v1, v2), 4),
            "top50_overlap": len(t1 & t2),
        }

    rel_284_net_top50 = _topk_ids(rows_284, lambda r: min_cols(r, "rel_net", f4), 50)
    retention_12 = sorted(set(leg_top50_ids) & set(rel_284_net_top50))

    return {
        "historical_mixed_reproduction": {
            "pool_300_leg_flx_f234_vs_rel_net_4conf": pair_stats(
                rows_300,
                lambda r: min_cols(r, "leg_flx", f3),
                lambda r: min_cols(r, "rel_net", f4),
            ),
            "legacy_10f_top50_vs_rel_284_4conf_net_top50_retention": len(retention_12),
            "retained_12_ids": retention_12,
        },
        "matched_f234_same_definition_pool_300": {
            "rigid_f234_leg_vs_rel": pair_stats(rows_300, lambda r: min_cols(r, "leg_rig", f3), lambda r: min_cols(r, "rel_rig", f3)),
            "flex_reported_f234_leg_vs_rel": pair_stats(rows_300, lambda r: min_cols(r, "leg_flx", f3), lambda r: min_cols(r, "rel_flx", f3)),
            "heuristic_net_f234_leg_vs_rel": pair_stats(rows_300, lambda r: min_cols(r, "leg_net", f3), lambda r: min_cols(r, "rel_net", f3)),
        },
        "matched_f234_same_definition_pool_284": {
            "rigid_f234_leg_vs_rel": pair_stats(rows_284, lambda r: min_cols(r, "leg_rig", f3), lambda r: min_cols(r, "rel_rig", f3)),
            "flex_reported_f234_leg_vs_rel": pair_stats(rows_284, lambda r: min_cols(r, "leg_flx", f3), lambda r: min_cols(r, "rel_flx", f3)),
            "heuristic_net_f234_leg_vs_rel": pair_stats(rows_284, lambda r: min_cols(r, "leg_net", f3), lambda r: min_cols(r, "rel_net", f3)),
        },
    }


def audit_pure_score_residuals_and_debug(repo_root: Path) -> dict:
    """Clarified Step 3.2 revision of legacy L264 residual audit.

    Explicitly separates:
      - `reported_score vs pure_lig_norm` (reconstructed pure ligand score residuals)
      - `reported_score vs net_score_penalized` (post-hoc heuristic net-score difference)
    using exact Decimal arithmetic with ROUND_HALF_UP 4-decimal formatting.
    """
    step2_2 = repo_root / "10177/phase3/step2_2"
    with (step2_2 / "dsdpflex_energy_decomp_box1_legacy.csv").open(encoding="utf-8") as f:
        leg_rows = list(csv.DictReader(f))
    with (step2_2 / "dsdpflex_energy_decomp_box1_relaxed.csv").open(encoding="utf-8") as f:
        rel_rows = list(csv.DictReader(f))

    leg_pure = [abs(Decimal(r["reported_score"]) - Decimal(r["pure_lig_norm"])) for r in leg_rows]
    rel_pure = [abs(Decimal(r["reported_score"]) - Decimal(r["pure_lig_norm"])) for r in rel_rows]
    leg_net = [abs(Decimal(r["reported_score"]) - Decimal(r["net_score_penalized"])) for r in leg_rows]
    rel_net = [abs(Decimal(r["reported_score"]) - Decimal(r["net_score_penalized"])) for r in rel_rows]

    med_leg_pure = _median_decimal(leg_pure)
    med_rel_pure = _median_decimal(rel_pure)
    med_leg_net = _median_decimal(leg_net)
    med_rel_net = _median_decimal(rel_net)

    dbg = json.loads((step2_2 / "debug_probe/dsdpflex_debug_probe.json").read_text(encoding="utf-8"))
    n_rescore = 0
    n_missing_gnina = 0
    for mol_entry in dbg.values():
        if not isinstance(mol_entry, dict):
            continue
        for run_name, run_info in mol_entry.items():
            if "rescore" in run_name and isinstance(run_info, dict):
                n_rescore += 1
                if "gnina: not found" in str(run_info.get("stdout_head", "")):
                    n_missing_gnina += 1

    return {
        "rounding_policy": "Decimal ROUND_HALF_UP (4 decimals) on rounded CSV columns",
        "legacy_pure_lig_norm_residual": {
            "n_rows": len(leg_pure),
            "median_exact": str(med_leg_pure),
            "median_r4": float(_r4_dec(med_leg_pure)),
            "max_r4": float(_r4_dec(max(leg_pure))),
        },
        "relaxed_pure_lig_norm_residual": {
            "n_rows": len(rel_pure),
            "median_exact": str(med_rel_pure),
            "median_r4": float(_r4_dec(med_rel_pure)),
            "max_r4": float(_r4_dec(max(rel_pure))),
        },
        "legacy_reported_vs_heuristic_net_diff": {
            "median_r4": float(_r4_dec(med_leg_net)),
            "max_r4": float(_r4_dec(max(leg_net))),
        },
        "relaxed_reported_vs_heuristic_net_diff": {
            "median_r4": float(_r4_dec(med_rel_net)),
            "max_r4": float(_r4_dec(max(rel_net))),
        },
        "debug_probe_rescore_runs_total": n_rescore,
        "debug_probe_rescore_missing_gnina": n_missing_gnina,
        "status_2_2_E1": (
            "WITHDRAWN: report-time leak & --rank_ligand_only sign-bug inference "
            "(21/21 --rescore lacked gnina; heuristic net score is post-hoc reranking only)."
        ),
    }


def _load_relaxed_cap_heavy(repo_root: Path, frame: str, cache: Dict[str, List[dict]]) -> List[dict]:
    if frame not in cache:
        pdb = repo_root / "10177/phase3/step1_3/relaxed_pdbs" / f"{frame}_relaxed_acemne.pdb"
        caps: List[dict] = []
        with pdb.open("r", encoding="utf-8") as f:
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
                caps.append({
                    "x": float(line[30:38]),
                    "y": float(line[38:46]),
                    "z": float(line[46:54]),
                    "chain": line[21],
                    "resid": int(line[22:26].strip()),
                    "resname": rn,
                    "aname": an,
                    "atype": el,
                })
        cache[frame] = caps
    return cache[frame]


def _audit_box2_neg_clashes(repo_root: Path, box_relax: dict) -> List[dict]:
    step2_2 = repo_root / "10177/phase3/step2_2"
    dock_root = step2_2 / "relaxed_control/docking"
    with (step2_2 / "box2_specificity_and_relaxed_audit.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    frames_b2 = ["6CM9_ref", "frame_02", "frame_03", "frame_04", "frame_09", "frame_09_preNVT"]
    neg_clashes: List[dict] = []
    for fr in frames_b2:
        rigid_p = repo_root / box_relax["frames"][fr]["flex_arms"]["box2_w113"]["rigid_pdbqt"]
        _, st_rig = parse_pdbqt_first_block(rigid_p, heavy_only=True)
        for row in rows:
            if row["receptor_set"] != "relaxed_acemne" or row["arm"] != "box2_w113" or row["frame"] != fr:
                continue
            if float(row["min_lig_prot_dist_A"]) >= 2.2:
                continue
            mid = row["mol_id"]
            if mid in PROBE_IDS or float(row["reported_score"]) >= 0.0:
                continue
            lig_p = dock_root / "box2_w113" / fr / "poses" / f"{mid}_out.pdbqt"
            flx_p = dock_root / "box2_w113" / fr / "flex_poses" / f"{mid}_flex.pdbqt"
            _, st_lig = parse_pdbqt_first_block(lig_p, heavy_only=True, require_model_header=True, expected_model_id=0)
            _, st_flx = parse_pdbqt_first_block(flx_p, heavy_only=True, require_model_header=True, expected_model_id=0)
            dmin, n_lt2, pair = _min_dist_pair(st_lig, st_rig + st_flx, 2.0)
            if dmin < 2.0:
                neg_clashes.append({
                    "frame": fr,
                    "mol_id": mid,
                    "reported_score": round(float(row["reported_score"]), 4),
                    "min_heavy_dist_A": round(dmin, 3),
                    "n_pairs_lt2p0": n_lt2,
                    "closest_pair": pair,
                })
    return neg_clashes


def bind_and_qc_single_pose(
    repo_root: Path,
    receptor_version: str,
    arm: str,
    frame: str,
    mol_id: str,
    box_s4: dict,
    box_relax: dict,
) -> dict:
    """Strictly bind pose and emit explicit pdbqt_model_id (0-based MODEL header) + block_order (1-based)."""
    is_flex = arm in ("box1_flex5", "box2_w113")
    if receptor_version == "relaxed":
        dock_base = repo_root / "10177/phase3/step2_2/relaxed_control/docking" / arm / frame
        cfg_f = box_relax["frames"].get(frame)
        if cfg_f is None:
            return {"binding_status": "MISSING_RECEPTOR_CONFIG", "error": f"frame {frame} not in relaxed_receptor_configs"}
        rigid_p = repo_root / (cfg_f["flex_arms"][arm]["rigid_pdbqt"] if is_flex else cfg_f["full_rigid_pdbqt"])
        box_key = "box1" if arm.startswith("box1") else "box2"
        b = cfg_f["boxes"][box_key]
        b_center = (float(b["center_x"]), float(b["center_y"]), float(b["center_z"]))
        b_size = (float(b["size_x"]), float(b["size_y"]), float(b["size_z"]))
    else:
        dock_base = repo_root / "10177/trackb_step4/docking" / arm / frame
        cfg_f = box_s4["frames"].get(frame)
        if cfg_f is None:
            return {"binding_status": "MISSING_RECEPTOR_CONFIG", "error": f"frame {frame} not in step4_receptor_configs"}
        rigid_p = repo_root / (cfg_f["flex_arms"][arm]["rigid_pdbqt"] if is_flex else cfg_f["full_rigid_pdbqt"])
        box_key = "box1" if arm.startswith("box1") else "box2"
        b = cfg_f["boxes"][box_key]
        b_center = tuple(float(x) for x in b["center"])
        b_size = tuple(float(x) for x in b["size"])

    lig_p = dock_base / "poses" / f"{mol_id}_out.pdbqt"
    flx_p = (dock_base / "flex_poses" / f"{mol_id}_flex.pdbqt") if is_flex else None

    missing = []
    if not lig_p.is_file():
        missing.append(f"lig:{lig_p}")
    if flx_p is not None and not flx_p.is_file():
        missing.append(f"flex:{flx_p}")
    if not rigid_p.is_file():
        missing.append(f"rigid:{rigid_p}")
    if missing:
        return {
            "binding_status": "MISSING_REQUIRED_POSE",
            "receptor_version": receptor_version,
            "arm": arm,
            "frame": frame,
            "mol_id": mol_id,
            "pdbqt_model_id": "",
            "block_order": 1,
            "pose_rank_label": "top1_missing",
            "lig_pdbqt": str(lig_p),
            "flex_pdbqt": str(flx_p) if flx_p else "N/A_rigid",
            "rigid_pdbqt": str(rigid_p),
            "error": "; ".join(missing),
        }

    pdbqt_model_id, st_lig = parse_pdbqt_first_block(
        lig_p, heavy_only=True, require_model_header=True, expected_model_id=0
    )
    _, st_rig = parse_pdbqt_first_block(rigid_p, heavy_only=True, require_model_header=False)
    if flx_p is not None:
        _, st_flx = parse_pdbqt_first_block(
            flx_p, heavy_only=True, require_model_header=True, expected_model_id=0
        )
        st_rec = st_rig + st_flx
    else:
        st_rec = st_rig

    dmin, n_lt2, closest_pair = _min_dist_pair(st_lig, st_rec, 2.0)

    cap_atoms = [a for a in st_rec if a["resname"] in ("ACE", "NME")]
    if cap_atoms:
        cap_d, _, cap_pair = _min_dist_pair(st_lig, cap_atoms, 3.0)
        min_cap_d: Any = round(cap_d, 3)
        nearest_cap = cap_pair.split("--", 1)[1].split(".", 1)[0] if "--" in cap_pair else ""
    else:
        min_cap_d = ""
        nearest_cap = "N/A_uncapped_legacy"

    n_lig = len(st_lig)
    cx = sum(a["x"] for a in st_lig) / n_lig
    cy = sum(a["y"] for a in st_lig) / n_lig
    cz = sum(a["z"] for a in st_lig) / n_lig
    hx, hy, hz = 0.5 * b_size[0], 0.5 * b_size[1], 0.5 * b_size[2]
    centroid_in = abs(cx - b_center[0]) <= hx and abs(cy - b_center[1]) <= hy and abs(cz - b_center[2]) <= hz
    max_out = 0.0
    for a in st_lig:
        ox = max(abs(a["x"] - b_center[0]) - hx, 0.0)
        oy = max(abs(a["y"] - b_center[1]) - hy, 0.0)
        oz = max(abs(a["z"] - b_center[2]) - hz, 0.0)
        ov = math.sqrt(ox * ox + oy * oy + oz * oz)
        if ov > max_out:
            max_out = ov

    return {
        "binding_status": "BOUND_OK",
        "receptor_version": receptor_version,
        "arm": arm,
        "frame": frame,
        "mol_id": mol_id,
        "pdbqt_model_id": pdbqt_model_id,
        "block_order": 1,
        "pose_rank_label": "MODEL_0_equals_top1",
        "n_lig_heavy": n_lig,
        "min_lig_prot_dist_A": round(dmin, 3),
        "n_pairs_lt2p0": n_lt2,
        "closest_lig_prot_pair": closest_pair,
        "min_dist_cap_A": min_cap_d,
        "nearest_cap": nearest_cap,
        "centroid_in_ligbox": centroid_in,
        "max_atom_outside_ligbox_A": round(max_out, 3),
        "lig_pdbqt": str(lig_p),
        "flex_pdbqt": str(flx_p) if flx_p else "N/A_rigid",
        "rigid_pdbqt": str(rigid_p),
        "error": "",
    }


def audit_cited_cases_pose_binding(
    repo_root: Path,
    rows_b1: List[dict],
    b2_neg_clashes: List[dict],
    box_s4: dict,
    box_relax: dict,
) -> Tuple[List[dict], dict]:
    b1_idx = {r["mol_id"]: r for r in rows_b1}
    rel_net_top50 = [r for r in rows_b1 if _as_bool(r["is_relaxed_net_top50"])]
    mismatched_5 = [r for r in rel_net_top50 if r["rel_flx_best_phys_frame"] != r["rel_net_best_phys_frame"]]
    blank_ph_15 = [r for r in rel_net_top50 if _is_blank(r["has_ph74_alert"])]

    # Dynamic 9 legacy cap cases directly from raw PDBQT + relaxed PDB
    with (repo_root / "10177/phase3/step2_1/ligands_vs_termini_and_gaps.csv").open(encoding="utf-8") as f:
        cap_rows = list(csv.DictReader(f))
    cap_cache: Dict[str, List[dict]] = {}
    cap9_items: List[dict] = []
    for r in cap_rows:
        if r["site"] != "Box1" or r["arm"] != "box1_flex5" or not _as_bool(r["is_top50"]):
            continue
        mid, fr = r["mol_id"], r["frame"]
        pose_p = repo_root / "10177/trackb_step4/docking/box1_flex5" / fr / "poses" / f"{mid}_out.pdbqt"
        _, lig_atoms = parse_pdbqt_first_block(pose_p, heavy_only=True, require_model_header=True, expected_model_id=0)
        caps = _load_relaxed_cap_heavy(repo_root, fr, cap_cache)
        dmin, _, pair = _min_dist_pair(lig_atoms, caps, 3.0)
        if dmin < 3.0:
            rb = b1_idx[mid]
            cap9_items.append({
                "mol_id": mid,
                "legacy_best_frame": fr,
                "min_dist_to_relaxed_cap_A": round(dmin, 3),
                "nearest_cap": pair.split("--", 1)[1].split(".", 1)[0],
                "has_same_frame_relaxed_box1": fr in ("frame_02", "frame_03", "frame_04"),
                "rel_flx_best_frame": rb["rel_flx_best_phys_frame"],
                "rel_net_best_frame": rb["rel_net_best_phys_frame"],
            })

    records: List[dict] = []

    def add_record(category: str, rec_ver: str, arm: str, frame: str, mid: str, note: str, ph_status: str) -> None:
        qc = bind_and_qc_single_pose(repo_root, rec_ver, arm, frame, mid, box_s4, box_relax)
        qc["case_category"] = category
        qc["ph74_audit_status"] = ph_status
        qc["note"] = note
        records.append(qc)

    for r in mismatched_5:
        mid = r["mol_id"]
        fr_rep = r["rel_flx_best_phys_frame"]
        fr_net = r["rel_net_best_phys_frame"]
        ph_st = "unassessable_blank_in_step2_2" if _is_blank(r["has_ph74_alert"]) else f"step2_2_smiles_pattern:{r['ph74_alerts']}"
        add_record(
            "rel_net_top50_frame_mismatch_NET_FRAME", "relaxed", "box1_flex5", fr_net, mid,
            f"net_best={fr_net}({float(r['rel_net_best_phys']):.4f}) != report_best={fr_rep}({float(r['rel_flx_best_phys']):.4f})",
            ph_st,
        )
        add_record(
            "rel_net_top50_frame_mismatch_REPORT_FRAME", "relaxed", "box1_flex5", fr_rep, mid,
            f"report_best={fr_rep}({float(r['rel_flx_best_phys']):.4f}) != net_best={fr_net}({float(r['rel_net_best_phys']):.4f})",
            ph_st,
        )

    seen_net = {r["mol_id"] for r in mismatched_5}
    for r in blank_ph_15:
        mid = r["mol_id"]
        if mid in seen_net:
            continue
        fr_net = r["rel_net_best_phys_frame"]
        add_record(
            "rel_net_top50_blank_ph74_unassessable", "relaxed", "box1_flex5", fr_net, mid,
            f"net_best={fr_net}({float(r['rel_net_best_phys']):.4f}); Step 2.2 has_ph74_alert blank -> marked unassessable",
            "unassessable_blank_in_step2_2",
        )

    for item in cap9_items:
        mid = item["mol_id"]
        r = b1_idx[mid]
        ph_st = "unassessable_blank_in_step2_2" if _is_blank(r["has_ph74_alert"]) else f"step2_2_smiles_pattern:{r['ph74_alerts']}"
        add_record(
            "exact_9_cap_case_LEGACY", "legacy", "box1_flex5", item["legacy_best_frame"], mid,
            f"legacy_cap_dist={item['min_dist_to_relaxed_cap_A']}A({item['nearest_cap']})",
            ph_st,
        )
        add_record(
            "exact_9_cap_case_RELAXED_NET_BEST", "relaxed", "box1_flex5", item["rel_net_best_frame"], mid,
            f"rel_net_best={item['rel_net_best_frame']}({float(r['rel_net_best_phys']):.4f})",
            ph_st,
        )

    for mid in CHIMERAX_CITED_BOX1_IDS:
        r = b1_idx[mid]
        fr_net = r["rel_net_best_phys_frame"]
        ph_st = "unassessable_blank_in_step2_2" if _is_blank(r["has_ph74_alert"]) else f"step2_2_smiles_pattern:{r['ph74_alerts']}"
        add_record(
            "chimerax_cited_box1_RELAXED_NET_BEST", "relaxed", "box1_flex5", fr_net, mid,
            f"rel_net_best={fr_net}({float(r['rel_net_best_phys']):.4f})",
            ph_st,
        )

    for item in b2_neg_clashes:
        add_record(
            "box2_w113_negative_score_clash_lt2p0", "relaxed", "box2_w113", item["frame"], item["mol_id"],
            f"score={item['reported_score']} (<0) despite min_dist={item['min_heavy_dist_A']}A ({item['closest_pair']})",
            "not_evaluated_in_step2_2_box2",
        )

    for pid in PROBE_IDS:
        for fr in ("6CM9_ref", "frame_02"):
            add_record(
                "box2_w113_probe_relaxed", "relaxed", "box2_w113", fr, pid,
                f"Box 2 probe geometry/clash QC on relaxed {fr}",
                "unprotonated_neutral_pdbqt_recorded_only",
            )

    summary = {
        "n_rel_net_top50_mismatched_frames": len(mismatched_5),
        "n_rel_net_top50_blank_ph74": len(blank_ph_15),
        "total_cited_pose_records_checked": len(records),
        "bound_ok_count": sum(1 for rec in records if rec["binding_status"] == "BOUND_OK"),
        "all_pdbqt_model_id_zero": all(rec["pdbqt_model_id"] == 0 for rec in records),
        "all_block_order_one": all(rec["block_order"] == 1 for rec in records),
    }
    return records, summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Isolated Step 3.2 audit of ranking stats, pure residuals, and pose QC.")
    p.add_argument("--repo-root", default=None, help="Repository root override")
    p.add_argument(
        "--out-dir",
        default=None,
        help="Isolated output directory (defaults to a fresh /tmp/cryodyna_repro_ranking_* directory)",
    )
    return p


def planned_write_targets(out_dir: Path) -> List[Path]:
    return [
        out_dir,
        out_dir / "ranking_denominators_and_attribution.csv",
        out_dir / "ranking_denominators_and_attribution.json",
        out_dir / "pose_binding_cited_cases_qc.csv",
    ]


def resolve_and_guard_targets(args: argparse.Namespace) -> Tuple[Path, Path]:
    repo_root = get_repo_root(args.repo_root)
    out_dir = Path(args.out_dir) if args.out_dir else default_isolated_out_dir("cryodyna_repro_ranking")
    enforce_safe_write_targets(planned_write_targets(out_dir), repo_root=repo_root)
    return repo_root, out_dir


def run_audit(repo_root: Path, out_dir: Path) -> dict:
    assert_safe_write_targets(planned_write_targets(out_dir), repo_root=repo_root)
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)

    with (repo_root / "10177/phase3/step2_2/box1_legacy_vs_relaxed_comparison.csv").open(encoding="utf-8") as f:
        rows_b1 = list(csv.DictReader(f))
    with (repo_root / "10177/trackb_step4/analysis/step4_box1_top50_refined_3d.csv").open(encoding="utf-8") as f:
        leg_top50_ids = [r["mol_id"] for r in csv.DictReader(f)]
    box_s4 = json.loads((repo_root / "10177/trackb_step4/receptors/step4_receptor_configs.json").read_text(encoding="utf-8"))
    box_relax = json.loads((repo_root / "10177/phase3/step2_2/relaxed_control/relaxed_receptor_configs.json").read_text(encoding="utf-8"))

    hist_rows, hist_lookup = compute_historical_4conf_table(rows_b1)
    attr = compute_single_factor_attribution(rows_b1, leg_top50_ids)
    pure_dbg = audit_pure_score_residuals_and_debug(repo_root)
    b2_neg_clashes = _audit_box2_neg_clashes(repo_root, box_relax)
    qc_rows, qc_summary = audit_cited_cases_pose_binding(repo_root, rows_b1, b2_neg_clashes, box_s4, box_relax)

    hist_csv = out_dir / "ranking_denominators_and_attribution.csv"
    with hist_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(hist_rows[0].keys()))
        w.writeheader()
        w.writerows(hist_rows)

    qc_csv = out_dir / "pose_binding_cited_cases_qc.csv"
    with qc_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(qc_rows[0].keys()))
        w.writeheader()
        w.writerows(qc_rows)

    summary = {
        "revision": "step3_2_repro_isolated",
        "historical_4conf_overlap_summary": {
            "pool_300_REF_rigid_ov50": hist_lookup[("pool_300", "6CM9_ref", "rigid")]["ov50"],
            "pool_300_REF_flex_reported_ov50": hist_lookup[("pool_300", "6CM9_ref", "flex_reported")]["ov50"],
            "pool_300_REF_heuristic_net_ov50": hist_lookup[("pool_300", "6CM9_ref", "heuristic_net")]["ov50"],
            "pool_284_REF_rigid_ov50": hist_lookup[("pool_284", "6CM9_ref", "rigid")]["ov50"],
            "pool_284_REF_flex_reported_ov50": hist_lookup[("pool_284", "6CM9_ref", "flex_reported")]["ov50"],
            "pool_284_REF_heuristic_net_ov50": hist_lookup[("pool_284", "6CM9_ref", "heuristic_net")]["ov50"],
        },
        "single_factor_attribution": attr,
        "pure_score_residuals_and_debug_2_2_E1": pure_dbg,
        "box2_negative_score_clashes_lt2p0": b2_neg_clashes,
        "cited_cases_pose_binding_qc": qc_summary,
        "wall_sec": round(time.time() - t0, 2),
    }
    out_json = out_dir / "ranking_denominators_and_attribution.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> int:
    args = build_parser().parse_args()
    repo_root, out_dir = resolve_and_guard_targets(args)
    try:
        summary = run_audit(repo_root, out_dir)
    except PoseHeaderEvidenceError as exc:
        print(str(exc), file=sys.stderr)
        return 4
    print(
        f"REPRO_RANKING_QC_OK out_dir={out_dir} "
        f"cited_rows={summary['cited_cases_pose_binding_qc']['total_cited_pose_records_checked']} "
        f"pure_med={summary['pure_score_residuals_and_debug_2_2_E1']['relaxed_pure_lig_norm_residual']['median_r4']} "
        f"net_max={summary['pure_score_residuals_and_debug_2_2_E1']['relaxed_reported_vs_heuristic_net_diff']['max_r4']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
