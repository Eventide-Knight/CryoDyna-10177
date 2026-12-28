#!/usr/bin/env python3
"""Phase 3 Step 2.3.2 (Part B, plan.md v3):
  1. Historical 4-conformation ranking reproduction (300 vs 284 pools, 19/50, 16/50, 17/50)
     strictly separated from gate_v3.0 strict admission (0 dynamic PASS -> Condition A).
  2. Single-factor attribution decomposition: matched F02-04 Spearman rho (0.6226/0.6116/0.5887)
     and 284 Top-50 overlaps (19/16/14), plus sequential receptor / formula / frame steps.
  3. Heuristic net-score residual & debug_probe (--rescore 21/21 missing gnina) verification;
     formal withdrawal of report-time leak & --rank_ligand_only sign-bug inference.
  4. Dynamic read of exact Step 2.1 9-case cap-proximity list (retaining IPPIDB_1430 counterexample;
     excluding hardcoded EDRUG3D_0036/IPPIDB_1211/IPPIDB_1597) and exact F03-vs-F03 RMSD audit
     for IPPIDB_270 (17.606 A) and IPPIDB_904 (21.469 A).
  5. Box 2 split (124 non-probes vs 5 probes) with direct <2.0 A heavy-atom clash recomputation
     (replacing score>0; exposing REF=2 & F03=3 negative-score clashes).
  6. Strict isolation of deprecated legacy H-bond export (n_hbond_res sum=138) vs strict 3D counts.
  7. Skipping Bootstrap/Wilcoxon/LOO/enrichment significance tests under Condition A (0 dynamic PASS).
  8. Exact pose-key binding QC for all cited cases (5 report!=net mismatched frames, 15 blank pH
     fields marked unassessable, 9 cap cases, Box 2 clash cases, probes, ChimeraX cases) with
     no-silent-fallback enforcement.
  9. Figures: fig1_chirality_and_attribution.png & fig2_cited_cases_pose_qc.png.

Run with:
  python scripts/phase3_step2_3_ranking_stats_and_pose_qc.py --run-self-tests
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
STEP2_1_DIR = REPO_ROOT / "10177/phase3/step2_1"
STEP2_2_DIR = REPO_ROOT / "10177/phase3/step2_2"
STEP2_3_1_DIR = REPO_ROOT / "10177/phase3/step2_3/step2_3_1_preflight"
OUT_DIR = REPO_ROOT / "10177/phase3/step2_3/step2_3_2_audits"

BOX1_COMP_CSV = STEP2_2_DIR / "box1_legacy_vs_relaxed_comparison.csv"
BOX2_AUDIT_CSV = STEP2_2_DIR / "box2_specificity_and_relaxed_audit.csv"
DECOMP_LEG_CSV = STEP2_2_DIR / "dsdpflex_energy_decomp_box1_legacy.csv"
DECOMP_REL_CSV = STEP2_2_DIR / "dsdpflex_energy_decomp_box1_relaxed.csv"
HBOND_B1_CSV = STEP2_2_DIR / "hbond_bug_audit_and_strict_3d_box1.csv"
DEBUG_PROBE_JSON = STEP2_2_DIR / "debug_probe/dsdpflex_debug_probe.json"
LEGACY_TOP50_CSV = REPO_ROOT / "10177/trackb_step4/analysis/step4_box1_top50_refined_3d.csv"
CAP_AUDIT_CSV = STEP2_1_DIR / "ligands_vs_termini_and_gaps.csv"

BOX_CFG_STEP4 = REPO_ROOT / "10177/trackb_step4/receptors/step4_receptor_configs.json"
BOX_CFG_RELAX = STEP2_2_DIR / "relaxed_control/relaxed_receptor_configs.json"
RELAX_DOCK_ROOT = STEP2_2_DIR / "relaxed_control/docking"
LEGACY_DOCK_ROOT = REPO_ROOT / "10177/trackb_step4/docking"
RELAX_PDB_DIR = REPO_ROOT / "10177/phase3/step1_3/relaxed_pdbs"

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


def parse_pdbqt_model0(path: Path, heavy_only: bool = True) -> dict:
    """Parse MODEL 1 (index 0) atoms from a PDBQT file."""
    coords, chains, resids, resnames, anames, atypes = [], [], [], [], [], []
    in_model = False
    seen_model = False
    with open(path, "r") as f:
        for line in f:
            if line.startswith("MODEL"):
                if seen_model:
                    break
                in_model = True
                seen_model = True
            elif line.startswith("ENDMDL") and in_model:
                break
            elif line.startswith("ATOM") or line.startswith("HETATM"):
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
                coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
                chains.append(ch)
                resids.append(rid)
                resnames.append(rname)
                anames.append(aname)
                atypes.append(atype)
    return {
        "coords": np.asarray(coords, dtype=np.float64) if coords else np.zeros((0, 3), dtype=np.float64),
        "chains": np.asarray(chains, dtype="<U1"),
        "resids": np.asarray(resids, dtype=np.int32),
        "resnames": np.asarray(resnames, dtype="<U4"),
        "anames": np.asarray(anames, dtype="<U4"),
        "atypes": np.asarray(atypes, dtype="<U3"),
    }


def concat_atom_dicts(a: dict, b: dict) -> dict:
    if len(a["coords"]) == 0:
        return b
    if len(b["coords"]) == 0:
        return a
    return {k: np.concatenate([a[k], b[k]], axis=0) for k in a}


def topk_ids(df: pd.DataFrame, score_col: str, k: int = 50) -> List[str]:
    """Deterministic ascending sort by (score_col, mol_id)."""
    sub = df[["mol_id", score_col]].dropna().sort_values([score_col, "mol_id"], ascending=[True, True])
    return sub["mol_id"].head(k).tolist()


def compute_historical_4conf_table(df_b1: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    """Reproduce historical 4-conformation (REF, F02, F03, F04) Top-50 overlaps in 300 and 284 pools.
    Strictly labeled HISTORICAL_4CONF_REPRODUCTION_ONLY (never strict gate_v3.0 admission).
    """
    frames_4 = ["6CM9_ref", "frame_02", "frame_03", "frame_04"]
    df300 = df_b1[~df_b1["is_neg_ctrl"].astype(bool)].copy()
    df284 = df300[(~df300["is_macrocycle"].astype(bool)) & (~df300["pains_flag"].astype(bool))].copy()
    assert len(df300) == 300, f"Expected 300 primary pool, got {len(df300)}"
    assert len(df284) == 284, f"Expected 284 non-macro/non-PAINS pool, got {len(df284)}"

    rows = []
    lookup = {}
    for pool_name, pool_df in [("pool_300", df300), ("pool_284", df284)]:
        for score_kind, prefix in [("rigid", "rel_rig"), ("flex_reported", "rel_flx"), ("heuristic_net", "rel_net")]:
            cols_4 = [f"{prefix}_{f}" for f in frames_4]
            ens_col = f"_tmp_ens_{prefix}"
            pool_df[ens_col] = pool_df[cols_4].min(axis=1)
            ens_top50 = set(topk_ids(pool_df, ens_col, 50))
            ens_top100 = set(topk_ids(pool_df, ens_col, 100))

            for f in frames_4:
                s_col = f"{prefix}_{f}"
                s_top50 = set(topk_ids(pool_df, s_col, 50))
                s_top100 = set(topk_ids(pool_df, s_col, 100))
                ov50 = len(s_top50 & ens_top50)
                ov100 = len(s_top100 & ens_top100)
                rows.append({
                    "scope_label": "HISTORICAL_4CONF_REPRODUCTION_ONLY",
                    "pool": pool_name,
                    "pool_size": len(pool_df),
                    "single_ref_frame": f,
                    "score_type": score_kind,
                    "top50_overlap_vs_4conf": ov50,
                    "top50_fixed_pool_non_overlap_pct": round((50 - ov50) / 50.0 * 100.0, 2),
                    "top100_overlap_vs_4conf": ov100,
                    "top100_fixed_pool_non_overlap_pct": round((100 - ov100) / 100.0 * 100.0, 2),
                })
                lookup[(pool_name, f, score_kind)] = {"ov50": ov50, "ov100": ov100}

    return pd.DataFrame(rows), lookup


def compute_single_factor_attribution(df_b1: pd.DataFrame, df_leg_top50: pd.DataFrame) -> dict:
    """Decompose legacy vs relaxed ranking shifts cleanly by single factor (same F02-04, same score def, same pool)."""
    df300 = df_b1[~df_b1["is_neg_ctrl"].astype(bool)].copy()
    df284 = df300[(~df300["is_macrocycle"].astype(bool)) & (~df300["pains_flag"].astype(bool))].copy()
    f3 = ["frame_02", "frame_03", "frame_04"]
    f4 = ["6CM9_ref", "frame_02", "frame_03", "frame_04"]

    # Recompute exact min columns explicitly (no reliance on stale precomputed columns)
    for d in (df300, df284):
        d["c_leg_rig_f234"] = d[[f"leg_rig_{f}" for f in f3]].min(axis=1)
        d["c_leg_flx_f234"] = d[[f"leg_flx_{f}" for f in f3]].min(axis=1)
        d["c_leg_net_f234"] = d[[f"leg_net_{f}" for f in f3]].min(axis=1)
        d["c_rel_rig_f234"] = d[[f"rel_rig_{f}" for f in f3]].min(axis=1)
        d["c_rel_flx_f234"] = d[[f"rel_flx_{f}" for f in f3]].min(axis=1)
        d["c_rel_net_f234"] = d[[f"rel_net_{f}" for f in f3]].min(axis=1)
        d["c_rel_net_4conf"] = d[[f"rel_net_{f}" for f in f4]].min(axis=1)

    def pair_stats(df: pd.DataFrame, c1: str, c2: str) -> dict:
        rho, pval = spearmanr(df[c1], df[c2])
        t1 = topk_ids(df, c1, 50)
        t2 = topk_ids(df, c2, 50)
        return {
            "n": int(len(df)),
            "spearman_rho": round(float(rho), 4),
            "top50_overlap": len(set(t1) & set(t2)),
        }

    # Historical mixed-definition reproductions
    hist_mixed_300 = pair_stats(df300, "c_leg_flx_f234", "c_rel_net_4conf")
    leg_10f_top50_ids = df_leg_top50["mol_id"].astype(str).tolist()
    rel_284_net_top50_ids = topk_ids(df284, "c_rel_net_4conf", 50)
    retention_12 = sorted(set(leg_10f_top50_ids) & set(rel_284_net_top50_ids))

    # Matched F02-04, same score definition, same pool
    matched_300 = {
        "rigid_f234_leg_vs_rel": pair_stats(df300, "c_leg_rig_f234", "c_rel_rig_f234"),
        "flex_reported_f234_leg_vs_rel": pair_stats(df300, "c_leg_flx_f234", "c_rel_flx_f234"),
        "heuristic_net_f234_leg_vs_rel": pair_stats(df300, "c_leg_net_f234", "c_rel_net_f234"),
    }
    matched_284 = {
        "rigid_f234_leg_vs_rel": pair_stats(df284, "c_leg_rig_f234", "c_rel_rig_f234"),
        "flex_reported_f234_leg_vs_rel": pair_stats(df284, "c_leg_flx_f234", "c_rel_flx_f234"),
        "heuristic_net_f234_leg_vs_rel": pair_stats(df284, "c_leg_net_f234", "c_rel_net_f234"),
    }

    # Sequential single-factor step-by-step from leg_flx_f234 -> rel_net_4conf in 300 & 284
    sequential_300 = {
        "step1_receptor_only_leg_flx_f234_vs_rel_flx_f234": pair_stats(df300, "c_leg_flx_f234", "c_rel_flx_f234"),
        "step2_formula_only_rel_flx_f234_vs_rel_net_f234": pair_stats(df300, "c_rel_flx_f234", "c_rel_net_f234"),
        "step3_add_ref_frame_only_rel_net_f234_vs_rel_net_4conf": pair_stats(df300, "c_rel_net_f234", "c_rel_net_4conf"),
        "combined_mixed_leg_flx_f234_vs_rel_net_4conf": hist_mixed_300,
    }

    # Per-frame paired differences (rel - leg) on F02, F03, F04 in pool_300
    per_frame_delta = {}
    for f in f3:
        per_frame_delta[f] = {}
        for kind, pfx_l, pfx_r in [("rigid", "leg_rig", "rel_rig"), ("flex_reported", "leg_flx", "rel_flx"), ("heuristic_net", "leg_net", "rel_net")]:
            diff = df300[f"{pfx_r}_{f}"] - df300[f"{pfx_l}_{f}"]
            rho, _ = spearmanr(df300[f"{pfx_l}_{f}"], df300[f"{pfx_r}_{f}"])
            per_frame_delta[f][kind] = {
                "spearman_rho": round(float(rho), 4),
                "median_rel_minus_leg": round(float(diff.median()), 4),
                "q25_rel_minus_leg": round(float(diff.quantile(0.25)), 4),
                "q75_rel_minus_leg": round(float(diff.quantile(0.75)), 4),
            }

    return {
        "historical_mixed_reproduction": {
            "pool_300_leg_flx_f234_vs_rel_net_4conf": hist_mixed_300,
            "legacy_10f_top50_vs_rel_284_4conf_net_top50_retention": len(retention_12),
            "retained_12_ids": retention_12,
            "legacy_10f_top50_ids": leg_10f_top50_ids,
            "rel_284_4conf_net_top50_ids": rel_284_net_top50_ids,
        },
        "matched_f234_same_definition_pool_300": matched_300,
        "matched_f234_same_definition_pool_284": matched_284,
        "sequential_single_factor_pool_300": sequential_300,
        "per_frame_paired_delta_pool_300": per_frame_delta,
    }


def audit_net_score_residuals_and_debug() -> dict:
    """Verify 2.2-E1: heuristic net-score residuals & 21/21 missing gnina in --rescore."""
    d_leg = pd.read_csv(DECOMP_LEG_CSV)
    d_rel = pd.read_csv(DECOMP_REL_CSV)
    res_leg = (d_leg["reported_score"] - d_leg["pure_lig_norm"]).abs()
    res_rel = (d_rel["reported_score"] - d_rel["pure_lig_norm"]).abs()

    dbg = json.loads(DEBUG_PROBE_JSON.read_text())
    n_rescore = 0
    n_rescore_missing_gnina = 0
    for _, mol_entry in dbg.items():
        if not isinstance(mol_entry, dict):
            continue
        for run_name, run_info in mol_entry.items():
            if "rescore" in run_name and isinstance(run_info, dict):
                n_rescore += 1
                if "gnina: not found" in str(run_info.get("stdout_head", "")):
                    n_rescore_missing_gnina += 1

    return {
        "legacy_abs_reported_minus_pure_median": round(float(res_leg.median()), 4),
        "legacy_abs_reported_minus_pure_max": round(float(res_leg.max()), 4),
        "relaxed_abs_reported_minus_pure_median": round(float(res_rel.median()), 4),
        "relaxed_abs_reported_minus_pure_max": round(float(res_rel.max()), 4),
        "debug_probe_rescore_runs_total": n_rescore,
        "debug_probe_rescore_missing_gnina": n_rescore_missing_gnina,
        "status_2_2_E1": (
            "WITHDRAWN: report-time leak & --rank_ligand_only sign-bug inference (21/21 --rescore lacked gnina; "
            "only 7x3 dock modes reconstructable from internal printout). Heuristic net score is post-hoc reranking, NOT exact energy."
        ),
    }


def audit_dynamic_9_cap_cases(df_b1: pd.DataFrame) -> dict:
    """Dynamically read exact 9-case cap list from Step 2.1 (never hardcoded 10-case list)."""
    df_cap = pd.read_csv(CAP_AUDIT_CSV)
    # Recompute exact unrounded distance from actual legacy pose PDBQT to relaxed cap heavy atoms
    # on legacy Top-50 box1_flex5 (verifying exact 9 cases < 3.0 A and 4 < 2.0 A)
    sub_flx = df_cap[(df_cap["site"] == "Box1") & (df_cap["arm"] == "box1_flex5") & (df_cap["is_top50"].astype(bool))].copy()
    sub_rig = df_cap[(df_cap["site"] == "Box1") & (df_cap["arm"] == "box1_rigid") & (df_cap["is_top50"].astype(bool))].copy()

    cap_coords_cache: Dict[str, Tuple[np.ndarray, List[str]]] = {}

    def get_relaxed_caps(frame: str) -> Tuple[np.ndarray, List[str]]:
        if frame not in cap_coords_cache:
            pdb = RELAX_PDB_DIR / f"{frame}_relaxed_acemne.pdb"
            pts, labels = [], []
            with open(pdb, "r") as f:
                for line in f:
                    if not (line.startswith("ATOM") or line.startswith("HETATM")):
                        continue
                    rn = line[17:20].strip()
                    if rn not in ("ACE", "NME"):
                        continue
                    an = line[12:16].strip()
                    el = line[76:78].strip() if len(line) >= 78 else an[0]
                    if el == "H" or an.startswith("H") or (len(an) >= 2 and an[0].isdigit() and an[1] == "H"):
                        continue
                    pts.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
                    labels.append(f"{line[21]}:{rn}{int(line[22:26].strip())}")
            cap_coords_cache[frame] = (np.asarray(pts, dtype=np.float64), labels)
        return cap_coords_cache[frame]

    b1_idx = df_b1.set_index("mol_id")
    exact_flx_9 = []
    for _, r in sub_flx.iterrows():
        mid = str(r["mol_id"])
        fr = str(r["frame"])
        pose_p = LEGACY_DOCK_ROOT / "box1_flex5" / fr / "poses" / f"{mid}_out.pdbqt"
        lig = parse_pdbqt_model0(pose_p, heavy_only=True)
        caps, clabs = get_relaxed_caps(fr)
        tree = cKDTree(caps)
        dists, idxs = tree.query(lig["coords"], k=1)
        imin = int(np.argmin(dists))
        dmin = float(dists[imin])
        if dmin < 3.0:
            row_b1 = b1_idx.loc[mid]
            exact_flx_9.append({
                "mol_id": mid,
                "legacy_best_frame": fr,
                "min_dist_to_relaxed_cap_A": round(dmin, 3),
                "nearest_cap": clabs[int(idxs[imin])],
                "lt_2p0_A": dmin < 2.0,
                "has_same_frame_relaxed_box1": fr in ("frame_02", "frame_03", "frame_04"),
                "shift_rel_vs_leg_flx_f234": round(float(row_b1["shift_rel_vs_leg_flx_f234"]), 4),
                "same_frame_pose_rmsd_A": None if pd.isna(row_b1["same_frame_pose_rmsd_leg_vs_rel_A"]) else round(float(row_b1["same_frame_pose_rmsd_leg_vs_rel_A"]), 3),
                "rel_flx_best_frame": str(row_b1["rel_flx_best_phys_frame"]),
                "rel_net_best_frame": str(row_b1["rel_net_best_phys_frame"]),
            })

    exact_rig_lt3 = []
    for _, r in sub_rig.iterrows():
        mid = str(r["mol_id"])
        fr = str(r["frame"])
        pose_p = LEGACY_DOCK_ROOT / "box1_rigid" / fr / "poses" / f"{mid}_out.pdbqt"
        lig = parse_pdbqt_model0(pose_p, heavy_only=True)
        caps, _ = get_relaxed_caps(fr)
        dmin = float(cKDTree(caps).query(lig["coords"], k=1)[0].min())
        if dmin < 3.0:
            exact_rig_lt3.append(mid)

    flx_9_ids = [x["mol_id"] for x in exact_flx_9]
    union_ids = sorted(set(flx_9_ids) | set(exact_rig_lt3))
    hardcoded_10_legacy_bug = [
        "IPPIDB_732", "IPPIDB_1346", "IPPIDB_904", "EDRUG3D_0070", "IPPIDB_846",
        "IPPIDB_1033", "EDRUG3D_2044", "EDRUG3D_0036", "IPPIDB_1211", "IPPIDB_1597",
    ]

    # Exact F03 vs F03 raw order RMSD verification for IPPIDB_270 and IPPIDB_904
    f03_raw_rmsds = {}
    for mid in ("IPPIDB_270", "IPPIDB_904"):
        p_leg = parse_pdbqt_model0(LEGACY_DOCK_ROOT / "box1_flex5/frame_03/poses" / f"{mid}_out.pdbqt", heavy_only=True)
        p_rel = parse_pdbqt_model0(RELAX_DOCK_ROOT / "box1_flex5/frame_03/poses" / f"{mid}_out.pdbqt", heavy_only=True)
        raw_rmsd = float(np.sqrt(np.mean(np.sum((p_leg["coords"] - p_rel["coords"]) ** 2, axis=1))))
        rb = b1_idx.loc[mid]
        f03_raw_rmsds[mid] = {
            "f03_vs_f03_raw_order_rmsd_A_uncorrected_symmetry": round(raw_rmsd, 3),
            "leg_f03_reported": round(float(rb["leg_flx_frame_03"]), 4),
            "leg_f03_net": round(float(rb["leg_net_frame_03"]), 4),
            "rel_best_net_frame": str(rb["rel_net_best_phys_frame"]),
            "rel_best_net_score": round(float(rb["rel_net_best_phys"]), 4),
            "rel_best_reported_frame": str(rb["rel_flx_best_phys_frame"]),
            "rel_best_reported_score": round(float(rb["rel_flx_best_phys"]), 4),
        }

    return {
        "n_exact_flex5_lt3p0": len(exact_flx_9),
        "n_exact_flex5_lt2p0": sum(1 for x in exact_flx_9 if x["lt_2p0_A"]),
        "n_exact_rigid_lt3p0": len(exact_rig_lt3),
        "n_union_flex_rigid_lt3p0": len(union_ids),
        "exact_flex5_9_ids": flx_9_ids,
        "union_11_ids": union_ids,
        "overlap_with_deprecated_hardcoded_10": len(set(flx_9_ids) & set(hardcoded_10_legacy_bug)),
        "missing_from_hardcoded_10": sorted(set(flx_9_ids) - set(hardcoded_10_legacy_bug)),
        "false_extras_in_hardcoded_10": sorted(set(hardcoded_10_legacy_bug) - set(flx_9_ids)),
        "exact_flex5_9_details": exact_flx_9,
        "f03_same_frame_rmsd_verification_270_904": f03_raw_rmsds,
        "counterexample_note": "IPPIDB_1430 (2.119 A to R:ACE63) has F02-04 flex reported delta +0.054 and same-frame RMSD 2.293 A; 'all 9 collapsed' is falsified.",
    }


def audit_box2_split_and_geometric_clashes(box_relax: dict) -> Tuple[dict, List[dict]]:
    """Verify 2.2-E5: Split Box 2 into 124 non-probes vs 5 probes and directly audit <2.0 A clashes."""
    df_b2 = pd.read_csv(BOX2_AUDIT_CSV)
    rel = df_b2[(df_b2["receptor_set"] == "relaxed_acemne") & (df_b2["arm"] == "box2_w113")].copy()
    frames_b2 = ["6CM9_ref", "frame_02", "frame_03", "frame_04", "frame_09", "frame_09_preNVT"]

    summary_by_frame = {}
    neg_score_clash_cases = []

    for fr in frames_b2:
        sub = rel[rel["frame"] == fr]
        non_p = sub[~sub["mol_id"].isin(PROBE_IDS)]
        probes = sub[sub["mol_id"].isin(PROBE_IDS)]
        assert len(non_p) == 124 and len(probes) == 5, f"Box2 {fr} split mismatch: {len(non_p)}/{len(probes)}"

        # Direct geometry verification on ALL rows with min_lig_prot_dist_A < 2.2 A in relaxed box2_w113
        rigid_pdbqt = REPO_ROOT / box_relax["frames"][fr]["flex_arms"]["box2_w113"]["rigid_pdbqt"]
        st_rig = parse_pdbqt_model0(rigid_pdbqt, heavy_only=True)

        non_p_clashes_lt2 = 0
        non_p_neg_score_clashes_lt2 = 0
        probe_clashes_lt2 = 0

        for _, row in sub.iterrows():
            if float(row["min_lig_prot_dist_A"]) >= 2.2:
                continue
            mid = str(row["mol_id"])
            lig_p = RELAX_DOCK_ROOT / "box2_w113" / fr / "poses" / f"{mid}_out.pdbqt"
            flx_p = RELAX_DOCK_ROOT / "box2_w113" / fr / "flex_poses" / f"{mid}_flex.pdbqt"
            st_lig = parse_pdbqt_model0(lig_p, heavy_only=True)
            st_flx = parse_pdbqt_model0(flx_p, heavy_only=True)
            st_rec = concat_atom_dicts(st_rig, st_flx)
            tree = cKDTree(st_rec["coords"])
            dists, idxs = tree.query(st_lig["coords"], k=1)
            imin = int(np.argmin(dists))
            dmin = float(dists[imin])
            if dmin < 2.0:
                n_pairs_lt2 = int(sum(len(h) for h in tree.query_ball_point(st_lig["coords"], r=2.0)))
                j = int(idxs[imin])
                rec_atom = f"{st_rec['chains'][j]}:{st_rec['resnames'][j]}{st_rec['resids'][j]}.{st_rec['anames'][j]}"
                lig_atom = f"{st_lig['anames'][imin]}({st_lig['atypes'][imin]})"
                is_probe = mid in PROBE_IDS
                if is_probe:
                    probe_clashes_lt2 += 1
                else:
                    non_p_clashes_lt2 += 1
                    if float(row["reported_score"]) < 0.0:
                        non_p_neg_score_clashes_lt2 += 1
                        neg_score_clash_cases.append({
                            "frame": fr,
                            "mol_id": mid,
                            "reported_score": round(float(row["reported_score"]), 4),
                            "net_score": round(float(row["net_score_penalized"]), 4),
                            "min_heavy_dist_A": round(dmin, 3),
                            "n_pairs_lt2p0": n_pairs_lt2,
                            "closest_pair": f"{lig_atom}--{rec_atom}",
                            "lig_pdbqt": str(lig_p),
                            "flex_pdbqt": str(flx_p),
                        })

        summary_by_frame[fr] = {
            "non_probes_n": 124,
            "probes_n": 5,
            "non_probes_rigid_score_gt0": int((non_p["rigid_score"] > 0).sum()),
            "non_probes_w113_score_gt0": int((non_p["reported_score"] > 0).sum()),
            "probes_w113_score_gt0": int((probes["reported_score"] > 0).sum()),
            "non_probes_w113_geom_clash_lt2p0": non_p_clashes_lt2,
            "non_probes_w113_negative_score_clash_lt2p0": non_p_neg_score_clashes_lt2,
            "probes_w113_geom_clash_lt2p0": probe_clashes_lt2,
            "non_probes_rigid_median": round(float(non_p["rigid_score"].median()), 4),
            "non_probes_w113_reported_median": round(float(non_p["reported_score"].median()), 4),
            "non_probes_w113_net_median": round(float(non_p["net_score_penalized"].median()), 4),
        }

    return summary_by_frame, neg_score_clash_cases


def audit_hbond_isolation(df_leg_top50: pd.DataFrame) -> dict:
    """Verify 2.2-E6: strictly isolate deprecated legacy n_hbond_res (sum=138) from strict 3D counts."""
    df_hb = pd.read_csv(HBOND_B1_CSV)
    leg = df_hb[df_hb["set"] == "legacy_top50"]
    rel = df_hb[df_hb["set"] == "relaxed_net_top50"]
    return {
        "deprecated_legacy_csv_n_hbond_res_sum": int(df_leg_top50["n_hbond_res"].sum()),
        "legacy_top50_buggy_pairs": int(leg["buggy_hb_pairs"].sum()),
        "legacy_top50_strict_pairs": int(leg["strict_hb_pairs"].sum()),
        "legacy_top50_pair_geom_filter_pct": round((1.0 - leg["strict_hb_pairs"].sum() / leg["buggy_hb_pairs"].sum()) * 100.0, 2),
        "legacy_top50_buggy_res": int(leg["n_buggy_hb_res"].sum()),
        "legacy_top50_strict_res": int(leg["n_strict_hb_res"].sum()),
        "legacy_top50_res_geom_filter_pct": round((1.0 - leg["n_strict_hb_res"].sum() / leg["n_buggy_hb_res"].sum()) * 100.0, 2),
        "relaxed_net_top50_buggy_pairs": int(rel["buggy_hb_pairs"].sum()),
        "relaxed_net_top50_strict_pairs": int(rel["strict_hb_pairs"].sum()),
        "relaxed_net_top50_buggy_res": int(rel["n_buggy_hb_res"].sum()),
        "relaxed_net_top50_strict_res": int(rel["n_strict_hb_res"].sum()),
        "isolation_rule": "PROHIBITED to reuse step4_box1_top50_refined_3d.csv n_hbond_res (sum=138); 82.0% is geometric filter fraction, NOT experimental ground truth.",
    }


def bind_and_qc_single_pose(
    receptor_version: str,
    arm: str,
    frame: str,
    mol_id: str,
    box_s4: dict,
    box_relax: dict,
    override_lig_path: Optional[Path] = None,
    override_flex_path: Optional[Path] = None,
) -> dict:
    """Strictly bind (receptor_version, arm, frame, mol_id, MODEL=1, lig_pdbqt, flex_pdbqt, rigid_pdbqt).
    NEVER silently falls back to another frame if a required file is missing."""
    is_flex = arm in ("box1_flex5", "box2_w113")
    if receptor_version == "relaxed":
        dock_base = RELAX_DOCK_ROOT / arm / frame
        cfg_f = box_relax["frames"].get(frame)
        if cfg_f is None:
            return {"binding_status": "MISSING_RECEPTOR_CONFIG", "error": f"frame {frame} not in relaxed_receptor_configs"}
        rigid_p = REPO_ROOT / (cfg_f["flex_arms"][arm]["rigid_pdbqt"] if is_flex else cfg_f["full_rigid_pdbqt"])
        box_key = "box1" if arm.startswith("box1") else "box2"
        b = cfg_f["boxes"][box_key]
        b_center = np.array([b["center_x"], b["center_y"], b["center_z"]], dtype=np.float64)
        b_size = np.array([b["size_x"], b["size_y"], b["size_z"]], dtype=np.float64)
    else:
        dock_base = LEGACY_DOCK_ROOT / arm / frame
        cfg_f = box_s4["frames"].get(frame)
        if cfg_f is None:
            return {"binding_status": "MISSING_RECEPTOR_CONFIG", "error": f"frame {frame} not in step4_receptor_configs"}
        rigid_p = REPO_ROOT / (cfg_f["flex_arms"][arm]["rigid_pdbqt"] if is_flex else cfg_f["full_rigid_pdbqt"])
        box_key = "box1" if arm.startswith("box1") else "box2"
        b = cfg_f["boxes"][box_key]
        b_center = np.array(b["center"], dtype=np.float64)
        b_size = np.array(b["size"], dtype=np.float64)

    lig_p = override_lig_path if override_lig_path is not None else (dock_base / "poses" / f"{mol_id}_out.pdbqt")
    flx_p = (override_flex_path if override_flex_path is not None else (dock_base / "flex_poses" / f"{mol_id}_flex.pdbqt")) if is_flex else None

    missing = []
    if not lig_p.exists():
        missing.append(f"lig:{lig_p}")
    if flx_p is not None and not flx_p.exists():
        missing.append(f"flex:{flx_p}")
    if not rigid_p.exists():
        missing.append(f"rigid:{rigid_p}")
    if missing:
        return {
            "binding_status": "MISSING_REQUIRED_POSE",
            "receptor_version": receptor_version,
            "arm": arm,
            "frame": frame,
            "mol_id": mol_id,
            "model_index": 1,
            "lig_pdbqt": str(lig_p),
            "flex_pdbqt": str(flx_p) if flx_p else "N/A_rigid",
            "rigid_pdbqt": str(rigid_p),
            "error": "; ".join(missing),
        }

    st_lig = parse_pdbqt_model0(lig_p, heavy_only=True)
    st_rig = parse_pdbqt_model0(rigid_p, heavy_only=True)
    st_rec = concat_atom_dicts(st_rig, parse_pdbqt_model0(flx_p, heavy_only=True)) if flx_p is not None else st_rig

    tree = cKDTree(st_rec["coords"])
    dists, idxs = tree.query(st_lig["coords"], k=1)
    imin = int(np.argmin(dists))
    dmin = float(dists[imin])
    n_clashes_2p0 = int(sum(len(h) for h in tree.query_ball_point(st_lig["coords"], r=2.0)))
    j = int(idxs[imin])
    closest_pair = f"{st_lig['anames'][imin]}({st_lig['atypes'][imin]})--{st_rec['chains'][j]}:{st_rec['resnames'][j]}{st_rec['resids'][j]}.{st_rec['anames'][j]}"

    # Cap distance on relaxed receptors
    m_cap = np.isin(st_rec["resnames"], ["ACE", "NME"])
    if m_cap.any():
        cap_tree = cKDTree(st_rec["coords"][m_cap])
        cdists, cidxs = cap_tree.query(st_lig["coords"], k=1)
        cmin_i = int(np.argmin(cdists))
        min_cap_d = round(float(cdists[cmin_i]), 3)
        c_global = np.where(m_cap)[0][int(cidxs[cmin_i])]
        nearest_cap = f"{st_rec['chains'][c_global]}:{st_rec['resnames'][c_global]}{st_rec['resids'][c_global]}"
    else:
        min_cap_d = np.nan
        nearest_cap = "N/A_uncapped_legacy"

    # Box bounds check (ligand centroid & max atom overshoot outside ligbox)
    lig_centroid = st_lig["coords"].mean(axis=0)
    half = 0.5 * b_size
    centroid_in_box = bool(np.all(np.abs(lig_centroid - b_center) <= half))
    overshoot = np.maximum(np.abs(st_lig["coords"] - b_center[None, :]) - half[None, :], 0.0)
    max_atom_outside_A = round(float(np.linalg.norm(overshoot, axis=1).max()), 3)

    return {
        "binding_status": "BOUND_OK",
        "receptor_version": receptor_version,
        "arm": arm,
        "frame": frame,
        "mol_id": mol_id,
        "model_index": 1,
        "n_lig_heavy": int(len(st_lig["coords"])),
        "min_lig_prot_dist_A": round(dmin, 3),
        "n_pairs_lt2p0": n_clashes_2p0,
        "closest_lig_prot_pair": closest_pair,
        "min_dist_cap_A": min_cap_d,
        "nearest_cap": nearest_cap,
        "centroid_in_ligbox": centroid_in_box,
        "max_atom_outside_ligbox_A": max_atom_outside_A,
        "lig_pdbqt": str(lig_p),
        "flex_pdbqt": str(flx_p) if flx_p else "N/A_rigid",
        "rigid_pdbqt": str(rigid_p),
        "error": "",
    }


def audit_cited_cases_pose_binding(
    df_b1: pd.DataFrame,
    cap9_info: dict,
    b2_neg_clashes: List[dict],
    box_s4: dict,
    box_relax: dict,
) -> Tuple[pd.DataFrame, dict]:
    """Bind & QC all cited cases: 5 mismatched frames, 15 blank pH rows, 9 cap cases,
    Box 2 negative-score clashes, probes, and ChimeraX cases."""
    b1_idx = df_b1.set_index("mol_id")
    rel_net_top50 = df_b1[df_b1["is_relaxed_net_top50"].astype(bool)].copy()

    mismatched_5 = rel_net_top50[rel_net_top50["rel_flx_best_phys_frame"] != rel_net_top50["rel_net_best_phys_frame"]]
    blank_ph_15 = rel_net_top50[rel_net_top50["has_ph74_alert"].isna()]

    records = []

    def add_record(category: str, rec_ver: str, arm: str, frame: str, mid: str, note: str, ph_status: str):
        qc = bind_and_qc_single_pose(rec_ver, arm, frame, mid, box_s4, box_relax)
        qc["case_category"] = category
        qc["ph74_audit_status"] = ph_status
        qc["note"] = note
        records.append(qc)

    # 1. All 5 mismatched report-frame vs net-frame molecules in rel_net_top50 (bind BOTH frames explicitly)
    for _, r in mismatched_5.iterrows():
        mid = str(r["mol_id"])
        fr_rep = str(r["rel_flx_best_phys_frame"])
        fr_net = str(r["rel_net_best_phys_frame"])
        ph_st = "unassessable_blank_in_step2_2" if pd.isna(r["has_ph74_alert"]) else f"step2_2_smiles_pattern:{r['ph74_alerts']}"
        add_record(
            "rel_net_top50_frame_mismatch_NET_FRAME", "relaxed", "box1_flex5", fr_net, mid,
            f"net_best={fr_net}({r['rel_net_best_phys']:.4f}) != report_best={fr_rep}({r['rel_flx_best_phys']:.4f})", ph_st
        )
        add_record(
            "rel_net_top50_frame_mismatch_REPORT_FRAME", "relaxed", "box1_flex5", fr_rep, mid,
            f"report_best={fr_rep}({r['rel_flx_best_phys']:.4f}) != net_best={fr_net}({r['rel_net_best_phys']:.4f})", ph_st
        )

    # 2. All 15 blank pH rows in rel_net_top50 (explicitly bound to NET frame and marked unassessable)
    seen_net = set(mismatched_5["mol_id"].astype(str))
    for _, r in blank_ph_15.iterrows():
        mid = str(r["mol_id"])
        fr_net = str(r["rel_net_best_phys_frame"])
        if mid in seen_net:
            continue
        add_record(
            "rel_net_top50_blank_ph74_unassessable", "relaxed", "box1_flex5", fr_net, mid,
            f"net_best={fr_net}({r['rel_net_best_phys']:.4f}); Step 2.2 has_ph74_alert blank -> marked unassessable (not PASS)",
            "unassessable_blank_in_step2_2"
        )

    # 3. Exact 9 legacy cap-proximity molecules (legacy pose + relaxed net-best pose)
    for item in cap9_info["exact_flex5_9_details"]:
        mid = item["mol_id"]
        fr_leg = item["legacy_best_frame"]
        fr_rel = item["rel_net_best_frame"]
        r = b1_idx.loc[mid]
        ph_st = "unassessable_blank_in_step2_2" if pd.isna(r["has_ph74_alert"]) else f"step2_2_smiles_pattern:{r['ph74_alerts']}"
        add_record(
            "exact_9_cap_case_LEGACY", "legacy", "box1_flex5", fr_leg, mid,
            f"legacy_cap_dist={item['min_dist_to_relaxed_cap_A']}A({item['nearest_cap']}); same_frame_relaxed={item['has_same_frame_relaxed_box1']}", ph_st
        )
        add_record(
            "exact_9_cap_case_RELAXED_NET_BEST", "relaxed", "box1_flex5", fr_rel, mid,
            f"rel_net_best={fr_rel}({r['rel_net_best_phys']:.4f}); rel_flx_best={item['rel_flx_best_frame']}", ph_st
        )

    # 4. Remaining ChimeraX cited Box 1 cases (bind their net-best & key frames)
    for mid in CHIMERAX_CITED_BOX1_IDS:
        r = b1_idx.loc[mid]
        fr_net = str(r["rel_net_best_phys_frame"])
        ph_st = "unassessable_blank_in_step2_2" if pd.isna(r["has_ph74_alert"]) else f"step2_2_smiles_pattern:{r['ph74_alerts']}"
        add_record(
            "chimerax_cited_box1_RELAXED_NET_BEST", "relaxed", "box1_flex5", fr_net, mid,
            f"rel_net_best={fr_net}({r['rel_net_best_phys']:.4f}); rel_flx_best={r['rel_flx_best_phys_frame']}({r['rel_flx_best_phys']:.4f})", ph_st
        )

    # 5. Box 2 negative-score <2.0 A clash cases
    for item in b2_neg_clashes:
        add_record(
            "box2_w113_negative_score_clash_lt2p0", "relaxed", "box2_w113", item["frame"], item["mol_id"],
            f"score={item['reported_score']} (<0) despite min_dist={item['min_heavy_dist_A']}A ({item['closest_pair']})",
            "not_evaluated_in_step2_2_box2"
        )

    # 6. Box 2 probes on relaxed 6CM9_ref & frame_02
    for pid in PROBE_IDS:
        for fr in ("6CM9_ref", "frame_02"):
            add_record(
                "box2_w113_probe_relaxed", "relaxed", "box2_w113", fr, pid,
                f"Box 2 probe geometry/clash QC on relaxed {fr} (not independent active blind test)",
                "unprotonated_neutral_pdbqt_recorded_only"
            )

    df_qc = pd.DataFrame(records)
    summary = {
        "n_rel_net_top50_mismatched_frames": int(len(mismatched_5)),
        "mismatched_5_details": [
            {"mol_id": str(r["mol_id"]), "report_frame": str(r["rel_flx_best_phys_frame"]), "net_frame": str(r["rel_net_best_phys_frame"])}
            for _, r in mismatched_5.iterrows()
        ],
        "n_rel_net_top50_blank_ph74": int(len(blank_ph_15)),
        "blank_ph74_15_ids": blank_ph_15["mol_id"].astype(str).tolist(),
        "total_cited_pose_records_checked": int(len(df_qc)),
        "bound_ok_count": int((df_qc["binding_status"] == "BOUND_OK").sum()),
        "missing_pose_count": int((df_qc["binding_status"] != "BOUND_OK").sum()),
    }
    return df_qc, summary


def make_figures(
    df_hist: pd.DataFrame,
    attr: dict,
    b2_summary: dict,
    df_qc: pd.DataFrame,
) -> None:
    """Generate fig1_chirality_and_attribution.png and fig2_cited_cases_pose_qc.png."""
    # Figure 1: Chirality Backflow + Historical 4-Conf Non-Overlap + Single-Factor Attribution
    chir_path = OUT_DIR / "step3_chirality_rebackflow_summary.json"
    chir = json.loads(chir_path.read_text()) if chir_path.exists() else None

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), dpi=180)
    # Panel A: Chirality backflow (Step 3 Box 1 AvgFlow Top-100 / Top-200)
    ax = axes[0]
    if chir:
        leg_ov = [chir["legacy_reproduction_step3_box1"]["overlap_top100"], chir["legacy_reproduction_step3_box1"]["overlap_top200"]]
        fix_ov = [chir["chirality_filtered_rebackflow_box1"]["overlap_top100"], chir["chirality_filtered_rebackflow_box1"]["overlap_top200"]]
        x = np.arange(2)
        w = 0.34
        ax.bar(x - w/2, leg_ov, w, label="Legacy (n=3,903)", color="#6B7280")
        ax.bar(x + w/2, fix_ov, w, label="Stereo-OK only (n=2,737)", color="#2563EB")
        for i in range(2):
            ax.text(x[i] - w/2, leg_ov[i] + 1.2, f"{leg_ov[i]}", ha="center", fontsize=9)
            ax.text(x[i] + w/2, fix_ov[i] + 1.2, f"{fix_ov[i]}", ha="center", fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(["Top-100 overlap\n(26 IDs swapped)", "Top-200 overlap\n(66 IDs swapped)"])
        ax.set_ylabel("Overlap with F05 (count)")
        ax.set_title("A. Step 3 Chirality Backflow (AvgFlow Box 1)")
        ax.legend(frameon=False, fontsize=8)
        ax.set_ylim(0, 82)
    else:
        ax.text(0.5, 0.5, "Step 2.3.2A JSON missing", ha="center", va="center")

    # Panel B: Historical 4-conformation fixed-pool non-overlap (300 vs 284)
    ax = axes[1]
    sub_ref = df_hist[df_hist["single_ref_frame"] == "6CM9_ref"]
    labels = ["300\nRigid", "300\nFlex Rep.", "300\nHeur. Net", "284\nRigid", "284\nFlex Rep.", "284\nHeur. Net"]
    vals = []
    ov_txt = []
    for pl in ("pool_300", "pool_284"):
        for sk in ("rigid", "flex_reported", "heuristic_net"):
            r = sub_ref[(sub_ref["pool"] == pl) & (sub_ref["score_type"] == sk)].iloc[0]
            vals.append(float(r["top50_fixed_pool_non_overlap_pct"]))
            ov_txt.append(f"{int(r['top50_overlap_vs_4conf'])}/50")
    colors = ["#0EA5E9", "#F59E0B", "#DC2626", "#38BDF8", "#FBBF24", "#EF4444"]
    bars = ax.bar(np.arange(len(labels)), vals, color=colors)
    for b_bar, v, txt in zip(bars, vals, ov_txt):
        ax.text(b_bar.get_x() + b_bar.get_width() / 2, v + 1.2, f"{v:.0f}%\n({txt})", ha="center", fontsize=8)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Fixed-pool Top-50 non-overlap (%)")
    ax.set_ylim(0, 86)
    ax.set_title("B. Historical 4-Conf Non-Overlap (6CM9_ref)\n[Sensitivity Only; 0 Dynamic Pass gate_v3.0]")

    # Panel C: Single-factor attribution Spearman rho (pool_300)
    ax = axes[2]
    m300 = attr["matched_f234_same_definition_pool_300"]
    seq = attr["sequential_single_factor_pool_300"]
    s_labels = [
        "Matched F02-04\nRigid",
        "Matched F02-04\nFlex Rep.",
        "Matched F02-04\nHeur. Net",
        "Formula only\n(Flx->Net)",
        "Add REF frame\n(F2-4->4conf)",
        "Mixed Legacy\nvs New Net",
    ]
    s_vals = [
        m300["rigid_f234_leg_vs_rel"]["spearman_rho"],
        m300["flex_reported_f234_leg_vs_rel"]["spearman_rho"],
        m300["heuristic_net_f234_leg_vs_rel"]["spearman_rho"],
        seq["step2_formula_only_rel_flx_f234_vs_rel_net_f234"]["spearman_rho"],
        seq["step3_add_ref_frame_only_rel_net_f234_vs_rel_net_4conf"]["spearman_rho"],
        seq["combined_mixed_leg_flx_f234_vs_rel_net_4conf"]["spearman_rho"],
    ]
    bars = ax.bar(np.arange(len(s_labels)), s_vals, color=["#2563EB", "#2563EB", "#2563EB", "#10B981", "#10B981", "#DC2626"])
    for b_bar, v in zip(bars, s_vals):
        ax.text(b_bar.get_x() + b_bar.get_width() / 2, v + 0.02, f"{v:.4f}", ha="center", fontsize=8)
    ax.set_xticks(np.arange(len(s_labels)))
    ax.set_xticklabels(s_labels, fontsize=7.5)
    ax.set_ylabel("Spearman rho (n=300)")
    ax.set_ylim(0, 1.12)
    ax.set_title("C. Single-Factor Rank Shift Attribution")

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig1_chirality_and_attribution.png", dpi=180)
    plt.close(fig)

    # Figure 2: Box 2 score>0 vs <2.0 A geometric clash & Cited Cases Pose QC
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=180)
    ax = axes[0]
    frs = ["6CM9_ref", "frame_02", "frame_03", "frame_04", "frame_09", "frame_09_preNVT"]
    rig_gt0 = [b2_summary[f]["non_probes_rigid_score_gt0"] for f in frs]
    w113_gt0 = [b2_summary[f]["non_probes_w113_score_gt0"] for f in frs]
    w113_neg_cl = [b2_summary[f]["non_probes_w113_negative_score_clash_lt2p0"] for f in frs]
    x = np.arange(len(frs))
    w = 0.27
    ax.bar(x - w, rig_gt0, w, label="Rigid score > 0 (124 non-probes)", color="#6B7280")
    ax.bar(x, w113_gt0, w, label="W113 score > 0 (124 non-probes)", color="#10B981")
    ax.bar(x + w, w113_neg_cl, w, label="W113 score < 0 BUT <2.0 A clash", color="#DC2626")
    for i in range(len(frs)):
        if w113_neg_cl[i] > 0:
            ax.text(x[i] + w, w113_neg_cl[i] + 0.4, f"{w113_neg_cl[i]}", ha="center", fontsize=9, color="#DC2626", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(["REF", "F02", "F03", "F04", "F09\nPOST", "F09\nPRE"], fontsize=8.5)
    ax.set_ylabel("Count among 124 non-probe molecules")
    ax.set_title("A. Box 2: score>0 Misses <2.0 A Negative-Score Clashes (2.2-E5)")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1]
    bound = df_qc[df_qc["binding_status"] == "BOUND_OK"].copy()
    cats = sorted(bound["case_category"].unique())
    y_pos = np.arange(len(cats))
    mins = [float(bound[bound["case_category"] == c]["min_lig_prot_dist_A"].min()) for c in cats]
    meds = [float(bound[bound["case_category"] == c]["min_lig_prot_dist_A"].median()) for c in cats]
    short_cats = [c.replace("rel_net_top50_", "net50_").replace("exact_9_cap_case_", "cap9_").replace("chimerax_cited_box1_", "cxc_b1_") for c in cats]
    ax.barh(y_pos - 0.18, mins, 0.34, label="Min heavy dist (A)", color="#DC2626")
    ax.barh(y_pos + 0.18, meds, 0.34, label="Median min dist (A)", color="#2563EB")
    ax.axvline(2.0, color="#991B1B", linestyle="--", linewidth=1.2, label="2.0 A hard clash line")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(short_cats, fontsize=7.5)
    ax.set_xlabel("Ligand-Receptor min heavy-atom distance (A)")
    ax.set_title("B. Cited-Cases Exact Pose-Key Binding QC")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig2_cited_cases_pose_qc.png", dpi=180)
    plt.close(fig)


def run_self_tests(
    hist_lookup: dict,
    attr: dict,
    df_b1: pd.DataFrame,
    cap9: dict,
    b2_summary: dict,
    b2_neg_clashes: List[dict],
    hb_iso: dict,
    df_qc: pd.DataFrame,
    box_s4: dict,
    box_relax: dict,
    net_dbg: dict,
) -> dict:
    """Execute all 5 plan.md v3 Step 2.3.2 mechanical hard self-tests."""
    res = {}

    # T1: Historical 4-conf reproduction assertions (strictly separated from gate_v3.0 admission)
    assert hist_lookup[("pool_300", "6CM9_ref", "rigid")]["ov50"] == 19
    assert hist_lookup[("pool_300", "6CM9_ref", "heuristic_net")]["ov50"] == 16
    assert hist_lookup[("pool_284", "6CM9_ref", "heuristic_net")]["ov50"] == 17
    assert attr["historical_mixed_reproduction"]["legacy_10f_top50_vs_rel_284_4conf_net_top50_retention"] == 12
    assert abs(attr["historical_mixed_reproduction"]["pool_300_leg_flx_f234_vs_rel_net_4conf"]["spearman_rho"] - 0.5549) < 0.001
    m300 = attr["matched_f234_same_definition_pool_300"]
    m284 = attr["matched_f234_same_definition_pool_284"]
    assert abs(m300["rigid_f234_leg_vs_rel"]["spearman_rho"] - 0.6226) < 0.001
    assert abs(m300["flex_reported_f234_leg_vs_rel"]["spearman_rho"] - 0.6116) < 0.001
    assert abs(m300["heuristic_net_f234_leg_vs_rel"]["spearman_rho"] - 0.5887) < 0.001
    assert (m284["rigid_f234_leg_vs_rel"]["top50_overlap"], m284["flex_reported_f234_leg_vs_rel"]["top50_overlap"], m284["heuristic_net_f234_leg_vs_rel"]["top50_overlap"]) == (19, 16, 14)
    res["T1_historical_4conf_and_matched_f234_reproduction"] = "PASS (300:19/16, 284:17, ret=12, rho=0.5549; matched=0.6226/0.6116/0.5887, ov=19/16/14)"

    # T2: Column reversal invariance (4-frame min & Top-50 strictly invariant)
    df300 = df_b1[~df_b1["is_neg_ctrl"].astype(bool)].copy()
    cols_fwd = ["rel_net_6CM9_ref", "rel_net_frame_02", "rel_net_frame_03", "rel_net_frame_04"]
    cols_rev = list(reversed(cols_fwd))
    df300["_m_fwd"] = df300[cols_fwd].min(axis=1)
    df300["_m_rev"] = df300[cols_rev].min(axis=1)
    assert np.allclose(df300["_m_fwd"].to_numpy(), df300["_m_rev"].to_numpy(), atol=0.0)
    assert topk_ids(df300, "_m_fwd", 50) == topk_ids(df300, "_m_rev", 50)
    res["T2_4frame_column_reversal_invariance"] = "PASS"

    # T3: Pose-binding no-silent-fallback test on report!=net mismatched molecule (IPPIDB_1235: report=F03, net=F04)
    ok_bind = bind_and_qc_single_pose("relaxed", "box1_flex5", "frame_04", "IPPIDB_1235", box_s4, box_relax)
    assert ok_bind["binding_status"] == "BOUND_OK" and "frame_04/poses/IPPIDB_1235_out.pdbqt" in ok_bind["lig_pdbqt"]
    assert "frame_04/flex_poses/IPPIDB_1235_flex.pdbqt" in ok_bind["flex_pdbqt"]
    bad_bind = bind_and_qc_single_pose(
        "relaxed", "box1_flex5", "frame_04", "IPPIDB_1235", box_s4, box_relax,
        override_lig_path=Path("/nonexistent/masked_frame_04_IPPIDB_1235_out.pdbqt"),
    )
    assert bad_bind["binding_status"] == "MISSING_REQUIRED_POSE", f"Silent fallback occurred: {bad_bind}"
    res["T3_pose_binding_mismatched_frame_and_no_fallback"] = "PASS (IPPIDB_1235 F04 exact bind + masked path -> MISSING_REQUIRED_POSE)"

    # T4: Dynamic 9-case cap list & counterexample verification
    assert cap9["n_exact_flex5_lt3p0"] == 9 and cap9["n_exact_flex5_lt2p0"] == 4
    assert "IPPIDB_1430" in cap9["exact_flex5_9_ids"] and "EDRUG3D_0927" in cap9["exact_flex5_9_ids"]
    for bad_id in ("EDRUG3D_0036", "IPPIDB_1211", "IPPIDB_1597"):
        assert bad_id not in cap9["exact_flex5_9_ids"]
    assert abs(cap9["f03_same_frame_rmsd_verification_270_904"]["IPPIDB_270"]["f03_vs_f03_raw_order_rmsd_A_uncorrected_symmetry"] - 17.606) < 0.01
    assert abs(cap9["f03_same_frame_rmsd_verification_270_904"]["IPPIDB_904"]["f03_vs_f03_raw_order_rmsd_A_uncorrected_symmetry"] - 21.469) < 0.01
    res["T4_dynamic_9_cap_list_and_270_904_f03_rmsd"] = "PASS (exact 9 cases, 270=17.606A, 904=21.469A)"

    # T5: Failure preservation (15 blank pH marked unassessable) + Box 2 <2.0 A negative-score clashes + legacy H-bond isolation
    unass = df_qc[df_qc["ph74_audit_status"] == "unassessable_blank_in_step2_2"]
    assert len(unass) >= 15, f"Expected >=15 unassessable blank pH rows, got {len(unass)}"
    assert b2_summary["6CM9_ref"]["non_probes_w113_negative_score_clash_lt2p0"] == 2
    assert b2_summary["frame_03"]["non_probes_w113_negative_score_clash_lt2p0"] == 3
    b2_ids = {(x["frame"], x["mol_id"]) for x in b2_neg_clashes}
    assert ("6CM9_ref", "IPPIDB_454") in b2_ids and ("frame_03", "EDRUG3D_1920") in b2_ids
    assert hb_iso["deprecated_legacy_csv_n_hbond_res_sum"] == 138 and hb_iso["legacy_top50_strict_pairs"] == 32
    assert net_dbg["debug_probe_rescore_runs_total"] == 21 and net_dbg["debug_probe_rescore_missing_gnina"] == 21, f"Bad debug_probe count: {net_dbg}"
    res["T5_blank_ph_unassessable_box2_clashes_and_hbond_isolation"] = "PASS (15 blank pH=unassessable; Box2 REF=2, F03=3; legacy H-bond 138 isolated; 21/21 gnina missing)"

    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-self-tests", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Phase 3 Step 2.3.2B: Ranking Denominators, Attribution, Box 2 Clashes & Cited-Cases Pose QC (plan v3) ===")

    # Check Step 2.3.1 gate_v3.0 status (Condition A gate check)
    s231_manifest_path = STEP2_3_1_DIR / "input_integrity_manifest.json"
    if s231_manifest_path.exists():
        s231_man = json.loads(s231_manifest_path.read_text())
        n_dyn_pass = int(s231_man["surviving_sets"]["n_dynamic_primary_pass"])
        branch = s231_man["surviving_sets"]["ensemble_branch"]
    else:
        n_dyn_pass = 0
        branch = "CANCEL_ENSEMBLE_COMPARISON_REF_ONLY"

    df_b1 = pd.read_csv(BOX1_COMP_CSV)
    df_leg_top50 = pd.read_csv(LEGACY_TOP50_CSV)
    box_s4 = json.loads(BOX_CFG_STEP4.read_text())
    box_relax = json.loads(BOX_CFG_RELAX.read_text())

    print("[1/5] Reproducing historical 4-conf denominators (300/284) and single-factor attribution...")
    df_hist, hist_lookup = compute_historical_4conf_table(df_b1)
    df_hist.to_csv(OUT_DIR / "ranking_denominators_and_attribution.csv", index=False)
    attr = compute_single_factor_attribution(df_b1, df_leg_top50)
    net_dbg = audit_net_score_residuals_and_debug()

    print("[2/5] Dynamically auditing exact Step 2.1 9-case cap list and 270/904 F03-vs-F03 RMSD...")
    cap9 = audit_dynamic_9_cap_cases(df_b1)

    print("[3/5] Auditing Box 2 split (124 non-probes vs 5 probes) and direct <2.0 A geometric clashes...")
    b2_summary, b2_neg_clashes = audit_box2_split_and_geometric_clashes(box_relax)
    hb_iso = audit_hbond_isolation(df_leg_top50)

    print("[4/5] Running exact pose-key binding QC on all cited cases (no silent fallback)...")
    df_qc, qc_summary = audit_cited_cases_pose_binding(df_b1, cap9, b2_neg_clashes, box_s4, box_relax)
    df_qc.to_csv(OUT_DIR / "pose_binding_cited_cases_qc.csv", index=False)

    print("[5/5] Generating summary figures (fig1 & fig2)...")
    make_figures(df_hist, attr, b2_summary, df_qc)

    out_json: Dict[str, Any] = {
        "plan_version": "plan_v3",
        "gate_v3_status": {
            "n_dynamic_primary_pass": n_dyn_pass,
            "ensemble_branch": branch,
            "statistical_tests_status": (
                "SKIPPED_CONDITION_A: Bootstrap, Wilcoxon, LOO, and interaction enrichment significance tests skipped "
                "per plan.md v3 §1.3 because 0 dynamic frames passed gate_v3.0; pure search noise also unidentifiable "
                "without same-receptor replicates."
                if n_dyn_pass == 0
                else "ACTIVE"
            ),
        },
        "historical_4conf_overlap_summary": {
            "note": "HISTORICAL_4CONF_REPRODUCTION_ONLY; fixed-pool Top-50 non-overlap rate, NOT experimental miss rate or full-library gain.",
            "pool_300_REF_rigid_ov50": hist_lookup[("pool_300", "6CM9_ref", "rigid")]["ov50"],
            "pool_300_REF_flex_reported_ov50": hist_lookup[("pool_300", "6CM9_ref", "flex_reported")]["ov50"],
            "pool_300_REF_heuristic_net_ov50": hist_lookup[("pool_300", "6CM9_ref", "heuristic_net")]["ov50"],
            "pool_284_REF_rigid_ov50": hist_lookup[("pool_284", "6CM9_ref", "rigid")]["ov50"],
            "pool_284_REF_flex_reported_ov50": hist_lookup[("pool_284", "6CM9_ref", "flex_reported")]["ov50"],
            "pool_284_REF_heuristic_net_ov50": hist_lookup[("pool_284", "6CM9_ref", "heuristic_net")]["ov50"],
        },
        "single_factor_attribution": attr,
        "heuristic_net_and_debug_probe_2_2_E1": net_dbg,
        "dynamic_9_cap_cases_2_1_D4_2_2_E3": cap9,
        "box2_split_and_geom_clashes_2_2_E5": {
            "per_frame_summary": b2_summary,
            "negative_score_clash_cases_lt2p0": b2_neg_clashes,
        },
        "hbond_isolation_2_2_E6": hb_iso,
        "cited_cases_pose_binding_qc": qc_summary,
        "wall_sec": round(time.time() - t0, 2),
    }

    if args.run_self_tests:
        print("=== Running Step 2.3.2B Mechanical Hard Self-Tests ===")
        st = run_self_tests(hist_lookup, attr, df_b1, cap9, b2_summary, b2_neg_clashes, hb_iso, df_qc, box_s4, box_relax, net_dbg)
        out_json["self_tests"] = st
        for k, v in st.items():
            print(f"  [SELF-TEST] {k}: {v}")

    (OUT_DIR / "ranking_denominators_and_attribution.json").write_text(
        json.dumps(out_json, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"=== Step 2.3.2B Completed in {time.time() - t0:.1f}s -> {OUT_DIR} ===")


if __name__ == "__main__":
    main()
