#!/usr/bin/env python3
"""
Step 3D: Route 1B Uni-Dock v1.2.0 GPU batch screening across 10 CryoDyna frames.

Strictly reads per-frame adaptive centers from 10177/trackb_prep/pockets/box_configs.json
(Box 1: 26^3 A ternary dynamic PPI cleft; Box 2: 20^3 A Nef F90/W113 hydrophobic groove).

Supports:
  - flex         : Standard flexible-ligand Uni-Dock GPU batch (--search_mode balance)
  - mcdock_rigid : Rigid pre-generated multi-conformer docking (TORSDOF=0, --search_mode fast),
                   automatically aggregates best conformer per mol_id per frame, and optionally
                   cleans non-winning pose files to keep NFS metadata light.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

try:
    import pandas as pd
except ImportError:
    pd = None  # type: ignore[assignment]

sys.path.insert(0, str(Path(__file__).resolve().parent / "repro"))
from paths import enforce_safe_write_targets, get_external_paths, get_repo_root

VINA_RE = re.compile(r"REMARK VINA RESULT:\s+([+-]?\d+\.\d+)\s+([+-]?\d+\.\d+)\s+([+-]?\d+\.\d+)")
GPU_TIME_RE = re.compile(r"Time spend on GPU is\s+([\d.]+)\s+ms")


def parse_pdbqt_top_score(pdbqt_path: Path):
    """Extract top-1 Vina affinity (kcal/mol) and num_modes from a Uni-Dock output PDBQT."""
    best = None
    n_modes = 0
    try:
        with pdbqt_path.open("r") as f:
            for line in f:
                if line.startswith("REMARK VINA RESULT:"):
                    m = VINA_RE.search(line)
                    if m:
                        n_modes += 1
                        score = float(m.group(1))
                        if best is None or score < best:
                            best = score
    except Exception:
        return None, 0
    return best, n_modes


def run_frame_chunked(
    unidock_bin: str,
    receptor_pdbqt: Path,
    ligand_paths: list,
    box_info: dict,
    out_pose_dir: Path,
    search_mode: str,
    num_modes: int,
    seed: int,
    chunk_size: int,
):
    """Run Uni-Dock in manageable batches (avoiding excessive CLI/memory overhead)."""
    out_pose_dir.mkdir(parents=True, exist_ok=True)
    total_gpu_ms = 0.0
    t0 = time.perf_counter()

    for c_idx in range(0, len(ligand_paths), chunk_size):
        chunk = ligand_paths[c_idx : c_idx + chunk_size]
        idx_file = out_pose_dir / f"_chunk_{c_idx // chunk_size:03d}.txt"
        idx_file.write_text("\n".join(chunk) + "\n")

        cmd = [
            unidock_bin,
            "--receptor", str(receptor_pdbqt),
            "--ligand_index", str(idx_file),
            "--center_x", str(box_info["center_x"]),
            "--center_y", str(box_info["center_y"]),
            "--center_z", str(box_info["center_z"]),
            "--size_x", str(box_info["size_x"]),
            "--size_y", str(box_info["size_y"]),
            "--size_z", str(box_info["size_z"]),
            "--scoring", "vina",
            "--search_mode", search_mode,
            "--num_modes", str(num_modes),
            "--seed", str(seed),
            "--verbosity", "1",
            "--dir", str(out_pose_dir),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        idx_file.unlink(missing_ok=True)
        if res.returncode != 0:
            print(f"WARNING: Uni-Dock chunk {c_idx} returned {res.returncode}:\n{res.stderr[:500]}", flush=True)
        for m in GPU_TIME_RE.finditer(res.stdout):
            total_gpu_ms += float(m.group(1))

    wall_s = time.perf_counter() - t0
    return wall_s, total_gpu_ms / 1000.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--box-config", default="10177/trackb_prep/pockets/box_configs.json")
    parser.add_argument("--receptor-dir", default="10177/trackb_step3/receptors/pdbqt")
    parser.add_argument("--ligand-index", required=True)
    parser.add_argument("--box", choices=["box1", "box2"], required=True)
    parser.add_argument("--mode", choices=["flex", "mcdock_rigid"], required=True)
    parser.add_argument("--generator-tag", required=True, help="e.g. rdkit or avgflow or etflow")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--repo-root", default=None, help="Repository root override")
    parser.add_argument("--search-mode", default=None, help="Override fast/balance/detail")
    parser.add_argument("--num-modes", type=int, default=None)
    parser.add_argument("--chunk-size", type=int, default=2500)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--frames", default="all", help="Comma-separated frame IDs or 'all'")
    parser.add_argument("--keep-all-poses", action="store_true", help="Keep all poses even in mcdock_rigid")
    parser.add_argument(
        "--unidock",
        default=None,
    )
    args = parser.parse_args()

    repo_root = get_repo_root(args.repo_root)
    if not args.unidock:
        args.unidock = str(get_external_paths(repo_root)["unidock_bin"])

    out_dir = Path(args.out_dir)
    enforce_safe_write_targets(
        [out_dir, out_dir / "poses", out_dir / "top_poses", out_dir / "docking_benchmark.json"],
        repo_root=repo_root,
    )
    if pd is None:
        sys.exit("ERROR: pandas is required to execute trackb_step3_run_unidock.py")

    search_mode = args.search_mode or ("balance" if args.mode == "flex" else "fast")
    num_modes = args.num_modes or (3 if args.mode == "flex" else 1)

    with open(args.box_config, "r") as f:
        box_cfg = json.load(f)

    ligand_paths = [l.strip() for l in Path(args.ligand_index).read_text().splitlines() if l.strip()]
    if not ligand_paths:
        sys.exit(f"ERROR: empty ligand index {args.ligand_index}")

    frame_ids = sorted(box_cfg["frames"].keys())
    if args.frames != "all":
        frame_ids = [x.strip() for x in args.frames.split(",") if x.strip()]

    # Full per-frame, per-chunk, per-pose, and rmtree target check BEFORE any mkdir or docking (S32-01)
    detailed_targets = [out_dir, out_dir / "poses", out_dir / "top_poses", out_dir / "docking_benchmark.json"]
    n_chunks = (len(ligand_paths) + max(args.chunk_size, 1) - 1) // max(args.chunk_size, 1)
    for fid in frame_ids:
        f_pose_dir = out_dir / "poses" / fid
        f_top_dir = out_dir / "top_poses" / fid
        detailed_targets.extend([
            f_pose_dir,
            f_top_dir,
            out_dir / f"{fid}_scores.csv",
            out_dir / f"{fid}_confs_raw.csv.gz",
        ])
        for c_idx in range(n_chunks):
            detailed_targets.append(f_pose_dir / f"_chunk_{c_idx:03d}.txt")
        for lp in ligand_paths:
            stem = Path(lp).stem
            detailed_targets.append(f_pose_dir / f"{stem}_out.pdbqt")
            if args.mode == "mcdock_rigid" and not args.keep_all_poses:
                if "__conf" in stem:
                    mol_id, c_str = stem.rsplit("__conf", 1)
                    try:
                        c_int = int(c_str)
                    except ValueError:
                        c_int = 0
                else:
                    mol_id, c_int = stem, 0
                detailed_targets.append(f_top_dir / f"{mol_id}__best_conf{c_int:02d}_out.pdbqt")
    enforce_safe_write_targets(detailed_targets, repo_root=repo_root)

    out_dir.mkdir(parents=True, exist_ok=True)
    rec_dir = Path(args.receptor_dir)

    bench = {
        "mode": args.mode,
        "generator": args.generator_tag,
        "box": args.box,
        "search_mode": search_mode,
        "num_modes": num_modes,
        "num_input_ligands": len(ligand_paths),
        "frames": {},
    }

    t_all = time.perf_counter()
    for fid in frame_ids:
        box_info = box_cfg["frames"][fid][args.box]
        rec_pdbqt = rec_dir / f"{fid}_core_RKP.pdbqt"
        pose_dir = out_dir / "poses" / fid
        scores_csv = out_dir / f"{fid}_scores.csv"

        if scores_csv.exists():
            print(f"[{args.generator_tag}|{args.mode}|{args.box}|{fid}] Already exists -> skipping", flush=True)
            continue

        print(
            f"[{args.generator_tag}|{args.mode}|{args.box}|{fid}] Docking {len(ligand_paths)} ligands "
            f"center=({box_info['center_x']:.2f},{box_info['center_y']:.2f},{box_info['center_z']:.2f}) "
            f"size=({box_info['size_x']},{box_info['size_y']},{box_info['size_z']}) mode={search_mode} ...",
            flush=True,
        )
        wall_s, gpu_s = run_frame_chunked(
            args.unidock,
            rec_pdbqt,
            ligand_paths,
            box_info,
            pose_dir,
            search_mode,
            num_modes,
            args.seed,
            args.chunk_size,
        )

        # Parse outputs
        rows = []
        for lp in ligand_paths:
            stem = Path(lp).stem
            out_p = pose_dir / f"{stem}_out.pdbqt"
            score, nm = parse_pdbqt_top_score(out_p) if out_p.exists() else (None, 0)
            if "__conf" in stem:
                mol_id, c_str = stem.rsplit("__conf", 1)
                conf_idx = int(c_str)
            else:
                mol_id = stem
                conf_idx = 0
            rows.append(
                {
                    "mol_id": mol_id,
                    "conf_idx": conf_idx,
                    "ligand_stem": stem,
                    "frame": fid,
                    "box": args.box,
                    "score_kcal": score,
                    "num_modes": nm,
                    "pose_path": str(out_p) if out_p.exists() else "",
                }
            )

        df_raw = pd.DataFrame(rows)
        if args.mode == "mcdock_rigid":
            # Save per-conformer raw scores compactly, and aggregate best conformer per mol_id
            df_raw.drop(columns=["pose_path"]).to_csv(out_dir / f"{fid}_confs_raw.csv.gz", index=False)
            df_valid = df_raw.dropna(subset=["score_kcal"]).copy()
            idx_best = df_valid.groupby("mol_id")["score_kcal"].idxmin()
            df_best = df_valid.loc[idx_best].copy()

            # Preserve missing mol_ids as NaN
            all_mols = pd.DataFrame({"mol_id": sorted(df_raw["mol_id"].unique())})
            df_out = all_mols.merge(df_best, on="mol_id", how="left")
            df_out["frame"] = fid
            df_out["box"] = args.box

            # Keep only top-300 + probe poses to save NFS inodes unless --keep-all-poses
            if not args.keep_all_poses:
                top_dir = out_dir / "top_poses" / fid
                top_dir.mkdir(parents=True, exist_ok=True)
                keep_df = pd.concat([
                    df_best[df_best["mol_id"].str.startswith("PROBE_")],
                    df_best.nsmallest(300, "score_kcal"),
                ]).drop_duplicates(subset=["mol_id"])
                for _, kr in keep_df.iterrows():
                    src = Path(kr["pose_path"])
                    if src.exists():
                        shutil.copy2(src, top_dir / f"{kr['mol_id']}__best_conf{int(kr['conf_idx']):02d}_out.pdbqt")
                shutil.rmtree(pose_dir, ignore_errors=True)
                df_out["pose_path"] = ""
            df_out.to_csv(scores_csv, index=False)
            valid_n = int(df_out["score_kcal"].notna().sum())
            med_score = float(df_out["score_kcal"].median()) if valid_n else None
            best_score = float(df_out["score_kcal"].min()) if valid_n else None
        else:
            df_raw.to_csv(scores_csv, index=False)
            valid_n = int(df_raw["score_kcal"].notna().sum())
            med_score = float(df_raw["score_kcal"].median()) if valid_n else None
            best_score = float(df_raw["score_kcal"].min()) if valid_n else None

        bench["frames"][fid] = {
            "wall_time_s": round(wall_s, 2),
            "gpu_kernel_time_s": round(gpu_s, 2),
            "throughput_input_per_s": round(len(ligand_paths) / max(wall_s, 1e-6), 2),
            "gpu_throughput_input_per_s": round(len(ligand_paths) / max(gpu_s, 1e-6), 2) if gpu_s > 0 else None,
            "valid_scored_mols": valid_n,
            "median_score_kcal": round(med_score, 3) if med_score is not None else None,
            "best_score_kcal": round(best_score, 3) if best_score is not None else None,
        }
        print(
            f"  -> {fid} done in {wall_s:.1f}s (GPU {gpu_s:.1f}s, {len(ligand_paths)/max(wall_s,1e-6):.1f} lig/s): "
            f"scored={valid_n}, median={med_score:.3f}, best={best_score:.3f}",
            flush=True,
        )

    bench["total_wall_time_s"] = round(time.perf_counter() - t_all, 2)
    bench_path = out_dir / "docking_benchmark.json"
    if bench["frames"] or not bench_path.exists():
        with bench_path.open("w") as f:
            json.dump(bench, f, indent=2)
        print(f"Saved benchmark -> {bench_path}", flush=True)
    else:
        print(f"All frames skipped; kept existing {bench_path}", flush=True)


if __name__ == "__main__":
    main()
