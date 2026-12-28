#!/usr/bin/env python3
"""
Track B Step 4 - Part 3: Production Runner for DSDP (Rigid) vs DSDPFlex (Flexible Sidechains).

Supports:
  - mode=rigid : ~/DSDP/DSDP_redocking/DSDP with parallel GPU workers (--workers)
  - mode=flex  : ~/trackb_tools/DSDPFlex/bin/DSDPflex using chunked --ligand_batch
                 (amortizes protein grid setup; falls back to per-ligand on any batch error)

Saves Top-3 poses (ligand PDBQT + flex sidechain PDBQT) for every ligand-frame pair,
plus per-frame scores CSV and JSON benchmark summary.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

try:
    import pandas as pd
except ImportError:
    pd = None  # type: ignore[assignment]

sys.path.insert(0, str(Path(__file__).resolve().parent / "repro"))
from paths import enforce_safe_write_targets, get_external_paths, get_repo_root, require_out_path_or_exit

_EXT = get_external_paths()
DSDP_RIGID_BIN = str(_EXT["dsdp_bin"])
DSDP_FLEX_BIN = str(_EXT["dsdpflex_bin"])


def parse_pdbqt_scores(pdbqt_path: Path):
    """Parse all REMARK DSDP RESULT scores from a DSDP / DSDPFlex output PDBQT."""
    if not pdbqt_path.exists() or pdbqt_path.stat().st_size < 50:
        return []
    scores = []
    for line in pdbqt_path.open("r", errors="ignore"):
        if line.startswith("REMARK DSDP RESULT:"):
            parts = line.split()
            try:
                scores.append(float(parts[-1]))
            except Exception:
                pass
    return scores


def run_single_rigid(task):
    """Run one rigid DSDP docking job."""
    mid, lig_p, prot_p, bmin, bmax, out_p, log_p, ex, depth, top_n, resume = task
    if resume:
        sc = parse_pdbqt_scores(out_p)
        if sc:
            return mid, True, sc, 0.0, "cached"

    out_p.parent.mkdir(parents=True, exist_ok=True)
    log_p.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        DSDP_RIGID_BIN,
        "--ligand", str(lig_p),
        "--protein", str(prot_p),
        "--box_min", *[str(x) for x in bmin],
        "--box_max", *[str(x) for x in bmax],
        "--exhaustiveness", str(ex),
        "--search_depth", str(depth),
        "--top_n", str(top_n),
        "--out", str(out_p),
        "--log", str(log_p),
    ]
    t0 = time.perf_counter()
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        dt = time.perf_counter() - t0
        sc = parse_pdbqt_scores(out_p)
        if res.returncode == 0 and sc:
            return mid, True, sc, dt, "ok"
        return mid, False, [], dt, f"rc={res.returncode}"
    except Exception as e:
        dt = time.perf_counter() - t0
        return mid, False, [], dt, f"exc={e}"


def run_single_flex(mid, lig_p, ainfo, out_lig, out_flex, log_p, ex, depth, top_n):
    """Fallback single-ligand DSDPFlex run."""
    cmd = [
        DSDP_FLEX_BIN,
        "--ligand", str(lig_p),
        "--protein", str(ainfo["rigid_pdbqt"]),
        "--flex", str(ainfo["flex_pdbqt"]),
        "--box_min", *[str(x) for x in ainfo["box_min"]],
        "--box_max", *[str(x) for x in ainfo["box_max"]],
        "--ligbox_min", *[str(x) for x in ainfo["ligbox_min"]],
        "--ligbox_max", *[str(x) for x in ainfo["ligbox_max"]],
        "--exhaustiveness", str(ex),
        "--search_depth", str(depth),
        "--top_n", str(top_n),
        "--out", str(out_lig),
        "--out_flex", str(out_flex),
        "--log", str(log_p),
    ]
    t0 = time.perf_counter()
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        dt = time.perf_counter() - t0
        sc = parse_pdbqt_scores(out_lig)
        if res.returncode == 0 and sc:
            return mid, True, sc, dt, "ok_single"
        return mid, False, [], dt, f"rc={res.returncode}"
    except Exception as e:
        dt = time.perf_counter() - t0
        return mid, False, [], dt, f"exc={e}"


def run_flex_frame(frame_id, lig_list, ainfo, frame_out_dir, ex, depth, top_n, batch_size, resume):
    """Run DSDPFlex for one frame using chunked --ligand_batch with per-ligand fallback."""
    pose_dir = frame_out_dir / "poses"
    flex_dir = frame_out_dir / "flex_poses"
    log_dir = frame_out_dir / "logs"
    pose_dir.mkdir(parents=True, exist_ok=True)
    flex_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    todo = []
    for mid, lig_p in lig_list:
        out_lig = pose_dir / f"{mid}_out.pdbqt"
        out_flex = flex_dir / f"{mid}_flex.pdbqt"
        if resume:
            sc = parse_pdbqt_scores(out_lig)
            if sc and out_flex.exists() and out_flex.stat().st_size > 50:
                results[mid] = (True, sc, 0.0, "cached")
                continue
        todo.append((mid, lig_p, out_lig, out_flex))

    # Process todo in chunks via --ligand_batch
    for c_idx in range(0, len(todo), batch_size):
        chunk = todo[c_idx : c_idx + batch_size]
        batch_txt = log_dir / f"batch_{c_idx // batch_size:03d}.txt"
        batch_log = log_dir / f"batch_{c_idx // batch_size:03d}.log"
        lines = [f"{lig_p} {out_lig} {out_flex}\n" for _, lig_p, out_lig, out_flex in chunk]
        batch_txt.write_text("".join(lines))

        cmd = [
            DSDP_FLEX_BIN,
            "--ligand_batch", str(batch_txt),
            "--protein", str(ainfo["rigid_pdbqt"]),
            "--flex", str(ainfo["flex_pdbqt"]),
            "--box_min", *[str(x) for x in ainfo["box_min"]],
            "--box_max", *[str(x) for x in ainfo["box_max"]],
            "--ligbox_min", *[str(x) for x in ainfo["ligbox_min"]],
            "--ligbox_max", *[str(x) for x in ainfo["ligbox_max"]],
            "--exhaustiveness", str(ex),
            "--search_depth", str(depth),
            "--top_n", str(top_n),
            "--log", str(batch_log),
        ]
        t0 = time.perf_counter()
        res = subprocess.run(cmd, capture_output=True, text=True)
        dt = time.perf_counter() - t0
        per_lig_dt = dt / max(len(chunk), 1)

        missing = []
        for mid, lig_p, out_lig, out_flex in chunk:
            sc = parse_pdbqt_scores(out_lig)
            if sc and out_flex.exists() and out_flex.stat().st_size > 50:
                results[mid] = (True, sc, per_lig_dt, "ok_batch")
            else:
                missing.append((mid, lig_p, out_lig, out_flex))

        # Fallback per-ligand for any missing/failed items in chunk
        if missing:
            print(
                f"[{frame_id}] batch {c_idx // batch_size:03d} had {len(missing)}/{len(chunk)} missing "
                f"(rc={res.returncode}); running per-ligand fallback...",
                flush=True,
            )
            for mid, lig_p, out_lig, out_flex in missing:
                s_log = log_dir / f"{mid}_single.log"
                _, ok, sc, sdt, status = run_single_flex(
                    mid, lig_p, ainfo, out_lig, out_flex, s_log, ex, depth, top_n
                )
                results[mid] = (ok, sc, sdt, status)

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["rigid", "flex"], required=True)
    parser.add_argument("--box", choices=["box1", "box2"], required=True)
    parser.add_argument("--arm", required=True, help="e.g. box1_rigid, box1_flex5, box2_rigid, box2_w113, box2_flex4")
    parser.add_argument("--frames", nargs="+", required=True)
    parser.add_argument("--manifests", nargs="+", required=True, help="CSV manifest(s) containing mol_id")
    parser.add_argument("--ligand-dir", default="10177/trackb_step4/ligands/pdbqt")
    parser.add_argument("--receptor-config", default="10177/trackb_step4/receptors/step4_receptor_configs.json")
    parser.add_argument("--out-root", default=None, help="Required isolated output root directory (protected default disabled)")
    parser.add_argument("--repo-root", default=None, help="Repository root override")
    parser.add_argument("--exhaustiveness", type=int, default=384)
    parser.add_argument("--search-depth", type=int, default=40)
    parser.add_argument("--top-n", type=int, default=3)
    parser.add_argument("--workers", type=int, default=2, help="Parallel workers for rigid DSDP")
    parser.add_argument("--batch-size", type=int, default=60, help="Chunk size for DSDPFlex --ligand_batch")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    repo_root = get_repo_root(args.repo_root)
    out_root = require_out_path_or_exit(args.out_root, "--out-root", "trackb_step4_run_docking.py")
    arm_root = out_root / args.arm
    planned_targets = [out_root, arm_root]
    for fid in args.frames:
        fdir = arm_root / fid
        planned_targets.extend([
            fdir,
            fdir / "poses",
            fdir / "flex_poses",
            fdir / "logs",
            fdir / f"scores_{fid}.csv",
            fdir / f"summary_{fid}.json",
        ])
    enforce_safe_write_targets(planned_targets, repo_root=repo_root)

    if pd is None:
        sys.exit("ERROR: pandas is required to execute trackb_step4_run_docking.py")

    rec_cfg = json.load(open(args.receptor_config))
    lig_dir = Path(args.ligand_dir)

    # Load unique ordered mol_ids from manifest(s)
    mol_ids = []
    seen = set()
    for mpath in args.manifests:
        df = pd.read_csv(mpath)
        for mid in df["mol_id"].tolist():
            if mid not in seen:
                seen.add(mid)
                mol_ids.append(mid)

    lig_list = []
    for mid in mol_ids:
        lp = lig_dir / f"{mid}.pdbqt"
        if not lp.exists():
            sys.exit(f"ERROR: missing chirality-verified PDBQT for {mid}: {lp}")
        lig_list.append((mid, lp))

    # Full per-molecule and batch-log write-target check BEFORE any mkdir or docking (S32-01)
    detailed_targets = list(planned_targets)
    n_batches = (len(lig_list) + max(args.batch_size, 1) - 1) // max(args.batch_size, 1)
    for fid in args.frames:
        fdir = arm_root / fid
        for mid, _ in lig_list:
            detailed_targets.append(fdir / "poses" / f"{mid}_out.pdbqt")
            if args.mode == "flex":
                detailed_targets.append(fdir / "flex_poses" / f"{mid}_flex.pdbqt")
                detailed_targets.append(fdir / "logs" / f"{mid}_single.log")
            else:
                detailed_targets.append(fdir / "logs" / f"{mid}.log")
        if args.mode == "flex":
            for b_idx in range(n_batches):
                detailed_targets.append(fdir / "logs" / f"batch_{b_idx:03d}.txt")
                detailed_targets.append(fdir / "logs" / f"batch_{b_idx:03d}.log")
    enforce_safe_write_targets(detailed_targets, repo_root=repo_root)

    print(
        f"Starting Step 4 docking: mode={args.mode}, box={args.box}, arm={args.arm}, "
        f"n_ligands={len(lig_list)}, frames={args.frames}",
        flush=True,
    )

    arm_root.mkdir(parents=True, exist_ok=True)

    for fid in args.frames:
        finfo = rec_cfg["frames"][fid]
        frame_out_dir = arm_root / fid
        frame_out_dir.mkdir(parents=True, exist_ok=True)
        t_frame0 = time.perf_counter()

        if args.mode == "rigid":
            pose_dir = frame_out_dir / "poses"
            log_dir = frame_out_dir / "logs"
            pose_dir.mkdir(parents=True, exist_ok=True)
            log_dir.mkdir(parents=True, exist_ok=True)
            binfo = finfo["boxes"][args.box]
            tasks = [
                (
                    mid,
                    lig_p,
                    finfo["full_rigid_pdbqt"],
                    binfo["box_min"],
                    binfo["box_max"],
                    pose_dir / f"{mid}_out.pdbqt",
                    log_dir / f"{mid}.log",
                    args.exhaustiveness,
                    args.search_depth,
                    args.top_n,
                    args.resume,
                )
                for mid, lig_p in lig_list
            ]
            results = {}
            with ThreadPoolExecutor(max_workers=args.workers) as ex_pool:
                for mid, ok, sc, dt, status in ex_pool.map(run_single_rigid, tasks):
                    results[mid] = (ok, sc, dt, status)
        else:
            ainfo = finfo["flex_arms"][args.arm]
            results = run_flex_frame(
                fid,
                lig_list,
                ainfo,
                frame_out_dir,
                args.exhaustiveness,
                args.search_depth,
                args.top_n,
                args.batch_size,
                args.resume,
            )

        wall_s = time.perf_counter() - t_frame0

        rows = []
        n_ok = 0
        n_fail = 0
        for mid, _ in lig_list:
            ok, sc, dt, status = results[mid]
            if ok and sc:
                n_ok += 1
                s1 = sc[0]
                s2 = sc[1] if len(sc) > 1 else None
                s3 = sc[2] if len(sc) > 2 else None
            else:
                n_fail += 1
                s1 = s2 = s3 = None
            rows.append(
                {
                    "mol_id": mid,
                    "frame": fid,
                    "arm": args.arm,
                    "mode": args.mode,
                    "box": args.box,
                    "success": ok,
                    "status": status,
                    "top1_score": s1,
                    "top2_score": s2,
                    "top3_score": s3,
                    "n_modes": len(sc),
                    "pose_pdbqt": str(frame_out_dir / "poses" / f"{mid}_out.pdbqt") if ok else "",
                    "flex_pdbqt": str(frame_out_dir / "flex_poses" / f"{mid}_flex.pdbqt")
                    if (ok and args.mode == "flex")
                    else "",
                }
            )

        res_df = pd.DataFrame(rows)
        res_df.to_csv(frame_out_dir / f"scores_{fid}.csv", index=False)

        valid_scores = res_df["top1_score"].dropna()
        summary = {
            "arm": args.arm,
            "mode": args.mode,
            "box": args.box,
            "frame": fid,
            "n_total": len(lig_list),
            "n_ok": n_ok,
            "n_fail": n_fail,
            "wall_time_s": round(wall_s, 2),
            "throughput_lig_per_s": round(len(lig_list) / max(wall_s, 1e-6), 3),
            "median_top1": round(float(valid_scores.median()), 4) if len(valid_scores) else None,
            "mean_top1": round(float(valid_scores.mean()), 4) if len(valid_scores) else None,
            "best_top1": round(float(valid_scores.min()), 4) if len(valid_scores) else None,
            "clash_gt0_count": int((valid_scores > 0.0).sum()),
            "clash_gt0_pct": round(100.0 * (valid_scores > 0.0).mean(), 2) if len(valid_scores) else None,
            "BENCH_OK": n_fail == 0,
        }
        with (frame_out_dir / f"summary_{fid}.json").open("w") as f:
            json.dump(summary, f, indent=2)

        print(
            f"[{args.arm} | {fid}] ok={n_ok}/{len(lig_list)}, wall={wall_s:.1f}s "
            f"({summary['throughput_lig_per_s']:.2f} lig/s), median={summary['median_top1']}, "
            f"best={summary['best_top1']}, clash>0={summary['clash_gt0_count']} ({summary['clash_gt0_pct']}%)",
            flush=True,
        )

    print(f"ALL_FRAMES_DONE arm={args.arm} frames={args.frames}", flush=True)


if __name__ == "__main__":
    main()
