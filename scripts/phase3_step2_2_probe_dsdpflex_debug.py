#!/usr/bin/env python3
"""
Run DSDPFlex with --debug, --rescore --debug, --no_norm --debug, and --rank_ligand_only --debug
on representative legacy Step 4 poses to extract DSDPFlex's exact internal energy components:
  - flex_ratio = min(norm_param * DoF_lig / DoF_flex, norm_param)
  - * ligand-protein
  - * intra-ligand
  - * intra-protein
  - REMARK DSDP RESULT
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "repro"))
from paths import enforce_safe_write_targets, get_external_paths, get_repo_root, require_out_path_or_exit

DSDP_FLEX_BIN = str(get_external_paths()["dsdpflex_bin"])


def run_one(mode_name, extra_flags, lig_p, ainfo, out_dir: Path, tag: str):
    out_lig = out_dir / f"{tag}_{mode_name}_lig.pdbqt"
    out_flx = out_dir / f"{tag}_{mode_name}_flx.pdbqt"
    log_p = out_dir / f"{tag}_{mode_name}.log"
    cmd = [
        DSDP_FLEX_BIN,
        "--ligand", str(lig_p),
        "--protein", str(ainfo["rigid_pdbqt"]),
        "--flex", str(ainfo["flex_pdbqt"]),
        "--box_min", *[str(x) for x in ainfo["box_min"]],
        "--box_max", *[str(x) for x in ainfo["box_max"]],
        "--ligbox_min", *[str(x) for x in ainfo["ligbox_min"]],
        "--ligbox_max", *[str(x) for x in ainfo["ligbox_max"]],
        "--exhaustiveness", "384",
        "--search_depth", "40",
        "--top_n", "3",
        "--out", str(out_lig),
        "--out_flex", str(out_flx),
        "--log", str(log_p),
    ] + extra_flags
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    scores = []
    if out_lig.exists():
        for line in out_lig.open():
            if line.startswith("REMARK DSDP RESULT:"):
                scores.append(float(line.split()[-1]))
    # Parse debug lines from stdout/stderr
    txt = res.stdout + "\n" + res.stderr
    parsed = {
        "mode": mode_name,
        "rc": res.returncode,
        "scores": scores,
        "log_text": log_p.read_text() if log_p.exists() else "",
        "stdout_head": txt[:4000],
    }
    for key, pat in [
        ("flex_ratio_line", r"flex_ratio.*"),
        ("ligand_protein", r"\*\s*ligand-protein\s+([-+0-9\.eE]+)"),
        ("intra_ligand", r"\*\s*intra-ligand\s+([-+0-9\.eE]+)"),
        ("intra_protein", r"\*\s*intra-protein\s+([-+0-9\.eE]+)"),
        ("dof_ligand", r"DoF_ligand\s+(\d+)"),
    ]:
        matches = re.findall(pat, txt)
        if matches:
            parsed[key] = matches
    return parsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-json", default=None, help="Required isolated output JSON path (protected default disabled)")
    parser.add_argument("--repo-root", default=None, help="Repository root override")
    args = parser.parse_args()

    repo_root = get_repo_root(args.repo_root)
    out_json = require_out_path_or_exit(args.out_json, "--out-json", "phase3_step2_2_probe_dsdpflex_debug.py")
    out_dir = out_json.parent

    # Cases: test rescore on exact docked MODEL 0 poses + full docking in default / no_norm / rank_ligand_only
    cases = [
        ("box1_flex5", "frame_02", "IPPIDB_1925"),
        ("box1_flex5", "frame_02", "IPPIDB_1920"),
        ("box1_flex5", "frame_02", "EDRUG3D_2175"),
        ("box1_flex5", "frame_03", "IPPIDB_270"),
        ("box2_w113", "frame_03", "PROBE_DLC27_CID1363752"),
        ("box2_w113", "frame_03", "PROBE_B9_CID4553981"),
        ("box2_w113", "frame_03", "PROBE_BafilomycinA1_CID6436223"),
    ]
    modes = [
        "rescore_m0_default",
        "rescore_m0_nonorm",
        "rescore_m0_ligonly",
        "dock_default",
        "dock_ligonly",
        "dock_nonorm",
    ]
    planned_targets = [out_json, out_dir]
    for arm, fid, mid in cases:
        tag = f"{arm}_{fid}_{mid}"
        planned_targets.extend([out_dir / f"{tag}_m0_lig.pdbqt", out_dir / f"{tag}_m0_flx.pdbqt"])
        for mode_name in modes:
            planned_targets.extend([
                out_dir / f"{tag}_{mode_name}_lig.pdbqt",
                out_dir / f"{tag}_{mode_name}_flx.pdbqt",
                out_dir / f"{tag}_{mode_name}.log",
            ])
    # Guard out_json, out_json.parent, and all derived intermediate PDBQT/log files BEFORE mkdir
    enforce_safe_write_targets(planned_targets, repo_root=repo_root)

    out_dir.mkdir(parents=True, exist_ok=True)
    rec_cfg = json.load(open("10177/trackb_step4/receptors/step4_receptor_configs.json"))

    results = {}
    for arm, fid, mid in cases:
        tag = f"{arm}_{fid}_{mid}"
        ainfo = rec_cfg["frames"][fid]["flex_arms"][arm]
        lig_in = Path(f"10177/trackb_step4/ligands/pdbqt/{mid}.pdbqt")

        # Extract MODEL 0 of docked ligand and docked flex for --rescore exact verification
        dock_lig = Path(f"10177/trackb_step4/docking/{arm}/{fid}/poses/{mid}_out.pdbqt")
        dock_flx = Path(f"10177/trackb_step4/docking/{arm}/{fid}/flex_poses/{mid}_flex.pdbqt")
        m0_lig = out_dir / f"{tag}_m0_lig.pdbqt"
        m0_flx = out_dir / f"{tag}_m0_flx.pdbqt"
        for src, dst in [(dock_lig, m0_lig), (dock_flx, m0_flx)]:
            lines = []
            seen = False
            for ln in src.open():
                if ln.startswith("MODEL"):
                    if seen:
                        break
                    seen = True
                    continue
                if ln.startswith("ENDMDL"):
                    break
                if ln.startswith("REMARK DSDP RESULT:"):
                    continue
                lines.append(ln)
            dst.write_text("".join(lines))

        ainfo_m0 = dict(ainfo, flex_pdbqt=str(m0_flx))
        r_rescore = run_one("rescore_m0_default", ["--rescore", "--debug"], m0_lig, ainfo_m0, out_dir, tag)
        r_rescore_nonorm = run_one("rescore_m0_nonorm", ["--rescore", "--no_norm", "--debug"], m0_lig, ainfo_m0, out_dir, tag)
        r_rescore_ligonly = run_one("rescore_m0_ligonly", ["--rescore", "--rank_ligand_only", "--debug"], m0_lig, ainfo_m0, out_dir, tag)
        r_dock_def = run_one("dock_default", ["--debug"], lig_in, ainfo, out_dir, tag)
        r_dock_ligonly = run_one("dock_ligonly", ["--rank_ligand_only", "--debug"], lig_in, ainfo, out_dir, tag)
        r_dock_nonorm = run_one("dock_nonorm", ["--no_norm", "--debug"], lig_in, ainfo, out_dir, tag)

        results[tag] = {
            "arm": arm,
            "frame": fid,
            "mol_id": mid,
            "rescore_m0_default": r_rescore,
            "rescore_m0_nonorm": r_rescore_nonorm,
            "rescore_m0_ligonly": r_rescore_ligonly,
            "dock_default": r_dock_def,
            "dock_ligonly": r_dock_ligonly,
            "dock_nonorm": r_dock_nonorm,
        }
        print(
            f"[{tag}] rescore_def={r_rescore.get('scores')} "
            f"lp={r_rescore.get('ligand_protein')} il={r_rescore.get('intra_ligand')} ip={r_rescore.get('intra_protein')} "
            f"| dock_def={r_dock_def.get('scores')[:1]} dock_ligonly={r_dock_ligonly.get('scores')[:1]} dock_nonorm={r_dock_nonorm.get('scores')[:1]}",
            flush=True,
        )

    out_json.write_text(json.dumps(results, indent=2))
    print(f"Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
