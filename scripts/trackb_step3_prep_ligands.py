#!/usr/bin/env python3
"""
Step 3C: Convert 1A multi-conformer SDF (RDKit ETKDGv3 or AvgFlow/ET-Flow) into:
  1. flex_pdbqt/  : Top-1 conformer per molecule as flexible PDBQT (for standard Uni-Dock)
  2. rigid_pdbqt/ : All K conformers per molecule as rigid TORSDOF=0 PDBQT (for Uni-Dock MCDOCK)

Uses multiprocessing OpenBabel conversion and validates every generated PDBQT.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

try:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
except ImportError:
    Chem = RDLogger = None  # type: ignore[assignment]

sys.path.insert(0, str(Path(__file__).resolve().parent / "repro"))
from paths import enforce_safe_write_targets, get_external_paths, get_repo_root


def _convert_mol_chunk(args):
    chunk_idx, records, out_flex_dir, out_rigid_dir, obabel_bin, make_flex, make_rigid = args
    flex_ok = []
    rigid_ok = []
    failures = []

    with tempfile.TemporaryDirectory(prefix=f"ligprep_{chunk_idx}_") as tmpdir:
        tmpdir = Path(tmpdir)
        for mol_id, conf_idx, mol_block in records:
            sdf_p = tmpdir / f"{mol_id}_c{conf_idx}.sdf"
            sdf_p.write_text(mol_block)

            if make_flex and conf_idx == 0:
                flex_p = Path(out_flex_dir) / f"{mol_id}.pdbqt"
                cmd = [
                    obabel_bin,
                    "-isdf", str(sdf_p),
                    "-opdbqt", "-O", str(flex_p),
                    "--partialcharge", "gasteiger",
                ]
                res = subprocess.run(cmd, capture_output=True, text=True)
                if res.returncode == 0 and flex_p.exists() and flex_p.stat().st_size > 100:
                    txt = flex_p.read_text()
                    if "ATOM" in txt and "ROOT" in txt and "TORSDOF" in txt:
                        flex_ok.append((mol_id, str(flex_p)))
                    else:
                        failures.append((mol_id, conf_idx, "flex_invalid_pdbqt"))
                else:
                    failures.append((mol_id, conf_idx, f"flex_obabel_err:{res.returncode}"))

            if make_rigid:
                rigid_raw = tmpdir / f"{mol_id}_c{conf_idx}_raw.pdbqt"
                rigid_p = Path(out_rigid_dir) / f"{mol_id}__conf{conf_idx:02d}.pdbqt"
                cmd = [
                    obabel_bin,
                    "-isdf", str(sdf_p),
                    "-opdbqt", "-O", str(rigid_raw),
                    "-xr",
                    "--partialcharge", "gasteiger",
                ]
                res = subprocess.run(cmd, capture_output=True, text=True)
                if res.returncode == 0 and rigid_raw.exists():
                    lines = rigid_raw.read_text().splitlines()
                    atom_lines = [l for l in lines if l.startswith(("ATOM  ", "HETATM"))]
                    if len(atom_lines) > 0:
                        content = (
                            f"REMARK  Name = {mol_id}__conf{conf_idx:02d}\n"
                            "ROOT\n"
                            + "\n".join(atom_lines)
                            + "\nENDROOT\nTORSDOF 0\n"
                        )
                        rigid_p.write_text(content)
                        rigid_ok.append((mol_id, conf_idx, str(rigid_p)))
                    else:
                        failures.append((mol_id, conf_idx, "rigid_no_atoms"))
                else:
                    failures.append((mol_id, conf_idx, f"rigid_obabel_err:{res.returncode}"))

    return flex_ok, rigid_ok, failures


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-sdf", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--repo-root", default=None, help="Repository root override")
    parser.add_argument(
        "--obabel",
        default=None,
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-confs", type=int, default=5)
    parser.add_argument("--no-flex", action="store_true")
    parser.add_argument("--no-rigid", action="store_true")
    args = parser.parse_args()

    repo_root = get_repo_root(args.repo_root)
    if not args.obabel:
        args.obabel = str(get_external_paths(repo_root)["obabel_bin"])

    out_dir = Path(args.out_dir)
    flex_dir = out_dir / "flex_pdbqt"
    rigid_dir = out_dir / "rigid_pdbqt"
    enforce_safe_write_targets(
        [
            out_dir,
            flex_dir,
            rigid_dir,
            out_dir / "flex_index.txt",
            out_dir / "rigid_index.txt",
            out_dir / "prep_audit.json",
        ],
        repo_root=repo_root,
    )
    if Chem is None:
        sys.exit("ERROR: rdkit is required to execute trackb_step3_prep_ligands.py")
    if not args.no_flex:
        flex_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_rigid:
        rigid_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    suppl = Chem.SDMolSupplier(args.input_sdf, removeHs=False, sanitize=False)
    records = []
    seen_confs = {}
    for mol in suppl:
        if mol is None:
            continue
        mol_id = mol.GetProp("mol_id") if mol.HasProp("mol_id") else mol.GetProp("_Name").split("__conf")[0]
        if mol.HasProp("conf_idx"):
            conf_idx = int(mol.GetProp("conf_idx"))
        else:
            conf_idx = seen_confs.get(mol_id, 0)
        seen_confs[mol_id] = seen_confs.get(mol_id, 0) + 1
        if conf_idx >= args.max_confs:
            continue
        mol_block = Chem.MolToMolBlock(mol) + "\n$$$$\n"
        records.append((mol_id, conf_idx, mol_block))

    print(f"Loaded {len(records)} conformer records from {args.input_sdf} ({len(seen_confs)} unique mols)", flush=True)

    # Split into chunks for parallel workers
    chunk_size = max(1, len(records) // (args.workers * 8) + 1)
    chunks = [records[i : i + chunk_size] for i in range(0, len(records), chunk_size)]
    worker_args = [
        (i, ch, str(flex_dir), str(rigid_dir), args.obabel, not args.no_flex, not args.no_rigid)
        for i, ch in enumerate(chunks)
    ]

    all_flex = []
    all_rigid = []
    all_fail = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for f_ok, r_ok, fail in ex.map(_convert_mol_chunk, worker_args):
            all_flex.extend(f_ok)
            all_rigid.extend(r_ok)
            all_fail.extend(fail)

    all_flex.sort(key=lambda x: x[0])
    all_rigid.sort(key=lambda x: (x[0], x[1]))

    if not args.no_flex:
        (out_dir / "flex_index.txt").write_text("\n".join(p for _, p in all_flex) + "\n")
    if not args.no_rigid:
        (out_dir / "rigid_index.txt").write_text("\n".join(p for _, _, p in all_rigid) + "\n")

    elapsed = time.perf_counter() - t0
    summary = {
        "input_sdf": args.input_sdf,
        "unique_mols_in_sdf": len(seen_confs),
        "total_confs_in_sdf": len(records),
        "flex_pdbqt_ok": len(all_flex),
        "rigid_pdbqt_ok": len(all_rigid),
        "failures_count": len(all_fail),
        "failures_sample": all_fail[:20],
        "wall_time_s": round(elapsed, 2),
        "flex_index": str(out_dir / "flex_index.txt") if not args.no_flex else None,
        "rigid_index": str(out_dir / "rigid_index.txt") if not args.no_rigid else None,
    }
    with (out_dir / "prep_audit.json").open("w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    if len(all_flex) == 0 and not args.no_flex:
        sys.exit(1)


if __name__ == "__main__":
    main()
