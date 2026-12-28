"""Extract locked local core region (Chains K, P, R: Tetherin + AP-1 u1 + HIV-1 Nef)
from a multi-frame CryoDyna CG PDB into per-frame MARTINI PDB files ready for CG2AT2.

Automatically splits chains at missing-residue sequence gaps (res_id jump > 1) with TER
records and unique segment chain IDs so GROMACS/CG2AT2 never creates unphysical long bonds
across missing loops.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "repro"))
from paths import enforce_safe_write_targets, get_repo_root


def parse_models(pdb_path: Path):
    """Yield (model_idx_1based, list_of_atom_lines) from a multi-model PDB."""
    models = []
    cur_lines = []
    in_model = False
    model_idx = 0
    with open(pdb_path, "r") as f:
        for line in f:
            if line.startswith("MODEL"):
                in_model = True
                model_idx += 1
                cur_lines = []
            elif line.startswith("ENDMDL"):
                if cur_lines:
                    models.append((model_idx, cur_lines))
                in_model = False
                cur_lines = []
            elif line.startswith("ATOM"):
                if not in_model:
                    in_model = True
                    model_idx = 1
                    cur_lines = []
                cur_lines.append(line)
    if cur_lines:
        models.append((model_idx, cur_lines))
    return models


def split_core_segments(atom_lines, target_chains):
    """Filter target chains and split into contiguous residue segments at sequence gaps."""
    target_set = set(target_chains)
    # Preserve order of appearance
    filtered = []
    for line in atom_lines:
        ch = line[21]
        if ch in target_set:
            res_id = int(line[22:26].strip())
            res_name = line[17:20].strip()
            atom_name = line[12:16].strip()
            filtered.append((ch, res_id, res_name, atom_name, line))

    # Group into contiguous segments: break when chain changes or res_id jumps > 1
    segments = []
    cur_seg = []
    prev_ch = None
    prev_rid = None
    for item in filtered:
        ch, rid, rname, aname, line = item
        if prev_ch is None:
            cur_seg = [item]
        elif ch != prev_ch or (rid != prev_rid and rid - prev_rid > 1):
            segments.append(cur_seg)
            cur_seg = [item]
        else:
            cur_seg.append(item)
        prev_ch, prev_rid = ch, rid
    if cur_seg:
        segments.append(cur_seg)

    return segments


def write_frame_pdb(segments, out_path: Path, seg_chain_ids):
    """Write a single-frame CG PDB with TER between contiguous segments and clean atom serials."""
    atom_serial = 1
    seg_meta = []
    with open(out_path, "w") as f:
        f.write("TITLE     EMPIAR-10177 LOCAL CORE REGION (Tetherin-K + AP1-u1-P + Nef-R)\n")
        for seg_idx, (seg, new_ch) in enumerate(zip(segments, seg_chain_ids)):
            orig_ch = seg[0][0]
            rids = sorted(set(x[1] for x in seg))
            n_beads = len(seg)
            seg_meta.append({
                "segment_index": seg_idx,
                "cg2at_chain_id": new_ch,
                "orig_chain_id": orig_ch,
                "orig_res_start": rids[0],
                "orig_res_end": rids[-1],
                "n_res": len(rids),
                "n_beads": n_beads,
            })
            # Re-number residues sequentially 1..N within each segment for cleanest CG2AT2 handling
            rid_map = {old_r: i + 1 for i, old_r in enumerate(rids)}
            for ch, rid, rname, aname, line in seg:
                new_rid = rid_map[rid]
                # Replace atom serial (cols 7-11), chain id (col 22), resSeq (cols 23-26)
                new_line = f"{line[:6]}{atom_serial:5d}{line[11:21]}{new_ch}{new_rid:4d}{line[26:]}"
                f.write(new_line)
                atom_serial += 1
            f.write("TER\n")
        f.write("END\n")
    return seg_meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_pdb", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--repo-root", default=None, help="Repository root override")
    parser.add_argument("--chains", nargs="+", default=["K", "P", "R"])
    parser.add_argument("--frames", nargs="+", type=int, default=None,
                        help="1-based frame indices to extract (default: all frames)")
    args = parser.parse_args()

    repo_root = get_repo_root(args.repo_root)
    # Pre-check out_dir (incl. existing subtree symlinks) and segment_map.json before reading input
    enforce_safe_write_targets([args.out_dir, args.out_dir / "segment_map.json"], repo_root=repo_root)

    models = parse_models(args.input_pdb)
    planned_targets = [args.out_dir, args.out_dir / "segment_map.json"]
    for m_idx, _ in models:
        if args.frames is not None and m_idx not in args.frames:
            continue
        planned_targets.append(args.out_dir / f"frame_{m_idx:02d}_core_cg.pdb")
    enforce_safe_write_targets(planned_targets, repo_root=repo_root)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loaded {len(models)} frames from {args.input_pdb}")

    seg_chain_pool = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    meta_all = {"input_pdb": str(args.input_pdb), "target_chains": args.chains, "frames": []}

    for m_idx, atom_lines in models:
        if args.frames is not None and m_idx not in args.frames:
            continue
        segments = split_core_segments(atom_lines, args.chains)
        seg_chain_ids = seg_chain_pool[:len(segments)]
        out_pdb = args.out_dir / f"frame_{m_idx:02d}_core_cg.pdb"
        seg_meta = write_frame_pdb(segments, out_pdb, seg_chain_ids)
        meta_all["frames"].append({
            "frame": m_idx,
            "cg_pdb": str(out_pdb),
            "n_segments": len(segments),
            "total_res": sum(s["n_res"] for s in seg_meta),
            "total_beads": sum(s["n_beads"] for s in seg_meta),
            "segments": seg_meta,
        })
        print(f"  Frame {m_idx:02d} -> {out_pdb} ({len(segments)} segments, "
              f"{sum(s['n_res'] for s in seg_meta)} res, {sum(s['n_beads'] for s in seg_meta)} beads)")

    with open(args.out_dir / "segment_map.json", "w") as f:
        json.dump(meta_all, f, indent=2)
    print(f"Saved metadata to {args.out_dir / 'segment_map.json'}")


if __name__ == "__main__":
    main()
