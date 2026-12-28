#!/usr/bin/env python3
"""
Step 3B-2: Route 1A Deep Generative Model — AvgFlow (ICML 2025, NVIDIA BioNeMo)
multi-conformer generation using continuous multi-molecule GPU batching.

Note: ET-Flow's sole official checkpoint host (Zenodo 14226681) returns HTTP 403
from this cluster network; therefore we invoke our pre-approved sole 1A fallback
AvgFlow (52M DiT Reflow checkpoint from NVIDIA NGC) with K=5 conformers/mol across
all 4,428 Tier-1 molecules (100% have <=151 atoms including H, fitting max_n=200).
"""

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
    import yaml
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem

    RDLogger.DisableLog("rdApp.*")
except ImportError:
    np = pd = yaml = Chem = RDLogger = AllChem = None  # type: ignore[assignment]

sys.path.insert(0, str(Path(__file__).resolve().parent / "repro"))
from paths import enforce_safe_write_targets, get_external_paths, get_repo_root, require_out_path_or_exit

AVGFLOW_ROOT = str(get_external_paths()["avgflow_root"])
sys.path.insert(0, os.path.join(AVGFLOW_ROOT, "avgflow"))


def _init_cpu_worker():
    """Ensure CPU-only worker processes never touch CUDA / GPU JAX backends."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["JAX_PLATFORMS"] = "cpu"
    sys.path.insert(0, os.path.join(AVGFLOW_ROOT, "avgflow"))


def _featurize_one(task):
    idx, mol_id, smi = task
    try:
        from dataloader.preprocess import mol2features

        mol2d = Chem.MolFromSmiles(smi)
        if mol2d is None:
            return idx, mol_id, None, "invalid_smiles"
        mol_h = Chem.AddHs(mol2d)
        n_atoms = mol_h.GetNumAtoms()
        if n_atoms > 200:
            return idx, mol_id, None, f"too_many_atoms:{n_atoms}"
        graph = mol2features(mol_h, "drugs")
        return idx, mol_id, graph, None
    except Exception as e:
        return idx, mol_id, None, f"feat_err:{e}"


def _pad_1d(x, N, dtype):
    out = np.zeros((N,), dtype=dtype)
    n = min(len(x), N)
    out[:n] = x[:n]
    return out


def _pad_2d(x, N, dtype):
    out = np.zeros((N, x.shape[1]), dtype=dtype)
    n = min(x.shape[0], N)
    out[:n] = x[:n]
    return out


def _pack_batch(slot_graphs, max_n, batchsize):
    max_ne = max_n * max_n
    b = batchsize
    node_feats = np.zeros((b, max_n, slot_graphs[0]["node_feats"].shape[1]), dtype=np.float32)
    pe = np.zeros((b, max_n, slot_graphs[0]["pe"].shape[1]), dtype=np.float32)
    mask = np.zeros((b, max_n), dtype=np.float32)
    senders = np.zeros((b, max_ne), dtype=np.int32)
    receivers = np.zeros((b, max_ne), dtype=np.int32)
    edge_types = np.zeros((b, max_ne), dtype=np.int32)
    graph_feats = np.zeros((b, 5), dtype=np.float32)

    for i, g in enumerate(slot_graphs):
        n_node = g["node_feats"].shape[0]
        node_feats[i, :n_node] = g["node_feats"]
        pe[i, :n_node] = g["pe"]
        mask[i, :n_node] = 1.0
        n_e = len(g["senders"])
        senders[i, :n_e] = g["senders"]
        receivers[i, :n_e] = g["receivers"]
        edge_types[i, :n_e] = np.argmax(g["edge_types"], axis=1)

    return {
        "node_feats": node_feats,
        "pe": pe,
        "mask": mask,
        "senders": senders,
        "receivers": receivers,
        "edge_types": edge_types,
        "graph_feats": graph_feats,
    }


def _eval_mmff_energy(mol, cid):
    try:
        props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
        if props is not None:
            ff = AllChem.MMFFGetMoleculeForceField(mol, props, confId=cid)
            if ff is not None:
                return float(ff.CalcEnergy())
    except Exception:
        pass
    try:
        ff = AllChem.UFFGetMoleculeForceField(mol, confId=cid)
        if ff is not None:
            return float(ff.CalcEnergy())
    except Exception:
        pass
    return float("nan")


def _get_chiral_tags(mol):
    return Chem.FindMolChiralCenters(mol, includeUnassigned=False, useLegacyImplementation=False)


def _postprocess_one(task):
    mol_id, smi, stratum, rotb, is_macro, coords_list, mmff_polish_steps = task
    from utils.rdkit_utils import add_conformer_to_mol, post_hoc_flip_mol

    t0 = time.perf_counter()
    mol2d = Chem.MolFromSmiles(smi)
    if mol2d is None or not coords_list:
        return {
            "mol_id": mol_id,
            "stratum": stratum,
            "RotB": rotb,
            "is_macrocycle": is_macro,
            "success": False,
            "num_confs": 0,
            "mean_pairwise_rmsd": float("nan"),
            "max_pairwise_rmsd": float("nan"),
            "min_energy": float("nan"),
            "median_energy": float("nan"),
            "raw_median_energy": float("nan"),
            "chiral_match_frac": float("nan"),
            "elapsed_s": time.perf_counter() - t0,
            "sdf_blocks": [],
        }

    ref_chiral = _get_chiral_tags(mol2d)
    base_mol = Chem.AddHs(mol2d)
    mol_multi = Chem.Mol(base_mol)
    mol_multi.RemoveAllConformers()

    raw_energies = []
    final_energies = []
    chiral_ok = 0

    for coords in coords_list:
        if not np.all(np.isfinite(coords)):
            continue
        conf_mol = add_conformer_to_mol(base_mol, coords)
        try:
            conf_mol = post_hoc_flip_mol(gt_smis=smi, gen_mol=conf_mol)
        except Exception:
            pass

        e_raw = _eval_mmff_energy(conf_mol, 0)
        raw_energies.append(e_raw)

        if mmff_polish_steps > 0:
            try:
                props = AllChem.MMFFGetMoleculeProperties(conf_mol, mmffVariant="MMFF94s")
                if props is not None:
                    ff = AllChem.MMFFGetMoleculeForceField(conf_mol, props, confId=0)
                    if ff is not None:
                        ff.Minimize(maxIts=mmff_polish_steps)
            except Exception:
                pass

        e_fin = _eval_mmff_energy(conf_mol, 0)
        final_energies.append(e_fin)

        cid = mol_multi.AddConformer(conf_mol.GetConformer(0), assignId=True)
        m_chk = Chem.Mol(conf_mol)
        Chem.AssignStereochemistryFrom3D(m_chk, confId=0)
        if _get_chiral_tags(Chem.RemoveHs(m_chk)) == ref_chiral:
            chiral_ok += 1

    n_ok = mol_multi.GetNumConformers()
    if n_ok == 0:
        return {
            "mol_id": mol_id,
            "stratum": stratum,
            "RotB": rotb,
            "is_macrocycle": is_macro,
            "success": False,
            "num_confs": 0,
            "mean_pairwise_rmsd": float("nan"),
            "max_pairwise_rmsd": float("nan"),
            "min_energy": float("nan"),
            "median_energy": float("nan"),
            "raw_median_energy": float("nan"),
            "chiral_match_frac": float("nan"),
            "elapsed_s": time.perf_counter() - t0,
            "sdf_blocks": [],
        }

    # Sort conformers by final energy
    order = sorted(range(n_ok), key=lambda k: (np.isnan(final_energies[k]), final_energies[k]))

    mol_noh = Chem.RemoveHs(mol_multi)
    pair_rmsds = []
    if n_ok >= 2:
        for i in range(n_ok):
            for j in range(i + 1, n_ok):
                try:
                    rmsd = AllChem.GetConformerRMS(mol_noh, order[i], order[j], prealigned=False)
                    pair_rmsds.append(float(rmsd))
                except Exception:
                    pass

    sdf_blocks = []
    for rank, cidx in enumerate(order):
        m_single = Chem.Mol(base_mol)
        m_single.RemoveAllConformers()
        m_single.AddConformer(Chem.Conformer(mol_multi.GetConformer(cidx)), assignId=True)
        e_val = final_energies[cidx]
        m_single.SetProp("_Name", f"{mol_id}__conf{rank:02d}")
        m_single.SetProp("mol_id", str(mol_id))
        m_single.SetProp("conf_idx", str(rank))
        m_single.SetProp("generator", "avgflow_52m_reflow")
        m_single.SetProp("stratum", str(stratum))
        m_single.SetProp("RotB", str(rotb))
        m_single.SetProp("mmff_energy_kcal", f"{e_val:.4f}" if not np.isnan(e_val) else "nan")
        sdf_blocks.append(
            Chem.MolToMolBlock(m_single)
            + "\n".join(f">  <{k}>\n{m_single.GetProp(k)}\n" for k in m_single.GetPropNames())
            + "\n$$$$\n"
        )

    valid_fin = [e for e in final_energies if not np.isnan(e)]
    valid_raw = [e for e in raw_energies if not np.isnan(e)]
    return {
        "mol_id": mol_id,
        "stratum": stratum,
        "RotB": rotb,
        "is_macrocycle": is_macro,
        "success": True,
        "num_confs": n_ok,
        "mean_pairwise_rmsd": float(np.mean(pair_rmsds)) if pair_rmsds else 0.0,
        "max_pairwise_rmsd": float(np.max(pair_rmsds)) if pair_rmsds else 0.0,
        "min_energy": float(np.min(valid_fin)) if valid_fin else float("nan"),
        "median_energy": float(np.median(valid_fin)) if valid_fin else float("nan"),
        "raw_median_energy": float(np.median(valid_raw)) if valid_raw else float("nan"),
        "chiral_match_frac": float(chiral_ok / n_ok),
        "elapsed_s": time.perf_counter() - t0,
        "sdf_blocks": sdf_blocks,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-csv",
        default="10177/trackb_prep/libraries/clean/tier1_master_clean.csv",
    )
    parser.add_argument(
        "--config",
        default=os.path.join(AVGFLOW_ROOT, "config/generation_config/avgflow_52m_reflow_gen.yaml"),
    )
    parser.add_argument(
        "--ckpt",
        default=os.path.join(AVGFLOW_ROOT, "checkpoints/avgflow_52m_reflow_ckpt.pkl"),
    )
    parser.add_argument("--out-dir", default=None, help="Required isolated output directory (protected default disabled)")
    parser.add_argument("--repo-root", default=None, help="Repository root override")
    parser.add_argument("--num-confs", type=int, default=5)
    parser.add_argument("--batchsize", type=int, default=32)
    parser.add_argument("--n-steps", type=int, default=4, help="Euler steps for Reflow model (2-5)")
    parser.add_argument("--mmff-polish-steps", type=int, default=0, help="Optional MMFF94s polish steps (0=raw)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    repo_root = get_repo_root(args.repo_root)
    out_dir = require_out_path_or_exit(args.out_dir, "--out-dir", "trackb_step3_confgen_avgflow.py")
    enforce_safe_write_targets(
        [
            out_dir,
            out_dir / "avgflow_confs.sdf",
            out_dir / "avgflow_confgen_metrics.csv",
            out_dir / "avgflow_confgen_summary.json",
        ],
        repo_root=repo_root,
    )
    if np is None or pd is None or Chem is None or yaml is None:
        sys.exit("ERROR: numpy, pandas, pyyaml, rdkit are required to execute trackb_step3_confgen_avgflow.py")

    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.input_csv)
    if args.limit > 0:
        df = df.head(args.limit).copy()

    # Step 1: Parallel CPU featurization BEFORE initializing JAX GPU (spawned CPU-only workers)
    t_feat0 = time.perf_counter()
    feat_tasks = [(idx, row["mol_id"], row["canonical_smiles"]) for idx, row in df.iterrows()]
    graphs_by_idx = {}
    feat_errors = []
    spawn_ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=spawn_ctx, initializer=_init_cpu_worker
    ) as ex:
        for done_n, (idx, mol_id, g, err) in enumerate(ex.map(_featurize_one, feat_tasks, chunksize=32), start=1):
            if g is not None:
                graphs_by_idx[idx] = g
            else:
                feat_errors.append((mol_id, err))
            if done_n % 1000 == 0 or done_n == len(feat_tasks):
                print(
                    f"[AvgFlow Featurize] {done_n}/{len(feat_tasks)} ({time.perf_counter()-t_feat0:.1f}s)",
                    flush=True,
                )
    feat_wall_s = time.perf_counter() - t_feat0
    print(
        f"[AvgFlow] Featurized {len(graphs_by_idx)}/{len(df)} molecules in {feat_wall_s:.2f}s "
        f"(errors={len(feat_errors)})",
        flush=True,
    )

    # Step 2: Initialize JAX + AvgFlow 52M Reflow model on GPU
    import jax
    import jax.numpy as jnp
    from flax import nnx
    from flow_matcher.flow_matcher import _generate_ode
    from nn.model import ConformerFlowTransformer
    from utils.model_utils import load_ckpt_from_pkl

    print(f"[AvgFlow] JAX devices: {jax.devices()}", flush=True)
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    max_n = int(config["model"]["max_n"])
    rngs = nnx.Rngs(0)
    model = ConformerFlowTransformer(
        max_n=max_n,
        node_raw_feat_dim=config["model"]["feat_dim"],
        pe_dim=config["model"]["pe_dim"],
        graph_feat_dim=config["model"]["graph_feat_dim"],
        cond_dim=config["model"]["cond_dim"],
        n_edge_type=config["model"]["n_edge_type"],
        edge_type_emb_dim=config["model"]["edge_type_emb_dim"],
        node_dim=config["model"]["node_dim"],
        n_heads=config["model"]["n_heads"],
        n_layers=config["model"]["n_layers"],
        rngs=rngs,
        n_registers=config["model"]["n_registers"],
    )
    model = load_ckpt_from_pkl(fname=args.ckpt, model=model, use_ema=config.get("use_ema", True))
    print(f"[AvgFlow] Loaded checkpoint: {args.ckpt}", flush=True)

    # Build flat list of (mol_idx, conf_slot)
    slots = []
    for idx in sorted(graphs_by_idx.keys()):
        for c in range(args.num_confs):
            slots.append((idx, c))

    n_slots = len(slots)
    bs = args.batchsize
    n_batches = (n_slots + bs - 1) // bs
    coords_per_mol = {idx: [] for idx in graphs_by_idx.keys()}

    key = jax.random.key(args.seed)
    t_gpu_compile_start = time.perf_counter()
    t_gpu_run_start = None

    for b_idx in range(n_batches):
        batch_slots = slots[b_idx * bs : (b_idx + 1) * bs]
        real_len = len(batch_slots)
        # Pad last incomplete batch with repeats of the last slot
        if real_len < bs:
            batch_slots = batch_slots + [batch_slots[-1]] * (bs - real_len)

        slot_graphs = [graphs_by_idx[idx] for idx, _ in batch_slots]
        batch_np = _pack_batch(slot_graphs, max_n, bs)
        batch_jnp = {k: jnp.asarray(v) for k, v in batch_np.items()}

        key, sample_key = jax.random.split(key)
        traj = _generate_ode(
            model,
            batch_jnp,
            sample_key,
            args.n_steps,
            "uniform",
            2.0,
            "euler",
        )
        # Force sync and bring final coordinates (bs, max_n, 3) to host
        final_pos = np.asarray(traj[-1])

        if b_idx == 0:
            jit_compile_s = time.perf_counter() - t_gpu_compile_start
            print(f"[AvgFlow] First batch + XLA JIT compile took {jit_compile_s:.2f}s", flush=True)
            t_gpu_run_start = time.perf_counter()

        for i in range(real_len):
            m_idx, _ = batch_slots[i]
            n_atoms = graphs_by_idx[m_idx]["node_feats"].shape[0]
            coords_per_mol[m_idx].append(final_pos[i, :n_atoms, :].copy())

        if (b_idx + 1) % 50 == 0 or (b_idx + 1) == n_batches:
            done_confs = min((b_idx + 1) * bs, n_slots)
            dt = time.perf_counter() - t_gpu_compile_start
            print(
                f"[AvgFlow GPU] batch {b_idx+1}/{n_batches} | {done_confs}/{n_slots} confs "
                f"({dt:.1f}s total, {done_confs/max(dt,1e-6):.1f} conf/s)",
                flush=True,
            )

    gpu_total_s = time.perf_counter() - t_gpu_compile_start
    gpu_steady_s = time.perf_counter() - t_gpu_run_start if t_gpu_run_start else gpu_total_s

    # Step 3: Post-processing, chirality flip, energy & pairwise RMSD metrics in parallel
    t_post0 = time.perf_counter()
    post_tasks = []
    for idx, row in df.iterrows():
        post_tasks.append(
            (
                row["mol_id"],
                row["canonical_smiles"],
                row["stratum"],
                int(row["RotB"]),
                bool(row["is_macrocycle"]),
                coords_per_mol.get(idx, []),
                args.mmff_polish_steps,
            )
        )

    results = []
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=spawn_ctx, initializer=_init_cpu_worker
    ) as ex:
        for done_n, res in enumerate(ex.map(_postprocess_one, post_tasks, chunksize=16), start=1):
            results.append(res)
            if done_n % 1000 == 0 or done_n == len(post_tasks):
                print(
                    f"[AvgFlow Postprocess] {done_n}/{len(post_tasks)} ({time.perf_counter()-t_post0:.1f}s)",
                    flush=True,
                )
    post_wall_s = time.perf_counter() - t_post0

    sdf_path = out_dir / "avgflow_confs.sdf"
    total_confs = 0
    rows = []
    with sdf_path.open("w") as f_sdf:
        for r in results:
            for blk in r["sdf_blocks"]:
                f_sdf.write(blk)
                total_confs += 1
            rows.append({k: v for k, v in r.items() if k != "sdf_blocks"})

    mdf = pd.DataFrame(rows)
    metrics_csv = out_dir / "avgflow_confgen_metrics.csv"
    mdf.to_csv(metrics_csv, index=False)

    succ = mdf[mdf["success"]]
    by_stratum = {}
    for st, grp in mdf.groupby("stratum"):
        g_succ = grp[grp["success"]]
        by_stratum[st] = {
            "total": int(len(grp)),
            "success": int(len(g_succ)),
            "success_rate_pct": round(100.0 * len(g_succ) / max(len(grp), 1), 2),
            "mean_confs": round(float(g_succ["num_confs"].mean()), 2) if len(g_succ) else 0.0,
            "mean_pairwise_rmsd_A": round(float(g_succ["mean_pairwise_rmsd"].mean()), 3) if len(g_succ) else None,
            "median_min_energy_kcal": round(float(g_succ["min_energy"].median()), 2) if len(g_succ) else None,
            "chiral_match_pct": round(100.0 * float(g_succ["chiral_match_frac"].mean()), 2) if len(g_succ) else None,
        }

    rotb_low = succ[succ["RotB"] < 7]
    rotb_high = succ[succ["RotB"] >= 7]
    total_wall_s = feat_wall_s + gpu_total_s + post_wall_s

    summary = {
        "generator": "AvgFlow_52M_Reflow",
        "fallback_note": "Activated sole pre-approved 1A fallback because ET-Flow Zenodo checkpoint host (14226681) returns HTTP 403 from cluster network.",
        "n_steps": args.n_steps,
        "batchsize": args.batchsize,
        "mmff_polish_steps": args.mmff_polish_steps,
        "num_confs_target": args.num_confs,
        "total_molecules": int(len(mdf)),
        "success_molecules": int(len(succ)),
        "failed_molecules": int(len(mdf) - len(succ)),
        "success_rate_pct": round(100.0 * len(succ) / max(len(mdf), 1), 3),
        "feat_errors_count": len(feat_errors),
        "total_conformers_generated": int(total_confs),
        "mean_confs_per_mol": round(total_confs / max(len(succ), 1), 3),
        "featurize_time_s": round(feat_wall_s, 2),
        "gpu_total_time_s": round(gpu_total_s, 2),
        "gpu_steady_time_s": round(gpu_steady_s, 2),
        "postprocess_time_s": round(post_wall_s, 2),
        "total_wall_time_s": round(total_wall_s, 2),
        "gpu_throughput_mol_per_s": round(len(succ) / max(gpu_total_s, 1e-6), 2),
        "gpu_throughput_conf_per_s": round(total_confs / max(gpu_total_s, 1e-6), 2),
        "end2end_throughput_mol_per_s": round(len(succ) / max(total_wall_s, 1e-6), 2),
        "overall_mean_pairwise_rmsd_A": round(float(succ["mean_pairwise_rmsd"].mean()), 3),
        "rotb_lt7_mean_pairwise_rmsd_A": round(float(rotb_low["mean_pairwise_rmsd"].mean()), 3),
        "rotb_ge7_mean_pairwise_rmsd_A": round(float(rotb_high["mean_pairwise_rmsd"].mean()), 3),
        "overall_median_min_energy_kcal": round(float(succ["min_energy"].median()), 2),
        "overall_raw_median_energy_kcal": round(float(succ["raw_median_energy"].median()), 2),
        "overall_chiral_match_pct": round(100.0 * float(succ["chiral_match_frac"].mean()), 2),
        "by_stratum": by_stratum,
        "output_sdf": str(sdf_path),
        "output_metrics_csv": str(metrics_csv),
    }

    summary_json = out_dir / "avgflow_confgen_summary.json"
    with summary_json.open("w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
