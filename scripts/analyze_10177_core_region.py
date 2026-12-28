"""Step 2 (updated multi-scale consistency) & Step 3 (interface-level opening/closing
and local core-region selection) for EMPIAR-10177 (AP-1:Arf1:tetherin-Nef trimer).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

try:
    import numpy as np
    from scipy.spatial.distance import cdist
    from scipy.stats import spearmanr
    import biotite.structure.io.pdb as pdb
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    np = cdist = spearmanr = pdb = matplotlib = plt = None  # type: ignore[assignment]

sys.path.insert(0, str(Path(__file__).resolve().parent / "repro"))
from paths import enforce_safe_write_targets, get_external_paths, get_repo_root, require_out_path_or_exit

ATOM_DIR = Path("10177/atom_10177_local_0/0049_0048350")
CG_DIR = Path("10177/cg_10177_local_0/0079_0077360")
REF_DIR = get_external_paths()["shared_processed_dir"] / "train_atom"
REF_CG_PDB = Path("projects/struct_prior/10177/MIN/min.pdb")
OUT_DIR = None

SUBUNIT_MAP = {
    "A": "P1_Nef-pep",   "B": "P1_Tetherin", "C": "P1_AP1-b1",
    "D": "P1_Arf1-b1",   "E": "P1_AP1-g",    "F": "P1_Arf1-g",
    "G": "P1_AP1-u1",    "H": "P1_AP1-s1",   "I": "P1_Nef-core",
    "J": "P2_Nef-pep",   "K": "P2_Tetherin", "L": "P2_AP1-b1",
    "M": "P2_Arf1-b1",   "N": "P2_AP1-g",    "O": "P2_Arf1-g",
    "P": "P2_AP1-u1",    "Q": "P2_AP1-s1",   "R": "P2_Nef-core",
    "S": "P3_Nef-pep",   "T": "P3_Tetherin", "U": "P3_AP1-b1",
    "V": "P3_Arf1-b1",   "W": "P3_AP1-g",    "X": "P3_Arf1-g",
    "Y": "P3_AP1-u1",    "Z": "P3_AP1-s1",   "a": "P3_Nef-core",
}


def kabsch_align(mobile: np.ndarray, target: np.ndarray) -> np.ndarray:
    cm, ct = mobile.mean(axis=0), target.mean(axis=0)
    P, Q = mobile - cm, target - ct
    U, _, Vt = np.linalg.svd(P.T @ Q)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return P @ R.T + ct


def align_traj(coords: np.ndarray, ref: np.ndarray = None) -> np.ndarray:
    if ref is None:
        ref = coords[0]
    al = np.stack([kabsch_align(coords[t], ref) for t in range(coords.shape[0])], axis=0)
    mean_s = al.mean(axis=0)
    return np.stack([kabsch_align(al[t], mean_s) for t in range(coords.shape[0])], axis=0)


def load_backbone(pdb_path: Path, atom_name: str):
    f = pdb.PDBFile.read(str(pdb_path))
    arr = f.get_structure()
    if arr.stack_depth() == 1:
        a0 = arr[0]
        m = a0.atom_name == atom_name
        return a0.coord[m].astype(np.float64), np.array(a0.chain_id[m], dtype=str), np.array(a0.res_id[m], dtype=int)
    m = arr[0].atom_name == atom_name
    return (
        arr.coord[:, m, :].astype(np.float64),
        np.array(arr[0].chain_id[m], dtype=str),
        np.array(arr[0].res_id[m], dtype=int),
    )


def calc_rmsf(coords: np.ndarray) -> np.ndarray:
    mean_c = coords.mean(axis=0)
    return np.sqrt(np.mean(np.sum((coords - mean_c[None]) ** 2, axis=-1), axis=0))


def calc_local_subset_metrics(traj: np.ndarray, mask: np.ndarray):
    """Self-aligned internal RMSD span and mean MSD of a local multi-chain subset."""
    sub = align_traj(traj[:, mask, :])
    mean_s = sub.mean(axis=0)
    msd = np.mean(np.sum((sub - mean_s[None]) ** 2, axis=-1), axis=0)
    # Max pairwise RMSD across frames in trajectory
    T = sub.shape[0]
    max_rmsd = 0.0
    best_pair = (0, 0)
    for i in range(T):
        for j in range(i + 1, T):
            r = float(np.sqrt(np.mean(np.sum((sub[i] - sub[j]) ** 2, axis=-1))))
            if r > max_rmsd:
                max_rmsd = r
                best_pair = (i, j)
    return {
        "n_res": int(mask.sum()),
        "local_mean_msd_A2": round(float(msd.mean()), 3),
        "local_mean_rmsf_A": round(float(np.sqrt(msd).mean()), 3),
        "local_max_pairwise_rmsd_A": round(max_rmsd, 3),
        "local_max_pair_frames": [int(best_pair[0] + 1), int(best_pair[1] + 1)],
    }


def main():
    global OUT_DIR
    parser = argparse.ArgumentParser(description="Analyze EMPIAR-10177 core region (guarded)")
    parser.add_argument("--out-dir", default=None, help="Required isolated output directory (protected default disabled)")
    parser.add_argument("--repo-root", default=None, help="Repository root override")
    args = parser.parse_args()

    repo_root = get_repo_root(args.repo_root)
    out_dir = require_out_path_or_exit(args.out_dir, "--out-dir", "analyze_10177_core_region.py")
    enforce_safe_write_targets([out_dir], repo_root=repo_root)
    if np is None or pdb is None or plt is None:
        sys.exit("ERROR: numpy, scipy, biotite, matplotlib are required to execute analyze_10177_core_region.py")
    OUT_DIR = out_dir
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ref_bb, _, _ = load_backbone(REF_CG_PDB, "BB")
    atom_pc1, ch, rid = load_backbone(ATOM_DIR / "pca-1.pdb", "CA")
    ref_pc1, _, _ = load_backbone(REF_DIR / "pca-1.pdb", "CA")
    cg_pc2, cg_ch, _ = load_backbone(CG_DIR / "pca-2.pdb", "BB")
    cg_km, _, _ = load_backbone(CG_DIR / "pred.pdb", "BB")
    cg_pc1_clean, _, _ = load_backbone(CG_DIR / "pca-1.pdb", "BB")
    cg_pc1_clean = cg_pc1_clean[1:]  # exclude frame 1 outlier

    assert np.array_equal(ch, cg_ch), "Chain order mismatch between atom and CG!"
    unique_chains = list(dict.fromkeys(ch))

    # Align all trajectories into common reference frame
    trajs = {
        "atom_pc1": align_traj(atom_pc1, ref_bb),
        "ref_pc1": align_traj(ref_pc1, ref_bb),
        "cg_pc2": align_traj(cg_pc2, ref_bb),
        "cg_kmeans": align_traj(cg_km, ref_bb),
        "cg_pc1_f2_10": align_traj(cg_pc1_clean, ref_bb),
    }

    # 1. Updated multi-scale consistency table
    rmsfs = {k: calc_rmsf(v) for k, v in trajs.items()}
    chain_msds = {
        k: np.array([float(np.mean(rmsfs[k][ch == c] ** 2)) for c in unique_chains])
        for k in trajs
    }
    consistency = {}
    for a, b in [("atom_pc1", "ref_pc1"), ("atom_pc1", "cg_pc2"), ("atom_pc1", "cg_kmeans"),
                 ("ref_pc1", "cg_pc2"), ("ref_pc1", "cg_kmeans"), ("atom_pc1", "cg_pc1_f2_10")]:
        va = trajs[a][-1] - trajs[a][0]
        vb = trajs[b][-1] - trajs[b][0]
        cos_v = abs(float(np.dot(va.ravel(), vb.ravel()) / (np.linalg.norm(va) * np.linalg.norm(vb))))
        r_rmsf = float(np.corrcoef(rmsfs[a], rmsfs[b])[0, 1])
        rho_ch = float(spearmanr(chain_msds[a], chain_msds[b]).statistic)
        consistency[f"{a}_vs_{b}"] = {
            "abs_disp_vec_cosine": round(cos_v, 4),
            "per_res_rmsf_pearson_r": round(r_rmsf, 4),
            "per_chain_msd_spearman_rho": round(rho_ch, 4),
        }

    # 2. Scan ALL real inter-chain interfaces in reference structure (BB dist < 10 A, >= 5 pairs)
    interfaces = []
    for i in range(len(unique_chains)):
        for j in range(i + 1, len(unique_chains)):
            c1, c2 = unique_chains[i], unique_chains[j]
            m1, m2 = (ch == c1), (ch == c2)
            D_ref = cdist(ref_bb[m1], ref_bb[m2])
            contact_i, contact_j = np.where(D_ref < 10.0)
            if len(contact_i) < 5:
                continue
            idx1 = np.where(m1)[0][contact_i]
            idx2 = np.where(m2)[0][contact_j]
            union_m = m1 | m2

            # Measure interface opening across atom_pc1, ref_pc1, cg_pc2, cg_kmeans
            stats = {
                "pair": f"{c1}-{c2}",
                "subunits": f"{SUBUNIT_MAP[c1]} <-> {SUBUNIT_MAP[c2]}",
                "n_res_total": int(union_m.sum()),
                "n_ref_contacts_10A": int(len(contact_i)),
                "ref_contact_mean_dist_A": round(float(D_ref[contact_i, contact_j].mean()), 2),
            }
            for name in ["atom_pc1", "ref_pc1", "cg_pc2", "cg_kmeans"]:
                tr = trajs[name]
                # Contact pair distances per frame: (T, n_contacts)
                d_pairs = np.linalg.norm(tr[:, idx1, :] - tr[:, idx2, :], axis=-1)
                mean_d_per_frame = d_pairs.mean(axis=1)
                iface_span = float(mean_d_per_frame.max() - mean_d_per_frame.min())
                com1 = tr[:, m1, :].mean(axis=1)
                com2 = tr[:, m2, :].mean(axis=1)
                com_d = np.linalg.norm(com1 - com2, axis=-1)
                com_span = float(com_d.max() - com_d.min())
                # Local self-aligned RMSD span of this chain pair!
                loc = calc_local_subset_metrics(tr, union_m)
                stats[name] = {
                    "iface_dist_min_A": round(float(mean_d_per_frame.min()), 2),
                    "iface_dist_max_A": round(float(mean_d_per_frame.max()), 2),
                    "iface_opening_span_A": round(iface_span, 2),
                    "com_dist_span_A": round(com_span, 2),
                    "local_pair_max_rmsd_A": loc["local_max_pairwise_rmsd_A"],
                    "local_pair_mean_msd_A2": loc["local_mean_msd_A2"],
                }
            # Composite opening score: average of atom_pc1 and cg_kmeans interface opening
            stats["consensus_opening_A"] = round(
                0.5 * (stats["atom_pc1"]["iface_opening_span_A"] + stats["cg_kmeans"]["iface_opening_span_A"]), 2
            )
            stats["consensus_local_rmsd_A"] = round(
                0.5 * (stats["atom_pc1"]["local_pair_max_rmsd_A"] + stats["cg_kmeans"]["local_pair_max_rmsd_A"]), 2
            )
            interfaces.append(stats)

    interfaces.sort(key=lambda x: x["consensus_local_rmsd_A"], reverse=True)

    # 3. Evaluate concrete candidate core regions for Step 4 Local Backmapping + Ensemble Docking
    # Count CG beads per chain from min.pdb / cg pca-2.pdb
    f_cg = pdb.PDBFile.read(str(CG_DIR / "pca-2.pdb"))
    cg_all_atoms = f_cg.get_structure()[0]
    cg_all_ch = np.array(cg_all_atoms.chain_id, dtype=str)

    candidate_defs = {
        "C1_P2_Nef_Tetherin_u1 (R+K+P)": ["R", "K", "P"],
        "C2_P2_Nef_Tetherin_u1_s1 (R+K+P+Q)": ["R", "K", "P", "Q"],
        "C3_P2_b1_Arf1 (L+M)": ["L", "M"],
        "C4_P2_Nef_Tetherin_u1_Arf1 (R+K+P+M)": ["R", "K", "P", "M"],
        "C5_P2_Full_Cargo_Hinge (K+L+M+P+R)": ["K", "L", "M", "P", "R"],
        "C6_P1_Nef_Tetherin_u1 (I+B+G)": ["I", "B", "G"],
        "C7_P3_Nef_Tetherin_u1 (a+T+Y)": ["a", "T", "Y"],
    }
    # Also dynamically add top 2-chain and 3-chain combinations from top interfaces
    candidates = {}
    for cname, chains in candidate_defs.items():
        mask = np.isin(ch, chains)
        n_beads = int(np.isin(cg_all_ch, chains).sum())
        entry = {
            "chains": chains,
            "subunits": [SUBUNIT_MAP[c] for c in chains],
            "n_res": int(mask.sum()),
            "n_cg_beads": n_beads,
        }
        for name in ["atom_pc1", "ref_pc1", "cg_pc2", "cg_kmeans"]:
            entry[name] = calc_local_subset_metrics(trajs[name], mask)
            # Also global-aligned mean MSD of this region
            entry[name]["global_mean_msd_A2"] = round(float(np.mean(rmsfs[name][mask] ** 2)), 2)
        candidates[cname] = entry

    # 4. Plot top-15 interface opening comparison (Atom vs Ref vs CG K-means vs CG PC2)
    top15 = interfaces[:15]
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    y_pos = np.arange(len(top15))
    labels = [f"{x['pair']} ({x['subunits']})" for x in top15]
    w = 0.2
    for k, (mname, col) in enumerate([("ref_pc1", "#444444"), ("atom_pc1", "#1f77b4"),
                                      ("cg_kmeans", "#d62728"), ("cg_pc2", "#ff7f0e")]):
        vals_open = [x[mname]["iface_opening_span_A"] for x in top15]
        vals_rmsd = [x[mname]["local_pair_max_rmsd_A"] for x in top15]
        axes[0].barh(y_pos + (k - 1.5) * w, vals_open, height=w, label=mname, color=col, alpha=0.85)
        axes[1].barh(y_pos + (k - 1.5) * w, vals_rmsd, height=w, label=mname, color=col, alpha=0.85)

    for ax, title, xlabel in [
        (axes[0], "Top 15 Inter-Chain Interfaces: Contact Distance Opening Span", "Interface Mean Contact Distance Span (Å)"),
        (axes[1], "Top 15 Inter-Chain Interfaces: Local Self-Aligned RMSD Span", "Local Pair Max Pairwise RMSD (Å)"),
    ]:
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "step3_interface_opening_top15.png", dpi=200)
    plt.close()

    out = {
        "multiscale_consistency_updated": consistency,
        "top20_opening_interfaces": interfaces[:20],
        "candidate_core_regions": candidates,
    }
    with open(OUT_DIR / "core_region_analysis.json", "w") as f:
        json.dump(out, f, indent=2)

    print("=== UPDATED MULTI-SCALE CONSISTENCY ===")
    for k, v in consistency.items():
        print(f"  {k:28s}: |cos|={v['abs_disp_vec_cosine']:.4f}, rmsf_r={v['per_res_rmsf_pearson_r']:.4f}, chain_rho={v['per_chain_msd_spearman_rho']:.4f}")

    print("\n=== TOP 15 INTER-CHAIN OPENING INTERFACES (sorted by consensus local RMSD) ===")
    for x in interfaces[:15]:
        print(f"  {x['pair']:4s} [{x['subunits']:32s}] (n_res={x['n_res_total']:4d}, contacts={x['n_ref_contacts_10A']:3d}): "
              f"open(A/R/CGk/CG2)={x['atom_pc1']['iface_opening_span_A']:4.1f}/{x['ref_pc1']['iface_opening_span_A']:4.1f}/{x['cg_kmeans']['iface_opening_span_A']:4.1f}/{x['cg_pc2']['iface_opening_span_A']:4.1f} Å | "
              f"locRMSD={x['atom_pc1']['local_pair_max_rmsd_A']:4.1f}/{x['ref_pc1']['local_pair_max_rmsd_A']:4.1f}/{x['cg_kmeans']['local_pair_max_rmsd_A']:4.1f}/{x['cg_pc2']['local_pair_max_rmsd_A']:4.1f} Å")

    print("\n=== CANDIDATE CORE REGIONS FOR STEP 4 LOCAL BACKMAPPING ===")
    for cname, c in candidates.items():
        print(f"  {cname:40s}: {c['n_res']:4d} res / {c['n_cg_beads']:4d} beads | "
              f"locRMSD(A/R/CGk/CG2)={c['atom_pc1']['local_max_pairwise_rmsd_A']:4.1f}/{c['ref_pc1']['local_max_pairwise_rmsd_A']:4.1f}/{c['cg_kmeans']['local_max_pairwise_rmsd_A']:4.1f}/{c['cg_pc2']['local_max_pairwise_rmsd_A']:4.1f} Å | "
              f"globMSD(A/CGk)={c['atom_pc1']['global_mean_msd_A2']:5.1f}/{c['cg_kmeans']['global_mean_msd_A2']:5.1f} Å²")


if __name__ == "__main__":
    main()
