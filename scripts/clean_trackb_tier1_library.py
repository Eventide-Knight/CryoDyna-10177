"""Track B Step 2: RDKit cleaning, standardization, deduplication, and physicochemical profiling
for the Tier-1 screening library (iPPI-DB + e-Drug3D) and official PubChem positive probes.

Strictly decoupled from downstream docking engines (no engine-specific RotB hard cutoffs);
outputs clean canonical SMILES, SDF (for probes), full descriptor CSVs, funnel summary JSON,
and a 4-panel chemical-space comparison figure.

Run with: ~/miniconda3/envs/trackb_chem/bin/python scripts/clean_trackb_tier1_library.py
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, FilterCatalog, Lipinski, QED, rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize

    RDLogger.DisableLog("rdApp.*")
except ImportError:
    matplotlib = plt = np = pd = Chem = RDLogger = None  # type: ignore[assignment]
    Descriptors = FilterCatalog = Lipinski = QED = rdMolDescriptors = rdMolStandardize = None  # type: ignore[assignment]

sys.path.insert(0, str(Path(__file__).resolve().parent / "repro"))
from paths import enforce_safe_write_targets, get_repo_root, require_out_path_or_exit

RAW_LIB_DIR = Path("10177/trackb_prep/libraries/raw")
CLEAN_LIB_DIR: Optional[Path] = None
RAW_PROBE_DIR = Path("10177/trackb_prep/probes/raw")
CLEAN_PROBE_DIR: Optional[Path] = None

ALLOWED_ELEMENTS = {"C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I"}
MIN_MW = 150.0
MAX_MW = 1000.0
MIN_HEAVY = 10

PROBE_SPECS = [
    ("DLC27", 1363752, "qc_probe_box2", "Nef SH3 RT-loop (F90/W113) core QC probe; Kd ~0.98 uM"),
    ("D1", 308963, "qc_probe_box2", "Nef SH3 surface (F90/W113) core QC probe; Betzi PNAS 2007"),
    ("B9", 4553981, "ref_dimer_only", "Nef homodimer interface inhibitor (Hck-IN-1); reference only (local single Chain R)"),
    ("ConcanamycinA", 6438151, "ref_macrocycle_only", "18-membered macrolide Nef-AP1 pathway control; reference only"),
    ("BafilomycinA1", 6436223, "ref_macrocycle_only", "16-membered macrolide Nef-AP1 pathway control; reference only"),
]


def build_pains_catalog() -> FilterCatalog.FilterCatalog:
    params = FilterCatalog.FilterCatalogParams()
    params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    return FilterCatalog.FilterCatalog(params)


def standardize_mol(
    mol: Chem.Mol,
    lfc: rdMolStandardize.LargestFragmentChooser,
    uncharger: rdMolStandardize.Uncharger,
    skip_filters: bool = False,
) -> Tuple[Optional[Chem.Mol], str]:
    """Standardize molecule: sanitize -> largest organic fragment -> uncharge -> element/MW filter."""
    if mol is None:
        return None, "parse_failed"
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return None, "sanitize_failed"

    try:
        mol = rdMolStandardize.Cleanup(mol)
        mol = lfc.choose(mol)
        mol = uncharger.uncharge(mol)
        Chem.SanitizeMol(mol)
    except Exception:
        return None, "standardize_failed"

    atoms = [a.GetSymbol() for a in mol.GetAtoms()]
    if not atoms or "C" not in atoms:
        return None, "non_organic_no_carbon"

    if not skip_filters:
        bad_el = set(atoms) - ALLOWED_ELEMENTS
        if bad_el:
            return None, "disallowed_element"
        heavy = mol.GetNumHeavyAtoms()
        mw = Descriptors.MolWt(mol)
        if heavy < MIN_HEAVY or mw < MIN_MW:
            return None, "too_small_lt150Da_or_lt10HA"
        if mw > MAX_MW:
            return None, "too_large_gt1000Da"

    return mol, "ok"


def compute_descriptors(
    mol: Chem.Mol,
    pains_cat: FilterCatalog.FilterCatalog,
) -> dict:
    mw = float(Descriptors.MolWt(mol))
    heavy = int(mol.GetNumHeavyAtoms())
    clogp = float(Descriptors.MolLogP(mol))
    hbd = int(Lipinski.NumHDonors(mol))
    hba = int(Lipinski.NumHAcceptors(mol))
    tpsa = float(rdMolDescriptors.CalcTPSA(mol))
    rotb = int(Lipinski.NumRotatableBonds(mol))
    n_rings = int(rdMolDescriptors.CalcNumRings(mol))
    n_arom_rings = int(rdMolDescriptors.CalcNumAromaticRings(mol))
    fsp3 = float(rdMolDescriptors.CalcFractionCSP3(mol))
    qed_val = float(QED.qed(mol))
    ri = mol.GetRingInfo()
    atom_rings = ri.AtomRings()
    max_ring_size = max((len(r) for r in atom_rings), default=0)
    is_macrocycle = max_ring_size >= 12

    pains_match = pains_cat.GetFirstMatch(mol)
    pains_flag = pains_match is not None
    pains_desc = pains_match.GetDescription() if pains_flag else ""

    # PPI-oriented chemical space strata (decoupled from docking engines)
    if is_macrocycle:
        stratum = "macrocycle"
    elif mw < 300.0:
        stratum = "fragment_like"
    elif mw < 400.0:
        stratum = "ro5_druglike"
    elif mw <= 650.0:
        stratum = "ppi_core_400_650"
    else:
        stratum = "extended_650_1000"

    # Rule-of-Four (Morelli/iPPI-DB PPI profile) score (0-4) & target PPI sweet spot
    ro4_score = int(mw > 400.0) + int(clogp > 4.0) + int(n_rings > 4) + int(hba > 4)
    ppi_sweetspot = (350.0 <= mw <= 650.0) and (fsp3 >= 0.30) and (n_rings >= 3) and (clogp <= 5.5)

    can_smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    ik = Chem.MolToInchiKey(mol)

    return {
        "canonical_smiles": can_smi,
        "inchikey": ik,
        "inchikey14": ik[:14],
        "MW": round(mw, 2),
        "HeavyAtoms": heavy,
        "cLogP": round(clogp, 2),
        "HBD": hbd,
        "HBA": hba,
        "TPSA": round(tpsa, 2),
        "RotB": rotb,
        "NumRings": n_rings,
        "NumAromRings": n_arom_rings,
        "Fsp3": round(fsp3, 3),
        "QED": round(qed_val, 3),
        "MaxRingSize": max_ring_size,
        "is_macrocycle": is_macrocycle,
        "stratum": stratum,
        "Ro4_score": ro4_score,
        "ppi_sweetspot": ppi_sweetspot,
        "pains_flag": pains_flag,
        "pains_desc": pains_desc,
    }


def load_ippidb(csv_path: Path) -> List[Tuple[str, str, Optional[Chem.Mol]]]:
    items = []
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_id = f"IPPIDB_{row['id'].strip()}"
            cname = (row.get("common_name") or "").strip()
            smi = (row.get("canonical_smile") or "").strip()
            mol = Chem.MolFromSmiles(smi) if smi else None
            items.append((raw_id, cname, mol))
    return items


def load_edrug3d(sdf_path: Path) -> List[Tuple[str, str, Optional[Chem.Mol]]]:
    items = []
    suppl = Chem.SDMolSupplier(str(sdf_path), sanitize=False, removeHs=True)
    for idx, mol in enumerate(suppl, start=1):
        if mol is None:
            items.append((f"EDRUG3D_{idx:04d}", "", None))
            continue
        name = mol.GetProp("_Name").strip() if mol.HasProp("_Name") else ""
        if not name and mol.HasProp("Name"):
            name = mol.GetProp("Name").strip()
        raw_id = f"EDRUG3D_{idx:04d}"
        items.append((raw_id, name, mol))
    return items


def process_library(
    name: str,
    raw_items: List[Tuple[str, str, Optional[Chem.Mol]]],
    role: str,
    lfc: rdMolStandardize.LargestFragmentChooser,
    uncharger: rdMolStandardize.Uncharger,
    pains_cat: FilterCatalog.FilterCatalog,
) -> Tuple[List[dict], dict]:
    drop_counts: Counter = Counter()
    seen_ik: Dict[str, dict] = {}
    records: List[dict] = []

    for raw_id, cname, mol in raw_items:
        std_mol, status = standardize_mol(mol, lfc, uncharger, skip_filters=False)
        if std_mol is None:
            drop_counts[status] += 1
            continue
        desc = compute_descriptors(std_mol, pains_cat)
        ik = desc["inchikey"]
        if ik in seen_ik:
            drop_counts["intra_library_duplicate"] += 1
            continue
        rec = {
            "mol_id": raw_id,
            "orig_name": cname,
            "source": name,
            "role": role,
            **desc,
        }
        seen_ik[ik] = rec
        records.append(rec)

    funnel = {
        "source": name,
        "raw_total": len(raw_items),
        "clean_unique": len(records),
        "clean_no_pains": sum(1 for r in records if not r["pains_flag"]),
        "pains_flagged": sum(1 for r in records if r["pains_flag"]),
        "drop_reasons": dict(drop_counts),
        "strata_counts": dict(Counter(r["stratum"] for r in records)),
    }
    return records, funnel


def process_probes(
    lfc: rdMolStandardize.LargestFragmentChooser,
    uncharger: rdMolStandardize.Uncharger,
    pains_cat: FilterCatalog.FilterCatalog,
) -> Tuple[List[dict], List[Chem.Mol]]:
    records = []
    mols_out = []
    for pname, cid, role, note in PROBE_SPECS:
        sdf_path = RAW_PROBE_DIR / f"{pname}_CID{cid}.sdf"
        suppl = Chem.SDMolSupplier(str(sdf_path), sanitize=False, removeHs=True)
        mol = suppl[0] if len(suppl) > 0 else None
        std_mol, status = standardize_mol(mol, lfc, uncharger, skip_filters=True)
        if std_mol is None:
            raise RuntimeError(f"Failed to standardize probe {pname} (CID {cid}): {status}")
        desc = compute_descriptors(std_mol, pains_cat)
        std_mol.SetProp("_Name", f"PROBE_{pname}_CID{cid}")
        std_mol.SetProp("PubChem_CID", str(cid))
        std_mol.SetProp("Role", role)
        std_mol.SetProp("Note", note)
        rec = {
            "mol_id": f"PROBE_{pname}_CID{cid}",
            "orig_name": f"{pname} (CID {cid})",
            "source": "PubChem_Official",
            "role": role,
            "note": note,
            **desc,
        }
        records.append(rec)
        mols_out.append(std_mol)
    return records, mols_out


def write_outputs(records: List[dict], csv_path: Path, smi_path: Path) -> None:
    if not records:
        return
    fieldnames = list(records[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(records)
    with open(smi_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(f"{r['canonical_smiles']}\t{r['mol_id']}\n")


def summarize_quantiles(df: pd.DataFrame) -> dict:
    cols = ["MW", "cLogP", "Fsp3", "TPSA", "RotB", "NumRings", "HBD", "HBA", "QED"]
    out = {}
    for c in cols:
        s = df[c]
        out[c] = {
            "median": round(float(s.median()), 3),
            "p25": round(float(s.quantile(0.25)), 3),
            "p75": round(float(s.quantile(0.75)), 3),
            "mean": round(float(s.mean()), 3),
        }
    out["pct_ppi_core_400_650"] = round(float((df["stratum"] == "ppi_core_400_650").mean() * 100.0), 1)
    out["pct_macrocycle"] = round(float(df["is_macrocycle"].mean() * 100.0), 1)
    out["pct_ppi_sweetspot"] = round(float(df["ppi_sweetspot"].mean() * 100.0), 1)
    out["pct_pains"] = round(float(df["pains_flag"].mean() * 100.0), 1)
    return out


def plot_library_profile(
    df_ippi: pd.DataFrame,
    df_edrug: pd.DataFrame,
    df_probes: pd.DataFrame,
    out_png: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.0), dpi=200)

    probe_colors = {
        "PROBE_DLC27_CID1363752": ("#E41A1C", "DLC27 (QC)"),
        "PROBE_D1_CID308963": ("#FF7F00", "D1 (QC)"),
        "PROBE_B9_CID4553981": ("#984EA3", "B9 (dimer ref)"),
        "PROBE_ConcanamycinA_CID6438151": ("#4DAF4A", "CMA (macro ref)"),
        "PROBE_BafilomycinA1_CID6436223": ("#A65628", "BafA1 (macro ref)"),
    }

    # Panel A: MW distribution
    ax = axes[0, 0]
    bins_mw = np.linspace(150, 1000, 35)
    ax.hist(df_ippi["MW"], bins=bins_mw, alpha=0.55, density=True, color="#D95F02", label=f"iPPI-DB (n={len(df_ippi)}, med={df_ippi['MW'].median():.0f})")
    ax.hist(df_edrug["MW"], bins=bins_mw, alpha=0.45, density=True, color="#377EB8", label=f"e-Drug3D (n={len(df_edrug)}, med={df_edrug['MW'].median():.0f})")
    ax.axvspan(400, 650, color="#D95F02", alpha=0.10, label="PPI target zone (400-650 Da)")
    for _, pr in df_probes.iterrows():
        col, lbl = probe_colors[pr["mol_id"]]
        ax.axvline(pr["MW"], color=col, ls="--", lw=1.6, label=f"{lbl}: {pr['MW']:.0f}")
    ax.set_xlabel("Molecular Weight (Da)")
    ax.set_ylabel("Density")
    ax.set_title("A. Molecular Weight Distribution (PPI vs Approved Drugs)")
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(alpha=0.25)

    # Panel B: Fsp3 vs cLogP scatter/density
    ax = axes[0, 1]
    ax.scatter(df_edrug["cLogP"], df_edrug["Fsp3"], s=8, alpha=0.22, color="#377EB8", label="e-Drug3D")
    ax.scatter(df_ippi["cLogP"], df_ippi["Fsp3"], s=8, alpha=0.28, color="#D95F02", label="iPPI-DB")
    for _, pr in df_probes.iterrows():
        col, lbl = probe_colors[pr["mol_id"]]
        ax.scatter([pr["cLogP"]], [pr["Fsp3"]], s=85, color=col, edgecolor="black", lw=1.0, zorder=5, label=lbl)
    ax.axvline(5.5, color="gray", ls=":", lw=1.2)
    ax.axhline(0.30, color="gray", ls=":", lw=1.2)
    ax.set_xlim(-4, 10)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("cLogP (Wildman-Crippen)")
    ax.set_ylabel("Fsp3 (3D Saturation)")
    ax.set_title("B. Chemical Space: Fsp3 vs cLogP")
    ax.legend(fontsize=7.5, loc="upper left", ncol=2)
    ax.grid(alpha=0.25)

    # Panel C: NumRings & RotB distributions (box/violin-like grouped hist)
    ax = axes[1, 0]
    bins_rot = np.arange(0, 23, 1) - 0.5
    ax.hist(np.clip(df_ippi["RotB"], 0, 20), bins=bins_rot, alpha=0.55, density=True, color="#D95F02", label=f"iPPI-DB RotB (med={df_ippi['RotB'].median():.0f}, P90={df_ippi['RotB'].quantile(0.9):.0f})")
    ax.hist(np.clip(df_edrug["RotB"], 0, 20), bins=bins_rot, alpha=0.45, density=True, color="#377EB8", label=f"e-Drug3D RotB (med={df_edrug['RotB'].median():.0f}, P90={df_edrug['RotB'].quantile(0.9):.0f})")
    ax.set_xlabel("Rotatable Bonds (clipped at 20; NO hard cutoff applied in Step 2)")
    ax.set_ylabel("Density")
    ax.set_title("C. Conformational Flexibility (Rotatable Bonds)")
    ax.legend(fontsize=8.2, loc="upper right")
    ax.grid(alpha=0.25)

    # Panel D: Chemical strata stacked comparison
    ax = axes[1, 1]
    strata_order = ["fragment_like", "ro5_druglike", "ppi_core_400_650", "extended_650_1000", "macrocycle"]
    strata_labels = ["Fragment\n(150-300)", "Ro5 Drug\n(300-400)", "PPI Core\n(400-650)", "Extended\n(650-1000)", "Macrocycle\n(ring>=12)"]
    x = np.arange(len(strata_order))
    ippi_pct = [100.0 * (df_ippi["stratum"] == s).mean() for s in strata_order]
    edrug_pct = [100.0 * (df_edrug["stratum"] == s).mean() for s in strata_order]
    w = 0.36
    b1 = ax.bar(x - w / 2, ippi_pct, width=w, color="#D95F02", alpha=0.85, label="iPPI-DB (%)")
    b2 = ax.bar(x + w / 2, edrug_pct, width=w, color="#377EB8", alpha=0.85, label="e-Drug3D (%)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            if h >= 1.0:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(strata_labels, fontsize=8.5)
    ax.set_ylabel("Library Share (%)")
    ax.set_ylim(0, max(max(ippi_pct), max(edrug_pct)) + 10)
    ax.set_title("D. Chemical Space Stratification (Engine-Agnostic)")
    ax.legend(fontsize=8.5, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("EMPIAR-10177 Track B Step 2: Tier-1 Cleaned Library & Probe Physicochemical Profile", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def main() -> None:
    global CLEAN_LIB_DIR, CLEAN_PROBE_DIR
    parser = argparse.ArgumentParser(description="Track B Step 2 library cleaning (guarded)")
    parser.add_argument("--out-dir", default=None, help="Base isolated output directory (derives libraries/clean and probes/clean)")
    parser.add_argument("--clean-lib-dir", default=None, help="Explicit isolated clean library output directory")
    parser.add_argument("--clean-probe-dir", default=None, help="Explicit isolated clean probe output directory")
    parser.add_argument("--repo-root", default=None, help="Repository root override")
    args = parser.parse_args()

    repo_root = get_repo_root(args.repo_root)
    if args.out_dir:
        base_out = Path(args.out_dir)
        lib_dir = Path(args.clean_lib_dir) if args.clean_lib_dir else (base_out / "libraries" / "clean")
        probe_dir = Path(args.clean_probe_dir) if args.clean_probe_dir else (base_out / "probes" / "clean")
    else:
        lib_dir = require_out_path_or_exit(
            args.clean_lib_dir,
            "--out-dir (or both --clean-lib-dir and --clean-probe-dir)",
            "clean_trackb_tier1_library.py",
        )
        probe_dir = require_out_path_or_exit(
            args.clean_probe_dir,
            "--clean-probe-dir",
            "clean_trackb_tier1_library.py",
        )

    enforce_safe_write_targets(
        [
            lib_dir,
            probe_dir,
            lib_dir / "tier1_ippidb_clean.csv",
            lib_dir / "tier1_ippidb_clean.smi",
            lib_dir / "tier1_edrug3d_clean.csv",
            lib_dir / "tier1_edrug3d_clean.smi",
            lib_dir / "tier1_master_clean.csv",
            lib_dir / "tier1_master_clean.smi",
            lib_dir / "tier1_master_no_pains.csv",
            lib_dir / "tier1_master_no_pains.smi",
            lib_dir / "trackb_step2_library_profile.png",
            lib_dir / "library_cleaning_summary.json",
            probe_dir / "probes_verified_clean.csv",
            probe_dir / "probes_verified_clean.smi",
            probe_dir / "probes_verified_clean.sdf",
        ],
        repo_root=repo_root,
    )
    if Chem is None or pd is None or np is None or plt is None:
        sys.exit("ERROR: rdkit, pandas, numpy, matplotlib are required to execute clean_trackb_tier1_library.py")

    CLEAN_LIB_DIR = lib_dir
    CLEAN_PROBE_DIR = probe_dir
    CLEAN_LIB_DIR.mkdir(parents=True, exist_ok=True)
    CLEAN_PROBE_DIR.mkdir(parents=True, exist_ok=True)

    lfc = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)
    uncharger = rdMolStandardize.Uncharger()
    pains_cat = build_pains_catalog()

    # 1. Process iPPI-DB
    ippi_raw = load_ippidb(RAW_LIB_DIR / "ippidb_compounds.csv")
    ippi_recs, ippi_funnel = process_library("iPPI-DB", ippi_raw, "ppi_modulator", lfc, uncharger, pains_cat)
    write_outputs(ippi_recs, CLEAN_LIB_DIR / "tier1_ippidb_clean.csv", CLEAN_LIB_DIR / "tier1_ippidb_clean.smi")

    # 2. Process e-Drug3D
    edrug_raw = load_edrug3d(RAW_LIB_DIR / "e-Drug3D_2197.sdf")
    edrug_recs, edrug_funnel = process_library("e-Drug3D", edrug_raw, "approved_drug_ctrl", lfc, uncharger, pains_cat)
    write_outputs(edrug_recs, CLEAN_LIB_DIR / "tier1_edrug3d_clean.csv", CLEAN_LIB_DIR / "tier1_edrug3d_clean.smi")

    # 3. Process Official PubChem Probes (unfiltered, all 5 kept & tagged)
    probe_recs, probe_mols = process_probes(lfc, uncharger, pains_cat)
    write_outputs(probe_recs, CLEAN_PROBE_DIR / "probes_verified_clean.csv", CLEAN_PROBE_DIR / "probes_verified_clean.smi")
    sdf_w = Chem.SDWriter(str(CLEAN_PROBE_DIR / "probes_verified_clean.sdf"))
    for m in probe_mols:
        sdf_w.write(m)
    sdf_w.close()

    # 4. Build deduplicated Master Tier-1 Library (Probes + iPPI-DB + e-Drug3D)
    master_by_ik: Dict[str, dict] = {}
    cross_dups = 0
    probe_hits_in_libs = []

    # Insert probes first so probe mol_id & role take priority
    for r in probe_recs:
        r_copy = {k: v for k, v in r.items() if k != "note"}
        master_by_ik[r["inchikey"]] = r_copy

    for r in ippi_recs + edrug_recs:
        ik = r["inchikey"]
        if ik in master_by_ik:
            existing = master_by_ik[ik]
            if existing["source"] == "PubChem_Official":
                probe_hits_in_libs.append((existing["mol_id"], r["source"], r["mol_id"]))
                existing["source"] = f"{existing['source']}+{r['source']}"
            elif r["source"] not in existing["source"]:
                existing["source"] = f"{existing['source']}+{r['source']}"
                cross_dups += 1
        else:
            master_by_ik[ik] = dict(r)

    master_recs = list(master_by_ik.values())
    write_outputs(master_recs, CLEAN_LIB_DIR / "tier1_master_clean.csv", CLEAN_LIB_DIR / "tier1_master_clean.smi")

    # Also write a PAINS-free screening subset (keeping all non-PAINS molecules + the 2 core Box 2 QC probes)
    no_pains_recs = [
        r for r in master_recs
        if (not r["pains_flag"]) or (r["role"] == "qc_probe_box2")
    ]
    write_outputs(no_pains_recs, CLEAN_LIB_DIR / "tier1_master_no_pains.csv", CLEAN_LIB_DIR / "tier1_master_no_pains.smi")

    # 5. Summary JSON & 4-panel figure
    df_ippi = pd.DataFrame(ippi_recs)
    df_edrug = pd.DataFrame(edrug_recs)
    df_master = pd.DataFrame(master_recs)
    df_probes = pd.DataFrame(probe_recs)

    plot_library_profile(df_ippi, df_edrug, df_probes, CLEAN_LIB_DIR / "trackb_step2_library_profile.png")

    summary = {
        "cleaning_rules": {
            "standardizer": "RDKit rdMolStandardize (Cleanup -> LargestFragmentChooser(preferOrganic=True) -> Uncharger)",
            "allowed_elements": sorted(ALLOWED_ELEMENTS),
            "mw_range_Da": [MIN_MW, MAX_MW],
            "min_heavy_atoms": MIN_HEAVY,
            "dedup_key": "canonical_InChIKey",
            "pains_policy": "Flagged with RDKit PAINS catalog; both full master and no-PAINS subset exported",
            "rotb_cutoff": "None (strictly decoupled from docking engines)",
            "enamine_ppif3600_note": "Skipped automated download because enamine.net now gates download behind login + CAPTCHA; iPPI-DB (real PPI modulators) + e-Drug3D (approved drugs) fulfill Tier-1 roles cleanly.",
        },
        "funnels": {
            "iPPI-DB": ippi_funnel,
            "e-Drug3D": edrug_funnel,
            "cross_library_overlap_iPPI_eDrug": cross_dups,
            "probes_found_in_libraries": probe_hits_in_libs,
            "master_total_unique": len(master_recs),
            "master_no_pains_unique": len(no_pains_recs),
            "master_strata_counts": dict(Counter(r["stratum"] for r in master_recs)),
        },
        "property_profiles": {
            "iPPI-DB": summarize_quantiles(df_ippi),
            "e-Drug3D": summarize_quantiles(df_edrug),
            "master_all": summarize_quantiles(df_master),
        },
        "probes": probe_recs,
    }

    with open(CLEAN_LIB_DIR / "library_cleaning_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== Tier-1 Library Cleaning Summary ===")
    print(f"iPPI-DB   : raw={ippi_funnel['raw_total']:4d} -> clean={ippi_funnel['clean_unique']:4d} (no-PAINS={ippi_funnel['clean_no_pains']:4d}, PAINS={ippi_funnel['pains_flagged']:3d}) | drops={ippi_funnel['drop_reasons']}")
    print(f"e-Drug3D  : raw={edrug_funnel['raw_total']:4d} -> clean={edrug_funnel['clean_unique']:4d} (no-PAINS={edrug_funnel['clean_no_pains']:4d}, PAINS={edrug_funnel['pains_flagged']:3d}) | drops={edrug_funnel['drop_reasons']}")
    print(f"Cross-dup : {cross_dups} molecules shared between iPPI-DB & e-Drug3D; probes in libs={probe_hits_in_libs}")
    print(f"Master    : {len(master_recs)} unique molecules ({len(no_pains_recs)} PAINS-free + QC probes)")
    print(f"Master strata: {summary['funnels']['master_strata_counts']}")
    print("\n=== Official PubChem Probes ===")
    for p in probe_recs:
        print(
            f"  {p['mol_id']:30s} | role={p['role']:20s} | MW={p['MW']:6.1f} | cLogP={p['cLogP']:5.2f} | "
            f"Fsp3={p['Fsp3']:.3f} | RotB={p['RotB']:2d} | Rings={p['NumRings']} (max={p['MaxRingSize']}) | PAINS={p['pains_flag']} ({p['pains_desc']})"
        )


if __name__ == "__main__":
    main()
