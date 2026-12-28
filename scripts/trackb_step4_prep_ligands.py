#!/usr/bin/env python3
"""
Track B Step 4 - Part 1: Strict Handoff Manifest & Chirality-Verified Ligand Preparation.

Reads the three Step 3 handoff CSVs strictly:
  - 10177/trackb_step3/analysis/step4_handoff_box1_top_candidates.csv (300)
  - 10177/trackb_step3/analysis/step4_handoff_box2_qc_and_top.csv     (105)
  - 10177/trackb_step3/analysis/step4_handoff_clash_borderline.csv    (98)

Also optionally exports an auxiliary 30-molecule MW-matched Box 1 weak-binder
control set (kept separate from the primary handoff manifests) to quantitatively
verify false-positive control under flexible sidechain docking.

For every ligand, enforces strict 3D stereochemical fidelity (all specified
tetrahedral R/S centers and E/Z double bonds matched against canonical SMILES):
  Priority 1: Step 3 RDKit ETKDGv3 conformer 0 (reusing verified flex_pdbqt)
  Priority 2: Official PubChem 3D SDF (for probes) or RDKit ETKDGv3 rescue
              (useRandomCoords=True, useMacrocycleTorsions=True, enforceChirality=True)
  Priority 3: OpenBabel --gen3d + RDKit MMFF/UFF minimization (strictly chiral-verified)
  Priority 4: AvgFlow conformer ONLY if 100% specified chirality matches (enantiomer
              mirror flip allowed, diastereomer flip strictly rejected)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem

    RDLogger.DisableLog("rdApp.*")
except ImportError:
    np = pd = Chem = RDLogger = AllChem = None  # type: ignore[assignment]

sys.path.insert(0, str(Path(__file__).resolve().parent / "repro"))
from paths import enforce_safe_write_targets, get_external_paths, get_repo_root, require_out_path_or_exit

VALID_AD4_TYPES = {
    "C", "A", "N", "NA", "NS", "OA", "OS", "S", "SA", "HD", "H",
    "P", "F", "Cl", "Br", "I", "Si", "B",
}


def get_specified_stereo_counts(smiles: str):
    """Return (total_chiral_centers, specified_chiral_centers, specified_ez_bonds)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 0, 0, 0
    cc = Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False)
    spec_cc = sum(1 for _, tag in cc if tag in ("R", "S"))
    ez = 0
    for b in mol.GetBonds():
        if b.GetStereo() in (
            Chem.BondStereo.STEREOE,
            Chem.BondStereo.STEREOZ,
            Chem.BondStereo.STEREOCIS,
            Chem.BondStereo.STEREOTRANS,
        ):
            ez += 1
    return len(cc), spec_cc, ez


def verify_3d_stereochemistry(mol3d: Chem.Mol, ref_smiles: str):
    """
    Verify that a 3D RDKit Mol matches ALL specified tetrahedral chiral centers
    and E/Z double bonds in ref_smiles (allowing unassigned racemic centers in
    ref_smiles to adopt either R or S in 3D).

    Returns (ok: bool, detail: str, exact_iso_match: bool).
    """
    if mol3d is None or mol3d.GetNumConformers() == 0:
        return False, "no_3d_conformer", False

    # Check finite 3D coordinates (not flat 2D)
    conf = mol3d.GetConformer()
    coords = conf.GetPositions()
    if not np.all(np.isfinite(coords)):
        return False, "non_finite_coords", False
    if np.ptp(coords[:, 2]) < 1e-3 and mol3d.GetNumAtoms() > 4:
        return False, "flat_2d_coords", False

    ref_mol = Chem.MolFromSmiles(ref_smiles)
    if ref_mol is None:
        return False, "invalid_ref_smiles", False

    # Clone and strip explicit Hs AFTER assigning stereochemistry from 3D
    m = Chem.Mol(mol3d)
    try:
        Chem.SanitizeMol(m)
    except Exception as e:
        return False, f"sanitize_fail:{e}", False

    Chem.AssignStereochemistryFrom3D(m, replaceExistingTags=True)
    Chem.AssignStereochemistry(m, cleanIt=True, force=True)
    m_noH = Chem.RemoveHs(m)
    Chem.AssignStereochemistry(m_noH, cleanIt=True, force=True)

    # Check exact heavy-atom graph equality
    if m_noH.GetNumHeavyAtoms() != ref_mol.GetNumHeavyAtoms():
        return False, "heavy_atom_count_mismatch", False

    # Check exact isomeric canonical SMILES first
    ref_can = Chem.MolToSmiles(ref_mol, isomericSmiles=True, canonical=True)
    m_can = Chem.MolToSmiles(m_noH, isomericSmiles=True, canonical=True)
    if ref_can == m_can:
        return True, "exact_isomeric_match", True

    # Check connectivity (non-isomeric SMILES)
    ref_flat = Chem.MolToSmiles(ref_mol, isomericSmiles=False, canonical=True)
    m_flat = Chem.MolToSmiles(m_noH, isomericSmiles=False, canonical=True)
    if ref_flat != m_flat:
        return False, "connectivity_mismatch", False

    # Substructure match with useChirality=True verifies that every specified
    # chiral center and E/Z double bond in ref_mol is respected by m_noH,
    # while unassigned centers in ref_mol can be R or S in m_noH.
    if m_noH.HasSubstructMatch(ref_mol, useChirality=True):
        # Double-check CIP labels directly on the matched atom mapping
        matches = m_noH.GetSubstructMatches(ref_mol, useChirality=True)
        ref_cc = dict(
            Chem.FindMolChiralCenters(ref_mol, includeUnassigned=True, useLegacyImplementation=False)
        )
        m_cc = dict(
            Chem.FindMolChiralCenters(m_noH, includeUnassigned=True, useLegacyImplementation=False)
        )
        for match in matches:
            all_spec_ok = True
            for ref_idx, ref_tag in ref_cc.items():
                if ref_tag in ("R", "S"):
                    m_idx = match[ref_idx]
                    if m_cc.get(m_idx) != ref_tag:
                        all_spec_ok = False
                        break
            if all_spec_ok:
                return True, "specified_stereo_match_unassigned_resolved", False
        return False, "cip_mismatch_after_substruct", False

    return False, "stereo_inversion_or_ez_mismatch", False


def mirror_mol3d(mol3d: Chem.Mol) -> Chem.Mol:
    """Return mirror image (negated x coordinates) of a 3D Mol."""
    m = Chem.Mol(mol3d)
    conf = m.GetConformer()
    for i in range(m.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        conf.SetAtomPosition(i, (-p.x, p.y, p.z))
    return m


def rdkit_rescue_3d(smiles: str, seed: int = 2026) -> Chem.Mol:
    """Aggressive RDKit ETKDGv3 embedding for macrocycles / large extended molecules."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol_h = Chem.AddHs(mol)

    configs = [
        dict(useRandomCoords=True, useMacrocycleTorsions=True, maxIterations=2000, enforceChirality=True),
        dict(useRandomCoords=True, useMacrocycleTorsions=True, maxIterations=5000, enforceChirality=True, useSmallRingTorsions=True),
        dict(useRandomCoords=True, useMacrocycleTorsions=False, maxIterations=5000, enforceChirality=True),
    ]
    for cfg_idx, kw in enumerate(configs):
        params = AllChem.ETKDGv3()
        params.randomSeed = seed + cfg_idx * 17
        params.useRandomCoords = kw["useRandomCoords"]
        params.useMacrocycleTorsions = kw["useMacrocycleTorsions"]
        params.maxIterations = kw["maxIterations"]
        params.enforceChirality = kw["enforceChirality"]
        if "useSmallRingTorsions" in kw:
            params.useSmallRingTorsions = kw["useSmallRingTorsions"]
        params.numThreads = 0

        cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=5, params=params))
        if not cids:
            continue

        best_cid = None
        best_e = float("inf")
        for cid in cids:
            # Minimize with MMFF94s if supported, else UFF
            try:
                if AllChem.MMFFHasAllMoleculeParams(mol_h):
                    props = AllChem.MMFFGetMoleculeProperties(mol_h, mmffVariant="MMFF94s")
                    ff = AllChem.MMFFGetMoleculeForceField(mol_h, props, confId=cid)
                    if ff is not None:
                        ff.Minimize(maxIts=500)
                        e = ff.CalcEnergy()
                    else:
                        e = 0.0
                else:
                    ff = AllChem.UFFGetMoleculeForceField(mol_h, confId=cid)
                    if ff is not None:
                        ff.Minimize(maxIts=500)
                        e = ff.CalcEnergy()
                    else:
                        e = 0.0
            except Exception:
                e = 99999.0

            # Extract single conformer and verify stereochemistry
            single = Chem.Mol(mol_h)
            single.RemoveAllConformers()
            single.AddConformer(mol_h.GetConformer(cid), assignId=True)
            ok, _, _ = verify_3d_stereochemistry(single, smiles)
            if ok and e < best_e:
                best_e = e
                best_cid = cid

        if best_cid is not None:
            out = Chem.Mol(mol_h)
            out.RemoveAllConformers()
            out.AddConformer(mol_h.GetConformer(best_cid), assignId=True)
            return out
    return None


def obabel_rescue_3d(smiles: str, obabel_bin: str) -> Chem.Mol:
    """Fallback 3D generation via OpenBabel --gen3d + RDKit MMFF/UFF minimization."""
    with tempfile.TemporaryDirectory(prefix="ob3d_") as td:
        sdf_p = Path(td) / "gen3d.sdf"
        cmd = [obabel_bin, f"-:{smiles}", "-osdf", "-O", str(sdf_p), "--gen3d", "--best"]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if res.returncode != 0 or not sdf_p.exists() or sdf_p.stat().st_size == 0:
            return None
        suppl = Chem.SDMolSupplier(str(sdf_p), removeHs=False, sanitize=True)
        m = suppl[0] if len(suppl) > 0 else None
        if m is None:
            return None
        try:
            if AllChem.MMFFHasAllMoleculeParams(m):
                props = AllChem.MMFFGetMoleculeProperties(m, mmffVariant="MMFF94s")
                ff = AllChem.MMFFGetMoleculeForceField(m, props)
                if ff is not None:
                    ff.Minimize(maxIts=300)
            else:
                ff = AllChem.UFFGetMoleculeForceField(m)
                if ff is not None:
                    ff.Minimize(maxIts=300)
        except Exception:
            pass
        ok, _, _ = verify_3d_stereochemistry(m, smiles)
        if ok:
            return m
        m_mir = mirror_mol3d(m)
        ok_m, _, _ = verify_3d_stereochemistry(m_mir, smiles)
        if ok_m:
            return m_mir
    return None


def validate_pdbqt(pdbqt_path: Path):
    """Check PDBQT structure, valid AD4 atom types, finite coordinates, torsions."""
    if not pdbqt_path.exists() or pdbqt_path.stat().st_size < 50:
        return False, "missing_or_tiny", 0, 0
    has_root = False
    has_torsdof = False
    n_atoms = 0
    n_heavy = 0
    torsdof = 0
    bad_types = set()
    for line in pdbqt_path.open():
        if line.startswith("ROOT"):
            has_root = True
        elif line.startswith("TORSDOF"):
            has_torsdof = True
            try:
                torsdof = int(line.split()[1])
            except Exception:
                pass
        elif line.startswith(("ATOM  ", "HETATM")):
            n_atoms += 1
            try:
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
                if not (np.isfinite(x) and np.isfinite(y) and np.isfinite(z)):
                    return False, "nan_coord", n_atoms, torsdof
            except Exception:
                return False, "bad_coord_parse", n_atoms, torsdof
            atype = line[77:79].strip()
            if not atype:
                atype = line.split()[-1]
            if atype not in VALID_AD4_TYPES:
                bad_types.add(atype)
            if atype not in ("H", "HD"):
                n_heavy += 1
    if not (has_root and has_torsdof and n_heavy > 0):
        return False, "missing_tags", n_heavy, torsdof
    if bad_types:
        return False, f"bad_ad4_types:{sorted(bad_types)}", n_heavy, torsdof
    return True, "ok", n_heavy, torsdof


def mol3d_to_pdbqt(mol3d: Chem.Mol, out_pdbqt: Path, mol_id: str, obabel_bin: str):
    """Convert RDKit 3D Mol to flexible PDBQT using OpenBabel Gasteiger charges."""
    mol3d.SetProp("_Name", mol_id)
    with tempfile.TemporaryDirectory(prefix="to_pdbqt_") as td:
        sdf_p = Path(td) / f"{mol_id}.sdf"
        w = Chem.SDWriter(str(sdf_p))
        w.write(mol3d)
        w.close()
        cmd = [
            obabel_bin,
            "-isdf", str(sdf_p),
            "-opdbqt", "-O", str(out_pdbqt),
            "--partialcharge", "gasteiger",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            return False, f"obabel_rc_{res.returncode}"
    ok, msg, _, _ = validate_pdbqt(out_pdbqt)
    return ok, msg


def load_sdf_index(sdf_path: Path, target_ids: set, max_per_mol: int = 5):
    """Load conformers for target_ids from a multi-conformer SDF."""
    out = {}
    if not sdf_path.exists():
        return out
    suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=True)
    for mol in suppl:
        if mol is None:
            continue
        mid = mol.GetProp("mol_id") if mol.HasProp("mol_id") else mol.GetProp("_Name").split("__conf")[0]
        if mid not in target_ids:
            continue
        lst = out.setdefault(mid, [])
        if len(lst) < max_per_mol:
            lst.append(mol)
    return out


def select_aux_neg_controls(
    merged_rdkit_b1_csv: Path,
    handoff_b1_ids: set,
    n_ctrl: int = 30,
) -> pd.DataFrame:
    """
    Select 30 non-PAINS, MW-matched (380-650 Da) weak-scoring Box 1 molecules
    from Step 3 RDKit Flex results as an auxiliary false-positive control panel.
    Excludes all handoff molecules and macrocycles; targets molecules whose best
    10-frame rigid Box 1 score is poor (around -5.0 to -6.8 kcal/mol, no clashes).
    """
    df = pd.read_csv(merged_rdkit_b1_csv)
    cand = df[
        (~df["mol_id"].isin(handoff_b1_ids))
        & (~df["pains_flag"].astype(bool))
        & (~df["is_macrocycle"].astype(bool))
        & (df["MW"] >= 380.0)
        & (df["MW"] <= 620.0)
        & (df["best_score"] >= -7.0)
        & (df["best_score"] <= -4.5)
        & (df["frame_03"] < 0.0)
        & (df["frame_04"] < 0.0)
        & (df["frame_05"] < 0.0)
    ].copy()
    # Sort descending by best_score (weakest non-clashing binders first)
    cand = cand.sort_values("best_score", ascending=False).head(n_ctrl).copy()
    cand["box"] = "box1"
    cand["handoff_reason"] = "box1_aux_neg_ctrl"
    return cand


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--step3-dir", default="10177/trackb_step3")
    parser.add_argument("--prep-dir", default="10177/trackb_prep")
    parser.add_argument("--out-dir", default=None, help="Required isolated output directory (protected default disabled)")
    parser.add_argument("--repo-root", default=None, help="Repository root override")
    parser.add_argument(
        "--obabel",
        default=None,
    )
    parser.add_argument("--n-aux-neg", type=int, default=30)
    args = parser.parse_args()

    repo_root = get_repo_root(args.repo_root)
    ext_paths = get_external_paths(repo_root)
    if not args.obabel:
        args.obabel = str(ext_paths["obabel_bin"])

    out_dir = require_out_path_or_exit(args.out_dir, "--out-dir", "trackb_step4_prep_ligands.py")
    pdbqt_dir = out_dir / "pdbqt"
    sdf_dir = out_dir / "verified_sdf"

    pre_targets = [
        out_dir,
        pdbqt_dir,
        sdf_dir,
        out_dir / "manifest_box1_primary.csv",
        out_dir / "manifest_box2_primary.csv",
        out_dir / "manifest_box1_aux_neg_ctrl.csv",
        out_dir / "ligand_chirality_audit.csv",
        out_dir / "ligand_prep_summary.json",
    ]
    # S3-08: also guard any pre-existing entries/symlinks inside out_dir, pdbqt_dir, and verified_sdf before writing
    for sub in (out_dir, pdbqt_dir, sdf_dir):
        if sub.is_dir():
            for entry in sub.iterdir():
                pre_targets.append(entry)
    enforce_safe_write_targets(pre_targets, repo_root=repo_root)

    if pd is None or Chem is None or np is None:
        sys.exit("ERROR: pandas, numpy, and rdkit are required to execute trackb_step4_prep_ligands.py")

    step3_dir = Path(args.step3_dir)
    analysis_dir = step3_dir / "analysis"
    pdbqt_dir.mkdir(parents=True, exist_ok=True)
    sdf_dir.mkdir(parents=True, exist_ok=True)

    b1 = pd.read_csv(analysis_dir / "step4_handoff_box1_top_candidates.csv")
    b2 = pd.read_csv(analysis_dir / "step4_handoff_box2_qc_and_top.csv")
    cl = pd.read_csv(analysis_dir / "step4_handoff_clash_borderline.csv")

    print(f"Loaded handoff CSVs: box1={len(b1)}, box2={len(b2)}, clash_borderline={len(cl)}")

    # Build primary handoff molecule tables per box
    cl_b1 = cl[cl["box"] == "box1"].copy()
    cl_b2 = cl[cl["box"] == "box2"].copy()

    # Combine tags per mol_id per box
    def build_box_manifest(dfs, box_name):
        comb = pd.concat(dfs, ignore_index=True)
        reasons = comb.groupby("mol_id")["handoff_reason"].apply(lambda s: ";".join(dict.fromkeys(s)))
        uniq = comb.drop_duplicates("mol_id").copy().set_index("mol_id")
        uniq["handoff_reasons"] = reasons
        uniq = uniq.reset_index()
        uniq["box"] = box_name
        return uniq

    b1_manifest = build_box_manifest([b1, cl_b1], "box1")
    b2_manifest = build_box_manifest([b2, cl_b2], "box2")

    # Select auxiliary MW-matched Box 1 weak-binder control panel
    aux_neg = select_aux_neg_controls(
        analysis_dir / "merged_rdkit_flex_box1.csv",
        set(b1_manifest["mol_id"]) | set(b2_manifest["mol_id"]),
        n_ctrl=args.n_aux_neg,
    )
    aux_neg["handoff_reasons"] = "box1_aux_neg_ctrl"
    print(
        f"Unique primary mols: Box1={len(b1_manifest)}, Box2={len(b2_manifest)}, "
        f"Union={len(set(b1_manifest['mol_id']) | set(b2_manifest['mol_id']))}; "
        f"Aux Box1 neg controls={len(aux_neg)}"
    )

    # Save manifests
    b1_manifest.to_csv(out_dir / "manifest_box1_primary.csv", index=False)
    b2_manifest.to_csv(out_dir / "manifest_box2_primary.csv", index=False)
    aux_neg.to_csv(out_dir / "manifest_box1_aux_neg_ctrl.csv", index=False)

    # Union of all molecules to prepare
    all_df = pd.concat([b1_manifest, b2_manifest, aux_neg], ignore_index=True).drop_duplicates("mol_id")
    target_ids = set(all_df["mol_id"])

    print(f"Indexing RDKit & AvgFlow Step 3 SDFs for {len(target_ids)} unique molecules...")
    rdkit_sdfs = load_sdf_index(step3_dir / "confgen_rdkit" / "rdkit_etkdgv3_confs.sdf", target_ids, max_per_mol=5)
    avgflow_sdfs = load_sdf_index(step3_dir / "confgen_avgflow" / "avgflow_confs.sdf", target_ids, max_per_mol=5)

    # Also check PubChem official probes SDF
    probe_sdfs = {}
    probe_clean_sdf = Path(args.prep_dir) / "probes" / "clean" / "probes_verified_clean.sdf"
    if probe_clean_sdf.exists():
        for mol in Chem.SDMolSupplier(str(probe_clean_sdf), removeHs=False, sanitize=True):
            if mol is not None and mol.HasProp("mol_id"):
                probe_sdfs[mol.GetProp("mol_id")] = mol

    # Also check raw PubChem probe 3D SDFs if present
    raw_probe_dir = Path(args.prep_dir) / "probes" / "raw"
    raw_probe_map = {}
    if raw_probe_dir.exists():
        for p in raw_probe_dir.glob("*.sdf"):
            suppl = Chem.SDMolSupplier(str(p), removeHs=False, sanitize=True)
            if len(suppl) > 0 and suppl[0] is not None:
                raw_probe_map[p.stem] = suppl[0]

    rdkit_pdbqt_dir = step3_dir / "ligands_rdkit" / "flex_pdbqt"
    audit_rows = []
    source_counts = Counter()

    for _, row in all_df.iterrows():
        mid = row["mol_id"]
        smi = row["canonical_smiles"]
        n_cc, n_spec_cc, n_ez = get_specified_stereo_counts(smi)
        is_primary = mid in (set(b1_manifest["mol_id"]) | set(b2_manifest["mol_id"]))

        chosen_mol = None
        chosen_source = None
        stereo_detail = None
        exact_iso = False
        reused_pdbqt = False
        out_pdbqt = pdbqt_dir / f"{mid}.pdbqt"

        # Audit AvgFlow conf0 stereochemistry for reporting comparison
        af_c0_ok = False
        af_c0_detail = "missing"
        if mid in avgflow_sdfs and len(avgflow_sdfs[mid]) > 0:
            af_c0_ok, af_c0_detail, _ = verify_3d_stereochemistry(avgflow_sdfs[mid][0], smi)

        # Priority 1: Step 3 RDKit ETKDGv3 conformers
        if mid in rdkit_sdfs:
            for cidx, cmol in enumerate(rdkit_sdfs[mid]):
                ok, det, ex = verify_3d_stereochemistry(cmol, smi)
                if ok:
                    chosen_mol = cmol
                    chosen_source = f"rdkit_step3_conf{cidx}"
                    stereo_detail = det
                    exact_iso = ex
                    # If conf0 matches and Step 3 RDKit PDBQT is valid, copy directly
                    src_p = rdkit_pdbqt_dir / f"{mid}.pdbqt"
                    if cidx == 0 and src_p.exists():
                        p_ok, _, _, _ = validate_pdbqt(src_p)
                        if p_ok:
                            shutil.copy2(src_p, out_pdbqt)
                            reused_pdbqt = True
                    break

        # Priority 2A: Official PubChem 3D probe SDF
        if chosen_mol is None and mid in probe_sdfs:
            ok, det, ex = verify_3d_stereochemistry(probe_sdfs[mid], smi)
            if ok:
                chosen_mol = probe_sdfs[mid]
                chosen_source = "pubchem_clean_sdf"
                stereo_detail = det
                exact_iso = ex

        # Priority 2B: RDKit ETKDGv3 aggressive rescue (macrocycles / extended)
        if chosen_mol is None:
            rescued = rdkit_rescue_3d(smi)
            if rescued is not None:
                ok, det, ex = verify_3d_stereochemistry(rescued, smi)
                if ok:
                    chosen_mol = rescued
                    chosen_source = "rdkit_etkdgv3_rescue"
                    stereo_detail = det
                    exact_iso = ex

        # Priority 3: OpenBabel --gen3d + RDKit minimization (strictly stereo-verified)
        if chosen_mol is None:
            ob_mol = obabel_rescue_3d(smi, args.obabel)
            if ob_mol is not None:
                ok, det, ex = verify_3d_stereochemistry(ob_mol, smi)
                if ok:
                    chosen_mol = ob_mol
                    chosen_source = "obabel_gen3d_verified"
                    stereo_detail = det
                    exact_iso = ex

        # Priority 4: AvgFlow conformer ONLY if 100% specified chirality matches (or mirror enantiomer)
        if chosen_mol is None and mid in avgflow_sdfs:
            for cidx, cmol in enumerate(avgflow_sdfs[mid]):
                ok, det, ex = verify_3d_stereochemistry(cmol, smi)
                if ok:
                    chosen_mol = cmol
                    chosen_source = f"avgflow_verified_conf{cidx}"
                    stereo_detail = det
                    exact_iso = ex
                    break
                mir = mirror_mol3d(cmol)
                ok_m, det_m, ex_m = verify_3d_stereochemistry(mir, smi)
                if ok_m:
                    chosen_mol = mir
                    chosen_source = f"avgflow_enantiomer_mirror_conf{cidx}"
                    stereo_detail = det_m
                    exact_iso = ex_m
                    break

        pdbqt_ok = False
        pdbqt_msg = "no_mol"
        n_heavy_pdbqt = 0
        torsdof = 0

        if chosen_mol is not None:
            # Save verified 3D SDF (S3-08: guard actual SDF & PDBQT target paths before writing)
            verified_sdf_path = sdf_dir / f"{mid}.sdf"
            enforce_safe_write_targets([verified_sdf_path, out_pdbqt], repo_root=repo_root)
            w = Chem.SDWriter(str(verified_sdf_path))
            chosen_mol.SetProp("_Name", mid)
            chosen_mol.SetProp("stereo_source", chosen_source)
            w.write(chosen_mol)
            w.close()

            if not reused_pdbqt:
                mol3d_to_pdbqt(chosen_mol, out_pdbqt, mid, args.obabel)
            pdbqt_ok, pdbqt_msg, n_heavy_pdbqt, torsdof = validate_pdbqt(out_pdbqt)
        else:
            chosen_source = "FAILED_CHIRAL_RESCUE"
            stereo_detail = "all_generators_failed_stereo_check"

        source_counts[chosen_source] += 1
        audit_rows.append(
            {
                "mol_id": mid,
                "is_primary_handoff": is_primary,
                "in_box1": mid in set(b1_manifest["mol_id"]),
                "in_box2": mid in set(b2_manifest["mol_id"]),
                "is_aux_neg_ctrl": mid in set(aux_neg["mol_id"]),
                "stratum": row["stratum"],
                "is_macrocycle": bool(row["is_macrocycle"]),
                "MW": row["MW"],
                "HeavyAtoms": int(row["HeavyAtoms"]),
                "total_chiral_centers": n_cc,
                "specified_chiral_centers": n_spec_cc,
                "specified_ez_bonds": n_ez,
                "avgflow_conf0_stereo_ok": af_c0_ok,
                "avgflow_conf0_stereo_detail": af_c0_detail,
                "chosen_source": chosen_source,
                "stereo_verified": chosen_mol is not None,
                "stereo_detail": stereo_detail,
                "exact_isomeric_match": exact_iso,
                "pdbqt_ok": pdbqt_ok,
                "pdbqt_msg": pdbqt_msg,
                "pdbqt_heavy_atoms": n_heavy_pdbqt,
                "pdbqt_torsdof": torsdof,
                "pdbqt_path": str(out_pdbqt) if pdbqt_ok else "",
            }
        )

    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(out_dir / "ligand_chirality_audit.csv", index=False)

    prim = audit_df[audit_df["is_primary_handoff"]]
    aux = audit_df[audit_df["is_aux_neg_ctrl"]]

    summary = {
        "primary_handoff_unique_mols": int(len(prim)),
        "primary_box1_unique_mols": int(prim["in_box1"].sum()),
        "primary_box2_unique_mols": int(prim["in_box2"].sum()),
        "aux_box1_neg_ctrl_mols": int(len(aux)),
        "primary_stereo_verified_count": int(prim["stereo_verified"].sum()),
        "primary_stereo_verified_pct": round(100.0 * prim["stereo_verified"].mean(), 2),
        "primary_pdbqt_ok_count": int(prim["pdbqt_ok"].sum()),
        "primary_avgflow_conf0_stereo_ok_count": int(prim["avgflow_conf0_stereo_ok"].sum()),
        "primary_avgflow_conf0_stereo_fail_count": int((~prim["avgflow_conf0_stereo_ok"]).sum()),
        "primary_avgflow_conf0_stereo_ok_pct": round(100.0 * prim["avgflow_conf0_stereo_ok"].mean(), 2),
        "source_breakdown_all": dict(source_counts),
        "source_breakdown_primary": prim["chosen_source"].value_counts().to_dict(),
        "failed_primary_mols": prim[~prim["pdbqt_ok"]][["mol_id", "stratum", "chosen_source", "stereo_detail", "pdbqt_msg"]].to_dict(orient="records"),
        "aux_pdbqt_ok_count": int(aux["pdbqt_ok"].sum()),
    }
    with (out_dir / "ligand_prep_summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Step 4 Ligand Chirality & PDBQT Audit Summary ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
