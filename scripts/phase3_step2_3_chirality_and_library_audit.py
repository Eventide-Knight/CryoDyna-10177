#!/usr/bin/env python3
"""Phase 3 Step 2.3.2 (Part A):
  - A3: Exact reproduction of legacy Step 3 Box 1 overlap (18/100, 48/200), chirality-filtered
        re-backflow (removed IDs, rank swaps, comparable N, full-10-frame finite sensitivity),
        strict paired AvgFlow vs RDKit comparison (common success, full-frame finite, stereo-OK),
        full 4,428-molecule conf0 3D R/S & E/Z re-assignment (exact_match /
        unspecified_or_indeterminate / confirmed_inversion), Step 4 386+13 source reconciliation,
        and 300/399 handoff impact (including count of newly promoted unscored replacements).
  - A4 (Library): Full 4,428-molecule mutually exclusive source provenance (iPPI-DB 2,385 /
        e-Drug3D 2,027 / dual 11 / PubChem probes 5) traced back to raw CSV/SDF with original IDs,
        salt forms, pre/post-standardization full InChIKeys, merge records, PCB root-cause check,
        and separate chemical alerts (PAINS, Brenk, reactive, polyhalogenated/PCB, aggregation=not_tested).
  - A6: Primary literature evidence ledger for DLC27 and D1 (marking unverified details explicitly).

Run with:
  python scripts/phase3_step2_3_chirality_and_library_audit.py --run-self-tests
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import FilterCatalog, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from scipy.stats import spearmanr, wilcoxon

RDLogger.DisableLog("rdApp.*")

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "10177/phase3/step2_3/step2_3_2_audits"

MASTER_CSV = REPO_ROOT / "10177/trackb_prep/libraries/clean/tier1_master_clean.csv"
RAW_IPPI_CSV = REPO_ROOT / "10177/trackb_prep/libraries/raw/ippidb_compounds.csv"
RAW_EDRUG_SDF = REPO_ROOT / "10177/trackb_prep/libraries/raw/e-Drug3D_2197.sdf"
RAW_PROBE_DIR = REPO_ROOT / "10177/trackb_prep/probes/raw"

AVG_SDF = REPO_ROOT / "10177/trackb_step3/confgen_avgflow/avgflow_confs.sdf"
RDK_SDF = REPO_ROOT / "10177/trackb_step3/confgen_rdkit/rdkit_etkdgv3_confs.sdf"
AVG_FLEX_IDX = REPO_ROOT / "10177/trackb_step3/ligands_avgflow/flex_index.txt"
RDK_FLEX_IDX = REPO_ROOT / "10177/trackb_step3/ligands_rdkit/flex_index.txt"

MERGED_AVG_B1 = REPO_ROOT / "10177/trackb_step3/analysis/merged_avgflow_flex_box1.csv"
MERGED_AVG_B2 = REPO_ROOT / "10177/trackb_step3/analysis/merged_avgflow_flex_box2.csv"
MERGED_RDK_B1 = REPO_ROOT / "10177/trackb_step3/analysis/merged_rdkit_flex_box1.csv"
MERGED_RDK_B2 = REPO_ROOT / "10177/trackb_step3/analysis/merged_rdkit_flex_box2.csv"

STEP4_CHIRAL_CSV = REPO_ROOT / "10177/trackb_step4/ligands/ligand_chirality_audit.csv"
STEP4_HANDOFF_B1 = REPO_ROOT / "10177/trackb_step3/analysis/step4_handoff_box1_top_candidates.csv"
STEP4_HANDOFF_B2 = REPO_ROOT / "10177/trackb_step3/analysis/step4_handoff_box2_qc_and_top.csv"
STEP4_HANDOFF_CB = REPO_ROOT / "10177/trackb_step3/analysis/step4_handoff_clash_borderline.csv"

FRAMES_10 = [f"frame_{i:02d}" for i in range(1, 11)]
PROBE_SPECS = [
    ("DLC27", 1363752, "qc_probe_box2"),
    ("D1", 308963, "qc_probe_box2"),
    ("B9", 4553981, "ref_dimer_only"),
    ("ConcanamycinA", 6438151, "ref_macrocycle_only"),
    ("BafilomycinA1", 6436223, "ref_macrocycle_only"),
]

# Curated reactive electrophile SMARTS (separate from PAINS/Brenk)
REACTIVE_SMARTS = {
    "aldehyde": "[CX3H1](=O)[#6]",
    "michael_acceptor": "[CX3]=[CX3][CX3](=O)[#6,#7,#8]",
    "epoxide_aziridine": "[OX2r3,NX3r3]1[#6r3][#6r3]1",
    "acyl_halide": "[CX3](=O)[F,Cl,Br,I]",
    "sulfonyl_halide": "[SX4](=O)(=O)[F,Cl,Br,I]",
    "isocyanate_isothiocyanate": "[NX2]=[CX2]=[OX1,SX1]",
    "alkyl_halide_primary": "[CX4H2][Cl,Br,I]",
    "azo_diazo": "[#6]N=N[#6]",
}
# Polyhalogenated aromatic / PCB SMARTS
PCB_CORE_SMARTS = Chem.MolFromSmarts("c1ccccc1-c2ccccc2")
HALOGEN_ATOMS = {9, 17, 35, 53}


def count_specified_stereo(mol: Chem.Mol) -> Tuple[int, int, int]:
    """Return (total_chiral_centers, specified_chiral_centers, specified_ez_bonds)."""
    cc = Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False)
    spec_cc = sum(1 for _, tag in cc if tag in ("R", "S"))
    ez = 0
    for b in mol.GetBonds():
        if b.GetBondType() == Chem.BondType.DOUBLE and b.GetStereo() in (
            Chem.BondStereo.STEREOE,
            Chem.BondStereo.STEREOZ,
            Chem.BondStereo.STEREOCIS,
            Chem.BondStereo.STEREOTRANS,
        ):
            ez += 1
    return len(cc), spec_cc, ez


def classify_3d_stereo_tri_state(mol3d: Optional[Chem.Mol], ref_smiles: str) -> Tuple[str, str]:
    """Strictly classify 3D conformer stereochemistry into:
       - exact_match (sub-details: no_specified_stereo | exact_isomeric_match | specified_stereo_match_unassigned_resolved)
       - unspecified_or_indeterminate (missing/flat/sanitize_fail/cip_indeterminate)
       - confirmed_inversion (specified R/S or E/Z disagreed with 3D geometry)
    """
    if mol3d is None or mol3d.GetNumConformers() == 0:
        return "unspecified_or_indeterminate", "missing_or_no_3d_conformer"

    coords = mol3d.GetConformer().GetPositions()
    if not np.all(np.isfinite(coords)):
        return "unspecified_or_indeterminate", "non_finite_coords"
    if np.ptp(coords[:, 2]) < 1e-3 and mol3d.GetNumAtoms() > 4:
        return "unspecified_or_indeterminate", "flat_2d_coords"

    ref_mol = Chem.MolFromSmiles(ref_smiles)
    if ref_mol is None:
        return "unspecified_or_indeterminate", "invalid_ref_smiles"
    _, spec_cc, spec_ez = count_specified_stereo(ref_mol)

    m = Chem.Mol(mol3d)
    try:
        Chem.SanitizeMol(m)
    except Exception as e:
        return "unspecified_or_indeterminate", f"sanitize_fail:{type(e).__name__}"

    try:
        Chem.AssignStereochemistryFrom3D(m, replaceExistingTags=True)
        Chem.AssignStereochemistry(m, cleanIt=True, force=True)
        m_noH = Chem.RemoveHs(m)
        Chem.AssignStereochemistry(m_noH, cleanIt=True, force=True)
    except Exception as e:
        return "unspecified_or_indeterminate", f"assign_stereo_fail:{type(e).__name__}"

    if m_noH.GetNumHeavyAtoms() != ref_mol.GetNumHeavyAtoms():
        return "unspecified_or_indeterminate", "heavy_atom_count_mismatch"

    ref_flat = Chem.MolToSmiles(ref_mol, isomericSmiles=False, canonical=True)
    m_flat = Chem.MolToSmiles(m_noH, isomericSmiles=False, canonical=True)
    if ref_flat != m_flat:
        return "unspecified_or_indeterminate", "connectivity_mismatch"

    if spec_cc == 0 and spec_ez == 0:
        return "exact_match", "no_specified_stereo_centers"

    ref_can = Chem.MolToSmiles(ref_mol, isomericSmiles=True, canonical=True)
    m_can = Chem.MolToSmiles(m_noH, isomericSmiles=True, canonical=True)
    if ref_can == m_can:
        return "exact_match", "exact_isomeric_match"

    if m_noH.HasSubstructMatch(ref_mol, useChirality=True):
        matches = m_noH.GetSubstructMatches(ref_mol, useChirality=True)
        ref_cc = dict(Chem.FindMolChiralCenters(ref_mol, includeUnassigned=True, useLegacyImplementation=False))
        m_cc = dict(Chem.FindMolChiralCenters(m_noH, includeUnassigned=True, useLegacyImplementation=False))
        for match in matches:
            ok = True
            for r_idx, r_tag in ref_cc.items():
                if r_tag in ("R", "S") and m_cc.get(match[r_idx]) != r_tag:
                    ok = False
                    break
            if ok:
                return "exact_match", "specified_stereo_match_unassigned_resolved"
        return "confirmed_inversion", "cip_mismatch_after_substruct"

    # Distinguish indeterminate CIP (e.g., '?' on a specified center) from confirmed inversion
    m_cc_all = dict(Chem.FindMolChiralCenters(m_noH, includeUnassigned=True, useLegacyImplementation=False))
    matches_flat = m_noH.GetSubstructMatches(ref_mol, useChirality=False)
    ref_cc = dict(Chem.FindMolChiralCenters(ref_mol, includeUnassigned=True, useLegacyImplementation=False))
    if matches_flat and spec_cc > 0:
        any_indet = False
        any_flip = False
        for match in matches_flat:
            flip_here = False
            indet_here = False
            for r_idx, r_tag in ref_cc.items():
                if r_tag in ("R", "S"):
                    m_tag = m_cc_all.get(match[r_idx])
                    if m_tag in ("R", "S") and m_tag != r_tag:
                        flip_here = True
                    elif m_tag not in ("R", "S"):
                        indet_here = True
            if flip_here:
                any_flip = True
            if indet_here:
                any_indet = True
        if any_flip:
            return "confirmed_inversion", "rs_center_inverted"
        if any_indet and spec_ez == 0:
            return "unspecified_or_indeterminate", "3d_center_cip_indeterminate"

    return "confirmed_inversion", "ez_or_stereo_mismatch"


def load_conf0_map(sdf_path: Path) -> Dict[str, Chem.Mol]:
    """Load conf_idx==0 (or first occurrence per mol_id) from multi-conformer SDF."""
    suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=False)
    out: Dict[str, Chem.Mol] = {}
    for m in suppl:
        if m is None:
            continue
        mid = m.GetProp("mol_id").strip() if m.HasProp("mol_id") else m.GetProp("_Name").strip()
        cidx = int(m.GetProp("conf_idx")) if m.HasProp("conf_idx") else 0
        if mid not in out or cidx == 0:
            if cidx == 0 or mid not in out:
                out[mid] = m
    return out


def load_flex_index_stems(idx_path: Path) -> Set[str]:
    stems = set()
    if idx_path.exists():
        for line in idx_path.read_text().splitlines():
            s = line.strip()
            if s:
                stems.add(Path(s).stem)
    return stems


def trace_full_library_provenance(master_df: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    """Trace every one of 4,428 molecules back to raw iPPI-DB CSV, e-Drug3D SDF, and Probe SDFs."""
    lfc = rdMolStandardize.LargestFragmentChooser()
    uncharger = rdMolStandardize.Uncharger()

    pains_params = FilterCatalog.FilterCatalogParams()
    pains_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    pains_cat = FilterCatalog.FilterCatalog(pains_params)

    brenk_params = FilterCatalog.FilterCatalogParams()
    brenk_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    brenk_cat = FilterCatalog.FilterCatalog(brenk_params)

    reactive_pats = {k: Chem.MolFromSmarts(v) for k, v in REACTIVE_SMARTS.items()}

    # Build lookup from post-standardization InChIKey -> raw provenance records per source
    raw_by_ik: Dict[str, List[dict]] = defaultdict(list)

    def inspect_raw_record(raw_src: str, raw_id: str, raw_name: str, mol_raw: Optional[Chem.Mol], extra: str = ""):
        if mol_raw is None:
            return
        try:
            m_copy = Chem.Mol(mol_raw)
            Chem.SanitizeMol(m_copy)
        except Exception:
            return
        pre_smi = Chem.MolToSmiles(m_copy, canonical=True, isomericSmiles=True)
        pre_ik = Chem.MolToInchiKey(m_copy)
        frags = Chem.GetMolFrags(m_copy, asMols=True, sanitizeFrags=False)
        n_frags = len(frags)
        salt_frags = []
        try:
            m_clean = rdMolStandardize.Cleanup(m_copy)
            m_largest = lfc.choose(m_clean)
            if n_frags > 1:
                largest_smi = Chem.MolToSmiles(m_largest, canonical=True, isomericSmiles=False)
                for fr in frags:
                    fsmi = Chem.MolToSmiles(fr, canonical=True, isomericSmiles=False)
                    if fsmi != largest_smi:
                        salt_frags.append(fsmi)
            m_std = uncharger.uncharge(m_largest)
            Chem.SanitizeMol(m_std)
            post_ik = Chem.MolToInchiKey(m_std)
        except Exception:
            return
        raw_by_ik[post_ik].append({
            "raw_source": raw_src,
            "raw_id": raw_id,
            "raw_name": raw_name,
            "pre_std_inchikey": pre_ik,
            "post_std_inchikey": post_ik,
            "n_raw_frags": n_frags,
            "salt_fragments": ";".join(salt_frags) if salt_frags else "none",
            "raw_smiles": pre_smi,
            "extra": extra,
        })

    # 1. Raw iPPI-DB
    with open(RAW_IPPI_CSV, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rid = f"IPPIDB_{row['id'].strip()}"
            smi = (row.get("canonical_smile") or "").strip()
            m = Chem.MolFromSmiles(smi) if smi else None
            inspect_raw_record("iPPI-DB", rid, (row.get("common_name") or "").strip(), m, f"pubs={row.get('pubs','')}")

    # 2. Raw e-Drug3D
    suppl = Chem.SDMolSupplier(str(RAW_EDRUG_SDF), sanitize=False, removeHs=True)
    for idx, m in enumerate(suppl, start=1):
        if m is None:
            continue
        rid = f"EDRUG3D_{idx:04d}"
        name = m.GetProp("_Name").strip() if m.HasProp("_Name") else ""
        inspect_raw_record("e-Drug3D", rid, name, m)

    # 3. Raw Probes
    for pname, cid, role in PROBE_SPECS:
        sdf_p = RAW_PROBE_DIR / f"{pname}_CID{cid}.sdf"
        sp = Chem.SDMolSupplier(str(sdf_p), sanitize=False, removeHs=True)
        if len(sp) > 0 and sp[0] is not None:
            inspect_raw_record("PubChem_Official", f"PROBE_{pname}_CID{cid}", f"{pname} (CID {cid})", sp[0])

    # Assemble 4,428 rows
    rows = []
    source_counter = Counter()
    pcb_examples = []
    for _, r in master_df.iterrows():
        mid = str(r["mol_id"])
        ik = str(r["inchikey"])
        smi = str(r["canonical_smiles"])
        hits = raw_by_ik.get(ik, [])
        src_set = sorted({h["raw_source"] for h in hits})
        if "PubChem_Official" in src_set or mid.startswith("PROBE_"):
            excl_src = "PubChem_Official_probe"
        elif "iPPI-DB" in src_set and "e-Drug3D" in src_set:
            excl_src = "dual_iPPIDB_and_eDrug3D"
        elif "iPPI-DB" in src_set:
            excl_src = "iPPI-DB_only"
        elif "e-Drug3D" in src_set:
            excl_src = "e-Drug3D_only"
        else:
            excl_src = f"unmatched_raw({r['source']})"
        source_counter[excl_src] += 1

        ippi_ids = sorted({h["raw_id"] for h in hits if h["raw_source"] == "iPPI-DB"})
        edrug_ids = sorted({h["raw_id"] for h in hits if h["raw_source"] == "e-Drug3D"})
        probe_ids = sorted({h["raw_id"] for h in hits if h["raw_source"] == "PubChem_Official"})
        pre_iks = sorted({h["pre_std_inchikey"] for h in hits})
        salts = sorted({h["salt_fragments"] for h in hits if h["salt_fragments"] != "none"})
        primary_hit = next((h for h in hits if h["raw_id"] == mid), hits[0] if hits else None)

        mol = Chem.MolFromSmiles(smi)
        pains_matches = [m.GetDescription() for m in pains_cat.GetMatches(mol)] if mol else []
        brenk_matches = [m.GetDescription() for m in brenk_cat.GetMatches(mol)] if mol else []
        react_hits = [k for k, pat in reactive_pats.items() if mol and pat and mol.HasSubstructMatch(pat)]

        # Polyhalogenated aromatic & PCB check
        n_arom_hal = 0
        has_pcb_core = False
        if mol is not None:
            for a in mol.GetAtoms():
                if a.GetAtomicNum() in HALOGEN_ATOMS:
                    if any(nb.GetIsAromatic() for nb in a.GetNeighbors()):
                        n_arom_hal += 1
            has_pcb_core = mol.HasSubstructMatch(PCB_CORE_SMARTS) and n_arom_hal >= 2
        is_polyhal_arom = (n_arom_hal >= 3) or has_pcb_core
        tpsa = float(r["TPSA"])
        is_pcb_like = has_pcb_core and (tpsa <= 10.0) and (n_arom_hal >= 3)

        if is_pcb_like:
            pcb_examples.append({
                "mol_id": mid,
                "excl_source": excl_src,
                "raw_ippi_ids": ippi_ids,
                "raw_edrug_ids": edrug_ids,
                "canonical_smiles": smi,
                "raw_smiles_exact_match": (primary_hit["raw_smiles"] if primary_hit else ""),
                "n_arom_halogens": n_arom_hal,
                "TPSA": tpsa,
                "root_cause": "present_in_raw_source_file_not_cleaning_bug" if primary_hit else "unmatched",
            })

        rows.append({
            "mol_id": mid,
            "table_source_col": str(r["source"]),
            "mutually_exclusive_source": excl_src,
            "raw_ippidb_ids": ";".join(ippi_ids),
            "raw_edrug3d_ids": ";".join(edrug_ids),
            "raw_probe_ids": ";".join(probe_ids),
            "n_raw_records_merged": len(hits),
            "salt_forms_removed": ";".join(salts) if salts else "none",
            "pre_std_inchikeys": ";".join(pre_iks),
            "post_std_inchikey": ik,
            "inchikey_changed_by_std": any(pk != ik for pk in pre_iks),
            "pains_flag": len(pains_matches) > 0,
            "pains_alerts": ";".join(pains_matches[:5]) if pains_matches else "none",
            "brenk_flag": len(brenk_matches) > 0,
            "brenk_alerts": ";".join(brenk_matches[:5]) if brenk_matches else "none",
            "reactive_flag": len(react_hits) > 0,
            "reactive_alerts": ";".join(react_hits) if react_hits else "none",
            "n_aromatic_halogens": n_arom_hal,
            "has_pcb_core": has_pcb_core,
            "is_polyhalogenated_aromatic": is_polyhal_arom,
            "is_pcb_like_apolar": is_pcb_like,
            "aggregation_risk_status": "not_tested (no_experimental_or_aggregator_db)",
        })

    df_prov = pd.DataFrame(rows)
    summary = {
        "n_total": int(len(df_prov)),
        "mutually_exclusive_source_counts": dict(source_counter),
        "n_with_salt_removed": int((df_prov["salt_forms_removed"] != "none").sum()),
        "n_inchikey_changed_by_std": int(df_prov["inchikey_changed_by_std"].sum()),
        "alert_counts": {
            "pains_flag": int(df_prov["pains_flag"].sum()),
            "brenk_flag": int(df_prov["brenk_flag"].sum()),
            "reactive_flag": int(df_prov["reactive_flag"].sum()),
            "is_polyhalogenated_aromatic": int(df_prov["is_polyhalogenated_aromatic"].sum()),
            "is_pcb_like_apolar": int(df_prov["is_pcb_like_apolar"].sum()),
            "aggregation_risk_tested": 0,
            "aggregation_risk_note": "Not tested; explicitly left as not_tested rather than negative.",
        },
        "pcb_like_provenance_records": pcb_examples,
    }
    return df_prov, summary


def write_probe_literature_evidence():
    """Write A6 primary literature verification ledger for DLC27 & D1 (and reference notes for B9/CMA/BafA1)."""
    rows = [
        {
            "probe_id": "PROBE_DLC27_CID1363752",
            "short_name": "DLC27",
            "pubchem_cid": 1363752,
            "chembridge_or_catalog_id": "ChemBridge 5744318",
            "canonical_smiles": "CC(C)(C)c1ccc(OCC(=O)Nc2cccc(C(=O)O)c2)cc1",
            "inchikey": "HBWHFUOANGBPBY-UHFFFAOYSA-N",
            "iupac_name": "3-[[2-(4-tert-butylphenoxy)acetyl]amino]benzoic acid",
            "primary_citation": "Betzi S, Restouin A, Opi S, Arold ST, Parrot I, Guerlesquin F, Morelli X, Collette Y. PNAS 2007, 104(49):19256-19261",
            "doi": "10.1073/pnas.0707130104",
            "experimental_target": "HIV-1 Nef core domain (Nef SH3-binding surface / RT-loop hydrophobic pocket, incl. F90/W113; exact residue construct boundaries 未核实 from local full-text PDF)",
            "assay_method_and_endpoint": "ITC apparent Kd; NMR chemical shift perturbation / WaterLOGSY; Nef-SH3(Hck) competition",
            "reported_value_and_unit": "Kd ≈ 0.98 uM (ITC, apparent Kd; exact SD and figure/table number in 2007 paper 未核实 without full-text PDF)",
            "verification_status": "PARTIALLY_VERIFIED_VIA_PRIMARY_CITATION_ABSTRACT_AND_METADATA (exact construct/table/figure number 未核实 locally)",
            "role_and_bias_boundary": "Used during Box 2 & W113 flex tuning; NOT an independent active-enrichment blind test set; only geometry/clash sanity check.",
        },
        {
            "probe_id": "PROBE_D1_CID308963",
            "short_name": "D1",
            "pubchem_cid": 308963,
            "chembridge_or_catalog_id": "NCI Diversity Set D1 (exact NSC number 未核实 locally)",
            "canonical_smiles": "CC(C)(C)c1ccc(OC(=O)Nc2ccc(O)c(C(=O)O)c2)cc1",
            "inchikey": "QDDQSSZZYNCVHC-UHFFFAOYSA-N",
            "iupac_name": "5-[(4-tert-butylphenoxy)carbonylamino]-2-hydroxybenzoic acid",
            "primary_citation": "Betzi S, Restouin A, Opi S, Arold ST, Parrot I, Guerlesquin F, Morelli X, Collette Y. PNAS 2007, 104(49):19256-19261",
            "doi": "10.1073/pnas.0707130104",
            "experimental_target": "HIV-1 Nef SH3-binding surface (in vitro GST-SH3(Hck) competition and ITC; exact residue construct boundaries 未核实 locally)",
            "assay_method_and_endpoint": "ITC apparent Kd; in vitro GST-SH3(Hck) pull-down / competition",
            "reported_value_and_unit": "Kd = 1.8 ± 0.85 uM (ITC); interferes with GST-SH3(Hck) binding at 0.1 uM preincubation (exact figure/table number 未核实 without full-text PDF)",
            "verification_status": "PARTIALLY_VERIFIED_VIA_PRIMARY_CITATION_ABSTRACT_AND_METADATA (exact construct/table/figure number 未核实 locally)",
            "role_and_bias_boundary": "Used during Box 2 & W113 flex tuning; NOT an independent active-enrichment blind test set; only geometry/clash sanity check.",
        },
        {
            "probe_id": "PROBE_B9_CID4553981",
            "short_name": "B9 (Hck-IN-1)",
            "pubchem_cid": 4553981,
            "chembridge_or_catalog_id": "CAS 1473404-51-1",
            "canonical_smiles": "NC(=S)n1[nH]c(-c2ccc([N+](=O)[O-])cc2)c(/N=N/c2cccc(Cl)c2)c1=O",
            "inchikey": "LEQSBTDRMOZWRP-FMQUCBEESA-N",
            "iupac_name": "4-[(3-chlorophenyl)diazenyl]-5-(4-nitrophenyl)-3-oxo-1H-pyrazole-2-carbothioamide",
            "primary_citation": "Emert-Sedlak LA et al. Chem Biol 2013 (exact DOI/pages 未核实 locally)",
            "doi": "未核实",
            "experimental_target": "HIV-1 Nef homodimer interface (Q104/Q107/N126); local receptor has only single Chain R",
            "assay_method_and_endpoint": "Nef-Hck activation / Nef dimerization assay (exact endpoint/value 未核实 locally)",
            "reported_value_and_unit": "未核实",
            "verification_status": "REFERENCE_ONLY (PAINS azo_A(324); single-chain receptor lacks dimer partner)",
            "role_and_bias_boundary": "Surface reference control only; cannot be used as clean true-negative or enrichment benchmark.",
        },
        {
            "probe_id": "PROBE_ConcanamycinA_CID6438151",
            "short_name": "Concanamycin A",
            "pubchem_cid": 6438151,
            "chembridge_or_catalog_id": "CAS 80890-47-7",
            "canonical_smiles": "C/C=C/[C@H]1O[C@@](O)([C@@H](C)[C@H](O)[C@H](C)[C@H]2OC(=O)/C(OC)=C/C(C)=C/[C@@H](C)[C@@H](O)[C@@H](CC)[C@@H](O)[C@H](C)C/C(C)=C/C=C/[C@@H]2OC)C[C@@H](O[C@H]2C[C@@H](O)[C@H](OC(N)=O)[C@@H](C)O2)[C@@H]1C",
            "inchikey": "DJZCTUVALDDONK-HQMSUKCRSA-N",
            "iupac_name": "Concanamycin A (18-membered macrolide)",
            "primary_citation": "Painter MM et al. PNAS 2020 (exact DOI/pages 未核实 locally)",
            "doi": "未核实",
            "experimental_target": "V-ATPase / Nef-AP-1 MHC-I trafficking pathway (pathway-level inhibitor, not direct Box 2 monomer binder)",
            "assay_method_and_endpoint": "Cell-based MHC-I restoration (exact value 未核实 locally)",
            "reported_value_and_unit": "未核实",
            "verification_status": "PATHWAY_MACROCYCLE_REFERENCE_ONLY",
            "role_and_bias_boundary": "18-membered macrolide (866 Da); used only as bulky steric exclusion control in Box 2; Step 4 input came from rdkit_etkdgv3_rescue.",
        },
        {
            "probe_id": "PROBE_BafilomycinA1_CID6436223",
            "short_name": "Bafilomycin A1",
            "pubchem_cid": 6436223,
            "chembridge_or_catalog_id": "CAS 88899-55-2",
            "canonical_smiles": "CO/C1=C\\C(C)=C\\[C@@H](C)[C@@H](O)[C@@H](C)C/C(C)=C/C=C/[C@H](OC)[C@@H]([C@@H](C)[C@@H](O)[C@H](C)[C@@]2(O)C[C@@H](O)[C@H](C)[C@@H](C(C)C)O2)OC1=O",
            "inchikey": "XDHNQDDQEHDUTM-JQWOJBOSSA-N",
            "iupac_name": "Bafilomycin A1 (16-membered macrolide)",
            "primary_citation": "未核实 (V-ATPase inhibitor; Nef-AP1 pathway control)",
            "doi": "未核实",
            "experimental_target": "V-ATPase / host trafficking pathway (not direct Box 2 monomer binder)",
            "assay_method_and_endpoint": "未核实",
            "reported_value_and_unit": "未核实",
            "verification_status": "PATHWAY_MACROCYCLE_REFERENCE_ONLY",
            "role_and_bias_boundary": "16-membered macrolide (623 Da); Step 2.2 showed its Box 2 flex score relied on +3.6~+6.3 kcal/mol protein strain.",
        },
    ]
    df_p = pd.DataFrame(rows)
    df_p.to_csv(OUT_DIR / "probe_literature_evidence.csv", index=False)

    md = [
        "# A6：Box 2 阳性探针（`DLC27` / `D1`）及对照化合物原文献证据核查台账",
        "",
        "> **核查原则（R2 / A6）**：化合物结构、PubChem CID、InChIKey 均直接核对本地 `10177/trackb_prep/probes/raw/pubchem_probes_meta.json` 与 `probes_verified_clean.csv`；文献元数据经检索核对至 `Betzi et al., PNAS 2007, 104(49):19256–19261, DOI: 10.1073/pnas.0707130104`；凡因本地无原文全文 PDF 而未能逐页核实的细节（具体蛋白截断起止残基、精确图表编号、B9/CMA/BafA1 原始终点数值），一律明标 **「未核实」**，不凭二手记忆补齐。",
        "",
        "| 探针 | PubChem CID | 结构标识符（InChIKey） | 原文献出处 | 实验对象与终点 | 文献数值 | 核查状态与使用边界 |",
        "|---|---:|---|---|---|---|---|",
    ]
    for r in rows:
        md.append(
            f"| **{r['short_name']}** (`{r['probe_id']}`) | `{r['pubchem_cid']}` | `{r['inchikey']}` | {r['primary_citation']} (`{r['doi']}`) | {r['experimental_target']}；{r['assay_method_and_endpoint']} | {r['reported_value_and_unit']} | {r['verification_status']}；{r['role_and_bias_boundary']} |"
        )
    md.extend([
        "",
        "## 使用声明（硬约束）",
        "- **`DLC27` 与 `D1` 不可作为活性富集的独立盲测集**：两者均已在前期 Track B Step 2/4 中用于 Box 2 盒子设计与 `R:TRP113` 侧链柔性方案调试，仅可用于检验已知探针的几何与去碰撞合理性。",
        "- **质子化注意点**：`DLC27` 与 `D1` 均含苯甲酸羧基（`-COOH`，生理 pH 7.4 下主要呈去质子化 `-COO-`），而当前 Track B Step 3/4 与 Step 2.2 对接输入 PDBQT 均为中性未去质子化态（无 `-p 7.4`）；本步不宣称重对接得分敏感度数值，仅记录微观状态差异。",
    ])
    (OUT_DIR / "probe_literature_evidence.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def run_step3_backflow_and_handoff(
    master_df: pd.DataFrame,
    df_chiral: pd.DataFrame,
    df_avg_b1: pd.DataFrame,
    df_avg_b2: pd.DataFrame,
    df_rdk_b1: pd.DataFrame,
    df_rdk_b2: pd.DataFrame,
) -> Tuple[dict, pd.DataFrame]:
    """Reproduce exact legacy Step 3 Box 1 overlap (18/100, 48/200), apply chirality mask ONLY,
    do paired AvgFlow vs RDKit on common full-frame stereo-OK set, and trace 300/399 handoff impact."""
    ch_map = df_chiral.set_index("mol_id")

    # 1. Exact reproduction of scripts/trackb_step3_analyze.py L559-569
    b1_np = df_avg_b1[~df_avg_b1["pains_flag"].astype(bool)].dropna(subset=["best_score", "closed_f05"]).copy()
    leg_ens100 = set(b1_np.nsmallest(100, "best_score")["mol_id"])
    leg_f05_100 = set(b1_np.nsmallest(100, "closed_f05")["mol_id"])
    leg_ens200 = set(b1_np.nsmallest(200, "best_score")["mol_id"])
    leg_f05_200 = set(b1_np.nsmallest(200, "closed_f05")["mol_id"])

    ov100_leg = len(leg_ens100 & leg_f05_100)
    ov200_leg = len(leg_ens200 & leg_f05_200)

    # 2. Apply ONLY stereochemistry mask (avgflow_stereo_class == 'exact_match')
    b1_np["avgflow_stereo_class"] = b1_np["mol_id"].map(ch_map["avgflow_stereo_class"])
    b1_clean = b1_np[b1_np["avgflow_stereo_class"] == "exact_match"].copy()
    cln_ens100 = set(b1_clean.nsmallest(100, "best_score")["mol_id"])
    cln_f05_100 = set(b1_clean.nsmallest(100, "closed_f05")["mol_id"])
    cln_ens200 = set(b1_clean.nsmallest(200, "best_score")["mol_id"])
    cln_f05_200 = set(b1_clean.nsmallest(200, "closed_f05")["mol_id"])

    removed_top100 = sorted(leg_ens100 - cln_ens100)
    added_top100 = sorted(cln_ens100 - leg_ens100)
    removed_top200 = sorted(leg_ens200 - cln_ens200)
    added_top200 = sorted(cln_ens200 - leg_ens200)

    # 3. Full 10-frame finite sensitivity (no NaN on any of frame_01..frame_10)
    fin10_mask = np.ones(len(b1_clean), dtype=bool)
    for fid in FRAMES_10:
        fin10_mask &= np.isfinite(pd.to_numeric(b1_clean[fid], errors="coerce").to_numpy(dtype=float))
    b1_clean_fin10 = b1_clean[fin10_mask].copy()
    b1_clean_fin10["best_score_10f_strict"] = b1_clean_fin10[FRAMES_10].min(axis=1)
    fin10_ens100 = set(b1_clean_fin10.nsmallest(100, "best_score_10f_strict")["mol_id"])
    fin10_f05_100 = set(b1_clean_fin10.nsmallest(100, "frame_05")["mol_id"])
    fin10_ens200 = set(b1_clean_fin10.nsmallest(200, "best_score_10f_strict")["mol_id"])
    fin10_f05_200 = set(b1_clean_fin10.nsmallest(200, "frame_05")["mol_id"])

    # 4. Strict paired AvgFlow vs RDKit comparison (common success, full 10-frame finite, BOTH stereo exact_match)
    def paired_avg_vs_rdk(df_a: pd.DataFrame, df_r: pd.DataFrame, box_label: str) -> dict:
        a = df_a.set_index("mol_id")
        r = df_r.set_index("mol_id")
        common_ids = sorted(set(a.index) & set(r.index))
        a = a.loc[common_ids]
        r = r.loc[common_ids]
        # Full 10-frame finite on both sides
        fin_a = np.all(np.isfinite(a[FRAMES_10].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)), axis=1)
        fin_r = np.all(np.isfinite(r[FRAMES_10].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)), axis=1)
        st_a = np.array([ch_map.loc[m, "avgflow_stereo_class"] == "exact_match" for m in common_ids])
        st_r = np.array([ch_map.loc[m, "rdkit_stereo_class"] == "exact_match" for m in common_ids])
        keep = fin_a & fin_r & st_a & st_r
        keep_ids = [m for m, k in zip(common_ids, keep) if k]
        a_k = a.loc[keep_ids]
        r_k = r.loc[keep_ids]
        s_a = a_k[FRAMES_10].min(axis=1)
        s_r = r_k[FRAMES_10].min(axis=1)
        diff = s_a - s_r  # negative means AvgFlow better (lower score)
        rho, p_rho = spearmanr(s_a, s_r)
        # Stratified: high-flex (RotB>=7) and macrocycle
        rotb = pd.to_numeric(a_k["RotB"], errors="coerce")
        is_mc = a_k["is_macrocycle"].astype(bool)
        sub_stats = {}
        for sname, msk in [
            ("all_paired_stereo_ok", np.ones(len(keep_ids), dtype=bool)),
            ("high_flex_RotB_ge_7", (rotb >= 7).to_numpy()),
            ("macrocycle", is_mc.to_numpy()),
            ("non_macro_non_pains", (~is_mc & ~a_k["pains_flag"].astype(bool)).to_numpy()),
        ]:
            n_s = int(msk.sum())
            if n_s >= 5:
                da = s_a.to_numpy()[msk]
                dr = s_r.to_numpy()[msk]
                dd = da - dr
                sr_val, _ = spearmanr(da, dr)
                nonzero = dd[np.abs(dd) > 1e-9]
                wp = float(wilcoxon(nonzero).pvalue) if len(nonzero) >= 5 else float("nan")
                sub_stats[sname] = {
                    "n": n_s,
                    "avgflow_median": round(float(np.median(da)), 4),
                    "rdkit_median": round(float(np.median(dr)), 4),
                    "median_diff_avg_minus_rdk": round(float(np.median(dd)), 4),
                    "spearman_rho": round(float(sr_val), 4),
                    "wilcoxon_p": round(wp, 6) if not math.isnan(wp) else None,
                }
            else:
                sub_stats[sname] = {"n": n_s, "note": "too_few_paired_samples"}
        return {
            "box": box_label,
            "n_common_present": len(common_ids),
            "n_common_full10f_finite": int((fin_a & fin_r).sum()),
            "n_common_full10f_both_stereo_ok": len(keep_ids),
            "spearman_rho_all": round(float(rho), 4),
            "strata": sub_stats,
        }

    paired_b1 = paired_avg_vs_rdk(df_avg_b1, df_rdk_b1, "box1")
    paired_b2 = paired_avg_vs_rdk(df_avg_b2, df_rdk_b2, "box2")

    # 5. Handoff impact on 300 / 399 (re-running Step 3 handoff rules on chirality-clean AvgFlow)
    leg_h_b1 = pd.read_csv(STEP4_HANDOFF_B1)
    leg_h_b2 = pd.read_csv(STEP4_HANDOFF_B2)
    leg_h_cb = pd.read_csv(STEP4_HANDOFF_CB)
    s4_scored_b1 = set(pd.read_csv(REPO_ROOT / "10177/trackb_step4/ligands/manifest_box1_primary.csv")["mol_id"])
    s4_scored_b2 = set(pd.read_csv(REPO_ROOT / "10177/trackb_step4/ligands/manifest_box2_primary.csv")["mol_id"])
    s4_scored_all = s4_scored_b1 | s4_scored_b2

    # Reproduce Step 3 Box 1 handoff rule (L589-595 of trackb_step3_analyze.py) on chirality-clean b1_clean
    b1_top_aff_cln = b1_clean.nsmallest(200, "best_score")["mol_id"].tolist()
    b1_cryp_cln = b1_clean[(b1_clean["open_best"] <= -8.0) & (b1_clean["cryptic_gain_vs_f05"] >= 2.0)].nlargest(
        100, "cryptic_gain_vs_f05"
    )["mol_id"].tolist()
    b1_le_cln = b1_clean[b1_clean["MW"] >= 250].nlargest(50, "best_LE")["mol_id"].tolist()
    new_b1_handoff_union = set(b1_top_aff_cln) | set(b1_cryp_cln) | set(b1_le_cln)
    # Also compute same union BEFORE chirality filter for direct apples-to-apples comparison
    leg_b1_top_aff = b1_np.nsmallest(200, "best_score")["mol_id"].tolist()
    leg_b1_cryp = b1_np[(b1_np["open_best"] <= -8.0) & (b1_np["cryptic_gain_vs_f05"] >= 2.0)].nlargest(
        100, "cryptic_gain_vs_f05"
    )["mol_id"].tolist()
    leg_b1_le = b1_np[b1_np["MW"] >= 250].nlargest(50, "best_LE")["mol_id"].tolist()
    old_b1_handoff_union = set(leg_b1_top_aff) | set(leg_b1_cryp) | set(leg_b1_le)

    newly_promoted_b1 = sorted(new_b1_handoff_union - old_b1_handoff_union)
    newly_promoted_b1_unscored_in_s4 = sorted(new_b1_handoff_union - s4_scored_b1)
    dropped_from_b1_handoff = sorted(old_b1_handoff_union - new_b1_handoff_union)

    # Check how many of Step 4's actual 300 Box 1 & 399 primary had AvgFlow conf0 inversion
    s4_audit = pd.read_csv(STEP4_CHIRAL_CSV)
    s4_prim = s4_audit[s4_audit["is_primary_handoff"].astype(bool)]
    s4_source_counts = s4_prim["chosen_source"].value_counts().to_dict()
    probe_sources = s4_prim[s4_prim["mol_id"].str.startswith("PROBE_")][["mol_id", "chosen_source", "avgflow_conf0_stereo_ok"]].to_dict("records")

    handoff_rows = [
        {
            "metric": "Step3_Box1_AvgFlow_Top100_vs_F05_LEGACY",
            "n_pool": int(len(b1_np)),
            "overlap_k": ov100_leg,
            "k": 100,
            "non_overlap_pct": round(100.0 * (100 - ov100_leg) / 100.0, 2),
            "n_removed_vs_legacy": 0,
            "n_new_unscored_in_step4": 0,
            "note": "Exact reproduction of trackb_step3_analyze.py L559-569",
        },
        {
            "metric": "Step3_Box1_AvgFlow_Top200_vs_F05_LEGACY",
            "n_pool": int(len(b1_np)),
            "overlap_k": ov200_leg,
            "k": 200,
            "non_overlap_pct": round(100.0 * (200 - ov200_leg) / 200.0, 2),
            "n_removed_vs_legacy": 0,
            "n_new_unscored_in_step4": 0,
            "note": "Exact reproduction of trackb_step3_analyze.py L559-569",
        },
        {
            "metric": "Step3_Box1_AvgFlow_Top100_vs_F05_STEREO_OK_ONLY",
            "n_pool": int(len(b1_clean)),
            "overlap_k": len(cln_ens100 & cln_f05_100),
            "k": 100,
            "non_overlap_pct": round(100.0 * (100 - len(cln_ens100 & cln_f05_100)) / 100.0, 2),
            "n_removed_vs_legacy": len(removed_top100),
            "n_new_unscored_in_step4": len(set(added_top100) - s4_scored_b1),
            "note": f"Only stereochemistry mask changed; {len(removed_top100)} Top-100 IDs swapped",
        },
        {
            "metric": "Step3_Box1_AvgFlow_Top200_vs_F05_STEREO_OK_ONLY",
            "n_pool": int(len(b1_clean)),
            "overlap_k": len(cln_ens200 & cln_f05_200),
            "k": 200,
            "non_overlap_pct": round(100.0 * (200 - len(cln_ens200 & cln_f05_200)) / 200.0, 2),
            "n_removed_vs_legacy": len(removed_top200),
            "n_new_unscored_in_step4": len(set(added_top200) - s4_scored_b1),
            "note": f"Only stereochemistry mask changed; {len(removed_top200)} Top-200 IDs swapped",
        },
        {
            "metric": "Step3_Box1_AvgFlow_Top100_vs_F05_STEREO_OK_FULL10F_FINITE",
            "n_pool": int(len(b1_clean_fin10)),
            "overlap_k": len(fin10_ens100 & fin10_f05_100),
            "k": 100,
            "non_overlap_pct": round(100.0 * (100 - len(fin10_ens100 & fin10_f05_100)) / 100.0, 2),
            "n_removed_vs_legacy": len(leg_ens100 - fin10_ens100),
            "n_new_unscored_in_step4": len((fin10_ens100 - leg_ens100) - s4_scored_b1),
            "note": "Full 10-frame finite sensitivity (no NaN skipping)",
        },
        {
            "metric": "Step3_Box1_AvgFlow_Top200_vs_F05_STEREO_OK_FULL10F_FINITE",
            "n_pool": int(len(b1_clean_fin10)),
            "overlap_k": len(fin10_ens200 & fin10_f05_200),
            "k": 200,
            "non_overlap_pct": round(100.0 * (200 - len(fin10_ens200 & fin10_f05_200)) / 200.0, 2),
            "n_removed_vs_legacy": len(leg_ens200 - fin10_ens200),
            "n_new_unscored_in_step4": len((fin10_ens200 - leg_ens200) - s4_scored_b1),
            "note": "Full 10-frame finite sensitivity (no NaN skipping)",
        },
        {
            "metric": "Box1_Handoff_Union_Impact_vs_Step4_300",
            "n_pool": int(len(new_b1_handoff_union)),
            "overlap_k": len(new_b1_handoff_union & s4_scored_b1),
            "k": len(new_b1_handoff_union),
            "non_overlap_pct": round(100.0 * len(newly_promoted_b1_unscored_in_s4) / max(1, len(new_b1_handoff_union)), 2),
            "n_removed_vs_legacy": len(dropped_from_b1_handoff),
            "n_new_unscored_in_step4": len(newly_promoted_b1_unscored_in_s4),
            "note": f"After chirality filter, {len(newly_promoted_b1_unscored_in_s4)} newly eligible Box 1 candidates were NOT scored in Step 4/Step 2.2",
        },
    ]

    summary = {
        "full_library_4428_chirality": {
            "n_total": int(len(df_chiral)),
            "n_with_specified_stereo": int((df_chiral["n_specified_stereo_total"] > 0).sum()),
            "avgflow_tri_state_counts": df_chiral["avgflow_stereo_class"].value_counts().to_dict(),
            "avgflow_tri_state_among_specified_stereo": df_chiral[df_chiral["n_specified_stereo_total"] > 0]["avgflow_stereo_class"].value_counts().to_dict(),
            "rdkit_tri_state_counts": df_chiral["rdkit_stereo_class"].value_counts().to_dict(),
            "rdkit_tri_state_among_specified_stereo": df_chiral[df_chiral["n_specified_stereo_total"] > 0]["rdkit_stereo_class"].value_counts().to_dict(),
            "note_112_of_399": "112/399 (28.07%) applies ONLY to Step 4 primary handoff AvgFlow conf0 and must NOT be extrapolated to the full 4,428 library.",
        },
        "step4_primary_399_source_verification": {
            "source_counts": s4_source_counts,
            "probes_source_breakdown": probe_sources,
        },
        "legacy_reproduction_step3_box1": {
            "n_pool": int(len(b1_np)),
            "overlap_top100": ov100_leg,
            "overlap_top200": ov200_leg,
            "matches_legacy_18_and_48": (ov100_leg == 18 and ov200_leg == 48),
        },
        "chirality_filtered_rebackflow_box1": {
            "n_pool_stereo_ok": int(len(b1_clean)),
            "n_removed_from_pool": int(len(b1_np) - len(b1_clean)),
            "overlap_top100": len(cln_ens100 & cln_f05_100),
            "overlap_top200": len(cln_ens200 & cln_f05_200),
            "top100_swapped_count": len(removed_top100),
            "top100_removed_ids": removed_top100,
            "top100_added_ids": added_top100,
            "top200_swapped_count": len(removed_top200),
            "top200_removed_ids": removed_top200,
            "top200_added_ids": added_top200,
            "full10f_finite_n_pool": int(len(b1_clean_fin10)),
            "full10f_finite_overlap_top100": len(fin10_ens100 & fin10_f05_100),
            "full10f_finite_overlap_top200": len(fin10_ens200 & fin10_f05_200),
        },
        "paired_avgflow_vs_rdkit_strict": {
            "box1": paired_b1,
            "box2": paired_b2,
        },
        "handoff_300_399_impact": {
            "legacy_b1_union_size": len(old_b1_handoff_union),
            "clean_b1_union_size": len(new_b1_handoff_union),
            "dropped_from_b1_union_count": len(dropped_from_b1_handoff),
            "newly_promoted_b1_count": len(newly_promoted_b1),
            "newly_promoted_b1_unscored_in_step4_count": len(newly_promoted_b1_unscored_in_s4),
            "newly_promoted_b1_unscored_in_step4_ids": newly_promoted_b1_unscored_in_s4,
            "step4_300_overlap_with_clean_union": len(new_b1_handoff_union & s4_scored_b1),
        },
    }
    return summary, pd.DataFrame(handoff_rows)


def run_self_tests(df_chiral: pd.DataFrame, df_prov: pd.DataFrame, backflow_summary: dict, prov_summary: dict) -> dict:
    res = {}
    # 1. Exact 4,428 unique mol_id coverage in both tables
    assert len(df_chiral) == 4428 and df_chiral["mol_id"].nunique() == 4428, f"Chiral table size={len(df_chiral)}"
    assert len(df_prov) == 4428 and df_prov["mol_id"].nunique() == 4428, f"Prov table size={len(df_prov)}"
    res["T1_exact_4428_coverage"] = "PASS"

    # 2. Mutually exclusive source counts exact match (2385 / 2027 / 11 / 5)
    sc = prov_summary["mutually_exclusive_source_counts"]
    assert sc.get("iPPI-DB_only") == 2385, f"iPPI-DB_only={sc.get('iPPI-DB_only')}"
    assert sc.get("e-Drug3D_only") == 2027, f"e-Drug3D_only={sc.get('e-Drug3D_only')}"
    assert sc.get("dual_iPPIDB_and_eDrug3D") == 11, f"dual={sc.get('dual_iPPIDB_and_eDrug3D')}"
    assert sc.get("PubChem_Official_probe") == 5, f"probes={sc.get('PubChem_Official_probe')}"
    res["T2_mutually_exclusive_sources_2385_2027_11_5"] = "PASS"

    # 3. Exact legacy Step 3 overlap reproduction (18/100 and 48/200)
    assert backflow_summary["legacy_reproduction_step3_box1"]["matches_legacy_18_and_48"], (
        f"Legacy reproduction mismatch: {backflow_summary['legacy_reproduction_step3_box1']}"
    )
    res["T3_legacy_reproduction_18_100_and_48_200"] = "PASS"

    # 4. Step 4 source verification (386 rdkit_step3_conf0 + 13 rescue; only CMA among 5 probes is rescue)
    s4c = backflow_summary["step4_primary_399_source_verification"]["source_counts"]
    assert s4c.get("rdkit_step3_conf0") == 386 and s4c.get("rdkit_etkdgv3_rescue") == 13, f"Step 4 counts={s4c}"
    prb = backflow_summary["step4_primary_399_source_verification"]["probes_source_breakdown"]
    rescue_probes = [p["mol_id"] for p in prb if p["chosen_source"] == "rdkit_etkdgv3_rescue"]
    assert rescue_probes == ["PROBE_ConcanamycinA_CID6438151"], f"Unexpected rescue probes: {rescue_probes}"
    res["T4_step4_386_13_and_probe_CMA_rescue"] = "PASS"

    # 5. Failure preservation: indeterminate / missing conformers NEVER marked exact_match
    rdk_missing = df_chiral[~df_chiral["rdkit_conf0_present"]]
    assert len(rdk_missing) == 99, f"Expected 99 RDKit missing conf0, got {len(rdk_missing)}"
    assert (rdk_missing["rdkit_stereo_class"] == "unspecified_or_indeterminate").all(), "Missing conf0 marked as exact_match!"
    assert (df_prov["aggregation_risk_status"].str.startswith("not_tested")).all(), "Aggregation risk marked negative!"
    res["T5_failure_preservation_and_untested_flag"] = "PASS (99 RDKit failures -> unspecified_or_indeterminate)"

    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-self-tests", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Phase 3 Step 2.3.2A: Chirality Backflow, Library Provenance & Probe Literature ===")

    master_df = pd.read_csv(MASTER_CSV)
    print(f"[1/4] Loading conf_idx=0 conformers from AvgFlow & RDKit SDFs (n_master={len(master_df)})...")
    avg_conf0 = load_conf0_map(AVG_SDF)
    rdk_conf0 = load_conf0_map(RDK_SDF)
    avg_idx_stems = load_flex_index_stems(AVG_FLEX_IDX)
    rdk_idx_stems = load_flex_index_stems(RDK_FLEX_IDX)

    df_avg_b1 = pd.read_csv(MERGED_AVG_B1)
    df_avg_b2 = pd.read_csv(MERGED_AVG_B2)
    df_rdk_b1 = pd.read_csv(MERGED_RDK_B1)
    df_rdk_b2 = pd.read_csv(MERGED_RDK_B2)

    avg_b1_set = set(df_avg_b1["mol_id"])
    rdk_b1_set = set(df_rdk_b1["mol_id"])

    print("[2/4] Re-assigning 3D R/S & E/Z across all 4,428 molecules (AvgFlow & RDKit conf0)...")
    chiral_rows = []
    for _, r in master_df.iterrows():
        mid = str(r["mol_id"])
        smi = str(r["canonical_smiles"])
        ref_m = Chem.MolFromSmiles(smi)
        tot_cc, spec_cc, spec_ez = count_specified_stereo(ref_m) if ref_m else (0, 0, 0)

        m_avg = avg_conf0.get(mid)
        m_rdk = rdk_conf0.get(mid)
        avg_cls, avg_det = classify_3d_stereo_tri_state(m_avg, smi)
        rdk_cls, rdk_det = classify_3d_stereo_tri_state(m_rdk, smi)

        avg_pdbqt_ok = (REPO_ROOT / f"10177/trackb_step3/ligands_avgflow/flex_pdbqt/{mid}.pdbqt").exists()
        rdk_pdbqt_ok = (REPO_ROOT / f"10177/trackb_step3/ligands_rdkit/flex_pdbqt/{mid}.pdbqt").exists()

        chiral_rows.append({
            "mol_id": mid,
            "source": str(r["source"]),
            "stratum": str(r["stratum"]),
            "is_macrocycle": bool(r["is_macrocycle"]),
            "pains_flag": bool(r["pains_flag"]),
            "total_chiral_centers": tot_cc,
            "specified_chiral_centers": spec_cc,
            "specified_ez_bonds": spec_ez,
            "n_specified_stereo_total": spec_cc + spec_ez,
            "avgflow_conf0_present": m_avg is not None,
            "avgflow_in_flex_index": mid in avg_idx_stems,
            "avgflow_pdbqt_exists": avg_pdbqt_ok,
            "avgflow_in_box1_scores": mid in avg_b1_set,
            "avgflow_stereo_class": avg_cls,
            "avgflow_stereo_detail": avg_det,
            "rdkit_conf0_present": m_rdk is not None,
            "rdkit_in_flex_index": mid in rdk_idx_stems,
            "rdkit_pdbqt_exists": rdk_pdbqt_ok,
            "rdkit_in_box1_scores": mid in rdk_b1_set,
            "rdkit_stereo_class": rdk_cls,
            "rdkit_stereo_detail": rdk_det,
        })

    df_chiral = pd.DataFrame(chiral_rows)
    df_chiral.to_csv(OUT_DIR / "step3_chirality_per_mol.csv", index=False)

    backflow_summary, df_handoff = run_step3_backflow_and_handoff(
        master_df, df_chiral, df_avg_b1, df_avg_b2, df_rdk_b1, df_rdk_b2
    )
    df_handoff.to_csv(OUT_DIR / "handoff_impact_summary.csv", index=False)

    print("[3/4] Tracing 4,428-molecule mutually exclusive raw provenance & chemical alerts...")
    df_prov, prov_summary = trace_full_library_provenance(master_df)
    df_prov.to_csv(OUT_DIR / "library_source_and_chem_alerts_4428.csv", index=False)
    (OUT_DIR / "library_source_and_chem_alerts_summary.json").write_text(
        json.dumps(prov_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("[4/4] Writing A6 probe primary literature evidence ledger...")
    write_probe_literature_evidence()

    if args.run_self_tests:
        print("=== Running Step 2.3.2A Mechanical Hard Self-Tests ===")
        st = run_self_tests(df_chiral, df_prov, backflow_summary, prov_summary)
        backflow_summary["self_tests"] = st
        for k, v in st.items():
            print(f"  [SELF-TEST] {k}: {v}")

    backflow_summary["wall_sec"] = round(time.time() - t0, 2)
    (OUT_DIR / "step3_chirality_rebackflow_summary.json").write_text(
        json.dumps(backflow_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"=== Step 2.3.2A Completed in {time.time() - t0:.1f}s -> {OUT_DIR} ===")


if __name__ == "__main__":
    main()
