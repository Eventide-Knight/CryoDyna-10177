# End-to-End Pipeline Code & Reproduction Map

This document connects every step of the EMPIAR-10177 project to the actual code, configs, environments, and Slurm templates now included in this repository—covering:

1. **Upstream CryoDyna training & local backmapping** (`projects/`, `scripts/`, `slurm/`)
2. **Interface dynamics, physicochemical properties, CHARMM36 energy & local relaxation** (`scripts/phase3_step1_*.py`, `relax/`)
3. **Chain selection rationale & 27-chain spatial boundary audit** (`scripts/phase3_step2_1_*.py`, `scripts/repro/audit_chain_s_boundary.py`)
4. **Track B library cleaning, conformer generation, rigid/flexible docking & scoring audits** (`scripts/clean_trackb_tier1_library.py`, `scripts/trackb_step{3,4}_*.py`, `scripts/phase3_step2_{2,3}_*.py`, `scripts/repro/audit_*.py`)

> **Important honesty & scope boundary:**
> - **Standalone verified without external data/GPU:** Root `reproduce.py` (17 derived CSVs, 106 reference checks) and `relax/check.py` (11 prepared inputs + 11 endpoint PDBs + F02 topology).
> - **Included for code inspection & full reproduction (requires external datasets/tools listed in [`EXTERNAL_RESOURCES.md`](./EXTERNAL_RESOURCES.md)):** All scripts, CryoDyna configs, Conda YAMLs, and sanitized Slurm templates below. Because this public copy strips local cluster paths, full end-to-end GPU re-execution (training, MD, docking) has **not** been re-run from a fresh GitHub clone.
> - **All scripts require explicit `--out-dir` / output flags** via portable [`scripts/repro/paths.py`](./scripts/repro/paths.py) so they never overwrite read-only published assets in `data/`, `relax/`, `expected.json`, or `inputs.json`.

---

## 0. Environment Setup

```bash
cp env/paths.env.example env/paths.env
# Edit env/paths.env with your local paths to CryoDyna, GROMACS, Uni-Dock, DSDP/DSDPFlex, AvgFlow, and EMPIAR-10177 data.
source env/paths.env

# Example Conda environment creation (choose full *.yml or minimal *.from_history.yml)
conda env create -f env/cryodyna_5090.yml
conda env create -f env/trackb_chem.yml
conda env create -f env/unidock_env.yml
conda env create -f env/avgflow_env.yml
conda env create -f env/DSDP.yml
```

Verify that your output directory is accepted by the portable write guard:

```bash
python3.10 scripts/repro/paths.py --check-write /tmp/cryodyna_run_out
```

---

## 1. Upstream CryoDyna Training & Local Backmapping (Track A)

Copy `projects/{atom,cg,density}_configs/10177_*.py` into an installation of upstream [CryoDyna](https://github.com/Qmi3/CryoDyna) and place EMPIAR-10177 / EMD-7458 / centered 6CM9 under `CRYODYNA_DATA_DIR` (see [`EXTERNAL_RESOURCES.md`](./EXTERNAL_RESOURCES.md)).

| Stage | Config / Template | Analysis / Helper Script |
| --- | --- | --- |
| Residue-level VAE (50 ep) | `projects/atom_configs/10177_local.py`, `slurm/run_10177_atom.slurm` | `scripts/analyze_10177_motion.py`, `scripts/analyze_10177_core_region.py` |
| Density Decoder & FSC | `projects/density_configs/10177_local.py`, `slurm/run_10177_density.slurm` | `scripts/plot_fsc.py` |
| Bead-level CG VAE (80 + 50 ep resume) | `projects/cg_configs/10177_local{,_resume}.py`, `slurm/run_10177_cg{,_resume}.slurm` | `scripts/eval_10177_cg_resume.py` |
| Core `K+P+R` extraction & CG2AT2 backmapping | `slurm/run_10177_local_backmap.slurm` | `scripts/extract_core_cg_frames.py`, `scripts/verify_backmap_10177.py`, `scripts/gmx_safe.sh` |

> **Known historical bug preserved transparently for provenance:** In `slurm/run_10177_local_backmap.slurm` (around the `gmx trjconv` step), `checked_ringed_lipid_de_novo.pdb` (pre-NVT) was read instead of `FINAL/final_cg2at_de_novo.pdb` (post-NVT), causing `9/10` dynamic frames to start from PRE-NVT while `frame_09` started from POST-NVT. That is why `relax/` provides `frame_09_preNVT` separately as an explicit starting-state control.

---

## 2. Interface Analysis, CHARMM36 Energy & Local Relaxation (Phase 3 Stage 1)

| Step | Script(s) | Purpose |
| --- | --- | --- |
| Step 1.1 Density & asymmetry | `scripts/phase3_step1_1_asymmetry_and_density.py`, `scripts/phase3_step1_1_plot.py` | Three-protomer `EMD-7458` asymmetry & per-frame density fit |
| Step 1.1 Interface physicochemistry | `scripts/phase3_step1_1_interface_physchem.py` | SASA/BSA, apolar/polar breakdown, screened electrostatics, strict H-bonds & salt bridges |
| Step 1.2 Geometry & topology audit | `scripts/phase3_step1_2_geometry_audit.py`, `scripts/phase3_step1_2_plot.py` | Cross-gap fake bonds, broken bonds, stereochemistry, pre/post-NVT comparison |
| Step 1.2 CHARMM36 single-point energy | `scripts/phase3_step1_2_gmx_energy.py`, `slurm/run_phase3_step1_2_gmx.slurm` | Energy decomposition (`P-R`, `K-R`, `K-P`) across topology suites |
| Step 1.3 Explicit-solvent local relax | **Standalone:** [`relax/README.md`](./relax/README.md) (`relax/run.py`)<br>**Full historical worker:** `scripts/phase3_step1_3_relax_worker.py`, `slurm/run_phase3_step1_3_relax.slurm` | 6-segment `ACE/NME` capping + 150 ps restrained explicit-solvent relaxation |
| Step 1.3 Relax comparison | `scripts/phase3_step1_3_audit_and_compare.py`, `scripts/phase3_step1_3_plot.py` | Pre/post geometry, energy, and pocket side-chain comparison |

---

## 3. Chain Selection Rationale & 27-Chain Boundary Audit (Phase 3 Step 2.1)

| Script | Notes |
| --- | --- |
| `scripts/phase3_step2_1_chain_and_boundary_audit.py` | Original full 27-chain contact/BSA, Box 1/2 intrusion, ligand occlusion, and missing-loop/termini audit (note: historical lines referencing `Chain J` as the `R:158-167` candidate were superseded by `Chain S` below) |
| `scripts/repro/audit_chain_s_boundary.py` | **Revised script:** measures spatial distance to `Chain S` (`158-167`) rather than `Chain J` (spatial candidate only, not proof of domain swap) |
| `scripts/phase3_step2_1_plot.py` | Plotting script for boundary audit figures |

---

## 4. Library Cleaning, Conformer Generation, Docking & Scoring Audits (Track B + Phase 3 Stage 2)

| Step | Script(s) / Template | Purpose |
| --- | --- | --- |
| Pocket scan & library cleaning | `scripts/scan_trackb_pockets.py`, `scripts/clean_trackb_tier1_library.py` | Box 1/2 definitions; desalt/filter/standardize `iPPI-DB`, `e-Drug3D`, `DrugCentral`, and 5 PubChem probes |
| Step 3 Conformer gen & Uni-Dock screening | `scripts/trackb_step3_confgen_{rdkit,avgflow}.py`, `scripts/trackb_step3_prep_{ligands,receptors}.py`, `scripts/trackb_step3_run_unidock.py`, `scripts/trackb_step3_analyze.py`, `slurm/run_trackb_step3_*.slurm` | `RDKit ETKDGv3` vs `AvgFlow 52M` conformers + `Uni-Dock v1.2.0` batch docking |
| Step 4 Rigid vs flexible docking | `scripts/trackb_step4_prep_{ligands,receptors}.py`, `scripts/trackb_step4_run_docking.py`, `scripts/trackb_step4_analyze.py`, `slurm/run_trackb_step4_slice.slurm` | `DSDP` (rigid) vs `DSDPFlex` (5 flexible pocket side chains) on Box 1 & Box 2 |
| Step 2.2 Relaxed-receptor controls & audit | `scripts/phase3_step2_2_prep_relaxed_receptors.py`, `scripts/phase3_step2_2_probe_dsdpflex_debug.py`, `scripts/phase3_step2_2_audit_all.py`, `scripts/phase3_step2_2_plot.py`, `slurm/run_phase3_step2_2_*.slurm` | Re-docking on relaxed receptors, `--no_norm` & component checks, strict H-bonds, Box 2 clashes |
| Step 2.3 Chirality & ranking QC audits | `scripts/phase3_step2_3_chirality_and_library_audit.py`, `scripts/phase3_step2_3_ranking_stats_and_pose_qc.py` | Original scripts preserved for line-number provenance |
| **Revised isolated audit scripts** | `scripts/repro/audit_cap_overlay.py`, `scripts/repro/audit_ranking_stats_and_pose_qc.py` | Recomputes exact `9/50` `<3.0 Å` cap-overlay alerts directly from 3D PDBQT + relaxed PDB (fixes hardcoded legacy list), validates literal `MODEL 0`, and separates pure-ligand residuals from heuristic net-score differences |

### Slurm Template Guard

All templates under `slurm/` are provenance-safe by default and exit with code `2` unless both `ALLOW_HISTORICAL_SLURM_RUN=1` and a fresh non-protected `SLURM_ISOLATED_OUT_DIR` are explicitly exported:

```bash
export ALLOW_HISTORICAL_SLURM_RUN=1
export SLURM_ISOLATED_OUT_DIR=/tmp/cryodyna_test_out
sbatch slurm/run_trackb_step4_slice.slurm
```

Check any script's CLI flags with `--help` before running.
