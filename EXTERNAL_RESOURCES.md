# External Datasets, Compound Libraries & Tools

This repository does **not** redistribute large cryo-EM datasets, third-party compound libraries, force fields, compiled binaries, or pretrained weights. Every external dependency used by the full pipeline is listed below so it can be obtained independently without access to any private cluster path.

## 1. Public Cryo-EM Data & Reference Structure

| Resource | Public Source | Role in Workflow | Expected Local Path (`CRYODYNA_DATA_DIR`) |
| --- | --- | --- | --- |
| **EMPIAR-10177** | https://www.ebi.ac.uk/empiar/EMPIAR-10177/ | 61,929 preprocessed single-particle images & star metadata (`AP-1:Arf1:tetherin-HIV-Nef`) | `data_10177/dataset_trimer_61929_ptcls/preprocessed.{star,mrcs}` |
| **EMD-7458** | https://www.ebi.ac.uk/emdb/EMD-7458 | Reference cryo-EM density map (centered) for asymmetry & density-fit checks | `data_10177/emd_7458_centered.mrc` |
| **PDB 6CM9** | https://www.rcsb.org/structure/6CM9 | 27-chain reference crystal/cryo-EM atomic model (centered & chain-renamed) | `data_10177/6cm9_C3_rename_clean_centered.pdb` |

> **Important note on `6CM9_ref.pdb` (used in `relax/`):** The original `6CM9_ref.pdb` used in our historical Phase 3 reference relaxation was derived from a centered, chain-renamed `6CM9` model with residue `R:Glu64` completed using `frame_02` as the template, and is excluded from this public repository until redistribution permission for the preprocessed copy is confirmed. Raw RCSB `6CM9` cannot be substituted byte-for-byte for the historical `6CM9_ref` hash check in `relax/manifest.json`. The 10 dynamic frames and `frame_09_preNVT` control are included under `relax/inputs/` and `relax/endpoints/`.

## 2. Third-Party Small-Molecule Libraries & Reference Probes

Raw SDF/CSV downloads are **not** bundled; download them from the official sources below into `10177/trackb_prep/libraries/raw/` (or pass explicit paths to `scripts/clean_trackb_tier1_library.py`):

| Resource | Public Source | Notes |
| --- | --- | --- |
| **iPPI-DB** | https://ippidb.pasteur.fr/compounds/ | Saved as `ippidb_compounds.csv` (validated PPI modulators) |
| **e-Drug3D** | https://chemoinfo.ipmc.cnrs.fr/edrug3d.html | Saved as `e-Drug3D_2197.sdf` (approved drug reference set) |
| **DrugCentral** | https://drugcentral.org/download | Saved as `drugcentral_2027_molV2.sdf.gz` (approved drug reference set) |

### Reference Probes (Download SDF by Official PubChem CID)

Save as `<name>_CID<cid>.sdf` under the raw probe directory passed to `scripts/clean_trackb_tier1_library.py`:

| Probe | PubChem CID | PubChem Page | Role |
| --- | ---: | --- | --- |
| `DLC27` | `1363752` | https://pubchem.ncbi.nlm.nih.gov/compound/1363752 | Box 2 (`F90/W113`) positive geometry QC probe |
| `D1` | `308963` | https://pubchem.ncbi.nlm.nih.gov/compound/308963 | Box 2 (`F90/W113`) positive geometry QC probe |
| `B9` | `4553981` | https://pubchem.ncbi.nlm.nih.gov/compound/4553981 | Nef homodimer interface reference (missing partner in single-chain `R`) |
| `ConcanamycinA` (`CMA`) | `6438151` | https://pubchem.ncbi.nlm.nih.gov/compound/6438151 | Macrocyclic pathway control |
| `BafilomycinA1` (`BafA1`) | `6436223` | https://pubchem.ncbi.nlm.nih.gov/compound/6436223 | Macrocyclic pathway control |

## 3. External Software, Force Fields & Model Weights

| Tool / Asset | Official Source | Version / Notes |
| --- | --- | --- |
| **CryoDyna** (upstream framework) | https://github.com/Qmi3/CryoDyna (paper: https://arxiv.org/abs/2510.16510) | Required to run `projects/train_atom.py`, `train_cg.py`, `train_density.py` with `projects/*_configs/10177_local*.py` |
| **CG2AT2-Backward + CHARMM36-jul2021.ff** | https://github.com/PepperLee-sm/CG2AT2-Backward/tree/86679fe303a1394d4a9b71210f0ba1479e2bf9b1/database/forcefields/charmm36-jul2021.ff | Pin to commit `86679fe303a1394d4a9b71210f0ba1479e2bf9b1` (62 force field files matched to local run) |
| **GROMACS** | https://www.gromacs.org/ | `2026.0` (mixed precision, thread_mpi, OpenMP, CUDA) |
| **Uni-Dock** | https://github.com/dptech-corp/Uni-Dock | `v1.2.0` (GPU Vina-family batch docking) |
| **DSDP** (rigid) | https://github.com/PKUGaoGroup/DSDP | Compile CUDA binary and set `DSDP_BIN` |
| **DSDPFlex** (flexible side chains) | https://github.com/PKUGaoGroup/DSDPFlex | Compile CUDA binary (`sm_89` or your GPU arch) and set `DSDPFLEX_BIN` |
| **AvgFlow** (52M Reflow weights) | https://github.com/NVIDIA-Digital-Bio/avgflow | Download `avgflow_52m_reflow_ckpt.pkl` from NVIDIA NGC BioNeMo; expected SHA256 `1dd6f5052561fd83b2f8f4b1b51d5e8856c6008a7d42574da63086f515a606a3` |

For exact Conda environments and binary checksums, see [`env/TOOLCHAIN_VERSIONS.md`](./env/TOOLCHAIN_VERSIONS.md).
