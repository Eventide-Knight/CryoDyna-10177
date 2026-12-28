# Toolchain Versions & External Binary Checksums

All five Conda environment exports in `env/` strip machine-specific `prefix:` lines (**9 YAML files total**: 5 full `--no-builds` `*.yml` + 4 minimal `--from-history` `*.from_history.yml`). `DSDP` only ships full `DSDP.yml` because `conda env export --from-history` fails upstream on `tzdata`.

## 1. Conda Environments (`env/*.yml`)

| Environment | Full (`--no-builds`) | Minimal (`--from-history`) | Primary Role |
| --- | --- | --- | --- |
| `cryodyna_5090` | [`cryodyna_5090.yml`](./cryodyna_5090.yml) | [`cryodyna_5090.from_history.yml`](./cryodyna_5090.from_history.yml) | CryoDyna PyTorch/CUDA training, biotite/mrcfile/scipy structural analysis |
| `trackb_chem` | [`trackb_chem.yml`](./trackb_chem.yml) | [`trackb_chem.from_history.yml`](./trackb_chem.from_history.yml) | RDKit library cleaning, ETKDGv3 conformer generation, Track B/Phase 3 analysis |
| `unidock_env` | [`unidock_env.yml`](./unidock_env.yml) | [`unidock_env.from_history.yml`](./unidock_env.from_history.yml) | `Uni-Dock v1.2.0` GPU batch docking & OpenBabel (`obabel`) PDBQT conversion |
| `avgflow_env` | [`avgflow_env.yml`](./avgflow_env.yml) | [`avgflow_env.from_history.yml`](./avgflow_env.from_history.yml) | AvgFlow 52M Reflow JAX/Flax multi-conformer generation |
| `DSDP` | [`DSDP.yml`](./DSDP.yml) | *N/A (use `DSDP.yml`)* | OpenBabel fallback & DSDP support environment |

## 2. External Binaries & Model Weights (Not Bundled)

Large external weights and compiled binaries are configured via [`env/paths.env.example`](./paths.env.example). See [`../EXTERNAL_RESOURCES.md`](../EXTERNAL_RESOURCES.md) for download URLs.

| Component | Version / Build Notes | Override Env Var | Reference SHA256 |
| --- | --- | --- | --- |
| System Python | `Python 3.10.12` (stdlib-only audit & `reproduce.py`) | `GUARD_PY` | system package |
| GROMACS | `2026.0` (mixed precision, thread_mpi, OpenMP, CUDA, AVX_512, fftw-3.3.10) | `GMX_BIN` / `REAL_GMX` | `41b1d4a1ed186abe7d32455e4a184a700b0c474a03b885b442e307c972ea8092` |
| Uni-Dock | `v1.2.0` (GPU Vina batch engine) | `UNIDOCK_BIN` | `1b60e45ffae29c18fd97211c15f9ff777e55cd4204609ae1e33ef2d91f919328` |
| DSDP (Rigid) | Compiled CUDA binary (Vina scoring family) | `DSDP_BIN` | `a2cf2510b7d781d14305080aa4b494cec6cbbb653bf80cdde82b9cada469ca2` |
| DSDPFlex | Compiled CUDA binary (`sm_89`, Vina scoring family) | `DSDPFLEX_BIN` | `17b16f42592f0a7ed578a915033104466059e22fa268c80b65d5771c14e24e07` |
| AvgFlow 52M Reflow Checkpoint | NVIDIA NGC BioNeMo AvgFlow 52M DiT Reflow weights | `AVGFLOW_CKPT` | `1dd6f5052561fd83b2f8f4b1b51d5e8856c6008a7d42574da63086f515a606a3` |
| EMAN2 | `e2pdb2mrc.py`, `e2proc3d.py` | `EMAN2_BIN` | Conda env |
| CG2AT2-Backward | MARTINI-to-CHARMM36m backmapping pipeline | `CG2AT_PY` | external git repo |
| CHARMM36 Force Field | `charmm36-jul2021.ff` (62 files pinned via Git commit `86679fe`) | `FF` / `GMX_LOCAL_FF_PARENT` | external git repo |
