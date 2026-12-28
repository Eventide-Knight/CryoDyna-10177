#!/bin/bash
#SBATCH --job-name=tb3_dock_avg
#SBATCH --partition=gpu1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/tmp/cryodyna_tb3_dock_avgflow_%j.out
#SBATCH --error=/tmp/cryodyna_tb3_dock_avgflow_%j.err

set -euo pipefail
# S3-01 Historical Slurm Write-Protection Guard (provenance-only by default)
CRYODYNA_ROOT="${CRYODYNA_ROOT:-$(pwd)}"
GUARD_PY="${GUARD_PY:-/usr/bin/python3.10}"
if [[ ! -x "${GUARD_PY}" ]]; then
    GUARD_PY="$(command -v python3 || command -v python)"
fi
if [[ "${ALLOW_HISTORICAL_SLURM_RUN:-0}" != "1" || -z "${SLURM_ISOLATED_OUT_DIR:-}" ]]; then
    echo "[CRYODYNA_WRITE_GUARD_BLOCKED] Historical Slurm script $(basename "$0") is provenance-only. Set ALLOW_HISTORICAL_SLURM_RUN=1 and a non-protected SLURM_ISOLATED_OUT_DIR to run." >&2
    exit 2
fi
cd "${CRYODYNA_ROOT}"
CRYODYNA_ROOT="$(pwd)"
LIG_OUT="${SLURM_ISOLATED_OUT_DIR}/ligands_avgflow"
FLEX_B2="${SLURM_ISOLATED_OUT_DIR}/docking_flex/avgflow/box2"
FLEX_B1="${SLURM_ISOLATED_OUT_DIR}/docking_flex/avgflow/box1"
MC_B2="${SLURM_ISOLATED_OUT_DIR}/docking_mcdock/avgflow/box2"
MC_B1="${SLURM_ISOLATED_OUT_DIR}/docking_mcdock/avgflow/box1"
"${GUARD_PY}" -B "${CRYODYNA_ROOT}/scripts/repro/paths.py" --repo-root "${CRYODYNA_ROOT}" --check-write \
    "${SLURM_ISOLATED_OUT_DIR}" "${LIG_OUT}" "${FLEX_B2}" "${FLEX_B1}" "${MC_B2}" "${MC_B1}" || exit 2

PY="${UNIDOCK_PY:-${CONDA_BASE:-$HOME/miniconda3}/envs/unidock_env/bin/python}"
OBABEL="${OBABEL_BIN:-${CONDA_BASE:-$HOME/miniconda3}/envs/unidock_env/bin/obabel}"
UNIDOCK="${UNIDOCK_BIN:-${CONDA_BASE:-$HOME/miniconda3}/envs/unidock_env/bin/unidock}"

echo "=== Host: $(hostname) | Date: $(date) ==="
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || true

echo "=== 1. Prep AvgFlow Flex & Rigid PDBQTs (isolated) ==="
"${PY}" scripts/trackb_step3_prep_ligands.py \
    --repo-root "${CRYODYNA_ROOT}" \
    --input-sdf 10177/trackb_step3/confgen_avgflow/avgflow_confs.sdf \
    --out-dir "${LIG_OUT}" \
    --obabel "${OBABEL}" \
    --workers 8 \
    --max-confs 5

echo "=== 2. Uni-Dock Flex (balance) Box 2 (10 frames, isolated) ==="
"${PY}" scripts/trackb_step3_run_unidock.py \
    --repo-root "${CRYODYNA_ROOT}" \
    --ligand-index "${LIG_OUT}/flex_index.txt" \
    --box box2 --mode flex --generator-tag avgflow \
    --search-mode balance --num-modes 3 --chunk-size 2500 \
    --out-dir "${FLEX_B2}" \
    --unidock "${UNIDOCK}"

echo "=== 3. Uni-Dock Flex (balance) Box 1 (10 frames, isolated) ==="
"${PY}" scripts/trackb_step3_run_unidock.py \
    --repo-root "${CRYODYNA_ROOT}" \
    --ligand-index "${LIG_OUT}/flex_index.txt" \
    --box box1 --mode flex --generator-tag avgflow \
    --search-mode balance --num-modes 3 --chunk-size 2500 \
    --out-dir "${FLEX_B1}" \
    --unidock "${UNIDOCK}"

echo "=== 4. Uni-Dock MCDOCK Rigid (fast, K=5) Box 2 (10 frames, isolated) ==="
"${PY}" scripts/trackb_step3_run_unidock.py \
    --repo-root "${CRYODYNA_ROOT}" \
    --ligand-index "${LIG_OUT}/rigid_index.txt" \
    --box box2 --mode mcdock_rigid --generator-tag avgflow \
    --search-mode fast --num-modes 1 --chunk-size 4000 \
    --out-dir "${MC_B2}" \
    --unidock "${UNIDOCK}"

echo "=== 5. Uni-Dock MCDOCK Rigid (fast, K=5) Box 1 (10 frames, isolated) ==="
"${PY}" scripts/trackb_step3_run_unidock.py \
    --repo-root "${CRYODYNA_ROOT}" \
    --ligand-index "${LIG_OUT}/rigid_index.txt" \
    --box box1 --mode mcdock_rigid --generator-tag avgflow \
    --search-mode fast --num-modes 1 --chunk-size 4000 \
    --out-dir "${MC_B1}" \
    --unidock "${UNIDOCK}"

echo "=== ALL AvgFlow 1B DOCKING DONE: $(date) ==="
