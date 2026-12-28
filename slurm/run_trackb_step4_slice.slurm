#!/bin/bash
#SBATCH --job-name=tb4_dock
#SBATCH --partition=gpu1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=/tmp/cryodyna_tb4_%x_%j.out
#SBATCH --error=/tmp/cryodyna_tb4_%x_%j.err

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
"${GUARD_PY}" -B "${CRYODYNA_ROOT}/scripts/repro/paths.py" --repo-root "${CRYODYNA_ROOT}" --check-write \
    "${SLURM_ISOLATED_OUT_DIR}" \
    "${SLURM_ISOLATED_OUT_DIR}/${STEP4_ARM:-arm}" || exit 2

echo "=== Host: $(hostname) | Job: ${SLURM_JOB_ID:-local} | Arm: ${STEP4_ARM} | Mode: ${STEP4_MODE} ==="
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv || true

PY_BIN="${TRACKB_PY:-${CONDA_BASE:-$HOME/miniconda3}/envs/trackb_chem/bin/python}"
"${PY_BIN}" scripts/trackb_step4_run_docking.py \
  --repo-root "${CRYODYNA_ROOT}" \
  --mode "${STEP4_MODE}" \
  --box "${STEP4_BOX}" \
  --arm "${STEP4_ARM}" \
  --frames ${STEP4_FRAMES} \
  --manifests ${STEP4_MANIFESTS} \
  --out-root "${SLURM_ISOLATED_OUT_DIR}" \
  --exhaustiveness 384 \
  --search-depth 40 \
  --top-n 3 \
  --workers "${STEP4_WORKERS:-2}" \
  --batch-size 60 \
  --resume
