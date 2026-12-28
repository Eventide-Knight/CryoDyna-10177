#!/bin/bash
#SBATCH --job-name=10177_cg_res
#SBATCH --output=/tmp/cryodyna_10177_cg_resume_%j.out
#SBATCH --error=/tmp/cryodyna_10177_cg_resume_%j.err
#SBATCH --time=08:00:00
#SBATCH --mem=48G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu3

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
    "${SLURM_ISOLATED_OUT_DIR}/cg_resume" || exit 2
if [[ -z "${CRYODYNA_PY:-}" ]]; then
    source "${CONDA_BASE:-$HOME/miniconda3}/etc/profile.d/conda.sh"
    conda activate cryodyna_5090
    CRYODYNA_PY="python"
fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=== Node & GPU Info ==="
hostname
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

echo "=== EMPIAR-10177 Bead-level Warm-Start Resume (+50 epochs from epoch 79, isolated) ==="
"${CRYODYNA_PY}" projects/train_cg.py projects/cg_configs/10177_local_resume.py \
    --cfg-options work_dir_name="${SLURM_ISOLATED_OUT_DIR}/cg_resume"

echo "=== EMPIAR-10177 Bead-level Resume Finished ==="
