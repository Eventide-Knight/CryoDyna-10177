#!/bin/bash
#SBATCH --job-name=10177_cg_smoke
#SBATCH --output=/tmp/cryodyna_10177_cg_smoke_%j.out
#SBATCH --error=/tmp/cryodyna_10177_cg_smoke_%j.err
#SBATCH --time=00:20:00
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
    "${SLURM_ISOLATED_OUT_DIR}/cg_smoke" || exit 2
if [[ -z "${CRYODYNA_PY:-}" ]]; then
    source "${CONDA_BASE:-$HOME/miniconda3}/etc/profile.d/conda.sh"
    conda activate cryodyna_5090
    CRYODYNA_PY="python"
fi

echo "=== Node & GPU Info ==="
hostname
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

MEM_LOG="/tmp/cg_smoke_mem_${SLURM_JOB_ID:-local}.log"
rm -f "${MEM_LOG}"

echo "=== EMPIAR-10177 Bead-level Smoke Test (train 10 batches + val 5 batches, isolated) ==="
"${CRYODYNA_PY}" projects/train_cg.py projects/cg_configs/10177_smoke.py \
    --cfg-options work_dir_name="${SLURM_ISOLATED_OUT_DIR}/cg_smoke" &
PY_PID=$!

while kill -0 "${PY_PID}" 2>/dev/null; do
    nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv,noheader,nounits >> "${MEM_LOG}" 2>/dev/null || true
    sleep 1
done

wait "${PY_PID}"

echo "=== Peak Process GPU Memory (MiB) ==="
if [ -s "${MEM_LOG}" ]; then
    awk -F',' '{gsub(/ /, "", $2); if ($2+0 > max) max=$2+0} END {print "Peak process GPU memory:", max, "MiB"}' "${MEM_LOG}"
else
    echo "No GPU process memory sample captured"
fi
rm -f "${MEM_LOG}"
echo "=== Bead-level Smoke Test Finished ==="
