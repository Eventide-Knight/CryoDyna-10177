#!/bin/bash
#SBATCH --job-name=10177_min
#SBATCH --output=/tmp/cryodyna_10177_min_%j.out
#SBATCH --error=/tmp/cryodyna_10177_min_%j.err
#SBATCH --time=00:30:00
#SBATCH --mem=16G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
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
MIN_OUT_DIR="${SLURM_ISOLATED_OUT_DIR}"
"${GUARD_PY}" -B "${CRYODYNA_ROOT}/scripts/repro/paths.py" --repo-root "${CRYODYNA_ROOT}" --check-write \
    "${MIN_OUT_DIR}" \
    "${MIN_OUT_DIR}/min.pdb" \
    "${MIN_OUT_DIR}/min.gro" \
    "${MIN_OUT_DIR}/min.log" \
    "${MIN_OUT_DIR}/min.edr" \
    "${MIN_OUT_DIR}/min.trr" || exit 2

mkdir -p "${MIN_OUT_DIR}"

echo "=== Node Info ==="
hostname

echo "=== EMPIAR-10177 MARTINI Energy Minimization (isolated under ${MIN_OUT_DIR}) ==="
"${GMX_BIN:-gmx}" mdrun \
  -v -ntmpi 1 -ntomp 8 -nb cpu \
  -s "${CRYODYNA_ROOT}/projects/struct_prior/10177/MIN/min.tpr" \
  -deffnm "${MIN_OUT_DIR}/min" \
  -c "${MIN_OUT_DIR}/min.pdb"

echo "=== Minimization Finished ==="
