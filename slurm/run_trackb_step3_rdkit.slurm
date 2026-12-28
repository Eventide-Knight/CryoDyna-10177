#!/bin/bash
#SBATCH --job-name=tb3_rdkit
#SBATCH --partition=gpu1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/tmp/cryodyna_tb3_rdkit_%j.out
#SBATCH --error=/tmp/cryodyna_tb3_rdkit_%j.err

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
OUT_DIR="${SLURM_ISOLATED_OUT_DIR}/confgen_rdkit"
LOGS_DIR="${SLURM_ISOLATED_OUT_DIR}/logs"
"${GUARD_PY}" -B "${CRYODYNA_ROOT}/scripts/repro/paths.py" --repo-root "${CRYODYNA_ROOT}" --check-write \
    "${SLURM_ISOLATED_OUT_DIR}" "${LOGS_DIR}" "${OUT_DIR}" || exit 2

mkdir -p "${LOGS_DIR}"

echo "=== Host: $(hostname) | Date: $(date) ==="
PY_BIN="${TRACKB_PY:-${CONDA_BASE:-$HOME/miniconda3}/envs/trackb_chem/bin/python}"
"${PY_BIN}" scripts/trackb_step3_confgen_rdkit.py \
    --repo-root "${CRYODYNA_ROOT}" \
    --input-csv 10177/trackb_prep/libraries/clean/tier1_master_clean.csv \
    --out-dir "${OUT_DIR}" \
    --num-confs 5 \
    --workers 8 \
    --seed 2026
echo "=== Done: $(date) ==="
