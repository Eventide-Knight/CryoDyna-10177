#!/bin/bash
#SBATCH --job-name=p3_s13_relax
#SBATCH --output=/tmp/cryodyna_p3_s13_relax_%A_%a.out
#SBATCH --error=/tmp/cryodyna_p3_s13_relax_%A_%a.err
#SBATCH --time=00:45:00
#SBATCH --mem=16G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu1
#SBATCH --array=0-11%6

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

OWNED_FF_DIR=""
cleanup_owned_ff() {
    if [[ -n "${OWNED_FF_DIR:-}" && "${OWNED_FF_DIR}" != "/" && -d "${OWNED_FF_DIR}" ]]; then
        rm -rf "${OWNED_FF_DIR}"
    fi
}
trap cleanup_owned_ff EXIT

if [[ -n "${GMX_LOCAL_FF_PARENT:-}" ]]; then
    "${GUARD_PY}" -B "${CRYODYNA_ROOT}/scripts/repro/paths.py" --repo-root "${CRYODYNA_ROOT}" --check-write \
        "${SLURM_ISOLATED_OUT_DIR}" \
        "${SLURM_ISOLATED_OUT_DIR}/logs" \
        "${SLURM_ISOLATED_OUT_DIR}/relaxed_pdbs" \
        "${SLURM_ISOLATED_OUT_DIR}/per_target" \
        "${SLURM_ISOLATED_OUT_DIR}/gmx_runs" \
        "${GMX_LOCAL_FF_PARENT}" \
        "${GMX_LOCAL_FF_PARENT}/charmm36-jul2021.ff" || exit 2
    mkdir -p "${GMX_LOCAL_FF_PARENT}"
    OWNED_FF_DIR="$(mktemp -d "${GMX_LOCAL_FF_PARENT}/p3_s13_ff_${SLURM_ARRAY_JOB_ID:-local}_${SLURM_ARRAY_TASK_ID:-0}.XXXXXX")"
else
    FF_TMP_ROOT="${TMPDIR:-/tmp}"
    "${GUARD_PY}" -B "${CRYODYNA_ROOT}/scripts/repro/paths.py" --repo-root "${CRYODYNA_ROOT}" --check-write \
        "${SLURM_ISOLATED_OUT_DIR}" \
        "${SLURM_ISOLATED_OUT_DIR}/logs" \
        "${SLURM_ISOLATED_OUT_DIR}/relaxed_pdbs" \
        "${SLURM_ISOLATED_OUT_DIR}/per_target" \
        "${SLURM_ISOLATED_OUT_DIR}/gmx_runs" \
        "${FF_TMP_ROOT}/p3_s13_ff_${SLURM_ARRAY_JOB_ID:-local}_${SLURM_ARRAY_TASK_ID:-0}" || exit 2
    OWNED_FF_DIR="$(mktemp -d "${FF_TMP_ROOT}/p3_s13_ff_${SLURM_ARRAY_JOB_ID:-local}_${SLURM_ARRAY_TASK_ID:-0}.XXXXXX")"
fi
OWNED_FF_DIR="$(cd "${OWNED_FF_DIR}" && pwd)"
LOCAL_FF_DIR="${OWNED_FF_DIR}"

mkdir -p "${SLURM_ISOLATED_OUT_DIR}/logs"

export OMP_NUM_THREADS=4
export GMX_SAFE_NTOMP=4
export GMX_SAFE_MAX_RETRIES=12

# Copy CHARMM36 force field into script-owned temporary subdir (never rm -rf caller's GMX_LOCAL_FF_PARENT)
cp -r "${CRYODYNA_ROOT}/10177/local_backmap_RKP_cg130_pc2/frame_01_cg2at/FINAL/charmm36-jul2021.ff" "${LOCAL_FF_DIR}/"
export GMX_LOCAL_FF_PARENT="${LOCAL_FF_DIR}"
PY_BIN="${CRYODYNA_PY:-${CONDA_BASE:-$HOME/miniconda3}/envs/cryodyna_5090/bin/python}"
"${PY_BIN}" scripts/phase3_step1_3_relax_worker.py \
    --repo-root "${CRYODYNA_ROOT}" \
    --out-dir "${SLURM_ISOLATED_OUT_DIR}" \
    --target-idx "${SLURM_ARRAY_TASK_ID:-0}" --ntomp 4
