#!/bin/bash
#SBATCH --partition=gpu2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=/tmp/cryodyna_tb3_ud_%x_%j.out
#SBATCH --error=/tmp/cryodyna_tb3_ud_%x_%j.err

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
GEN="$1"          # rdkit or avgflow
MODE="$2"         # flex or mcdock_rigid
BOX_LIST="$3"     # box1, box2, or box1+box2
SEARCH_MODE="$4"  # balance or fast
NUM_MODES="$5"    # 3 or 1
CHUNK_SIZE="$6"   # 2500 or 4000

if [ "$MODE" = "flex" ]; then
    LIG_IDX="10177/trackb_step3/ligands_${GEN}/flex_index.txt"
    OUT_BASE="${SLURM_ISOLATED_OUT_DIR}/docking_flex/${GEN}"
else
    LIG_IDX="10177/trackb_step3/ligands_${GEN}/rigid_index.txt"
    OUT_BASE="${SLURM_ISOLATED_OUT_DIR}/docking_mcdock/${GEN}"
fi

IFS='+' read -ra BOXES <<< "$BOX_LIST"
CHECK_TARGETS=("${SLURM_ISOLATED_OUT_DIR}" "${OUT_BASE}")
for BOX in "${BOXES[@]}"; do
    CHECK_TARGETS+=("${OUT_BASE}/${BOX}")
done
"${GUARD_PY}" -B "${CRYODYNA_ROOT}/scripts/repro/paths.py" --repo-root "${CRYODYNA_ROOT}" --check-write "${CHECK_TARGETS[@]}" || exit 2

PY="${UNIDOCK_PY:-${CONDA_BASE:-$HOME/miniconda3}/envs/unidock_env/bin/python}"
UNIDOCK="${UNIDOCK_BIN:-${CONDA_BASE:-$HOME/miniconda3}/envs/unidock_env/bin/unidock}"

echo "=== Host: $(hostname) | Date: $(date) | GEN=$GEN MODE=$MODE BOXES=$BOX_LIST ==="
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || true

for BOX in "${BOXES[@]}"; do
    echo "=== Running $GEN | $MODE | $BOX (isolated) ==="
    "${PY}" scripts/trackb_step3_run_unidock.py \
        --repo-root "${CRYODYNA_ROOT}" \
        --ligand-index "$LIG_IDX" \
        --box "$BOX" \
        --mode "$MODE" \
        --generator-tag "$GEN" \
        --search-mode "$SEARCH_MODE" \
        --num-modes "$NUM_MODES" \
        --chunk-size "$CHUNK_SIZE" \
        --out-dir "${OUT_BASE}/${BOX}" \
        --unidock "$UNIDOCK"
done

echo "=== DONE: $(date) ==="
