#!/bin/bash
#SBATCH --job-name=p3_s22_ctrl
#SBATCH --partition=gpu2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --array=0-3
#SBATCH --output=/tmp/cryodyna_p3_s22_ctrl_%A_%a.out
#SBATCH --error=/tmp/cryodyna_p3_s22_ctrl_%A_%a.err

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
LOGS_DIR="${SLURM_ISOLATED_OUT_DIR}/logs"
DEBUG_DIR="${SLURM_ISOLATED_OUT_DIR}/debug_probe"
OUT_ROOT="${SLURM_ISOLATED_OUT_DIR}/docking"
"${GUARD_PY}" -B "${CRYODYNA_ROOT}/scripts/repro/paths.py" --repo-root "${CRYODYNA_ROOT}" --check-write \
    "${SLURM_ISOLATED_OUT_DIR}" \
    "${LOGS_DIR}" \
    "${DEBUG_DIR}" \
    "${DEBUG_DIR}/dsdpflex_debug_probe.json" \
    "${OUT_ROOT}" || exit 2

mkdir -p "${LOGS_DIR}" "${DEBUG_DIR}" "${OUT_ROOT}"

PY="${TRACKB_PY:-${CONDA_BASE:-$HOME/miniconda3}/envs/trackb_chem/bin/python}"
REC_CFG=10177/phase3/step2_2/relaxed_control/relaxed_receptor_configs.json
LIG_DIR=10177/trackb_step4/ligands/pdbqt
B1_PRIM=10177/trackb_step4/ligands/manifest_box1_primary.csv
B1_NEG=10177/trackb_step4/ligands/manifest_box1_aux_neg_ctrl.csv
B2_PRIM=10177/trackb_step4/ligands/manifest_box2_primary.csv

echo "=== Host: $(hostname) | GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo none) | Task: ${SLURM_ARRAY_TASK_ID:-0} ==="

if [ "${SLURM_ARRAY_TASK_ID:-0}" -eq 0 ]; then
    echo ">>> Running DSDPFlex --debug / --rescore / --rank_ligand_only formula calibration (isolated)..."
    "${PY}" scripts/phase3_step2_2_probe_dsdpflex_debug.py \
        --repo-root "${CRYODYNA_ROOT}" \
        --out-json "${DEBUG_DIR}/dsdpflex_debug_probe.json"

    echo ">>> Running Relaxed Box 2 Rigid DSDP (6 targets x 129 mols = 774 tasks)..."
    "${PY}" scripts/trackb_step4_run_docking.py \
        --repo-root "${CRYODYNA_ROOT}" \
        --mode rigid --box box2 --arm box2_rigid \
        --frames 6CM9_ref frame_02 frame_03 frame_04 frame_09 frame_09_preNVT \
        --manifests "${B2_PRIM}" \
        --ligand-dir "${LIG_DIR}" \
        --receptor-config "${REC_CFG}" \
        --out-root "${OUT_ROOT}" \
        --workers 2 --resume

elif [ "${SLURM_ARRAY_TASK_ID}" -eq 1 ]; then
    echo ">>> Running Relaxed Box 2 W113 DSDPFlex (6 targets x 129 mols = 774 tasks)..."
    "${PY}" scripts/trackb_step4_run_docking.py \
        --repo-root "${CRYODYNA_ROOT}" \
        --mode flex --box box2 --arm box2_w113 \
        --frames 6CM9_ref frame_02 frame_03 frame_04 frame_09 frame_09_preNVT \
        --manifests "${B2_PRIM}" \
        --ligand-dir "${LIG_DIR}" \
        --receptor-config "${REC_CFG}" \
        --out-root "${OUT_ROOT}" \
        --batch-size 65 --resume

elif [ "${SLURM_ARRAY_TASK_ID}" -eq 2 ]; then
    echo ">>> Running Relaxed Box 1 Rigid DSDP (4 targets x 318 mols = 1,272 tasks)..."
    "${PY}" scripts/trackb_step4_run_docking.py \
        --repo-root "${CRYODYNA_ROOT}" \
        --mode rigid --box box1 --arm box1_rigid \
        --frames 6CM9_ref frame_02 frame_03 frame_04 \
        --manifests "${B1_PRIM}" "${B1_NEG}" \
        --ligand-dir "${LIG_DIR}" \
        --receptor-config "${REC_CFG}" \
        --out-root "${OUT_ROOT}" \
        --workers 2 --resume

elif [ "${SLURM_ARRAY_TASK_ID}" -eq 3 ]; then
    echo ">>> Running Relaxed Box 1 Flex5 DSDPFlex (4 targets x 318 mols = 1,272 tasks)..."
    "${PY}" scripts/trackb_step4_run_docking.py \
        --repo-root "${CRYODYNA_ROOT}" \
        --mode flex --box box1 --arm box1_flex5 \
        --frames 6CM9_ref frame_02 frame_03 frame_04 \
        --manifests "${B1_PRIM}" "${B1_NEG}" \
        --ligand-dir "${LIG_DIR}" \
        --receptor-config "${REC_CFG}" \
        --out-root "${OUT_ROOT}" \
        --batch-size 64 --resume
fi

echo "=== Task ${SLURM_ARRAY_TASK_ID:-0} DONE ==="
