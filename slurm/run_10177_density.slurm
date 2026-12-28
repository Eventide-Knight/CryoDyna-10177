#!/bin/bash
#SBATCH --job-name=10177_density
#SBATCH --output=/tmp/cryodyna_10177_density_%j.out
#SBATCH --error=/tmp/cryodyna_10177_density_%j.err
#SBATCH --time=12:00:00
#SBATCH --mem=32G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu1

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
# Extra guard for run_10177_density.slurm: explicitly check ALL isolated targets (density work, split PDB/MRC, FSC TXT & PNG)
DENSITY_WORK_ROOT="${SLURM_ISOLATED_OUT_DIR}/density_work"
SPLIT_WORK_DIR="${SLURM_ISOLATED_OUT_DIR}/split_pca"
FSC_OUT_DIR="${SLURM_ISOLATED_OUT_DIR}"
"${GUARD_PY}" -B "${CRYODYNA_ROOT}/scripts/repro/paths.py" --repo-root "${CRYODYNA_ROOT}" --check-write \
    "${SLURM_ISOLATED_OUT_DIR}" \
    "${DENSITY_WORK_ROOT}" \
    "${SPLIT_WORK_DIR}" \
    "${SPLIT_WORK_DIR}/pca-1.pdb" \
    "${SPLIT_WORK_DIR}/pca-1" \
    "${SPLIT_WORK_DIR}/pca-1/1.pdb" "${SPLIT_WORK_DIR}/pca-1/1.mrc" \
    "${SPLIT_WORK_DIR}/pca-1/4.pdb" "${SPLIT_WORK_DIR}/pca-1/4.mrc" \
    "${SPLIT_WORK_DIR}/pca-1/7.pdb" "${SPLIT_WORK_DIR}/pca-1/7.mrc" \
    "${SPLIT_WORK_DIR}/pca-1/10.pdb" "${SPLIT_WORK_DIR}/pca-1/10.mrc" \
    "${FSC_OUT_DIR}/fsc_pca-1.1.txt" "${FSC_OUT_DIR}/fsc_pca-1.1.png" \
    "${FSC_OUT_DIR}/fsc_pca-1.4.txt" "${FSC_OUT_DIR}/fsc_pca-1.4.png" \
    "${FSC_OUT_DIR}/fsc_pca-1.7.txt" "${FSC_OUT_DIR}/fsc_pca-1.7.png" \
    "${FSC_OUT_DIR}/fsc_pca-1.10.txt" "${FSC_OUT_DIR}/fsc_pca-1.10.png" || exit 2
if [[ -z "${CRYODYNA_PY:-}" ]]; then
    source "${CONDA_BASE:-$HOME/miniconda3}/etc/profile.d/conda.sh"
    conda activate cryodyna_5090
    CRYODYNA_PY="python"
fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=== Node & GPU Info ==="
hostname
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

mkdir -p "${DENSITY_WORK_ROOT}" "${SPLIT_WORK_DIR}"

echo "=== EMPIAR-10177 Volume Decoder Training (isolated under ${DENSITY_WORK_ROOT}) ==="
"${CRYODYNA_PY}" projects/train_density.py projects/density_configs/10177_local.py \
    --cfg-options work_dir_name="${DENSITY_WORK_ROOT}"

echo "=== Locate latest isolated density checkpoint dir ==="
DENSITY_WORK_DIR=$(ls -1dt "${DENSITY_WORK_ROOT}"/density_10177_local_* | head -n 1)
FINAL_DENSITY_DIR=$(ls -1d "${DENSITY_WORK_DIR}"/00[0-9][0-9]_* | sort | tail -n 1)
echo "DENSITY_WORK_DIR=${DENSITY_WORK_DIR}"
echo "FINAL_DENSITY_DIR=${FINAL_DENSITY_DIR}"

echo "=== Model-map FSC Verification (pca-1 frames 1, 4, 7, 10; isolated split & MRC) ==="
ATOM_FINAL_DIR="10177/atom_10177_local_0/0049_0048350"
cp "${ATOM_FINAL_DIR}/pca-1.pdb" "${SPLIT_WORK_DIR}/pca-1.pdb"
"${CRYODYNA_PY}" projects/split_pdb.py "${SPLIT_WORK_DIR}/pca-1.pdb"

EMAN2_BIN="${EMAN2_BIN:-${CONDA_BASE:-$HOME/miniconda3}/envs/eman2/bin}"
EMAN2_PY="${EMAN2_PY:-${EMAN2_BIN}/python}"

declare -A FRAME_TO_MRC=(
    [1]="vol_pca_1_000.mrc"
    [4]="vol_pca_1_003.mrc"
    [7]="vol_pca_1_006.mrc"
    [10]="vol_pca_1_009.mrc"
)

for idx in 1 4 7 10; do
    pdb_file="${SPLIT_WORK_DIR}/pca-1/${idx}.pdb"
    sim_mrc="${SPLIT_WORK_DIR}/pca-1/${idx}.mrc"
    vol_mrc="${FINAL_DENSITY_DIR}/${FRAME_TO_MRC[$idx]}"
    fsc_txt="${FSC_OUT_DIR}/fsc_pca-1.${idx}.txt"
    fsc_png="${FSC_OUT_DIR}/fsc_pca-1.${idx}.png"

    "${EMAN2_PY}" "${EMAN2_BIN}/e2pdb2mrc.py" "${pdb_file}" "${sim_mrc}" -A 1.6005 -B 256
    "${EMAN2_PY}" "${EMAN2_BIN}/e2proc3d.py" "${sim_mrc}" "${fsc_txt}" --calcfsc="${vol_mrc}"
    "${CRYODYNA_PY}" scripts/plot_fsc.py -i "${fsc_txt}" -o "${fsc_png}"
done

echo "=== EMPIAR-10177 Density & FSC Verification Finished ==="
