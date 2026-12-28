#!/bin/bash
#SBATCH --job-name=10177_lbm
#SBATCH --output=/tmp/cryodyna_10177_local_backmap_%j.out
#SBATCH --error=/tmp/cryodyna_10177_local_backmap_%j.err
#SBATCH --time=03:00:00
#SBATCH --mem=24G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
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
WORK_DIR="${SLURM_ISOLATED_OUT_DIR}"
"${GUARD_PY}" -B "${CRYODYNA_ROOT}/scripts/repro/paths.py" --repo-root "${CRYODYNA_ROOT}" --check-write \
    "${WORK_DIR}" \
    "${WORK_DIR}/segment_map.json" \
    "${WORK_DIR}/allatom_clean" \
    "${WORK_DIR}/core_RKP_allatom_ensemble.pdb" \
    "${WORK_DIR}/backmap_verification_report.json" || exit 2
if [[ -n "${GMX_BIN_DIR:-}" ]]; then export PATH="${GMX_BIN_DIR}:$PATH"; fi
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=4
export GMX_SAFE_NTOMP=4
export GMX_SAFE_MAX_RETRIES=12
if [[ -z "${CRYODYNA_PY:-}" ]]; then
    source "${CONDA_BASE:-$HOME/miniconda3}/etc/profile.d/conda.sh"
    conda activate cryodyna_5090
    CRYODYNA_PY="python"
fi

INPUT_PDB=${INPUT_PDB:-10177/resume_0/0049_0048350/pca-2.pdb}
CG2AT_PY="${CG2AT_PY:-${HOME}/tools/CG2AT2-Backward/database/bin/cg2at_backward.py}"
GMX_SAFE="${CRYODYNA_ROOT}/scripts/gmx_safe.sh"
GMX_CMD="${GMX_BIN:-gmx}"
# Serial per-chain execution + gmx_safe.sh (-ntmpi 1 -ntomp 4 -nb cpu -pin off + segfault retry)
CG2AT_PROCS=1

echo "=== Node & Tool Info ==="
hostname
which "${GMX_CMD}" || true
"${GMX_CMD}" --version | head -n 3 || true
echo "INPUT_PDB=${INPUT_PDB}"
echo "WORK_DIR=${WORK_DIR}"
echo "GMX_SAFE=${GMX_SAFE}, OMP_NUM_THREADS=${OMP_NUM_THREADS}, GMX_SAFE_NTOMP=${GMX_SAFE_NTOMP}, CG2AT_PROCS=${CG2AT_PROCS}"

echo "=== Step 4.1: Extract Core Region (Chains K, P, R) ==="
"${CRYODYNA_PY}" scripts/extract_core_cg_frames.py \
    --repo-root "${CRYODYNA_ROOT}" \
    --input_pdb "${INPUT_PDB}" \
    --out_dir "${WORK_DIR}" \
    --chains K P R

echo "=== Step 4.2: Run CG2AT2-Backward Local Backmapping per Frame ==="
for cg_pdb in "${WORK_DIR}"/frame_*_core_cg.pdb; do
    base=$(basename "${cg_pdb}" _core_cg.pdb)
    out_loc="${WORK_DIR}/${base}_cg2at"
    box_pdb="${WORK_DIR}/${base}_box.pdb"

    "${GUARD_PY}" -B "${CRYODYNA_ROOT}/scripts/repro/paths.py" --repo-root "${CRYODYNA_ROOT}" --check-write \
        "${out_loc}" "${box_pdb}" "${out_loc}/FINAL" "${out_loc}/FINAL/final_cg2at_de_novo_fixed.pdb" || exit 2

    if [[ -f "${out_loc}/FINAL/final_cg2at_de_novo_fixed.pdb" || -f "${out_loc}/FINAL/final_cg2at_de_novo.pdb" ]]; then
        echo "[SKIP] ${base} already backmapped."
        continue
    fi

    echo "--- Processing ${base} ($(date '+%H:%M:%S')) ---"
    rm -rf "${out_loc}" "${box_pdb}"
    "${GMX_CMD}" editconf -f "${cg_pdb}" -o "${box_pdb}" -d 1.0 -bt cubic

    if ! "${CRYODYNA_PY}" "${CG2AT_PY}" \
        -c "${box_pdb}" \
        -w tip3p \
        -fg martini_2-2_charmm36_Jul2021 \
        -ff charmm36-jul2021 \
        -o de_novo \
        -loc "${out_loc}" \
        -gmx "${GMX_SAFE}" \
        -silent \
        -rna_ff charmm36 \
        -ncpus "${CG2AT_PROCS}"; then
        # CG2AT2 occasionally raises in post-NVT at_mod_p.write_RMSD() when two
        # segment termini drift close, even though FINAL/final_cg2at_de_novo.pdb
        # has already been completely generated.
        if [[ -s "${out_loc}/FINAL/final_cg2at_de_novo.pdb" ]]; then
            echo "[WARN] ${base} exited non-zero in post-processing, but FINAL/final_cg2at_de_novo.pdb exists; continuing."
        else
            echo "[ERROR] ${base} failed. Preserving ${out_loc} for diagnostics."
            exit 1
        fi
    fi

    if [[ -f "${out_loc}/MERGED/checked_ringed_lipid_de_novo.pdb" && -f "${out_loc}/MERGED/NVT/merged_cg2at_de_novo_nvt.tpr" ]]; then
        mkdir -p "${out_loc}/FINAL"
        printf "1\n1\n0\n" | "${GMX_CMD}" trjconv \
            -f "${out_loc}/MERGED/checked_ringed_lipid_de_novo.pdb" \
            -s "${out_loc}/MERGED/NVT/merged_cg2at_de_novo_nvt.tpr" \
            -o "${out_loc}/FINAL/final_cg2at_de_novo_fixed.pdb" \
            -pbc cluster -center || true
    fi

    rm -f "${box_pdb}"
done

echo "=== Step 4.3: Verify & Restore 6CM9 Chain/Residue IDs ==="
"${CRYODYNA_PY}" scripts/verify_backmap_10177.py --repo-root "${CRYODYNA_ROOT}" --work_dir "${WORK_DIR}"

echo "=== EMPIAR-10177 Local Backmapping Finished ==="
