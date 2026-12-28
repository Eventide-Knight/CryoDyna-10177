#!/usr/bin/env bash
#SBATCH --job-name=relax10177
#SBATCH --time=01:00:00
#SBATCH --mem=12G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --output=relax-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the relax directory}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS=1
target="${1:-frame_02}"
"${PYTHON:-python}" -B run.py run --ff "${FF:?Set FF to the force field directory}" \
  --target "$target" --ntomp "$OMP_NUM_THREADS" --out "results/$target-${SLURM_JOB_ID:?}"
