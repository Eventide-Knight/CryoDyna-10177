#!/bin/bash
#SBATCH --job-name=tb3_ud_smoke
#SBATCH --partition=gpu1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=/tmp/cryodyna_tb3_ud_smoke_%j.out
#SBATCH --error=/tmp/cryodyna_tb3_ud_smoke_%j.err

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
SMOKE_DIR="${SLURM_ISOLATED_OUT_DIR}/smoke_unidock"
export SMOKE_DIR
"${GUARD_PY}" -B "${CRYODYNA_ROOT}/scripts/repro/paths.py" --repo-root "${CRYODYNA_ROOT}" --check-write \
    "${SLURM_ISOLATED_OUT_DIR}" \
    "${SMOKE_DIR}" \
    "${SMOKE_DIR}/lig_flex" \
    "${SMOKE_DIR}/lig_rigid" \
    "${SMOKE_DIR}/out_flex" \
    "${SMOKE_DIR}/out_rigid" \
    "${SMOKE_DIR}/out_local" \
    "${SMOKE_DIR}/flex_index.txt" \
    "${SMOKE_DIR}/rigid_index.txt" || exit 2

UNIDOCK="${UNIDOCK_BIN:-${CONDA_BASE:-$HOME/miniconda3}/envs/unidock_env/bin/unidock}"
OBABEL="${OBABEL_BIN:-${CONDA_BASE:-$HOME/miniconda3}/envs/unidock_env/bin/obabel}"
PY="${UNIDOCK_PY:-${CONDA_BASE:-$HOME/miniconda3}/envs/unidock_env/bin/python}"
export OBABEL

mkdir -p "$SMOKE_DIR/lig_flex" "$SMOKE_DIR/lig_rigid" "$SMOKE_DIR/out_flex" "$SMOKE_DIR/out_rigid" "$SMOKE_DIR/out_local"

echo "=== GPU Info ==="
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || true

echo "=== Generate 3D conformers + flex/rigid PDBQTs for 5 probes (isolated under ${SMOKE_DIR}) ==="
"${PY}" - << 'EOF'
import os, subprocess, sys
from pathlib import Path
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem

sys.path.insert(0, str(Path(os.environ.get("CRYODYNA_ROOT", os.getcwd())) / "scripts/repro"))
from paths import enforce_safe_write_targets

df = pd.read_csv("10177/trackb_prep/probes/clean/probes_verified_clean.csv")
smoke = Path(os.environ["SMOKE_DIR"])
enforce_safe_write_targets([smoke, smoke / "lig_flex", smoke / "lig_rigid", smoke / "flex_index.txt", smoke / "rigid_index.txt"])
obabel = os.environ.get("OBABEL", os.path.expanduser("~/miniconda3/envs/unidock_env/bin/obabel"))

flex_list = []
rigid_list = []
for _, row in df.iterrows():
    mid = row["mol_id"]
    mol = Chem.AddHs(Chem.MolFromSmiles(row["canonical_smiles"]))
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    params.useMacrocycleTorsions = True
    AllChem.EmbedMolecule(mol, params)
    AllChem.MMFFOptimizeMolecule(mol)
    mol.SetProp("_Name", mid)
    sdf_p = smoke / f"{mid}.sdf"
    w = Chem.SDWriter(str(sdf_p))
    w.write(mol)
    w.close()

    flex_p = smoke / "lig_flex" / f"{mid}.pdbqt"
    rigid_p = smoke / "lig_rigid" / f"{mid}.pdbqt"
    subprocess.run([obabel, "-isdf", str(sdf_p), "-opdbqt", "-O", str(flex_p), "--partialcharge", "gasteiger"], check=True, capture_output=True)
    # Rigid conformer PDBQT: -xr removes rotatable branches (TORSDOF 0) -> pure 6-DoF rigid docking!
    subprocess.run([obabel, "-isdf", str(sdf_p), "-opdbqt", "-O", str(rigid_p), "-xr", "--partialcharge", "gasteiger"], check=True, capture_output=True)
    # Ensure ROOT / ENDROOT / TORSDOF 0 wrapper for Uni-Dock ligand parser
    txt = rigid_p.read_text().splitlines()
    atom_lines = [l for l in txt if l.startswith(("ATOM", "HETATM"))]
    rigid_p.write_text("REMARK  Name = " + mid + "\nROOT\n" + "\n".join(atom_lines) + "\nENDROOT\nTORSDOF 0\n")
    flex_list.append(str(flex_p))
    rigid_list.append(str(rigid_p))

(smoke / "flex_index.txt").write_text("\n".join(flex_list) + "\n")
(smoke / "rigid_index.txt").write_text("\n".join(rigid_list) + "\n")
print("Prepared", len(flex_list), "flex and rigid probe PDBQTs")
EOF

REC=10177/trackb_step3/receptors/pdbqt/frame_05_core_RKP.pdbqt
# Frame 05 Box 2 center: (-14.387, 32.530, 19.394), size 20x20x20
echo "=== Test 1: Uni-Dock Flex GPU Batch (Box 2, Frame 05) ==="
$UNIDOCK \
    --receptor "$REC" \
    --ligand_index "$SMOKE_DIR/flex_index.txt" \
    --center_x -14.387 --center_y 32.530 --center_z 19.394 \
    --size_x 20.0 --size_y 20.0 --size_z 20.0 \
    --scoring vina \
    --search_mode balance \
    --num_modes 3 \
    --seed 2026 \
    --dir "$SMOKE_DIR/out_flex"

echo "=== Test 2: Uni-Dock Rigid Conformer (MCDOCK Stage 1) ==="
$UNIDOCK \
    --receptor "$REC" \
    --ligand_index "$SMOKE_DIR/rigid_index.txt" \
    --center_x -14.387 --center_y 32.530 --center_z 19.394 \
    --size_x 20.0 --size_y 20.0 --size_z 20.0 \
    --scoring vina \
    --search_mode fast \
    --num_modes 1 \
    --seed 2026 \
    --dir "$SMOKE_DIR/out_rigid"

echo "=== Summary of Flex Results ==="
grep -H "REMARK VINA RESULT" "$SMOKE_DIR"/out_flex/*_out.pdbqt | head -n 20
echo "=== Summary of Rigid Results ==="
grep -H "REMARK VINA RESULT" "$SMOKE_DIR"/out_rigid/*_out.pdbqt | head -n 20
echo "=== DONE ==="
