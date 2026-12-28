#!/bin/bash
#SBATCH --job-name=p3_s22_fix
#SBATCH --partition=gpu2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=/tmp/cryodyna_p3_s22_fix_%j.out
#SBATCH --error=/tmp/cryodyna_p3_s22_fix_%j.err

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
OUT_ROOT="${SLURM_ISOLATED_OUT_DIR}/docking"
NONORM_DIR="${SLURM_ISOLATED_OUT_DIR}/nonorm_ablation"
export NONORM_DIR
"${GUARD_PY}" -B "${CRYODYNA_ROOT}/scripts/repro/paths.py" --repo-root "${CRYODYNA_ROOT}" --check-write \
    "${SLURM_ISOLATED_OUT_DIR}" \
    "${OUT_ROOT}" \
    "${NONORM_DIR}" \
    "${NONORM_DIR}/nonorm_ablation_scores.csv" || exit 2

PY="${TRACKB_PY:-${CONDA_BASE:-$HOME/miniconda3}/envs/trackb_chem/bin/python}"
REC_CFG=10177/phase3/step2_2/relaxed_control/relaxed_receptor_configs.json
LIG_DIR=10177/trackb_step4/ligands/pdbqt
B1_PRIM=10177/trackb_step4/ligands/manifest_box1_primary.csv
B1_NEG=10177/trackb_step4/ligands/manifest_box1_aux_neg_ctrl.csv
B2_PRIM=10177/trackb_step4/ligands/manifest_box2_primary.csv

echo ">>> Patching the 3 timed-out rigid DSDP tasks with --workers 1 --resume (isolated)..."
"${PY}" scripts/trackb_step4_run_docking.py \
    --repo-root "${CRYODYNA_ROOT}" \
    --mode rigid --box box1 --arm box1_rigid \
    --frames 6CM9_ref \
    --manifests "${B1_PRIM}" "${B1_NEG}" \
    --ligand-dir "${LIG_DIR}" --receptor-config "${REC_CFG}" --out-root "${OUT_ROOT}" \
    --workers 1 --resume

"${PY}" scripts/trackb_step4_run_docking.py \
    --repo-root "${CRYODYNA_ROOT}" \
    --mode rigid --box box2 --arm box2_rigid \
    --frames 6CM9_ref frame_09 \
    --manifests "${B2_PRIM}" \
    --ligand-dir "${LIG_DIR}" --receptor-config "${REC_CFG}" --out-root "${OUT_ROOT}" \
    --workers 1 --resume

echo ">>> Running --no_norm ablation on 10 PCB + 20 Top hits (isolated under ${NONORM_DIR})..."
"${PY}" - <<'PYEOF'
import json, os, subprocess, sys, time
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(os.environ.get("CRYODYNA_ROOT", os.getcwd())) / "scripts/repro"))
from paths import enforce_safe_write_targets

BIN = os.environ.get("DSDPFLEX_BIN", str(Path.home() / "trackb_tools/DSDPFlex/bin/DSDPflex"))
out_dir = Path(os.environ["NONORM_DIR"])
enforce_safe_write_targets([out_dir, out_dir / "nonorm_ablation_scores.csv"])
out_dir.mkdir(parents=True, exist_ok=True)

pcb_ids = [
    "IPPIDB_1925", "IPPIDB_1920", "IPPIDB_1926", "IPPIDB_1924", "IPPIDB_1919",
    "IPPIDB_1921", "EDRUG3D_0392", "IPPIDB_1940", "IPPIDB_1942", "IPPIDB_1935",
]
top20 = pd.read_csv("10177/trackb_step4/analysis/step4_box1_top50_refined_3d.csv")["mol_id"].head(20).tolist()
mols = list(dict.fromkeys(pcb_ids + top20))

leg_cfg = json.load(open("10177/trackb_step4/receptors/step4_receptor_configs.json"))
rel_cfg = json.load(open("10177/phase3/step2_2/relaxed_control/relaxed_receptor_configs.json"))

rows = []
for rset, cfg in [("legacy", leg_cfg), ("relaxed", rel_cfg)]:
    for fid in ["frame_02", "frame_03"]:
        ainfo = cfg["frames"][fid]["flex_arms"]["box1_flex5"]
        sub_dir = out_dir / f"{rset}_{fid}"
        sub_dir.mkdir(parents=True, exist_ok=True)
        batch_txt = sub_dir / "batch.txt"
        lines = []
        for m in mols:
            lp = f"10177/trackb_step4/ligands/pdbqt/{m}.pdbqt"
            ol = sub_dir / f"{m}_out.pdbqt"
            of = sub_dir / f"{m}_flex.pdbqt"
            lines.append(f"{lp} {ol} {of}\n")
        batch_txt.write_text("".join(lines))
        cmd = [
            BIN, "--ligand_batch", str(batch_txt),
            "--protein", str(ainfo["rigid_pdbqt"]), "--flex", str(ainfo["flex_pdbqt"]),
            "--box_min", *[str(x) for x in ainfo["box_min"]],
            "--box_max", *[str(x) for x in ainfo["box_max"]],
            "--ligbox_min", *[str(x) for x in ainfo["ligbox_min"]],
            "--ligbox_max", *[str(x) for x in ainfo["ligbox_max"]],
            "--exhaustiveness", "384", "--search_depth", "40", "--top_n", "1",
            "--no_norm", "--log", str(sub_dir / "batch.log"),
        ]
        t0 = time.perf_counter()
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        dt = time.perf_counter() - t0
        for m in mols:
            ol = sub_dir / f"{m}_out.pdbqt"
            sc = None
            if ol.exists():
                for ln in ol.open():
                    if ln.startswith("REMARK DSDP RESULT:"):
                        sc = float(ln.split()[-1])
                        break
            rows.append({
                "receptor_set": rset, "frame": fid, "mol_id": m,
                "group": "pcb_apolar" if m in pcb_ids else "top20",
                "nonorm_score": sc,
            })
        print(f"nonorm {rset} {fid}: {len(mols)} mols in {dt:.1f}s", flush=True)

pd.DataFrame(rows).to_csv(out_dir / "nonorm_ablation_scores.csv", index=False)
print("Saved nonorm_ablation_scores.csv")
PYEOF
echo "=== PATCH & NONORM DONE ==="
