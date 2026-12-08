#!/bin/bash
#SBATCH --job-name=lem_convert
#SBATCH --partition=netsi_standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# LEM baseline, step 1 (CPU): raw StatsBomb JSON -> LEM event standard, with
# the FULCRUM holdout split (train/val = holdout index, test = EPL 2024-25).
# Exits non-zero if more than 1% of any split fails to convert, so a dependent
# train_simulate job (afterok) will not start on bad data.
#
# Usage (from the supplement root; logs/ must exist before submitting):
#   sbatch experiments/lem_baseline/convert.sbatch
#   RAW_ROOT=/path/to/raw sbatch experiments/lem_baseline/convert.sbatch
# Or submit both steps with experiments/lem_baseline/submit.sh.

set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}  # supplement root
cd "${PROJECT_ROOT}"
mkdir -p logs

# Activate your Python environment here, e.g.:
#   module load anaconda3 && source activate <your_env>
module purge

RAW_ROOT=${RAW_ROOT:-"${PROJECT_ROOT}/data/raw"}
HOLDOUT_INDEX=${HOLDOUT_INDEX:-data/processed_fused/statsbomb_holdout_index.json}
FULL_INDEX=${FULL_INDEX:-data/processed_fused/statsbomb_entity_active_spatial_index.json}
DATA_DIR=${DATA_DIR:-out/lem_baseline/data}

echo "[$(date)] lem_convert on $(hostname)"
echo "raw_root=${RAW_ROOT}"
echo "holdout_index=${HOLDOUT_INDEX}"
echo "full_index=${FULL_INDEX}"
echo "data_dir=${DATA_DIR}"
python --version
python -c "import numpy, pandas, pyarrow; print('numpy', numpy.__version__, 'pandas', pandas.__version__, 'pyarrow', pyarrow.__version__)"

for f in "${HOLDOUT_INDEX}" "${FULL_INDEX}"; do
  [[ -f "$f" ]] || { echo "ERROR: missing $f" >&2; exit 1; }
done
[[ -d "${RAW_ROOT}" ]] || { echo "ERROR: raw root not found: ${RAW_ROOT}" >&2; exit 1; }

python -u experiments/lem_baseline/convert_statsbomb.py \
  --raw_root      "${RAW_ROOT}" \
  --holdout_index "${HOLDOUT_INDEX}" \
  --full_index    "${FULL_INDEX}" \
  --out_dir       "${DATA_DIR}" \
  --workers       "${SLURM_CPUS_PER_TASK:-16}"

# Sanity checks to read in the log (see README, "Verify on the cluster").
python - "${DATA_DIR}/manifest.json" <<'EOF'
import json, sys
m = json.load(open(sys.argv[1]))
n_idx = m["holdout_index_matches"]
tr, va, te = m["train"], m["val"], m["test"]
print(f"holdout index: {n_idx} matches (match_count field: {m['holdout_index_match_count_field']})")
print(f"train {tr['matches']}/{tr['requested']}  val {va['matches']}/{va['requested']}  "
      f"(requested sum {tr['requested'] + va['requested']} should equal {n_idx})")
print(f"test  {te['matches']}/{te['requested']} EPL 2024-25 fixtures")
for k in ("train", "val", "test"):
    print(f"{k}: {m[k]['events']:,} events, {m[k]['events_per_match']:.0f} per match, {len(m[k]['errors'])} errors")
EOF

echo "[$(date)] lem_convert finished"
