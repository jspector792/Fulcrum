#!/bin/bash
#SBATCH --job-name=lem_train_sim
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# LEM baseline, steps 2-4 in one GPU allocation:
#   train the 10.2M MLP (seq_len 3, 3x2220) -> simulate EPL 2024-25 seeded
#   with 3 real events -> render game_diagnostics.py's accuracy figure.
# Needs the output of experiments/lem_baseline/convert.sbatch.
#
# If MODEL_DIR already holds a finished model (model_config.json is written
# only at the end of training), training is skipped and only the simulation
# and figure are rerun. Set FORCE_TRAIN=1 to retrain anyway.
#
# Usage (from the supplement root):
#   sbatch experiments/lem_baseline/train_simulate.sbatch
#   ROLLOUTS=4 sbatch experiments/lem_baseline/train_simulate.sbatch     # more rollouts for panels (c)/(d)
# Or submit both steps with experiments/lem_baseline/submit.sh.

set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}  # supplement root
cd "${PROJECT_ROOT}"
mkdir -p logs

# Activate your Python environment here, e.g.:
#   module load anaconda3 && source activate <your_env>
module purge

DATA_DIR=${DATA_DIR:-out/lem_baseline/data}
MODEL_DIR=${MODEL_DIR:-out/lem_baseline/holdout_mlp10m}
SIM_DIR=${SIM_DIR:-${MODEL_DIR}/simulations}
HIDDEN=${HIDDEN:-"2220 2220 2220"}
SEQ_LEN=${SEQ_LEN:-3}
SEED_EVENTS=${SEED_EVENTS:-3}
ROLLOUTS=${ROLLOUTS:-1}
TRAIN_SEED=${TRAIN_SEED:-42}
SIM_SEED=${SIM_SEED:-1337}
FORCE_TRAIN=${FORCE_TRAIN:-0}

echo "[$(date)] lem_train_sim on $(hostname)"
echo "data_dir=${DATA_DIR}  model_dir=${MODEL_DIR}  sim_dir=${SIM_DIR}"
echo "hidden=${HIDDEN}  seq_len=${SEQ_LEN}  seed_events=${SEED_EVENTS}  rollouts=${ROLLOUTS}"
python --version
nvidia-smi || true
python -c "import torch, pandas, pyarrow; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

for f in train.parquet val.parquet test.parquet test_fixtures.csv; do
  [[ -f "${DATA_DIR}/$f" ]] || { echo "ERROR: missing ${DATA_DIR}/$f (run experiments/lem_baseline/convert.sbatch first)" >&2; exit 1; }
done

# ── Train ─────────────────────────────────────────────────────────────────────
if [[ -f "${MODEL_DIR}/model_config.json" && "${FORCE_TRAIN}" != "1" ]]; then
  echo "[$(date)] found finished model in ${MODEL_DIR}; skipping training"
else
  echo "[$(date)] === train ==="
  # shellcheck disable=SC2086  # HIDDEN is a space-separated list on purpose
  python -u experiments/lem_baseline/train_lem.py \
    --data_dir "${DATA_DIR}" \
    --out_dir  "${MODEL_DIR}" \
    --seq_len  "${SEQ_LEN}" \
    --hidden   ${HIDDEN} \
    --seed     "${TRAIN_SEED}" \
    --allow_tf32
fi

# ── Simulate ──────────────────────────────────────────────────────────────────
echo "[$(date)] === simulate ==="
python -u experiments/lem_baseline/simulate_lem.py \
  --data_dir    "${DATA_DIR}" \
  --model_dir   "${MODEL_DIR}" \
  --out_dir     "${SIM_DIR}" \
  --seed_events "${SEED_EVENTS}" \
  --rollouts_per_game "${ROLLOUTS}" \
  --seed        "${SIM_SEED}" \
  --allow_tf32

# ── Figure ────────────────────────────────────────────────────────────────────
# The CSVs are the job's real output; a plotting failure (e.g. seaborn missing
# from the env) is reported but does not fail the job.
echo "[$(date)] === figure ==="
if python -u figure_scripts/game_diagnostics.py "${SIM_DIR}"; then
  echo "figure: ${SIM_DIR}/accuracy_figure.png"
else
  echo "WARNING: game_diagnostics.py failed; rerun it on ${SIM_DIR} by hand" >&2
fi

echo "[$(date)] lem_train_sim finished"
