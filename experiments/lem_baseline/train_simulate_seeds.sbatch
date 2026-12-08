#!/bin/bash
#SBATCH --job-name=lem_seeds
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# LEM baseline, trained to validation-loss convergence, for several independent
# seeds in one GPU allocation. Per seed: train -> simulate EPL 2024-25 -> figure.
# Same model/recipe as train_simulate.sbatch except the stopping rule:
#   stop after PATIENCE evals (eval every 10k batches) without a relative
#   val-loss improvement of at least MIN_REL_IMPROVEMENT; MAX_EPOCHS is a cap.
#
# Time guard: before each seed trains, the job's remaining wall time minus
# SIM_RESERVE_MIN per seed still to simulate is split evenly over the seeds
# still to train, and passed to train_lem.py as --deadline. A seed that hits its
# deadline stops cleanly (stop_reason=deadline in model_config.json) and is still
# simulated from its best checkpoint. Seeds that converge early leave their
# unused time to the seeds after them.
#
# Restartable: a seed whose MODEL_DIR has model_config.json is not retrained
# (FORCE_TRAIN=1 overrides), and a seed with an existing epl_2024_2025.csv is
# not re-simulated. Needs the output of experiments/lem_baseline/convert.sbatch.
#
# Usage (from the supplement root):
#   sbatch experiments/lem_baseline/train_simulate_seeds.sbatch
#   SEEDS="1337 42 2026" PATIENCE=10 sbatch experiments/lem_baseline/train_simulate_seeds.sbatch

set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}  # supplement root
cd "${PROJECT_ROOT}"
mkdir -p logs

# Activate your Python environment here, e.g.:
#   module load anaconda3 && source activate <your_env>
module purge

DATA_DIR=${DATA_DIR:-out/lem_baseline/data}
ROOT_DIR=${ROOT_DIR:-out/lem_baseline/converged_mlp10m}
read -r -a SEEDS <<< "${SEEDS:-1337 42 2026}"
HIDDEN=${HIDDEN:-"2220 2220 2220"}
SEQ_LEN=${SEQ_LEN:-3}
SEED_EVENTS=${SEED_EVENTS:-3}
ROLLOUTS=${ROLLOUTS:-1}
PATIENCE=${PATIENCE:-10}
MIN_REL_IMPROVEMENT=${MIN_REL_IMPROVEMENT:-1e-4}
MAX_EPOCHS=${MAX_EPOCHS:-50}
SIM_RESERVE_MIN=${SIM_RESERVE_MIN:-15}
FORCE_TRAIN=${FORCE_TRAIN:-0}

# ── Job end time (for the time guard) ─────────────────────────────────────────
to_seconds() {  # Slurm [D-]HH:MM:SS | MM:SS -> seconds
    python - "$1" <<'EOF'
import sys
s = sys.argv[1]
days, _, rest = s.rpartition("-")
parts = [int(x) for x in rest.split(":")]
while len(parts) < 3:
    parts.insert(0, 0)
h, m, sec = parts
print((int(days) if days else 0) * 86400 + h * 3600 + m * 60 + sec)
EOF
}
TIME_LEFT=""
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    TIME_LEFT=$(squeue -h -j "${SLURM_JOB_ID}" -o %L 2>/dev/null || true)
fi
if [[ -n "${TIME_LEFT}" && "${TIME_LEFT}" != "UNLIMITED" && "${TIME_LEFT}" != "INVALID" ]]; then
    JOB_END=$(( $(date +%s) + $(to_seconds "${TIME_LEFT}") ))
else
    JOB_END=$(( $(date +%s) + ${TIME_LIMIT_S:-28800} ))
fi

echo "[$(date)] lem_seeds on $(hostname); job ends ~$(date -d "@${JOB_END}")"
echo "data_dir=${DATA_DIR}  root_dir=${ROOT_DIR}  seeds=${SEEDS[*]}"
echo "hidden=${HIDDEN}  seq_len=${SEQ_LEN}  patience=${PATIENCE} evals  min_rel_improvement=${MIN_REL_IMPROVEMENT}  max_epochs=${MAX_EPOCHS}"
python --version
nvidia-smi || true
python -c "import torch, pandas, pyarrow; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

for f in train.parquet val.parquet test.parquet test_fixtures.csv; do
    [[ -f "${DATA_DIR}/$f" ]] || { echo "ERROR: missing ${DATA_DIR}/$f (run experiments/lem_baseline/convert.sbatch first)" >&2; exit 1; }
done

trained() { [[ -f "${ROOT_DIR}/seed_$1/model_config.json" && "${FORCE_TRAIN}" != "1" ]]; }
simulated() { [[ -f "${ROOT_DIR}/seed_$1/simulations/epl_2024_2025.csv" && "${FORCE_TRAIN}" != "1" ]]; }

FAILED=()
N=${#SEEDS[@]}
for ((i = 0; i < N; i++)); do
    SEED=${SEEDS[$i]}
    MODEL_DIR="${ROOT_DIR}/seed_${SEED}"
    SIM_DIR="${MODEL_DIR}/simulations"
    echo "[$(date)] ===== seed ${SEED} ($((i + 1))/${N}) ====="

    # ── Train ─────────────────────────────────────────────────────────────────
    if trained "${SEED}"; then
        echo "[$(date)] ${MODEL_DIR} already holds a finished model; skipping training"
    else
        to_train=0; to_sim=0
        for ((j = i; j < N; j++)); do
            trained "${SEEDS[$j]}" || to_train=$((to_train + 1))
            simulated "${SEEDS[$j]}" || to_sim=$((to_sim + 1))
        done
        NOW=$(date +%s)
        BUDGET=$(( (JOB_END - NOW - to_sim * SIM_RESERVE_MIN * 60) / to_train ))
        if (( BUDGET < 600 )); then
            echo "ERROR: only ${BUDGET}s of training time left for seed ${SEED}; stopping (resubmit to continue)" >&2
            FAILED+=("${SEED}:no_time"); break
        fi
        DEADLINE=$(( NOW + BUDGET ))
        echo "[$(date)] === train seed ${SEED}: budget ${BUDGET}s, deadline $(date -d "@${DEADLINE}") ==="
        # shellcheck disable=SC2086  # HIDDEN is a space-separated list on purpose
        if ! python -u experiments/lem_baseline/train_lem.py \
            --data_dir "${DATA_DIR}" \
            --out_dir  "${MODEL_DIR}" \
            --seq_len  "${SEQ_LEN}" \
            --hidden   ${HIDDEN} \
            --seed     "${SEED}" \
            --epochs   "${MAX_EPOCHS}" \
            --patience "${PATIENCE}" \
            --min_rel_improvement "${MIN_REL_IMPROVEMENT}" \
            --deadline "${DEADLINE}" \
            --allow_tf32; then
            echo "ERROR: training failed for seed ${SEED}" >&2
            FAILED+=("${SEED}:train"); continue
        fi
    fi
    python - "${MODEL_DIR}/model_config.json" <<'EOF'
import json, sys
c = json.load(open(sys.argv[1]))
reason = c.get("stop_reason", "n/a")
print(f"[model] stop_reason={reason} epochs_run={c.get('epochs_run')} batches={c.get('batches')} best_val={c.get('best_val_loss')}")
if reason != "patience":
    print(f"WARNING: {sys.argv[1]} did not stop on patience ({reason}); it may not have converged", file=sys.stderr)
EOF

    # ── Simulate ──────────────────────────────────────────────────────────────
    if simulated "${SEED}"; then
        echo "[$(date)] ${SIM_DIR}/epl_2024_2025.csv exists; skipping simulation"
    else
        echo "[$(date)] === simulate seed ${SEED} ==="
        if ! python -u experiments/lem_baseline/simulate_lem.py \
            --data_dir    "${DATA_DIR}" \
            --model_dir   "${MODEL_DIR}" \
            --out_dir     "${SIM_DIR}" \
            --seed_events "${SEED_EVENTS}" \
            --rollouts_per_game "${ROLLOUTS}" \
            --seed        "${SEED}" \
            --allow_tf32; then
            echo "ERROR: simulation failed for seed ${SEED}" >&2
            FAILED+=("${SEED}:simulate"); continue
        fi
    fi

    # ── Figure (non-fatal, as in train_simulate.sbatch) ───────────────────────
    if python -u figure_scripts/game_diagnostics.py "${SIM_DIR}"; then
        echo "figure: ${SIM_DIR}/accuracy_figure.png"
    else
        echo "WARNING: game_diagnostics.py failed for ${SIM_DIR}; rerun it by hand" >&2
    fi
done

if (( ${#FAILED[@]} > 0 )); then
    echo "[$(date)] lem_seeds finished with failures: ${FAILED[*]}" >&2
    exit 1
fi
echo "[$(date)] lem_seeds finished: ${SEEDS[*]} → ${ROOT_DIR}/seed_<N>/simulations"
