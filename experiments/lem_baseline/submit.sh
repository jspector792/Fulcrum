#!/usr/bin/env bash
# Submit the LEM baseline: CPU conversion, then the GPU train+simulate job,
# which starts only if conversion succeeded (afterok).
#
# Usage (from the supplement root on the cluster login node):
#   bash experiments/lem_baseline/submit.sh            # both jobs
#   bash experiments/lem_baseline/submit.sh --skip-convert   # data already converted
#   bash experiments/lem_baseline/submit.sh --seeds          # converged training x 3 seeds
#                                                # (train_simulate_seeds.sbatch; data already converted)
# Environment variables (RAW_ROOT, DATA_DIR, MODEL_DIR, ROLLOUTS, ...) are
# passed through to both jobs.
set -euo pipefail

cd "$(dirname "$0")/../.."
mkdir -p logs  # Slurm opens the log files before the job runs

if [[ "${1:-}" == "--seeds" ]]; then
  jid=$(sbatch --parsable --export=ALL experiments/lem_baseline/train_simulate_seeds.sbatch)
  echo "train_simulate_seeds: ${jid}"
elif [[ "${1:-}" == "--skip-convert" ]]; then
  jid=$(sbatch --parsable --export=ALL experiments/lem_baseline/train_simulate.sbatch)
  echo "train_simulate: ${jid}"
else
  cid=$(sbatch --parsable --export=ALL experiments/lem_baseline/convert.sbatch)
  echo "convert:        ${cid}"
  jid=$(sbatch --parsable --export=ALL --dependency=afterok:"${cid}" experiments/lem_baseline/train_simulate.sbatch)
  echo "train_simulate: ${jid} (after ${cid} succeeds)"
fi
echo "logs: logs/lem_*_<jobid>.{out,err}"
