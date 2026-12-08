#!/usr/bin/env bash
# LEM baseline on StatsBomb, matched to the FULCRUM holdout model.
# Run from the supplement root on a GPU node. Needs: torch, numpy, pandas, pyarrow.
set -euo pipefail

RAW_ROOT=${RAW_ROOT:-data/raw}
OUT=${OUT:-out/lem_baseline}
MODEL=${MODEL:-$OUT/holdout_mlp10m}
WORKERS=${WORKERS:-16}
ROLLOUTS=${ROLLOUTS:-1}

python experiments/lem_baseline/convert_statsbomb.py \
  --raw_root      "$RAW_ROOT" \
  --holdout_index data/processed_fused/statsbomb_holdout_index.json \
  --full_index    data/processed_fused/statsbomb_entity_active_spatial_index.json \
  --out_dir       "$OUT/data" --workers "$WORKERS"

python experiments/lem_baseline/train_lem.py \
  --data_dir "$OUT/data" --out_dir "$MODEL" \
  --seq_len 3 --hidden 2220 2220 2220 --allow_tf32

python experiments/lem_baseline/simulate_lem.py \
  --data_dir "$OUT/data" --model_dir "$MODEL" \
  --out_dir "$MODEL/simulations" --seed_events 3 --rollouts_per_game "$ROLLOUTS" --allow_tf32

python figure_scripts/game_diagnostics.py "$MODEL/simulations"
