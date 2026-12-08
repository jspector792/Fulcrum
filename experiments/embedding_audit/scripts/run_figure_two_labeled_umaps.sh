#!/usr/bin/env bash
# Step 2 of the embedding-audit figure workflow.
#
# Recreates the two labeled paper-style UMAPs from the holdout model:
#   1. team embeddings coloured by league with Euro national labels
#   2. player embeddings coloured by position type with famous-player labels
#
# Defaults match the final holdout figure settings, including min_dist=0.75
# for the team-league panel and the fixed famous-player forced sample for the
# player panel.
#
# Run from the supplement root:
#
#   bash experiments/embedding_audit/scripts/run_figure_two_labeled_umaps.sh
#
# Optional environment overrides:
#   OUTPUT_DIR              default: out/embedding_audit_figures/two_labeled_paper_umaps
#   CHECKPOINT_PATH         default: out/retrain_curriculum/ablations/holdout_finetune/ckpt_best.pt
#   MODEL_NAME              default: retrain_curriculum_holdout_finetune
#   ABLATION_NAME           default: holdout
#   META_PATH               default: data/processed_fused/meta_statsbomb_entity_active_spatial.pkl
#   INDEX_PATH              default: data/processed_fused/statsbomb_entity_active_spatial_index.json
#   PLAYER_TO_TEAM_PATH     default: experiments/embedding_audit/data/player_to_team.pkl
#   PLAYER_TO_POSITION_PATH default: experiments/embedding_audit/data/player_to_position.pkl
#   POSITION_CATEGORIES_PATH default: experiments/embedding_audit/data/position_categories.pkl

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

: "${OUTPUT_DIR:=out/embedding_audit_figures/two_labeled_paper_umaps}"
: "${CHECKPOINT_PATH:=out/retrain_curriculum/ablations/holdout_finetune/ckpt_best.pt}"
: "${MODEL_NAME:=retrain_curriculum_holdout_finetune}"
: "${ABLATION_NAME:=holdout}"
: "${META_PATH:=data/processed_fused/meta_statsbomb_entity_active_spatial.pkl}"
: "${INDEX_PATH:=data/processed_fused/statsbomb_entity_active_spatial_index.json}"
: "${PLAYER_TO_TEAM_PATH:=experiments/embedding_audit/data/player_to_team.pkl}"
: "${PLAYER_TO_POSITION_PATH:=experiments/embedding_audit/data/player_to_position.pkl}"
: "${POSITION_CATEGORIES_PATH:=experiments/embedding_audit/data/position_categories.pkl}"

export PYTHONPATH="$EXP_DIR:${PYTHONPATH:-}"

mkdir -p "$OUTPUT_DIR"

# ── Panel 1: team embeddings coloured by league ─────────────────────────
TEAM_RUN_NAME="${MODEL_NAME}_team_league_labeled_paper_umap"
echo "=== team.league paper UMAP → ${TEAM_RUN_NAME} ==="
python -m embedding_audit.pipelines.run_q1 \
  --embedding_type team \
  --checkpoint_path "$CHECKPOINT_PATH" \
  --meta_path "$META_PATH" \
  --index_path "$INDEX_PATH" \
  --output_dir "$OUTPUT_DIR" \
  --run_name "$TEAM_RUN_NAME" \
  --model_name "$MODEL_NAME" \
  --ablation_name "$ABLATION_NAME" \
  --attributes league \
  --paper_umap \
  --paper_umap_only \
  --label_euro_national_teams \
  --umap_min_dist 0.75

# ── Panel 2: player embeddings coloured by broad position type ──────────
PLAYER_RUN_NAME="${MODEL_NAME}_player_position_type_labeled_paper_umap"
echo "=== player.position_type paper UMAP → ${PLAYER_RUN_NAME} ==="
python -m embedding_audit.pipelines.run_q1 \
  --embedding_type player \
  --checkpoint_path "$CHECKPOINT_PATH" \
  --meta_path "$META_PATH" \
  --index_path "$INDEX_PATH" \
  --player_to_team_path "$PLAYER_TO_TEAM_PATH" \
  --player_to_position_path "$PLAYER_TO_POSITION_PATH" \
  --position_categories_path "$POSITION_CATEGORIES_PATH" \
  --output_dir "$OUTPUT_DIR" \
  --run_name "$PLAYER_RUN_NAME" \
  --model_name "$MODEL_NAME" \
  --ablation_name "$ABLATION_NAME" \
  --attributes position_type \
  --paper_umap \
  --paper_umap_only \
  --label_famous_players \
  --paper_umap_sample_size 2000 \
  --paper_umap_random_state 1337 \
  --force_famous_player_sample

echo "Paper UMAP SVGs written under: $OUTPUT_DIR"
find "$OUTPUT_DIR" -name '*paper_umap.svg' -print
