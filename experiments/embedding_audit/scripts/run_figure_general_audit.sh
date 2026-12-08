#!/usr/bin/env bash
# Step 1 of the embedding-audit figure workflow.
#
# Runs the general embedding audit for every (model, embedding_type) row in
# figure_audit_job_list.csv. Produces per-run summary.csv files plus raw PLS
# component tables with Cohen's d effect sizes enabled. UMAP plotting is
# disabled here for speed; the UMAP figures are handled by
# run_figure_two_labeled_umaps.sh.
#
# Run from the supplement root (the directory that contains config/, data/,
# model.py, and experiments/):
#
#   bash experiments/embedding_audit/scripts/run_figure_general_audit.sh
#
# Optional environment overrides:
#   OUTPUT_DIR    default: out/embedding_audit_figures/general_audit_no_umap
#   JOB_CSV       default: experiments/embedding_audit/scripts/figure_audit_job_list.csv
#   PLAYER_TO_TEAM_PATH       default: experiments/embedding_audit/data/player_to_team.pkl
#   PLAYER_TO_POSITION_PATH   default: experiments/embedding_audit/data/player_to_position.pkl
#   POSITION_CATEGORIES_PATH  default: experiments/embedding_audit/data/position_categories.pkl

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

: "${JOB_CSV:=$SCRIPT_DIR/figure_audit_job_list.csv}"
: "${OUTPUT_DIR:=out/embedding_audit_figures/general_audit_no_umap}"
: "${PLAYER_TO_TEAM_PATH:=experiments/embedding_audit/data/player_to_team.pkl}"
: "${PLAYER_TO_POSITION_PATH:=experiments/embedding_audit/data/player_to_position.pkl}"
: "${POSITION_CATEGORIES_PATH:=experiments/embedding_audit/data/position_categories.pkl}"

export PYTHONPATH="$EXP_DIR:${PYTHONPATH:-}"

mkdir -p "$OUTPUT_DIR"

# Iterate every data row of the job CSV.
tail -n +2 "$JOB_CSV" | while IFS=',' read -r \
    ARRAY_ID MODEL_TYPE ABLATION_TYPE EMBEDDING_TYPE \
    CHECKPOINT_PATH META_PATH INDEX_PATH TEAM_SEASON_META_PATH \
    RUN_NAME ATTRIBUTES; do
  echo "=== job ${ARRAY_ID}: ${RUN_NAME} (${EMBEDDING_TYPE}, ${ABLATION_TYPE}) ==="
  python -m embedding_audit.pipelines.run_q1 \
    --embedding_type "$EMBEDDING_TYPE" \
    --checkpoint_path "$CHECKPOINT_PATH" \
    --meta_path "$META_PATH" \
    --index_path "$INDEX_PATH" \
    --team_season_meta_path "$TEAM_SEASON_META_PATH" \
    --player_to_team_path "$PLAYER_TO_TEAM_PATH" \
    --player_to_position_path "$PLAYER_TO_POSITION_PATH" \
    --position_categories_path "$POSITION_CATEGORIES_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --run_name "$RUN_NAME" \
    --model_name "$MODEL_TYPE" \
    --ablation_name "$ABLATION_TYPE" \
    --attributes $ATTRIBUTES \
    --component_n_permutations 100 \
    --component_max_pca_components 10 \
    --component_max_pls_components 10 \
    --component_alpha 0.05 \
    --component_random_state 1337 \
    --component_min_class_count 5 \
    --include_component_effect_sizes \
    --skip_umap
done

echo "General audit finished. Outputs are under: $OUTPUT_DIR"
