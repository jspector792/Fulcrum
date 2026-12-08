#!/usr/bin/env bash
# Step 3 of the embedding-audit figure workflow.
#
# Run this after run_figure_general_audit.sh finishes. It:
#   1. Collects the per-run audit outputs into compact reporting CSVs.
#   2. Builds readable PLS effect-size matrices.
#   3. Summarises significant PLS effects.
#   4. Rebuilds the position-type PLS story tables for the player position
#      figure panel (refits PLS on the fixed_05 and holdout player embeddings).
#
# Run from the supplement root:
#
#   bash experiments/embedding_audit/scripts/run_figure_collect_and_make_pls_tables.sh
#
# Optional environment overrides:
#   INPUT_DIR                    default: out/embedding_audit_figures/general_audit_no_umap
#   POSITION_STORY_OUTPUT_DIR    default: out/embedding_audit_figures/position_pls_story_tables

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

: "${INPUT_DIR:=out/embedding_audit_figures/general_audit_no_umap}"
: "${POSITION_STORY_OUTPUT_DIR:=out/embedding_audit_figures/position_pls_story_tables}"

export PYTHONPATH="$EXP_DIR:${PYTHONPATH:-}"

echo "=== step 3a: collect per-run summary tables ==="
python -m embedding_audit.pipelines.collect_q1_results \
  --input_dir "$INPUT_DIR" \
  --output_dir "$INPUT_DIR"

echo "=== step 3b: build PLS effect-size tables ==="
python -m embedding_audit.data.make_pls_effect_size_tables "$INPUT_DIR"

echo "=== step 3c: summarise significant PLS effects ==="
python -m embedding_audit.data.summarize_pls_significant_effects "$INPUT_DIR" --only-significant

echo "=== step 3d: rebuild position-type PLS story tables ==="
python -m embedding_audit.data.make_position_pls_story_tables \
  --output_dir "$POSITION_STORY_OUTPUT_DIR"

echo "Post-processing outputs:"
echo "  compact/combined tables under: $INPUT_DIR"
echo "  position PLS story tables:     $POSITION_STORY_OUTPUT_DIR"
