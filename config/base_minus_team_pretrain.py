# Ablation: remove team from the discrete heads AND turn off the
# team-season context (team-season is keyed by team, so disabling one
# without the other leaves dead embeddings). loss_team_weight=0 zeroes
# the team supervision. Player + active-lineup are unchanged. Fixed
# 0.5 rare-event curriculum. Self-contained.
from config.no_curriculum import *

out_dir              = "out/retrain_curriculum/ablations/minus_team_pretrain"
init_from_checkpoint = ""

# ── Optimisation ────────────────────────────────────────────────────────
learning_rate           = 3e-4
warmup_ratio            = 0.05
epochs                  = 10
early_stopping_patience = 3.0
batch_size              = 64
num_workers             = 4

# ── Auxiliary loss weights not covered by no_curriculum ────────────────
loss_half_end_weight = 0.0
loss_seq_id_weight   = 0.0

# ── Ablation ────────────────────────────────────────────────────────────
aux_discrete_input_heads  = ["player"]
aux_discrete_output_heads = ["player"]
use_team_season_context   = False
loss_team_weight          = 0.0

# ── Rare-event curriculum at fixed 0.5 ──────────────────────────────────
rare_index_path            = "data/processed_fused/rare_event_index.json"
rare_mix_schedule_ratios   = [0.5]
rare_mix_schedule_progress = [1.0]
