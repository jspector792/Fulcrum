# Ablation: event-only pretraining. All entity heads and context
# branches (team, player, team-season, active lineup) are disabled;
# only the fused event-token target and continuous features are used.
# Fixed 0.5 rare-event curriculum. Self-contained.
from config.no_curriculum import *

out_dir              = "out/retrain_curriculum/ablations/event_only_pretrain"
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

# ── Ablation: strip every entity head + context branch ──────────────────
aux_discrete_input_heads  = []
aux_discrete_output_heads = []
use_active_lineup_context = False
use_team_season_context   = False
loss_team_weight          = 0.0
loss_player_weight        = 0.0

# ── Rare-event curriculum at fixed 0.5 ──────────────────────────────────
rare_index_path            = "data/processed_fused/rare_event_index.json"
rare_mix_schedule_ratios   = [0.5]
rare_mix_schedule_progress = [1.0]
