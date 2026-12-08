# Ablation: turn off ONLY the team-season context. Team stays in the
# heads and remains an input embedding; the model just cannot condition
# on (team, season) pairs. Fixed 0.5 rare-event curriculum. Self-contained.
from config.no_curriculum import *

out_dir              = "out/retrain_curriculum/ablations/minus_team_season_pretrain"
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
use_team_season_context = False

# ── Rare-event curriculum at fixed 0.5 ──────────────────────────────────
rare_index_path            = "data/processed_fused/rare_event_index.json"
rare_mix_schedule_ratios   = [0.5]
rare_mix_schedule_progress = [1.0]
