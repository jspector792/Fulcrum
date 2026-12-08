# Ablation: remove player from the discrete heads AND from the lineup
# context. loss_player_weight=0 zeroes the player supervision; the
# active-lineup branch is disabled because it would otherwise still
# consume a player embedding table. Fixed 0.5 rare-event curriculum.
# Self-contained.
from config.no_curriculum import *

out_dir              = "out/retrain_curriculum/ablations/minus_player_pretrain"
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
aux_discrete_input_heads  = ["team"]
aux_discrete_output_heads = ["team"]
use_active_lineup_context = False
loss_player_weight        = 0.0

# ── Rare-event curriculum at fixed 0.5 ──────────────────────────────────
rare_index_path            = "data/processed_fused/rare_event_index.json"
rare_mix_schedule_ratios   = [0.5]
rare_mix_schedule_progress = [1.0]
