# Ablation: minus-player fine-tune (fixed 0.5 long-time-gap curriculum),
# initialised from the matching pretrain. Self-contained.
from config.no_curriculum import *

out_dir              = "out/retrain_curriculum/ablations/minus_player_finetune"
init_from_checkpoint = "out/retrain_curriculum/ablations/minus_player_pretrain/ckpt_best.pt"

# ── Optimisation (conservative fine-tune settings) ──────────────────────
learning_rate           = 5e-5
warmup_ratio            = 0.0
epochs                  = 5
early_stopping_patience = 1.0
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

# ── Rare curriculum off during fine-tune ────────────────────────────────
rare_index_path            = None
rare_mix_schedule_ratios   = [0.0]
rare_mix_schedule_progress = [1.0]

# ── Long-time-gap curriculum at fixed 0.5 ───────────────────────────────
long_index_path            = "data/processed_fused/long_time_index.json"
long_mix_schedule_ratios   = [0.5]
long_mix_schedule_progress = [1.0]
