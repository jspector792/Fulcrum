# Ablation: single-round pretraining that mixes BOTH curricula
# simultaneously at fixed 0.25 each (rare events + long time gaps),
# for 12 epochs. No fine-tune stage — the pretrain checkpoint is
# the final model. Self-contained.
from config.no_curriculum import *

out_dir              = "out/retrain_curriculum/ablations/dual_025_pretrain"
init_from_checkpoint = ""

# ── Optimisation ────────────────────────────────────────────────────────
learning_rate           = 3e-4
warmup_ratio            = 0.05
epochs                  = 12
early_stopping_patience = 3.0
batch_size              = 64
num_workers             = 4

# ── Auxiliary loss weights not covered by no_curriculum ────────────────
loss_half_end_weight = 0.0
loss_seq_id_weight   = 0.0

# ── Both curricula active at fixed 0.25 ─────────────────────────────────
rare_index_path            = "data/processed_fused/rare_event_index.json"
rare_mix_schedule_ratios   = [0.25]
rare_mix_schedule_progress = [1.0]

long_index_path            = "data/processed_fused/long_time_index.json"
long_mix_schedule_ratios   = [0.25]
long_mix_schedule_progress = [1.0]
