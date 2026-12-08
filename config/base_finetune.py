# Base fine-tuning config: fixed 0.5 long-time-gap curriculum, on top
# of the base_pretrain checkpoint. Self-contained (no inheritance
# except from no_curriculum which is included in this supplement).
from config.no_curriculum import *

out_dir              = "out/retrain_curriculum/fixed_05_finetune"
init_from_checkpoint = "out/retrain_curriculum/fixed_05_pretrain/ckpt_best.pt"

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

# ── Rare-event curriculum disabled during fine-tune ─────────────────────
rare_index_path            = None
rare_mix_schedule_ratios   = [0.0]
rare_mix_schedule_progress = [1.0]

# ── Long-time-gap curriculum (fixed 0.5 across the whole run) ───────────
long_index_path            = "data/processed_fused/long_time_index.json"
long_mix_schedule_ratios   = [0.5]
long_mix_schedule_progress = [1.0]
