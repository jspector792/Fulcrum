# Holdout fine-tuning: fixed 0.5 long-time-gap curriculum, on top of the
# holdout_pretrain checkpoint. Self-contained (inherits only from
# no_curriculum which is included in this supplement). index_path must
# STAY on the holdout index — no model stage may see the held-out matches.
from config.no_curriculum import *

out_dir              = "out/retrain_curriculum/ablations/holdout_finetune"
init_from_checkpoint = "out/retrain_curriculum/ablations/holdout_pretrain/ckpt_best.pt"

# ── Filtered training index (same as holdout_pretrain) ─────────────────
index_path = "data/processed_fused/statsbomb_holdout_index.json"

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
long_index_path            = "data/processed_fused/long_time_index_holdout.json"
long_mix_schedule_ratios   = [0.5]
long_mix_schedule_progress = [1.0]
