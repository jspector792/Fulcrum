# Ablation: long-time-gap curriculum in PRETRAINING at fixed 0.5, no
# rare-event curriculum, and no fine-tune stage. Isolates the marginal
# contribution of the long-time-gap curriculum alone. Self-contained.
from config.no_curriculum import *

out_dir              = "out/retrain_curriculum/ablations/long_only_pretrain"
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

# ── Rare-event curriculum disabled ──────────────────────────────────────
rare_index_path            = None
rare_mix_schedule_ratios   = [0.0]
rare_mix_schedule_progress = [1.0]

# ── Long-time-gap curriculum at fixed 0.5 ───────────────────────────────
long_index_path            = "data/processed_fused/long_time_index.json"
long_mix_schedule_ratios   = [0.5]
long_mix_schedule_progress = [1.0]
