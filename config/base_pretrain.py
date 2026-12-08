# Base pretraining config: fixed 0.5 rare-event curriculum.
# Inherits model architecture + dataset paths from no_curriculum
# (which itself pulls defaults from statsbomb_foundation). All other
# fields are set explicitly here so this config is self-contained.
from config.no_curriculum import *

out_dir              = "out/retrain_curriculum/fixed_05_pretrain"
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

# ── Rare-event curriculum (fixed 0.5 across the whole run) ──────────────
rare_index_path            = "data/processed_fused/rare_event_index.json"
rare_mix_schedule_ratios   = [0.5]
rare_mix_schedule_progress = [1.0]
