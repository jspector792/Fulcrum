# Holdout pretraining: fixed 0.5 rare-event curriculum on the filtered
# index (the four target leagues' 2024-25 seasons are removed from the
# training set, so no held-out matches can be memorised). Self-contained
# (inherits only from no_curriculum which is included in this supplement).
from config.no_curriculum import *

out_dir              = "out/retrain_curriculum/ablations/holdout_pretrain"
init_from_checkpoint = ""

# ── Filtered training index — this is the whole point of the ablation ───
index_path = "data/processed_fused/statsbomb_holdout_index.json"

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
rare_index_path            = "data/processed_fused/rare_event_index_holdout.json"
rare_mix_schedule_ratios   = [0.5]
rare_mix_schedule_progress = [1.0]
