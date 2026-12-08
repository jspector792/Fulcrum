# Curriculum-order ablation (matched total exposure) — SIMULTANEOUS reference.
#
# Both curricula mixed concurrently at a fixed 0.25 each for 10 epochs:
#   rare-event exposure  = 0.25 x 10 = 2.5 exposure-epochs
#   long-time-gap exposure = 0.25 x 10 = 2.5 exposure-epochs
#   normal-data exposure = 0.50 x 10 = 5.0 exposure-epochs
#
# Not reusable from dual_025_pretrain.py: that run
# trains for 12 epochs (3.0 exposure-epochs per curriculum) and allows early
# stopping, so neither total exposure nor training length matches.
#
# Every run in this suite trains for exactly 10 epochs (early stopping off) at a
# single constant LR after the same absolute warmup, and is evaluated from its
# final-epoch checkpoint (ckpt_last.pt). See "Curriculum-order ablation" in README.md.
from config.base_pretrain import *

out_dir = "out/curriculum_order/simultaneous_025"
init_from_checkpoint = ""
resume_from_checkpoint = ""
init_min_loaded_ratio = 0.0

epochs = 10
learning_rate = 3e-4
warmup_ratio = 0.05              # 0.05 x 10 epochs = 0.5 epochs of warmup
early_stopping_patience = 0.0    # disabled: training length is held fixed

rare_index_path            = "data/processed_fused/rare_event_index.json"
rare_mix_schedule_ratios   = [0.25]
rare_mix_schedule_progress = [1.0]

long_index_path            = "data/processed_fused/long_time_index.json"
long_mix_schedule_ratios   = [0.25]
long_mix_schedule_progress = [1.0]

loss_seq_id_weight   = 0.0
loss_half_end_weight = 0.0
