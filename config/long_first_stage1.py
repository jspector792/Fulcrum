# Curriculum-order ablation — SEQUENTIAL, LONG-GAP-FIRST, stage 1 of 2.
#
# Epochs 0-4: long-time-gap curriculum only, fixed 0.5 (2.5 exposure-epochs).
# Mirror image of rare_first_stage1.py; see that file for the warmup and
# resume rationale.
from config.rare_first_stage1 import *

out_dir = "out/curriculum_order/long_first_stage1"

rare_index_path            = None
rare_mix_schedule_ratios   = []
rare_mix_schedule_progress = []

long_index_path            = "data/processed_fused/long_time_index.json"
long_mix_schedule_ratios   = [0.5]
long_mix_schedule_progress = [1.0]
