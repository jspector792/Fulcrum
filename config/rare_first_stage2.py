# Curriculum-order ablation — SEQUENTIAL, RARE-FIRST, stage 2 of 2.
#
# Epochs 5-9: long-time-gap curriculum only, fixed 0.5 (2.5 exposure-epochs).
# Resumes (not init-from) stage 1's final checkpoint, so AdamW moments, the
# global step and the constant post-warmup LR (3e-4) continue unchanged.
# train.py resumes at epoch saved_epoch + 1 = 5 and runs to epochs = 10.
from config.rare_first_stage1 import *

out_dir = "out/curriculum_order/rare_first_stage2"
init_from_checkpoint = ""
resume_from_checkpoint = "out/curriculum_order/rare_first_stage1/ckpt_last.pt"

epochs = 10
# Same absolute warmup as stage 1 (0.05 x 10 = 0.10 x 5). It is already
# complete at the resumed global step, so the LR stays constant.
warmup_ratio = 0.05

rare_index_path            = None
rare_mix_schedule_ratios   = []
rare_mix_schedule_progress = []

long_index_path            = "data/processed_fused/long_time_index.json"
long_mix_schedule_ratios   = [0.5]
long_mix_schedule_progress = [1.0]
