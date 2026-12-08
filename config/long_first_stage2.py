# Curriculum-order ablation — SEQUENTIAL, LONG-GAP-FIRST, stage 2 of 2.
#
# Epochs 5-9: rare-event curriculum only, fixed 0.5 (2.5 exposure-epochs).
# Resumes long_first_stage1's final checkpoint (see rare_first_stage2.py).
from config.long_first_stage1 import *

out_dir = "out/curriculum_order/long_first_stage2"
init_from_checkpoint = ""
resume_from_checkpoint = "out/curriculum_order/long_first_stage1/ckpt_last.pt"

epochs = 10
warmup_ratio = 0.05

rare_index_path            = "data/processed_fused/rare_event_index.json"
rare_mix_schedule_ratios   = [0.5]
rare_mix_schedule_progress = [1.0]

long_index_path            = None
long_mix_schedule_ratios   = []
long_mix_schedule_progress = []
