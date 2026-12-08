# Curriculum-order ablation — SEQUENTIAL, RARE-FIRST, stage 1 of 2.
#
# Epochs 0-4: rare-event curriculum only, fixed 0.5 (2.5 exposure-epochs).
# Stage 2 (rare_first_stage2.py) RESUMES this run's ckpt_last.pt — optimizer
# state, global step and LR schedule carry over — so stages 1+2 together are a
# single 10-epoch run whose only difference from simultaneous_025.py is the
# order in which the two curricula are mixed in.
from config.base_pretrain import *

out_dir = "out/curriculum_order/rare_first_stage1"
init_from_checkpoint = ""
resume_from_checkpoint = ""
init_min_loaded_ratio = 0.0

epochs = 5
learning_rate = 3e-4
# Warmup steps are computed as warmup_ratio x (epochs x steps/epoch). 0.10 x 5
# epochs = 0.5 epochs, the same absolute warmup as simultaneous_025.py.
warmup_ratio = 0.10
early_stopping_patience = 0.0

rare_index_path            = "data/processed_fused/rare_event_index.json"
rare_mix_schedule_ratios   = [0.5]
rare_mix_schedule_progress = [1.0]

long_index_path            = None
long_mix_schedule_ratios   = []
long_mix_schedule_progress = []

loss_seq_id_weight   = 0.0
loss_half_end_weight = 0.0
