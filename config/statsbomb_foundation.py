# Foundation model training config for StatsBomb.
#
# Default: fused event token prediction only, with abs_time as the sole
# continuous input. Auxiliary inputs/outputs can be enabled by setting:
# - aux_input_mode (e.g., "loc,delta_t,goals")
# - aux_discrete_input_heads / aux_discrete_output_heads
# - loss_delta_t_weight > 0 for delta_t regression

out_dir = "out/statsbomb_foundation"

# data / loader
batch_size = 24
max_events_per_window = 1024
chunking = "fixed"
random_chunk_offset_per_epoch = True
chunk_offset_max = 256
include_segment_start_chunk = True
num_workers = 4
pin_memory = True
persistent_workers = True

# optimisation
epochs = 20
learning_rate = 1e-4
weight_decay = 0.1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0
warmup_ratio = 0.02

# evaluation / checkpointing
eval_every_n_steps = 0
save_checkpoints = True

# model architecture
n_layer = 16
n_head = 8
n_embd = 512
dropout = 0.0
bias = False

# Event-only baseline (fused event token prediction only)
loss_delta_t_weight = 0.0
loss_soft_condition_weight = 0.0
aux_discrete_input_heads = None
aux_discrete_output_heads = None
loss_team_weight = 0.0
loss_player_weight = 0.0
loss_position_weight = 0.0
include_optional_features = False

# logit adjustment (event head)
logit_adjustment_tau = 0.0

# misc / runtime
seed = 1337
device = "cuda"
dtype = "bfloat16"
compile = True
allow_tf32 = True
log_interval = 100
plot_filename = "loss_curve.png"
use_relative_attention_bias = True

# Dataset artifacts
index_path = "data/processed_fused/statsbomb_index.json"
meta_path = "data/processed_fused/meta_statsbomb.pkl"
aux_input_mode = "none"
