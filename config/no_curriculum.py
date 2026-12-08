# "No curriculum" model: full architecture + dataset paths, trained from
# scratch with no rare-event or long-time-gap curriculum mixing. Every other
# config in this folder imports this file and then adds its curriculum and
# ablation overrides. (out_dir keeps its original training-run name.)
from config.statsbomb_foundation import *

# Full-context, full-output foundation run from scratch.
out_dir = "out/statsbomb_full"
init_from_checkpoint = None
init_min_loaded_ratio = 0.0

# Use dataset variant with lineup + sparse spatial optional fields.
index_path = "data/processed_fused/statsbomb_entity_active_spatial_index.json"
meta_path = "data/processed_fused/meta_statsbomb_entity_active_spatial.pkl"
include_optional_features = True

# Requested runtime settings.
batch_size = 32
num_workers = 5
pin_memory = True
persistent_workers = True

# All currently-supported continuous context.
aux_input_mode = "loc,delta_t,goals,lead_trail,under_pressure,possession_change"

# Discrete entity inputs/outputs (no position for this variant).
aux_discrete_input_heads = ["team", "player"]
aux_discrete_output_heads = ["team", "player"]

# Extra context branches.
use_active_lineup_context = True
use_spatial_context = False
use_team_season_context = True
team_season_alpha = 0.1
max_visible_spatial_players = 11

# Full auxiliary supervision with stronger event objective.
loss_event_weight = 1.2
loss_delta_t_weight = 0.2
loss_soft_condition_weight = 0.0
loss_team_weight = 0.1
loss_player_weight = 0.1
loss_position_weight = 0.0
loss_loc_weight = 0.1
loss_under_pressure_weight = 0.1
loss_possession_change_weight = 0.1

# Torch compile can be slower with variable sequence shapes; keep off by default
# for predictable throughput on this full setup.
compile = False
