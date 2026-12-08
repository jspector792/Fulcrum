"""
Simulate a game by generating events autoregressively from a trained model.

Takes the first N events from a game as context, then generates new events
by repeatedly predicting the next event and feeding it back into the model.
Uses a sliding window approach with time-based features (no positional embeddings).
Tracks number of events generated and cumulative time (from delta_t predictions).
Stops at max_events or max_time_minutes (defaults: 150,000 events, 50 hours).

New format: Uses continuous time features (abs_time, delta_t) for ordering
instead of positional embeddings.
"""

from __future__ import annotations

import argparse
import csv
import runpy
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from data.statsbomb_dataset import StatsBombMatchDataset
from model import GPT, GPTConfig

DEFAULT_CHECKPOINT_PATH = "out/statsbomb_foundation/ckpt_best.pt"
DEFAULT_META_PATH = "data/processed_fused/meta_statsbomb.pkl"
DEFAULT_INDEX_PATH = "data/processed_fused/statsbomb_index.json"
FIELD_LENGTH = 120.0
FIELD_WIDTH = 80.0
LOC_X_MAX = 1.2
LOC_Y_MAX = 0.8

MODEL_CONFIG_PRESETS = {
    "full": "config/no_curriculum.py",
    "foundation": "config/statsbomb_foundation.py",
    "holdout": "config/holdout_finetune.py",
}


def resolve_model_config_path(model_name: Optional[str], config_path: Optional[str]) -> Optional[str]:
    """Resolve config path from --config or --model preset."""
    if config_path:
        return config_path
    if model_name:
        return MODEL_CONFIG_PRESETS[model_name]
    return None


def load_model_config(config_path: Optional[str]) -> Dict[str, Any]:
    """Load config values from a config python file."""
    if config_path is None:
        return {}
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found: {config_file}")
    namespace = runpy.run_path(str(config_file))
    return namespace if isinstance(namespace, dict) else {}


def pick_string_override(
    cli_value: Optional[str],
    config_dict: Dict[str, Any],
    config_key: str,
    fallback: Optional[str],
) -> Optional[str]:
    """Choose CLI value first, then config value, then fallback."""
    if cli_value is not None:
        return cli_value
    config_value = config_dict.get(config_key)
    if isinstance(config_value, str) and config_value.strip():
        return config_value
    return fallback


# Parse command line arguments
parser = argparse.ArgumentParser(description="Simulate a game using a trained model")
parser.add_argument(
    "--checkpoint",
    type=str,
    default=None,
    help="Path to model checkpoint (default: derived from --config/--model, else foundation checkpoint)",
)
parser.add_argument(
    "--model",
    type=str,
    default=None,
    choices=sorted(MODEL_CONFIG_PRESETS.keys()),
    help="Named model preset that maps to a config file",
)
parser.add_argument(
    "--config",
    type=str,
    default=None,
    help="Config file path for resolving default checkpoint/data paths",
)
parser.add_argument(
    "--game_index",
    type=int,
    default=0,
    help="Starting game index for simulation (default: 0)",
)
parser.add_argument(
    "--num_games",
    type=int,
    default=1,
    help="Number of consecutive games to simulate (default: 1)",
)
parser.add_argument(
    "--simulations_per_game",
    type=int,
    default=1,
    help="Number of simulation runs to execute per game (default: 1)",
)
parser.add_argument(
    "--context_events",
    type=int,
    default=100,
    help="Number of initial events to use as context (default: 100)",
)
parser.add_argument(
    "--max_events",
    type=int,
    default=150000,
    help="Hard limit on number of events to generate (default: 150000)",
)
parser.add_argument(
    "--max_time_minutes",
    type=float,
    default=3000.0,
    help="Hard limit: maximum cumulative time in minutes (default: 3000 = 50 hours)",
)
parser.add_argument(
    "--temperature",
    type=float,
    default=1.0,
    help="Sampling temperature for event tokens (default: 1.0)",
)
parser.add_argument(
    "--top_k",
    type=int,
    default=None,
    help="Top-k sampling (None = no limit, default: None)",
)
parser.add_argument(
    "--constraint_top_k",
    type=int,
    default=64,
    help="Top-k candidate set for constrained decoding reranking (default: 64)",
)
parser.add_argument(
    "--hard_validity",
    dest="hard_validity",
    action="store_true",
    help="Enable hard validity masking during constrained decoding",
)
parser.add_argument(
    "--no-hard_validity",
    dest="hard_validity",
    action="store_false",
    help="Disable hard validity masking during constrained decoding",
)
parser.add_argument(
    "--soft_coherence",
    dest="soft_coherence",
    action="store_true",
    help="Enable soft coherence penalties during constrained decoding",
)
parser.add_argument(
    "--no-soft_coherence",
    dest="soft_coherence",
    action="store_false",
    help="Disable soft coherence penalties during constrained decoding",
)
parser.add_argument(
    "--realism_scoring",
    dest="realism_scoring",
    action="store_true",
    help="Enable realism penalties during constrained decoding",
)
parser.add_argument(
    "--no-realism_scoring",
    dest="realism_scoring",
    action="store_false",
    help="Disable realism penalties during constrained decoding",
)
parser.add_argument(
    "--device",
    type=str,
    default=None,
    help="Device to use (default: 'cuda' if available, else 'cpu')",
)
parser.add_argument(
    "--window_context_mode",
    type=str,
    default="sliding",
    choices=["sliding", "reset"],
    help="How to handle context across 5-min windows: "
         "'sliding' keeps full sliding window, "
         "'reset' resets to last N events at window boundaries (default: sliding)",
)
parser.add_argument(
    "--window_reset_context",
    type=int,
    default=50,
    help="When window_context_mode='reset', how many events to keep at window boundary (default: 50)",
)
parser.add_argument(
    "--data_path",
    type=str,
    default=None,
    help="Optional legacy dataset file path (default: auto from index)",
)
parser.add_argument(
    "--meta_path",
    type=str,
    default=None,
    help="Path to metadata pickle (default: from --config/--model, else standard path)",
)
parser.add_argument(
    "--index_path",
    type=str,
    default=None,
    help="Path to sharded index json (default: from --config/--model, else standard path)",
)
parser.add_argument(
    "--out_subdir",
    type=str,
    default="",
    help="Optional subdirectory under simulated_games/ for output (default: writes directly to simulated_games/)",
)
parser.set_defaults(hard_validity=True, soft_coherence=True, realism_scoring=True)
args = parser.parse_args()

# Set configuration from arguments
model_name = args.model
model_config_path = resolve_model_config_path(args.model, args.config)
model_config = load_model_config(model_config_path)

checkpoint_path = args.checkpoint
if checkpoint_path is None:
    simulation_checkpoint = model_config.get("simulation_checkpoint")
    init_checkpoint = model_config.get("init_from_checkpoint")
    out_dir = model_config.get("out_dir")
    out_dir_checkpoint = (
        str(Path(out_dir) / "ckpt_best.pt")
        if isinstance(out_dir, str) and out_dir.strip()
        else None
    )
    if isinstance(simulation_checkpoint, str) and simulation_checkpoint.strip():
        checkpoint_path = simulation_checkpoint
    elif (
        isinstance(init_checkpoint, str)
        and init_checkpoint.strip()
        and (out_dir_checkpoint is None or not Path(out_dir_checkpoint).exists())
    ):
        checkpoint_path = init_checkpoint
    elif out_dir_checkpoint is not None:
        checkpoint_path = out_dir_checkpoint
    else:
        checkpoint_path = DEFAULT_CHECKPOINT_PATH

game_index = args.game_index
num_games = args.num_games
simulations_per_game = args.simulations_per_game
context_events = args.context_events
max_events = args.max_events
max_time_minutes = args.max_time_minutes
temperature = args.temperature
top_k = args.top_k
constraint_top_k = args.constraint_top_k
hard_validity = args.hard_validity
soft_coherence = args.soft_coherence
realism_scoring = args.realism_scoring
device = args.device if args.device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
window_context_mode = args.window_context_mode
window_reset_context = args.window_reset_context
data_path = pick_string_override(args.data_path, model_config, "data_path", None)
meta_path = pick_string_override(args.meta_path, model_config, "meta_path", DEFAULT_META_PATH)
index_path = pick_string_override(args.index_path, model_config, "index_path", DEFAULT_INDEX_PATH)


def load_model(checkpoint_path: Path, device: torch.device) -> Tuple[GPT, Dict[str, object]]:
    """Load a trained model from checkpoint."""
    print(f"Loading model from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Handle compiled models
    state_dict = checkpoint["model"]
    unwanted_prefix = "_orig_mod."
    for k in list(state_dict.keys()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
    
    # Get config dict (use empty dict if not available - will infer from state_dict)
    config_dict = checkpoint.get("config", {})
    
    # Use the same reconstruction logic as evaluate_regression.py
    gpt_config_params = {}
    
    # Map config keys to GPTConfig parameters
    config_mapping = {
        "vocab_size": "vocab_size",
        "block_size": "block_size",
        "chunk_size": "block_size",  # chunk_size might be used instead
        "n_layer": "n_layer",
        "n_head": "n_head",
        "n_embd": "n_embd",
        "dropout": "dropout",
        "bias": "bias",
        "use_relative_attention_bias": "use_relative_attention_bias",
        "relative_attention_distance_buckets": "relative_attention_distance_buckets",
        "relative_attention_time_buckets": "relative_attention_time_buckets",
        "wide_ffn_layers": "wide_ffn_layers",
        "num_moe_experts": "num_moe_experts",
        "num_experts_per_token": "num_experts_per_token",
        "num_cont_features": "num_cont_features",
        "team_vocab_size": "team_vocab_size",
        "team_season_vocab_size": "team_season_vocab_size",
        "player_vocab_size": "player_vocab_size",
        "position_vocab_size": "position_vocab_size",
        "aux_discrete_input_heads": "discrete_input_heads",
        "aux_discrete_output_heads": "discrete_output_heads",
        "discrete_input_heads": "discrete_input_heads",
        "discrete_output_heads": "discrete_output_heads",
        "use_active_lineup_context": "use_active_lineup_context",
        "use_spatial_context": "use_spatial_context",
        "use_team_season_context": "use_team_season_context",
        "team_season_alpha": "team_season_alpha",
        "loss_event_weight": "loss_event_weight",
        "loss_delta_t_weight": "loss_delta_t_weight",
        "loss_soft_condition_weight": "loss_soft_condition_weight",
        "loss_team_weight": "loss_team_weight",
        "loss_player_weight": "loss_player_weight",
        "loss_position_weight": "loss_position_weight",
        "loss_loc_weight": "loss_loc_weight",
        "loss_under_pressure_weight": "loss_under_pressure_weight",
        "loss_possession_change_weight": "loss_possession_change_weight",
        "delta_t_epsilon": "delta_t_epsilon",
        "delta_t_huber_delta": "delta_t_huber_delta",
        "loc_huber_delta": "loc_huber_delta",
    }
    
    for config_key, gpt_key in config_mapping.items():
        if config_key in config_dict:
            gpt_config_params[gpt_key] = config_dict[config_key]
    
    # Infer missing parameters from state dict (prioritize state_dict over config)
    if "vocab_size" not in gpt_config_params:
        if "lm_head.weight" in state_dict:
            gpt_config_params["vocab_size"] = state_dict["lm_head.weight"].shape[0]
        elif "transformer.wte.weight" in state_dict:
            gpt_config_params["vocab_size"] = state_dict["transformer.wte.weight"].shape[0]
    
    if "n_embd" not in gpt_config_params:
        if "transformer.wte.weight" in state_dict:
            gpt_config_params["n_embd"] = state_dict["transformer.wte.weight"].shape[1]
    
    # Note: No wpe in new model (time features handle ordering)
    if "block_size" not in gpt_config_params:
        # Default to 1024 since there's no wpe to infer from
        gpt_config_params["block_size"] = config_dict.get("block_size", 1024)
    
    if "n_layer" not in gpt_config_params:
        block_keys = [k for k in state_dict.keys() if k.startswith("transformer.h.")]
        if block_keys:
            layer_indices = set()
            for k in block_keys:
                parts = k.split(".")
                if len(parts) >= 3:
                    try:
                        layer_indices.add(int(parts[2]))
                    except ValueError:
                        pass
            if layer_indices:
                gpt_config_params["n_layer"] = max(layer_indices) + 1
    
    if "n_head" not in gpt_config_params:
        attn_keys = [k for k in state_dict.keys() if "attn.c_attn.weight" in k]
        if attn_keys:
            weight_shape = state_dict[attn_keys[0]].shape
            if len(weight_shape) == 2 and weight_shape[0] == 3 * weight_shape[1]:
                n_embd = weight_shape[1]
                for n_head in [8, 12, 16, 20, 24, 32]:
                    if n_embd % n_head == 0:
                        gpt_config_params["n_head"] = n_head
                        break
    
    # Infer continuous features from cont_mlp
    if "cont_mlp.0.weight" in state_dict:
        gpt_config_params["num_cont_features"] = state_dict["cont_mlp.0.weight"].shape[1]

    allowed_discrete = ["team", "player", "position"]
    input_heads = set(gpt_config_params.get("discrete_input_heads") or [])
    output_heads = set(gpt_config_params.get("discrete_output_heads") or [])

    if "team_embed.weight" in state_dict:
        gpt_config_params["team_vocab_size"] = state_dict["team_embed.weight"].shape[0]
        input_heads.add("team")
    if "team_season_embed.weight" in state_dict:
        gpt_config_params["team_season_vocab_size"] = state_dict["team_season_embed.weight"].shape[0]
        gpt_config_params["use_team_season_context"] = True
    if "player_embed.weight" in state_dict:
        gpt_config_params["player_vocab_size"] = state_dict["player_embed.weight"].shape[0]
        input_heads.add("player")
    if "position_embed.weight" in state_dict:
        gpt_config_params["position_vocab_size"] = state_dict["position_embed.weight"].shape[0]
        input_heads.add("position")

    if "team_head.weight" in state_dict:
        gpt_config_params["team_vocab_size"] = state_dict["team_head.weight"].shape[0]
        output_heads.add("team")
    if "player_head.weight" in state_dict:
        gpt_config_params["player_vocab_size"] = state_dict["player_head.weight"].shape[0]
        output_heads.add("player")
    if "position_head.weight" in state_dict:
        gpt_config_params["position_vocab_size"] = state_dict["position_head.weight"].shape[0]
        output_heads.add("position")
    if (
        "active_lineup_context_mlp.0.weight" in state_dict
        or "active_lineup_context_mlp.2.weight" in state_dict
    ):
        gpt_config_params["use_active_lineup_context"] = True
    if (
        "spatial_point_mlp.0.weight" in state_dict
        or "spatial_context_mlp.0.weight" in state_dict
    ):
        gpt_config_params["use_spatial_context"] = True

    gpt_config_params["discrete_input_heads"] = [h for h in allowed_discrete if h in input_heads]
    gpt_config_params["discrete_output_heads"] = [h for h in allowed_discrete if h in output_heads]
    
    # Infer wide_ffn_layers and MoE configuration
    if "n_embd" in gpt_config_params:
        n_embd = gpt_config_params["n_embd"]
        wide_ffn_layers = []
        moe_detected = False
        
        for layer_idx in range(gpt_config_params.get("n_layer", 20)):
            router_key = f"transformer.h.{layer_idx}.mlp.router.weight"
            expert_0_key = f"transformer.h.{layer_idx}.mlp.experts.0.c_fc.weight"
            
            if router_key in state_dict or expert_0_key in state_dict:
                moe_detected = True
                wide_ffn_layers.append(layer_idx)
                
                expert_count = 0
                while f"transformer.h.{layer_idx}.mlp.experts.{expert_count}.c_fc.weight" in state_dict:
                    expert_count += 1
                if expert_count > 0:
                    gpt_config_params["num_moe_experts"] = expert_count
                    if layer_idx == wide_ffn_layers[0]:
                        print(f"  → Detected MoE: {expert_count} experts in layer {layer_idx}")
            else:
                c_fc_key = f"transformer.h.{layer_idx}.mlp.c_fc.weight"
                if c_fc_key in state_dict:
                    ffn_size = state_dict[c_fc_key].shape[0]
                    if ffn_size == 16 * n_embd:
                        wide_ffn_layers.append(layer_idx)
        
        if wide_ffn_layers:
            gpt_config_params["wide_ffn_layers"] = wide_ffn_layers
    
    # Set defaults for missing required parameters
    defaults = {
        "vocab_size": 50304,
        "block_size": 1024,
        "n_layer": 12,
        "n_head": 12,
        "n_embd": 768,
        "dropout": 0.0,
        "bias": True,
        "use_relative_attention_bias": False,
        "relative_attention_distance_buckets": None,
        "relative_attention_time_buckets": None,
        "wide_ffn_layers": None,
        "num_moe_experts": 8,
        "num_experts_per_token": None,
        "num_cont_features": 0,
        "team_vocab_size": 0,
        "team_season_vocab_size": 0,
        "player_vocab_size": 0,
        "position_vocab_size": 0,
        "discrete_input_heads": [],
        "discrete_output_heads": [],
        "use_active_lineup_context": False,
        "use_spatial_context": False,
        "use_team_season_context": False,
        "team_season_alpha": 0.1,
        "loss_event_weight": 1.0,
        "loss_delta_t_weight": 0.0,
        "loss_soft_condition_weight": 0.0,
        "loss_team_weight": 1.0,
        "loss_player_weight": 1.0,
        "loss_position_weight": 1.0,
        "loss_loc_weight": 0.0,
        "loss_under_pressure_weight": 0.0,
        "loss_possession_change_weight": 0.0,
        "delta_t_epsilon": 1e-3,
        "delta_t_huber_delta": 1.0,
        "loc_huber_delta": 1.0,
    }
    
    for key, default_value in defaults.items():
        if key not in gpt_config_params:
            gpt_config_params[key] = default_value
    
    # If MoE is detected but num_experts_per_token is not set
    if gpt_config_params.get("num_moe_experts", 0) > 0:
        if gpt_config_params.get("num_experts_per_token") is None:
            if "num_experts_per_token" in config_dict and config_dict["num_experts_per_token"] is not None:
                gpt_config_params["num_experts_per_token"] = config_dict["num_experts_per_token"]
                print(f"  → Loaded num_experts_per_token from checkpoint config: {gpt_config_params['num_experts_per_token']}")
            else:
                gpt_config_params["num_experts_per_token"] = 2
                print(f"  ⚠ Warning: num_experts_per_token not found in checkpoint config, using default: 2")
    
    # Check if heads exist in state_dict to determine loss weights
    if "delta_t_head.weight" in state_dict:
        gpt_config_params["loss_delta_t_weight"] = 1.0
    if "loc_head.weight" in state_dict:
        gpt_config_params["loss_loc_weight"] = 1.0
    if "under_pressure_head.weight" in state_dict:
        gpt_config_params["loss_under_pressure_weight"] = 1.0
    if "possession_change_head.weight" in state_dict:
        gpt_config_params["loss_possession_change_weight"] = 1.0
    
    # Debug: Print MoE configuration if detected
    if gpt_config_params.get("num_moe_experts", 0) > 0 and gpt_config_params.get("wide_ffn_layers"):
        print(f"  → Detected MoE configuration:")
        print(f"     - num_moe_experts: {gpt_config_params['num_moe_experts']}")
        print(f"     - num_experts_per_token: {gpt_config_params.get('num_experts_per_token', 'None')}")
        print(f"     - wide_ffn_layers (MoE layers): {gpt_config_params.get('wide_ffn_layers', [])}")
        
        if gpt_config_params.get("num_experts_per_token") is None:
            raise ValueError("num_experts_per_token must be set when num_moe_experts > 0")
        if gpt_config_params.get("wide_ffn_layers") is None or len(gpt_config_params.get("wide_ffn_layers", [])) == 0:
            raise ValueError("wide_ffn_layers must be set when num_moe_experts > 0")
    
    # Create config and model
    gpt_config = GPTConfig(**gpt_config_params)
    model = GPT(gpt_config)
    
    # Load state dict with strict=False
    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
    if missing_keys:
        print(f"  ⚠ Warning: Missing keys ({len(missing_keys)} total):")
        moe_missing = [k for k in missing_keys if "experts" in k or "router" in k]
        other_missing = [k for k in missing_keys if k not in moe_missing]
        if moe_missing:
            print(f"     - MoE-related ({len(moe_missing)}): {moe_missing[:3]}..." if len(moe_missing) > 3 else f"     - MoE-related: {moe_missing}")
        if other_missing:
            print(f"     - Other ({len(other_missing)}): {other_missing[:3]}..." if len(other_missing) > 3 else f"     - Other: {other_missing}")
    if unexpected_keys:
        print(f"  ⚠ Warning: Unexpected keys ({len(unexpected_keys)} total): {unexpected_keys[:5]}..." if len(unexpected_keys) > 5 else f"  ⚠ Warning: Unexpected keys: {unexpected_keys}")
    
    model.eval()
    model.to(device)
    
    print(f"✓ Model loaded: {model.get_num_params() / 1e6:.2f}M parameters")
    return model, config_dict


def resolve_cont_feature_order(config_dict: Dict[str, object], num_cont_features: int) -> List[str]:
    """Resolve continuous feature ordering from checkpoint config (aux_input_mode)."""
    aux_input_mode = config_dict.get("aux_input_mode")
    if aux_input_mode is not None:
        allowed_cont_inputs = {
            "abs_time",
            "time",
            "delta_t",
            "loc",
            "goals",
            "home_goals",
            "away_goals",
            "lead_trail",
            "under_pressure",
            "possession_change",
        }
        aux_input_mode_normalized = str(aux_input_mode).strip().lower()
        if aux_input_mode_normalized in {"none", ""}:
            extra_inputs: List[str] = []
        elif aux_input_mode_normalized == "all":
            extra_inputs = ["loc", "goals"]
        else:
            extra_inputs = [item.strip().lower() for item in aux_input_mode_normalized.split(",") if item.strip()]

        normalized_inputs = ["abs_time" if name == "time" else name for name in extra_inputs]
        invalid_inputs = sorted(set(normalized_inputs) - allowed_cont_inputs)
        if invalid_inputs:
            raise ValueError(f"Unknown aux inputs in checkpoint: {invalid_inputs}. Allowed: {sorted(allowed_cont_inputs)}.")

        extras = set(normalized_inputs)

        cont_feature_order: List[str] = []
        if "loc" in extras:
            cont_feature_order.append("loc")
        cont_feature_order.append("abs_time")
        if "delta_t" in extras:
            cont_feature_order.append("delta_t")
        if "goals" in extras:
            cont_feature_order.extend(["home_goals", "away_goals"])
        else:
            if "home_goals" in extras:
                cont_feature_order.append("home_goals")
            if "away_goals" in extras:
                cont_feature_order.append("away_goals")
        if "lead_trail" in extras:
            cont_feature_order.append("lead_trail")
        if "under_pressure" in extras:
            cont_feature_order.append("under_pressure")
        if "possession_change" in extras:
            cont_feature_order.append("possession_change")
    else:
        if num_cont_features == 0:
            cont_feature_order = []
        elif num_cont_features == 1:
            cont_feature_order = ["abs_time"]
        elif num_cont_features == 2:
            cont_feature_order = ["abs_time", "delta_t"]
        elif num_cont_features == 6:
            cont_feature_order = ["loc", "abs_time", "delta_t", "home_goals", "away_goals"]
        elif num_cont_features == 7:
            cont_feature_order = ["loc", "abs_time", "delta_t", "home_goals", "away_goals", "lead_trail"]
        elif num_cont_features == 8:
            cont_feature_order = [
                "loc",
                "abs_time",
                "delta_t",
                "home_goals",
                "away_goals",
                "under_pressure",
                "possession_change",
            ]
        elif num_cont_features == 9:
            cont_feature_order = [
                "loc",
                "abs_time",
                "delta_t",
                "home_goals",
                "away_goals",
                "lead_trail",
                "under_pressure",
                "possession_change",
            ]
        else:
            raise ValueError(
                "Unable to infer cont feature order without aux_input_mode. "
                f"num_cont_features={num_cont_features}."
            )

    expected = sum(2 if name == "loc" else 1 for name in cont_feature_order)
    if expected != num_cont_features and "delta_t" not in cont_feature_order and num_cont_features == expected + 1:
        cont_feature_order.append("delta_t")
        expected = sum(2 if name == "loc" else 1 for name in cont_feature_order)
    if expected != num_cont_features:
        raise ValueError(
            f"cont_feature_order {cont_feature_order} does not match num_cont_features={num_cont_features}."
        )
    return cont_feature_order


def resolve_discrete_heads(
    config_dict: Dict[str, object],
    key_name: str,
    fallback: Sequence[str],
) -> List[str]:
    allowed = ["team", "player", "position"]
    value = config_dict.get(key_name)
    if value is None:
        value = config_dict.get(key_name.replace("aux_", ""))
    if value is None:
        return [head for head in allowed if head in set(fallback)]
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"", "none"}:
            return []
        if normalized == "all":
            return list(allowed)
        items = [item.strip().lower() for item in normalized.split(",") if item.strip()]
    elif isinstance(value, (list, tuple, set)):
        items = [str(item).strip().lower() for item in value if str(item).strip()]
    else:
        raise TypeError(f"{key_name} must be a list or string, got {type(value)}")
    invalid = sorted(set(items) - set(allowed))
    if invalid:
        raise ValueError(f"Unknown {key_name} entries: {invalid}. Allowed: {allowed}.")
    seen = set()
    ordered: List[str] = []
    for item in items:
        if item not in seen:
            ordered.append(item)
            seen.add(item)
    return ordered


def resolve_context_flag(
    config_dict: Dict[str, object],
    key_name: str,
    fallback: bool,
) -> bool:
    return resolve_bool_config(config_dict, key_name, fallback)


def get_all_predictions(
    model: GPT,
    x: torch.Tensor,
    cont_features: Optional[torch.Tensor] = None,
    time_values: Optional[torch.Tensor] = None,
    inputs_team: Optional[torch.Tensor] = None,
    inputs_team_season: Optional[torch.Tensor] = None,
    inputs_home_away: Optional[torch.Tensor] = None,
    inputs_player: Optional[torch.Tensor] = None,
    inputs_position: Optional[torch.Tensor] = None,
    lineup_home_player_ids: Optional[torch.Tensor] = None,
    lineup_away_player_ids: Optional[torch.Tensor] = None,
    lineup_home_mask: Optional[torch.Tensor] = None,
    lineup_away_mask: Optional[torch.Tensor] = None,
    spatial_home_xy: Optional[torch.Tensor] = None,
    spatial_away_xy: Optional[torch.Tensor] = None,
    spatial_home_mask: Optional[torch.Tensor] = None,
    spatial_away_mask: Optional[torch.Tensor] = None,
    active_team_ids: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """
    Get predictions from event, delta-t, and discrete auxiliary heads.
    """
    # Clamp indices to valid ranges
    x = torch.clamp(x, 0, model.config.vocab_size - 1)

    # Build embeddings
    tok_emb = model.transformer.wte(x)
    x_emb = tok_emb

    # Add continuous features (time features for ordering)
    if model.cont_mlp is not None and cont_features is not None:
        x_emb = x_emb + model.cont_mlp(cont_features)

    if model.team_embed is not None:
        if inputs_team is None:
            inputs_team = torch.zeros_like(x)
        inputs_team = torch.clamp(inputs_team, 0, model.config.team_vocab_size - 1)
        x_emb = x_emb + model.team_embed(inputs_team)
    if model.team_season_embed is not None:
        if inputs_team_season is None:
            inputs_team_season = torch.zeros_like(x)
        inputs_team_season = torch.clamp(inputs_team_season, 0, model.config.team_season_vocab_size - 1)
        x_emb = x_emb + model.team_season_alpha * model.team_season_embed(inputs_team_season)
    if model.home_away_embed is not None:
        if inputs_home_away is None:
            inputs_home_away = torch.zeros_like(x)
        inputs_home_away = torch.clamp(inputs_home_away, 0, 2)
        x_emb = x_emb + model.home_away_embed(inputs_home_away)
    if model.player_embed is not None:
        if inputs_player is None:
            inputs_player = torch.zeros_like(x)
        inputs_player = torch.clamp(inputs_player, 0, model.config.player_vocab_size - 1)
        x_emb = x_emb + model.player_embed(inputs_player)
    if model.position_embed is not None:
        if inputs_position is None:
            inputs_position = torch.zeros_like(x)
        inputs_position = torch.clamp(inputs_position, 0, model.config.position_vocab_size - 1)
        x_emb = x_emb + model.position_embed(inputs_position)

    if (
        model.use_active_lineup_context
        and model.active_player_embed is not None
        and model.active_lineup_context_mlp is not None
        and lineup_home_player_ids is not None
        and lineup_away_player_ids is not None
    ):
        home_ids = torch.clamp(
            lineup_home_player_ids.to(device=x.device, dtype=torch.long),
            min=0,
            max=max(model.config.player_vocab_size - 1, 0),
        )
        away_ids = torch.clamp(
            lineup_away_player_ids.to(device=x.device, dtype=torch.long),
            min=0,
            max=max(model.config.player_vocab_size - 1, 0),
        )
        home_mask = (
            lineup_home_mask.to(device=x.device).float()
            if lineup_home_mask is not None
            else torch.ones_like(home_ids, dtype=torch.float32, device=x.device)
        )
        away_mask = (
            lineup_away_mask.to(device=x.device).float()
            if lineup_away_mask is not None
            else torch.ones_like(away_ids, dtype=torch.float32, device=x.device)
        )
        home_player_vec = model._masked_mean(model.active_player_embed(home_ids), home_mask)
        away_player_vec = model._masked_mean(model.active_player_embed(away_ids), away_mask)
        own_player_vec, opp_player_vec = model._select_own_opp(
            home_player_vec,
            away_player_vec,
            inputs_home_away,
        )
        lineup_context = torch.cat(
            [own_player_vec, opp_player_vec, own_player_vec - opp_player_vec],
            dim=-1,
        )
        x_emb = x_emb + model.active_lineup_context_mlp(lineup_context)

    if (
        model.use_spatial_context
        and model.spatial_point_mlp is not None
        and model.spatial_context_mlp is not None
        and spatial_home_xy is not None
        and spatial_away_xy is not None
    ):
        home_xy = spatial_home_xy.to(device=x.device, dtype=torch.float32)
        away_xy = spatial_away_xy.to(device=x.device, dtype=torch.float32)
        home_spatial_mask = (
            spatial_home_mask.to(device=x.device).float()
            if spatial_home_mask is not None
            else torch.ones(home_xy.shape[:-1], device=x.device, dtype=torch.float32)
        )
        away_spatial_mask = (
            spatial_away_mask.to(device=x.device).float()
            if spatial_away_mask is not None
            else torch.ones(away_xy.shape[:-1], device=x.device, dtype=torch.float32)
        )

        home_spatial_vec = model._masked_mean(model.spatial_point_mlp(home_xy), home_spatial_mask)
        away_spatial_vec = model._masked_mean(model.spatial_point_mlp(away_xy), away_spatial_mask)
        own_spatial_vec, opp_spatial_vec = model._select_own_opp(
            home_spatial_vec,
            away_spatial_vec,
            inputs_home_away,
        )
        if inputs_home_away is None:
            own_count = torch.zeros(home_spatial_mask.shape[:2], dtype=torch.float32, device=x.device)
            opp_count = torch.zeros(home_spatial_mask.shape[:2], dtype=torch.float32, device=x.device)
        else:
            own_count = torch.where(
                (inputs_home_away == 1),
                home_spatial_mask.mean(dim=-1),
                torch.where(
                    (inputs_home_away == 2),
                    away_spatial_mask.mean(dim=-1),
                    torch.zeros_like(inputs_home_away, dtype=torch.float32),
                ),
            )
            opp_count = torch.where(
                (inputs_home_away == 1),
                away_spatial_mask.mean(dim=-1),
                torch.where(
                    (inputs_home_away == 2),
                    home_spatial_mask.mean(dim=-1),
                    torch.zeros_like(inputs_home_away, dtype=torch.float32),
                ),
            )
        spatial_context = torch.cat(
            [
                own_spatial_vec,
                opp_spatial_vec,
                own_spatial_vec - opp_spatial_vec,
                own_count.unsqueeze(-1),
                opp_count.unsqueeze(-1),
            ],
            dim=-1,
        )
        has_spatial = ((home_spatial_mask.sum(dim=-1) + away_spatial_mask.sum(dim=-1)) > 0).float().unsqueeze(-1)
        x_emb = x_emb + has_spatial * model.spatial_context_mlp(spatial_context)

    x_emb = model.transformer.drop(x_emb)

    # Forward through transformer
    for block in model.transformer.h:
        x_emb = block(x_emb, time_values=time_values)
    x_emb = model.transformer.ln_f(x_emb)

    predictions: Dict[str, torch.Tensor] = {}
    predictions["hidden_state"] = x_emb
    predictions["event_logits"] = model.lm_head(x_emb)  # (b, t, vocab_size)

    pred_event_ids = predictions["event_logits"].argmax(dim=-1)
    x_conditioned = x_emb + model.event_condition_embed(pred_event_ids)

    if model.delta_t_head is not None:
        pred_log_delta_t = model.delta_t_head(x_conditioned)[..., 0]
        predictions["delta_t_log"] = pred_log_delta_t
        epsilon = getattr(model.config, "delta_t_epsilon", 1e-3)
        predictions["delta_t"] = torch.exp(pred_log_delta_t) - epsilon
        predictions["delta_t"] = torch.clamp(predictions["delta_t"], min=0.0)
    else:
        predictions["delta_t_log"] = None
        predictions["delta_t"] = None

    if model.loc_head is not None:
        pred_loc_xy = model.loc_head(x_conditioned)
        pred_loc_xy[..., 0] = torch.clamp(pred_loc_xy[..., 0], min=0.0, max=LOC_X_MAX)
        pred_loc_xy[..., 1] = torch.clamp(pred_loc_xy[..., 1], min=0.0, max=LOC_Y_MAX)
        predictions["loc_xy"] = pred_loc_xy
    else:
        predictions["loc_xy"] = None

    if model.team_head is not None:
        full_team_logits = model.team_head(x_conditioned)
        predictions["team_logits"] = model.restrict_team_logits(full_team_logits, active_team_ids)
    else:
        predictions["team_logits"] = None
    predictions["player_logits"] = model.player_head(x_conditioned) if model.player_head is not None else None
    predictions["position_logits"] = model.position_head(x_conditioned) if model.position_head is not None else None
    if model.under_pressure_head is not None:
        predictions["under_pressure_prob"] = torch.sigmoid(model.under_pressure_head(x_conditioned)[..., 0])
    else:
        predictions["under_pressure_prob"] = None
    if model.possession_change_head is not None:
        predictions["possession_change_prob"] = torch.sigmoid(model.possession_change_head(x_conditioned)[..., 0])
    else:
        predictions["possession_change_prob"] = None

    return predictions


def get_candidate_conditioned_predictions(
    model: GPT,
    hidden_last: torch.Tensor,
    candidate_event_ids: torch.Tensor,
    active_team_ids: torch.Tensor,
) -> Dict[str, Optional[torch.Tensor]]:
    candidate_hidden = hidden_last.unsqueeze(0) + model.event_condition_embed(candidate_event_ids)
    candidate_predictions: Dict[str, Optional[torch.Tensor]] = {
        "hidden": candidate_hidden,
        "delta_t": None,
        "loc_xy": None,
        "team_logits": None,
        "player_logits": None,
        "position_logits": None,
        "under_pressure_prob": None,
        "possession_change_prob": None,
    }

    if model.delta_t_head is not None:
        epsilon = getattr(model.config, "delta_t_epsilon", 1e-3)
        pred_log_delta_t = model.delta_t_head(candidate_hidden)[..., 0]
        candidate_predictions["delta_t"] = torch.clamp(torch.exp(pred_log_delta_t) - epsilon, min=0.0)
    if model.loc_head is not None:
        pred_loc_xy = model.loc_head(candidate_hidden)
        pred_loc_xy[..., 0] = torch.clamp(pred_loc_xy[..., 0], min=0.0, max=LOC_X_MAX)
        pred_loc_xy[..., 1] = torch.clamp(pred_loc_xy[..., 1], min=0.0, max=LOC_Y_MAX)
        candidate_predictions["loc_xy"] = pred_loc_xy
    if model.team_head is not None:
        full_team_logits = model.team_head(candidate_hidden)
        candidate_predictions["team_logits"] = torch.index_select(full_team_logits, dim=-1, index=active_team_ids)
    if model.player_head is not None:
        candidate_predictions["player_logits"] = model.player_head(candidate_hidden)
    if model.position_head is not None:
        candidate_predictions["position_logits"] = model.position_head(candidate_hidden)
    if model.under_pressure_head is not None:
        candidate_predictions["under_pressure_prob"] = torch.sigmoid(model.under_pressure_head(candidate_hidden)[..., 0])
    if model.possession_change_head is not None:
        candidate_predictions["possession_change_prob"] = torch.sigmoid(
            model.possession_change_head(candidate_hidden)[..., 0]
        )
    return candidate_predictions


def sample_from_logits(
    logits: torch.Tensor, temperature: float = 1.0, top_k: Optional[int] = None
) -> int:
    """
    Sample a categorical value from logits.
    
    Args:
        logits: (vocab_size,) or (num_classes,) logits for the next token/class
        temperature: Sampling temperature
        top_k: If not None, only sample from top-k tokens
        
    Returns:
        Sampled class id
    """
    logits = logits / temperature

    if top_k is not None:
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits[logits < v[-1]] = -float("Inf")

    probs = F.softmax(logits, dim=-1)
    next_id = torch.multinomial(probs, num_samples=1)
    return int(next_id.item())


def parse_fused_event_token(token: str) -> Tuple[str, Optional[str]]:
    """
    Parse fused event tokens of the form "event__outcome".

    Returns:
        (event_base, outcome) where outcome may be None if not fused.
    """
    if "__" in token:
        base, outcome = token.split("__", 1)
        return base, outcome
    return token, None


def parse_entity_vocab_id(entity_token: str) -> Optional[int]:
    """Parse source StatsBomb id from vocab token format '<id>:<name>'."""
    if not entity_token:
        return None
    if ":" in entity_token:
        prefix = entity_token.split(":", 1)[0].strip()
        if prefix.isdigit():
            return int(prefix)
    token = entity_token.strip()
    if token.isdigit():
        return int(token)
    return None


def normalize_team_name(team_name: Optional[str]) -> str:
    """Normalize team names for loose matching across metadata/vocab formats."""
    if not team_name:
        return ""
    return " ".join(str(team_name).strip().lower().split())


def normalize_season_token(value: object) -> str:
    token = str(value).strip() if value is not None else ""
    return token if token else "<UNK_SEASON>"


def sparse_xy_to_dense(
    offsets: torch.Tensor,
    values: torch.Tensor,
    num_events: int,
    max_visible_spatial_players: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    dense_xy = torch.zeros(num_events, max_visible_spatial_players, 2, dtype=torch.float32)
    dense_mask = torch.zeros(num_events, max_visible_spatial_players, dtype=torch.uint8)
    if offsets.numel() != num_events + 1:
        return dense_xy, dense_mask
    if values.dim() == 1 and values.numel() == 0:
        return dense_xy, dense_mask
    if values.dim() != 2 or values.size(-1) != 2:
        return dense_xy, dense_mask
    for event_i in range(num_events):
        start_i = int(offsets[event_i].item())
        end_i = int(offsets[event_i + 1].item())
        if end_i <= start_i:
            continue
        event_vals = values[start_i:end_i].to(dtype=torch.float32)
        keep = min(max_visible_spatial_players, int(event_vals.size(0)))
        if keep <= 0:
            continue
        dense_xy[event_i, :keep] = event_vals[:keep]
        dense_mask[event_i, :keep] = 1
    return dense_xy, dense_mask


def resolve_bool_config(config_dict: Dict[str, object], key_name: str, fallback: bool = False) -> bool:
    value = config_dict.get(key_name)
    if value is None:
        return bool(fallback)
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
    return bool(value)


def get_window_id(abs_time: float, half: int) -> int:
    """
    Compute window_id from absolute time and half number.
    
    Window IDs (0-19):
    - 0-8: First half regular time (0-5, 5-10, ..., 40-45 minutes)
    - 9: First half stoppage time (>45 minutes in first half)
    - 10-17: Second half regular time (45-50, ..., 85-90 minutes)
    - 18: Second half stoppage time (>90 minutes in second half)
    - 19: Extra time (half > 2)
    """
    if half > 2:
        return 19  # Extra time
    
    if half == 1:
        if abs_time >= 45.0:
            return 9  # First half stoppage
        window = int(abs_time / 5.0)
        return min(window, 8)  # 0-8 for 0-45 min
    else:  # half == 2
        if abs_time >= 90.0:
            return 18  # Second half stoppage
        # Second half starts at 45 min
        effective_time = abs_time - 45.0
        window = int(effective_time / 5.0)
        return min(10 + window, 17)  # 10-17 for 45-90 min


DEAD_BALL_BASES = {
    "bad_behaviour",
    "foul_committed",
    "foul_won",
    "half_end",
    "half_start",
    "injury_stoppage",
    "offside",
    "player_off",
    "player_on",
    "referee_ball_drop",
    "substitution",
    "tactical_shift",
}
RESTART_PASS_BASES = {"pass_corner", "pass_freekick", "pass_throwin"}
ADMIN_BASES = {"player_off", "player_on", "substitution", "tactical_shift", "referee_ball_drop"}
GOAL_BASES = {"own_goal_against", "own_goal_for"}
LIVE_PLAY_BASES = {
    "50_50",
    "ball_receipt*",
    "ball_recovery",
    "block",
    "carry",
    "clearance",
    "dispossessed",
    "dribble",
    "dribbled_past",
    "duel",
    "error",
    "goal_keeper",
    "interception",
    "miscontrol",
    "pass",
    "shield",
    "shot",
    "shot_penalty",
}


def is_goal_event(base: str, outcome: Optional[str]) -> bool:
    return (base in {"shot", "shot_penalty"} and outcome == "goal") or base in GOAL_BASES


def is_dead_ball_event(base: str) -> bool:
    return base in DEAD_BALL_BASES or base in RESTART_PASS_BASES


def is_live_play_event(base: str) -> bool:
    return base in LIVE_PLAY_BASES


def top_k_event_candidates(logits: torch.Tensor, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
    candidate_k = max(1, min(int(k), logits.size(-1)))
    return torch.topk(logits, candidate_k)


def sample_index_from_logits(logits: torch.Tensor) -> int:
    probs = F.softmax(logits, dim=-1)
    sampled = torch.multinomial(probs, num_samples=1)
    return int(sampled.item())


def compute_lead_trail_tensor(
    home_goals: torch.Tensor,
    away_goals: torch.Tensor,
    home_away_ids: torch.Tensor,
) -> torch.Tensor:
    """Derive acting-team lead/trail flag: -1 trailing, 0 tied, 1 leading."""
    score_diff = home_goals.to(dtype=torch.float32) - away_goals.to(dtype=torch.float32)
    lead_trail = torch.zeros_like(score_diff, dtype=torch.float32)
    home_mask = home_away_ids == 1
    away_mask = home_away_ids == 2
    lead_trail[home_mask] = torch.sign(score_diff[home_mask])
    lead_trail[away_mask] = -torch.sign(score_diff[away_mask])
    return lead_trail


@dataclass
class SimulationState:
    abs_time_current: float
    cumulative_time_minutes: float
    current_half: int
    half_end_count: int
    home_goals: int
    away_goals: int
    last_event_name: str
    last_event_base: str
    last_event_outcome: Optional[str]
    last_team: int
    repeated_event_streak: int = 1
    repeated_base_streak: int = 1
    dead_ball_streak: int = 0
    small_delta_streak: int = 0
    recent_goal_gap_minutes: float = 999.0
    awaiting_half_start: bool = False
    admin_counts: Dict[str, int] = field(default_factory=dict)


@dataclass
class ConstraintEvaluation:
    hard_invalid: bool = False
    hard_reasons: List[str] = field(default_factory=list)
    soft_penalty: float = 0.0
    soft_reasons: Dict[str, float] = field(default_factory=dict)
    realism_penalty: float = 0.0
    realism_reasons: Dict[str, float] = field(default_factory=dict)

    @property
    def total_penalty(self) -> float:
        return self.soft_penalty + self.realism_penalty


@dataclass
class ConstraintSettings:
    hard_validity: bool
    soft_coherence: bool
    realism_scoring: bool
    hard_invalid_penalty: float = 1e9


def initialize_simulation_state(
    context_tokens: torch.Tensor,
    id_to_token: Sequence[str],
    context_abs_time: torch.Tensor,
    context_delta_t: torch.Tensor,
    context_team_ids: torch.Tensor,
    context_home_goals: torch.Tensor,
    context_away_goals: torch.Tensor,
) -> SimulationState:
    half_end_count = 0
    last_event_name = "<UNK>"
    last_event_base = "<unk>"
    last_event_outcome: Optional[str] = None
    repeated_event_streak = 1
    repeated_base_streak = 1
    dead_ball_streak = 0
    small_delta_streak = 0
    admin_counts: Dict[str, int] = {}
    recent_goal_gap_minutes = 999.0

    prev_name: Optional[str] = None
    prev_base: Optional[str] = None
    last_goal_time: Optional[float] = None

    for idx, token_id in enumerate(context_tokens.tolist()):
        if 0 <= token_id < len(id_to_token):
            event_name = id_to_token[token_id]
        else:
            event_name = "<UNK>"
        event_base, event_outcome = parse_fused_event_token(event_name)
        event_base = event_base.lower()
        event_outcome = event_outcome.lower() if event_outcome is not None else None
        if event_base == "half_end":
            half_end_count += 1
        if event_base in ADMIN_BASES:
            admin_counts[event_base] = admin_counts.get(event_base, 0) + 1
        if is_goal_event(event_base, event_outcome):
            last_goal_time = float(context_abs_time[idx].item())

        if prev_name == event_name:
            repeated_event_streak += 1
        else:
            repeated_event_streak = 1
        if prev_base == event_base:
            repeated_base_streak += 1
        else:
            repeated_base_streak = 1

        if is_dead_ball_event(event_base):
            dead_ball_streak += 1
        else:
            dead_ball_streak = 0

        delta_t = float(context_delta_t[idx].item())
        if delta_t <= 1e-3:
            small_delta_streak += 1
        else:
            small_delta_streak = 0

        prev_name = event_name
        prev_base = event_base
        last_event_name = event_name
        last_event_base = event_base
        last_event_outcome = event_outcome

    current_half = 2 if half_end_count >= 1 else 1
    abs_time_current = float(context_abs_time[-1].item()) if len(context_abs_time) > 0 else 0.0
    if last_goal_time is not None:
        recent_goal_gap_minutes = max(0.0, abs_time_current - last_goal_time)
    return SimulationState(
        abs_time_current=abs_time_current,
        cumulative_time_minutes=0.0,
        current_half=current_half,
        half_end_count=half_end_count,
        home_goals=int(context_home_goals[-1].item()) if len(context_home_goals) > 0 else 0,
        away_goals=int(context_away_goals[-1].item()) if len(context_away_goals) > 0 else 0,
        last_event_name=last_event_name,
        last_event_base=last_event_base,
        last_event_outcome=last_event_outcome,
        last_team=int(context_team_ids[-1].item()) if len(context_team_ids) > 0 else 0,
        repeated_event_streak=repeated_event_streak,
        repeated_base_streak=repeated_base_streak,
        dead_ball_streak=dead_ball_streak,
        small_delta_streak=small_delta_streak,
        recent_goal_gap_minutes=recent_goal_gap_minutes,
        awaiting_half_start=False,
        admin_counts=admin_counts,
    )


def evaluate_event_candidate(
    state: SimulationState,
    event_name: str,
    event_base: str,
    event_outcome: Optional[str],
    candidate_delta_t: float,
    candidate_team_is_home: Optional[bool],
    settings: ConstraintSettings,
) -> ConstraintEvaluation:
    evaluation = ConstraintEvaluation()

    next_abs_time = state.abs_time_current + max(0.0, candidate_delta_t)
    is_goal = is_goal_event(event_base, event_outcome)

    if settings.hard_validity:
        if event_base == "half_start" and not state.awaiting_half_start:
            evaluation.hard_invalid = True
            evaluation.hard_reasons.append("unexpected_half_start")
        if event_base == "half_end":
            if state.half_end_count == 0 and next_abs_time < 35.0:
                evaluation.hard_invalid = True
                evaluation.hard_reasons.append("early_first_half_end")
            elif state.half_end_count >= 1 and next_abs_time < 85.0:
                evaluation.hard_invalid = True
                evaluation.hard_reasons.append("early_second_half_end")
            elif state.half_end_count >= 2:
                evaluation.hard_invalid = True
                evaluation.hard_reasons.append("extra_half_end")
        if state.awaiting_half_start and event_base not in {"half_start", "player_on", "player_off", "substitution", "tactical_shift"}:
            evaluation.hard_invalid = True
            evaluation.hard_reasons.append("missing_half_restart")
        if candidate_delta_t < 0.0:
            evaluation.hard_invalid = True
            evaluation.hard_reasons.append("negative_delta_t")
        if event_base in ADMIN_BASES:
            cap = {
                "player_on": 12,
                "player_off": 12,
                "substitution": 10,
                "tactical_shift": 8,
                "referee_ball_drop": 4,
            }.get(event_base, 99)
            if state.admin_counts.get(event_base, 0) >= cap:
                evaluation.hard_invalid = True
                evaluation.hard_reasons.append(f"{event_base}_cap")

    if settings.soft_coherence:
        if event_name == state.last_event_name:
            penalty = 0.5 + 0.35 * max(0, state.repeated_event_streak - 1)
            evaluation.soft_penalty += penalty
            evaluation.soft_reasons["repeat_same_event"] = penalty
        elif event_base == state.last_event_base:
            penalty = 0.2 + 0.2 * max(0, state.repeated_base_streak - 1)
            evaluation.soft_penalty += penalty
            evaluation.soft_reasons["repeat_same_base"] = penalty

        if is_dead_ball_event(event_base) and state.dead_ball_streak >= 3:
            penalty = 0.4 + 0.15 * (state.dead_ball_streak - 2)
            evaluation.soft_penalty += penalty
            evaluation.soft_reasons["dead_ball_loop"] = penalty

        if candidate_delta_t <= 1e-3 and is_live_play_event(event_base):
            penalty = 0.35 + 0.1 * state.small_delta_streak
            evaluation.soft_penalty += penalty
            evaluation.soft_reasons["live_play_zero_delta"] = penalty

        if event_base in RESTART_PASS_BASES and state.last_event_base not in {
            "block",
            "clearance",
            "foul_committed",
            "foul_won",
            "half_start",
            "injury_stoppage",
            "offside",
            "referee_ball_drop",
            "shot",
            "shot_penalty",
        }:
            penalty = 0.25
            evaluation.soft_penalty += penalty
            evaluation.soft_reasons["restart_without_trigger"] = penalty

        if event_base == "shot_penalty" and state.last_event_base not in {"foul_committed", "foul_won", "bad_behaviour"}:
            penalty = 0.75
            evaluation.soft_penalty += penalty
            evaluation.soft_reasons["penalty_without_buildup"] = penalty

    if settings.realism_scoring:
        if event_base in {"player_on", "player_off", "substitution", "tactical_shift"} and state.abs_time_current < 25.0:
            penalty = 0.75
            evaluation.realism_penalty += penalty
            evaluation.realism_reasons["early_admin_event"] = penalty

        total_goals = state.home_goals + state.away_goals
        if is_goal and total_goals >= 8:
            penalty = 0.6 + 0.25 * max(0, total_goals - 8)
            evaluation.realism_penalty += penalty
            evaluation.realism_reasons["goal_rate_high"] = penalty

        if is_goal and state.recent_goal_gap_minutes <= 0.5:
            penalty = 0.8
            evaluation.realism_penalty += penalty
            evaluation.realism_reasons["back_to_back_goal"] = penalty

        if event_base == "referee_ball_drop" and state.last_event_base not in {"injury_stoppage", "half_start"}:
            penalty = 0.9
            evaluation.realism_penalty += penalty
            evaluation.realism_reasons["rare_referee_ball_drop"] = penalty

        if event_base == "half_end" and state.current_half == 2 and next_abs_time < 90.0:
            penalty = 0.8
            evaluation.realism_penalty += penalty
            evaluation.realism_reasons["premature_match_end"] = penalty

        if event_base in GOAL_BASES and candidate_team_is_home is None:
            penalty = 0.4
            evaluation.realism_penalty += penalty
            evaluation.realism_reasons["own_goal_without_team"] = penalty

    return evaluation


def update_simulation_state(
    state: SimulationState,
    event_name: str,
    event_base: str,
    event_outcome: Optional[str],
    next_delta_t: float,
    next_team: int,
    next_team_is_home: Optional[bool],
) -> SimulationState:
    next_abs_time = state.abs_time_current + max(0.0, next_delta_t)
    next_cumulative_time = state.cumulative_time_minutes + max(0.0, next_delta_t)
    next_half = state.current_half
    next_half_end_count = state.half_end_count
    next_home_goals = state.home_goals
    next_away_goals = state.away_goals
    awaiting_half_start = state.awaiting_half_start

    if is_goal_event(event_base, event_outcome):
        scoring_is_home = next_team_is_home
        if event_base == "own_goal_against" and scoring_is_home is not None:
            scoring_is_home = not scoring_is_home
        if scoring_is_home is True:
            next_home_goals += 1
        elif scoring_is_home is False:
            next_away_goals += 1

    if event_base == "half_end":
        next_half_end_count += 1
        if next_half_end_count == 1:
            next_half = 2
            awaiting_half_start = True
            next_abs_time = 45.0

    if event_base == "half_start":
        awaiting_half_start = False

    repeated_event_streak = state.repeated_event_streak + 1 if event_name == state.last_event_name else 1
    repeated_base_streak = state.repeated_base_streak + 1 if event_base == state.last_event_base else 1
    dead_ball_streak = state.dead_ball_streak + 1 if is_dead_ball_event(event_base) else 0
    small_delta_streak = state.small_delta_streak + 1 if next_delta_t <= 1e-3 else 0

    admin_counts = dict(state.admin_counts)
    if event_base in ADMIN_BASES:
        admin_counts[event_base] = admin_counts.get(event_base, 0) + 1

    recent_goal_gap_minutes = (
        0.0 if is_goal_event(event_base, event_outcome) else state.recent_goal_gap_minutes + max(0.0, next_delta_t)
    )

    return SimulationState(
        abs_time_current=next_abs_time,
        cumulative_time_minutes=next_cumulative_time,
        current_half=next_half,
        half_end_count=next_half_end_count,
        home_goals=next_home_goals,
        away_goals=next_away_goals,
        last_event_name=event_name,
        last_event_base=event_base,
        last_event_outcome=event_outcome,
        last_team=next_team,
        repeated_event_streak=repeated_event_streak,
        repeated_base_streak=repeated_base_streak,
        dead_ball_streak=dead_ball_streak,
        small_delta_streak=small_delta_streak,
        recent_goal_gap_minutes=recent_goal_gap_minutes,
        awaiting_half_start=awaiting_half_start,
        admin_counts=admin_counts,
    )


def export_events_to_csv(
    generated_tokens: torch.Tensor,
    generated_abs_time: torch.Tensor,
    generated_delta_t: torch.Tensor,
    context_events: int,
    dataset: StatsBombMatchDataset,
    game_index: int,
    simulation_number: int,
    match_id: Optional[str] = None,
    out_subdir: str = "",
) -> Path:
    """Export generated events (event + time only) to CSV."""
    project_dir = Path(__file__).parent
    output_dir = project_dir / "simulated_games" / out_subdir if out_subdir else project_dir / "simulated_games"
    output_dir.mkdir(parents=True, exist_ok=True)

    if match_id:
        csv_filename = f"game_{game_index}_match_{match_id}_sim_{simulation_number}.csv"
    else:
        csv_filename = f"game_{game_index}_sim_{simulation_number}.csv"
    csv_path = output_dir / csv_filename

    generated_tokens = generated_tokens.cpu()
    generated_abs_time = generated_abs_time.cpu()
    generated_delta_t = generated_delta_t.cpu()

    events_meta = dataset.meta.get("events", {})
    id_to_token = events_meta.get("id_to_token", [])

    with open(csv_path, "w", newline="", encoding="utf-8") as csvfile:
        fieldnames = [
            "event_index",
            "is_context",
            "event_id",
            "event_name",
            "abs_time",
            "delta_t",
        ]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        num_events = len(generated_tokens)
        for i in range(num_events):
            event_id = int(generated_tokens[i].item())
            event_name = id_to_token[event_id] if 0 <= event_id < len(id_to_token) else "<UNK>"
            writer.writerow(
                {
                    "event_index": i,
                    "is_context": i < context_events,
                    "event_id": event_id,
                    "event_name": event_name,
                    "abs_time": float(generated_abs_time[i].item()),
                    "delta_t": float(generated_delta_t[i].item()),
                }
            )

    return csv_path


def simulate_game(
    model: GPT,
    dataset: StatsBombMatchDataset,
    game_index: int,
    context_events: int = 255,
    max_events: int = 150000,
    max_time_minutes: float = 3000.0,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    device: torch.device = torch.device("cpu"),
    simulation_number: int = 1,
    home_team_name: str = "Home Team",
    away_team_name: str = "Away Team",
    window_context_mode: str = "sliding",
    window_reset_context: int = 50,
    cont_feature_order: Sequence[str] = (),
    discrete_input_heads: Sequence[str] = (),
    discrete_output_heads: Sequence[str] = (),
    constraint_top_k: int = 64,
    hard_validity: bool = True,
    soft_coherence: bool = True,
    realism_scoring: bool = True,
) -> Dict[str, Any]:
    """
    Simulate a game by generating events autoregressively.
    
    Uses time-based features (abs_time, delta_t) for sequence ordering
    instead of positional embeddings.
    
    Window Context Modes:
    - 'sliding': Continuous sliding window across entire game (ignores 5-min boundaries)
    - 'reset': Resets context at 5-minute window boundaries, keeping last N events
    
    The model was trained on isolated 5-minute windows, so 'reset' mode better
    matches the training distribution but loses long-range context.
    
    Args:
        model: Trained GPT model
        dataset: StatsBombMatchDataset instance
        game_index: Index of the game to use
        context_events: Number of initial events to use as context
        max_events: Maximum number of events to generate
        max_time_minutes: Maximum cumulative time (minutes) before stopping
        temperature: Sampling temperature for event tokens
        top_k: Top-k sampling (None = no limit)
        device: Device to run on
        window_context_mode: 'sliding' or 'reset' for window boundary handling
        window_reset_context: Events to keep when resetting at window boundary
        constraint_top_k: Top-k width for constrained reranking
        hard_validity: Whether to enable hard rule masking
        soft_coherence: Whether to enable soft coherence penalties
        realism_scoring: Whether to enable realism penalties
        
    Returns:
        Dict with simulation results:
        - 'num_events': Number of events generated
        - 'cumulative_time_minutes': Total time accumulated from delta_t predictions
        - 'stopped_reason': 'max_events', 'max_time', or 'final_whistle'
    """
    model.eval()

    # Load the game data
    print(f"Loading game {game_index}...")
    match_metadata = dataset.get_match(game_index, include_tokens=False)
    match_id = match_metadata.get("match_id", "Unknown")
    print(f"  Original match ID: {match_id}")
    tokens = dataset.get_tokens(game_index)
    loc_xy_data = dataset.get_loc_xy(game_index)
    abs_time_data = dataset.get_abs_time(game_index)
    delta_t_data = dataset.get_delta_t(game_index)
    home_goals_data = dataset.get_home_goals(game_index)
    away_goals_data = dataset.get_away_goals(game_index)

    num_total_events = len(tokens)
    print(f"  Total events in game: {num_total_events}")
    print(f"  Home team: {home_team_name}")
    print(f"  Away team: {away_team_name}")

    def _safe_get_discrete(getter, name: str) -> torch.Tensor:
        try:
            data = getter(game_index)
            if data is None or len(data) == 0:
                raise ValueError(f"{name} empty")
            return data
        except (IndexError, KeyError, NotImplementedError, ValueError) as exc:
            print(f"  Warning: {name} missing ({exc}); defaulting to zeros.")
            return torch.zeros(num_total_events, dtype=torch.long)

    team_ids_data = _safe_get_discrete(dataset.get_team_ids, "team_id")
    player_ids_data = _safe_get_discrete(dataset.get_player_ids, "player_id")
    position_ids_data = _safe_get_discrete(dataset.get_position_ids, "position_id")
    need_optional_features = any(name in {"under_pressure", "possession_change"} for name in cont_feature_order)

    def _safe_get_optional(getter, name: str) -> torch.Tensor:
        try:
            data = getter(game_index)
            if data is None or len(data) == 0:
                raise ValueError(f"{name} empty")
            return data
        except (IndexError, KeyError, NotImplementedError, ValueError) as exc:
            print(f"  Warning: {name} missing ({exc}); defaulting to zeros.")
            return torch.zeros(num_total_events, dtype=torch.float32)

    under_pressure_data = (
        _safe_get_optional(dataset.get_under_pressure, "under_pressure")
        if need_optional_features
        else torch.zeros(num_total_events, dtype=torch.float32)
    )
    possession_change_data = (
        _safe_get_optional(dataset.get_possession_change, "possession_change")
        if need_optional_features
        else torch.zeros(num_total_events, dtype=torch.float32)
    )

    if context_events > num_total_events:
        print(
            f"  Warning: context_events ({context_events}) > num_total_events ({num_total_events})"
        )
        context_events = num_total_events

    # Get vocabulary mappings for decoding
    events_meta = dataset.meta.get("events", {})
    token_to_id = events_meta.get("token_to_id", {})
    id_to_token = events_meta.get("id_to_token", [])
    teams_meta = dataset.meta.get("teams", {})
    team_id_to_token = teams_meta.get("id_to_token", [])
    team_vocab_to_sb_id: Dict[int, int] = {}
    team_vocab_to_name: Dict[int, str] = {}
    team_sb_to_vocab_id: Dict[int, int] = {}
    for team_vocab_id, team_token in enumerate(team_id_to_token):
        team_vocab_to_name[team_vocab_id] = str(team_token).strip()
        parsed_team_id = parse_entity_vocab_id(str(team_token))
        if parsed_team_id is not None:
            team_vocab_to_sb_id[team_vocab_id] = parsed_team_id
            team_sb_to_vocab_id[parsed_team_id] = team_vocab_id
    home_team_sb_id = match_metadata.get("home_team_id", match_metadata.get("reference_team_id"))
    away_team_sb_id = match_metadata.get("away_team_id")
    if isinstance(home_team_sb_id, str) and home_team_sb_id.isdigit():
        home_team_sb_id = int(home_team_sb_id)
    if isinstance(away_team_sb_id, str) and away_team_sb_id.isdigit():
        away_team_sb_id = int(away_team_sb_id)
    if not isinstance(home_team_sb_id, int):
        home_team_sb_id = None
    if not isinstance(away_team_sb_id, int):
        away_team_sb_id = None
    home_team_name_normalized = normalize_team_name(home_team_name)
    away_team_name_normalized = normalize_team_name(away_team_name)

    def team_is_home(team_vocab_id: int) -> Optional[bool]:
        parsed_team_id = team_vocab_to_sb_id.get(team_vocab_id)
        if parsed_team_id is not None and home_team_sb_id is not None and parsed_team_id == home_team_sb_id:
            return True
        if parsed_team_id is not None and away_team_sb_id is not None and parsed_team_id == away_team_sb_id:
            return False
        team_name = team_vocab_to_name.get(team_vocab_id)
        if not team_name:
            return None
        if normalize_team_name(team_name) == home_team_name_normalized:
            return True
        if normalize_team_name(team_name) == away_team_name_normalized:
            return False
        return None

    home_away_values: List[int] = []
    for team_vocab_id in team_ids_data.tolist():
        is_home = team_is_home(int(team_vocab_id))
        home_away_values.append(1 if is_home is True else 2 if is_home is False else 0)
    home_away_ids_data = torch.tensor(home_away_values, dtype=torch.long, device=device)
    active_team_ids_list: List[int] = []
    for team_sb_id in (home_team_sb_id, away_team_sb_id):
        if isinstance(team_sb_id, int):
            team_vocab_id = team_sb_to_vocab_id.get(team_sb_id)
            if team_vocab_id is not None and team_vocab_id not in active_team_ids_list:
                active_team_ids_list.append(team_vocab_id)
    for team_vocab_id in team_ids_data.tolist():
        team_vocab_id_int = int(team_vocab_id)
        if team_vocab_id_int == 0 or team_vocab_id_int in active_team_ids_list:
            continue
        active_team_ids_list.append(team_vocab_id_int)
        if len(active_team_ids_list) == 2:
            break
    while len(active_team_ids_list) < 2:
        active_team_ids_list.append(active_team_ids_list[-1] if active_team_ids_list else 0)
    active_team_ids = torch.tensor(active_team_ids_list[:2], dtype=torch.long, device=device)

    season_token = normalize_season_token(match_metadata.get("season"))
    season_to_id: Dict[str, int] = {}
    if getattr(dataset, "match_metadata", None):
        season_tokens = set()
        for item in dataset.match_metadata:
            if not isinstance(item, dict):
                continue
            candidate = normalize_season_token(item.get("season"))
            if candidate != "<UNK_SEASON>":
                season_tokens.add(candidate)
        season_to_id = {
            token: idx + 1
            for idx, token in enumerate(sorted(season_tokens))
        }
    team_season_stride = max(len(team_id_to_token) - 1, 0)
    season_id = season_to_id.get(season_token, 0)

    def compute_team_season_ids(team_ids: torch.Tensor) -> torch.Tensor:
        team_season_ids = torch.zeros_like(team_ids, dtype=torch.long)
        if season_id <= 0 or team_season_stride <= 0:
            return team_season_ids
        valid_team_mask = (team_ids > 0) & (team_ids < len(team_id_to_token))
        if valid_team_mask.any():
            valid_team_ids = team_ids[valid_team_mask].to(dtype=torch.long)
            team_season_ids[valid_team_mask] = (
                1
                + (season_id - 1) * team_season_stride
                + (valid_team_ids - 1)
            )
        return team_season_ids

    use_active_lineup_context = bool(getattr(model.config, "use_active_lineup_context", False))
    use_spatial_context = bool(getattr(model.config, "use_spatial_context", False))
    use_team_season_context = bool(getattr(model.config, "use_team_season_context", False))
    max_visible_spatial_players = int(model_config.get("max_visible_spatial_players", 11))

    def _safe_get_optional_context(getter, name: str, fallback: torch.Tensor) -> torch.Tensor:
        try:
            data = getter(game_index)
            if data is None:
                raise ValueError(f"{name} missing")
            return data
        except (IndexError, KeyError, NotImplementedError, ValueError) as exc:
            print(f"  Warning: {name} missing ({exc}); defaulting to zeros.")
            return fallback

    lineup_home_player_ids_data = torch.zeros(num_total_events, 11, dtype=torch.long)
    lineup_away_player_ids_data = torch.zeros(num_total_events, 11, dtype=torch.long)
    lineup_home_mask_data = torch.zeros(num_total_events, 11, dtype=torch.uint8)
    lineup_away_mask_data = torch.zeros(num_total_events, 11, dtype=torch.uint8)
    if use_active_lineup_context:
        lineup_home_state_ids = _safe_get_optional_context(
            dataset.get_lineup_home_state_ids,
            "lineup_home_state_ids",
            torch.zeros(num_total_events, dtype=torch.long),
        )
        lineup_away_state_ids = _safe_get_optional_context(
            dataset.get_lineup_away_state_ids,
            "lineup_away_state_ids",
            torch.zeros(num_total_events, dtype=torch.long),
        )
        lineup_state_players = _safe_get_optional_context(
            dataset.get_lineup_state_players,
            "lineup_state_players",
            torch.zeros(1, 11, dtype=torch.long),
        ).to(dtype=torch.long)
        lineup_state_masks = _safe_get_optional_context(
            dataset.get_lineup_state_masks,
            "lineup_state_masks",
            torch.zeros(1, 11, dtype=torch.uint8),
        ).to(dtype=torch.uint8)
        if lineup_state_players.dim() != 2 or lineup_state_players.size(-1) != 11:
            lineup_state_players = torch.zeros(1, 11, dtype=torch.long)
            lineup_state_masks = torch.zeros(1, 11, dtype=torch.uint8)
        if lineup_state_masks.dim() != 2 or lineup_state_masks.size(-1) != 11:
            lineup_state_masks = torch.zeros_like(lineup_state_players, dtype=torch.uint8)
        max_state_id = max(int(lineup_state_players.size(0)) - 1, 0)
        lineup_home_state_ids = torch.clamp(lineup_home_state_ids.to(dtype=torch.long), 0, max_state_id)
        lineup_away_state_ids = torch.clamp(lineup_away_state_ids.to(dtype=torch.long), 0, max_state_id)
        lineup_home_player_ids_data = lineup_state_players[lineup_home_state_ids]
        lineup_away_player_ids_data = lineup_state_players[lineup_away_state_ids]
        lineup_home_mask_data = lineup_state_masks[lineup_home_state_ids]
        lineup_away_mask_data = lineup_state_masks[lineup_away_state_ids]

    spatial_home_xy_data = torch.zeros(num_total_events, max_visible_spatial_players, 2, dtype=torch.float32)
    spatial_away_xy_data = torch.zeros(num_total_events, max_visible_spatial_players, 2, dtype=torch.float32)
    spatial_home_mask_data = torch.zeros(num_total_events, max_visible_spatial_players, dtype=torch.uint8)
    spatial_away_mask_data = torch.zeros(num_total_events, max_visible_spatial_players, dtype=torch.uint8)
    if use_spatial_context:
        spatial_home_offsets = _safe_get_optional_context(
            dataset.get_spatial_home_offsets,
            "spatial_home_offsets",
            torch.zeros(num_total_events + 1, dtype=torch.int32),
        )
        spatial_home_values = _safe_get_optional_context(
            dataset.get_spatial_home_xy_values,
            "spatial_home_xy_values",
            torch.zeros(0, 2, dtype=torch.float32),
        )
        spatial_away_offsets = _safe_get_optional_context(
            dataset.get_spatial_away_offsets,
            "spatial_away_offsets",
            torch.zeros(num_total_events + 1, dtype=torch.int32),
        )
        spatial_away_values = _safe_get_optional_context(
            dataset.get_spatial_away_xy_values,
            "spatial_away_xy_values",
            torch.zeros(0, 2, dtype=torch.float32),
        )
        spatial_home_xy_data, spatial_home_mask_data = sparse_xy_to_dense(
            spatial_home_offsets,
            spatial_home_values,
            num_total_events,
            max_visible_spatial_players,
        )
        spatial_away_xy_data, spatial_away_mask_data = sparse_xy_to_dense(
            spatial_away_offsets,
            spatial_away_values,
            num_total_events,
            max_visible_spatial_players,
        )

    # Get initial context
    context_tokens = tokens[:context_events].clone().to(device)
    context_team_ids = team_ids_data[:context_events].clone().to(device)
    context_team_season_ids = compute_team_season_ids(context_team_ids.cpu()).to(device)
    context_home_away_ids = home_away_ids_data[:context_events].clone()
    context_player_ids = player_ids_data[:context_events].clone().to(device)
    context_position_ids = position_ids_data[:context_events].clone().to(device)
    context_lineup_home_player_ids = lineup_home_player_ids_data[:context_events].clone().to(device)
    context_lineup_away_player_ids = lineup_away_player_ids_data[:context_events].clone().to(device)
    context_lineup_home_mask = lineup_home_mask_data[:context_events].clone().to(device)
    context_lineup_away_mask = lineup_away_mask_data[:context_events].clone().to(device)
    context_spatial_home_xy = spatial_home_xy_data[:context_events].clone().to(device)
    context_spatial_away_xy = spatial_away_xy_data[:context_events].clone().to(device)
    context_spatial_home_mask = spatial_home_mask_data[:context_events].clone().to(device)
    context_spatial_away_mask = spatial_away_mask_data[:context_events].clone().to(device)
    context_loc_xy = loc_xy_data[:context_events].clone().to(device)
    context_abs_time = abs_time_data[:context_events].clone().to(device)
    context_delta_t = delta_t_data[:context_events].clone().to(device)
    context_home_goals = home_goals_data[:context_events].clone().to(device)
    context_away_goals = away_goals_data[:context_events].clone().to(device)
    context_under_pressure = under_pressure_data[:context_events].clone().to(device=device, dtype=torch.float32)
    context_possession_change = possession_change_data[:context_events].clone().to(device=device, dtype=torch.float32)
    context_lead_trail = compute_lead_trail_tensor(
        context_home_goals.to(device=device, dtype=torch.float32),
        context_away_goals.to(device=device, dtype=torch.float32),
        context_home_away_ids.to(device=device, dtype=torch.long),
    )

    # Initialize generation state
    generated_tokens = context_tokens.clone()
    generated_team_ids = context_team_ids.clone()
    generated_team_season_ids = context_team_season_ids.clone()
    generated_home_away_ids = context_home_away_ids.clone()
    generated_player_ids = context_player_ids.clone()
    generated_position_ids = context_position_ids.clone()
    generated_lineup_home_player_ids = context_lineup_home_player_ids.clone()
    generated_lineup_away_player_ids = context_lineup_away_player_ids.clone()
    generated_lineup_home_mask = context_lineup_home_mask.clone()
    generated_lineup_away_mask = context_lineup_away_mask.clone()
    generated_spatial_home_xy = context_spatial_home_xy.clone()
    generated_spatial_away_xy = context_spatial_away_xy.clone()
    generated_spatial_home_mask = context_spatial_home_mask.clone()
    generated_spatial_away_mask = context_spatial_away_mask.clone()
    generated_loc_xy = context_loc_xy.clone()
    generated_abs_time = context_abs_time.clone()
    generated_delta_t = context_delta_t.clone()
    generated_home_goals = context_home_goals.clone()
    generated_away_goals = context_away_goals.clone()
    generated_under_pressure = context_under_pressure.clone()
    generated_possession_change = context_possession_change.clone()
    generated_lead_trail = context_lead_trail.clone()

    simulation_state = initialize_simulation_state(
        context_tokens=context_tokens,
        id_to_token=id_to_token,
        context_abs_time=context_abs_time,
        context_delta_t=context_delta_t,
        context_team_ids=context_team_ids,
        context_home_goals=context_home_goals,
        context_away_goals=context_away_goals,
    )
    num_generated = 0
    stopped_reason = None
    window_resets = 0  # Track number of window boundary resets
    constraint_settings = ConstraintSettings(
        hard_validity=hard_validity,
        soft_coherence=soft_coherence,
        realism_scoring=realism_scoring,
    )
    constraints_enabled = hard_validity or soft_coherence or realism_scoring
    constraint_metrics: Dict[str, Any] = {
        "base_top1_invalid_count": 0,
        "chosen_invalid_count": 0,
        "hard_invalid_candidates": 0,
        "soft_penalty_total": 0.0,
        "realism_penalty_total": 0.0,
        "steps_with_soft_penalty": 0,
        "steps_with_realism_penalty": 0,
        "hard_reason_counts": {},
        "soft_reason_counts": {},
        "realism_reason_counts": {},
    }

    discrete_input_set = set(discrete_input_heads)
    discrete_output_set = set(discrete_output_heads)

    block_size = model.config.block_size
    
    # Track compute time (wall clock time)
    compute_start_time = time.time()
    def lookup_event_token_id(base_name: str) -> Optional[int]:
        """Find event token id, accounting for fused tokens like 'event__<unk>'."""
        token_id = token_to_id.get(base_name)
        if token_id is not None:
            return token_id
        fused_fallback = f"{base_name}__<unk>"
        token_id = token_to_id.get(fused_fallback)
        if token_id is not None:
            return token_id
        prefix = f"{base_name}__"
        for token, tid in token_to_id.items():
            if token.startswith(prefix):
                return tid
        return None

    # Get event token IDs (fused-token aware) for key events
    half_end_token = lookup_event_token_id("half_end")

    # Track current window_id for window boundary detection
    current_window_id = get_window_id(simulation_state.abs_time_current, simulation_state.current_half)

    if half_end_token is None:
        print("  Warning: 'half_end' token not found in vocabulary")
    print(f"\nStarting simulation...")
    print(f"  Context events: {context_events}")
    print(f"  Max events: {max_events}")
    print(f"  Max time: {max_time_minutes} minutes")
    print(f"  Model block_size: {block_size}")
    print(f"  Window context mode: {window_context_mode}")
    print(f"  Active lineup context: {use_active_lineup_context}")
    print(f"  Spatial context: {use_spatial_context} (zeroed after seed context)")
    print(f"  Team-season context: {use_team_season_context}")
    print(f"  Constraint top-k: {constraint_top_k}")
    print(
        f"  Constrained decoding: hard_validity={hard_validity}, "
        f"soft_coherence={soft_coherence}, realism_scoring={realism_scoring}"
    )
    if window_context_mode == "reset":
        print(f"  Window reset context: {window_reset_context} events")
    print(f"  Starting window_id: {current_window_id}")
    if half_end_token is not None:
        print(f"  Will stop on second 'half_end' event (final whistle)")

    def build_cont_features(
        input_loc_xy: torch.Tensor,
        input_abs_time: torch.Tensor,
        input_delta_t: torch.Tensor,
        input_home_goals: torch.Tensor,
        input_away_goals: torch.Tensor,
        input_lead_trail: torch.Tensor,
        input_under_pressure: torch.Tensor,
        input_possession_change: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        if model.cont_mlp is None or model.config.num_cont_features == 0:
            return None
        cont_parts: List[torch.Tensor] = []
        for name in cont_feature_order:
            if name == "loc":
                cont_parts.append(input_loc_xy)
            elif name == "abs_time":
                cont_parts.append(input_abs_time.unsqueeze(-1))
            elif name == "delta_t":
                cont_parts.append(input_delta_t.unsqueeze(-1))
            elif name == "home_goals":
                cont_parts.append(input_home_goals.unsqueeze(-1))
            elif name == "away_goals":
                cont_parts.append(input_away_goals.unsqueeze(-1))
            elif name == "lead_trail":
                cont_parts.append(input_lead_trail.unsqueeze(-1))
            elif name == "under_pressure":
                cont_parts.append(input_under_pressure.unsqueeze(-1))
            elif name == "possession_change":
                cont_parts.append(input_possession_change.unsqueeze(-1))
        if not cont_parts:
            return None
        cont_features = torch.cat(cont_parts, dim=-1).to(device)
        if cont_features.size(-1) != model.config.num_cont_features:
            raise ValueError(
                f"cont_features dim {cont_features.size(-1)} does not match model.num_cont_features "
                f"{model.config.num_cont_features} for order {cont_feature_order}."
            )
        return cont_features

    with torch.no_grad():
        while num_generated < max_events:
            # Determine how much context to use (crop if too long)
            current_length = len(generated_tokens)
            if current_length > block_size:
                # Keep only the most recent block_size tokens
                start_idx = current_length - block_size
                input_tokens = generated_tokens[start_idx:].unsqueeze(0)  # (1, block_size)
                input_team_ids = (
                    generated_team_ids[start_idx:].unsqueeze(0) if "team" in discrete_input_set else None
                )
                input_team_season_ids = (
                    generated_team_season_ids[start_idx:].unsqueeze(0) if use_team_season_context else None
                )
                input_home_away_ids = (
                    generated_home_away_ids[start_idx:].unsqueeze(0)
                    if ("team" in discrete_input_set or use_active_lineup_context or use_spatial_context)
                    else None
                )
                input_player_ids = (
                    generated_player_ids[start_idx:].unsqueeze(0) if "player" in discrete_input_set else None
                )
                input_position_ids = (
                    generated_position_ids[start_idx:].unsqueeze(0) if "position" in discrete_input_set else None
                )
                input_lineup_home_player_ids = (
                    generated_lineup_home_player_ids[start_idx:].unsqueeze(0) if use_active_lineup_context else None
                )
                input_lineup_away_player_ids = (
                    generated_lineup_away_player_ids[start_idx:].unsqueeze(0) if use_active_lineup_context else None
                )
                input_lineup_home_mask = (
                    generated_lineup_home_mask[start_idx:].unsqueeze(0) if use_active_lineup_context else None
                )
                input_lineup_away_mask = (
                    generated_lineup_away_mask[start_idx:].unsqueeze(0) if use_active_lineup_context else None
                )
                input_spatial_home_xy = (
                    generated_spatial_home_xy[start_idx:].unsqueeze(0) if use_spatial_context else None
                )
                input_spatial_away_xy = (
                    generated_spatial_away_xy[start_idx:].unsqueeze(0) if use_spatial_context else None
                )
                input_spatial_home_mask = (
                    generated_spatial_home_mask[start_idx:].unsqueeze(0) if use_spatial_context else None
                )
                input_spatial_away_mask = (
                    generated_spatial_away_mask[start_idx:].unsqueeze(0) if use_spatial_context else None
                )
                input_loc_xy = generated_loc_xy[start_idx:].unsqueeze(0)  # (1, block_size, 2)
                input_abs_time = generated_abs_time[start_idx:].unsqueeze(0)  # (1, block_size)
                input_delta_t = generated_delta_t[start_idx:].unsqueeze(0)  # (1, block_size)
                input_home_goals = generated_home_goals[start_idx:].unsqueeze(0).float()  # (1, block_size)
                input_away_goals = generated_away_goals[start_idx:].unsqueeze(0).float()  # (1, block_size)
                input_lead_trail = generated_lead_trail[start_idx:].unsqueeze(0).float()
                input_under_pressure = generated_under_pressure[start_idx:].unsqueeze(0).float()
                input_possession_change = generated_possession_change[start_idx:].unsqueeze(0).float()
            else:
                input_tokens = generated_tokens.unsqueeze(0)  # (1, current_length)
                input_team_ids = (
                    generated_team_ids.unsqueeze(0) if "team" in discrete_input_set else None
                )
                input_team_season_ids = (
                    generated_team_season_ids.unsqueeze(0) if use_team_season_context else None
                )
                input_home_away_ids = (
                    generated_home_away_ids.unsqueeze(0)
                    if ("team" in discrete_input_set or use_active_lineup_context or use_spatial_context)
                    else None
                )
                input_player_ids = (
                    generated_player_ids.unsqueeze(0) if "player" in discrete_input_set else None
                )
                input_position_ids = (
                    generated_position_ids.unsqueeze(0) if "position" in discrete_input_set else None
                )
                input_lineup_home_player_ids = (
                    generated_lineup_home_player_ids.unsqueeze(0) if use_active_lineup_context else None
                )
                input_lineup_away_player_ids = (
                    generated_lineup_away_player_ids.unsqueeze(0) if use_active_lineup_context else None
                )
                input_lineup_home_mask = (
                    generated_lineup_home_mask.unsqueeze(0) if use_active_lineup_context else None
                )
                input_lineup_away_mask = (
                    generated_lineup_away_mask.unsqueeze(0) if use_active_lineup_context else None
                )
                input_spatial_home_xy = (
                    generated_spatial_home_xy.unsqueeze(0) if use_spatial_context else None
                )
                input_spatial_away_xy = (
                    generated_spatial_away_xy.unsqueeze(0) if use_spatial_context else None
                )
                input_spatial_home_mask = (
                    generated_spatial_home_mask.unsqueeze(0) if use_spatial_context else None
                )
                input_spatial_away_mask = (
                    generated_spatial_away_mask.unsqueeze(0) if use_spatial_context else None
                )
                input_loc_xy = generated_loc_xy.unsqueeze(0)  # (1, current_length, 2)
                input_abs_time = generated_abs_time.unsqueeze(0)  # (1, current_length)
                input_delta_t = generated_delta_t.unsqueeze(0)  # (1, current_length)
                input_home_goals = generated_home_goals.unsqueeze(0).float()  # (1, current_length)
                input_away_goals = generated_away_goals.unsqueeze(0).float()  # (1, current_length)
                input_lead_trail = generated_lead_trail.unsqueeze(0).float()
                input_under_pressure = generated_under_pressure.unsqueeze(0).float()
                input_possession_change = generated_possession_change.unsqueeze(0).float()

            cont_features = build_cont_features(
                input_loc_xy,
                input_abs_time,
                input_delta_t,
                input_home_goals,
                input_away_goals,
                input_lead_trail,
                input_under_pressure,
                input_possession_change,
            )

            # Get predictions for all heads (only use last position)
            predictions = get_all_predictions(
                model,
                input_tokens,
                cont_features=cont_features,
                time_values=input_abs_time,
                inputs_team=input_team_ids,
                inputs_team_season=input_team_season_ids,
                inputs_home_away=input_home_away_ids,
                inputs_player=input_player_ids,
                inputs_position=input_position_ids,
                lineup_home_player_ids=input_lineup_home_player_ids,
                lineup_away_player_ids=input_lineup_away_player_ids,
                lineup_home_mask=input_lineup_home_mask,
                lineup_away_mask=input_lineup_away_mask,
                spatial_home_xy=input_spatial_home_xy,
                spatial_away_xy=input_spatial_away_xy,
                spatial_home_mask=input_spatial_home_mask,
                spatial_away_mask=input_spatial_away_mask,
                active_team_ids=active_team_ids.unsqueeze(0),
            )

            # Get last position predictions and sample from all categorical distributions
            event_logits = predictions["event_logits"][0, -1, :]  # (vocab_size,)
            hidden_last = predictions["hidden_state"][0, -1, :]
            if constraints_enabled:
                candidate_width = max(constraint_top_k, top_k or 0, 1)
                raw_candidate_logits, raw_candidate_ids = top_k_event_candidates(
                    event_logits / max(temperature, 1e-6),
                    candidate_width,
                )

                candidate_predictions = get_candidate_conditioned_predictions(
                    model,
                    hidden_last=hidden_last,
                    candidate_event_ids=raw_candidate_ids,
                    active_team_ids=active_team_ids,
                )

                top1_event_id = int(torch.argmax(event_logits).item())
                top1_event_name = id_to_token[top1_event_id] if 0 <= top1_event_id < len(id_to_token) else "<UNK>"
                top1_base_raw, top1_outcome_raw = parse_fused_event_token(top1_event_name)
                top1_base = top1_base_raw.lower()
                top1_outcome = top1_outcome_raw.lower() if top1_outcome_raw is not None else None
                top1_team_is_home: Optional[bool] = None
                if candidate_predictions["team_logits"] is not None:
                    top1_local_team = int(torch.argmax(candidate_predictions["team_logits"][0]).item())
                    top1_team = int(active_team_ids[top1_local_team].item())
                    top1_team_is_home = team_is_home(top1_team)
                top1_delta_t = (
                    float(candidate_predictions["delta_t"][0].item())
                    if candidate_predictions["delta_t"] is not None
                    else 0.0
                )
                top1_eval = evaluate_event_candidate(
                    state=simulation_state,
                    event_name=top1_event_name,
                    event_base=top1_base,
                    event_outcome=top1_outcome,
                    candidate_delta_t=top1_delta_t,
                    candidate_team_is_home=top1_team_is_home,
                    settings=constraint_settings,
                )
                if top1_eval.hard_invalid:
                    constraint_metrics["base_top1_invalid_count"] += 1

                adjusted_candidate_logits = raw_candidate_logits.clone()
                candidate_reason_cache: List[Tuple[str, Optional[str], Optional[bool], ConstraintEvaluation]] = []
                for candidate_idx, candidate_event_id in enumerate(raw_candidate_ids.tolist()):
                    event_name = id_to_token[candidate_event_id] if 0 <= candidate_event_id < len(id_to_token) else "<UNK>"
                    event_base_raw, event_outcome_raw = parse_fused_event_token(event_name)
                    event_base = event_base_raw.lower()
                    event_outcome = event_outcome_raw.lower() if event_outcome_raw is not None else None

                    candidate_team_is_home: Optional[bool] = None
                    if candidate_predictions["team_logits"] is not None:
                        candidate_team_local = int(torch.argmax(candidate_predictions["team_logits"][candidate_idx]).item())
                        candidate_team = int(active_team_ids[candidate_team_local].item())
                        candidate_team_is_home = team_is_home(candidate_team)
                    candidate_delta_t = (
                        float(candidate_predictions["delta_t"][candidate_idx].item())
                        if candidate_predictions["delta_t"] is not None
                        else 0.0
                    )

                    evaluation = evaluate_event_candidate(
                        state=simulation_state,
                        event_name=event_name,
                        event_base=event_base,
                        event_outcome=event_outcome,
                        candidate_delta_t=candidate_delta_t,
                        candidate_team_is_home=candidate_team_is_home,
                        settings=constraint_settings,
                    )
                    candidate_reason_cache.append((event_base, event_outcome, candidate_team_is_home, evaluation))

                    if evaluation.hard_invalid:
                        adjusted_candidate_logits[candidate_idx] = -constraint_settings.hard_invalid_penalty
                        constraint_metrics["hard_invalid_candidates"] += 1
                        for reason in evaluation.hard_reasons:
                            counts = constraint_metrics["hard_reason_counts"]
                            counts[reason] = counts.get(reason, 0) + 1
                    else:
                        adjusted_candidate_logits[candidate_idx] -= evaluation.total_penalty

                if torch.all(adjusted_candidate_logits <= -constraint_settings.hard_invalid_penalty / 2):
                    chosen_candidate_idx = sample_index_from_logits(raw_candidate_logits)
                else:
                    chosen_candidate_idx = sample_index_from_logits(adjusted_candidate_logits)

                next_event = int(raw_candidate_ids[chosen_candidate_idx].item())
                next_event_name = id_to_token[next_event] if 0 <= next_event < len(id_to_token) else "<UNK>"
                next_event_base_raw, next_event_outcome_raw = parse_fused_event_token(next_event_name)
                next_event_base = next_event_base_raw.lower()
                next_event_outcome = next_event_outcome_raw.lower() if next_event_outcome_raw is not None else None
                _, _, _, chosen_evaluation = candidate_reason_cache[chosen_candidate_idx]
                if chosen_evaluation.hard_invalid:
                    constraint_metrics["chosen_invalid_count"] += 1
                if chosen_evaluation.soft_penalty > 0:
                    constraint_metrics["steps_with_soft_penalty"] += 1
                    constraint_metrics["soft_penalty_total"] += chosen_evaluation.soft_penalty
                    for reason, value in chosen_evaluation.soft_reasons.items():
                        counts = constraint_metrics["soft_reason_counts"]
                        counts[reason] = counts.get(reason, 0.0) + float(value)
                if chosen_evaluation.realism_penalty > 0:
                    constraint_metrics["steps_with_realism_penalty"] += 1
                    constraint_metrics["realism_penalty_total"] += chosen_evaluation.realism_penalty
                    for reason, value in chosen_evaluation.realism_reasons.items():
                        counts = constraint_metrics["realism_reason_counts"]
                        counts[reason] = counts.get(reason, 0.0) + float(value)
            else:
                next_event = sample_from_logits(event_logits, temperature=temperature, top_k=top_k)
                next_event_name = id_to_token[next_event] if 0 <= next_event < len(id_to_token) else "<UNK>"
                next_event_base_raw, next_event_outcome_raw = parse_fused_event_token(next_event_name)
                next_event_base = next_event_base_raw.lower()
                next_event_outcome = next_event_outcome_raw.lower() if next_event_outcome_raw is not None else None
                raw_candidate_ids = torch.tensor([next_event], device=device, dtype=torch.long)
                chosen_candidate_idx = 0
                candidate_predictions = get_candidate_conditioned_predictions(
                    model,
                    hidden_last=hidden_last,
                    candidate_event_ids=raw_candidate_ids,
                    active_team_ids=active_team_ids,
                )

            def sample_discrete(logits: Optional[torch.Tensor], fallback: int) -> int:
                if logits is None:
                    return fallback
                return sample_from_logits(logits, temperature=temperature, top_k=top_k)

            last_team = int(generated_team_ids[-1].item()) if len(generated_team_ids) > 0 else 0
            last_player = int(generated_player_ids[-1].item()) if len(generated_player_ids) > 0 else 0
            last_position = int(generated_position_ids[-1].item()) if len(generated_position_ids) > 0 else 0
            team_logits = candidate_predictions["team_logits"]
            player_logits = candidate_predictions["player_logits"]
            position_logits = candidate_predictions["position_logits"]

            if "team" in discrete_output_set and team_logits is not None:
                last_team_local = 0
                if int(active_team_ids[1].item()) == last_team:
                    last_team_local = 1
                next_team_local = sample_discrete(team_logits[chosen_candidate_idx], last_team_local)
                next_team = int(active_team_ids[next_team_local].item())
            else:
                next_team = last_team
            next_player = (
                sample_discrete(player_logits[chosen_candidate_idx], last_player)
                if ("player" in discrete_output_set and player_logits is not None)
                else last_player
            )
            next_position = (
                sample_discrete(position_logits[chosen_candidate_idx], last_position)
                if ("position" in discrete_output_set and position_logits is not None)
                else last_position
            )
            next_team_is_home = team_is_home(next_team)
            next_home_away = 1 if next_team_is_home is True else 2 if next_team_is_home is False else 0
            if candidate_predictions["loc_xy"] is not None:
                next_loc_xy = candidate_predictions["loc_xy"][chosen_candidate_idx].detach()
            elif len(generated_loc_xy) > 0:
                next_loc_xy = generated_loc_xy[-1].clone()
            else:
                next_loc_xy = torch.tensor([0.0, 0.0], device=device, dtype=torch.float32)
            if candidate_predictions["delta_t"] is not None:
                next_delta_t = float(candidate_predictions["delta_t"][chosen_candidate_idx].item())
            else:
                next_delta_t = 0.0
            if candidate_predictions["under_pressure_prob"] is not None:
                next_under_pressure = float(candidate_predictions["under_pressure_prob"][chosen_candidate_idx].item())
                next_under_pressure = 1.0 if next_under_pressure >= 0.5 else 0.0
            else:
                next_under_pressure = (
                    float(generated_under_pressure[-1].item()) if len(generated_under_pressure) > 0 else 0.0
                )
            if candidate_predictions["possession_change_prob"] is not None:
                next_possession_change = float(
                    candidate_predictions["possession_change_prob"][chosen_candidate_idx].item()
                )
                next_possession_change = 1.0 if next_possession_change >= 0.5 else 0.0
            else:
                next_possession_change = (
                    float(generated_possession_change[-1].item()) if len(generated_possession_change) > 0 else 0.0
                )

            simulation_state = update_simulation_state(
                state=simulation_state,
                event_name=next_event_name,
                event_base=next_event_base,
                event_outcome=next_event_outcome,
                next_delta_t=next_delta_t,
                next_team=next_team,
                next_team_is_home=next_team_is_home,
            )

            # Append new predictions
            generated_tokens = torch.cat([generated_tokens, torch.tensor([next_event], device=device)])
            generated_team_ids = torch.cat(
                [generated_team_ids, torch.tensor([next_team], device=device, dtype=torch.long)]
            )
            next_team_season = compute_team_season_ids(torch.tensor([next_team], dtype=torch.long))[0]
            generated_team_season_ids = torch.cat(
                [generated_team_season_ids, next_team_season.view(1).to(device)]
            )
            generated_home_away_ids = torch.cat(
                [generated_home_away_ids, torch.tensor([next_home_away], device=device, dtype=torch.long)]
            )
            generated_player_ids = torch.cat(
                [generated_player_ids, torch.tensor([next_player], device=device, dtype=torch.long)]
            )
            generated_position_ids = torch.cat(
                [generated_position_ids, torch.tensor([next_position], device=device, dtype=torch.long)]
            )
            if use_active_lineup_context:
                generated_lineup_home_player_ids = torch.cat(
                    [generated_lineup_home_player_ids, generated_lineup_home_player_ids[-1:].clone()],
                    dim=0,
                )
                generated_lineup_away_player_ids = torch.cat(
                    [generated_lineup_away_player_ids, generated_lineup_away_player_ids[-1:].clone()],
                    dim=0,
                )
                generated_lineup_home_mask = torch.cat(
                    [generated_lineup_home_mask, generated_lineup_home_mask[-1:].clone()],
                    dim=0,
                )
                generated_lineup_away_mask = torch.cat(
                    [generated_lineup_away_mask, generated_lineup_away_mask[-1:].clone()],
                    dim=0,
                )
            if use_spatial_context:
                generated_spatial_home_xy = torch.cat(
                    [
                        generated_spatial_home_xy,
                        torch.zeros(1, max_visible_spatial_players, 2, dtype=torch.float32, device=device),
                    ],
                    dim=0,
                )
                generated_spatial_away_xy = torch.cat(
                    [
                        generated_spatial_away_xy,
                        torch.zeros(1, max_visible_spatial_players, 2, dtype=torch.float32, device=device),
                    ],
                    dim=0,
                )
                generated_spatial_home_mask = torch.cat(
                    [
                        generated_spatial_home_mask,
                        torch.zeros(1, max_visible_spatial_players, dtype=torch.uint8, device=device),
                    ],
                    dim=0,
                )
                generated_spatial_away_mask = torch.cat(
                    [
                        generated_spatial_away_mask,
                        torch.zeros(1, max_visible_spatial_players, dtype=torch.uint8, device=device),
                    ],
                    dim=0,
                )
            generated_loc_xy = torch.cat(
                [generated_loc_xy, next_loc_xy.unsqueeze(0).to(device)]
            )
            generated_abs_time = torch.cat(
                [generated_abs_time, torch.tensor([simulation_state.abs_time_current], device=device, dtype=torch.float32)]
            )
            generated_delta_t = torch.cat(
                [generated_delta_t, torch.tensor([next_delta_t], device=device, dtype=torch.float32)]
            )
            generated_home_goals = torch.cat(
                [generated_home_goals, torch.tensor([simulation_state.home_goals], device=device, dtype=torch.long)]
            )
            generated_away_goals = torch.cat(
                [generated_away_goals, torch.tensor([simulation_state.away_goals], device=device, dtype=torch.long)]
            )
            generated_under_pressure = torch.cat(
                [generated_under_pressure, torch.tensor([next_under_pressure], device=device, dtype=torch.float32)]
            )
            generated_possession_change = torch.cat(
                [generated_possession_change, torch.tensor([next_possession_change], device=device, dtype=torch.float32)]
            )
            next_lead_trail = compute_lead_trail_tensor(
                torch.tensor([simulation_state.home_goals], device=device, dtype=torch.float32),
                torch.tensor([simulation_state.away_goals], device=device, dtype=torch.float32),
                torch.tensor([next_home_away], device=device, dtype=torch.long),
            )
            generated_lead_trail = torch.cat([generated_lead_trail, next_lead_trail])

            num_generated += 1

            # Check for window boundary crossing (in reset mode)
            new_window_id = get_window_id(simulation_state.abs_time_current, simulation_state.current_half)
            if window_context_mode == "reset" and new_window_id != current_window_id:
                # Window boundary crossed - reset context to last N events
                keep_count = min(window_reset_context, len(generated_tokens))
                if keep_count > 0:
                    generated_tokens = generated_tokens[-keep_count:]
                    generated_team_ids = generated_team_ids[-keep_count:]
                    generated_team_season_ids = generated_team_season_ids[-keep_count:]
                    generated_home_away_ids = generated_home_away_ids[-keep_count:]
                    generated_player_ids = generated_player_ids[-keep_count:]
                    generated_position_ids = generated_position_ids[-keep_count:]
                    generated_lineup_home_player_ids = generated_lineup_home_player_ids[-keep_count:]
                    generated_lineup_away_player_ids = generated_lineup_away_player_ids[-keep_count:]
                    generated_lineup_home_mask = generated_lineup_home_mask[-keep_count:]
                    generated_lineup_away_mask = generated_lineup_away_mask[-keep_count:]
                    generated_spatial_home_xy = generated_spatial_home_xy[-keep_count:]
                    generated_spatial_away_xy = generated_spatial_away_xy[-keep_count:]
                    generated_spatial_home_mask = generated_spatial_home_mask[-keep_count:]
                    generated_spatial_away_mask = generated_spatial_away_mask[-keep_count:]
                    generated_loc_xy = generated_loc_xy[-keep_count:]
                    generated_abs_time = generated_abs_time[-keep_count:]
                    generated_delta_t = generated_delta_t[-keep_count:]
                    generated_home_goals = generated_home_goals[-keep_count:]
                    generated_away_goals = generated_away_goals[-keep_count:]
                    generated_under_pressure = generated_under_pressure[-keep_count:]
                    generated_possession_change = generated_possession_change[-keep_count:]
                    generated_lead_trail = generated_lead_trail[-keep_count:]
                    
                    window_resets += 1
                    print(f"  [Window boundary] Crossed from window {current_window_id} to {new_window_id} "
                          f"(abs_time={simulation_state.abs_time_current:.1f}, half={simulation_state.current_half}). "
                          f"Reset context to {keep_count} events.")
                
                current_window_id = new_window_id
            elif new_window_id != current_window_id:
                # Just track the window change in sliding mode
                current_window_id = new_window_id

            # Progress updates every 100 events
            if num_generated % 100 == 0:
                progress_msg = (
                    f"Event #{num_generated}: cumulative game time: {simulation_state.cumulative_time_minutes:.2f} minutes "
                    f"score: {home_team_name} {simulation_state.home_goals}-{simulation_state.away_goals} {away_team_name}"
                )
                print(progress_msg)
                sys.stdout.flush()

            # Check for "half_end" event (final whistle on second occurrence)
            if next_event_base == "half_end":
                if simulation_state.half_end_count == 1:
                    # Big notification for first half_end
                    print("\n" + "=" * 60)
                    print("FIRST HALF END DETECTED!")
                    print(f"  Event #{num_generated} is the first 'half_end' event")
                    print(f"  Switching to second half (time set to 45 min)")
                    print(f"  Cumulative game time: {simulation_state.cumulative_time_minutes:.2f} minutes")
                    print("=" * 60 + "\n")
                    sys.stdout.flush()  # Flush to ensure it appears in log file immediately
                elif simulation_state.half_end_count >= 2:
                    # Require second-half time to be late enough before allowing final whistle.
                    if simulation_state.current_half == 2 and simulation_state.abs_time_current >= 85.0:
                        stopped_reason = "final_whistle"
                        print("\n" + "=" * 60)
                        print("FINAL WHISTLE (SECOND HALF END DETECTED)!")
                        print(f"  Stopped after generating {num_generated} events")
                        print(f"  Cumulative game time: {simulation_state.cumulative_time_minutes:.2f} minutes")
                        print(
                            f"  Final score: {home_team_name} {simulation_state.home_goals}-"
                            f"{simulation_state.away_goals} {away_team_name}"
                        )
                        print("=" * 60 + "\n")
                        sys.stdout.flush()  # Flush to ensure it appears in log file immediately
                        break
                    else:
                        print(
                            "\n" + "=" * 60 +
                            f"\nEARLY HALF_END IGNORED (time={simulation_state.abs_time_current:.2f} min, half={simulation_state.current_half})" +
                            "\n" + "=" * 60 + "\n"
                        )
                        sys.stdout.flush()

            # Check stopping conditions
            if simulation_state.cumulative_time_minutes >= max_time_minutes:
                stopped_reason = "max_time"
                print(
                    f"\nStopped: Cumulative time ({simulation_state.cumulative_time_minutes:.2f} min) >= max_time ({max_time_minutes} min)"
                )
                print(
                    f"  Score at stop: {home_team_name} {simulation_state.home_goals}-"
                    f"{simulation_state.away_goals} {away_team_name}"
                )
                sys.stdout.flush()  # Flush to ensure it appears in log file immediately
                break

        if stopped_reason is None:
            stopped_reason = "max_events"
            print(f"\nStopped: Generated {num_generated} events (max_events limit)")
            print(
                f"  Score at stop: {home_team_name} {simulation_state.home_goals}-"
                f"{simulation_state.away_goals} {away_team_name}"
            )
            sys.stdout.flush()  # Flush to ensure it appears in log file immediately

    # Compute total wall clock time
    compute_end_time = time.time()
    compute_time_seconds = compute_end_time - compute_start_time
    compute_time_minutes = compute_time_seconds / 60.0

    # Export events to CSV
    print(f"\nExporting events to CSV...")
    print(f"  Original match ID: {match_id}")
    csv_path = export_events_to_csv(
        generated_tokens=generated_tokens,
        generated_abs_time=generated_abs_time,
        generated_delta_t=generated_delta_t,
        context_events=context_events,
        dataset=dataset,
        game_index=game_index,
        simulation_number=simulation_number,
        match_id=match_id,
        out_subdir=args.out_subdir,
    )
    print(f"  Exported {len(generated_tokens)} events to {csv_path}")

    results = {
        "num_events": num_generated,
        "cumulative_time_minutes": simulation_state.cumulative_time_minutes,
        "compute_time_seconds": compute_time_seconds,
        "compute_time_minutes": compute_time_minutes,
        "stopped_reason": stopped_reason,
        "half_end_count": simulation_state.half_end_count,
        "window_resets": window_resets,
        "final_home_goals": simulation_state.home_goals,
        "final_away_goals": simulation_state.away_goals,
        "csv_path": str(csv_path),
        "base_top1_invalid_count": constraint_metrics["base_top1_invalid_count"],
        "chosen_invalid_count": constraint_metrics["chosen_invalid_count"],
        "invalid_event_rate": (
            constraint_metrics["chosen_invalid_count"] / max(num_generated, 1)
        ),
        "hard_invalid_candidates": constraint_metrics["hard_invalid_candidates"],
        "soft_penalty_total": constraint_metrics["soft_penalty_total"],
        "realism_penalty_total": constraint_metrics["realism_penalty_total"],
        "hard_reason_counts": constraint_metrics["hard_reason_counts"],
        "soft_reason_counts": constraint_metrics["soft_reason_counts"],
        "realism_reason_counts": constraint_metrics["realism_reason_counts"],
    }

    return results


def main() -> None:
    """Main function to run batched game simulations."""
    if model_name is not None:
        print(f"Using model preset: {model_name}")
    if model_config_path is not None:
        print(f"Using config file: {model_config_path}")
    print(f"Resolved checkpoint path: {checkpoint_path}")

    checkpoint_path_obj = Path(checkpoint_path)
    if not checkpoint_path_obj.exists():
        print(f"Error: Checkpoint not found at {checkpoint_path}")
        sys.exit(1)

    if num_games <= 0:
        print("Error: --num_games must be greater than zero.")
        sys.exit(1)

    if simulations_per_game <= 0:
        print("Error: --simulations_per_game must be greater than zero.")
        sys.exit(1)

    device_obj = torch.device(device)

    # Load model
    print("=" * 60)
    print("Loading model...")
    print("=" * 60)
    model, checkpoint_config = load_model(checkpoint_path_obj, device_obj)
    cont_feature_order = resolve_cont_feature_order(checkpoint_config, model.config.num_cont_features)
    discrete_input_heads = resolve_discrete_heads(
        checkpoint_config,
        "aux_discrete_input_heads",
        getattr(model.config, "discrete_input_heads", []) or [],
    )
    discrete_output_heads = resolve_discrete_heads(
        checkpoint_config,
        "aux_discrete_output_heads",
        getattr(model.config, "discrete_output_heads", []) or [],
    )
    use_active_lineup_context = resolve_context_flag(
        checkpoint_config,
        "use_active_lineup_context",
        getattr(model.config, "use_active_lineup_context", False),
    )
    use_spatial_context = resolve_context_flag(
        checkpoint_config,
        "use_spatial_context",
        getattr(model.config, "use_spatial_context", False),
    )
    use_team_season_context = resolve_context_flag(
        checkpoint_config,
        "use_team_season_context",
        getattr(model.config, "use_team_season_context", False),
    )
    include_optional_features = (
        any(name in {"under_pressure", "possession_change"} for name in cont_feature_order)
        or use_active_lineup_context
        or use_spatial_context
    )

    # Load dataset
    print("\n" + "=" * 60)
    print("Loading dataset...")
    print("=" * 60)
    print(f"  index_path: {index_path}")
    print(f"  meta_path: {meta_path}")
    if data_path is not None:
        print(f"  data_path: {data_path}")
    dataset = StatsBombMatchDataset(
        data_path=data_path,
        meta_path=meta_path,
        index_path=index_path,
        map_location="cpu",  # Load data on CPU, move to GPU in batches
        include_optional_features=include_optional_features,
    )
    total_games = len(dataset)
    print(f"  Total games in dataset: {total_games}")

    if game_index >= total_games:
        print(f"Error: --game_index ({game_index}) is outside the dataset (max index {total_games - 1}).")
        sys.exit(1)

    games_remaining = total_games - game_index
    games_to_run = min(num_games, games_remaining)

    if games_to_run <= 0:
        print("No games to simulate (adjust --game_index or --num_games).")
        return

    print("\n" + "=" * 60)
    print(f"Scheduling {games_to_run} games starting at index {game_index} ({simulations_per_game} simulations per game)")
    print(f"Window context mode: {window_context_mode}")
    print(f"Discrete input heads: {discrete_input_heads}")
    print(f"Discrete output heads: {discrete_output_heads}")
    print(f"Active lineup context: {use_active_lineup_context}")
    print(f"Spatial context: {use_spatial_context}")
    print(f"Team-season context: {use_team_season_context}")
    print(
        f"Constraint settings: top_k={constraint_top_k}, hard_validity={hard_validity}, "
        f"soft_coherence={soft_coherence}, realism_scoring={realism_scoring}"
    )
    if window_context_mode == "reset":
        print(f"Window reset context: {window_reset_context} events")
    print("=" * 60)

    batch_summaries = []

    for offset in range(games_to_run):
        current_game_index = game_index + offset
        match_metadata = dataset.get_match(current_game_index, include_tokens=False)
        home_team_name = match_metadata.get("home_team_name") or match_metadata.get("reference_team_name", "Home Team")
        away_team_name = match_metadata.get("away_team_name", "Away Team")

        print("\n" + "=" * 60)
        print(f"Game {offset + 1}/{games_to_run}: index {current_game_index}")
        print(f"Teams: {home_team_name} vs {away_team_name}")
        print("=" * 60)

        game_results = []
        total_compute_time = 0.0

        for sim_idx in range(simulations_per_game):
            print("\n" + "=" * 60)
            print(f"Simulation {sim_idx + 1}/{simulations_per_game} for game index {current_game_index}")
            print("=" * 60)

            results = simulate_game(
                model=model,
                dataset=dataset,
                game_index=current_game_index,
                context_events=context_events,
                max_events=max_events,
                max_time_minutes=max_time_minutes,
                temperature=temperature,
                top_k=top_k,
                device=device_obj,
                simulation_number=sim_idx + 1,
                home_team_name=home_team_name,
                away_team_name=away_team_name,
                window_context_mode=window_context_mode,
                window_reset_context=window_reset_context,
                cont_feature_order=cont_feature_order,
                discrete_input_heads=discrete_input_heads,
                discrete_output_heads=discrete_output_heads,
                constraint_top_k=constraint_top_k,
                hard_validity=hard_validity,
                soft_coherence=soft_coherence,
                realism_scoring=realism_scoring,
            )

            results["simulation_number"] = sim_idx + 1
            game_results.append(results)
            total_compute_time += results["compute_time_seconds"]

            print(f"\nSimulation {sim_idx + 1} Results:")
            print(f"  Number of events generated: {results['num_events']:,}")
            print(
                f"  Game time (simulated): {results['cumulative_time_minutes']:.2f} minutes"
            )
            print(
                f"  Compute time (wall clock): {results['compute_time_seconds']:.2f} seconds "
                f"({results['compute_time_minutes']:.2f} minutes)"
            )
            print(
                f"  Final score: {home_team_name} {results['final_home_goals']}-"
                f"{results['final_away_goals']} {away_team_name}"
            )
            print(f"  Stopped reason: {results['stopped_reason']}")
            print(
                f"  Invalid event rate: {results['invalid_event_rate']:.4f} "
                f"(base top-1 invalids: {results['base_top1_invalid_count']})"
            )
            if "half_end_count" in results:
                print(f"  Half-end events detected: {results['half_end_count']}")
            if "window_resets" in results and results["window_resets"] > 0:
                print(f"  Window boundary resets: {results['window_resets']}")

        actual_tokens = dataset.get_tokens(current_game_index)
        actual_abs_time = dataset.get_abs_time(current_game_index)
        actual_home_goals = dataset.get_home_goals(current_game_index)
        actual_away_goals = dataset.get_away_goals(current_game_index)
        actual_num_events = len(actual_tokens)
        actual_total_time = float(actual_abs_time[-1].item()) if len(actual_abs_time) > 0 else 0.0
        actual_final_home_goals = int(actual_home_goals[-1].item()) if len(actual_home_goals) > 0 else 0
        actual_final_away_goals = int(actual_away_goals[-1].item()) if len(actual_away_goals) > 0 else 0

        print("\n" + "=" * 60)
        print(f"Summary for game index {current_game_index}")
        print("=" * 60)
        total_events = sum(r["num_events"] for r in game_results)
        total_game_time = sum(r["cumulative_time_minutes"] for r in game_results)
        avg_events = total_events / simulations_per_game
        avg_game_time = total_game_time / simulations_per_game
        simulations_with_final_whistle = sum(
            1 for r in game_results if r["stopped_reason"] == "final_whistle"
        )

        print(f"  Total simulations: {simulations_per_game}")
        print(f"  Total events generated: {total_events:,}")
        print(f"  Average events per simulation: {avg_events:.1f}")
        print(
            f"  Total simulated game time: {total_game_time:.2f} minutes"
        )
        print(f"  Average game time: {avg_game_time:.2f} minutes")
        print(
            f"  Total compute time: {total_compute_time:.2f} seconds "
            f"({total_compute_time / 60:.2f} minutes)"
        )
        print(
            f"  Simulations that reached final whistle: {simulations_with_final_whistle}/{simulations_per_game}"
        )

        if window_context_mode == "reset":
            total_window_resets = sum(r.get("window_resets", 0) for r in game_results)
            avg_window_resets = total_window_resets / simulations_per_game
            print(f"  Total window resets: {total_window_resets}")
            print(f"  Average window resets per simulation: {avg_window_resets:.1f}")

        print("\n  Actual Game Results:")
        print(f"    Total events: {actual_num_events:,}")
        print(
            f"    Scoreline: {home_team_name} {actual_final_home_goals}-{actual_final_away_goals} {away_team_name}"
        )
        print(
            f"    Total time: {actual_total_time:.2f} minutes"
        )

        print("\n  Individual simulation results:")
        for r in game_results:
            print(
                f"    Simulation {r['simulation_number']}: {r['num_events']:,} events, "
                f"{r['cumulative_time_minutes']:.1f} min, "
                f"score {home_team_name} {r['final_home_goals']}-{r['final_away_goals']} {away_team_name}, "
                f"Stopped: {r['stopped_reason']}, invalid_rate={r['invalid_event_rate']:.4f}"
            )

        batch_summaries.append(
            {
                "game_index": current_game_index,
                "home_team": home_team_name,
                "away_team": away_team_name,
                "total_events": total_events,
                "total_game_time": total_game_time,
                "total_compute_time": total_compute_time,
                "final_whistle_simulations": simulations_with_final_whistle,
            }
        )

        print("=" * 60)

    print("\n" + "=" * 60)
    print("Batch Summary")
    print("=" * 60)
    batch_simulated_games = len(batch_summaries)
    batch_total_simulations = batch_simulated_games * simulations_per_game
    batch_total_events = sum(summary["total_events"] for summary in batch_summaries)
    batch_total_game_time = sum(summary["total_game_time"] for summary in batch_summaries)
    batch_total_compute_time = sum(summary["total_compute_time"] for summary in batch_summaries)
    batch_final_whistles = sum(summary["final_whistle_simulations"] for summary in batch_summaries)

    print(f"  Games simulated: {batch_simulated_games}")
    print(f"  Simulations run: {batch_total_simulations}")
    print(f"  Total events across batch: {batch_total_events:,}")
    print(f"  Total simulated game time: {batch_total_game_time:.2f} minutes")
    print(f"  Total compute time: {batch_total_compute_time:.2f} seconds ({batch_total_compute_time / 60:.2f} minutes)")
    print(
        f"  Simulations that reached final whistle: {batch_final_whistles}/{batch_total_simulations}"
    )

    for summary in batch_summaries:
        print(
            f"    Game {summary['game_index']}: {summary['home_team']} vs {summary['away_team']} "
            f"generated {summary['total_events']:,} events"
        )


if __name__ == "__main__":
    main()
