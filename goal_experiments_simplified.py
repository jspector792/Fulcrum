"""
Focused half-end time heuristic simulation script.

The heuristic takes complete ownership of all half-boundary events.
The model never samples half_end or half_start tokens — both are masked
to -inf at all times. Instead, when the time heuristic fires, the script
directly injects the full 4-token boundary sequence:
  half_end (home team), half_end (away team),
  half_start (home team), half_start (away team)

This eliminates all the complexity around dual-token pairs and
awaiting_half_start state management.

Heuristic fires at:
  half_end_count == 0: end first half (half_elapsed from 0)
  half_end_count == 2: end second half (half_elapsed from 45)

Usage:
    python simulate_half_end_heuristic.py \\
        --checkpoint out/statsbomb_half_end/ckpt_best.pt \\
        --config config/statsbomb_pretrain_clean.py \\
        --out_dir out/rollouts_heuristic \\
        --rollouts_per_game 4 \\
        --max_games 20
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import runpy
import sys
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from data.statsbomb_dataset import StatsBombMatchDataset
from data.statsbomb_sequence import _train_val_indices
from model import GPT, GPTConfig
# NOTE: simulate_season.py imports FROM this module (LOC_X_MAX, etc.), so
# any import of simulate_season at module scope would be circular. The
# holdout-model machinery (patch_untrained_team_season_embeddings,
# _default_team_season_mapping_path) is imported lazily inside main().

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

DEFAULT_CHECKPOINT_PATH = "out/statsbomb_half_end/ckpt_best.pt"
DEFAULT_META_PATH = "data/processed_fused/meta_statsbomb_entity_active_spatial.pkl"
DEFAULT_INDEX_PATH = "data/processed_fused/statsbomb_entity_active_spatial_index.json"
DEFAULT_OUTPUT_DIR = Path("out/simulate_half_end_heuristic")

# Bin edges for the delta_t histogram outputs. Same scheme as
# simulate_dataset_batched_goal_experiments.py so analyses are directly comparable.
DELTA_T_HIST_BINS = [0.0, 1e-3, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 45.0, 120.0, 3000.0]

LOC_X_MAX = 1.2
LOC_Y_MAX = 0.8

ADMIN_BASES = {"player_off", "player_on", "substitution", "tactical_shift", "referee_ball_drop"}
GOAL_BASES = {"own_goal_against", "own_goal_for"}
LIVE_PLAY_BASES = {
    "50_50", "ball_receipt*", "ball_recovery", "block", "carry", "clearance",
    "dispossessed", "dribble", "dribbled_past", "duel", "error", "goal_keeper",
    "interception", "miscontrol", "pass", "shield", "shot", "shot_penalty",
}


# ── Dataclasses ────────────────────────────────────────────────────────────────

@dataclass
class SimulationState:
    abs_time_current: float
    current_half: int
    half_end_count: int
    home_goals: int
    away_goals: int
    last_event_base: str
    last_event_outcome: Optional[str]
    last_team: int
    last_player: int
    last_position: int
    last_home_away: int
    last_loc_xy: torch.Tensor
    last_under_pressure: float
    last_possession_change: float
    admin_counts: Dict[str, int] = field(default_factory=dict)


@dataclass
class PreparedMatch:
    match_idx: int
    match_id: str
    home_team_name: str
    away_team_name: str
    home_team_vocab_id: int
    away_team_vocab_id: int
    active_team_ids: torch.Tensor
    seed_len: int
    seed_tokens: torch.Tensor
    seed_team_ids: torch.Tensor
    seed_team_season_ids: torch.Tensor
    seed_home_away_ids: torch.Tensor
    seed_player_ids: torch.Tensor
    seed_position_ids: torch.Tensor
    seed_loc_xy: torch.Tensor
    seed_abs_time: torch.Tensor
    seed_delta_t: torch.Tensor
    seed_home_goals: torch.Tensor
    seed_away_goals: torch.Tensor
    seed_lead_trail: torch.Tensor
    seed_under_pressure: torch.Tensor
    seed_possession_change: torch.Tensor
    seed_lineup_home_player_ids: torch.Tensor
    seed_lineup_away_player_ids: torch.Tensor
    seed_lineup_home_mask: torch.Tensor
    seed_lineup_away_mask: torch.Tensor
    initial_state: SimulationState
    current_lineup_home_player_ids: torch.Tensor
    current_lineup_away_player_ids: torch.Tensor
    current_lineup_home_mask: torch.Tensor
    current_lineup_away_mask: torch.Tensor
    team_season_lookup: Dict[int, int]
    home_player_pool: List[int]
    away_player_pool: List[int]
    # Actuals (from the real match), used for the simulation-vs-real CSV.
    home_score_actual: int = 0
    away_score_actual: int = 0
    minutes_actual: float = 0.0
    num_actual_events: int = 0
    # Reference tokens / delta_t for the post-seed portion of the real match,
    # used for the delta_t histogram and per-event delta-t comparison.
    reference_tokens: torch.Tensor = field(default_factory=lambda: torch.zeros(0, dtype=torch.long))
    reference_delta_t: torch.Tensor = field(default_factory=lambda: torch.zeros(0, dtype=torch.float32))


@dataclass
class SlotState:
    prepared_match: PreparedMatch
    simulation_id: int
    state: SimulationState
    current_lineup_home_player_ids: torch.Tensor
    current_lineup_away_player_ids: torch.Tensor
    current_lineup_home_mask: torch.Tensor
    current_lineup_away_mask: torch.Tensor
    half1_injury_time: float = 0.0
    half2_injury_time: float = 0.0
    generated_events: int = 0
    stopped_reason: Optional[str] = None
    goal_event_counts: Dict[str, int] = field(default_factory=dict)
    last_kickoff_time: Optional[float] = None
    # Pending boundary tokens to inject before the next model step.
    # Each entry is (event_id, is_half_end) where is_half_end drives
    # the state update logic.
    pending_boundary: List[Tuple[int, str]] = field(default_factory=list)


@dataclass
class ProgressLogger:
    total: int
    label: str
    next_percent: int = field(init=False, default=1)

    def update(self, completed: int) -> None:
        if self.total <= 0:
            return
        pct = min(100, max(0, int(100 * completed / self.total)))
        if pct >= self.next_percent:
            print(f"[progress] {self.label}: {pct}% ({completed}/{self.total})")
            self.next_percent = pct + 1

    def finish(self) -> None:
        self.update(self.total)


# ── Event helpers ──────────────────────────────────────────────────────────────

def parse_fused_event_token(token: str) -> Tuple[str, Optional[str]]:
    if "__" in token:
        base, outcome = token.split("__", 1)
        return base, outcome
    return token, None


def is_goal_event(base: str, outcome: Optional[str]) -> bool:
    return (base in {"shot", "shot_penalty"} and outcome == "goal") or base in GOAL_BASES


def is_kickoff_event(base: str, outcome: Optional[str]) -> bool:
    return base == "pass" and outcome == "kickoff"


def parse_entity_vocab_id(entity_token: object) -> Optional[int]:
    if entity_token is None:
        return None
    token = str(entity_token).strip()
    if ":" in token:
        prefix = token.split(":", 1)[0].strip()
        if prefix.isdigit():
            return int(prefix)
    if token.isdigit():
        return int(token)
    return None


def normalize_team_name(name: Optional[str]) -> str:
    if not name:
        return ""
    return " ".join(str(name).strip().lower().split())


def normalize_season_token(value: object) -> str:
    token = str(value).strip() if value is not None else ""
    return token if token else "<UNK_SEASON>"


def compute_lead_trail_tensor(
    home_goals: torch.Tensor,
    away_goals: torch.Tensor,
    home_away_ids: torch.Tensor,
) -> torch.Tensor:
    diff = home_goals.float() - away_goals.float()
    lt = torch.zeros_like(diff)
    lt[home_away_ids == 1] = torch.sign(diff[home_away_ids == 1])
    lt[home_away_ids == 2] = -torch.sign(diff[home_away_ids == 2])
    return lt


# ── Structural mask ────────────────────────────────────────────────────────────
# The model never samples half_end or half_start. The heuristic owns them.

def apply_structural_masks(
    event_logits: torch.Tensor,
    half_end_ids: Sequence[int],
    half_start_ids: Sequence[int],
) -> torch.Tensor:
    masked = event_logits.clone()
    for ids in (half_end_ids, half_start_ids):
        if ids:
            idx = torch.tensor(list(ids), device=event_logits.device, dtype=torch.long)
            masked[:, idx] = float("-inf")
    return masked


# ── Model loading ──────────────────────────────────────────────────────────────

def load_model(checkpoint_path: Path, device: torch.device) -> Tuple[GPT, Dict[str, Any]]:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = ckpt["model"]
    for key in list(state_dict.keys()):
        if key.startswith("_orig_mod."):
            state_dict[key[len("_orig_mod."):]] = state_dict.pop(key)
    cfg = ckpt.get("config", {})

    p: Dict[str, Any] = {}
    for ck, gk in [
        ("vocab_size","vocab_size"), ("block_size","block_size"), ("n_layer","n_layer"),
        ("n_head","n_head"), ("n_embd","n_embd"), ("dropout","dropout"), ("bias","bias"),
        ("use_relative_attention_bias","use_relative_attention_bias"),
        ("relative_attention_distance_buckets","relative_attention_distance_buckets"),
        ("relative_attention_time_buckets","relative_attention_time_buckets"),
        ("wide_ffn_layers","wide_ffn_layers"), ("num_moe_experts","num_moe_experts"),
        ("num_experts_per_token","num_experts_per_token"),
        ("num_cont_features","num_cont_features"),
        ("team_vocab_size","team_vocab_size"), ("team_season_vocab_size","team_season_vocab_size"),
        ("player_vocab_size","player_vocab_size"), ("position_vocab_size","position_vocab_size"),
        ("aux_discrete_input_heads","discrete_input_heads"),
        ("aux_discrete_output_heads","discrete_output_heads"),
        ("discrete_input_heads","discrete_input_heads"),
        ("discrete_output_heads","discrete_output_heads"),
        ("use_active_lineup_context","use_active_lineup_context"),
        ("use_spatial_context","use_spatial_context"),
        ("use_team_season_context","use_team_season_context"),
        ("team_season_alpha","team_season_alpha"),
        ("loss_event_weight","loss_event_weight"),
        ("loss_delta_t_weight","loss_delta_t_weight"),
        ("loss_soft_condition_weight","loss_soft_condition_weight"),
        ("loss_delta_t_tiny_weight","loss_delta_t_tiny_weight"),
        ("loss_team_weight","loss_team_weight"), ("loss_player_weight","loss_player_weight"),
        ("loss_position_weight","loss_position_weight"), ("loss_loc_weight","loss_loc_weight"),
        ("loss_under_pressure_weight","loss_under_pressure_weight"),
        ("loss_possession_change_weight","loss_possession_change_weight"),
        ("delta_t_epsilon","delta_t_epsilon"), ("delta_t_huber_delta","delta_t_huber_delta"),
        ("delta_t_tiny_threshold","delta_t_tiny_threshold"), ("loc_huber_delta","loc_huber_delta"),
    ]:
        if ck in cfg:
            p[gk] = cfg[ck]

    if "vocab_size" not in p:
        if "lm_head.weight" in state_dict:
            p["vocab_size"] = state_dict["lm_head.weight"].shape[0]
        elif "transformer.wte.weight" in state_dict:
            p["vocab_size"] = state_dict["transformer.wte.weight"].shape[0]
    if "n_embd" not in p and "transformer.wte.weight" in state_dict:
        p["n_embd"] = state_dict["transformer.wte.weight"].shape[1]
    if "block_size" not in p:
        p["block_size"] = cfg.get("block_size", 1024)
    if "n_layer" not in p:
        idxs = {int(k.split(".")[2]) for k in state_dict if k.startswith("transformer.h.") and k.split(".")[2].isdigit()}
        if idxs:
            p["n_layer"] = max(idxs) + 1
    if "cont_mlp.0.weight" in state_dict:
        p["num_cont_features"] = state_dict["cont_mlp.0.weight"].shape[1]

    allowed = ["team", "player", "position"]
    in_heads = set(p.get("discrete_input_heads") or [])
    out_heads = set(p.get("discrete_output_heads") or [])
    for key, field_name, head_set in [
        ("team_embed.weight", "team_vocab_size", in_heads),
        ("player_embed.weight", "player_vocab_size", in_heads),
        ("position_embed.weight", "position_vocab_size", in_heads),
    ]:
        if key in state_dict:
            p[field_name] = state_dict[key].shape[0]
            head_set.add(field_name.replace("_vocab_size", ""))
    for key, field_name, head_set in [
        ("team_head.weight", "team_vocab_size", out_heads),
        ("player_head.weight", "player_vocab_size", out_heads),
        ("position_head.weight", "position_vocab_size", out_heads),
    ]:
        if key in state_dict:
            p[field_name] = state_dict[key].shape[0]
            head_set.add(field_name.replace("_vocab_size", ""))
    if "team_season_embed.weight" in state_dict:
        p["team_season_vocab_size"] = state_dict["team_season_embed.weight"].shape[0]
        p["use_team_season_context"] = True
    if "active_lineup_context_mlp.0.weight" in state_dict or "active_lineup_context_mlp.2.weight" in state_dict:
        p["use_active_lineup_context"] = True
    p["discrete_input_heads"] = [h for h in allowed if h in in_heads]
    p["discrete_output_heads"] = [h for h in allowed if h in out_heads]

    defaults = {
        "vocab_size": 50304, "block_size": 1024, "n_layer": 12, "n_head": 12,
        "n_embd": 768, "dropout": 0.0, "bias": True,
        "use_relative_attention_bias": False,
        "relative_attention_distance_buckets": None,
        "relative_attention_time_buckets": None,
        "wide_ffn_layers": None, "num_moe_experts": 8, "num_experts_per_token": None,
        "num_cont_features": 0, "team_vocab_size": 0, "team_season_vocab_size": 0,
        "player_vocab_size": 0, "position_vocab_size": 0,
        "discrete_input_heads": [], "discrete_output_heads": [],
        "use_active_lineup_context": False, "use_spatial_context": False,
        "use_team_season_context": False, "team_season_alpha": 0.1,
        "loss_event_weight": 1.0, "loss_delta_t_weight": 0.0,
        "loss_soft_condition_weight": 0.0, "loss_delta_t_tiny_weight": 1.0,
        "loss_team_weight": 1.0, "loss_player_weight": 1.0, "loss_position_weight": 1.0,
        "loss_loc_weight": 0.0, "loss_under_pressure_weight": 0.0,
        "loss_possession_change_weight": 0.0,
        "delta_t_epsilon": 1e-3, "delta_t_huber_delta": 1.0,
        "delta_t_tiny_threshold": 1e-2, "loc_huber_delta": 1.0,
    }
    for k, v in defaults.items():
        if k not in p:
            p[k] = v

    if "delta_t_head.weight" in state_dict:
        p["loss_delta_t_weight"] = 1.0
    if "loc_head.weight" in state_dict:
        p["loss_loc_weight"] = 1.0
    if "under_pressure_head.weight" in state_dict:
        p["loss_under_pressure_weight"] = 1.0
    if "possession_change_head.weight" in state_dict:
        p["loss_possession_change_weight"] = 1.0

    model = GPT(GPTConfig(**p))
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    model.to(device)
    return model, cfg


# ── Cont feature helpers ───────────────────────────────────────────────────────

def resolve_cont_feature_order(cfg: Dict[str, Any], num_cont_features: int) -> List[str]:
    aux = cfg.get("aux_input_mode")
    if aux is not None:
        mode = str(aux).strip().lower()
        if mode in {"none", ""}:
            extras: List[str] = []
        elif mode == "all":
            extras = ["loc", "goals"]
        else:
            extras = [x.strip().lower() for x in mode.split(",") if x.strip()]
        extras = ["abs_time" if x == "time" else x for x in extras]
        order: List[str] = []
        if "loc" in extras: order.append("loc")
        order.append("abs_time")
        if "delta_t" in extras: order.append("delta_t")
        if "goals" in extras:
            order += ["home_goals", "away_goals"]
        else:
            if "home_goals" in extras: order.append("home_goals")
            if "away_goals" in extras: order.append("away_goals")
        if "lead_trail" in extras: order.append("lead_trail")
        if "under_pressure" in extras: order.append("under_pressure")
        if "possession_change" in extras: order.append("possession_change")
        return order
    lookup = {
        0: [], 1: ["abs_time"], 2: ["abs_time", "delta_t"],
        9: ["loc","abs_time","delta_t","home_goals","away_goals","lead_trail","under_pressure","possession_change"],
    }
    if num_cont_features in lookup:
        return lookup[num_cont_features]
    raise ValueError(f"Cannot infer cont_feature_order for num_cont_features={num_cont_features}")


def build_cont_features(
    order: Sequence[str],
    loc_xy: torch.Tensor,
    abs_time: torch.Tensor,
    delta_t: torch.Tensor,
    home_goals: torch.Tensor,
    away_goals: torch.Tensor,
    lead_trail: torch.Tensor,
    under_pressure: torch.Tensor,
    possession_change: torch.Tensor,
    expected_dim: int,
) -> Optional[torch.Tensor]:
    if expected_dim == 0:
        return None
    parts = []
    for name in order:
        if name == "loc": parts.append(loc_xy)
        elif name == "abs_time": parts.append(abs_time.unsqueeze(-1))
        elif name == "delta_t": parts.append(delta_t.unsqueeze(-1))
        elif name == "home_goals": parts.append(home_goals.unsqueeze(-1))
        elif name == "away_goals": parts.append(away_goals.unsqueeze(-1))
        elif name == "lead_trail": parts.append(lead_trail.unsqueeze(-1))
        elif name == "under_pressure": parts.append(under_pressure.unsqueeze(-1))
        elif name == "possession_change": parts.append(possession_change.unsqueeze(-1))
    if not parts:
        return None
    return torch.cat(parts, dim=-1)


# ── Forward pass ───────────────────────────────────────────────────────────────

def build_last_hidden_and_event_logits(
    model: GPT,
    idx: torch.Tensor,
    cont_features: Optional[torch.Tensor],
    time_values: Optional[torch.Tensor],
    inputs_team: Optional[torch.Tensor],
    inputs_team_season: Optional[torch.Tensor],
    inputs_home_away: Optional[torch.Tensor],
    inputs_player: Optional[torch.Tensor],
    lineup_home_player_ids: Optional[torch.Tensor],
    lineup_away_player_ids: Optional[torch.Tensor],
    lineup_home_mask: Optional[torch.Tensor],
    lineup_away_mask: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    idx = torch.clamp(idx, 0, model.config.vocab_size - 1)
    x = model.transformer.wte(idx)
    if model.cont_mlp is not None and cont_features is not None:
        x = x + model.cont_mlp(cont_features)
    if model.team_embed is not None:
        t = inputs_team if inputs_team is not None else torch.zeros_like(idx)
        x = x + model.team_embed(torch.clamp(t, 0, model.config.team_vocab_size - 1))
    if model.team_season_embed is not None:
        ts = inputs_team_season if inputs_team_season is not None else torch.zeros_like(idx)
        x = x + model.team_season_alpha * model.team_season_embed(
            torch.clamp(ts, 0, model.config.team_season_vocab_size - 1))
    if model.home_away_embed is not None:
        ha = inputs_home_away if inputs_home_away is not None else torch.zeros_like(idx)
        x = x + model.home_away_embed(torch.clamp(ha, 0, 2))
    if model.player_embed is not None:
        pl = inputs_player if inputs_player is not None else torch.zeros_like(idx)
        x = x + model.player_embed(torch.clamp(pl, 0, model.config.player_vocab_size - 1))
    if (model.use_active_lineup_context
            and model.active_player_embed is not None
            and model.active_lineup_context_mlp is not None
            and lineup_home_player_ids is not None
            and lineup_away_player_ids is not None):
        dev = idx.device
        home_ids = torch.clamp(lineup_home_player_ids.to(dev, torch.long), 0, max(model.config.player_vocab_size - 1, 0))
        away_ids = torch.clamp(lineup_away_player_ids.to(dev, torch.long), 0, max(model.config.player_vocab_size - 1, 0))
        hm = lineup_home_mask.to(dev).float() if lineup_home_mask is not None else torch.ones_like(home_ids, dtype=torch.float32)
        am = lineup_away_mask.to(dev).float() if lineup_away_mask is not None else torch.ones_like(away_ids, dtype=torch.float32)
        hv = model._masked_mean(model.active_player_embed(home_ids), hm)
        av = model._masked_mean(model.active_player_embed(away_ids), am)
        own, opp = model._select_own_opp(hv, av, inputs_home_away)
        x = x + model.active_lineup_context_mlp(torch.cat([own, opp, own - opp], dim=-1))
    x = model.transformer.drop(x)
    for block in model.transformer.h:
        x = block(x, time_values=time_values)
    x = model.transformer.ln_f(x)
    hidden = x[:, -1, :]
    logits = model.lm_head(hidden)
    return hidden, logits


def get_aux_predictions(
    model: GPT,
    hidden: torch.Tensor,
    event_ids: torch.Tensor,
    active_team_ids: torch.Tensor,
) -> Dict[str, Optional[torch.Tensor]]:
    x = hidden + model.event_condition_embed(event_ids)
    result: Dict[str, Optional[torch.Tensor]] = {
        "delta_t": None, "loc_xy": None, "team_logits": None,
        "player_logits": None, "under_pressure_prob": None,
        "possession_change_prob": None,
    }
    if model.delta_t_head is not None:
        eps = getattr(model.config, "delta_t_epsilon", 1e-3)
        log_dt = model.delta_t_head(x)[..., 0]
        non_tiny = torch.clamp(torch.exp(log_dt) - eps, min=0.0)
        if getattr(model, "delta_t_tiny_head", None) is not None:
            thr = getattr(model.config, "delta_t_tiny_threshold", 1e-2)
            tiny_prob = torch.sigmoid(model.delta_t_tiny_head(x)[..., 0])
            result["delta_t"] = torch.where(tiny_prob >= 0.5, torch.full_like(non_tiny, thr * 0.5), torch.clamp(non_tiny, min=thr))
        else:
            result["delta_t"] = non_tiny
    if model.loc_head is not None:
        loc = model.loc_head(x)
        loc[..., 0] = torch.clamp(loc[..., 0], 0.0, LOC_X_MAX)
        loc[..., 1] = torch.clamp(loc[..., 1], 0.0, LOC_Y_MAX)
        result["loc_xy"] = loc
    if model.team_head is not None:
        result["team_logits"] = torch.gather(model.team_head(x), 1, active_team_ids)
    if model.player_head is not None:
        result["player_logits"] = model.player_head(x)
    if model.under_pressure_head is not None:
        result["under_pressure_prob"] = torch.sigmoid(model.under_pressure_head(x)[..., 0])
    if model.possession_change_head is not None:
        result["possession_change_prob"] = torch.sigmoid(model.possession_change_head(x)[..., 0])
    return result


def sample_logits(logits: torch.Tensor, temperature: float = 1.0, top_k: Optional[int] = None) -> torch.Tensor:
    scaled = logits / max(temperature, 1e-6)
    if top_k is not None:
        k = min(top_k, scaled.size(-1))
        vals, _ = torch.topk(scaled, k, dim=-1)
        scaled = torch.where(scaled < vals[..., [-1]], torch.full_like(scaled, float("-inf")), scaled)
    return torch.multinomial(F.softmax(scaled, dim=-1), num_samples=1).squeeze(-1)


def sample_masked(logits: torch.Tensor, allowed: Sequence[int], temperature: float, top_k: Optional[int], fallback: int) -> int:
    valid = sorted({int(i) for i in allowed if 0 <= int(i) < logits.numel()})
    if not valid:
        return fallback
    masked = torch.full_like(logits, float("-inf"))
    masked[torch.tensor(valid, device=logits.device, dtype=torch.long)] = logits[torch.tensor(valid, device=logits.device, dtype=torch.long)]
    return int(sample_logits(masked.unsqueeze(0), temperature, top_k)[0].item())


# ── Sequence buffer helpers ────────────────────────────────────────────────────

def init_buffer(seed: torch.Tensor, block_size: int) -> torch.Tensor:
    b, s = seed.shape[:2]
    buf = torch.zeros((b, block_size) + tuple(seed.shape[2:]), dtype=seed.dtype, device=seed.device)
    if s > 0:
        buf[:, :s] = seed
    return buf


def append_feature(buf: torch.Tensor, idx: torch.Tensor, vals: torch.Tensor, cur_len: int, block_size: int) -> None:
    vals = vals.to(device=buf.device, dtype=buf.dtype)
    if cur_len < block_size:
        buf[idx, cur_len] = vals
    else:
        buf[idx, :-1] = buf[idx, 1:].clone()
        buf[idx, -1] = vals


def append_feature_single(buf: torch.Tensor, row: int, val: torch.Tensor, cur_len: int, block_size: int) -> int:
    """Append a single value for a single row. Returns new cur_len."""
    idx = torch.tensor([row], device=buf.device, dtype=torch.long)
    val_b = val.unsqueeze(0)
    append_feature(buf, idx, val_b, cur_len, block_size)
    return min(cur_len + 1, block_size)


# ── State update ───────────────────────────────────────────────────────────────

def update_state(
    state: SimulationState,
    event_base: str,
    event_outcome: Optional[str],
    delta_t: float,
    next_team: int,
    next_team_is_home: Optional[bool],
    next_player: int,
    next_position: int,
    next_home_away: int,
    next_loc_xy: torch.Tensor,
    next_under_pressure: float,
    next_possession_change: float,
) -> SimulationState:
    effective_delta_t = max(0.0, delta_t)
    next_abs_time = state.abs_time_current + effective_delta_t
    next_half = state.current_half
    next_half_end_count = state.half_end_count
    next_home_goals = state.home_goals
    next_away_goals = state.away_goals

    if is_goal_event(event_base, event_outcome):
        if event_base == "own_goal_against":
            if next_team_is_home is True: next_away_goals += 1
            elif next_team_is_home is False: next_home_goals += 1
        else:
            if next_team_is_home is True: next_home_goals += 1
            elif next_team_is_home is False: next_away_goals += 1

    if event_base == "half_end":
        next_half_end_count += 1
        if next_half_end_count == 2:
            next_half = 2
            next_abs_time = 45.0  # reset clock for second half

    admin_counts = dict(state.admin_counts)
    if event_base in ADMIN_BASES:
        admin_counts[event_base] = admin_counts.get(event_base, 0) + 1

    return SimulationState(
        abs_time_current=next_abs_time,
        current_half=next_half,
        half_end_count=next_half_end_count,
        home_goals=next_home_goals,
        away_goals=next_away_goals,
        last_event_base=event_base,
        last_event_outcome=event_outcome,
        last_team=next_team,
        last_player=next_player,
        last_position=next_position,
        last_home_away=next_home_away,
        last_loc_xy=next_loc_xy.detach().cpu().clone(),
        last_under_pressure=float(next_under_pressure),
        last_possession_change=float(next_possession_change),
        admin_counts=admin_counts,
    )


# ── Match preparation ──────────────────────────────────────────────────────────

def prepare_match(
    dataset: StatsBombMatchDataset,
    match_idx: int,
    context_events: int,
    cont_feature_order: Sequence[str],
    use_team_season_context: bool,
    need_lineup: bool,
    block_size: int,
) -> Optional[PreparedMatch]:
    meta = dataset.get_match(match_idx, include_tokens=False)
    tokens = dataset.get_tokens(match_idx).to(torch.long)
    if tokens.numel() == 0:
        return None
    n = int(tokens.numel())
    seed_len = min(context_events, n)
    if seed_len <= 0:
        return None

    def _disc(getter):
        try:
            v = getter(match_idx)
            return v.to(torch.long) if v is not None and len(v) > 0 else torch.zeros(n, dtype=torch.long)
        except Exception:
            return torch.zeros(n, dtype=torch.long)

    def _float(getter):
        try:
            v = getter(match_idx)
            return v.to(torch.float32) if v is not None and len(v) > 0 else torch.zeros(n, dtype=torch.float32)
        except Exception:
            return torch.zeros(n, dtype=torch.float32)

    def _ctx(getter, fallback):
        try:
            v = getter(match_idx)
            return v if v is not None else fallback
        except Exception:
            return fallback

    team_ids = _disc(dataset.get_team_ids)
    player_ids = _disc(dataset.get_player_ids)
    position_ids = _disc(dataset.get_position_ids)
    loc_xy = _ctx(dataset.get_loc_xy, torch.zeros(n, 2, dtype=torch.float32)).to(torch.float32)
    abs_time = _float(dataset.get_abs_time)
    delta_t = _float(dataset.get_delta_t)
    home_goals = _disc(dataset.get_home_goals)
    away_goals = _disc(dataset.get_away_goals)
    under_pressure = _float(dataset.get_under_pressure)
    possession_change = _float(dataset.get_possession_change)

    teams_meta = dataset.meta.get("teams", {})
    id_to_team_token = list(teams_meta.get("id_to_token", []))
    vocab_to_sb: Dict[int, int] = {}
    sb_to_vocab: Dict[int, int] = {}
    vocab_to_name: Dict[int, str] = {}
    for vid, tok in enumerate(id_to_team_token):
        vocab_to_name[vid] = str(tok).strip()
        parsed = parse_entity_vocab_id(tok)
        if parsed is not None:
            vocab_to_sb[vid] = parsed
            sb_to_vocab[parsed] = vid

    home_sb = meta.get("home_team_id", meta.get("reference_team_id"))
    away_sb = meta.get("away_team_id")
    if isinstance(home_sb, str) and home_sb.isdigit(): home_sb = int(home_sb)
    if isinstance(away_sb, str) and away_sb.isdigit(): away_sb = int(away_sb)

    home_name = normalize_team_name(meta.get("home_team_name") or meta.get("reference_team_name", ""))
    away_name = normalize_team_name(meta.get("away_team_name", ""))

    def team_is_home(vid: int) -> Optional[bool]:
        sb = vocab_to_sb.get(vid)
        if sb is not None:
            if isinstance(home_sb, int) and sb == home_sb: return True
            if isinstance(away_sb, int) and sb == away_sb: return False
        name = normalize_team_name(vocab_to_name.get(vid, ""))
        if name == home_name: return True
        if name == away_name: return False
        return None

    home_away_vals = [1 if team_is_home(int(t)) is True else 2 if team_is_home(int(t)) is False else 0 for t in team_ids.tolist()]
    home_away_ids = torch.tensor(home_away_vals, dtype=torch.long)

    home_vocab = sb_to_vocab.get(home_sb) if isinstance(home_sb, int) else 0
    away_vocab = sb_to_vocab.get(away_sb) if isinstance(away_sb, int) else 0
    atl: List[int] = []
    for v in (home_vocab, away_vocab):
        if v and v not in atl: atl.append(v)
    for v in team_ids.tolist():
        if int(v) not in (0, *atl): atl.append(int(v))
        if len(atl) == 2: break
    while len(atl) < 2:
        atl.append(atl[-1] if atl else 0)
    active_team_ids = torch.tensor(atl[:2], dtype=torch.long)

    season_tok = normalize_season_token(meta.get("season"))
    all_seasons = sorted({
        normalize_season_token(m.get("season"))
        for m in (getattr(dataset, "match_metadata", None) or [])
        if isinstance(m, dict) and normalize_season_token(m.get("season")) != "<UNK_SEASON>"
    })
    season_to_id = {s: i + 1 for i, s in enumerate(all_seasons)}
    season_id = season_to_id.get(season_tok, 0)
    stride = max(len(id_to_team_token) - 1, 0)
    team_season_ids = torch.zeros_like(team_ids)
    if use_team_season_context and season_id > 0 and stride > 0:
        vmask = (team_ids > 0) & (team_ids < len(id_to_team_token))
        team_season_ids[vmask] = 1 + (season_id - 1) * stride + (team_ids[vmask] - 1)
    team_season_lookup: Dict[int, int] = {}
    if use_team_season_context:
        for tid in team_ids.unique().tolist():
            if int(tid) <= 0: continue
            mask = team_ids == int(tid)
            if mask.any():
                v = int(team_season_ids[mask][0].item())
                if v > 0: team_season_lookup[int(tid)] = v

    lhpi = torch.zeros(n, 11, dtype=torch.long)
    lapi = torch.zeros(n, 11, dtype=torch.long)
    lhm = torch.zeros(n, 11, dtype=torch.uint8)
    lam = torch.zeros(n, 11, dtype=torch.uint8)
    if need_lineup:
        try:
            hsi = _ctx(dataset.get_lineup_home_state_ids, torch.zeros(n, dtype=torch.long)).to(torch.long)
            asi = _ctx(dataset.get_lineup_away_state_ids, torch.zeros(n, dtype=torch.long)).to(torch.long)
            lsp = _ctx(dataset.get_lineup_state_players, torch.zeros(1, 11, dtype=torch.long)).to(torch.long)
            lsm = _ctx(dataset.get_lineup_state_masks, torch.zeros(1, 11, dtype=torch.uint8)).to(torch.uint8)
            if lsp.dim() == 2 and lsp.size(-1) == 11:
                cap = max(int(lsp.size(0)) - 1, 0)
                lhpi = lsp[torch.clamp(hsi, 0, cap)]
                lapi = lsp[torch.clamp(asi, 0, cap)]
                lhm = lsm[torch.clamp(hsi, 0, cap)]
                lam = lsm[torch.clamp(asi, 0, cap)]
        except Exception:
            pass

    lead_trail = compute_lead_trail_tensor(home_goals.float(), away_goals.float(), home_away_ids)

    id_to_token = list(dataset.meta.get("events", {}).get("id_to_token", []))
    half_end_count = 0
    last_base = "<unk>"
    last_outcome: Optional[str] = None
    admin_counts: Dict[str, int] = {}
    for tid in tokens[:seed_len].tolist():
        name = id_to_token[tid] if 0 <= tid < len(id_to_token) else "<UNK>"
        b, o = parse_fused_event_token(name)
        b = b.lower()
        o = o.lower() if o else None
        if b == "half_end": half_end_count += 1
        if b in ADMIN_BASES: admin_counts[b] = admin_counts.get(b, 0) + 1
        last_base, last_outcome = b, o

    # Since heuristic owns all half boundaries, we skip past any partial
    # boundary sequence in the seed by rounding half_end_count down to the
    # nearest even number. Odd counts mean we're mid-pair; treat as if the
    # pair is complete.
    half_end_count_rounded = (half_end_count // 2) * 2
    current_half = 2 if half_end_count_rounded >= 2 else 1

    if half_end_count >= 2:
        print(
            f"[warn] match={meta.get('match_id', match_idx)} seed has half_end_count={half_end_count} "
            f"— simulation starts in second half. Consider reducing --context_events."
        )

    initial_state = SimulationState(
        abs_time_current=float(abs_time[seed_len - 1].item()) if seed_len > 0 else 0.0,
        current_half=current_half,
        half_end_count=half_end_count_rounded,
        home_goals=int(home_goals[seed_len - 1].item()) if seed_len > 0 else 0,
        away_goals=int(away_goals[seed_len - 1].item()) if seed_len > 0 else 0,
        last_event_base=last_base,
        last_event_outcome=last_outcome,
        last_team=int(team_ids[seed_len - 1].item()) if seed_len > 0 else 0,
        last_player=int(player_ids[seed_len - 1].item()) if seed_len > 0 else 0,
        last_position=int(position_ids[seed_len - 1].item()) if seed_len > 0 else 0,
        last_home_away=int(home_away_ids[seed_len - 1].item()) if seed_len > 0 else 0,
        last_loc_xy=loc_xy[seed_len - 1].clone() if seed_len > 0 else torch.zeros(2),
        last_under_pressure=float(under_pressure[seed_len - 1].item()) if seed_len > 0 else 0.0,
        last_possession_change=float(possession_change[seed_len - 1].item()) if seed_len > 0 else 0.0,
        admin_counts=admin_counts,
    )

    home_player_pool = sorted({int(player_ids[i]) for i in range(n) if int(home_away_ids[i]) == 1 and int(player_ids[i]) > 0})
    away_player_pool = sorted({int(player_ids[i]) for i in range(n) if int(home_away_ids[i]) == 2 and int(player_ids[i]) > 0})

    sl = seed_len
    return PreparedMatch(
        match_idx=match_idx,
        match_id=str(meta.get("match_id", match_idx)),
        home_team_name=meta.get("home_team_name") or meta.get("reference_team_name", "Home"),
        away_team_name=meta.get("away_team_name", "Away"),
        home_team_vocab_id=int(home_vocab or 0),
        away_team_vocab_id=int(away_vocab or 0),
        active_team_ids=active_team_ids,
        seed_len=sl,
        seed_tokens=tokens[:sl].clone(),
        seed_team_ids=team_ids[:sl].clone(),
        seed_team_season_ids=team_season_ids[:sl].clone(),
        seed_home_away_ids=home_away_ids[:sl].clone(),
        seed_player_ids=player_ids[:sl].clone(),
        seed_position_ids=position_ids[:sl].clone(),
        seed_loc_xy=loc_xy[:sl].clone(),
        seed_abs_time=abs_time[:sl].clone(),
        seed_delta_t=delta_t[:sl].clone(),
        seed_home_goals=home_goals[:sl].clone(),
        seed_away_goals=away_goals[:sl].clone(),
        seed_lead_trail=lead_trail[:sl].clone(),
        seed_under_pressure=under_pressure[:sl].clone(),
        seed_possession_change=possession_change[:sl].clone(),
        seed_lineup_home_player_ids=lhpi[:sl].clone(),
        seed_lineup_away_player_ids=lapi[:sl].clone(),
        seed_lineup_home_mask=lhm[:sl].clone(),
        seed_lineup_away_mask=lam[:sl].clone(),
        initial_state=initial_state,
        current_lineup_home_player_ids=lhpi[sl - 1].clone() if sl > 0 else torch.zeros(11, dtype=torch.long),
        current_lineup_away_player_ids=lapi[sl - 1].clone() if sl > 0 else torch.zeros(11, dtype=torch.long),
        current_lineup_home_mask=lhm[sl - 1].clone() if sl > 0 else torch.zeros(11, dtype=torch.uint8),
        current_lineup_away_mask=lam[sl - 1].clone() if sl > 0 else torch.zeros(11, dtype=torch.uint8),
        team_season_lookup=team_season_lookup,
        home_player_pool=home_player_pool,
        away_player_pool=away_player_pool,
        home_score_actual=int(home_goals[-1].item()) if n > 0 else 0,
        away_score_actual=int(away_goals[-1].item()) if n > 0 else 0,
        minutes_actual=float(abs_time[-1].item()) if n > 0 else 0.0,
        num_actual_events=int(n),
        # Post-seed slice used for the delta_t histogram + per-event delta comparison.
        reference_tokens=tokens[sl:].clone() if sl < n else torch.zeros(0, dtype=torch.long),
        reference_delta_t=delta_t[sl:].clone() if sl < n else torch.zeros(0, dtype=torch.float32),
    )


def choose_players(slot: SlotState, team: int, base: str) -> List[int]:
    pm = slot.prepared_match
    if team == pm.home_team_vocab_id:
        active = set(slot.current_lineup_home_player_ids[slot.current_lineup_home_mask.bool()].tolist())
        pool = pm.home_player_pool
    elif team == pm.away_team_vocab_id:
        active = set(slot.current_lineup_away_player_ids[slot.current_lineup_away_mask.bool()].tolist())
        pool = pm.away_player_pool
    else:
        active = set()
        pool = pm.home_player_pool + pm.away_player_pool
    active = {int(x) for x in active if int(x) > 0}
    pool = [int(x) for x in pool if int(x) > 0]
    inactive = [x for x in pool if x not in active]
    if base == "player_off": return list(active) or pool
    if base in {"player_on", "substitution"}: return inactive or pool or list(active)
    return list(active) or pool


# ── Delta-t analysis helpers ───────────────────────────────────────────────────
# These mirror their counterparts in simulate_dataset_batched_goal_experiments.py
# so downstream tooling can read both outputs the same way.

def histogram_counts(values: torch.Tensor, bin_edges: torch.Tensor) -> torch.Tensor:
    if values.numel() == 0:
        return torch.zeros(bin_edges.numel() - 1, dtype=torch.long)
    buckets = torch.bucketize(values.to(dtype=torch.float32).cpu(), bin_edges.cpu(), right=False)
    buckets = torch.clamp(buckets - 1, min=0, max=bin_edges.numel() - 2)
    return torch.bincount(buckets, minlength=bin_edges.numel() - 1).to(dtype=torch.long)


def _safe_quantile(sorted_values: Sequence[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    idx = max(0.0, min(float(q), 1.0)) * (len(sorted_values) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = idx - lo
    return float(sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac)


def summarize_delta_values(values: Sequence[float]) -> Dict[str, float]:
    if not values:
        return {
            "count": 0.0,
            "mean_delta_t": 0.0,
            "median_delta_t": 0.0,
            "p90_delta_t": 0.0,
            "frac_le_1e3": 0.0,
            "frac_le_1e2": 0.0,
        }
    sorted_values = sorted(float(v) for v in values)
    count = len(sorted_values)
    return {
        "count": float(count),
        "mean_delta_t": float(sum(sorted_values) / count),
        "median_delta_t": float(_safe_quantile(sorted_values, 0.5)),
        "p90_delta_t": float(_safe_quantile(sorted_values, 0.9)),
        "frac_le_1e3": float(sum(v <= 1e-3 for v in sorted_values) / count),
        "frac_le_1e2": float(sum(v <= 1e-2 for v in sorted_values) / count),
    }


def build_delta_profile_rows(
    reference_values_by_name: Dict[str, List[float]],
    generated_values_by_name: Dict[str, List[float]],
    rollouts_per_game: int,
    name_field: str,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    scale_reference_by = max(int(rollouts_per_game), 1)
    all_names = sorted(set(reference_values_by_name) | set(generated_values_by_name))
    for name in all_names:
        ref_summary = summarize_delta_values(reference_values_by_name.get(name, []))
        gen_summary = summarize_delta_values(generated_values_by_name.get(name, []))
        reference_count = int(ref_summary["count"])
        generated_count = int(gen_summary["count"])
        if reference_count == 0 and generated_count == 0:
            continue
        rows.append({
            name_field: name,
            "reference_count": reference_count,
            "reference_count_scaled": reference_count * scale_reference_by,
            "generated_count": generated_count,
            "delta_count_vs_scaled_reference": generated_count - reference_count * scale_reference_by,
            "reference_mean_delta_t": ref_summary["mean_delta_t"],
            "reference_median_delta_t": ref_summary["median_delta_t"],
            "reference_p90_delta_t": ref_summary["p90_delta_t"],
            "reference_frac_le_1e3": ref_summary["frac_le_1e3"],
            "reference_frac_le_1e2": ref_summary["frac_le_1e2"],
            "generated_mean_delta_t": gen_summary["mean_delta_t"],
            "generated_median_delta_t": gen_summary["median_delta_t"],
            "generated_p90_delta_t": gen_summary["p90_delta_t"],
            "generated_frac_le_1e3": gen_summary["frac_le_1e3"],
            "generated_frac_le_1e2": gen_summary["frac_le_1e2"],
        })
    rows.sort(key=lambda row: int(row["generated_count"]), reverse=True)
    return rows


def write_csv(path: Path, rows: Sequence[Dict[str, Any]], fieldnames: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


# ── Args ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Half-end time heuristic simulation")
    p.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT_PATH)
    p.add_argument("--config", type=str, default=None)
    p.add_argument("--meta_path", type=str, default=None)
    p.add_argument("--index_path", type=str, default=None)
    p.add_argument("--out_dir", type=str, default=None)
    p.add_argument("--split", type=str, default="all", choices=["all", "train", "val"])
    p.add_argument("--max_games", type=int, default=None)
    p.add_argument("--match_ids", type=str, default=None,
                   help="Comma-separated StatsBomb match_id strings to simulate "
                        "(e.g. '<MATCH_ID_A>,<MATCH_ID_B>,<MATCH_ID_C>'). Overrides "
                        "--split; --max_games is still applied to truncate the "
                        "resolved list.")
    p.add_argument("--match_ids_file", type=str, default=None,
                   help="Path to a text file with one StatsBomb match_id per line. "
                        "Same semantics as --match_ids; ignored if --match_ids is set.")
    # Holdout-model support — mirrors simulate_season.py so a checkpoint
    # trained on a filtered index can still be run against held-out matches.
    p.add_argument("--full_index_path", type=str, default=None,
                   help="Path to the full (unfiltered) index for match lookup. "
                        "If provided, the dataset is instantiated from this index "
                        "instead of --index_path — needed when the checkpoint's "
                        "training index_path excluded the matches you want to "
                        "simulate here. Defaults to --index_path.")
    p.add_argument("--synthetic_patch", action="store_true",
                   help="Patch team_season_embed rows the model couldn't have "
                        "learned from data. Truth signal is index membership: "
                        "rows for (team, target_season) pairs not present in "
                        "--full_index_path are filled from the team's most-recent "
                        "in-index season. Only meaningful when the target "
                        "season(s) were excluded from training (holdout runs).")
    p.add_argument("--patch_seasons", type=str, default=None,
                   help="Comma-separated season tokens to patch (e.g. "
                        "'2024_2025' or '2023_2024,2024_2025'). If not set and "
                        "--synthetic_patch is on, the set of seasons is derived "
                        "from the resolved target matches' metadata.")
    p.add_argument("--team_season_mapping_path", type=str, default=None,
                   help="Path to team-season mapping pkl. Inferred from --meta_path "
                        "when unset. Only consulted if --synthetic_patch is set.")
    p.add_argument("--context_events", type=int, default=100)
    p.add_argument("--rollouts_per_game", type=int, default=4)
    p.add_argument("--active_batch_size", type=int, default=256)
    p.add_argument("--max_events", type=int, default=20000)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top_k", type=int, default=None)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--allow_tf32", action="store_true")

    # Experiment: rescale long predicted deltas to inflate the tail and reduce
    # total simulated event counts. Real games have long inter-event gaps that
    # the model under-produces; multiplying any predicted delta above
    # rescale_threshold by rescale_ratio compensates without changing tokens.
    p.add_argument("--rescale_long_deltas", action="store_true",
                   help="Enable post-hoc multiplication of long predicted deltas.")
    p.add_argument("--rescale_threshold", type=float, default=0.5,
                   help="Predicted deltas above this (minutes) are rescaled.")
    p.add_argument("--rescale_ratio", type=float, default=2.0,
                   help="Multiplier applied to predicted deltas above rescale_threshold.")
    return p.parse_args()


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = args.allow_tf32
        torch.backends.cudnn.allow_tf32 = args.allow_tf32

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    print(f"Loading model from {ckpt_path}")
    model, ckpt_cfg = load_model(ckpt_path, device)

    cfg_overrides: Dict[str, Any] = {}
    if args.config:
        cfg_overrides = runpy.run_path(args.config)

    def _pick(cli_val, key, fallback):
        if cli_val: return cli_val
        v = cfg_overrides.get(key) or ckpt_cfg.get(key)
        return str(v) if isinstance(v, str) and v.strip() else fallback

    meta_path = _pick(args.meta_path, "meta_path", DEFAULT_META_PATH)
    index_path = _pick(args.index_path, "index_path", DEFAULT_INDEX_PATH)
    # For match lookup we want visibility over ALL processed matches, even
    # ones the model's training filter excluded (holdout runs). Same
    # rationale as simulate_season.py: on-disk shards are not affected by
    # the training filter, so loading from the full index is safe and
    # dataset positions remain internally consistent.
    effective_index_path = args.full_index_path if args.full_index_path else index_path
    out_dir = Path(args.out_dir) if args.out_dir else DEFAULT_OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    cont_feature_order = resolve_cont_feature_order(ckpt_cfg, model.config.num_cont_features)
    use_team_season = bool(getattr(model.config, "use_team_season_context", False))
    need_lineup = bool(getattr(model.config, "use_active_lineup_context", False)) or "player" in (getattr(model.config, "discrete_output_heads", None) or [])
    discrete_in = list(getattr(model.config, "discrete_input_heads", None) or [])
    include_optional = any(x in {"under_pressure", "possession_change"} for x in cont_feature_order) or need_lineup

    print(f"Loading dataset (index={effective_index_path})")
    if args.full_index_path and args.full_index_path != index_path:
        print(f"  training-time index_path was {index_path!r}, "
              f"overriding with --full_index_path for match visibility.")
    dataset = StatsBombMatchDataset(
        data_path=None,
        meta_path=meta_path,
        index_path=effective_index_path,
        map_location="cpu",
        include_optional_features=include_optional,
    )
    print(f"[diag] dataset has {len(dataset.match_metadata)} matches in index")

    split_seed = ckpt_cfg.get("split_seed") or cfg_overrides.get("split_seed") or 42
    val_ratio = float(ckpt_cfg.get("val_ratio", cfg_overrides.get("val_ratio", 0.1)))
    train_idx, val_idx = _train_val_indices(len(dataset), val_ratio, int(split_seed))

    # --match_ids / --match_ids_file (either takes precedence over --split)
    explicit_ids: Optional[List[str]] = None
    if args.match_ids:
        explicit_ids = [s.strip() for s in args.match_ids.split(",") if s.strip()]
    elif args.match_ids_file:
        with open(args.match_ids_file, "r", encoding="utf-8") as _fh:
            explicit_ids = [line.strip() for line in _fh if line.strip()]

    if explicit_ids is not None:
        mid_to_idx = {
            str(m.get("match_id", "")).strip(): i
            for i, m in enumerate(getattr(dataset, "match_metadata", None) or [])
            if isinstance(m, dict)
        }
        target = []
        missing = []
        for mid in explicit_ids:
            i = mid_to_idx.get(mid)
            if i is None:
                missing.append(mid)
            else:
                target.append(i)
        if missing:
            print(f"[warn] --match_ids: {len(missing)} match_id(s) not in dataset index "
                  f"and were skipped: {missing[:5]}{'…' if len(missing) > 5 else ''}")
        if not target:
            raise ValueError(
                "No match_ids from --match_ids / --match_ids_file resolved to dataset "
                "positions. Check that the ids exist in the meta+index this checkpoint "
                "was trained with."
            )
        print(f"[match_ids] resolved {len(target)} of {len(explicit_ids)} requested ids "
              f"to dataset positions.")
    elif args.split == "train":
        target = train_idx
    elif args.split == "val":
        target = val_idx
    else:
        target = list(range(len(dataset)))
    if args.max_games is not None:
        target = target[:args.max_games]

    # ── Holdout-model support: patch team_season_embed rows the model
    # never saw during training. Gated on --synthetic_patch; only holdout
    # runs need this. Derive the set of seasons to patch from the resolved
    # target matches when --patch_seasons isn't explicit — that way the
    # holdout evaluation always patches exactly the seasons it's about to
    # evaluate on, without the operator having to remember to name them.
    if args.synthetic_patch and use_team_season:
        # Lazy import: simulate_season imports from this module at load
        # time (LOC_X_MAX, etc.), so pulling it in at module scope is a
        # circular import. It's safe by the time main() runs.
        from simulate_season import (
            patch_untrained_team_season_embeddings,
            _default_team_season_mapping_path,
        )
        if args.patch_seasons:
            seasons_to_patch = [s.strip() for s in args.patch_seasons.split(",") if s.strip()]
        else:
            seen: List[str] = []
            for i in target:
                s = str((dataset.match_metadata[i] or {}).get("season", "")).strip()
                if s and s not in seen:
                    seen.append(s)
            seasons_to_patch = seen
        if not seasons_to_patch:
            print("[patch_ts] --synthetic_patch set but no seasons could be derived "
                  "from the target matches; skipping patch.")
        else:
            ts_map_path = (Path(args.team_season_mapping_path)
                           if args.team_season_mapping_path
                           else _default_team_season_mapping_path(meta_path))
            if not ts_map_path.exists():
                print(f"[patch_ts] mapping pkl not found at {ts_map_path} — "
                      "held-out teams will use zero (UNK) team_season embeddings.")
            else:
                print(f"[patch_ts] patching {len(seasons_to_patch)} season(s): "
                      f"{seasons_to_patch}")
                for season in seasons_to_patch:
                    patch_untrained_team_season_embeddings(
                        model, ts_map_path, season,
                        index_path=effective_index_path,
                        meta=dataset.meta,
                    )
    elif args.synthetic_patch and not use_team_season:
        print("[patch_ts] --synthetic_patch requested but model has "
              "use_team_season_context=False; nothing to patch.")

    id_to_token = list(dataset.meta.get("events", {}).get("id_to_token", []))

    def token_ids_by_base(base: str) -> List[int]:
        return [i for i, t in enumerate(id_to_token) if parse_fused_event_token(str(t))[0].lower() == base]

    half_end_ids = token_ids_by_base("half_end")
    half_start_ids = token_ids_by_base("half_start")

    if not half_end_ids:
        raise ValueError("No half_end tokens found in vocabulary")
    if not half_start_ids:
        raise ValueError("No half_start tokens found in vocabulary")

    print(f"half_end token ids: {half_end_ids}  half_start token ids: {half_start_ids}")
    print(f"Preparing {len(target)} matches, {args.rollouts_per_game} rollouts each")

    prepared: List[PreparedMatch] = []
    tasks_by_seed: Dict[int, List[Tuple[int, int]]] = {}
    prog = ProgressLogger(total=len(target), label="prepare")
    for i, midx in enumerate(target, 1):
        pm = prepare_match(dataset, int(midx), args.context_events, cont_feature_order, use_team_season, need_lineup, model.config.block_size)
        if pm is not None:
            pidx = len(prepared)
            prepared.append(pm)
            sl = min(pm.seed_len, model.config.block_size)
            tasks_by_seed.setdefault(sl, [])
            for sim in range(args.rollouts_per_game):
                tasks_by_seed[sl].append((pidx, sim + 1))
        prog.update(i)

    print(f"Prepared {len(prepared)} matches")

    use_amp = device.type == "cuda"
    autocast_ctx = torch.autocast(device_type=device.type, dtype=torch.bfloat16) if use_amp else nullcontext()

    sim_rows: List[Dict[str, Any]] = []
    stop_counts: Dict[str, int] = {}
    total_events = 0
    completed_by_match: Dict[int, int] = {}
    completed_matches = 0
    rollout_prog = ProgressLogger(total=len(prepared), label="games")

    # ── Reference (real) + generated delta_t accumulators ─────────────────
    delta_t_bin_edges = torch.tensor(DELTA_T_HIST_BINS, dtype=torch.float32)
    reference_delta_hist = torch.zeros(len(DELTA_T_HIST_BINS) - 1, dtype=torch.long)
    generated_delta_hist = torch.zeros(len(DELTA_T_HIST_BINS) - 1, dtype=torch.long)
    reference_delta_by_event_base: Dict[str, List[float]] = {}
    generated_delta_by_event_base: Dict[str, List[float]] = {}

    # Walk every prepared match's post-seed reference window to seed the
    # reference histogram + per-event delta distribution. This happens once
    # (not per rollout) so reference counts can be optionally scaled by
    # rollouts_per_game in the output CSVs.
    for pm in prepared:
        if pm.reference_delta_t.numel() > 0:
            reference_delta_hist += histogram_counts(pm.reference_delta_t, delta_t_bin_edges)
        ref_tokens = pm.reference_tokens.tolist()
        ref_deltas = pm.reference_delta_t.tolist()
        for tok_id, dt_val in zip(ref_tokens, ref_deltas):
            if 0 <= tok_id < len(id_to_token):
                base, _ = parse_fused_event_token(id_to_token[tok_id])
                reference_delta_by_event_base.setdefault(base.lower(), []).append(float(dt_val))

    def mark_done(slot: SlotState) -> None:
        nonlocal completed_matches
        midx = slot.prepared_match.match_idx
        completed_by_match[midx] = completed_by_match.get(midx, 0) + 1
        if completed_by_match[midx] == args.rollouts_per_game:
            completed_matches += 1
            rollout_prog.update(completed_matches)

    midfield = torch.tensor([LOC_X_MAX / 2.0, LOC_Y_MAX / 2.0], dtype=torch.float32)
    rollout_start = time.time()

    # Pre-build the boundary injection sequence for each half:
    # [half_end_id, half_end_id, half_start_id, half_start_id]
    # Each entry is (token_id, event_base) for state update routing.
    boundary_sequence: List[Tuple[int, str]] = [
        (half_end_ids[0], "half_end"),
        (half_end_ids[0], "half_end"),
        (half_start_ids[0], "half_start"),
        (half_start_ids[0], "half_start"),
    ]

    for seed_len, group in sorted(tasks_by_seed.items()):
        for chunk_start in range(0, len(group), args.active_batch_size):
            chunk = group[chunk_start: chunk_start + args.active_batch_size]
            B = len(chunk)

            def _sbuf(attr):
                return init_buffer(
                    torch.stack([getattr(prepared[pi], attr)[-seed_len:] for pi, _ in chunk]).to(device),
                    model.config.block_size,
                )

            tok_buf    = _sbuf("seed_tokens")
            team_buf   = _sbuf("seed_team_ids")
            tseason_buf= _sbuf("seed_team_season_ids")
            ha_buf     = _sbuf("seed_home_away_ids")
            player_buf = _sbuf("seed_player_ids")
            pos_buf    = _sbuf("seed_position_ids")
            loc_buf    = _sbuf("seed_loc_xy")
            abstime_buf= _sbuf("seed_abs_time")
            dt_buf     = _sbuf("seed_delta_t")
            hg_buf     = _sbuf("seed_home_goals")
            ag_buf     = _sbuf("seed_away_goals")
            lt_buf     = _sbuf("seed_lead_trail")
            up_buf     = _sbuf("seed_under_pressure")
            pc_buf     = _sbuf("seed_possession_change")
            lhpi_buf   = _sbuf("seed_lineup_home_player_ids")
            lapi_buf   = _sbuf("seed_lineup_away_player_ids")
            lhm_buf    = _sbuf("seed_lineup_home_mask")
            lam_buf    = _sbuf("seed_lineup_away_mask")
            atid_buf   = torch.stack([prepared[pi].active_team_ids for pi, _ in chunk]).to(device)

            slots: List[SlotState] = []
            for pi, sim_id in chunk:
                pm = prepared[pi]
                s = pm.initial_state
                slots.append(SlotState(
                    prepared_match=pm,
                    simulation_id=sim_id,
                    state=SimulationState(
                        abs_time_current=s.abs_time_current,
                        current_half=s.current_half,
                        half_end_count=s.half_end_count,
                        home_goals=s.home_goals,
                        away_goals=s.away_goals,
                        last_event_base=s.last_event_base,
                        last_event_outcome=s.last_event_outcome,
                        last_team=s.last_team,
                        last_player=s.last_player,
                        last_position=s.last_position,
                        last_home_away=s.last_home_away,
                        last_loc_xy=s.last_loc_xy.clone(),
                        last_under_pressure=s.last_under_pressure,
                        last_possession_change=s.last_possession_change,
                        admin_counts=dict(s.admin_counts),
                    ),
                    current_lineup_home_player_ids=pm.current_lineup_home_player_ids.clone(),
                    current_lineup_away_player_ids=pm.current_lineup_away_player_ids.clone(),
                    current_lineup_home_mask=pm.current_lineup_home_mask.clone(),
                    current_lineup_away_mask=pm.current_lineup_away_mask.clone(),
                    half1_injury_time=random.uniform(1.0, 6.0),
                    half2_injury_time=random.uniform(1.0, 6.0),
                ))

            alive = torch.ones(B, dtype=torch.bool, device=device)
            cur_len = seed_len

            while bool(alive.any()):
                aidx = torch.nonzero(alive, as_tuple=False).view(-1)
                active_slots = [slots[int(i)] for i in aidx]

                # ── Check heuristic before calling model ──────────────────────
                # For any slot where the heuristic fires, inject the full
                # boundary sequence directly without a model step.
                heuristic_fired_rows: List[int] = []
                for li, slot in enumerate(active_slots):
                    if slot.state.half_end_count not in {0, 2}:
                        continue
                    injury = slot.half1_injury_time if slot.state.current_half == 1 else slot.half2_injury_time
                    elapsed = slot.state.abs_time_current
                    half_elapsed = elapsed - (45.0 if slot.state.current_half == 2 else 0.0)
                    hard_floor = 45.0
                    hard_cap = half_elapsed > (hard_floor + injury + 2.0)
                    p_end = torch.sigmoid(torch.tensor(3.0 * (half_elapsed - hard_floor - injury))).item()
                    fires = hard_cap or (half_elapsed >= 43.0 and random.random() < p_end)
                    if not fires:
                        continue

                    # Inject boundary sequence for this slot
                    heuristic_fired_rows.append(li)
                    row_idx = int(aidx[li].item())
                    for tok_id, base in boundary_sequence:
                        # Use last known team/player/etc for the boundary tokens
                        slot.state = update_state(
                            slot.state, base, None, 0.0,
                            slot.state.last_team, None,
                            slot.state.last_player, slot.state.last_position,
                            slot.state.last_home_away,
                            slot.state.last_loc_xy.clone(),
                            slot.state.last_under_pressure,
                            slot.state.last_possession_change,
                        )
                        slot.generated_events += 1
                        total_events += 1

                        # Append to all sequence buffers with zero delta_t
                        tok_t   = torch.tensor([tok_id], device=device, dtype=torch.long)
                        zero_f  = torch.zeros(1, device=device, dtype=torch.float32)
                        zero_l  = torch.zeros(1, device=device, dtype=torch.long)
                        loc_t   = slot.state.last_loc_xy.unsqueeze(0).to(device)
                        lhpi_t  = slot.current_lineup_home_player_ids.unsqueeze(0).to(device)
                        lapi_t  = slot.current_lineup_away_player_ids.unsqueeze(0).to(device)
                        lhm_t   = slot.current_lineup_home_mask.unsqueeze(0).to(device)
                        lam_t   = slot.current_lineup_away_mask.unsqueeze(0).to(device)
                        row_t   = torch.tensor([row_idx], device=device, dtype=torch.long)

                        append_feature(tok_buf,    row_t, tok_t, cur_len, model.config.block_size)
                        append_feature(team_buf,   row_t, torch.tensor([slot.state.last_team], device=device, dtype=torch.long), cur_len, model.config.block_size)
                        append_feature(tseason_buf,row_t, zero_l, cur_len, model.config.block_size)
                        append_feature(ha_buf,     row_t, torch.tensor([slot.state.last_home_away], device=device, dtype=torch.long), cur_len, model.config.block_size)
                        append_feature(player_buf, row_t, torch.tensor([slot.state.last_player], device=device, dtype=torch.long), cur_len, model.config.block_size)
                        append_feature(pos_buf,    row_t, torch.tensor([slot.state.last_position], device=device, dtype=torch.long), cur_len, model.config.block_size)
                        append_feature(loc_buf,    row_t, loc_t, cur_len, model.config.block_size)
                        append_feature(abstime_buf,row_t, torch.tensor([slot.state.abs_time_current], device=device, dtype=torch.float32), cur_len, model.config.block_size)
                        append_feature(dt_buf,     row_t, zero_f, cur_len, model.config.block_size)
                        append_feature(hg_buf,     row_t, torch.tensor([slot.state.home_goals], device=device, dtype=torch.long), cur_len, model.config.block_size)
                        append_feature(ag_buf,     row_t, torch.tensor([slot.state.away_goals], device=device, dtype=torch.long), cur_len, model.config.block_size)
                        append_feature(lt_buf,     row_t, zero_f, cur_len, model.config.block_size)
                        append_feature(up_buf,     row_t, zero_f, cur_len, model.config.block_size)
                        append_feature(pc_buf,     row_t, zero_f, cur_len, model.config.block_size)
                        append_feature(lhpi_buf,   row_t, lhpi_t, cur_len, model.config.block_size)
                        append_feature(lapi_buf,   row_t, lapi_t, cur_len, model.config.block_size)
                        append_feature(lhm_buf,    row_t, lhm_t, cur_len, model.config.block_size)
                        append_feature(lam_buf,    row_t, lam_t, cur_len, model.config.block_size)
                        cur_len = min(cur_len + 1, model.config.block_size)

                    # Check stop after injecting second half_end pair
                    if slot.state.half_end_count >= 4:
                        stop = "final_whistle"
                        slot.stopped_reason = stop
                        stop_counts[stop] = stop_counts.get(stop, 0) + 1
                        pm = slot.prepared_match
                        sim_rows.append({
                            "match_idx": pm.match_idx,
                            "match_id": pm.match_id,
                            "simulation_id": slot.simulation_id,
                            "home_team": pm.home_team_name,
                            "away_team": pm.away_team_name,
                            "home_score_actual": pm.home_score_actual,
                            "away_score_actual": pm.away_score_actual,
                            "minutes_actual": round(pm.minutes_actual, 3),
                            "num_actual_events": pm.num_actual_events,
                            "final_home_goals": slot.state.home_goals,
                            "final_away_goals": slot.state.away_goals,
                            "num_generated_events": slot.generated_events,
                            "final_abs_time": round(slot.state.abs_time_current, 3),
                            "half_end_count": slot.state.half_end_count,
                            "stopped_reason": stop,
                            "goal_events_total": sum(slot.goal_event_counts.values()),
                            "shot_goal_events": slot.goal_event_counts.get("shot__goal", 0),
                            "shot_penalty_goal_events": slot.goal_event_counts.get("shot_penalty__goal", 0),
                        })
                        print(
                            f"[done] {pm.match_id} sim={slot.simulation_id} "
                            f"{pm.home_team_name} {slot.state.home_goals}-{slot.state.away_goals} {pm.away_team_name} "
                            f"abs_time={slot.state.abs_time_current:.1f}m half_ends={slot.state.half_end_count} "
                            f"events={slot.generated_events} stop={stop}"
                        )
                        mark_done(slot)
                        alive[row_idx] = False

                # Re-check alive after heuristic injections
                if not bool(alive.any()):
                    break
                aidx = torch.nonzero(alive, as_tuple=False).view(-1)
                active_slots = [slots[int(i)] for i in aidx]

                # ── Model step ────────────────────────────────────────────────
                it       = tok_buf.index_select(0, aidx)[:, :cur_len]
                i_team   = team_buf.index_select(0, aidx)[:, :cur_len] if "team" in discrete_in else None
                i_tseason= tseason_buf.index_select(0, aidx)[:, :cur_len] if use_team_season else None
                i_ha     = ha_buf.index_select(0, aidx)[:, :cur_len] if ("team" in discrete_in or need_lineup) else None
                i_player = player_buf.index_select(0, aidx)[:, :cur_len] if "player" in discrete_in else None
                i_loc    = loc_buf.index_select(0, aidx)[:, :cur_len]
                i_abs    = abstime_buf.index_select(0, aidx)[:, :cur_len]
                i_dt     = dt_buf.index_select(0, aidx)[:, :cur_len]
                i_hg     = hg_buf.index_select(0, aidx)[:, :cur_len].float()
                i_ag     = ag_buf.index_select(0, aidx)[:, :cur_len].float()
                i_lt     = lt_buf.index_select(0, aidx)[:, :cur_len].float()
                i_up     = up_buf.index_select(0, aidx)[:, :cur_len].float()
                i_pc     = pc_buf.index_select(0, aidx)[:, :cur_len].float()
                i_lhpi   = lhpi_buf.index_select(0, aidx)[:, :cur_len] if need_lineup else None
                i_lapi   = lapi_buf.index_select(0, aidx)[:, :cur_len] if need_lineup else None
                i_lhm    = lhm_buf.index_select(0, aidx)[:, :cur_len] if need_lineup else None
                i_lam    = lam_buf.index_select(0, aidx)[:, :cur_len] if need_lineup else None
                i_atid   = atid_buf.index_select(0, aidx)

                cf = build_cont_features(
                    cont_feature_order, i_loc, i_abs, i_dt, i_hg, i_ag, i_lt, i_up, i_pc,
                    model.config.num_cont_features,
                )

                with torch.no_grad(), autocast_ctx:
                    hidden, logits = build_last_hidden_and_event_logits(
                        model, it, cf, i_abs, i_team, i_tseason, i_ha, i_player,
                        i_lhpi, i_lapi, i_lhm, i_lam,
                    )
                    # Mask half_end and half_start — heuristic owns them
                    masked_logits = apply_structural_masks(logits, half_end_ids, half_start_ids)
                    sampled = sample_logits(masked_logits, args.temperature, args.top_k)
                    aux = get_aux_predictions(model, hidden, sampled, i_atid)

                team_local = sample_logits(aux["team_logits"], args.temperature, args.top_k) if aux["team_logits"] is not None else None

                final_ids: List[int] = []
                n_team: List[int] = []; n_ha: List[int] = []; n_player: List[int] = []
                n_pos: List[int] = []; n_dt: List[float] = []; n_loc: List[torch.Tensor] = []
                n_up: List[float] = []; n_pc: List[float] = []
                n_hg: List[int] = []; n_ag: List[int] = []; n_lt: List[float] = []
                n_ts: List[int] = []
                n_lhpi: List[torch.Tensor] = []; n_lapi: List[torch.Tensor] = []
                n_lhm: List[torch.Tensor] = []; n_lam: List[torch.Tensor] = []
                stop_local: List[int] = []

                for li, slot in enumerate(active_slots):
                    eid = int(sampled[li].item())
                    event_name = id_to_token[eid] if 0 <= eid < len(id_to_token) else "<UNK>"
                    base_raw, out_raw = parse_fused_event_token(event_name)
                    base = base_raw.lower()
                    out = out_raw.lower() if out_raw else None

                    pm = slot.prepared_match
                    if is_kickoff_event(base, out):
                        if slot.state.last_home_away == 1 and pm.away_team_vocab_id > 0:
                            next_team = pm.away_team_vocab_id
                        elif slot.state.last_home_away == 2 and pm.home_team_vocab_id > 0:
                            next_team = pm.home_team_vocab_id
                        else:
                            next_team = slot.state.last_team
                    elif team_local is not None:
                        next_team = int(i_atid[li, int(team_local[li].item())].item())
                    else:
                        next_team = slot.state.last_team

                    if next_team == pm.home_team_vocab_id:
                        next_ha = 1; is_home: Optional[bool] = True
                    elif next_team == pm.away_team_vocab_id:
                        next_ha = 2; is_home = False
                    else:
                        next_ha = slot.state.last_home_away
                        is_home = True if next_ha == 1 else False if next_ha == 2 else None

                    if aux["player_logits"] is not None:
                        next_player = sample_masked(
                            aux["player_logits"][li], choose_players(slot, next_team, base),
                            args.temperature, args.top_k, slot.state.last_player,
                        )
                    else:
                        next_player = slot.state.last_player

                    next_dt = float(aux["delta_t"][li].item()) if aux["delta_t"] is not None else 0.0
                    if args.rescale_long_deltas and next_dt > args.rescale_threshold:
                        next_dt = next_dt * args.rescale_ratio
                    # Collect the (post-rescale) generated delta for the
                    # delta_t histogram and per-event delta comparison.
                    # Heuristic-injected half-boundary tokens have dt=0 and are
                    # handled outside this loop, so they don't pollute the
                    # generated distribution.
                    generated_delta_by_event_base.setdefault(base, []).append(next_dt)

                    if is_kickoff_event(base, out):
                        next_loc = midfield.clone()
                    elif aux["loc_xy"] is not None:
                        next_loc = aux["loc_xy"][li].detach().cpu().clone()
                    else:
                        next_loc = slot.state.last_loc_xy.clone()

                    next_up = 0.0 if is_kickoff_event(base, out) else (
                        1.0 if aux["under_pressure_prob"] is not None and float(aux["under_pressure_prob"][li]) >= 0.5 else 0.0)
                    next_pc = 1.0 if is_kickoff_event(base, out) else (
                        1.0 if aux["possession_change_prob"] is not None and float(aux["possession_change_prob"][li]) >= 0.5 else 0.0)

                    slot.state = update_state(
                        slot.state, base, out, next_dt, next_team, is_home,
                        next_player, slot.state.last_position, next_ha,
                        next_loc, next_up, next_pc,
                    )
                    slot.generated_events += 1

                    if is_kickoff_event(base, out):
                        slot.last_kickoff_time = slot.state.abs_time_current
                    if is_goal_event(base, out):
                        slot.goal_event_counts[event_name] = slot.goal_event_counts.get(event_name, 0) + 1

                    lt_val = 0.0
                    if next_ha == 1:
                        lt_val = float(torch.sign(torch.tensor(slot.state.home_goals - slot.state.away_goals, dtype=torch.float32)))
                    elif next_ha == 2:
                        lt_val = float(torch.sign(torch.tensor(slot.state.away_goals - slot.state.home_goals, dtype=torch.float32)))

                    final_ids.append(eid)
                    n_team.append(next_team); n_ha.append(next_ha)
                    n_player.append(next_player); n_pos.append(slot.state.last_position)
                    n_dt.append(next_dt); n_loc.append(next_loc)
                    n_up.append(next_up); n_pc.append(next_pc)
                    n_hg.append(slot.state.home_goals); n_ag.append(slot.state.away_goals)
                    n_lt.append(lt_val)
                    n_ts.append(pm.team_season_lookup.get(next_team, 0) if use_team_season else 0)
                    n_lhpi.append(slot.current_lineup_home_player_ids.clone())
                    n_lapi.append(slot.current_lineup_away_player_ids.clone())
                    n_lhm.append(slot.current_lineup_home_mask.clone())
                    n_lam.append(slot.current_lineup_away_mask.clone())

                    if slot.generated_events >= args.max_events:
                        stop = "max_events"
                        slot.stopped_reason = stop
                        stop_local.append(li)
                        stop_counts[stop] = stop_counts.get(stop, 0) + 1
                        sim_rows.append({
                            "match_idx": pm.match_idx, "match_id": pm.match_id,
                            "simulation_id": slot.simulation_id,
                            "home_team": pm.home_team_name, "away_team": pm.away_team_name,
                            "home_score_actual": pm.home_score_actual,
                            "away_score_actual": pm.away_score_actual,
                            "minutes_actual": round(pm.minutes_actual, 3),
                            "num_actual_events": pm.num_actual_events,
                            "final_home_goals": slot.state.home_goals,
                            "final_away_goals": slot.state.away_goals,
                            "num_generated_events": slot.generated_events,
                            "final_abs_time": round(slot.state.abs_time_current, 3),
                            "half_end_count": slot.state.half_end_count,
                            "stopped_reason": stop,
                            "goal_events_total": sum(slot.goal_event_counts.values()),
                            "shot_goal_events": slot.goal_event_counts.get("shot__goal", 0),
                            "shot_penalty_goal_events": slot.goal_event_counts.get("shot_penalty__goal", 0),
                        })
                        mark_done(slot)

                total_events += len(final_ids)

                ft = torch.tensor(final_ids, device=device, dtype=torch.long)
                append_feature(tok_buf,    aidx, ft, cur_len, model.config.block_size)
                append_feature(team_buf,   aidx, torch.tensor(n_team,   device=device, dtype=torch.long),  cur_len, model.config.block_size)
                append_feature(tseason_buf,aidx, torch.tensor(n_ts,     device=device, dtype=torch.long),  cur_len, model.config.block_size)
                append_feature(ha_buf,     aidx, torch.tensor(n_ha,     device=device, dtype=torch.long),  cur_len, model.config.block_size)
                append_feature(player_buf, aidx, torch.tensor(n_player, device=device, dtype=torch.long),  cur_len, model.config.block_size)
                append_feature(pos_buf,    aidx, torch.tensor(n_pos,    device=device, dtype=torch.long),  cur_len, model.config.block_size)
                append_feature(loc_buf,    aidx, torch.stack([v.to(device) for v in n_loc]), cur_len, model.config.block_size)
                append_feature(abstime_buf,aidx, torch.tensor([s.state.abs_time_current for s in active_slots], device=device, dtype=torch.float32), cur_len, model.config.block_size)
                append_feature(dt_buf,     aidx, torch.tensor(n_dt, device=device, dtype=torch.float32),  cur_len, model.config.block_size)
                append_feature(hg_buf,     aidx, torch.tensor(n_hg, device=device, dtype=torch.long),     cur_len, model.config.block_size)
                append_feature(ag_buf,     aidx, torch.tensor(n_ag, device=device, dtype=torch.long),     cur_len, model.config.block_size)
                append_feature(lt_buf,     aidx, torch.tensor(n_lt, device=device, dtype=torch.float32),  cur_len, model.config.block_size)
                append_feature(up_buf,     aidx, torch.tensor(n_up, device=device, dtype=torch.float32),  cur_len, model.config.block_size)
                append_feature(pc_buf,     aidx, torch.tensor(n_pc, device=device, dtype=torch.float32),  cur_len, model.config.block_size)
                append_feature(lhpi_buf,   aidx, torch.stack([v.to(device) for v in n_lhpi]), cur_len, model.config.block_size)
                append_feature(lapi_buf,   aidx, torch.stack([v.to(device) for v in n_lapi]), cur_len, model.config.block_size)
                append_feature(lhm_buf,    aidx, torch.stack([v.to(device) for v in n_lhm]),  cur_len, model.config.block_size)
                append_feature(lam_buf,    aidx, torch.stack([v.to(device) for v in n_lam]),  cur_len, model.config.block_size)

                cur_len = min(cur_len + 1, model.config.block_size)
                if stop_local:
                    stopped_global = aidx[torch.tensor(stop_local, device=device, dtype=torch.long)]
                    alive[stopped_global] = False

            for slot in slots:
                if slot.stopped_reason is None:
                    slot.stopped_reason = "incomplete"
                    pm = slot.prepared_match
                    stop_counts["incomplete"] = stop_counts.get("incomplete", 0) + 1
                    sim_rows.append({
                        "match_idx": pm.match_idx, "match_id": pm.match_id,
                        "simulation_id": slot.simulation_id,
                        "home_team": pm.home_team_name, "away_team": pm.away_team_name,
                        "home_score_actual": pm.home_score_actual,
                        "away_score_actual": pm.away_score_actual,
                        "minutes_actual": round(pm.minutes_actual, 3),
                        "num_actual_events": pm.num_actual_events,
                        "final_home_goals": slot.state.home_goals,
                        "final_away_goals": slot.state.away_goals,
                        "num_generated_events": slot.generated_events,
                        "final_abs_time": round(slot.state.abs_time_current, 3),
                        "half_end_count": slot.state.half_end_count,
                        "stopped_reason": "incomplete",
                        "goal_events_total": sum(slot.goal_event_counts.values()),
                        "shot_goal_events": slot.goal_event_counts.get("shot__goal", 0),
                        "shot_penalty_goal_events": slot.goal_event_counts.get("shot_penalty__goal", 0),
                    })
                    mark_done(slot)

    rollout_seconds = time.time() - rollout_start
    rollout_prog.finish()

    sim_path = out_dir / "simulation_summaries.csv"
    fields = [
        "match_idx", "match_id", "simulation_id", "home_team", "away_team",
        "home_score_actual", "away_score_actual", "minutes_actual", "num_actual_events",
        "final_home_goals", "final_away_goals", "num_generated_events",
        "final_abs_time", "half_end_count", "stopped_reason",
        "goal_events_total", "shot_goal_events", "shot_penalty_goal_events",
    ]
    write_csv(sim_path, sim_rows, fields)

    # ── delta_t histogram (reference vs simulated) ─────────────────────────
    # Build the generated histogram from the per-event-base accumulator so
    # heuristic-injected boundary events (which we never appended) are excluded.
    flat_generated = [v for vs in generated_delta_by_event_base.values() for v in vs]
    if flat_generated:
        generated_delta_hist += histogram_counts(
            torch.tensor(flat_generated, dtype=torch.float32), delta_t_bin_edges
        )
    delta_hist_rows = []
    scale_by = max(int(args.rollouts_per_game), 1)
    for bin_idx in range(len(DELTA_T_HIST_BINS) - 1):
        ref_count = int(reference_delta_hist[bin_idx].item())
        delta_hist_rows.append({
            "bin_left": DELTA_T_HIST_BINS[bin_idx],
            "bin_right": DELTA_T_HIST_BINS[bin_idx + 1],
            "reference_count": ref_count,
            "reference_count_scaled": ref_count * scale_by,
            "generated_count": int(generated_delta_hist[bin_idx].item()),
        })
    delta_t_hist_path = out_dir / "delta_t_histogram.csv"
    write_csv(
        delta_t_hist_path,
        delta_hist_rows,
        ["bin_left", "bin_right", "reference_count", "reference_count_scaled", "generated_count"],
    )

    # ── delta_t comparison by event base ───────────────────────────────────
    delta_by_event_base_rows = build_delta_profile_rows(
        reference_delta_by_event_base,
        generated_delta_by_event_base,
        rollouts_per_game=args.rollouts_per_game,
        name_field="event_base",
    )
    delta_by_event_base_path = out_dir / "delta_t_by_event_base.csv"
    write_csv(
        delta_by_event_base_path,
        delta_by_event_base_rows,
        [
            "event_base", "reference_count", "reference_count_scaled", "generated_count",
            "delta_count_vs_scaled_reference",
            "reference_mean_delta_t", "reference_median_delta_t", "reference_p90_delta_t",
            "reference_frac_le_1e3", "reference_frac_le_1e2",
            "generated_mean_delta_t", "generated_median_delta_t", "generated_p90_delta_t",
            "generated_frac_le_1e3", "generated_frac_le_1e2",
        ],
    )

    summary = {
        "checkpoint": str(ckpt_path),
        "num_matches": len(prepared),
        "rollouts_per_game": args.rollouts_per_game,
        "context_events": args.context_events,
        "max_events": args.max_events,
        "temperature": args.temperature,
        "rescale_long_deltas": bool(args.rescale_long_deltas),
        "rescale_threshold": float(args.rescale_threshold) if args.rescale_long_deltas else None,
        "rescale_ratio": float(args.rescale_ratio) if args.rescale_long_deltas else None,
        "total_generated_events": int(total_events),
        "rollout_seconds": round(rollout_seconds, 2),
        "events_per_second": round(total_events / max(rollout_seconds, 1e-9), 1),
        "stop_reason_counts": stop_counts,
        "simulation_summaries_csv": str(sim_path),
        "delta_t_histogram_csv": str(delta_t_hist_path),
        "delta_t_by_event_base_csv": str(delta_by_event_base_path),
    }
    with (out_dir / "summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nDone. {len(sim_rows)} simulations, {total_events} events in {rollout_seconds:.1f}s")
    print(f"Stop reasons: {stop_counts}")
    print(f"Output: {out_dir}")
    print(f"  simulation_summaries: {sim_path}")
    print(f"  delta_t_histogram:    {delta_t_hist_path}")
    print(f"  delta_t_by_event_base:{delta_by_event_base_path}")


if __name__ == "__main__":
    main()