"""Paired baseline vs. counterfactual simulations for substitution experiments.

For each experiment entry in the input JSON config, this script runs
``rollouts`` matched pairs of simulations from a shared seed:

    baseline branch      — uses the real model's sampling without any
                           intervention.
    counterfactual branch — at the specified ``event_index``, injects a
                           three-token substitution sequence:

        substitution__<unk>   (acting team = the substituting team)
        player_off__<unk>     (acting player = player_out)
        player_on__<unk>      (acting player = player_in)

    then swaps ``player_out`` for ``player_in`` in the active lineup
    buffers so future forward passes see the correct on-pitch state.

Player-override mechanism
-------------------------
After injection, the counterfactual branch also rewrites any sampled
``player_id == player_out`` to ``player_in`` as a safety net for the
handful of event types whose ``choose_players`` returns fall back to the
full match pool (player_off / player_on / substitution), where the
excluded player could still be re-sampled.

Two flavours of ``player_in`` are supported:

  * A real player vocab id (int) — the model can freely sample this
    player as an acting player on future events.
  * A position category string (e.g. ``"forward"``, ``"central_mid"``) —
    the script fetches the position's mean embedding via
    ``utils.replacement_embeddings.build_player_replacement_embeddings``,
    appends a new row to ``model.player_embed.weight``, and uses that
    row's index as the synthetic ``player_in`` id. The synthetic id
    lives in the lineup context (contributing to
    ``active_player_embed``) but cannot be sampled back through the
    player head because the model's player logits still cover only the
    original vocabulary. In practice this means the synthetic slot
    functions as a "silent" replacement — the position is filled but
    the model attributes subsequent events to other on-pitch players.

Per-rollout outputs land under ``--out_dir/<label>/`` with baseline and
counterfactual traces separated, plus an aggregated
``comparison_summary.json`` and a long-format ``windowed_stats.csv``.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import pickle
import random
import runpy
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import numpy as np

from simulate_sequence_dense import (
    prepare_match, update_state, append_feature,
    choose_players, SlotState, SimulationState,
    parse_fused_event_token, is_kickoff_event,
    apply_structural_masks, build_last_hidden_and_event_logits,
    get_aux_predictions, sample_logits, sample_masked,
    init_buffer, load_model, resolve_cont_feature_order,
    build_cont_features, _lookup, _strip_prefix,
    _lineup_ids_str, _lineup_names_str,
    LOC_X_MAX, LOC_Y_MAX,
)
from data.statsbomb_dataset import StatsBombMatchDataset
from utils.replacement_embeddings import (
    build_player_replacement_embeddings,
    get_replacement_embedding_for_player,
)


# ── Token IDs from the vocabulary — verified against
#    meta["events"]["id_to_token"] in the statsbomb_entity_active_spatial meta.
TOKEN_HALF_START   = 1
TOKEN_HALF_END     = 43
TOKEN_SUBSTITUTION = 44
TOKEN_PLAYER_OFF   = 66
TOKEN_PLAYER_ON    = 67


# CSV schema mirrors simulate_sequence_dense.py so downstream tooling can
# load either trace format the same way.
CSV_FIELDS = [
    "step", "source",
    "abs_time", "delta_t", "current_half", "half_end_count",
    "event_id", "event_name", "event_base", "event_outcome",
    "team_id", "team_name", "home_away",
    "player_id", "player_name",
    "position_id", "position_name",
    "loc_x", "loc_y",
    "under_pressure", "possession_change",
    "home_goals", "away_goals", "lead_trail",
    "lineup_home_player_ids", "lineup_away_player_ids",
    "lineup_home_player_names", "lineup_away_player_names",
]


# ── Embedding-table expansion ─────────────────────────────────────────────

def expand_player_embedding_table(
    model: torch.nn.Module,
    synthetic_embedding: torch.Tensor,
) -> int:
    """Append one row to ``model.player_embed.weight`` and return its new id.

    Also expands ``model.active_player_embed.weight`` when that module aliases
    the main ``player_embed`` — the two share weights by default (see
    :file:`model.py`), but a defensive check runs anyway.

    Raises ``RuntimeError`` if the model appears to be a ``torch.compile``
    wrapper (``_orig_mod`` attribute present); in that case the caller
    should re-load with ``compile=False``.
    """
    if hasattr(model, "_orig_mod"):
        raise RuntimeError(
            "Model is a torch.compile wrapper (has _orig_mod). Reload with "
            "compile=False before expanding the embedding table — parameter "
            "replacement on the wrapper is not safely reflected in the "
            "inner module."
        )
    if not hasattr(model, "player_embed") or model.player_embed is None:
        raise RuntimeError(
            "model.player_embed is missing or None; this checkpoint does not "
            "have a player embedding to extend."
        )
    w = model.player_embed.weight.data
    if synthetic_embedding.dim() != 1 or synthetic_embedding.numel() != w.shape[1]:
        raise ValueError(
            f"synthetic_embedding must be 1-D of length {w.shape[1]}; "
            f"got shape {tuple(synthetic_embedding.shape)}."
        )
    new_row = synthetic_embedding.to(dtype=w.dtype, device=w.device).unsqueeze(0)
    new_weight = torch.cat([w, new_row], dim=0)
    new_id = new_weight.shape[0] - 1

    model.player_embed = torch.nn.Embedding(
        num_embeddings=new_weight.shape[0],
        embedding_dim=new_weight.shape[1],
    ).to(w.device)
    with torch.no_grad():
        model.player_embed.weight.copy_(new_weight)
    model.player_embed.weight.requires_grad_(False)

    # Keep active_player_embed in lock-step if it aliased player_embed. If
    # it was an independent module, we still need it to include the row so
    # the lineup context lookups don't index out of range.
    if getattr(model, "active_player_embed", None) is not None:
        ape = model.active_player_embed
        if ape.weight.data.shape[0] < new_weight.shape[0]:
            model.active_player_embed = torch.nn.Embedding(
                num_embeddings=new_weight.shape[0],
                embedding_dim=new_weight.shape[1],
            ).to(w.device)
            with torch.no_grad():
                # If it aliased before, this row copy is identical anyway.
                model.active_player_embed.weight.copy_(new_weight)
            model.active_player_embed.weight.requires_grad_(False)

    # Bump the config's declared vocab size so downstream clamp() calls
    # in the forward path don't clip the synthetic id back to the old range.
    if hasattr(model, "config"):
        try:
            model.config.player_vocab_size = new_weight.shape[0]
        except AttributeError:
            pass

    return new_id


# ── Lineup lookup / swap (vocab-id space) ─────────────────────────────────
# After the shard retokenization, current_lineup_home_player_ids /
# current_lineup_away_player_ids store MODEL VOCAB ids directly — no more
# StatsBomb-id bridging needed. Trossard is vocab 1755 both in the lineup
# tensor and in the CF JSON; a direct comparison works.

def player_in_lineup(
    slot: SlotState,
    player_vocab_id: int,
    team_vocab_id: int,
    home_team_vocab_id: int,
) -> bool:
    """Whether ``player_vocab_id`` is currently masked-in in the given
    team's lineup. Direct vocab-id comparison; no ID translation."""
    is_home = team_vocab_id == home_team_vocab_id
    lineup = (slot.current_lineup_home_player_ids if is_home
              else slot.current_lineup_away_player_ids)
    mask = (slot.current_lineup_home_mask if is_home
            else slot.current_lineup_away_mask)
    active = mask.bool()
    return bool(((lineup == player_vocab_id) & active).any())


# ── Lineup swap ────────────────────────────────────────────────────────────

def swap_player_in_lineup(
    slot: SlotState,
    player_out_id: int,
    player_in_id: int,
    team_vocab_id: int,
    home_team_vocab_id: int,
) -> SlotState:
    """Replace ``player_out_id`` with ``player_in_id`` in the active
    lineup of the correct side — in place — and return ``slot``.

    All ids are model vocab ids (the shard stores vocab ids since the
    retokenization). ``player_in_id`` may also be a synthetic id
    returned by :func:`expand_player_embedding_table` — that id is just
    the new (post-expansion) vocab row index, so it works identically
    here.
    """
    is_home = team_vocab_id == home_team_vocab_id
    lineup = (slot.current_lineup_home_player_ids if is_home
              else slot.current_lineup_away_player_ids)
    mask = (slot.current_lineup_home_mask if is_home
            else slot.current_lineup_away_mask)
    active = mask.bool()
    side = "home" if is_home else "away"

    matches = ((lineup == player_out_id) & active).nonzero(as_tuple=False)
    if matches.numel() == 0:
        print(f"[warn] swap_player_in_lineup: player_out vocab_id={player_out_id} "
              f"not in {side} lineup: {lineup.tolist()}; leaving lineup unchanged.")
        return slot

    idx = int(matches[0].item())
    lineup[idx] = int(player_in_id)
    # mask value is left as-is (still occupied) intentionally.
    return slot


# ── Row emission + buffer append (parallels dense.py helpers) ─────────────

def _emit_row(
    step_counter: int,
    source: str,
    slot: SlotState,
    tok_id: int,
    event_name: str,
    base: str,
    outcome: Optional[str],
    delta_t_val: float,
    id_to_event: Sequence[str],
    id_to_team: Sequence[str],
    id_to_player: Sequence[str],
    id_to_position: Sequence[str],
) -> Dict[str, Any]:
    return {
        "step": step_counter, "source": source,
        "abs_time": round(slot.state.abs_time_current, 4),
        "delta_t": round(float(delta_t_val), 4),
        "current_half": slot.state.current_half,
        "half_end_count": slot.state.half_end_count,
        "event_id": tok_id,
        "event_name": event_name,
        "event_base": base,
        "event_outcome": (outcome or ""),
        "team_id": slot.state.last_team,
        "team_name": _strip_prefix(_lookup(id_to_team, slot.state.last_team)),
        "home_away": slot.state.last_home_away,
        "player_id": slot.state.last_player,
        "player_name": _strip_prefix(_lookup(id_to_player, slot.state.last_player)),
        "position_id": slot.state.last_position,
        "position_name": _strip_prefix(_lookup(id_to_position, slot.state.last_position)),
        "loc_x": round(float(slot.state.last_loc_xy[0].item()), 4),
        "loc_y": round(float(slot.state.last_loc_xy[1].item()), 4),
        "under_pressure": slot.state.last_under_pressure,
        "possession_change": slot.state.last_possession_change,
        "home_goals": slot.state.home_goals,
        "away_goals": slot.state.away_goals,
        "lead_trail": 0.0,
        "lineup_home_player_ids": _lineup_ids_str(slot.current_lineup_home_player_ids, slot.current_lineup_home_mask),
        "lineup_away_player_ids": _lineup_ids_str(slot.current_lineup_away_player_ids, slot.current_lineup_away_mask),
        "lineup_home_player_names": _lineup_names_str(slot.current_lineup_home_player_ids, slot.current_lineup_home_mask, id_to_player),
        "lineup_away_player_names": _lineup_names_str(slot.current_lineup_away_player_ids, slot.current_lineup_away_mask, id_to_player),
    }


def _push_state_into_buffers(
    slot: SlotState,
    buffers: Dict[str, torch.Tensor],
    cur_len: int,
    block_size: int,
    tok_id: int,
    delta_t_val: float,
    device: torch.device,
) -> int:
    tok_t  = torch.tensor([tok_id], device=device, dtype=torch.long)
    zero_f = torch.zeros(1, device=device, dtype=torch.float32)
    zero_l = torch.zeros(1, device=device, dtype=torch.long)
    row_t  = torch.tensor([0], device=device, dtype=torch.long)
    loc_t  = slot.state.last_loc_xy.unsqueeze(0).to(device)
    lhpi_t = slot.current_lineup_home_player_ids.unsqueeze(0).to(device)
    lapi_t = slot.current_lineup_away_player_ids.unsqueeze(0).to(device)
    lhm_t  = slot.current_lineup_home_mask.unsqueeze(0).to(device)
    lam_t  = slot.current_lineup_away_mask.unsqueeze(0).to(device)

    append_feature(buffers["tok"],     row_t, tok_t,                                                                 cur_len, block_size)
    append_feature(buffers["team"],    row_t, torch.tensor([slot.state.last_team],      device=device, dtype=torch.long), cur_len, block_size)
    append_feature(buffers["tseason"], row_t, zero_l,                                                                cur_len, block_size)
    append_feature(buffers["ha"],      row_t, torch.tensor([slot.state.last_home_away], device=device, dtype=torch.long), cur_len, block_size)
    append_feature(buffers["player"],  row_t, torch.tensor([slot.state.last_player],    device=device, dtype=torch.long), cur_len, block_size)
    append_feature(buffers["pos"],     row_t, torch.tensor([slot.state.last_position],  device=device, dtype=torch.long), cur_len, block_size)
    append_feature(buffers["loc"],     row_t, loc_t,                                                                 cur_len, block_size)
    append_feature(buffers["abstime"], row_t, torch.tensor([slot.state.abs_time_current], device=device, dtype=torch.float32), cur_len, block_size)
    append_feature(buffers["dt"],      row_t, torch.tensor([float(delta_t_val)],       device=device, dtype=torch.float32), cur_len, block_size)
    append_feature(buffers["hg"],      row_t, torch.tensor([slot.state.home_goals],    device=device, dtype=torch.long), cur_len, block_size)
    append_feature(buffers["ag"],      row_t, torch.tensor([slot.state.away_goals],    device=device, dtype=torch.long), cur_len, block_size)
    append_feature(buffers["lt"],      row_t, zero_f,                                                                cur_len, block_size)
    append_feature(buffers["up"],      row_t, zero_f,                                                                cur_len, block_size)
    append_feature(buffers["pc"],      row_t, zero_f,                                                                cur_len, block_size)
    append_feature(buffers["lhpi"],    row_t, lhpi_t,                                                                cur_len, block_size)
    append_feature(buffers["lapi"],    row_t, lapi_t,                                                                cur_len, block_size)
    append_feature(buffers["lhm"],     row_t, lhm_t,                                                                 cur_len, block_size)
    append_feature(buffers["lam"],     row_t, lam_t,                                                                 cur_len, block_size)
    return min(cur_len + 1, block_size)


# ── Substitution injection ────────────────────────────────────────────────

def inject_substitution_sequence(
    slot: SlotState,
    buffers: Dict[str, torch.Tensor],
    cur_len: int,
    block_size: int,
    player_out_id: int,
    player_in_id: int,
    team_vocab_id: int,
    home_team_vocab_id: int,
    device: torch.device,
    step_counter: int,
    id_to_event: Sequence[str],
    id_to_team: Sequence[str],
    id_to_player: Sequence[str],
    id_to_position: Sequence[str],
) -> Tuple[SlotState, int, int, List[Dict[str, Any]]]:
    """Inject substitution → player_off → player_on and swap the lineup.

    All three injected tokens carry ``delta_t = 0``, inherit ``last_loc_xy``,
    and set ``next_team = team_vocab_id`` so ``home_away`` resolves
    consistently. Returns ``(slot, cur_len, step_counter, trace_rows)``.
    """
    if team_vocab_id == home_team_vocab_id:
        next_ha, is_home = 1, True
    else:
        next_ha, is_home = 2, False

    injections = [
        (TOKEN_SUBSTITUTION, "substitution", None, slot.state.last_player),
        (TOKEN_PLAYER_OFF,   "player_off",   None, int(player_out_id)),
        (TOKEN_PLAYER_ON,    "player_on",    None, int(player_in_id)),
    ]
    trace: List[Dict[str, Any]] = []
    for tok_id, base, outcome, acting_player in injections:
        slot.state = update_state(
            slot.state, base, outcome, 0.0,
            team_vocab_id, is_home,
            int(acting_player), slot.state.last_position, next_ha,
            slot.state.last_loc_xy.clone(),
            slot.state.last_under_pressure,
            slot.state.last_possession_change,
        )
        slot.generated_events += 1

        event_name = _lookup(id_to_event, tok_id) or base
        trace.append(_emit_row(
            step_counter, "injected", slot, tok_id, event_name, base, outcome, 0.0,
            id_to_event, id_to_team, id_to_player, id_to_position,
        ))
        step_counter += 1

        cur_len = _push_state_into_buffers(slot, buffers, cur_len, block_size, tok_id, 0.0, device)

    # Now update the lineup so future forward passes see the new on-pitch state.
    # Lineup tensors store vocab ids directly (post-retokenization).
    swap_player_in_lineup(
        slot, player_out_id, player_in_id, team_vocab_id, home_team_vocab_id,
    )
    return slot, cur_len, step_counter, trace


# ── Branch generation ─────────────────────────────────────────────────────

def run_branch(
    model,
    slot: SlotState,
    buffers: Dict[str, torch.Tensor],
    cur_len: int,
    pm,
    num_events: int,
    player_override: Optional[Dict[int, int]],
    device: torch.device,
    args: argparse.Namespace,
    cont_feature_order: List[str],
    discrete_in: List[str],
    use_team_season: bool,
    need_lineup: bool,
    id_to_event: Sequence[str],
    id_to_team: Sequence[str],
    id_to_player: Sequence[str],
    id_to_position: Sequence[str],
    half_end_ids: List[int],
    half_start_ids: List[int],
    starting_step_counter: int,
) -> Tuple[List[Dict[str, Any]], SlotState, int]:
    """Run the generation loop for one branch. Returns
    ``(trace_rows, final_slot, ending_cur_len)``.
    """
    block_size = model.config.block_size
    use_amp = device.type == "cuda"
    autocast_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if use_amp else nullcontext()
    )
    midfield = torch.tensor([LOC_X_MAX / 2.0, LOC_Y_MAX / 2.0], dtype=torch.float32)

    atid_buf = buffers["atid"]
    trace: List[Dict[str, Any]] = []
    step_counter = starting_step_counter
    generated = 0

    boundary_seq = [
        (half_end_ids[0],   "half_end"),
        (half_end_ids[0],   "half_end"),
        (half_start_ids[0], "half_start"),
        (half_start_ids[0], "half_start"),
    ]

    while generated < num_events:
        # Half-end heuristic
        if not args.no_half_end_heuristic and slot.state.half_end_count in {0, 2}:
            injury = slot.half1_injury_time if slot.state.current_half == 1 else slot.half2_injury_time
            elapsed = slot.state.abs_time_current
            half_elapsed = elapsed - (45.0 if slot.state.current_half == 2 else 0.0)
            hard_floor = 45.0
            hard_cap = half_elapsed > (hard_floor + injury + 2.0)
            p_end = torch.sigmoid(torch.tensor(3.0 * (half_elapsed - hard_floor - injury))).item()
            fires = hard_cap or (half_elapsed >= args.heuristic_floor and random.random() < p_end)
            if fires:
                for tok_id, base in boundary_seq:
                    slot.state = update_state(
                        slot.state, base, None, 0.0,
                        slot.state.last_team, None,
                        slot.state.last_player, slot.state.last_position,
                        slot.state.last_home_away,
                        slot.state.last_loc_xy.clone(),
                        slot.state.last_under_pressure,
                        slot.state.last_possession_change,
                    )
                    name = _lookup(id_to_event, tok_id) or base
                    trace.append(_emit_row(
                        step_counter, "heuristic", slot, tok_id, name, base, None, 0.0,
                        id_to_event, id_to_team, id_to_player, id_to_position,
                    ))
                    step_counter += 1
                    cur_len = _push_state_into_buffers(slot, buffers, cur_len, block_size, tok_id, 0.0, device)
                    generated += 1
                    if generated >= num_events:
                        break
                if slot.state.half_end_count >= 4:
                    break
                continue

        if generated >= num_events:
            break

        # Model step
        aidx = torch.tensor([0], device=device, dtype=torch.long)
        it       = buffers["tok"].index_select(0,     aidx)[:, :cur_len]
        i_team   = buffers["team"].index_select(0,    aidx)[:, :cur_len] if "team"   in discrete_in else None
        i_tseas  = buffers["tseason"].index_select(0, aidx)[:, :cur_len] if use_team_season else None
        i_ha     = buffers["ha"].index_select(0,      aidx)[:, :cur_len] if ("team" in discrete_in or need_lineup) else None
        i_player = buffers["player"].index_select(0,  aidx)[:, :cur_len] if "player" in discrete_in else None
        i_loc    = buffers["loc"].index_select(0,     aidx)[:, :cur_len]
        i_abs    = buffers["abstime"].index_select(0, aidx)[:, :cur_len]
        i_dt     = buffers["dt"].index_select(0,      aidx)[:, :cur_len]
        i_hg     = buffers["hg"].index_select(0,      aidx)[:, :cur_len].float()
        i_ag     = buffers["ag"].index_select(0,      aidx)[:, :cur_len].float()
        i_lt     = buffers["lt"].index_select(0,      aidx)[:, :cur_len].float()
        i_up     = buffers["up"].index_select(0,      aidx)[:, :cur_len].float()
        i_pc     = buffers["pc"].index_select(0,      aidx)[:, :cur_len].float()
        i_lhpi   = buffers["lhpi"].index_select(0,    aidx)[:, :cur_len] if need_lineup else None
        i_lapi   = buffers["lapi"].index_select(0,    aidx)[:, :cur_len] if need_lineup else None
        i_lhm    = buffers["lhm"].index_select(0,     aidx)[:, :cur_len] if need_lineup else None
        i_lam    = buffers["lam"].index_select(0,     aidx)[:, :cur_len] if need_lineup else None
        i_atid   = atid_buf.index_select(0, aidx)

        cf = build_cont_features(
            cont_feature_order, i_loc, i_abs, i_dt, i_hg, i_ag, i_lt, i_up, i_pc,
            model.config.num_cont_features,
        )

        with torch.no_grad(), autocast_ctx:
            hidden, logits = build_last_hidden_and_event_logits(
                model, it, cf, i_abs, i_team, i_tseas, i_ha, i_player,
                i_lhpi, i_lapi, i_lhm, i_lam,
            )
            mask_ids = half_end_ids + half_start_ids if not args.no_half_end_heuristic else []
            masked_logits = apply_structural_masks(logits, mask_ids, []) if mask_ids else logits
            sampled = sample_logits(masked_logits, args.temperature, args.top_k)
            aux = get_aux_predictions(model, hidden, sampled, i_atid)

        team_local = (
            sample_logits(aux["team_logits"], args.temperature, args.top_k)
            if aux["team_logits"] is not None else None
        )
        eid = int(sampled[0].item())
        event_name = _lookup(id_to_event, eid) or "<UNK>"
        base_raw, out_raw = parse_fused_event_token(event_name)
        base = base_raw.lower()
        outcome = out_raw.lower() if out_raw else None

        if is_kickoff_event(base, outcome):
            if slot.state.last_home_away == 1 and pm.away_team_vocab_id > 0:
                next_team = pm.away_team_vocab_id
            elif slot.state.last_home_away == 2 and pm.home_team_vocab_id > 0:
                next_team = pm.home_team_vocab_id
            else:
                next_team = slot.state.last_team
        elif team_local is not None:
            next_team = int(i_atid[0, int(team_local[0].item())].item())
        else:
            next_team = slot.state.last_team

        if next_team == pm.home_team_vocab_id:
            next_ha, is_home = 1, True
        elif next_team == pm.away_team_vocab_id:
            next_ha, is_home = 2, False
        else:
            next_ha = slot.state.last_home_away
            is_home = True if next_ha == 1 else False if next_ha == 2 else None

        if aux["player_logits"] is not None:
            next_player = sample_masked(
                aux["player_logits"][0], choose_players(slot, next_team, base),
                args.temperature, args.top_k, slot.state.last_player,
            )
        else:
            next_player = slot.state.last_player

        # Player-override — rewrite any sampled player_out → player_in.
        if player_override is not None and next_player in player_override:
            next_player = player_override[next_player]

        next_dt = float(aux["delta_t"][0].item()) if aux["delta_t"] is not None else 0.0
        if is_kickoff_event(base, outcome):
            next_loc = midfield.clone()
        elif aux["loc_xy"] is not None:
            next_loc = aux["loc_xy"][0].detach().cpu().clone()
        else:
            next_loc = slot.state.last_loc_xy.clone()

        next_up = 0.0 if is_kickoff_event(base, outcome) else (
            1.0 if aux["under_pressure_prob"] is not None and float(aux["under_pressure_prob"][0]) >= 0.5 else 0.0)
        next_pc = 1.0 if is_kickoff_event(base, outcome) else (
            1.0 if aux["possession_change_prob"] is not None and float(aux["possession_change_prob"][0]) >= 0.5 else 0.0)

        slot.state = update_state(
            slot.state, base, outcome, next_dt, next_team, is_home,
            next_player, slot.state.last_position, next_ha,
            next_loc, next_up, next_pc,
        )
        trace.append(_emit_row(
            step_counter, "generated", slot, eid, event_name, base, outcome, next_dt,
            id_to_event, id_to_team, id_to_player, id_to_position,
        ))
        step_counter += 1
        cur_len = _push_state_into_buffers(slot, buffers, cur_len, block_size, eid, next_dt, device)
        generated += 1

    return trace, slot, cur_len


# ── Trace analysis ────────────────────────────────────────────────────────

def compute_windowed_stats(
    trace_rows: List[Dict[str, Any]],
    window_minutes: float = 5.0,
    max_minutes: float = 95.0,
) -> List[Dict[str, Any]]:
    """Aggregate per-time-window counts from a trace.

    Only windows containing at least one event are emitted, so matches
    that stop before ``max_minutes`` don't inflate the output with zero
    rows. Times are read from the ``abs_time`` field.
    """
    if not trace_rows:
        return []
    windows: List[Dict[str, Any]] = []
    n_windows = int(math.ceil(max_minutes / window_minutes))
    for i in range(n_windows):
        lo = i * window_minutes
        hi = min((i + 1) * window_minutes, max_minutes)
        in_window = [r for r in trace_rows if lo <= float(r["abs_time"]) < hi]
        if not in_window:
            continue
        total = len(in_window)
        shots = sum(1 for r in in_window if r["event_base"] == "shot")
        goals = sum(1 for r in in_window if r["event_base"] == "shot" and r["event_outcome"] == "goal")
        pen_goals = sum(1 for r in in_window
                        if r["event_base"] == "shot_penalty" and r["event_outcome"] == "goal")
        home_events = sum(1 for r in in_window if int(r["home_away"]) == 1)
        windows.append({
            "window_start": round(lo, 3),
            "window_end": round(hi, 3),
            "total_events": total,
            "shots": shots,
            "goals": goals,
            "shot_penalty_goals": pen_goals,
            "home_possession_frac": (home_events / total) if total else 0.0,
            "xg_proxy": (shots / total) if total else 0.0,
            "cumulative_home_goals": in_window[-1]["home_goals"],
            "cumulative_away_goals": in_window[-1]["away_goals"],
        })
    return windows


def compare_branches(
    baseline_trace: List[Dict[str, Any]],
    counterfactual_trace: List[Dict[str, Any]],
    baseline_slot: SlotState,
    cf_slot: SlotState,
    match_meta: Dict[str, Any],
    experiment: Dict[str, Any],
    window_minutes: float = 5.0,
) -> Dict[str, Any]:
    b_shots = sum(1 for r in baseline_trace if r["event_base"] == "shot")
    c_shots = sum(1 for r in counterfactual_trace if r["event_base"] == "shot")
    b_goals = baseline_slot.state.home_goals + baseline_slot.state.away_goals
    c_goals = cf_slot.state.home_goals + cf_slot.state.away_goals
    b_home_events = sum(1 for r in baseline_trace if int(r["home_away"]) == 1)
    c_home_events = sum(1 for r in counterfactual_trace if int(r["home_away"]) == 1)
    b_total = len(baseline_trace) or 1
    c_total = len(counterfactual_trace) or 1

    diff_baseline = baseline_slot.state.home_goals - baseline_slot.state.away_goals
    diff_cf = cf_slot.state.home_goals - cf_slot.state.away_goals

    return {
        "match_id": match_meta.get("match_id"),
        "home_team": match_meta.get("home_team_name"),
        "away_team": match_meta.get("away_team_name"),
        "player_out_id": experiment.get("player_out"),
        "player_in_id": experiment.get("player_in"),
        "event_index": experiment.get("event_index"),
        "baseline_final_score": [baseline_slot.state.home_goals, baseline_slot.state.away_goals],
        "counterfactual_final_score": [cf_slot.state.home_goals, cf_slot.state.away_goals],
        "baseline_total_goals": b_goals,
        "counterfactual_total_goals": c_goals,
        "goal_differential_delta": diff_cf - diff_baseline,
        "baseline_total_shots": b_shots,
        "counterfactual_total_shots": c_shots,
        "baseline_home_possession": b_home_events / b_total,
        "counterfactual_home_possession": c_home_events / c_total,
        "baseline_windows": compute_windowed_stats(baseline_trace, window_minutes),
        "counterfactual_windows": compute_windowed_stats(counterfactual_trace, window_minutes),
    }


# ── Buffer construction (shared seed setup) ───────────────────────────────

def _build_initial_buffers(
    pm,
    device: torch.device,
    block_size: int,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, int]:
    """Construct the sequence buffers from a prepared match's seed.

    Returns ``(buffers_dict, atid_buffer, cur_len)``. Callers deep-copy
    this dict per rollout so baseline and counterfactual are independent.
    """
    seed_len = min(pm.seed_len, block_size)

    def _sbuf(attr):
        return init_buffer(
            torch.stack([getattr(pm, attr)[-seed_len:]]).to(device),
            block_size,
        )

    buffers: Dict[str, torch.Tensor] = {
        "tok":     _sbuf("seed_tokens"),
        "team":    _sbuf("seed_team_ids"),
        "tseason": _sbuf("seed_team_season_ids"),
        "ha":      _sbuf("seed_home_away_ids"),
        "player":  _sbuf("seed_player_ids"),
        "pos":     _sbuf("seed_position_ids"),
        "loc":     _sbuf("seed_loc_xy"),
        "abstime": _sbuf("seed_abs_time"),
        "dt":      _sbuf("seed_delta_t"),
        "hg":      _sbuf("seed_home_goals"),
        "ag":      _sbuf("seed_away_goals"),
        "lt":      _sbuf("seed_lead_trail"),
        "up":      _sbuf("seed_under_pressure"),
        "pc":      _sbuf("seed_possession_change"),
        "lhpi":    _sbuf("seed_lineup_home_player_ids"),
        "lapi":    _sbuf("seed_lineup_away_player_ids"),
        "lhm":     _sbuf("seed_lineup_home_mask"),
        "lam":     _sbuf("seed_lineup_away_mask"),
    }
    atid_buf = torch.stack([pm.active_team_ids]).to(device)
    buffers["atid"] = atid_buf
    return buffers, atid_buf, seed_len


def _fresh_slot_from_match(pm) -> SlotState:
    s0 = pm.initial_state
    return SlotState(
        prepared_match=pm,
        simulation_id=1,
        state=SimulationState(
            abs_time_current=s0.abs_time_current,
            current_half=s0.current_half,
            half_end_count=s0.half_end_count,
            home_goals=s0.home_goals,
            away_goals=s0.away_goals,
            last_event_base=s0.last_event_base,
            last_event_outcome=s0.last_event_outcome,
            last_team=s0.last_team,
            last_player=s0.last_player,
            last_position=s0.last_position,
            last_home_away=s0.last_home_away,
            last_loc_xy=s0.last_loc_xy.clone(),
            last_under_pressure=s0.last_under_pressure,
            last_possession_change=s0.last_possession_change,
            admin_counts=dict(s0.admin_counts),
        ),
        current_lineup_home_player_ids=pm.current_lineup_home_player_ids.clone(),
        current_lineup_away_player_ids=pm.current_lineup_away_player_ids.clone(),
        current_lineup_home_mask=pm.current_lineup_home_mask.clone(),
        current_lineup_away_mask=pm.current_lineup_away_mask.clone(),
        half1_injury_time=random.uniform(1.0, 6.0),
        half2_injury_time=random.uniform(1.0, 6.0),
    )


def _resolve_match_idx(dataset: StatsBombMatchDataset, match_id: str) -> Optional[int]:
    for idx, meta in enumerate(getattr(dataset, "match_metadata", None) or []):
        if isinstance(meta, dict) and str(meta.get("match_id", "")).strip() == str(match_id).strip():
            return idx
    return None


def _bridge_sb_to_vocab_teams(meta: Dict[str, Any]) -> Dict[int, int]:
    """StatsBomb source team id (e.g. 749) → team vocab id (e.g. 2)."""
    out: Dict[int, int] = {}
    for vid, tok in enumerate(meta["teams"]["id_to_token"]):
        s = str(tok)
        if ":" in s:
            head = s.split(":", 1)[0]
            if head.isdigit():
                out[int(head)] = vid
    return out


def resolve_event_index(
    experiment: Dict[str, Any],
    tokens: torch.Tensor,
    team_ids: torch.Tensor,
    home_team_vocab_id: int,
    away_team_vocab_id: int,
    id_to_event: List[str],
) -> int:
    """Resolve the seed cutoff for one experiment.

    If ``experiment`` contains ``seed_until_event_type``, scan the token
    sequence for the nth occurrence (``seed_until_occurrence``, 1-indexed)
    of that event where the acting team matches ``seed_until_team``
    (``'home'`` or ``'away'``) and return the event index immediately
    before it — so the seed ends just before the target event.

    Match is exact against ``id_to_event[i]`` first, then falls back to a
    base-name prefix match (``"shot__goal"`` matches
    ``"shot__goal__<unk>"`` variants), then to a base match on the
    ``parse_fused_event_token`` base (so ``"shot"`` alone matches any
    ``shot__*`` token).

    Otherwise returns ``experiment.get("event_index", 0)`` unchanged.

    Raises ``ValueError`` if the target event isn't present in the
    sequence — never silently returns 0.
    """
    if "seed_until_event_type" not in experiment:
        return int(experiment.get("event_index", 0))

    target_name = str(experiment["seed_until_event_type"]).strip()
    target_side = str(experiment.get("seed_until_team", "")).strip().lower()
    if target_side not in ("home", "away"):
        raise ValueError(
            f"seed_until_team must be 'home' or 'away'; got {target_side!r}"
        )
    occurrence = int(experiment.get("seed_until_occurrence", 1))
    if occurrence < 1:
        raise ValueError(f"seed_until_occurrence must be >= 1; got {occurrence}")

    def _base_of(t: str) -> str:
        return parse_fused_event_token(str(t))[0]

    # Preferred: exact string match.
    target_ids = {i for i, t in enumerate(id_to_event) if str(t) == target_name}
    if not target_ids:
        # Prefix match, e.g. "shot__goal" would already be exact; this covers
        # cases where the operator passes a bare base name.
        target_ids = {i for i, t in enumerate(id_to_event) if _base_of(t) == target_name}
    if not target_ids:
        raise ValueError(
            f"seed_until_event_type={target_name!r} did not match any token in the vocab "
            f"(neither by exact name nor by base name)."
        )

    wanted_team_vocab = away_team_vocab_id if target_side == "away" else home_team_vocab_id
    seen = 0
    n = int(tokens.numel())
    for i in range(n):
        if int(tokens[i].item()) in target_ids and int(team_ids[i].item()) == wanted_team_vocab:
            seen += 1
            if seen == occurrence:
                return max(0, i - 1)
    raise ValueError(
        f"Could not find occurrence #{occurrence} of {target_name!r} by "
        f"{target_side} team (vocab={wanted_team_vocab}) in the {n}-token sequence "
        f"(found {seen} matching event(s) total)."
    )


# ── CLI ──────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Counterfactual substitution simulation.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--config", default=None)
    p.add_argument("--experiments", required=True,
                   help="JSON file listing per-match experiments to run.")
    p.add_argument("--out_dir", required=True)

    p.add_argument("--player_to_position", required=True)
    p.add_argument("--player_to_team", required=True)
    p.add_argument("--position_categories", required=True)
    p.add_argument("--meta_path", default="data/processed_fused/meta_statsbomb_entity_active_spatial.pkl")
    p.add_argument("--index_path", default="data/processed_fused/statsbomb_entity_active_spatial_index.json")

    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top_k", type=int, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--allow_tf32", action="store_true")

    p.add_argument("--no_half_end_heuristic", action="store_true")
    p.add_argument("--heuristic_floor", type=float, default=43.0)

    p.add_argument("--window_minutes", type=float, default=5.0)
    return p.parse_args()


# ── Main ─────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = args.allow_tf32
        torch.backends.cudnn.allow_tf32 = args.allow_tf32

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    print(f"Loading model from {ckpt_path}")
    model, ckpt_cfg = load_model(ckpt_path, device)
    model.eval()

    cfg_overrides: Dict[str, Any] = {}
    if args.config:
        cfg_overrides = runpy.run_path(args.config)

    def _pick(cli_val, key, fallback):
        if cli_val:
            return cli_val
        v = cfg_overrides.get(key) or ckpt_cfg.get(key)
        return str(v) if isinstance(v, str) and v.strip() else fallback

    meta_path  = _pick(args.meta_path,  "meta_path",  args.meta_path)
    index_path = _pick(args.index_path, "index_path", args.index_path)

    cont_feature_order = resolve_cont_feature_order(ckpt_cfg, model.config.num_cont_features)
    use_team_season = bool(getattr(model.config, "use_team_season_context", False))
    need_lineup = (
        bool(getattr(model.config, "use_active_lineup_context", False))
        or "player" in (getattr(model.config, "discrete_output_heads", None) or [])
    )
    discrete_in = list(getattr(model.config, "discrete_input_heads", None) or [])
    include_optional = (
        any(x in {"under_pressure", "possession_change"} for x in cont_feature_order) or need_lineup
    )

    print("Loading dataset")
    dataset = StatsBombMatchDataset(
        data_path=None, meta_path=meta_path, index_path=index_path,
        map_location="cpu", include_optional_features=include_optional,
    )
    id_to_event    = list(dataset.meta.get("events", {}).get("id_to_token", []))
    id_to_team     = list(dataset.meta.get("teams", {}).get("id_to_token", []))
    id_to_player   = list(dataset.meta.get("players", {}).get("id_to_token", []))
    id_to_position = list(dataset.meta.get("positions", {}).get("id_to_token", []))

    def _token_ids_by_base(base: str) -> List[int]:
        return [i for i, t in enumerate(id_to_event)
                if parse_fused_event_token(str(t))[0].lower() == base]
    half_end_ids   = _token_ids_by_base("half_end")   or [TOKEN_HALF_END]
    half_start_ids = _token_ids_by_base("half_start") or [TOKEN_HALF_START]

    # Load audit pkls once (only what we need up front — replacement embeddings
    # are lazy-built on first positional-average request).
    with open(args.player_to_position, "rb") as fh:
        player_to_position = pickle.load(fh)
    with open(args.position_categories, "rb") as fh:
        position_categories = pickle.load(fh)
    with open(args.player_to_team, "rb") as fh:
        player_to_team = pickle.load(fh)
    meta_dict = dataset.meta  # already loaded into the dataset

    with open(args.experiments, "r", encoding="utf-8") as fh:
        experiments = json.load(fh)
    if not isinstance(experiments, list):
        raise SystemExit("--experiments JSON must be a list of experiment dicts.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Cache: category -> synthetic token id (embedding expansion is a one-time
    # cost per category per run, since the extra row lives on the shared model).
    category_synth_id: Dict[str, int] = {}
    replacement_embeddings_cache = None

    def _resolve_player_in(spec: Any) -> int:
        """Return an int token id from either an int (real player) or a
        position category string (positional average, allocated lazily)."""
        nonlocal replacement_embeddings_cache
        if isinstance(spec, int):
            return int(spec)
        if not isinstance(spec, str):
            raise ValueError(f"player_in must be int or str; got {type(spec).__name__}")
        if spec in category_synth_id:
            return category_synth_id[spec]
        if replacement_embeddings_cache is None:
            print("Building per-category player replacement embeddings...")
            replacement_embeddings_cache = build_player_replacement_embeddings(
                checkpoint_path=str(ckpt_path),
                player_to_position=player_to_position,
                player_to_team=player_to_team,
                position_categories=position_categories,
                meta=meta_dict,
            )
        if spec not in replacement_embeddings_cache.embeddings:
            raise ValueError(
                f"No replacement embedding for category {spec!r}. Available: "
                f"{sorted(replacement_embeddings_cache.embeddings)}"
            )
        synth_emb = replacement_embeddings_cache.embeddings[spec].to(device)
        synth_id = expand_player_embedding_table(model, synth_emb)
        category_synth_id[spec] = synth_id
        print(f"  category {spec!r}: expanded player embedding table -> synthetic id {synth_id}")
        return synth_id

    for exp in experiments:
        label = str(exp["label"])
        exp_out = out_dir / label
        (exp_out / "baseline_traces").mkdir(parents=True, exist_ok=True)
        (exp_out / "counterfactual_traces").mkdir(parents=True, exist_ok=True)

        match_idx = _resolve_match_idx(dataset, exp["match_id"])
        if match_idx is None:
            print(f"[{label}] SKIP — no match with match_id={exp['match_id']!r}")
            continue
        match_meta = dataset.match_metadata[match_idx]

        player_out_id = int(exp["player_out"])
        player_in_id  = _resolve_player_in(exp["player_in"])
        num_events    = int(exp.get("num_events", 1000))
        rollouts      = int(exp.get("rollouts", 1))

        # Resolve the seed cutoff. When the experiment specifies
        # seed_until_* fields, this scans the full match for the target
        # event and returns the position just before it — falling back to
        # the raw event_index otherwise.
        sb_to_vocab_teams = _bridge_sb_to_vocab_teams(dataset.meta)
        home_v_hint = sb_to_vocab_teams.get(int(match_meta.get("home_team_id", -1)))
        away_v_hint = sb_to_vocab_teams.get(int(match_meta.get("away_team_id", -1)))
        if home_v_hint is None or away_v_hint is None:
            print(f"[{label}] SKIP — could not resolve home/away vocab ids from match metadata")
            continue

        try:
            full_tokens = dataset.get_tokens(match_idx).to(torch.long)
            full_team_ids = dataset.get_team_ids(match_idx).to(torch.long)
            event_index = resolve_event_index(
                exp, full_tokens, full_team_ids,
                home_team_vocab_id=int(home_v_hint),
                away_team_vocab_id=int(away_v_hint),
                id_to_event=id_to_event,
            )
        except ValueError as e:
            print(f"[{label}] SKIP — resolve_event_index failed: {e}")
            continue

        # Verify the resolved cutoff for the operator's log.
        if 0 <= event_index < len(id_to_event) or 0 <= event_index < full_tokens.numel():
            tok_here = int(full_tokens[min(event_index, full_tokens.numel() - 1)].item()) if full_tokens.numel() else -1
            name_here = id_to_event[tok_here] if 0 <= tok_here < len(id_to_event) else "<UNK>"
        else:
            name_here = "<UNK>"

        print(f"[{label}] match={exp['match_id']} idx={match_idx}  "
              f"player_out={player_out_id} player_in={player_in_id} "
              f"event_index={event_index} num_events={num_events} rollouts={rollouts}")
        if "seed_until_event_type" in exp:
            print(f"[{label}]   ↳ seed_until={exp['seed_until_event_type']!r} occ={exp.get('seed_until_occurrence', 1)}"
                  f" team={exp.get('seed_until_team', '?')!r} → event at cutoff = {name_here!r}")

        pm = prepare_match(
            dataset, match_idx, event_index,
            cont_feature_order, use_team_season, need_lineup,
            model.config.block_size,
        )
        if pm is None:
            print(f"[{label}] SKIP — prepare_match returned None")
            continue

        # Determine which team is substituting: whichever side player_out_id
        # is on at seed end. Lineup tensors store vocab ids directly since
        # the retokenization, so a plain vocab-id membership check works.
        pm_view = SlotState(
            prepared_match=pm, simulation_id=0, state=pm.initial_state,
            current_lineup_home_player_ids=pm.current_lineup_home_player_ids,
            current_lineup_away_player_ids=pm.current_lineup_away_player_ids,
            current_lineup_home_mask=pm.current_lineup_home_mask,
            current_lineup_away_mask=pm.current_lineup_away_mask,
        )
        if player_in_lineup(pm_view, player_out_id,
                            pm.home_team_vocab_id, pm.home_team_vocab_id):
            subbing_team = pm.home_team_vocab_id
        elif player_in_lineup(pm_view, player_out_id,
                              pm.away_team_vocab_id, pm.home_team_vocab_id):
            subbing_team = pm.away_team_vocab_id
        else:
            # Never silently no-op: surface the actual lineup contents so the
            # operator can diagnose. Lineup entries are vocab ids — look them
            # up directly in id_to_player.
            home_ids = pm.current_lineup_home_player_ids
            home_mask = pm.current_lineup_home_mask
            away_ids = pm.current_lineup_away_player_ids
            away_mask = pm.current_lineup_away_mask
            def _vocab_name(v: int) -> str:
                if 0 <= v < len(id_to_player):
                    return _strip_prefix(_lookup(id_to_player, v))
                return f"<vocab:{v}>"
            home_names = [_vocab_name(int(x)) for x in home_ids[home_mask.bool()].tolist() if int(x) > 1]
            away_names = [_vocab_name(int(x)) for x in away_ids[away_mask.bool()].tolist() if int(x) > 1]
            player_out_name = _strip_prefix(_lookup(id_to_player, player_out_id))
            raise RuntimeError(
                f"[{label}] player_out vocab_id={player_out_id} "
                f"({player_out_name!r}) is NOT in the active lineup at "
                f"event_index={event_index} for match_id={exp['match_id']}. "
                f"The counterfactual would be a no-op. Actual lineups at cutoff:\n"
                f"  home ({match_meta.get('home_team_name')!r}): {home_names}\n"
                f"  away ({match_meta.get('away_team_name')!r}): {away_names}"
            )

        # Build the seed buffers once. Each rollout deep-copies them.
        template_buffers, _, template_len = _build_initial_buffers(pm, device, model.config.block_size)

        # Aggregation across rollouts
        all_summaries: List[Dict[str, Any]] = []
        long_stats_rows: List[Dict[str, Any]] = []

        for r in range(rollouts):
            # Independent RNG stream per rollout while keeping determinism at
            # the (script seed, experiment label, rollout index) triple.
            random.seed((args.seed, label, r).__hash__())
            torch.manual_seed(hash((args.seed, label, r, "torch")) & 0xFFFFFFFF)

            # Baseline branch
            b_slot = _fresh_slot_from_match(pm)
            b_buffers = {k: v.clone() for k, v in template_buffers.items()}
            b_cur_len = template_len

            # Walk the seed events into the trace first — same rows on both branches
            seed_rows: List[Dict[str, Any]] = []
            step_counter = 0
            for i in range(pm.seed_len):
                tok_id = int(pm.seed_tokens[i].item())
                name = _lookup(id_to_event, tok_id) or "<UNK>"
                base, outcome = parse_fused_event_token(name)
                # We can't call _emit_row(slot) here because slot.state hasn't
                # been mutated to reflect the seed events. Instead, build a
                # minimal row directly from the seed tensors.
                seed_rows.append({
                    "step": step_counter, "source": "seed",
                    "abs_time": round(float(pm.seed_abs_time[i].item()), 4),
                    "delta_t":  round(float(pm.seed_delta_t[i].item()), 4),
                    "current_half": 1 if float(pm.seed_abs_time[i].item()) < 45.0 else 2,
                    "half_end_count": 0,
                    "event_id": tok_id,
                    "event_name": name,
                    "event_base": base.lower(),
                    "event_outcome": (outcome.lower() if outcome else ""),
                    "team_id": int(pm.seed_team_ids[i].item()),
                    "team_name": _strip_prefix(_lookup(id_to_team, int(pm.seed_team_ids[i].item()))),
                    "home_away": int(pm.seed_home_away_ids[i].item()),
                    "player_id": int(pm.seed_player_ids[i].item()),
                    "player_name": _strip_prefix(_lookup(id_to_player, int(pm.seed_player_ids[i].item()))),
                    "position_id": int(pm.seed_position_ids[i].item()),
                    "position_name": _strip_prefix(_lookup(id_to_position, int(pm.seed_position_ids[i].item()))),
                    "loc_x": round(float(pm.seed_loc_xy[i, 0].item()), 4),
                    "loc_y": round(float(pm.seed_loc_xy[i, 1].item()), 4),
                    "under_pressure": float(pm.seed_under_pressure[i].item()),
                    "possession_change": float(pm.seed_possession_change[i].item()),
                    "home_goals": int(pm.seed_home_goals[i].item()),
                    "away_goals": int(pm.seed_away_goals[i].item()),
                    "lead_trail": float(pm.seed_lead_trail[i].item()),
                    "lineup_home_player_ids":   _lineup_ids_str(pm.seed_lineup_home_player_ids[i], pm.seed_lineup_home_mask[i]),
                    "lineup_away_player_ids":   _lineup_ids_str(pm.seed_lineup_away_player_ids[i], pm.seed_lineup_away_mask[i]),
                    "lineup_home_player_names": _lineup_names_str(pm.seed_lineup_home_player_ids[i], pm.seed_lineup_home_mask[i], id_to_player),
                    "lineup_away_player_names": _lineup_names_str(pm.seed_lineup_away_player_ids[i], pm.seed_lineup_away_mask[i], id_to_player),
                })
                step_counter += 1

            b_trace, b_slot, _ = run_branch(
                model, b_slot, b_buffers, b_cur_len, pm, num_events, None,
                device, args, cont_feature_order, discrete_in,
                use_team_season, need_lineup,
                id_to_event, id_to_team, id_to_player, id_to_position,
                half_end_ids, half_start_ids, starting_step_counter=step_counter,
            )

            # Counterfactual branch — fresh copies of everything.
            c_slot = _fresh_slot_from_match(pm)
            c_buffers = {k: v.clone() for k, v in template_buffers.items()}
            c_cur_len = template_len
            c_slot, c_cur_len, sc_after_inject, inj_rows = inject_substitution_sequence(
                c_slot, c_buffers, c_cur_len, model.config.block_size,
                player_out_id, player_in_id, subbing_team, pm.home_team_vocab_id,
                device, step_counter,
                id_to_event, id_to_team, id_to_player, id_to_position,
            )
            override = {player_out_id: player_in_id}
            c_trace, c_slot, _ = run_branch(
                model, c_slot, c_buffers, c_cur_len, pm, num_events, override,
                device, args, cont_feature_order, discrete_in,
                use_team_season, need_lineup,
                id_to_event, id_to_team, id_to_player, id_to_position,
                half_end_ids, half_start_ids, starting_step_counter=sc_after_inject,
            )

            # Compose full traces (seed + generated) and write per-rollout CSVs.
            full_baseline = seed_rows + b_trace
            full_cf       = seed_rows + inj_rows + c_trace

            def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
                with path.open("w", encoding="utf-8", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
                    w.writeheader()
                    for row in rows:
                        w.writerow(row)

            _write_csv(exp_out / "baseline_traces" / f"rollout_{r}.csv", full_baseline)
            _write_csv(exp_out / "counterfactual_traces" / f"rollout_{r}.csv", full_cf)

            summary = compare_branches(
                full_baseline, full_cf, b_slot, c_slot,
                match_meta=match_meta, experiment=exp, window_minutes=args.window_minutes,
            )
            summary["rollout"] = r
            all_summaries.append(summary)
            for kind, windows in (("baseline", summary["baseline_windows"]),
                                  ("counterfactual", summary["counterfactual_windows"])):
                for w in windows:
                    long_stats_rows.append({"rollout": r, "branch": kind, **w})

            print(f"  [{label} rollout {r}] "
                  f"baseline {b_slot.state.home_goals}-{b_slot.state.away_goals}  "
                  f"cf {c_slot.state.home_goals}-{c_slot.state.away_goals}  "
                  f"Δgoal_diff={summary['goal_differential_delta']}")

        # ── Aggregate the rollouts and write summary + windowed CSV ────
        def _mean_std(values: Sequence[float]) -> Tuple[float, float]:
            if not values:
                return float("nan"), float("nan")
            arr = np.asarray(values, dtype=np.float64)
            return float(arr.mean()), float(arr.std())

        agg = {
            "match_id": exp["match_id"],
            "match_idx": match_idx,
            "home_team": match_meta.get("home_team_name"),
            "away_team": match_meta.get("away_team_name"),
            "player_out_id": player_out_id,
            "player_in_id":  player_in_id,
            "player_in_spec": exp["player_in"],
            "event_index": event_index,
            "num_events": num_events,
            "rollouts": rollouts,
            "goal_diff_delta_mean_std":    _mean_std([s["goal_differential_delta"] for s in all_summaries]),
            "baseline_total_goals_mean_std":       _mean_std([s["baseline_total_goals"] for s in all_summaries]),
            "counterfactual_total_goals_mean_std": _mean_std([s["counterfactual_total_goals"] for s in all_summaries]),
            "baseline_total_shots_mean_std":       _mean_std([s["baseline_total_shots"] for s in all_summaries]),
            "counterfactual_total_shots_mean_std": _mean_std([s["counterfactual_total_shots"] for s in all_summaries]),
            "baseline_home_possession_mean_std":       _mean_std([s["baseline_home_possession"] for s in all_summaries]),
            "counterfactual_home_possession_mean_std": _mean_std([s["counterfactual_home_possession"] for s in all_summaries]),
            "rollout_summaries": all_summaries,
        }
        with (exp_out / "comparison_summary.json").open("w") as fh:
            json.dump(agg, fh, indent=2)

        with (exp_out / "windowed_stats.csv").open("w", encoding="utf-8", newline="") as fh:
            if long_stats_rows:
                w = csv.DictWriter(fh, fieldnames=list(long_stats_rows[0]))
                w.writeheader()
                for row in long_stats_rows:
                    w.writerow(row)

        print(f"[{label}] wrote {rollouts} rollouts to {exp_out}")

    print("Done.")


if __name__ == "__main__":
    main()
