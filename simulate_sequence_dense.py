"""Dense single-game trace simulation.

Given a match id (or dataset index), an event-index seed length, and a target
number of generated events, runs one rollout through the half-end-heuristic
engine (the same one in goal_experiments_simplified.py) and writes a wide,
per-event CSV: event-name, base/outcome, team / player / position (id + name),
home/away, pitch coordinates, delta_t, cumulative time, half, scoreline,
under-pressure / possession-change flags, full active lineups.

Both the real seed events AND the simulated events go into the same CSV — a
`source` column distinguishes them (seed / generated / heuristic). Rows where
the time heuristic injected a half_end or half_start are tagged separately
since they aren't real model predictions.

Use case: inspect the full trajectory of a single simulated game for analysis,
debugging, or write-ups. Output richness is the priority — no batching, no
streaming. Comfortable up to a few thousand events.

Usage:
    python simulate_sequence_dense.py \
        --checkpoint out/statsbomb_half_end/ckpt_best.pt \
        --config config/no_curriculum.py \
        --match_id 3795506 \
        --event_index 100 \
        --num_events 2000 \
        --out_file out/dense_traces/3795506_from100.csv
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
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from data.statsbomb_dataset import StatsBombMatchDataset

from goal_experiments_simplified import (
    LOC_X_MAX, LOC_Y_MAX,
    SimulationState, PreparedMatch, SlotState,
    parse_fused_event_token, is_goal_event, is_kickoff_event,
    apply_structural_masks,
    load_model,
    resolve_cont_feature_order, build_cont_features,
    build_last_hidden_and_event_logits, get_aux_predictions,
    sample_logits, sample_masked,
    init_buffer, append_feature,
    update_state, prepare_match, choose_players,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)


# ── Name-lookup helpers ──────────────────────────────────────────────────────

def _lookup(table: Sequence[str], idx: int) -> str:
    if 0 <= idx < len(table):
        return str(table[idx])
    return ""


def _strip_prefix(token: str) -> str:
    """`23:Lionel Messi` → `Lionel Messi`. `Lionel Messi` → `Lionel Messi`."""
    if not token:
        return ""
    s = str(token).strip()
    if ":" in s:
        head, tail = s.split(":", 1)
        if head.strip().isdigit():
            return tail.strip()
    return s


def resolve_match_idx(dataset: StatsBombMatchDataset, args: argparse.Namespace) -> int:
    if args.match_idx is not None:
        return int(args.match_idx)
    if args.match_id is None:
        raise SystemExit("Either --match_id or --match_idx is required.")
    wanted = str(args.match_id).strip()
    metadata = list(getattr(dataset, "match_metadata", None) or [])
    for idx, meta in enumerate(metadata):
        if not isinstance(meta, dict):
            continue
        if str(meta.get("match_id", "")).strip() == wanted:
            return idx
    raise SystemExit(f"No match found with match_id={wanted!r}.")


# ── CSV schema ───────────────────────────────────────────────────────────────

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


def _lineup_ids_str(ids: torch.Tensor, mask: torch.Tensor) -> str:
    out: List[int] = []
    for i, m in zip(ids.tolist(), mask.tolist()):
        if int(m):
            out.append(int(i))
    return ",".join(str(x) for x in out)


def _lineup_names_str(ids: torch.Tensor, mask: torch.Tensor, table: Sequence[str]) -> str:
    out: List[str] = []
    for i, m in zip(ids.tolist(), mask.tolist()):
        if int(m):
            out.append(_strip_prefix(_lookup(table, int(i))))
    return "; ".join(out)


# ── Args ─────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Dense single-game trace simulation.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--config", default=None, help="Training config file (for meta_path / index_path).")
    p.add_argument("--meta_path", default=None)
    p.add_argument("--index_path", default=None)

    p.add_argument("--match_id", default=None, help="StatsBomb match id (string).")
    p.add_argument("--match_idx", type=int, default=None,
                   help="Dataset position (preempts --match_id).")
    p.add_argument("--event_index", type=int, default=100,
                   help="Number of real events used as the seed.")
    p.add_argument("--num_events", type=int, default=1000,
                   help="Maximum number of events to generate beyond the seed.")

    p.add_argument("--out_file", default=None,
                   help="CSV output path. Defaults to out/dense_traces/<match>_<event_index>.csv.")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top_k", type=int, default=None)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--device", default=None)
    p.add_argument("--allow_tf32", action="store_true")

    # Heuristic knobs — mirror the simplified engine.
    p.add_argument("--no_half_end_heuristic", action="store_true",
                   help="Disable the half-end time heuristic (model may then never emit half_end).")
    p.add_argument("--heuristic_floor", type=float, default=43.0,
                   help="Earliest half-elapsed minute at which heuristic can fire.")
    return p.parse_args()


# ── Main ─────────────────────────────────────────────────────────────────────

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
        if cli_val:
            return cli_val
        v = cfg_overrides.get(key) or ckpt_cfg.get(key)
        return str(v) if isinstance(v, str) and v.strip() else fallback

    meta_path = _pick(args.meta_path, "meta_path",
                      "data/processed_fused/meta_statsbomb_entity_active_spatial.pkl")
    index_path = _pick(args.index_path, "index_path",
                       "data/processed_fused/statsbomb_entity_active_spatial_index.json")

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

    match_idx = resolve_match_idx(dataset, args)
    match_meta = dataset.match_metadata[match_idx]
    match_id_str = str(match_meta.get("match_id", match_idx))
    home_team_name = match_meta.get("home_team_name") or match_meta.get("reference_team_name", "Home")
    away_team_name = match_meta.get("away_team_name", "Away")
    print(f"Match: idx={match_idx} id={match_id_str}  {home_team_name} vs {away_team_name}")

    # Name-lookup tables
    id_to_event = list(dataset.meta.get("events", {}).get("id_to_token", []))
    id_to_team = list(dataset.meta.get("teams", {}).get("id_to_token", []))
    id_to_player = list(dataset.meta.get("players", {}).get("id_to_token", []))
    id_to_position = list(dataset.meta.get("positions", {}).get("id_to_token", []))

    def token_ids_by_base(base: str) -> List[int]:
        return [i for i, t in enumerate(id_to_event)
                if parse_fused_event_token(str(t))[0].lower() == base]

    half_end_ids = token_ids_by_base("half_end")
    half_start_ids = token_ids_by_base("half_start")
    if not half_end_ids:
        raise ValueError("No half_end tokens in vocabulary.")
    if not half_start_ids:
        raise ValueError("No half_start tokens in vocabulary.")
    boundary_sequence: List[Tuple[int, str]] = [
        (half_end_ids[0],   "half_end"),
        (half_end_ids[0],   "half_end"),
        (half_start_ids[0], "half_start"),
        (half_start_ids[0], "half_start"),
    ]

    # ── Prepare the match with the requested seed length ─────────────────
    pm = prepare_match(
        dataset, match_idx, args.event_index,
        cont_feature_order, use_team_season, need_lineup,
        model.config.block_size,
    )
    if pm is None:
        raise SystemExit(f"prepare_match returned None for match_idx={match_idx}")
    seed_len = pm.seed_len
    print(f"Seed length: {seed_len} events; targeting {args.num_events} generated events.")

    out_file = (
        Path(args.out_file) if args.out_file
        else Path(f"out/dense_traces/{match_id_str}_from{args.event_index}.csv")
    )
    out_file.parent.mkdir(parents=True, exist_ok=True)

    trace: List[Dict[str, Any]] = []
    step_counter = 0

    # ── Walk the real seed events into the trace ─────────────────────────
    # Iterate the dataset's per-token tensors directly so we capture exactly
    # what the model conditioned on, including the home/away resolution
    # already baked into the seed.
    for i in range(seed_len):
        tok_id = int(pm.seed_tokens[i].item())
        name = _lookup(id_to_event, tok_id) or "<UNK>"
        base, outcome = parse_fused_event_token(name)
        team_id = int(pm.seed_team_ids[i].item())
        player_id = int(pm.seed_player_ids[i].item())
        position_id = int(pm.seed_position_ids[i].item())
        ha = int(pm.seed_home_away_ids[i].item())
        loc = pm.seed_loc_xy[i].tolist()
        delta = float(pm.seed_delta_t[i].item())
        abs_t = float(pm.seed_abs_time[i].item())
        hg = int(pm.seed_home_goals[i].item())
        ag = int(pm.seed_away_goals[i].item())
        lt = float(pm.seed_lead_trail[i].item())
        up = float(pm.seed_under_pressure[i].item())
        pc = float(pm.seed_possession_change[i].item())
        lhpi = pm.seed_lineup_home_player_ids[i]
        lapi = pm.seed_lineup_away_player_ids[i]
        lhm = pm.seed_lineup_home_mask[i]
        lam = pm.seed_lineup_away_mask[i]

        trace.append({
            "step": step_counter, "source": "seed",
            "abs_time": round(abs_t, 4), "delta_t": round(delta, 4),
            "current_half": 1 if abs_t < 45.0 else 2,
            "half_end_count": 0,  # filled in below if we cross seed half boundaries
            "event_id": tok_id, "event_name": name,
            "event_base": base.lower(),
            "event_outcome": (outcome.lower() if outcome else ""),
            "team_id": team_id, "team_name": _strip_prefix(_lookup(id_to_team, team_id)),
            "home_away": ha,
            "player_id": player_id, "player_name": _strip_prefix(_lookup(id_to_player, player_id)),
            "position_id": position_id, "position_name": _strip_prefix(_lookup(id_to_position, position_id)),
            "loc_x": round(float(loc[0]), 4), "loc_y": round(float(loc[1]), 4),
            "under_pressure": up, "possession_change": pc,
            "home_goals": hg, "away_goals": ag, "lead_trail": lt,
            "lineup_home_player_ids": _lineup_ids_str(lhpi, lhm),
            "lineup_away_player_ids": _lineup_ids_str(lapi, lam),
            "lineup_home_player_names": _lineup_names_str(lhpi, lhm, id_to_player),
            "lineup_away_player_names": _lineup_names_str(lapi, lam, id_to_player),
        })
        step_counter += 1

    # Re-derive half_end_count cumulatively for seed rows.
    he_count = 0
    for row in trace:
        if row["event_base"] == "half_end":
            he_count += 1
        row["half_end_count"] = he_count

    # ── Set up the single-slot rollout buffers ───────────────────────────
    s0 = pm.initial_state
    slot = SlotState(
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

    def _seed_buf(attr):
        return init_buffer(
            torch.stack([getattr(pm, attr)[-seed_len:]]).to(device),
            model.config.block_size,
        )

    tok_buf     = _seed_buf("seed_tokens")
    team_buf    = _seed_buf("seed_team_ids")
    tseason_buf = _seed_buf("seed_team_season_ids")
    ha_buf      = _seed_buf("seed_home_away_ids")
    player_buf  = _seed_buf("seed_player_ids")
    pos_buf     = _seed_buf("seed_position_ids")
    loc_buf     = _seed_buf("seed_loc_xy")
    abstime_buf = _seed_buf("seed_abs_time")
    dt_buf      = _seed_buf("seed_delta_t")
    hg_buf      = _seed_buf("seed_home_goals")
    ag_buf      = _seed_buf("seed_away_goals")
    lt_buf      = _seed_buf("seed_lead_trail")
    up_buf      = _seed_buf("seed_under_pressure")
    pc_buf      = _seed_buf("seed_possession_change")
    lhpi_buf    = _seed_buf("seed_lineup_home_player_ids")
    lapi_buf    = _seed_buf("seed_lineup_away_player_ids")
    lhm_buf     = _seed_buf("seed_lineup_home_mask")
    lam_buf     = _seed_buf("seed_lineup_away_mask")
    atid_buf    = torch.stack([pm.active_team_ids]).to(device)

    cur_len = seed_len
    block_size = model.config.block_size
    use_amp = device.type == "cuda"
    autocast_ctx = torch.autocast(device_type=device.type, dtype=torch.bfloat16) if use_amp else nullcontext()
    midfield = torch.tensor([LOC_X_MAX / 2.0, LOC_Y_MAX / 2.0], dtype=torch.float32)

    def _append_state_to_buffers(tok_id: int, delta_t_val: float) -> None:
        """Push the current slot.state (and lineups) into the per-position buffers."""
        nonlocal cur_len
        tok_t  = torch.tensor([tok_id], device=device, dtype=torch.long)
        zero_f = torch.zeros(1, device=device, dtype=torch.float32)
        zero_l = torch.zeros(1, device=device, dtype=torch.long)
        row_t  = torch.tensor([0], device=device, dtype=torch.long)
        loc_t  = slot.state.last_loc_xy.unsqueeze(0).to(device)
        lhpi_t = slot.current_lineup_home_player_ids.unsqueeze(0).to(device)
        lapi_t = slot.current_lineup_away_player_ids.unsqueeze(0).to(device)
        lhm_t  = slot.current_lineup_home_mask.unsqueeze(0).to(device)
        lam_t  = slot.current_lineup_away_mask.unsqueeze(0).to(device)

        append_feature(tok_buf,     row_t, tok_t,                                                                 cur_len, block_size)
        append_feature(team_buf,    row_t, torch.tensor([slot.state.last_team],      device=device, dtype=torch.long), cur_len, block_size)
        append_feature(tseason_buf, row_t, zero_l,                                                                cur_len, block_size)
        append_feature(ha_buf,      row_t, torch.tensor([slot.state.last_home_away], device=device, dtype=torch.long), cur_len, block_size)
        append_feature(player_buf,  row_t, torch.tensor([slot.state.last_player],    device=device, dtype=torch.long), cur_len, block_size)
        append_feature(pos_buf,     row_t, torch.tensor([slot.state.last_position],  device=device, dtype=torch.long), cur_len, block_size)
        append_feature(loc_buf,     row_t, loc_t,                                                                 cur_len, block_size)
        append_feature(abstime_buf, row_t, torch.tensor([slot.state.abs_time_current], device=device, dtype=torch.float32), cur_len, block_size)
        append_feature(dt_buf,      row_t, torch.tensor([delta_t_val],                device=device, dtype=torch.float32), cur_len, block_size)
        append_feature(hg_buf,      row_t, torch.tensor([slot.state.home_goals],     device=device, dtype=torch.long), cur_len, block_size)
        append_feature(ag_buf,      row_t, torch.tensor([slot.state.away_goals],     device=device, dtype=torch.long), cur_len, block_size)
        append_feature(lt_buf,      row_t, zero_f,                                                                cur_len, block_size)
        append_feature(up_buf,      row_t, zero_f,                                                                cur_len, block_size)
        append_feature(pc_buf,      row_t, zero_f,                                                                cur_len, block_size)
        append_feature(lhpi_buf,    row_t, lhpi_t,                                                                cur_len, block_size)
        append_feature(lapi_buf,    row_t, lapi_t,                                                                cur_len, block_size)
        append_feature(lhm_buf,     row_t, lhm_t,                                                                 cur_len, block_size)
        append_feature(lam_buf,     row_t, lam_t,                                                                 cur_len, block_size)
        cur_len = min(cur_len + 1, block_size)

    def _emit_row(source: str, tok_id: int, name: str, base: str, outcome: Optional[str],
                  delta_t_val: float) -> None:
        nonlocal step_counter
        trace.append({
            "step": step_counter, "source": source,
            "abs_time": round(slot.state.abs_time_current, 4),
            "delta_t": round(delta_t_val, 4),
            "current_half": slot.state.current_half,
            "half_end_count": slot.state.half_end_count,
            "event_id": tok_id, "event_name": name,
            "event_base": base, "event_outcome": (outcome or ""),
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
            "lead_trail": 0.0,  # not separately tracked post-seed in the slot
            "lineup_home_player_ids": _lineup_ids_str(slot.current_lineup_home_player_ids,
                                                     slot.current_lineup_home_mask),
            "lineup_away_player_ids": _lineup_ids_str(slot.current_lineup_away_player_ids,
                                                     slot.current_lineup_away_mask),
            "lineup_home_player_names": _lineup_names_str(slot.current_lineup_home_player_ids,
                                                          slot.current_lineup_home_mask, id_to_player),
            "lineup_away_player_names": _lineup_names_str(slot.current_lineup_away_player_ids,
                                                          slot.current_lineup_away_mask, id_to_player),
        })
        step_counter += 1

    # ── Generation loop ──────────────────────────────────────────────────
    generated = 0
    rollout_start = time.time()
    while generated < args.num_events:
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
                for tok_id, base in boundary_sequence:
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
                    _emit_row("heuristic", tok_id, name, base, None, 0.0)
                    _append_state_to_buffers(tok_id, 0.0)
                    generated += 1
                    if generated >= args.num_events:
                        break
                if slot.state.half_end_count >= 4:
                    print(f"[final-whistle] after {generated} generated events.")
                    break
                continue

        if generated >= args.num_events:
            break

        # Model step ───────────────────────────────────────────────────────
        aidx = torch.tensor([0], device=device, dtype=torch.long)
        it       = tok_buf.index_select(0,     aidx)[:, :cur_len]
        i_team   = team_buf.index_select(0,    aidx)[:, :cur_len] if "team"   in discrete_in else None
        i_tseas  = tseason_buf.index_select(0, aidx)[:, :cur_len] if use_team_season else None
        i_ha     = ha_buf.index_select(0,      aidx)[:, :cur_len] if ("team" in discrete_in or need_lineup) else None
        i_player = player_buf.index_select(0,  aidx)[:, :cur_len] if "player" in discrete_in else None
        i_loc    = loc_buf.index_select(0,     aidx)[:, :cur_len]
        i_abs    = abstime_buf.index_select(0, aidx)[:, :cur_len]
        i_dt     = dt_buf.index_select(0,      aidx)[:, :cur_len]
        i_hg     = hg_buf.index_select(0,      aidx)[:, :cur_len].float()
        i_ag     = ag_buf.index_select(0,      aidx)[:, :cur_len].float()
        i_lt     = lt_buf.index_select(0,      aidx)[:, :cur_len].float()
        i_up     = up_buf.index_select(0,      aidx)[:, :cur_len].float()
        i_pc     = pc_buf.index_select(0,      aidx)[:, :cur_len].float()
        i_lhpi   = lhpi_buf.index_select(0,    aidx)[:, :cur_len] if need_lineup else None
        i_lapi   = lapi_buf.index_select(0,    aidx)[:, :cur_len] if need_lineup else None
        i_lhm    = lhm_buf.index_select(0,     aidx)[:, :cur_len] if need_lineup else None
        i_lam    = lam_buf.index_select(0,     aidx)[:, :cur_len] if need_lineup else None
        i_atid   = atid_buf.index_select(0,    aidx)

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
            masked_logits = apply_structural_masks(
                logits, mask_ids, []
            ) if mask_ids else logits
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
        _emit_row("generated", eid, event_name, base, outcome, next_dt)
        _append_state_to_buffers(eid, next_dt)
        generated += 1

    rollout_seconds = time.time() - rollout_start
    print(f"Done. generated={generated} events in {rollout_seconds:.1f}s "
          f"(abs_time at stop={slot.state.abs_time_current:.2f}m, "
          f"score {slot.state.home_goals}-{slot.state.away_goals})")

    # ── Write CSV ──────────────────────────────────────────────────────
    with out_file.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        w.writeheader()
        for row in trace:
            w.writerow(row)
    print(f"Wrote {len(trace)} rows → {out_file}")

    summary = {
        "checkpoint": str(ckpt_path),
        "match_idx": match_idx,
        "match_id": match_id_str,
        "home_team": home_team_name,
        "away_team": away_team_name,
        "event_index": int(args.event_index),
        "seed_len": int(seed_len),
        "num_events_target": int(args.num_events),
        "num_events_generated": int(generated),
        "total_rows": len(trace),
        "final_score": [slot.state.home_goals, slot.state.away_goals],
        "final_abs_time": round(slot.state.abs_time_current, 3),
        "final_half_end_count": slot.state.half_end_count,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "heuristic_enabled": not args.no_half_end_heuristic,
        "rollout_seconds": round(rollout_seconds, 2),
        "csv": str(out_file),
    }
    summary_path = out_file.with_suffix(".summary.json")
    with summary_path.open("w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"Summary → {summary_path}")


if __name__ == "__main__":
    main()
