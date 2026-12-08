"""Simulate a structured football season using the simplified half-end-heuristic engine.

What's preserved from the old simulate_season.py:
  - Season fixture loading (raw matches.json → SeasonFixture, joined to dataset index).
  - Per-match red-card actual count from raw events JSON.
  - Comparison CSV (actual vs simulated home/away goals, events, time, red cards).

What's new: the entire generation engine is the one from
goal_experiments_simplified.py. The heuristic owns half-boundary timing; the
model never samples half_end / half_start tokens.

Usage:
    python simulate_season.py \
        --config config/no_curriculum.py \
        --checkpoint out/statsbomb_full/ckpt_best.pt \
        --league "England - Premier League" \
        --season 2024_2025 \
        --out_file out/season_simulation/season_results.csv \
        --rollouts_per_game 1 \
        --active_batch_size 256
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import random
import runpy
import sys
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from data.statsbomb_dataset import StatsBombMatchDataset

# Import the simplified simulation engine wholesale. This keeps a single source
# of truth for the rollout logic; we only override match selection + tracking.
from goal_experiments_simplified import (
    LOC_X_MAX, LOC_Y_MAX,
    ADMIN_BASES, GOAL_BASES,
    SimulationState, PreparedMatch, SlotState, ProgressLogger,
    parse_fused_event_token, is_goal_event, is_kickoff_event,
    normalize_team_name, normalize_season_token,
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

DEFAULT_CHECKPOINT_PATH = "out/statsbomb_full/ckpt_best.pt"
DEFAULT_META_PATH = "data/processed_fused/meta_statsbomb_entity_active_spatial.pkl"
DEFAULT_INDEX_PATH = "data/processed_fused/statsbomb_entity_active_spatial_index.json"
DEFAULT_RAW_DATA_DIR = "data/raw"
DEFAULT_LEAGUE = "England - Premier League"
DEFAULT_SEASON = "2024_2025"
DEFAULT_OUT_FILE = "out/season_simulation/season_results.csv"
DEFAULT_CONTEXT_EVENTS = 100


# ── Season-specific data ────────────────────────────────────────────────────

@dataclass
class SeasonFixture:
    match_id: str
    match_week: int
    home_team: str
    away_team: str
    home_score_actual: int
    away_score_actual: int
    total_events_actual: int
    total_time_actual: float
    red_card_actual: int
    dataset_match_idx: int


@dataclass
class SeasonSlot:
    """Per-rollout state augmenting goal_experiments_simplified.SlotState
    with season tracking (the fixture link and live red-card count)."""
    slot: SlotState
    fixture: SeasonFixture
    simulation_id: int
    red_card_count: int = 0


def is_red_card_token(token_name: str) -> bool:
    _, outcome = parse_fused_event_token(token_name)
    return outcome is not None and "red_card" in outcome.lower()


def _count_red_cards_from_raw_events(raw_data_dir: str, league: str, season: str, match_id: str) -> int:
    event_path = Path(raw_data_dir) / league / season / "events" / f"{match_id}.json"
    if not event_path.exists():
        return 0
    try:
        with event_path.open(encoding="utf-8") as fh:
            events = json.load(fh)
    except Exception:
        return 0
    count = 0
    for ev in events:
        event_type = ev.get("type", {}).get("name", "")
        if event_type in ("Bad Behaviour", "Foul Committed"):
            section = ev.get("bad_behaviour") if event_type == "Bad Behaviour" else ev.get("foul_committed", {})
            card_name = (section or {}).get("card", {}).get("name", "")
            if card_name in ("Red Card", "Second Yellow"):
                count += 1
    return count


def load_season_fixtures(
    raw_data_dir: str,
    league: str,
    season: str,
    dataset: StatsBombMatchDataset,
    raw_league_name: str | None = None,
) -> List[SeasonFixture]:
    
    raw_league = raw_league_name if raw_league_name else league
    matches_path = Path(raw_data_dir) / raw_league / season / "matches.json"
    
    if not matches_path.exists():
        raise FileNotFoundError(f"matches.json not found at {matches_path}")
    with matches_path.open(encoding="utf-8") as fh:
        raw_matches = json.load(fh)

    match_id_to_idx: Dict[str, int] = {}
    for idx, meta in enumerate(dataset.match_metadata or []):
        if not isinstance(meta, dict):
            continue
        if normalize_team_name(meta.get("league", "")) != normalize_team_name(league):
            continue
        if str(meta.get("season", "")).strip() != str(season).strip():
            continue
        mid = str(meta.get("match_id", "")).strip()
        if mid:
            match_id_to_idx[mid] = idx
    print(f"Found {len(match_id_to_idx)} processed matches for {league} {season}")

    fixtures: List[SeasonFixture] = []
    skipped = 0
    for m in raw_matches:
        match_id = str(m.get("match_id", "")).strip()
        if match_id not in match_id_to_idx:
            skipped += 1
            continue
        dataset_idx = match_id_to_idx[match_id]
        meta = dataset.match_metadata[dataset_idx]
        total_events_actual = int(meta.get("num_events", 0))
        total_time_actual = 0.0
        try:
            abs_time = dataset.get_abs_time(dataset_idx)
            if abs_time is not None and abs_time.numel() > 0:
                total_time_actual = float(abs_time[-1].item())
        except Exception:
            pass

        fixtures.append(SeasonFixture(
            match_id=match_id,
            match_week=int(m.get("match_week", 0)),
            home_team=m.get("home_team", {}).get("home_team_name", "Unknown"),
            away_team=m.get("away_team", {}).get("away_team_name", "Unknown"),
            home_score_actual=int(m.get("home_score", 0)),
            away_score_actual=int(m.get("away_score", 0)),
            total_events_actual=total_events_actual,
            total_time_actual=total_time_actual,
            red_card_actual=_count_red_cards_from_raw_events(raw_data_dir, league, season, match_id),
            dataset_match_idx=dataset_idx,
        ))

    fixtures.sort(key=lambda f: (f.match_week, f.home_team))
    print(f"Loaded {len(fixtures)} fixtures (skipped {skipped} not in processed index)")
    return fixtures


# ── Team-season embedding patch ────────────────────────────────────────────
#
# The team_season_embed table is a Cartesian product of (team_vocab_id ×
# season) — 4113 rows, most of which are never touched by training (they
# stay at nn.init.zeros_). When we simulate 2024-25 on a checkpoint that
# never saw 2024-25 for the target league (e.g. the holdout-slow-ramp
# finetune), every 2024-25 row for those teams is at zero norm — the
# season context provided to the model at inference time is essentially
# a null signal, which distorts everything downstream.
#
# The fix: identify rows whose L2 norm is below a threshold (untrained),
# find each team's most-recent OTHER season row with a trained norm, and
# copy that embedding into the target row. Done IN PLACE so no changes
# to PreparedMatch.team_season_lookup or team_season_id ids are needed.


def _default_team_season_mapping_path(meta_path: str | Path) -> Path:
    """Infer the mapping pkl from the meta path.

    ``.../meta_statsbomb_entity_active_spatial.pkl`` →
    ``.../statsbomb_entity_active_spatial_team_season_mapping.pkl``
    """
    meta_path = Path(meta_path)
    stem = meta_path.stem  # e.g. "meta_statsbomb_entity_active_spatial"
    if stem.startswith("meta_"):
        base = stem[len("meta_"):]
    else:
        base = stem
    return meta_path.parent / f"{base}_team_season_mapping.pkl"


def _build_team_to_seasons(
    index_path: str | Path,
    meta: Dict[str, Any],
) -> Dict[int, List[str]]:
    """From the index, build ``team_vocab_id -> [season_tokens, most recent first]``.

    The index stores StatsBomb source ids in ``home_team_id`` / ``away_team_id``.
    ``meta["teams"]["token_to_id"]`` keys look like ``"{sb_id}:{slug}"`` — parse
    the ``sb_id`` prefix out to build the ``sb_id -> vocab_id`` lookup once, then
    walk every match and record which seasons each vocab id appeared in.
    """
    tok2id = (meta.get("teams") or {}).get("token_to_id") or {}
    sb_to_vocab: Dict[int, int] = {}
    for tok, vid in tok2id.items():
        s = str(tok)
        if ":" not in s:
            continue
        prefix = s.split(":", 1)[0].strip()
        if prefix.isdigit():
            sb_to_vocab[int(prefix)] = int(vid)

    with open(index_path, "r", encoding="utf-8") as fh:
        idx_json = json.load(fh)
    matches = idx_json.get("matches", []) if isinstance(idx_json, dict) else idx_json

    seasons_by_team: Dict[int, set] = {}
    for m in matches:
        season = str(m.get("season", "")).strip()
        if not season:
            continue
        for k in ("home_team_id", "away_team_id"):
            sb = m.get(k)
            if sb is None:
                continue
            v = sb_to_vocab.get(int(sb))
            if v is None:
                continue
            seasons_by_team.setdefault(v, set()).add(season)

    return {tv: sorted(s, reverse=True) for tv, s in seasons_by_team.items()}


def patch_untrained_team_season_embeddings(
    model: torch.nn.Module,
    team_season_mapping_path: str | Path,
    season: str,
    index_path: str | Path,
    meta: Dict[str, Any],
) -> Dict[int, str]:
    """Fill team_season_embed rows the model couldn't have learned from data.

    Truth signal: whether a ``(team_vocab_id, target_season)`` pair ever
    appears in ``index_path``. All rows exist in the table (Cartesian
    product), and their norms are unreliable (initialization can look
    "trained"), so index-membership is the only defensible criterion.

    For each team:
      - if the target season appears in the index for that team → no-op.
      - else → find the team's most-recent season in the index and copy
        THAT (team, season)'s embedding row into the (team, target) row.

    Runs IN PLACE on ``model.team_season_embed.weight``. Returns
    ``team_vocab_id -> source_season_token`` for every row that was
    patched.
    """
    if not hasattr(model, "team_season_embed") or model.team_season_embed is None:
        print("[patch_ts] model has no team_season_embed — nothing to patch.")
        return {}
    with open(team_season_mapping_path, "rb") as fh:
        payload = pickle.load(fh)
    rows = payload.get("rows", [])
    if not rows:
        print(f"[patch_ts] no rows in {team_season_mapping_path} — nothing to patch.")
        return {}

    # (team_vocab_id, season_token) -> team_season_id (row in the embed table).
    ts_id_by_pair: Dict[Tuple[int, str], int] = {}
    for r in rows:
        tv = int(r.get("team_vocab_id", -1))
        st = str(r.get("season_token", ""))
        ts_id = int(r.get("team_season_id", -1))
        if tv <= 1 or ts_id <= 0 or not st or st == "<UNK_SEASON>":
            continue
        ts_id_by_pair[(tv, st)] = ts_id

    team_to_seasons = _build_team_to_seasons(index_path, meta)

    w = model.team_season_embed.weight.data
    device = w.device
    n_rows = int(w.shape[0])

    patched: Dict[int, str] = {}
    in_index = 0                # target season present in index → no patch needed
    no_source = 0               # team appears in NO seasons in the index
    no_mapping_target = 0       # no (team, target) row in the mapping pkl
    no_mapping_source = 0       # no (team, source_season) row in the mapping pkl

    # Iterate over teams that have any (team, target) row in the mapping —
    # this is the universe of rows that COULD be patched. Teams not in the
    # mapping have no team_season_embed row for target_season to write to.
    teams_with_target_row = [tv for (tv, st) in ts_id_by_pair.keys() if st == season]

    with torch.no_grad():
        for tv in teams_with_target_row:
            target_id = ts_id_by_pair[(tv, season)]
            if not (0 <= target_id < n_rows):
                continue

            index_seasons = team_to_seasons.get(tv, [])
            if season in index_seasons:
                in_index += 1
                continue

            if not index_seasons:
                no_source += 1
                continue

            # index_seasons is sorted descending; pick the first that has a
            # (team, season) mapping row within the embed-table range.
            source_id: Optional[int] = None
            source_season: Optional[str] = None
            for st in index_seasons:
                sid = ts_id_by_pair.get((tv, st))
                if sid is None:
                    continue
                if not (0 <= sid < n_rows):
                    continue
                source_id = sid
                source_season = st
                break

            if source_id is None:
                no_mapping_source += 1
                continue

            w[target_id] = w[source_id].to(device=device, dtype=w.dtype).clone()
            patched[tv] = source_season

    # Any teams in the mapping.pkl but not in ts_id_by_pair for target?
    all_teams_in_mapping = {tv for (tv, _) in ts_id_by_pair.keys()}
    no_mapping_target = len(all_teams_in_mapping) - len(teams_with_target_row)

    print(f"[patch_ts] target_season={season!r}  index={Path(index_path).name}")
    print(f"[patch_ts]   in-index for target (no-op): {in_index}")
    print(f"[patch_ts]   patched (row filled from prior season): {len(patched)}")
    if patched:
        for tv, st in sorted(patched.items())[:10]:
            print(f"[patch_ts]     tv={tv:3d} ← source_season={st!r}")
        if len(patched) > 10:
            print(f"[patch_ts]     ... {len(patched) - 10} more.")
    if no_source:
        print(f"[patch_ts]   skipped (team not in index at all): {no_source}")
    if no_mapping_source:
        print(f"[patch_ts]   skipped (no mapping row for any source season): {no_mapping_source}")
    if no_mapping_target:
        print(f"[patch_ts]   skipped (no mapping row for target season): {no_mapping_target}")
    return patched


# ── Args ────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Season-structured simulation using the half-end-heuristic engine.")
    p.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT_PATH)
    p.add_argument("--config", type=str, default=None)
    p.add_argument("--meta_path", type=str, default=None)
    p.add_argument("--index_path", type=str, default=None)
    p.add_argument("--team_season_mapping_path", type=str, default=None,
                   help="Path to team-season mapping pkl. If not provided, inferred from meta_path "
                        "(strip 'meta_' prefix + '_team_season_mapping.pkl').")
    p.add_argument("--synthetic_patch", action="store_true",
                   help="Patch team_season_embed rows the model couldn't have learned from data. "
                        "Truth signal is index membership: rows for (team, target_season) pairs "
                        "not present in --full_index_path are filled from the team's most-recent "
                        "in-index season. Only meaningful when the target season was excluded from "
                        "training (holdout runs). Default: OFF.")
    p.add_argument("--full_index_path", type=str, default=None,
                   help="Path to full (unfiltered) index for fixture loading. If provided, the "
                        "dataset is instantiated from this index instead of --index_path — use "
                        "when simulating held-out seasons with a model whose training index "
                        "excluded them. Defaults to --index_path.")
    p.add_argument("--raw_data_dir", type=str, default=DEFAULT_RAW_DATA_DIR)
    p.add_argument("--league", type=str, default=DEFAULT_LEAGUE)
    p.add_argument("--season", type=str, default=DEFAULT_SEASON)
    p.add_argument("--out_file", type=str, default=DEFAULT_OUT_FILE)
    p.add_argument("--context_events", type=int, default=DEFAULT_CONTEXT_EVENTS)
    p.add_argument("--rollouts_per_game", type=int, default=1)
    p.add_argument("--active_batch_size", type=int, default=256)
    p.add_argument("--max_events", type=int, default=20000)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top_k", type=int, default=None)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--allow_tf32", action="store_true")
    p.add_argument("--raw_league_name", type=str, default=None, help="League folder name in raw data dir if different from --league. Defaults to --league value.")
    return p.parse_args()


# ── Main orchestration ──────────────────────────────────────────────────────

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

    meta_path = _pick(args.meta_path, "meta_path", DEFAULT_META_PATH)
    index_path = _pick(args.index_path, "index_path", DEFAULT_INDEX_PATH)
    # For fixture loading we want visibility over ALL processed matches,
    # even ones the model's training filter excluded (holdout runs). The
    # dataset is only used at inference time — the training filter does
    # not affect on-disk shards, so loading from the full index is safe
    # and does not require a second dataset instance (dataset_match_idx
    # is only meaningful within one dataset object; see load_season_fixtures).
    effective_index_path = args.full_index_path if args.full_index_path else index_path
    out_file = Path(args.out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)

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

    print(f"Loading dataset (index={effective_index_path})")
    if args.full_index_path and args.full_index_path != index_path:
        print(f"  training-time index_path was {index_path!r}, "
              f"overriding with --full_index_path for fixture visibility.")
    dataset = StatsBombMatchDataset(
        data_path=None,
        meta_path=meta_path,
        index_path=effective_index_path,
        map_location="cpu",
        include_optional_features=include_optional,
    )
    print(f"[diag] dataset has {len(dataset.match_metadata)} matches in index")
    print(f"[diag] first 3 match leagues: "
          f"{[m.get('league') for m in dataset.match_metadata[:3]]}")
    print(f"[diag] looking for league={args.league!r} season={args.season!r}")

    # Patch untrained team_season_embed rows for the target season.
    # Gated on --synthetic_patch: only holdout runs (where target_season
    # was excluded from training) need this. Best-model runs leave the
    # trained rows untouched.
    if args.synthetic_patch and use_team_season:
        ts_map_path = Path(args.team_season_mapping_path) if args.team_season_mapping_path \
                      else _default_team_season_mapping_path(meta_path)
        if ts_map_path.exists():
            patch_untrained_team_season_embeddings(
                model, ts_map_path, args.season,
                index_path=effective_index_path,
                meta=dataset.meta,
            )
        else:
            print(f"[patch_ts] mapping pkl not found at {ts_map_path} — "
                  f"promoted / held-out teams will use zero (UNK) team_season embeddings.")
    elif use_team_season:
        print("[patch_ts] --synthetic_patch not set; using team_season_embed rows as trained.")

    fixtures = load_season_fixtures(args.raw_data_dir, args.league, args.season, dataset, args.raw_league_name)
    if not fixtures:
        print("No fixtures to simulate — exiting.")
        return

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
    boundary_sequence: List[Tuple[int, str]] = [
        (half_end_ids[0],   "half_end"),
        (half_end_ids[0],   "half_end"),
        (half_start_ids[0], "half_start"),
        (half_start_ids[0], "half_start"),
    ]

    # ── Prepare matches ────────────────────────────────────────────────────
    print(f"Preparing {len(fixtures)} fixtures, {args.rollouts_per_game} rollouts each")
    prepared: List[PreparedMatch] = []
    fixture_by_prep_idx: Dict[int, SeasonFixture] = {}
    tasks_by_seed: Dict[int, List[Tuple[int, int]]] = {}
    prog = ProgressLogger(total=len(fixtures), label="prepare")
    for i, fx in enumerate(fixtures, 1):
        pm = prepare_match(
            dataset, fx.dataset_match_idx, args.context_events,
            cont_feature_order, use_team_season, need_lineup,
            model.config.block_size,
        )
        if pm is not None:
            pidx = len(prepared)
            prepared.append(pm)
            fixture_by_prep_idx[pidx] = fx
            sl = min(pm.seed_len, model.config.block_size)
            tasks_by_seed.setdefault(sl, [])
            for sim in range(args.rollouts_per_game):
                tasks_by_seed[sl].append((pidx, sim + 1))
        prog.update(i)
    print(f"Prepared {len(prepared)} matches")

    use_amp = device.type == "cuda"
    autocast_ctx = torch.autocast(device_type=device.type, dtype=torch.bfloat16) if use_amp else nullcontext()
    midfield = torch.tensor([LOC_X_MAX / 2.0, LOC_Y_MAX / 2.0], dtype=torch.float32)

    results: List[Dict[str, Any]] = []
    stop_counts: Dict[str, int] = {}
    total_events = 0
    rollout_start = time.time()
    rollout_prog = ProgressLogger(total=len(prepared) * args.rollouts_per_game, label="rollouts")
    completed_rollouts = 0

    def record_result(season_slot: "SeasonSlot", stopped_reason: str) -> None:
        nonlocal completed_rollouts
        s = season_slot.slot
        fx = season_slot.fixture
        results.append({
            "match_week": fx.match_week,
            "home_team": fx.home_team,
            "away_team": fx.away_team,
            "match_id": fx.match_id,
            "simulation_id": season_slot.simulation_id,
            "home_score_actual": fx.home_score_actual,
            "away_score_actual": fx.away_score_actual,
            "home_score_simulated": s.state.home_goals,
            "away_score_simulated": s.state.away_goals,
            "total_events_actual": fx.total_events_actual,
            "total_events_simulated": s.generated_events,
            "total_time_actual": round(fx.total_time_actual, 3),
            "total_time_simulated": round(s.state.abs_time_current, 3),
            "red_card_actual": fx.red_card_actual,
            "red_card_simulated": season_slot.red_card_count,
            "half_end_count": s.state.half_end_count,
            "stopped_reason": stopped_reason,
            "goal_events_total": sum(s.goal_event_counts.values()),
            "shot_goal_events": s.goal_event_counts.get("shot__goal", 0),
            "shot_penalty_goal_events": s.goal_event_counts.get("shot_penalty__goal", 0),
        })
        stop_counts[stopped_reason] = stop_counts.get(stopped_reason, 0) + 1
        completed_rollouts += 1
        rollout_prog.update(completed_rollouts)

    # ── Rollouts (chunked by seed length, batched by active_batch_size) ────
    for seed_len, group in sorted(tasks_by_seed.items()):
        for chunk_start in range(0, len(group), args.active_batch_size):
            chunk = group[chunk_start: chunk_start + args.active_batch_size]
            B = len(chunk)

            def _sbuf(attr):
                return init_buffer(
                    torch.stack([getattr(prepared[pi], attr)[-seed_len:] for pi, _ in chunk]).to(device),
                    model.config.block_size,
                )

            tok_buf     = _sbuf("seed_tokens")
            team_buf    = _sbuf("seed_team_ids")
            tseason_buf = _sbuf("seed_team_season_ids")
            ha_buf      = _sbuf("seed_home_away_ids")
            player_buf  = _sbuf("seed_player_ids")
            pos_buf     = _sbuf("seed_position_ids")
            loc_buf     = _sbuf("seed_loc_xy")
            abstime_buf = _sbuf("seed_abs_time")
            dt_buf      = _sbuf("seed_delta_t")
            hg_buf      = _sbuf("seed_home_goals")
            ag_buf      = _sbuf("seed_away_goals")
            lt_buf      = _sbuf("seed_lead_trail")
            up_buf      = _sbuf("seed_under_pressure")
            pc_buf      = _sbuf("seed_possession_change")
            lhpi_buf    = _sbuf("seed_lineup_home_player_ids")
            lapi_buf    = _sbuf("seed_lineup_away_player_ids")
            lhm_buf     = _sbuf("seed_lineup_home_mask")
            lam_buf     = _sbuf("seed_lineup_away_mask")
            atid_buf    = torch.stack([prepared[pi].active_team_ids for pi, _ in chunk]).to(device)

            season_slots: List[SeasonSlot] = []
            for pi, sim_id in chunk:
                pm = prepared[pi]
                s0 = pm.initial_state
                base_slot = SlotState(
                    prepared_match=pm,
                    simulation_id=sim_id,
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
                season_slots.append(SeasonSlot(
                    slot=base_slot,
                    fixture=fixture_by_prep_idx[pi],
                    simulation_id=sim_id,
                ))

            alive = torch.ones(B, dtype=torch.bool, device=device)
            cur_len = seed_len
            block_size = model.config.block_size

            while bool(alive.any()):
                aidx = torch.nonzero(alive, as_tuple=False).view(-1)
                active_season_slots = [season_slots[int(i)] for i in aidx]
                active_slots = [ss.slot for ss in active_season_slots]

                # ── Heuristic-driven half-boundary injection ────────────────
                for li, ss in enumerate(active_season_slots):
                    slot = ss.slot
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

                    row_idx = int(aidx[li].item())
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
                        slot.generated_events += 1
                        total_events += 1

                        tok_t  = torch.tensor([tok_id],                       device=device, dtype=torch.long)
                        zero_f = torch.zeros(1,                                device=device, dtype=torch.float32)
                        zero_l = torch.zeros(1,                                device=device, dtype=torch.long)
                        loc_t  = slot.state.last_loc_xy.unsqueeze(0).to(device)
                        lhpi_t = slot.current_lineup_home_player_ids.unsqueeze(0).to(device)
                        lapi_t = slot.current_lineup_away_player_ids.unsqueeze(0).to(device)
                        lhm_t  = slot.current_lineup_home_mask.unsqueeze(0).to(device)
                        lam_t  = slot.current_lineup_away_mask.unsqueeze(0).to(device)
                        row_t  = torch.tensor([row_idx], device=device, dtype=torch.long)

                        append_feature(tok_buf,     row_t, tok_t,                                                                 cur_len, block_size)
                        append_feature(team_buf,    row_t, torch.tensor([slot.state.last_team],      device=device, dtype=torch.long), cur_len, block_size)
                        append_feature(tseason_buf, row_t, zero_l,                                                                cur_len, block_size)
                        append_feature(ha_buf,      row_t, torch.tensor([slot.state.last_home_away], device=device, dtype=torch.long), cur_len, block_size)
                        append_feature(player_buf,  row_t, torch.tensor([slot.state.last_player],    device=device, dtype=torch.long), cur_len, block_size)
                        append_feature(pos_buf,     row_t, torch.tensor([slot.state.last_position],  device=device, dtype=torch.long), cur_len, block_size)
                        append_feature(loc_buf,     row_t, loc_t,                                                                 cur_len, block_size)
                        append_feature(abstime_buf, row_t, torch.tensor([slot.state.abs_time_current], device=device, dtype=torch.float32), cur_len, block_size)
                        append_feature(dt_buf,      row_t, zero_f,                                                                cur_len, block_size)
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

                    if slot.state.half_end_count >= 4:
                        slot.stopped_reason = "final_whistle"
                        record_result(ss, "final_whistle")
                        pm = slot.prepared_match
                        print(
                            f"[done] {pm.match_id} sim={ss.simulation_id} wk={ss.fixture.match_week} "
                            f"{ss.fixture.home_team} {slot.state.home_goals}-{slot.state.away_goals} {ss.fixture.away_team} "
                            f"(actual {ss.fixture.home_score_actual}-{ss.fixture.away_score_actual}) "
                            f"abs_t={slot.state.abs_time_current:.1f}m events={slot.generated_events} reds={ss.red_card_count}"
                        )
                        alive[row_idx] = False

                if not bool(alive.any()):
                    break
                aidx = torch.nonzero(alive, as_tuple=False).view(-1)
                active_season_slots = [season_slots[int(i)] for i in aidx]
                active_slots = [ss.slot for ss in active_season_slots]

                # ── Model step ──────────────────────────────────────────────
                it        = tok_buf.index_select(0,     aidx)[:, :cur_len]
                i_team    = team_buf.index_select(0,    aidx)[:, :cur_len] if "team"   in discrete_in else None
                i_tseason = tseason_buf.index_select(0, aidx)[:, :cur_len] if use_team_season else None
                i_ha      = ha_buf.index_select(0,      aidx)[:, :cur_len] if ("team" in discrete_in or need_lineup) else None
                i_player  = player_buf.index_select(0,  aidx)[:, :cur_len] if "player" in discrete_in else None
                i_loc     = loc_buf.index_select(0,     aidx)[:, :cur_len]
                i_abs     = abstime_buf.index_select(0, aidx)[:, :cur_len]
                i_dt      = dt_buf.index_select(0,      aidx)[:, :cur_len]
                i_hg      = hg_buf.index_select(0,      aidx)[:, :cur_len].float()
                i_ag      = ag_buf.index_select(0,      aidx)[:, :cur_len].float()
                i_lt      = lt_buf.index_select(0,      aidx)[:, :cur_len].float()
                i_up      = up_buf.index_select(0,      aidx)[:, :cur_len].float()
                i_pc      = pc_buf.index_select(0,      aidx)[:, :cur_len].float()
                i_lhpi    = lhpi_buf.index_select(0,    aidx)[:, :cur_len] if need_lineup else None
                i_lapi    = lapi_buf.index_select(0,    aidx)[:, :cur_len] if need_lineup else None
                i_lhm     = lhm_buf.index_select(0,     aidx)[:, :cur_len] if need_lineup else None
                i_lam     = lam_buf.index_select(0,     aidx)[:, :cur_len] if need_lineup else None
                i_atid    = atid_buf.index_select(0,    aidx)

                cf = build_cont_features(
                    cont_feature_order, i_loc, i_abs, i_dt, i_hg, i_ag, i_lt, i_up, i_pc,
                    model.config.num_cont_features,
                )

                with torch.no_grad(), autocast_ctx:
                    hidden, logits = build_last_hidden_and_event_logits(
                        model, it, cf, i_abs, i_team, i_tseason, i_ha, i_player,
                        i_lhpi, i_lapi, i_lhm, i_lam,
                    )
                    masked_logits = apply_structural_masks(logits, half_end_ids, half_start_ids)
                    sampled = sample_logits(masked_logits, args.temperature, args.top_k)
                    aux = get_aux_predictions(model, hidden, sampled, i_atid)

                team_local = (
                    sample_logits(aux["team_logits"], args.temperature, args.top_k)
                    if aux["team_logits"] is not None else None
                )

                final_ids: List[int] = []
                n_team: List[int] = []; n_ha: List[int] = []; n_player: List[int] = []
                n_pos: List[int] = []; n_dt: List[float] = []; n_loc: List[torch.Tensor] = []
                n_up: List[float] = []; n_pc: List[float] = []
                n_hg: List[int] = []; n_ag: List[int] = []; n_lt: List[float] = []
                n_ts: List[int] = []
                n_lhpi: List[torch.Tensor] = []; n_lapi: List[torch.Tensor] = []
                n_lhm:  List[torch.Tensor] = []; n_lam:  List[torch.Tensor] = []
                stop_local: List[int] = []

                for li, ss in enumerate(active_season_slots):
                    slot = ss.slot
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
                    if is_red_card_token(event_name):
                        ss.red_card_count += 1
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
                        slot.stopped_reason = "max_events"
                        stop_local.append(li)
                        record_result(ss, "max_events")

                total_events += len(final_ids)

                ft = torch.tensor(final_ids, device=device, dtype=torch.long)
                append_feature(tok_buf,     aidx, ft,                                                            cur_len, block_size)
                append_feature(team_buf,    aidx, torch.tensor(n_team,   device=device, dtype=torch.long),       cur_len, block_size)
                append_feature(tseason_buf, aidx, torch.tensor(n_ts,     device=device, dtype=torch.long),       cur_len, block_size)
                append_feature(ha_buf,      aidx, torch.tensor(n_ha,     device=device, dtype=torch.long),       cur_len, block_size)
                append_feature(player_buf,  aidx, torch.tensor(n_player, device=device, dtype=torch.long),       cur_len, block_size)
                append_feature(pos_buf,     aidx, torch.tensor(n_pos,    device=device, dtype=torch.long),       cur_len, block_size)
                append_feature(loc_buf,     aidx, torch.stack([v.to(device) for v in n_loc]),                    cur_len, block_size)
                append_feature(abstime_buf, aidx, torch.tensor([ss.slot.state.abs_time_current for ss in active_season_slots], device=device, dtype=torch.float32), cur_len, block_size)
                append_feature(dt_buf,      aidx, torch.tensor(n_dt, device=device, dtype=torch.float32),        cur_len, block_size)
                append_feature(hg_buf,      aidx, torch.tensor(n_hg, device=device, dtype=torch.long),           cur_len, block_size)
                append_feature(ag_buf,      aidx, torch.tensor(n_ag, device=device, dtype=torch.long),           cur_len, block_size)
                append_feature(lt_buf,      aidx, torch.tensor(n_lt, device=device, dtype=torch.float32),        cur_len, block_size)
                append_feature(up_buf,      aidx, torch.tensor(n_up, device=device, dtype=torch.float32),        cur_len, block_size)
                append_feature(pc_buf,      aidx, torch.tensor(n_pc, device=device, dtype=torch.float32),        cur_len, block_size)
                append_feature(lhpi_buf,    aidx, torch.stack([v.to(device) for v in n_lhpi]),                   cur_len, block_size)
                append_feature(lapi_buf,    aidx, torch.stack([v.to(device) for v in n_lapi]),                   cur_len, block_size)
                append_feature(lhm_buf,     aidx, torch.stack([v.to(device) for v in n_lhm]),                    cur_len, block_size)
                append_feature(lam_buf,     aidx, torch.stack([v.to(device) for v in n_lam]),                    cur_len, block_size)

                cur_len = min(cur_len + 1, block_size)
                if stop_local:
                    stopped_global = aidx[torch.tensor(stop_local, device=device, dtype=torch.long)]
                    alive[stopped_global] = False

            # Capture any never-terminated slots in this chunk.
            for ss in season_slots:
                if ss.slot.stopped_reason is None:
                    ss.slot.stopped_reason = "incomplete"
                    record_result(ss, "incomplete")

    rollout_seconds = time.time() - rollout_start
    rollout_prog.finish()

    # ── Write outputs ──────────────────────────────────────────────────────
    fields = [
        "match_week", "home_team", "away_team", "match_id", "simulation_id",
        "home_score_actual", "away_score_actual",
        "home_score_simulated", "away_score_simulated",
        "total_events_actual", "total_events_simulated",
        "total_time_actual", "total_time_simulated",
        "red_card_actual", "red_card_simulated",
        "half_end_count", "stopped_reason",
        "goal_events_total", "shot_goal_events", "shot_penalty_goal_events",
    ]
    results.sort(key=lambda r: (r["match_week"], r["home_team"], r["simulation_id"]))
    with out_file.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for row in results:
            w.writerow(row)

    summary_path = out_file.with_suffix(".summary.json")
    summary = {
        "checkpoint": str(ckpt_path),
        "league": args.league,
        "season": args.season,
        "num_fixtures": len(fixtures),
        "num_prepared": len(prepared),
        "rollouts_per_game": args.rollouts_per_game,
        "context_events": args.context_events,
        "max_events": args.max_events,
        "temperature": args.temperature,
        "total_generated_events": int(total_events),
        "rollout_seconds": round(rollout_seconds, 2),
        "events_per_second": round(total_events / max(rollout_seconds, 1e-9), 1),
        "stop_reason_counts": stop_counts,
        "season_results_csv": str(out_file),
    }
    with summary_path.open("w") as fh:
        json.dump(summary, fh, indent=2)

    print(f"\nDone. {len(results)} rollouts, {total_events} events in {rollout_seconds:.1f}s")
    print(f"Stop reasons: {stop_counts}")
    print(f"Output CSV:    {out_file}")
    print(f"Output summary: {summary_path}")


if __name__ == "__main__":
    main()
