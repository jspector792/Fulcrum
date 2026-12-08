#!/usr/bin/env python
"""
Utility for transforming raw StatsBomb event JSON files into a processed,
match-level dataset and accompanying vocabularies ready for PyTorch.

Outputs
-------
- data/processed_fused/statsbomb_shards/     : directory of sharded torch tensors
- data/processed_fused/statsbomb_index.json  : lightweight manifest describing shards
- data/processed_fused/meta_statsbomb.pkl    : pickle with vocab lookups and schema

Usage
-----
python data/prepare_statsbomb.py \
    --raw-root data/raw \
    --output-dir data/processed_fused
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import pickle
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

FIELD_LENGTH = 120.0
FIELD_WIDTH = 80.0
UNKNOWN_TOKEN = "<UNK>"
GAME_TOKEN = "game"

# Fused event tokens with <1000 occurrences (from local histogram snapshot).
# These are collapsed to "{base}__<unk>" during preprocessing to stabilize vocab.
RARE_FUSED_EVENTS_TO_UNK = {
    "goal_keeper__lost_in_play",
    "goal_keeper__lost_out",
    "goal_keeper__success_in_play",
    "goal_keeper__success_out",
    "goal_keeper__won",
    "pass_corner__injury_clearance",
    "pass_corner__pass_offside",
    "pass_freekick__injury_clearance",
    "shot_penalty__off_t",
    "shot_penalty__post",
    "shot_penalty__saved",
    "shot_penalty__saved_to_post",
    "shot_penalty__wayward",
}
FUSED_EVENT_RENAMES = {
    "own_goal_against__<unk>": "own_goal",
    "own_goal_for__<unk>": "own_goal",
    "shot__saved_off_target": "shot__saved",
    "shot__saved_to_post": "shot__saved",
    "bad_behaviour__second_yellow": "bad_behaviour__red_card",
    "goal_keeper__in_play_danger": "goal_keeper__in_play",
    "goal_keeper__in_play_safe": "goal_keeper__in_play",
    "goal_keeper__punched_out": "goal_keeper__touched_out",
    "goal_keeper__touched_in": "goal_keeper__no_touch",
    "goal_keeper__collected_twice": "goal_keeper__success",
    "goal_keeper__saved_twice": "goal_keeper__success",
    "goal_keeper__fail": "goal_keeper__<unk>",
}
GAME_EVENT_TYPES = {"Half Start", "Half End", "Referee Ball Drop"}
PASS_LENGTH_SHORT_THRESHOLD = 35.0
PASS_SIDE_ANGLE_TOLERANCE = math.pi / 16.0
DEFAULT_MAX_SHARD_SIZE_MB = 1024
INDEX_SCHEMA_VERSION = 15  # Bumped: optional active-lineup and sparse spatial context features
PERIOD_START_MINUTES = {
    1: 0.0,
    2: 45.0,
    3: 90.0,
    4: 105.0,
    5: 120.0,
}
RED_CARD_EVENTS = {"red card", "second yellow", "second_yellow"}
DEFAULT_MAX_VISIBLE_SPATIAL_PLAYERS = 11


def parse_timestamp_to_minutes(timestamp: Optional[str]) -> Optional[float]:
    if not timestamp or not isinstance(timestamp, str):
        return None
    parts = timestamp.split(":")
    if len(parts) == 3:
        hours_str, minutes_str, seconds_str = parts
    elif len(parts) == 2:
        hours_str = "0"
        minutes_str, seconds_str = parts
    else:
        return None
    try:
        hours = float(hours_str)
        minutes = float(minutes_str)
        seconds = float(seconds_str)
    except ValueError:
        return None
    return hours * 60.0 + minutes + seconds / 60.0


def compute_absolute_time(period: int, timestamp: Optional[str]) -> Optional[float]:
    """
    Compute absolute match time in minutes (not half-relative).
    
    Args:
        period: StatsBomb period number (1=first half, 2=second half, 3+=extra time)
        timestamp: StatsBomb timestamp string (HH:MM:SS.sss), relative to period
    
    Returns:
        Absolute time in minutes from start of match
    """
    timestamp_minutes = parse_timestamp_to_minutes(timestamp)
    if timestamp_minutes is not None:
        offset = PERIOD_START_MINUTES.get(period, 0.0)
        return offset + timestamp_minutes
    return None


def compute_delta_t(current_time: float, prev_time: Optional[float]) -> float:
    """
    Compute delta-t from absolute timestamps.
    
    Args:
        current_time: Current event's absolute time in minutes
        prev_time: Previous event's absolute time in minutes
    
    Returns:
        Delta-t in minutes
    """
    if prev_time is None:
        return 0.0
    return max(0.0, current_time - prev_time)


def configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.WARNING
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )


def slugify(value: Optional[str]) -> str:
    if not value:
        return UNKNOWN_TOKEN.lower()
    value = value.lower()
    for ch in [" ", "/", "-", "'", "(", ")"]:
        value = value.replace(ch, "_")
    while "__" in value:
        value = value.replace("__", "_")
    value = value.strip("_")
    if value == "unknown":
        return UNKNOWN_TOKEN.lower()
    return value


def bucket_pass_length(length: Optional[float]) -> Optional[str]:
    if length is None:
        return None
    try:
        length = float(length)
    except (TypeError, ValueError):
        return None
    return "short" if length < PASS_LENGTH_SHORT_THRESHOLD else "long"


def bucket_pass_direction(angle: Optional[float]) -> Optional[str]:
    if angle is None:
        return None
    try:
        angle = float(angle)
    except (TypeError, ValueError):
        return None
    # Side passes: near +/- pi/2 (90 degrees)
    if abs(abs(angle) - (math.pi / 2.0)) <= PASS_SIDE_ANGLE_TOLERANCE:
        return "side"
    cos_val = math.cos(angle)
    if cos_val > 0:
        return "forward"
    if cos_val < 0:
        return "backward"
    return "side"


def derive_event_token(event: Dict[str, Any]) -> str:
    event_type = event.get("type", {}).get("name")
    if not event_type:
        return slugify(None)
    
    event_type_normalized = slugify(event_type)
    
    if event_type == "Pass":
        pass_info = event.get("pass", {}) or {}
        pass_type = pass_info.get("type", {}).get("name", "")
        if pass_type == "Corner":
            return "pass_corner"
        elif pass_type == "Free Kick":
            return "pass_freekick"
        elif pass_type == "Throw-in":
            return "pass_throwin"
        else:
            return "pass"
    elif event_type == "Shot":
        shot_info = event.get("shot", {}) or {}
        shot_type = shot_info.get("type", {}).get("name", "")
        if shot_type == "Penalty":
            return "shot_penalty"
        else:
            return "shot"
    else:
        return event_type_normalized


def derive_fused_event_token(event_token: str, outcome_name: Optional[str]) -> str:
    outcome_token = slugify(outcome_name)
    return f"{event_token}__{outcome_token}"


def normalize_location(
    location: Optional[Sequence[Any]], flip: bool
) -> Optional[Tuple[float, float]]:
    if not location or len(location) < 2:
        return None
    try:
        x = float(location[0])
        y = float(location[1])
    except (TypeError, ValueError):
        return None
    if flip:
        x = FIELD_LENGTH - x
        y = FIELD_WIDTH - y
    return (x, y)


def validate_location(
    location: Optional[Tuple[float, float]],
    match_id: str,
    event_index: int,
    tolerance: float = 1.5,
) -> None:
    if location is None:
        return
    x, y = location
    if not (-tolerance <= x <= FIELD_LENGTH + tolerance) or not (
        -tolerance <= y <= FIELD_WIDTH + tolerance
    ):
        logging.warning(
            "Match %s event %s has out-of-bounds location (%s, %s)",
            match_id,
            event_index,
            x,
            y,
        )


class Vocabulary:
    def __init__(self) -> None:
        self.token_to_id: Dict[str, int] = {UNKNOWN_TOKEN: 0}
        self.id_to_token: List[str] = [UNKNOWN_TOKEN]

    def get_id(self, token: Optional[str]) -> int:
        key = token if token else UNKNOWN_TOKEN
        if key not in self.token_to_id:
            new_id = len(self.id_to_token)
            self.token_to_id[key] = new_id
            self.id_to_token.append(key)
        return self.token_to_id[key]

    def as_dict(self) -> Dict[str, Any]:
        return {
            "token_to_id": dict(self.token_to_id),
            "id_to_token": list(self.id_to_token),
        }


def build_sb_to_player_vocab(player_vocab: "Vocabulary") -> Dict[int, int]:
    """Map StatsBomb player ids to model vocab token ids.

    Tokens follow the ``"{SB_ID}:{slug}"`` convention (see
    :func:`derive_entity_token`); the ``SB_ID`` prefix is parsed out of
    each token name in ``player_vocab.token_to_id``. Tokens without a
    numeric prefix (``<UNK>``, ``game``, hypothetical name-only entries)
    are skipped — they cannot be dereferenced from a StatsBomb source id.

    The mapping is a snapshot of the current vocab. Because
    ``player_vocab`` grows monotonically as matches are processed, this
    function must be re-called after new events register new players if
    the caller needs a mapping that covers them.
    """
    sb_to_vocab: Dict[int, int] = {}
    for token_name, vocab_id in player_vocab.token_to_id.items():
        s = str(token_name).strip()
        if ":" not in s:
            continue
        prefix = s.split(":", 1)[0].strip()
        if prefix.isdigit():
            sb_to_vocab[int(prefix)] = int(vocab_id)
    return sb_to_vocab


def derive_entity_token(entity: Optional[Dict[str, Any]]) -> str:
    """Create a stable token for team/player/position entities."""
    if not entity:
        return UNKNOWN_TOKEN
    ent_id = entity.get("id")
    name = entity.get("name")
    if ent_id is None and not name:
        return UNKNOWN_TOKEN
    if ent_id is None:
        return slugify(name)
    if name:
        return f"{ent_id}:{slugify(name)}"
    return str(ent_id)


def discover_event_files(raw_root: Path) -> List[Tuple[str, str, str, Path]]:
    pattern = raw_root.glob("*/*/events/*.json")
    discovered = []
    for path in pattern:
        relative = path.relative_to(raw_root)
        try:
            league, season, _, filename = relative.parts[-4:]
        except ValueError:
            # Removed debug logging to improve performance
            continue
        discovered.append((league, season, Path(filename).stem, path))
    discovered.sort()
    return discovered


def load_matches_info(raw_root: Path) -> Dict[str, Dict[str, Any]]:
    """
    Load matches.json files and create a mapping from match_id to home/away team info.
    
    Returns:
        Dictionary mapping match_id (as string) to explicit home/away team metadata.
    """
    matches_map: Dict[str, Dict[str, Any]] = {}
    matches_files = raw_root.glob("*/*/matches.json")
    
    for matches_path in matches_files:
        try:
            with matches_path.open("r", encoding="utf-8") as fh:
                matches_list = json.load(fh)
            
            for match in matches_list:
                match_id = str(match.get("match_id", ""))
                if not match_id:
                    continue
                
                home_team = match.get("home_team", {})
                away_team = match.get("away_team", {})
                home_team_id = home_team.get("home_team_id")
                home_team_name = home_team.get("home_team_name")
                away_team_id = away_team.get("away_team_id")
                away_team_name = away_team.get("away_team_name")
                
                if home_team_id is not None and away_team_id is not None:
                    matches_map[match_id] = {
                        "home_team_id": home_team_id,
                        "home_team_name": home_team_name,
                        "away_team_id": away_team_id,
                        "away_team_name": away_team_name,
                    }
        except Exception as e:
            logging.warning("Failed to load matches.json from %s: %s", matches_path, e)
            continue
    
    # Reduced logging verbosity - use --verbose flag for detailed output
    return matches_map


def get_match_teams_from_matches(
    match_id: str,
    matches_map: Dict[str, Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """
    Get explicit home/away teams from matches.json.
    
    Args:
        match_id: Match identifier as string
        matches_map: Dictionary mapping match_id to home/away team info
        
    Returns:
        Match team metadata dict, or None if not found
    """
    return matches_map.get(match_id)


def load_lineup_seeds(lineup_path: Path) -> Dict[int, List[int]]:
    """
    Load starter lineups from lineups/{match_id}.json.

    Returns:
        Mapping: team_sb_id -> ordered list of starter player ids.
    """
    named = load_lineup_seeds_named(lineup_path)
    return {team_id: [pid for (pid, _) in entries] for team_id, entries in named.items()}


def load_lineup_seeds_named(lineup_path: Path) -> Dict[int, List[Tuple[int, str]]]:
    """
    Like ``load_lineup_seeds`` but also returns each starter's player name.

    Used to pre-register starter tokens into the player vocabulary at the
    top of ``process_match`` so that the SB-id → vocab-id mapping built
    inside that function is guaranteed to cover every on-pitch player,
    even ones who never touch the ball during the match.

    Returns:
        Mapping: team_sb_id -> ordered list of (player_id, player_name) tuples.
    """
    seeds: Dict[int, List[Tuple[int, str]]] = {}
    if not lineup_path.exists():
        return seeds
    try:
        with lineup_path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
    except Exception as exc:
        logging.warning("Failed to load lineup file %s: %s", lineup_path, exc)
        return seeds
    if not isinstance(payload, list):
        return seeds

    for team_entry in payload:
        if not isinstance(team_entry, dict):
            continue
        team_id = team_entry.get("team_id")
        if team_id is None:
            continue
        players = team_entry.get("lineup") or []
        starters: List[Tuple[int, str]] = []
        for player_entry in players:
            if not isinstance(player_entry, dict):
                continue
            player_id = player_entry.get("player_id")
            if player_id is None:
                continue
            player_name = player_entry.get("player_name") or ""
            positions = player_entry.get("positions") or []
            if any(
                isinstance(pos, dict)
                and str(pos.get("start_reason", "")).strip().lower() == "starting xi"
                for pos in positions
            ):
                starters.append((int(player_id), str(player_name)))
        if not starters:
            # Some files do not annotate start reasons consistently; fall back to first 11 entries.
            for player_entry in players[:11]:
                if isinstance(player_entry, dict) and player_entry.get("player_id") is not None:
                    starters.append((int(player_entry["player_id"]),
                                     str(player_entry.get("player_name") or "")))
        if starters:
            seen: set[int] = set()
            ordered_unique: List[Tuple[int, str]] = []
            for pid, pname in starters:
                if pid in seen:
                    continue
                seen.add(pid)
                ordered_unique.append((pid, pname))
            seeds[int(team_id)] = ordered_unique[:11]
    return seeds


def load_three_sixty_by_event(three_sixty_path: Path) -> Dict[str, Dict[str, Any]]:
    """
    Load three_sixty/{match_id}.json into event_uuid -> entry map.
    """
    mapping: Dict[str, Dict[str, Any]] = {}
    if not three_sixty_path.exists():
        return mapping
    try:
        with three_sixty_path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
    except Exception as exc:
        logging.warning("Failed to load three_sixty file %s: %s", three_sixty_path, exc)
        return mapping
    if not isinstance(payload, list):
        return mapping
    for entry in payload:
        if not isinstance(entry, dict):
            continue
        event_uuid = entry.get("event_uuid")
        if not event_uuid:
            continue
        mapping[str(event_uuid)] = entry
    return mapping


def _extract_starting_xi_player_ids(event: Dict[str, Any]) -> List[int]:
    tactics = event.get("tactics") or {}
    lineup = tactics.get("lineup") or []
    players: List[int] = []
    for row in lineup:
        if not isinstance(row, dict):
            continue
        player = row.get("player") or {}
        player_id = player.get("id")
        if player_id is None:
            continue
        players.append(int(player_id))
    # Keep order as provided; remove duplicates defensively.
    seen: set[int] = set()
    unique_players: List[int] = []
    for player_id in players:
        if player_id in seen:
            continue
        seen.add(player_id)
        unique_players.append(player_id)
    return unique_players[:11]


def _apply_lineup_transition(
    event: Dict[str, Any],
    active_players_by_team: Dict[int, List[int]],
) -> None:
    """
    Update active players from lineup-changing events.

    Supported transitions:
    - Starting XI (set initial active players)
    - Substitution (swap off/on player)
    - Red-card removals from Bad Behaviour/Foul Committed
    """
    raw_event_type = (event.get("type") or {}).get("name")
    team = event.get("team") or {}
    team_id = team.get("id")

    if raw_event_type == "Starting XI" and team_id is not None:
        starters = _extract_starting_xi_player_ids(event)
        if starters:
            active_players_by_team[int(team_id)] = starters
        return

    if team_id is None:
        return
    team_id = int(team_id)
    active_players = list(active_players_by_team.get(team_id, []))

    if raw_event_type == "Substitution":
        player_off = (event.get("player") or {}).get("id")
        player_on = ((event.get("substitution") or {}).get("replacement") or {}).get("id")
        if player_off is not None:
            player_off = int(player_off)
            active_players = [pid for pid in active_players if pid != player_off]
        if player_on is not None:
            player_on = int(player_on)
            if player_on not in active_players:
                active_players.append(player_on)
        if len(active_players) > 11:
            active_players = active_players[-11:]
        active_players_by_team[team_id] = active_players
        return

    if raw_event_type in {"Bad Behaviour", "Foul Committed"}:
        card_name = None
        if raw_event_type == "Bad Behaviour":
            card_name = ((event.get("bad_behaviour") or {}).get("card") or {}).get("name")
        elif raw_event_type == "Foul Committed":
            card_name = ((event.get("foul_committed") or {}).get("card") or {}).get("name")
        card_key = slugify(card_name)
        if card_key in RED_CARD_EVENTS:
            player_id = (event.get("player") or {}).get("id")
            if player_id is not None:
                player_id = int(player_id)
                active_players_by_team[team_id] = [pid for pid in active_players if pid != player_id]


def _encode_lineup_state(
    players: List[int],
    state_to_id: Dict[Tuple[int, ...], int],
    state_players: List[List[int]],
    state_masks: List[List[int]],
) -> int:
    # Canonicalize as sorted unique ids for stable state dedup.
    valid_ids = sorted({int(pid) for pid in players if int(pid) > 0})
    if len(valid_ids) > 11:
        valid_ids = valid_ids[:11]
    state_key = tuple(valid_ids)
    existing = state_to_id.get(state_key)
    if existing is not None:
        return existing
    state_id = len(state_players)
    state_to_id[state_key] = state_id
    padded_players = valid_ids + [0] * (11 - len(valid_ids))
    mask = [1] * len(valid_ids) + [0] * (11 - len(valid_ids))
    state_players.append(padded_players)
    state_masks.append(mask)
    return state_id


def process_match(
    events: List[Dict[str, Any]],
    league: str,
    season: str,
    match_id: str,
    event_vocab: Vocabulary,
    team_vocab: Vocabulary,
    player_vocab: Vocabulary,
    position_vocab: Vocabulary,
    pass_length_vocab: Vocabulary,
    pass_direction_vocab: Vocabulary,
    pass_height_vocab: Vocabulary,
    fuse_event_outcome: bool,
    matches_map: Optional[Dict[str, Dict[str, Any]]] = None,
    lineup_seed_by_team: Optional[Dict[int, List[Tuple[int, str]]]] = None,
    three_sixty_by_event: Optional[Dict[str, Dict[str, Any]]] = None,
    include_active_lineup_context: bool = False,
    include_spatial_context: bool = False,
    max_visible_spatial_players: int = DEFAULT_MAX_VISIBLE_SPATIAL_PLAYERS,
) -> Optional[Dict[str, Any]]:
    if not events:
        return None
    if matches_map is None:
        matches_map = {}
    if lineup_seed_by_team is None:
        lineup_seed_by_team = {}
    if three_sixty_by_event is None:
        three_sixty_by_event = {}
    match_teams = get_match_teams_from_matches(match_id, matches_map)
    if not match_teams:
        logging.warning("Match %s missing home/away metadata in matches.json, skipping", match_id)
        return None
    home_team_sb_id = match_teams["home_team_id"]
    away_team_sb_id = match_teams["away_team_id"]
    home_team_name = match_teams.get("home_team_name", str(home_team_sb_id))
    away_team_name = match_teams.get("away_team_name", str(away_team_sb_id))

    token_ids: List[int] = []
    team_ids: List[int] = []
    player_ids: List[int] = []
    position_ids: List[int] = []
    loc_xy: List[Tuple[float, float]] = []
    abs_time: List[float] = []  # Absolute match time in minutes
    delta_t: List[float] = []
    under_pressure: List[int] = []
    possession_change: List[int] = []
    pass_indices: List[int] = []
    pass_length_bucket: List[int] = []
    pass_direction: List[int] = []
    pass_height: List[int] = []
    home_goals_list: List[int] = []
    away_goals_list: List[int] = []
    seen_half_start_periods: set[int] = set()
    home_goals = 0
    away_goals = 0
    previous_location: Optional[Tuple[float, float]] = None
    prev_abs_t: Optional[float] = None
    prev_event_type: Optional[str] = None
    prev_event_minute: Optional[int] = None
    prev_event_second: Optional[float] = None
    prev_event_signature: Optional[Tuple[Any, ...]] = None
    prev_kept_event_token: Optional[str] = None
    prev_possession_id: Optional[int] = None
    missing_team_counts: Counter[str] = Counter()
    duplicate_event_counts: Counter[str] = Counter()
    missing_possession_count = 0
    missing_possession_team_count = 0

    # Optional active-lineup state tracking (state-after-event semantics).
    # active_players_by_team stores StatsBomb source ids; those are translated
    # to model vocab ids only at _encode_lineup_state write time (see
    # sb_to_vocab below). Sub / red-card mutation logic operates in SB space.
    active_players_by_team: Dict[int, List[int]] = {}
    team_state_to_id: Dict[Tuple[int, ...], int] = {}
    team_state_players: List[List[int]] = []
    team_state_masks: List[List[int]] = []
    lineup_home_state_ids: List[int] = []
    lineup_away_state_ids: List[int] = []
    # SB player id → model vocab id, snapshot of player_vocab. Rebuilt lazily
    # inside _encode_lineup_state whenever a lookup misses (subs that came on
    # but haven't acted yet). Starters are pre-registered here so the map is
    # complete for the initial lineup state.
    sb_to_vocab: Dict[int, int] = {}
    if include_active_lineup_context:
        for team_id in (home_team_sb_id, away_team_sb_id):
            starters = lineup_seed_by_team.get(team_id) or []
            if starters:
                sb_ids: List[int] = []
                for entry in starters[:11]:
                    if isinstance(entry, tuple):
                        pid, pname = entry
                        # Eagerly register the starter's token so the SB→vocab
                        # translation at encode-write time finds them even
                        # before they touch the ball.
                        starter_entity = {"id": int(pid), "name": str(pname)}
                        player_vocab.get_id(derive_entity_token(starter_entity))
                    else:
                        # Backwards-compat path: caller passed the legacy
                        # SB-ids-only shape. Starter tokens will be registered
                        # lazily when they act.
                        pid = int(entry)
                    sb_ids.append(int(pid))
                active_players_by_team[int(team_id)] = sb_ids
        sb_to_vocab = build_sb_to_player_vocab(player_vocab)

    # Optional sparse spatial freeze-frame features.
    spatial_home_offsets: List[int] = [0]
    spatial_home_xy_values: List[Tuple[float, float]] = []
    spatial_away_offsets: List[int] = [0]
    spatial_away_xy_values: List[Tuple[float, float]] = []

    for event in events:
        event_index = event.get("index")
        raw_event_type = event.get("type", {}).get("name")
        event_seq_index = len(token_ids)

        if include_active_lineup_context:
            _apply_lineup_transition(event, active_players_by_team)
        
        # Get current event time and half
        raw_minute = event.get("minute")
        raw_second = event.get("second")
        m = raw_minute or 0
        s = raw_second or 0.0
        period = event.get("period")  # 1=first half, 2=second half, 3=first OT, 4=second OT (some games have overtime)
        
        # Default to period 1 if not specified
        if period is None:
            period = 1

        same_time_as_prev = (
            prev_event_type is not None
            and m == prev_event_minute
            and abs(s - (prev_event_second or 0.0)) < 1.0
        )

        # Skip pre-half events (e.g., Starting XI) until "Half Start" for each period.
        if raw_event_type == "Half Start":
            if prev_event_type == "Half Start" and same_time_as_prev:
                # Duplicate half start (one per team) at the same time
                continue
            seen_half_start_periods.add(period)
        elif period not in seen_half_start_periods:
            continue
        
        # Deduplicate consecutive "Half End" events (they appear once for each team)
        # Skip the second one if it's "Half End" and the previous was also "Half End" at the same time
        if raw_event_type == "Half End" and prev_event_type == "Half End" and same_time_as_prev:
            # This is a duplicate "Half End" event, skip it
            # Removed debug logging to improve performance
            continue

        # Drop standalone pressure events (handled via under_pressure boolean)
        if raw_event_type == "Pressure":
            continue

        possession_team = event.get("possession_team") or {}
        possession_team_sb_id = possession_team.get("id")

        raw_team = event.get("team") or {}
        team_info = raw_team or possession_team or {}
        team_sb_id = raw_team.get("id")
        team_missing = not raw_team or team_sb_id is None
        if team_missing:
            missing_team_counts[raw_event_type or UNKNOWN_TOKEN] += 1
        is_game_event = team_missing or raw_event_type in GAME_EVENT_TYPES
        player_info = event.get("player") or {}
        position_info = event.get("position") or player_info.get("position") or {}

        # Determine which team's perspective the coordinates are from
        # Prefer event team, fall back to possession team
        coordinate_team_sb_id = team_sb_id
        if coordinate_team_sb_id is None:
            coordinate_team_sb_id = possession_team_sb_id
        if coordinate_team_sb_id is None:
            coordinate_team_sb_id = home_team_sb_id

        # Always orient coordinates from the home team's perspective.
        flip = coordinate_team_sb_id != home_team_sb_id

        location = normalize_location(event.get("location"), flip=flip)
        if is_game_event and location is None:
            if raw_event_type == "Half Start":
                location = (FIELD_LENGTH / 2.0, FIELD_WIDTH / 2.0)
            elif previous_location is not None:
                location = previous_location
            else:
                location = (FIELD_LENGTH / 2.0, FIELD_WIDTH / 2.0)
        validate_location(location, match_id, event_index)
        
        # Normalize coordinates to [0, 1.2] for x and [0, 0.8] for y to maintain aspect ratio
        # This makes coordinates comparable in scale to other features while preserving field proportions
        if location:
            x_norm = (location[0] / FIELD_LENGTH) * 1.2
            y_norm = (location[1] / FIELD_WIDTH) * 0.8
            loc_xy.append((x_norm, y_norm))
        else:
            loc_xy.append((0.0, 0.0))

        # Compute absolute match time (not half-relative) using timestamp only
        t = compute_absolute_time(period, event.get("timestamp"))
        if t is None:
            logging.warning(
                "Match %s event %s missing timestamp; using previous time for delta_t",
                match_id,
                event_index,
            )
            t = prev_abs_t if prev_abs_t is not None else 0.0
        abs_time.append(t)

        # Compute delta_t using absolute timestamps
        dt = compute_delta_t(t, prev_abs_t)
        delta_t.append(dt)
        prev_abs_t = t

        under_pressure.append(1 if event.get("under_pressure") else 0)

        possession_id = event.get("possession")
        if possession_id is None:
            missing_possession_count += 1
            possession_change.append(0)
        else:
            if prev_possession_id is None:
                possession_change.append(0)
            else:
                possession_change.append(1 if possession_id != prev_possession_id else 0)
            prev_possession_id = possession_id
        if possession_team_sb_id is None:
            missing_possession_team_count += 1

        if location and previous_location:
            distance = math.dist(location, previous_location)
            # Removed debug logging for large movements to improve performance
            # if distance > 170.0: logging.debug("Large movement detected...")
        if location:
            previous_location = location

        # Extract outcome based on event type
        outcome_name = None
        pass_info = event.get("pass") or None
        if pass_info is not None:
            outcome_name = event["pass"].get("outcome", {}).get("name")
        elif "shot" in event:
            outcome_name = event["shot"].get("outcome", {}).get("name")
        elif raw_event_type == "Ball Receipt*":
            ball_receipt = event.get("ball_receipt") or {}
            outcome_name = ball_receipt.get("outcome", {}).get("name") or "Success"
        elif "duel" in event:
            outcome_name = event["duel"].get("outcome", {}).get("name")
        elif "interception" in event:
            outcome_name = event["interception"].get("outcome", {}).get("name")
        elif "clearance" in event:
            outcome_name = event["clearance"].get("outcome", {}).get("name")
        elif "dribble" in event:
            outcome_name = event["dribble"].get("outcome", {}).get("name")
        elif "goalkeeper" in event:
            outcome_name = event["goalkeeper"].get("outcome", {}).get("name")
        elif raw_event_type == "Bad Behaviour":
            bad_behaviour = event.get("bad_behaviour") or {}
            outcome_name = bad_behaviour.get("card", {}).get("name")
        
        event_token = derive_event_token(event)
        if fuse_event_outcome:
            event_token = derive_fused_event_token(event_token, outcome_name)
            if event_token in RARE_FUSED_EVENTS_TO_UNK:
                base_event = event_token.split("__", 1)[0]
                event_token = f"{base_event}__{UNKNOWN_TOKEN.lower()}"
        event_token = FUSED_EVENT_RENAMES.get(event_token, event_token)

        if event_token == "own_goal" and prev_kept_event_token == "own_goal" and same_time_as_prev:
            continue

        # Update previous event tracking (only for kept events)
        prev_event_type = raw_event_type
        prev_event_minute = m
        prev_event_second = s

        event_token_id = event_vocab.get_id(event_token)

        if is_game_event:
            team_token = GAME_TOKEN
            player_token = GAME_TOKEN
            position_token = GAME_TOKEN
        else:
            team_token = derive_entity_token(team_info)
            player_token = derive_entity_token(player_info)
            position_token = derive_entity_token(position_info)
        team_ids.append(team_vocab.get_id(team_token))
        player_ids.append(player_vocab.get_id(player_token))
        position_ids.append(position_vocab.get_id(position_token))

        if pass_info is not None:
            pass_length_token = bucket_pass_length(pass_info.get("length"))
            pass_direction_token = bucket_pass_direction(pass_info.get("angle"))
            height_name = (pass_info.get("height") or {}).get("name")
            pass_height_token = slugify(height_name) if height_name else None
            pass_indices.append(event_seq_index)
            pass_length_bucket.append(pass_length_vocab.get_id(pass_length_token))
            pass_direction.append(pass_direction_vocab.get_id(pass_direction_token))
            pass_height.append(pass_height_vocab.get_id(pass_height_token))

        # Track scoreline for goals
        if raw_event_type == "Shot" and outcome_name == "Goal":
            # Determine which team scored
            scoring_team = event.get("team") or possession_team or {}
            scoring_team_sb_id = scoring_team.get("id")
            
            if scoring_team_sb_id == home_team_sb_id:
                home_goals += 1
            elif scoring_team_sb_id == away_team_sb_id:
                away_goals += 1
            else:
                logging.warning(
                    "Match %s event %s goal with unknown scoring team id %s",
                    match_id,
                    event_index,
                    scoring_team_sb_id,
                )
        
        home_goals_list.append(home_goals)
        away_goals_list.append(away_goals)

        if include_active_lineup_context:
            def _to_vocab(sb_ids: List[int]) -> List[int]:
                """Translate SB ids → model vocab ids for this event's lineup
                state. Rebuilds ``sb_to_vocab`` on miss (a sub-in that hasn't
                acted yet). Missing translations after rebuild fall back to
                0 (<UNK>) and are logged."""
                nonlocal sb_to_vocab
                out: List[int] = []
                rebuilt = False
                for sb in sb_ids:
                    v = sb_to_vocab.get(int(sb))
                    if v is None and not rebuilt:
                        sb_to_vocab = build_sb_to_player_vocab(player_vocab)
                        rebuilt = True
                        v = sb_to_vocab.get(int(sb))
                    if v is None:
                        logging.warning(
                            "match=%s event_index=%s player sb_id=%s not in "
                            "player_vocab — using <UNK>=0 for lineup state.",
                            match_id, event_index, sb,
                        )
                        v = 0
                    out.append(int(v))
                return out

            home_state_id = _encode_lineup_state(
                _to_vocab(active_players_by_team.get(int(home_team_sb_id), [])),
                state_to_id=team_state_to_id,
                state_players=team_state_players,
                state_masks=team_state_masks,
            )
            away_state_id = _encode_lineup_state(
                _to_vocab(active_players_by_team.get(int(away_team_sb_id), [])),
                state_to_id=team_state_to_id,
                state_players=team_state_players,
                state_masks=team_state_masks,
            )
            lineup_home_state_ids.append(home_state_id)
            lineup_away_state_ids.append(away_state_id)

        if include_spatial_context:
            event_uuid = event.get("id")
            frame_entry = three_sixty_by_event.get(str(event_uuid)) if event_uuid is not None else None
            home_points: List[Tuple[float, float]] = []
            away_points: List[Tuple[float, float]] = []
            if frame_entry:
                freeze_frame = frame_entry.get("freeze_frame") or []
                actor_team_sb_id = team_sb_id
                if actor_team_sb_id is None:
                    actor_team_sb_id = possession_team_sb_id
                if actor_team_sb_id is None:
                    actor_team_sb_id = coordinate_team_sb_id
                actor_is_home = actor_team_sb_id == home_team_sb_id
                for person in freeze_frame:
                    if not isinstance(person, dict):
                        continue
                    teammate = person.get("teammate")
                    if teammate is None:
                        continue
                    loc_raw = person.get("location")
                    loc = normalize_location(loc_raw, flip=flip)
                    if loc is None:
                        continue
                    x_norm = (loc[0] / FIELD_LENGTH) * 1.2
                    y_norm = (loc[1] / FIELD_WIDTH) * 0.8
                    is_home_point = bool(actor_is_home) if bool(teammate) else not bool(actor_is_home)
                    if is_home_point:
                        home_points.append((x_norm, y_norm))
                    else:
                        away_points.append((x_norm, y_norm))
            if max_visible_spatial_players > 0:
                home_points = home_points[:max_visible_spatial_players]
                away_points = away_points[:max_visible_spatial_players]
            spatial_home_xy_values.extend(home_points)
            spatial_away_xy_values.extend(away_points)
            spatial_home_offsets.append(len(spatial_home_xy_values))
            spatial_away_offsets.append(len(spatial_away_xy_values))

        token_ids.append(event_token_id)
        prev_kept_event_token = event_token

        loc_sig = None
        raw_loc = event.get("location")
        if raw_loc and len(raw_loc) >= 2:
            loc_sig = (raw_loc[0], raw_loc[1])
        event_signature = (
            raw_event_type,
            event.get("timestamp"),
            loc_sig,
            team_sb_id,
            player_info.get("id"),
            position_info.get("id"),
        )
        if (
            prev_event_signature is not None
            and event_signature == prev_event_signature
            and raw_event_type not in {"Half Start", "Half End"}
        ):
            duplicate_event_counts[raw_event_type or UNKNOWN_TOKEN] += 1
        prev_event_signature = event_signature

    if missing_team_counts:
        logging.warning(
            "Match %s has %d events with missing team: %s",
            match_id,
            sum(missing_team_counts.values()),
            dict(missing_team_counts),
        )
    if duplicate_event_counts:
        logging.warning(
            "Match %s has %d duplicate events (same timestamp/team/player/pos/location): %s",
            match_id,
            sum(duplicate_event_counts.values()),
            dict(duplicate_event_counts),
        )
    if missing_possession_count:
        logging.warning(
            "Match %s has %d events missing possession id",
            match_id,
            missing_possession_count,
        )
    if missing_possession_team_count:
        logging.warning(
            "Match %s has %d events missing possession team",
            match_id,
            missing_possession_team_count,
        )

    if not token_ids:
        return None

    result = {
        "league": league,
        "season": season,
        "match_id": match_id,
        "home_team_name": home_team_name,
        "home_team_id": home_team_sb_id,
        "away_team_name": away_team_name,
        "away_team_id": away_team_sb_id,
        "num_events": len(token_ids),
        "token_ids": token_ids,
        "team_ids": team_ids,
        "player_ids": player_ids,
        "position_ids": position_ids,
        "loc_xy": loc_xy,
        "abs_time": abs_time,  # Absolute match time in minutes
        "delta_t": delta_t,
        "under_pressure": under_pressure,
        "possession_change": possession_change,
        "pass_indices": pass_indices,
        "pass_length_bucket": pass_length_bucket,
        "pass_direction": pass_direction,
        "pass_height": pass_height,
        "home_goals": home_goals_list,
        "away_goals": away_goals_list,
    }
    if include_active_lineup_context:
        result.update(
            {
                "lineup_home_state_ids": lineup_home_state_ids,
                "lineup_away_state_ids": lineup_away_state_ids,
                "lineup_state_players": team_state_players,
                "lineup_state_masks": team_state_masks,
            }
        )
    if include_spatial_context:
        result.update(
            {
                "spatial_home_offsets": spatial_home_offsets,
                "spatial_home_xy_values": spatial_home_xy_values,
                "spatial_away_offsets": spatial_away_offsets,
                "spatial_away_xy_values": spatial_away_xy_values,
            }
        )
    return result


def serialize_outputs(
    meta: Dict[str, Any],
    index_payload: Dict[str, Any],
    output_dir: Path,
    dataset_name: str,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    index_path = output_dir / f"{dataset_name}_index.json"
    meta_path = output_dir / f"meta_{dataset_name}.pkl"

    with index_path.open("w", encoding="utf-8") as fh:
        json.dump(index_payload, fh, indent=2)
    with meta_path.open("wb") as fh:
        pickle.dump(meta, fh)

    # Reduced logging verbosity - use --verbose flag for detailed output
    # Uncomment for debugging:
    # logging.info("Saved sharded dataset index to %s (%d matches across %d shards)", index_path, index_payload.get("match_count", 0), len(index_payload.get("shards", [])))
    # logging.info("Saved meta information to %s", meta_path)


def build_meta(
    event_vocab: Vocabulary,
    team_vocab: Vocabulary,
    player_vocab: Vocabulary,
    position_vocab: Vocabulary,
    pass_length_vocab: Vocabulary,
    pass_direction_vocab: Vocabulary,
    pass_height_vocab: Vocabulary,
    *,
    match_count: int,
    shards: List[Dict[str, Any]],
    dataset_name: str,
    fuse_event_outcome: bool,
    include_active_lineup_context: bool,
    include_spatial_context: bool,
) -> Dict[str, Any]:
    optional_features = [
        "under_pressure",
        "possession_change",
        "pass_length_bucket",
        "pass_direction",
        "pass_height",
    ]
    if include_active_lineup_context:
        optional_features.extend(
            [
                "lineup_home_state_ids",
                "lineup_away_state_ids",
                "lineup_state_players",
                "lineup_state_masks",
            ]
        )
    if include_spatial_context:
        optional_features.extend(
            [
                "spatial_home_offsets",
                "spatial_home_xy_values",
                "spatial_away_offsets",
                "spatial_away_xy_values",
            ]
        )
    return {
        "events": event_vocab.as_dict(),
        "teams": team_vocab.as_dict(),
        "players": player_vocab.as_dict(),
        "positions": position_vocab.as_dict(),
        "pass_length_bucket": pass_length_vocab.as_dict(),
        "pass_direction": pass_direction_vocab.as_dict(),
        "pass_height": pass_height_vocab.as_dict(),
        "optional_features": optional_features,
        "optional_features_format": {
            "pass_modifiers": "sparse",
            "pass_indices_key": "pass_indices",
            "lineup_states": "dense_ids_plus_state_table",
            "spatial_points": "sparse_offsets_plus_values",
        },
        "field": {
            "length": FIELD_LENGTH,
            "width": FIELD_WIDTH,
        },
        "schema_version": INDEX_SCHEMA_VERSION,
        "match_count": match_count,
        "data_format": {
            "type": "torch_shards",
            "index_file": f"{dataset_name}_index.json",
            "shard_schema_version": INDEX_SCHEMA_VERSION,
            "token_dtype": "int32",
            "shards": shards,
        },
        "fused_event_outcome": fuse_event_outcome,
    }


def process_all_matches(
    raw_root: Path,
    output_dir: Path,
    max_shard_size_mb: int,
    dataset_name: str,
    fuse_event_outcome: bool,
    include_active_lineup_context: bool,
    include_spatial_context: bool,
    max_visible_spatial_players: int,
) -> None:
    # Reduced logging verbosity for performance - use --verbose flag for detailed output
    files = discover_event_files(raw_root)
    if not files:
        logging.warning("No event files found under %s", raw_root)
        return

    # Load matches.json to get home team information
    matches_map = load_matches_info(raw_root)

    event_vocab = Vocabulary()
    team_vocab = Vocabulary()
    player_vocab = Vocabulary()
    position_vocab = Vocabulary()
    pass_length_vocab = Vocabulary()
    pass_direction_vocab = Vocabulary()
    pass_height_vocab = Vocabulary()

    shards_dir = output_dir / f"{dataset_name}_shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    matches_index: List[Dict[str, Any]] = []
    shards_summary: List[Dict[str, Any]] = []

    shard_tokens: List[torch.Tensor] = []
    shard_team_ids: List[torch.Tensor] = []
    shard_player_ids: List[torch.Tensor] = []
    shard_position_ids: List[torch.Tensor] = []
    shard_loc_xy: List[torch.Tensor] = []
    shard_abs_time: List[torch.Tensor] = []
    shard_delta_t: List[torch.Tensor] = []
    shard_under_pressure: List[torch.Tensor] = []
    shard_possession_change: List[torch.Tensor] = []
    shard_pass_indices: List[torch.Tensor] = []
    shard_pass_length_bucket: List[torch.Tensor] = []
    shard_pass_direction: List[torch.Tensor] = []
    shard_pass_height: List[torch.Tensor] = []
    shard_home_goals: List[torch.Tensor] = []
    shard_away_goals: List[torch.Tensor] = []
    shard_lineup_home_state_ids: List[torch.Tensor] = []
    shard_lineup_away_state_ids: List[torch.Tensor] = []
    shard_lineup_state_players: List[torch.Tensor] = []
    shard_lineup_state_masks: List[torch.Tensor] = []
    shard_spatial_home_offsets: List[torch.Tensor] = []
    shard_spatial_home_xy_values: List[torch.Tensor] = []
    shard_spatial_away_offsets: List[torch.Tensor] = []
    shard_spatial_away_xy_values: List[torch.Tensor] = []
    shard_metadatas: List[Dict[str, Any]] = []
    shard_bytes = 0
    shard_id = 0
    max_shard_bytes = max(1, max_shard_size_mb) * 1024 * 1024

    def flush_shard() -> None:
        nonlocal shard_tokens, shard_team_ids, shard_player_ids, shard_position_ids
        nonlocal shard_loc_xy, shard_abs_time, shard_delta_t
        nonlocal shard_under_pressure, shard_possession_change
        nonlocal shard_pass_indices, shard_pass_length_bucket, shard_pass_direction, shard_pass_height
        nonlocal shard_home_goals, shard_away_goals
        nonlocal shard_lineup_home_state_ids, shard_lineup_away_state_ids
        nonlocal shard_lineup_state_players, shard_lineup_state_masks
        nonlocal shard_spatial_home_offsets, shard_spatial_home_xy_values
        nonlocal shard_spatial_away_offsets, shard_spatial_away_xy_values
        nonlocal shard_metadatas, shard_bytes, shard_id
        if not shard_tokens:
            return

        shard_filename = f"{dataset_name}_shard_{shard_id:05d}.pt"
        shard_optional_filename = f"{dataset_name}_shard_{shard_id:05d}_extra.pt"
        shard_path = shards_dir / shard_filename
        shard_optional_path = shards_dir / shard_optional_filename
        torch.save(
            {
                "tokens": shard_tokens,
                "team_id": shard_team_ids,
                "player_id": shard_player_ids,
                "position_id": shard_position_ids,
                "loc_xy": shard_loc_xy,
                "abs_time": shard_abs_time,
                "delta_t": shard_delta_t,
                "home_goals": shard_home_goals,
                "away_goals": shard_away_goals,
            },
            shard_path,
        )
        optional_payload = {
            "under_pressure": shard_under_pressure,
            "possession_change": shard_possession_change,
            "pass_indices": shard_pass_indices,
            "pass_length_bucket": shard_pass_length_bucket,
            "pass_direction": shard_pass_direction,
            "pass_height": shard_pass_height,
        }
        if include_active_lineup_context:
            optional_payload.update(
                {
                    "lineup_home_state_ids": shard_lineup_home_state_ids,
                    "lineup_away_state_ids": shard_lineup_away_state_ids,
                    "lineup_state_players": shard_lineup_state_players,
                    "lineup_state_masks": shard_lineup_state_masks,
                }
            )
        if include_spatial_context:
            optional_payload.update(
                {
                    "spatial_home_offsets": shard_spatial_home_offsets,
                    "spatial_home_xy_values": shard_spatial_home_xy_values,
                    "spatial_away_offsets": shard_spatial_away_offsets,
                    "spatial_away_xy_values": shard_spatial_away_xy_values,
                }
            )
        torch.save(optional_payload, shard_optional_path)

        total_tokens = sum(int(t.numel()) for t in shard_tokens)
        shards_summary.append(
            {
                "shard_id": shard_id,
                "filename": f"{dataset_name}_shards/{shard_filename}",
                "optional_filename": f"{dataset_name}_shards/{shard_optional_filename}",
                "match_count": len(shard_tokens),
                "total_tokens": total_tokens,
            }
        )

        for local_idx, metadata in enumerate(shard_metadatas):
            index_entry = dict(metadata)
            index_entry.update(
                {
                    "shard_id": shard_id,
                    "shard_filename": f"{dataset_name}_shards/{shard_filename}",
                    "shard_index": local_idx,
                }
            )
            matches_index.append(index_entry)

        # Removed info logging for each shard to improve performance
        # Uncomment for debugging: logging.info("Wrote shard %s with %d matches (%d tokens)", shard_path, len(shard_tokens), total_tokens)

        shard_tokens = []
        shard_team_ids = []
        shard_player_ids = []
        shard_position_ids = []
        shard_loc_xy = []
        shard_abs_time = []
        shard_delta_t = []
        shard_under_pressure = []
        shard_possession_change = []
        shard_pass_indices = []
        shard_pass_length_bucket = []
        shard_pass_direction = []
        shard_pass_height = []
        shard_home_goals = []
        shard_away_goals = []
        shard_lineup_home_state_ids = []
        shard_lineup_away_state_ids = []
        shard_lineup_state_players = []
        shard_lineup_state_masks = []
        shard_spatial_home_offsets = []
        shard_spatial_home_xy_values = []
        shard_spatial_away_offsets = []
        shard_spatial_away_xy_values = []
        shard_metadatas = []
        shard_bytes = 0
        shard_id += 1

    for league, season, match_id, file_path in files:
        # Removed debug logging for each match to improve performance
        with file_path.open("r", encoding="utf-8") as fh:
            events = json.load(fh)
        season_dir = file_path.parent.parent
        lineup_seed_by_team = (
            load_lineup_seeds_named(season_dir / "lineups" / f"{match_id}.json")
            if include_active_lineup_context
            else None
        )
        three_sixty_by_event = (
            load_three_sixty_by_event(season_dir / "three_sixty" / f"{match_id}.json")
            if include_spatial_context
            else None
        )
        match_record = process_match(
            events,
            league,
            season,
            match_id,
            event_vocab,
            team_vocab,
            player_vocab,
            position_vocab,
            pass_length_vocab,
            pass_direction_vocab,
            pass_height_vocab,
            fuse_event_outcome,
            matches_map=matches_map,
            lineup_seed_by_team=lineup_seed_by_team,
            three_sixty_by_event=three_sixty_by_event,
            include_active_lineup_context=include_active_lineup_context,
            include_spatial_context=include_spatial_context,
            max_visible_spatial_players=max_visible_spatial_players,
        )
        if not match_record:
            continue
        token_tensor = torch.tensor(match_record.pop("token_ids"), dtype=torch.int32)
        num_events = int(token_tensor.numel())
        if num_events == 0:
            # Removed debug logging to improve performance
            continue

        team_ids_list = match_record.pop("team_ids")
        player_ids_list = match_record.pop("player_ids")
        position_ids_list = match_record.pop("position_ids")
        loc_xy_list = match_record.pop("loc_xy")
        loc_xy_tensor = torch.tensor(loc_xy_list, dtype=torch.float32)
        team_ids_tensor = torch.tensor(team_ids_list, dtype=torch.int32)
        player_ids_tensor = torch.tensor(player_ids_list, dtype=torch.int32)
        position_ids_tensor = torch.tensor(position_ids_list, dtype=torch.int32)
        abs_time_tensor = torch.tensor(match_record.pop("abs_time"), dtype=torch.float32)
        delta_t_tensor = torch.tensor(match_record.pop("delta_t"), dtype=torch.float32)
        under_pressure_tensor = torch.tensor(match_record.pop("under_pressure"), dtype=torch.uint8)
        possession_change_tensor = torch.tensor(match_record.pop("possession_change"), dtype=torch.uint8)
        pass_indices_tensor = torch.tensor(match_record.pop("pass_indices"), dtype=torch.int32)
        pass_length_bucket_tensor = torch.tensor(match_record.pop("pass_length_bucket"), dtype=torch.uint8)
        pass_direction_tensor = torch.tensor(match_record.pop("pass_direction"), dtype=torch.uint8)
        pass_height_tensor = torch.tensor(match_record.pop("pass_height"), dtype=torch.uint8)
        home_goals_tensor = torch.tensor(match_record.pop("home_goals"), dtype=torch.int32)
        away_goals_tensor = torch.tensor(match_record.pop("away_goals"), dtype=torch.int32)
        lineup_home_state_ids_tensor = None
        lineup_away_state_ids_tensor = None
        lineup_state_players_tensor = None
        lineup_state_masks_tensor = None
        if include_active_lineup_context:
            lineup_home_state_ids_tensor = torch.tensor(
                match_record.pop("lineup_home_state_ids"),
                dtype=torch.int32,
            )
            lineup_away_state_ids_tensor = torch.tensor(
                match_record.pop("lineup_away_state_ids"),
                dtype=torch.int32,
            )
            lineup_state_players_tensor = torch.tensor(
                match_record.pop("lineup_state_players"),
                dtype=torch.int32,
            )
            lineup_state_masks_tensor = torch.tensor(
                match_record.pop("lineup_state_masks"),
                dtype=torch.uint8,
            )

        spatial_home_offsets_tensor = None
        spatial_home_xy_values_tensor = None
        spatial_away_offsets_tensor = None
        spatial_away_xy_values_tensor = None
        if include_spatial_context:
            spatial_home_offsets_tensor = torch.tensor(
                match_record.pop("spatial_home_offsets"),
                dtype=torch.int32,
            )
            spatial_home_values = match_record.pop("spatial_home_xy_values")
            if spatial_home_values:
                spatial_home_xy_values_tensor = torch.tensor(spatial_home_values, dtype=torch.float16)
            else:
                spatial_home_xy_values_tensor = torch.zeros((0, 2), dtype=torch.float16)
            spatial_away_offsets_tensor = torch.tensor(
                match_record.pop("spatial_away_offsets"),
                dtype=torch.int32,
            )
            spatial_away_values = match_record.pop("spatial_away_xy_values")
            if spatial_away_values:
                spatial_away_xy_values_tensor = torch.tensor(spatial_away_values, dtype=torch.float16)
            else:
                spatial_away_xy_values_tensor = torch.zeros((0, 2), dtype=torch.float16)

        match_record["num_events"] = num_events
        # Precompute sparse next-token histogram for fast train-split rarity stats.
        if num_events >= 2:
            target_tokens = token_tensor[1:].to(dtype=torch.long)
            hist = torch.bincount(target_tokens)
            nonzero = torch.nonzero(hist, as_tuple=False).view(-1)
            match_record["target_hist_token_ids"] = [int(x) for x in nonzero.tolist()]
            match_record["target_hist_counts"] = [int(hist[int(x)].item()) for x in nonzero.tolist()]
        else:
            match_record["target_hist_token_ids"] = []
            match_record["target_hist_counts"] = []
        estimated_bytes = num_events * token_tensor.element_size()

        if shard_tokens and shard_bytes + estimated_bytes > max_shard_bytes:
            flush_shard()

        shard_tokens.append(token_tensor)
        shard_team_ids.append(team_ids_tensor)
        shard_player_ids.append(player_ids_tensor)
        shard_position_ids.append(position_ids_tensor)
        shard_loc_xy.append(loc_xy_tensor)
        shard_abs_time.append(abs_time_tensor)
        shard_delta_t.append(delta_t_tensor)
        shard_under_pressure.append(under_pressure_tensor)
        shard_possession_change.append(possession_change_tensor)
        shard_pass_indices.append(pass_indices_tensor)
        shard_pass_length_bucket.append(pass_length_bucket_tensor)
        shard_pass_direction.append(pass_direction_tensor)
        shard_pass_height.append(pass_height_tensor)
        shard_home_goals.append(home_goals_tensor)
        shard_away_goals.append(away_goals_tensor)
        if include_active_lineup_context:
            shard_lineup_home_state_ids.append(lineup_home_state_ids_tensor)
            shard_lineup_away_state_ids.append(lineup_away_state_ids_tensor)
            shard_lineup_state_players.append(lineup_state_players_tensor)
            shard_lineup_state_masks.append(lineup_state_masks_tensor)
        if include_spatial_context:
            shard_spatial_home_offsets.append(spatial_home_offsets_tensor)
            shard_spatial_home_xy_values.append(spatial_home_xy_values_tensor)
            shard_spatial_away_offsets.append(spatial_away_offsets_tensor)
            shard_spatial_away_xy_values.append(spatial_away_xy_values_tensor)
        shard_metadatas.append(match_record)
        shard_bytes += estimated_bytes

    flush_shard()

    index_payload = {
        "schema_version": INDEX_SCHEMA_VERSION,
        "match_count": len(matches_index),
        "token_dtype": "int32",
        "shards": shards_summary,
        "matches": matches_index,
    }

    meta = build_meta(
        event_vocab,
        team_vocab,
        player_vocab,
        position_vocab,
        pass_length_vocab,
        pass_direction_vocab,
        pass_height_vocab,
        match_count=len(matches_index),
        shards=shards_summary,
        dataset_name=dataset_name,
        fuse_event_outcome=fuse_event_outcome,
        include_active_lineup_context=include_active_lineup_context,
        include_spatial_context=include_spatial_context,
    )
    serialize_outputs(meta, index_payload, output_dir, dataset_name)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    default_root = Path(__file__).resolve().parent / "raw"
    default_output = Path(__file__).resolve().parent / "processed_fused"
    parser = argparse.ArgumentParser(description="Prepare StatsBomb match dataset.")
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=default_root,
        help="Root directory containing raw league folders (default: %(default)s)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_output,
        help="Directory where processed dataset artifacts will be written "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--max-shard-size-mb",
        type=int,
        default=DEFAULT_MAX_SHARD_SIZE_MB,
        help="Maximum size of each torch shard in megabytes (default: %(default)s)",
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default="statsbomb",
        help="Dataset artifact prefix, e.g. 'statsbomb' or 'statsbomb_lineups' "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging output.",
    )
    parser.add_argument(
        "--include-active-lineup-context",
        action="store_true",
        help="Track active on-pitch players (Starting XI + substitutions/cards) and write lineup state tensors.",
    )
    parser.add_argument(
        "--include-spatial-context",
        action="store_true",
        help="Parse sparse freeze-frame points from three_sixty files and write optional spatial tensors.",
    )
    parser.add_argument(
        "--max-visible-spatial-players",
        type=int,
        default=DEFAULT_MAX_VISIBLE_SPATIAL_PLAYERS,
        help="Maximum number of visible players per team stored per event for three_sixty context.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    configure_logging(args.verbose)
    process_all_matches(
        args.raw_root,
        args.output_dir,
        args.max_shard_size_mb,
        args.dataset_name,
        True,
        args.include_active_lineup_context,
        args.include_spatial_context,
        args.max_visible_spatial_players,
    )


if __name__ == "__main__":
    main()
