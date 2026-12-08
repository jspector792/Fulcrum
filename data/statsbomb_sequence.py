"""Utilities for turning match-level StatsBomb data into chunked sequences."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import DataLoader, Dataset, ConcatDataset, WeightedRandomSampler

from .statsbomb_dataset import StatsBombMatchDataset


def _parse_entity_vocab_id(entity_token: object) -> Optional[int]:
    if entity_token is None:
        return None
    token = str(entity_token).strip()
    if not token:
        return None
    if ":" in token:
        prefix = token.split(":", 1)[0].strip()
        if prefix.isdigit():
            return int(prefix)
    if token.isdigit():
        return int(token)
    return None


def _normalize_season_token(value: object) -> str:
    token = str(value).strip() if value is not None else ""
    return token if token else "<UNK_SEASON>"


@dataclass(frozen=True)
class StatsBombEventTokenizer:
    """
    Lightweight wrapper over the event vocabulary produced by
    `data/prepare_statsbomb.py`.
    """

    id_to_token: List[str]
    token_to_id: Dict[str, int]
    pad_token: str
    pad_token_id: int
    base_vocab_size: int

    @classmethod
    def from_dataset(
        cls,
        dataset: StatsBombMatchDataset,
        pad_token: str = "<PAD>",
    ) -> "StatsBombEventTokenizer":
        events_meta = dataset.meta.get("events", {})
        id_to_token = list(events_meta.get("id_to_token", []))
        token_to_id = dict(events_meta.get("token_to_id", {}))
        base_vocab_size = len(id_to_token)

        if pad_token in token_to_id:
            pad_token_id = token_to_id[pad_token]
        else:
            pad_token_id = base_vocab_size
            token_to_id[pad_token] = pad_token_id
            id_to_token.append(pad_token)

        return cls(
            id_to_token=id_to_token,
            token_to_id=token_to_id,
            pad_token=pad_token,
            pad_token_id=pad_token_id,
            base_vocab_size=base_vocab_size,
        )

    def __len__(self) -> int:
        return len(self.id_to_token)

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_token)

    def encode_events(self, events: Iterable[Dict[str, object]]) -> List[int]:
        encoded: List[int] = []
        for event in events:
            token_id = event.get("event_token_id")
            if token_id is None:
                token = event.get("event_token")
                if token is not None:
                    token_id = self.token_to_id.get(token)
            if token_id is None or not (0 <= int(token_id) < self.base_vocab_size):
                token_id = self.token_to_id.get("<UNK>", 0)
            encoded.append(int(token_id))
        return encoded

    def encode_match(self, match: Dict[str, object]) -> List[int]:
        tokens = match.get("tokens")
        if isinstance(tokens, torch.Tensor):
            return [int(token) for token in tokens.view(-1).tolist()]
        if isinstance(tokens, Sequence) and not isinstance(tokens, (bytes, str)):
            try:
                return [int(token) for token in tokens]
            except (TypeError, ValueError):
                pass

        events = match.get("events", [])
        if isinstance(events, Sequence):
            return self.encode_events(events)
        return []

    def decode(self, token_ids: Sequence[int]) -> List[str]:
        return [
            self.id_to_token[token_id] if 0 <= token_id < len(self.id_to_token) else "<UNK>"
            for token_id in token_ids
        ]


class StatsBombWindowedDataset(Dataset):
    """
    Dataset that yields contiguous chunks from full-match event sequences.
    """

    def __init__(
        self,
        base_dataset: StatsBombMatchDataset,
        tokenizer: StatsBombEventTokenizer,
        match_indices: Sequence[int],
        max_events_per_window: int = 512,
        chunking: str = "fixed",
        fixed_chunk_offset: int = 0,
        include_segment_start_chunk: bool = True,
        min_tail_chunk_events: int = 2,
        include_optional_features: Optional[bool] = None,
        include_active_lineup_context: bool = False,
        include_spatial_context: bool = False,
        include_team_season_context: bool = False,
        max_visible_spatial_players: int = 11,
    ) -> None:
        """
        Args:
            base_dataset: The underlying match dataset
            tokenizer: Tokenizer for padding
            match_indices: Which matches to include
            max_events_per_window: Maximum events per chunk
            chunking: Chunking strategy: "fixed" (size-based) or "match" (full match)
            fixed_chunk_offset: Offset applied to fixed chunk starts (used for fixed chunking mode)
            include_segment_start_chunk: Whether to always include each segment's start chunk
        """
        self.base_dataset = base_dataset
        self.tokenizer = tokenizer
        self.match_indices = [int(idx) for idx in match_indices]
        self.max_events_per_window = max_events_per_window
        self.chunking = chunking
        self.fixed_chunk_offset = max(0, int(fixed_chunk_offset))
        self.include_segment_start_chunk = bool(include_segment_start_chunk)
        self.min_tail_chunk_events = max(2, int(min_tail_chunk_events))
        if include_optional_features is None:
            self.include_optional_features = bool(
                getattr(base_dataset, "include_optional_features", False)
            )
        else:
            self.include_optional_features = bool(include_optional_features)
            if hasattr(base_dataset, "include_optional_features"):
                base_dataset.include_optional_features = self.include_optional_features
        self.include_active_lineup_context = bool(include_active_lineup_context)
        self.include_spatial_context = bool(include_spatial_context)
        self.include_team_season_context = bool(include_team_season_context)
        self.max_visible_spatial_players = max(1, int(max_visible_spatial_players))
        self.pad_token_id = tokenizer.pad_token_id
        teams_meta = base_dataset.meta.get("teams", {})
        team_id_to_token = list(teams_meta.get("id_to_token", []))
        self.team_vocab_size = len(team_id_to_token)
        self.team_vocab_to_sb_id: Dict[int, int] = {}
        self.team_sb_to_vocab_id: Dict[int, int] = {}
        for team_vocab_id, team_token in enumerate(team_id_to_token):
            parsed_team_id = _parse_entity_vocab_id(team_token)
            if parsed_team_id is not None:
                self.team_vocab_to_sb_id[team_vocab_id] = parsed_team_id
                self.team_sb_to_vocab_id[parsed_team_id] = team_vocab_id

        self.season_to_id: Dict[str, int] = {}
        self.team_season_stride = 0
        self.team_season_vocab_size = 1  # 0 reserved for unknown/non-team events
        if self.include_team_season_context:
            season_tokens = set()
            metadata_list = list(getattr(base_dataset, "match_metadata", []) or [])
            for match_meta in metadata_list:
                if not isinstance(match_meta, dict):
                    continue
                season_token = _normalize_season_token(match_meta.get("season"))
                if season_token != "<UNK_SEASON>":
                    season_tokens.add(season_token)
            if season_tokens and self.team_vocab_size > 1:
                self.season_to_id = {
                    season_token: idx + 1
                    for idx, season_token in enumerate(sorted(season_tokens))
                }
                self.team_season_stride = self.team_vocab_size - 1
                self.team_season_vocab_size = 1 + len(self.season_to_id) * self.team_season_stride

        valid_chunking = {"fixed", "match"}
        if self.chunking not in valid_chunking:
            raise ValueError(f"Invalid chunking mode '{self.chunking}'. Expected one of {sorted(valid_chunking)}.")

        # Build list of (match_idx, start_idx, end_idx) tuples for all matches.
        self.samples: List[Tuple[int, int, int]] = []

        def add_chunked_samples(match_idx: int, start: int, end: int) -> None:
            if end - start < 2:
                return
            chunk_size = max(2, self.max_events_per_window)
            starts: List[int] = []
            if self.include_segment_start_chunk:
                starts.append(start)
            offset = 0
            if self.chunking == "fixed":
                offset = min(self.fixed_chunk_offset, chunk_size - 1)
            starts.extend(range(start + offset, end - 1, chunk_size))

            seen = set()
            for chunk_start in starts:
                if chunk_start in seen:
                    continue
                seen.add(chunk_start)
                chunk_end = min(end, chunk_start + chunk_size)
                chunk_len = chunk_end - chunk_start
                min_chunk_len = 2 if chunk_start == start else self.min_tail_chunk_events
                if chunk_len >= min_chunk_len:
                    self.samples.append((match_idx, chunk_start, chunk_end))

        for match_idx in self.match_indices:
            num_events = base_dataset.get_num_events(match_idx)
            if num_events < 2:
                continue

            if self.chunking == "match":
                if num_events > self.max_events_per_window:
                    raise ValueError(
                        "Chunking='match' requires max_events_per_window to be at least the match length "
                        f"(got match length {num_events}, max_events_per_window {self.max_events_per_window})."
                    )
                self.samples.append((match_idx, 0, num_events))
                continue

            add_chunked_samples(match_idx, 0, num_events)

        if not self.samples:
            raise ValueError("No valid chunks found in the provided match indices.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        match_idx, start, end = self.samples[index]
        
        # Get all tensors for this match
        tokens_tensor = self.base_dataset.get_tokens(match_idx)
        num_events = int(tokens_tensor.size(0))

        def _fallback_long() -> torch.Tensor:
            return torch.zeros(num_events, dtype=torch.long)

        def _fallback_float() -> torch.Tensor:
            return torch.zeros(num_events, dtype=torch.float32)

        def _fallback_xy() -> torch.Tensor:
            return torch.zeros(num_events, 2, dtype=torch.float32)

        def _fallback_uint8() -> torch.Tensor:
            return torch.zeros(num_events, dtype=torch.uint8)

        def _get_or_default(fetch_fn, fallback_fn):
            try:
                return fetch_fn(match_idx)
            except (KeyError, IndexError, NotImplementedError):
                return fallback_fn()

        def _sparse_xy_to_dense(
            offsets: torch.Tensor,
            values: torch.Tensor,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            dense_xy = torch.zeros(num_events, self.max_visible_spatial_players, 2, dtype=torch.float32)
            dense_mask = torch.zeros(num_events, self.max_visible_spatial_players, dtype=torch.uint8)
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
                keep = min(self.max_visible_spatial_players, int(event_vals.size(0)))
                if keep <= 0:
                    continue
                dense_xy[event_i, :keep] = event_vals[:keep]
                dense_mask[event_i, :keep] = 1
            return dense_xy, dense_mask

        team_ids_tensor = _get_or_default(self.base_dataset.get_team_ids, _fallback_long)
        player_ids_tensor = _get_or_default(self.base_dataset.get_player_ids, _fallback_long)
        position_ids_tensor = _get_or_default(self.base_dataset.get_position_ids, _fallback_long)
        loc_xy_tensor = _get_or_default(self.base_dataset.get_loc_xy, _fallback_xy)
        abs_time_tensor = _get_or_default(self.base_dataset.get_abs_time, _fallback_float)
        delta_t_tensor = _get_or_default(self.base_dataset.get_delta_t, _fallback_float)
        if self.include_optional_features:
            under_pressure_tensor = _get_or_default(self.base_dataset.get_under_pressure, _fallback_uint8)
            possession_change_tensor = _get_or_default(self.base_dataset.get_possession_change, _fallback_uint8)
            pass_length_bucket_tensor = _get_or_default(self.base_dataset.get_pass_length_bucket, _fallback_uint8)
            pass_direction_tensor = _get_or_default(self.base_dataset.get_pass_direction, _fallback_uint8)
            pass_height_tensor = _get_or_default(self.base_dataset.get_pass_height, _fallback_uint8)
        if self.include_active_lineup_context:
            lineup_home_state_ids_tensor = _get_or_default(
                self.base_dataset.get_lineup_home_state_ids,
                _fallback_long,
            )
            lineup_away_state_ids_tensor = _get_or_default(
                self.base_dataset.get_lineup_away_state_ids,
                _fallback_long,
            )
            lineup_state_players_tensor = _get_or_default(
                self.base_dataset.get_lineup_state_players,
                lambda: torch.zeros(1, 11, dtype=torch.long),
            )
            lineup_state_masks_tensor = _get_or_default(
                self.base_dataset.get_lineup_state_masks,
                lambda: torch.zeros(1, 11, dtype=torch.uint8),
            )
        if self.include_spatial_context:
            spatial_home_offsets_tensor = _get_or_default(
                self.base_dataset.get_spatial_home_offsets,
                lambda: torch.zeros(num_events + 1, dtype=torch.int32),
            )
            spatial_home_values_tensor = _get_or_default(
                self.base_dataset.get_spatial_home_xy_values,
                lambda: torch.zeros(0, 2, dtype=torch.float32),
            )
            spatial_away_offsets_tensor = _get_or_default(
                self.base_dataset.get_spatial_away_offsets,
                lambda: torch.zeros(num_events + 1, dtype=torch.int32),
            )
            spatial_away_values_tensor = _get_or_default(
                self.base_dataset.get_spatial_away_xy_values,
                lambda: torch.zeros(0, 2, dtype=torch.float32),
            )
            spatial_home_xy_full, spatial_home_mask_full = _sparse_xy_to_dense(
                spatial_home_offsets_tensor,
                spatial_home_values_tensor,
            )
            spatial_away_xy_full, spatial_away_mask_full = _sparse_xy_to_dense(
                spatial_away_offsets_tensor,
                spatial_away_values_tensor,
            )
        home_goals_tensor = _get_or_default(self.base_dataset.get_home_goals, _fallback_long)
        away_goals_tensor = _get_or_default(self.base_dataset.get_away_goals, _fallback_long)
        if getattr(self.base_dataset, "_is_sharded", False):
            # Avoid per-sample dict copy in get_match for the common sharded path.
            match_meta = self.base_dataset.match_metadata[match_idx]
        else:
            match_meta = self.base_dataset.get_match(match_idx, include_tokens=False)
        home_team_sb_id = match_meta.get("home_team_id", match_meta.get("reference_team_id"))
        away_team_sb_id = match_meta.get("away_team_id")
        season_token = _normalize_season_token(match_meta.get("season"))
        if isinstance(home_team_sb_id, str) and home_team_sb_id.isdigit():
            home_team_sb_id = int(home_team_sb_id)
        if isinstance(away_team_sb_id, str) and away_team_sb_id.isdigit():
            away_team_sb_id = int(away_team_sb_id)
        home_away_tensor = torch.zeros(num_events, dtype=torch.long)
        home_team_vocab_id = (
            self.team_sb_to_vocab_id.get(home_team_sb_id) if isinstance(home_team_sb_id, int) else None
        )
        away_team_vocab_id = (
            self.team_sb_to_vocab_id.get(away_team_sb_id) if isinstance(away_team_sb_id, int) else None
        )
        if home_team_vocab_id is not None:
            home_away_tensor[team_ids_tensor == int(home_team_vocab_id)] = 1
        if away_team_vocab_id is not None:
            home_away_tensor[team_ids_tensor == int(away_team_vocab_id)] = 2

        active_team_ids: List[int] = []
        for team_vocab_id in (home_team_vocab_id, away_team_vocab_id):
            if team_vocab_id is not None and team_vocab_id not in active_team_ids:
                active_team_ids.append(int(team_vocab_id))

        for team_vocab_id in team_ids_tensor.unique().tolist():
            team_vocab_id_int = int(team_vocab_id)
            if team_vocab_id_int == 0 or team_vocab_id_int in active_team_ids:
                continue
            active_team_ids.append(team_vocab_id_int)
            if len(active_team_ids) == 2:
                break

        while len(active_team_ids) < 2:
            active_team_ids.append(active_team_ids[-1] if active_team_ids else 0)
        active_team_ids_tensor = torch.tensor(active_team_ids[:2], dtype=torch.long)

        if self.include_team_season_context:
            team_season_ids_tensor = torch.zeros(num_events, dtype=torch.long)
            season_id = self.season_to_id.get(season_token, 0)
            if season_id > 0 and self.team_season_stride > 0:
                valid_team_mask = (team_ids_tensor > 0) & (team_ids_tensor < self.team_vocab_size)
                if valid_team_mask.any():
                    valid_team_ids = team_ids_tensor[valid_team_mask].to(dtype=torch.long)
                    team_season_ids_tensor[valid_team_mask] = (
                        1
                        + (season_id - 1) * self.team_season_stride
                        + (valid_team_ids - 1)
                    )
        
        window = tokens_tensor[start:end].to(dtype=torch.long)
        team_ids_window = team_ids_tensor[start:end].to(dtype=torch.long)
        home_away_window = home_away_tensor[start:end].to(dtype=torch.long)
        player_ids_window = player_ids_tensor[start:end].to(dtype=torch.long)
        position_ids_window = position_ids_tensor[start:end].to(dtype=torch.long)
        loc_xy_window = loc_xy_tensor[start:end].to(dtype=torch.float32)
        abs_time_window = abs_time_tensor[start:end].to(dtype=torch.float32)
        delta_t_window = delta_t_tensor[start:end].to(dtype=torch.float32)
        if self.include_optional_features:
            under_pressure_window = under_pressure_tensor[start:end]
            possession_change_window = possession_change_tensor[start:end]
            pass_length_bucket_window = pass_length_bucket_tensor[start:end]
            pass_direction_window = pass_direction_tensor[start:end]
            pass_height_window = pass_height_tensor[start:end]
        if self.include_active_lineup_context:
            lineup_home_state_ids_window = lineup_home_state_ids_tensor[start:end].to(dtype=torch.long)
            lineup_away_state_ids_window = lineup_away_state_ids_tensor[start:end].to(dtype=torch.long)
            lineup_state_players_tensor = lineup_state_players_tensor.to(dtype=torch.long)
            lineup_state_masks_tensor = lineup_state_masks_tensor.to(dtype=torch.uint8)
            if lineup_state_players_tensor.dim() != 2 or lineup_state_players_tensor.size(-1) != 11:
                lineup_state_players_tensor = torch.zeros(1, 11, dtype=torch.long)
                lineup_state_masks_tensor = torch.zeros(1, 11, dtype=torch.uint8)
            if lineup_state_masks_tensor.dim() != 2 or lineup_state_masks_tensor.size(-1) != 11:
                lineup_state_masks_tensor = torch.zeros_like(lineup_state_players_tensor, dtype=torch.uint8)
            max_state_id = max(int(lineup_state_players_tensor.size(0)) - 1, 0)
            lineup_home_state_ids_window = torch.clamp(lineup_home_state_ids_window, 0, max_state_id)
            lineup_away_state_ids_window = torch.clamp(lineup_away_state_ids_window, 0, max_state_id)
            lineup_home_player_ids_window = lineup_state_players_tensor[lineup_home_state_ids_window]
            lineup_away_player_ids_window = lineup_state_players_tensor[lineup_away_state_ids_window]
            lineup_home_mask_window = lineup_state_masks_tensor[lineup_home_state_ids_window]
            lineup_away_mask_window = lineup_state_masks_tensor[lineup_away_state_ids_window]
        if self.include_spatial_context:
            spatial_home_xy_window = spatial_home_xy_full[start:end]
            spatial_home_mask_window = spatial_home_mask_full[start:end]
            spatial_away_xy_window = spatial_away_xy_full[start:end]
            spatial_away_mask_window = spatial_away_mask_full[start:end]
        home_goals_window = home_goals_tensor[start:end].to(dtype=torch.int32)
        away_goals_window = away_goals_tensor[start:end].to(dtype=torch.int32)

        # Create input/label pairs (input is all but last, label is all but first)
        input_ids = window[:-1]
        labels = window[1:]

        team_ids = team_ids_window[:-1]
        home_away_ids = home_away_window[:-1]
        player_ids = player_ids_window[:-1]
        position_ids = position_ids_window[:-1]
        if self.include_team_season_context:
            team_season_window = team_season_ids_tensor[start:end].to(dtype=torch.long)
            team_season_ids = team_season_window[:-1]
        loc_xy = loc_xy_window[:-1]
        abs_time = abs_time_window[:-1]
        delta_t = delta_t_window[:-1]
        if self.include_optional_features:
            under_pressure = under_pressure_window[:-1]
            possession_change = possession_change_window[:-1]
            pass_length_bucket = pass_length_bucket_window[:-1]
            pass_direction = pass_direction_window[:-1]
            pass_height = pass_height_window[:-1]
        if self.include_active_lineup_context:
            lineup_home_player_ids = lineup_home_player_ids_window[:-1]
            lineup_away_player_ids = lineup_away_player_ids_window[:-1]
            lineup_home_mask = lineup_home_mask_window[:-1]
            lineup_away_mask = lineup_away_mask_window[:-1]
        if self.include_spatial_context:
            spatial_home_xy = spatial_home_xy_window[:-1]
            spatial_home_mask = spatial_home_mask_window[:-1]
            spatial_away_xy = spatial_away_xy_window[:-1]
            spatial_away_mask = spatial_away_mask_window[:-1]
        home_goals = home_goals_window[:-1]
        away_goals = away_goals_window[:-1]
        score_diff = home_goals.to(dtype=torch.int32) - away_goals.to(dtype=torch.int32)
        lead_trail = torch.zeros_like(score_diff, dtype=torch.int32)
        home_mask = home_away_ids == 1
        away_mask = home_away_ids == 2
        lead_trail[home_mask] = torch.sign(score_diff[home_mask])
        lead_trail[away_mask] = -torch.sign(score_diff[away_mask])

        # Create attention mask (1 for real tokens, 0 for padding)
        attention_mask = torch.ones_like(input_ids)

        result = {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
            "team_id": team_ids,
            "team_season_id": team_season_ids if self.include_team_season_context else torch.zeros_like(team_ids),
            "home_away_id": home_away_ids,
            "player_id": player_ids,
            "position_id": position_ids,
            "loc_xy": loc_xy,
            "abs_time": abs_time,
            "delta_t": delta_t,
            "home_goals": home_goals,
            "away_goals": away_goals,
            "lead_trail": lead_trail,
            "match_idx": match_idx,
            "win_start": start,
            "active_team_ids": active_team_ids_tensor,
            # Sequence-identification label: 1 = real, 0 = fake.
            # The training loop may overwrite input_ids and flip this to 0.
            "seq_id_label": torch.tensor(1, dtype=torch.long),
        }

        if self.include_optional_features:
            result.update(
                {
                    "under_pressure": under_pressure,
                    "possession_change": possession_change,
                    "pass_length_bucket": pass_length_bucket,
                    "pass_direction": pass_direction,
                    "pass_height": pass_height,
                }
            )
        if self.include_active_lineup_context:
            result.update(
                {
                    "lineup_home_player_ids": lineup_home_player_ids,
                    "lineup_away_player_ids": lineup_away_player_ids,
                    "lineup_home_mask": lineup_home_mask,
                    "lineup_away_mask": lineup_away_mask,
                }
            )
        if self.include_spatial_context:
            result.update(
                {
                    "spatial_home_xy": spatial_home_xy,
                    "spatial_home_mask": spatial_home_mask,
                    "spatial_away_xy": spatial_away_xy,
                    "spatial_away_mask": spatial_away_mask,
                }
            )

        return result
    
def _sample_window(
    match_len: int,
    event_pos: int,
    short_len: int,
    long_len: int,
    long_prob: float,
    rng: random.Random,
) -> Tuple[int, int]:
    """Sample a window [start, end) with the rare event at a random offset."""
    win_len = long_len if rng.random() < long_prob else short_len
    win_len = min(win_len, match_len)

    offset = rng.randint(0, win_len - 1)
    start  = event_pos - offset
    end    = start + win_len

    if start < 0:
        start, end = 0, win_len
    if end > match_len:
        end   = match_len
        start = max(0, match_len - win_len)

    return start, end


class RareEventWindowedDataset(StatsBombWindowedDataset):
    """
    A windowed dataset built from a rare-event index rather than by fixed
    chunking. Windows are re-sampled around each rare event at the start of
    every epoch via set_epoch(), so the model never memorises fixed windows.

    Window lengths are clamped to max_events_per_window to stay within the
    model's positional encoding range.

    Inherits all tensor-fetching and home/away resolution logic from
    StatsBombWindowedDataset.__getitem__ — only self.samples is overridden.
    """

    def __init__(
        self,
        base_dataset: StatsBombMatchDataset,
        tokenizer: StatsBombEventTokenizer,
        rare_index: Dict,
        match_indices: List[int],
        max_events_per_window: int = 512,
        short_len: int = 250,
        long_len: int = 1000,
        long_prob: float = 0.1,
        seed: int = 42,
        include_optional_features: bool = False,
        include_active_lineup_context: bool = False,
        include_spatial_context: bool = False,
        include_team_season_context: bool = False,
        max_visible_spatial_players: int = 11,
    ) -> None:
        """
        Args:
            base_dataset:          The underlying match dataset.
            tokenizer:             Tokenizer (used for pad token id).
            rare_index:            Dict with match_ind, rare_event, rare_event_index.
            match_indices:         Which matches to include (respects train/val split).
            max_events_per_window: Hard ceiling on window length — must match the
                                   model's block_size / positional encoding range.
            short_len:             Short window length in events (clamped to max).
            long_len:              Long window length in events (clamped to max).
            long_prob:             Probability of sampling a long window.
            seed:                  Base random seed; incremented each epoch.
            include_optional_features: Whether to load optional feature shards.
        """
        # Bypass StatsBombWindowedDataset.__init__ entirely — we don't want its
        # chunking logic — but we do need everything __getitem__ depends on.
        torch.utils.data.Dataset.__init__(self)

        self.base_dataset = base_dataset
        self.tokenizer = tokenizer
        self.pad_token_id = tokenizer.pad_token_id
        self.include_optional_features = include_optional_features
        self.include_active_lineup_context = bool(include_active_lineup_context)
        self.include_spatial_context = bool(include_spatial_context)
        self.include_team_season_context = bool(include_team_season_context)
        self.max_visible_spatial_players = max(1, int(max_visible_spatial_players))
        self.match_indices = list(match_indices)

        # Clamp window lengths to block_size so we never exceed positional encodings
        self.max_events_per_window = max_events_per_window
        self.short_len = min(short_len, max_events_per_window)
        self.long_len  = min(long_len,  max_events_per_window)
        self.long_prob = long_prob
        self.base_seed = seed

        if self.short_len != short_len:
            print(
                f"[RareEventWindowedDataset] short_len clamped "
                f"{short_len} → {self.short_len} (max_events_per_window={max_events_per_window})"
            )
        if self.long_len != long_len:
            print(
                f"[RareEventWindowedDataset] long_len clamped "
                f"{long_len} → {self.long_len} (max_events_per_window={max_events_per_window})"
            )

        # Build team vocab mappings (mirrors StatsBombWindowedDataset.__init__)
        teams_meta = base_dataset.meta.get("teams", {})
        team_id_to_token = list(teams_meta.get("id_to_token", []))
        self.team_vocab_to_sb_id: Dict[int, int] = {}
        self.team_sb_to_vocab_id: Dict[int, int] = {}
        for team_vocab_id, team_token in enumerate(team_id_to_token):
            parsed_team_id = _parse_entity_vocab_id(team_token)
            if parsed_team_id is not None:
                self.team_vocab_to_sb_id[team_vocab_id] = parsed_team_id
                self.team_sb_to_vocab_id[parsed_team_id] = team_vocab_id

        self.team_vocab_size = len(team_id_to_token)
        self.season_to_id: Dict[str, int] = {}
        self.team_season_stride = 0
        self.team_season_vocab_size = 1
        if self.include_team_season_context:
            season_tokens = set()
            metadata_list = list(getattr(base_dataset, "match_metadata", []) or [])
            for match_meta in metadata_list:
                if not isinstance(match_meta, dict):
                    continue
                season_token = _normalize_season_token(match_meta.get("season"))
                if season_token != "<UNK_SEASON>":
                    season_tokens.add(season_token)
            if season_tokens and self.team_vocab_size > 1:
                self.season_to_id = {
                    season_token: idx + 1
                    for idx, season_token in enumerate(sorted(season_tokens))
                }
                self.team_season_stride = self.team_vocab_size - 1
                self.team_season_vocab_size = 1 + len(self.season_to_id) * self.team_season_stride

        # Filter rare index to allowed match indices
        allowed = set(match_indices)
        self._filtered: List[Tuple[int, int]] = [
            (m, e)
            for m, e in zip(rare_index["match_ind"], rare_index["rare_event_index"])
            if m in allowed
        ]

        if not self._filtered:
            raise ValueError(
                "No rare event entries found for the provided match indices. "
                "Check that rare_index was built from the same dataset split."
            )

        # Build initial samples at epoch 0
        self.samples: List[Tuple[int, int, int]] = []
        self._resample(epoch=0)

    def set_epoch(self, epoch: int) -> None:
        """Call at the start of each epoch to re-randomise window positions."""
        self._resample(epoch)

    def _resample(self, epoch: int) -> None:
        """Re-sample (start, end) for every rare event using a per-epoch rng."""
        rng = random.Random(self.base_seed + epoch)
        self.samples = []
        for match_idx, event_pos in self._filtered:
            match_len = self.base_dataset.get_num_events(match_idx)
            start, end = _sample_window(
                match_len, event_pos,
                short_len=self.short_len,
                long_len=self.long_len,
                long_prob=self.long_prob,
                rng=rng,
            )
            self.samples.append((match_idx, start, end))


def windowed_collate_fn(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """
    Collate function for StatsBombWindowedDataset that pads variable-length
    chunks to the maximum length in the batch.
    """
    if not batch:
        raise ValueError("Empty batch")

    # Find max sequence length in batch
    max_len = max(item["input_ids"].numel() for item in batch)
    batch_size = len(batch)
    
    # Initialize padded tensors
    result = {
        "input_ids": torch.zeros(batch_size, max_len, dtype=torch.long),
        "labels": torch.full((batch_size, max_len), -1, dtype=torch.long),
        "attention_mask": torch.zeros(batch_size, max_len, dtype=torch.long),
        "team_id": torch.zeros(batch_size, max_len, dtype=torch.long),
        "team_season_id": torch.zeros(batch_size, max_len, dtype=torch.long),
        "home_away_id": torch.zeros(batch_size, max_len, dtype=torch.long),
        "player_id": torch.zeros(batch_size, max_len, dtype=torch.long),
        "position_id": torch.zeros(batch_size, max_len, dtype=torch.long),
        "loc_xy": torch.zeros(batch_size, max_len, 2, dtype=torch.float32),
        "abs_time": torch.zeros(batch_size, max_len, dtype=torch.float32),
        "delta_t": torch.zeros(batch_size, max_len, dtype=torch.float32),
        "home_goals": torch.zeros(batch_size, max_len, dtype=torch.int32),
        "away_goals": torch.zeros(batch_size, max_len, dtype=torch.int32),
        "lead_trail": torch.zeros(batch_size, max_len, dtype=torch.int32),
        "match_idx": torch.zeros(batch_size, dtype=torch.long),
        "win_start": torch.zeros(batch_size, dtype=torch.long),
        "active_team_ids": torch.zeros(batch_size, 2, dtype=torch.long),
        "seq_id_label": torch.ones(batch_size, dtype=torch.long),
    }

    optional_keys = [
        "under_pressure",
        "possession_change",
        "pass_length_bucket",
        "pass_direction",
        "pass_height",
    ]
    first_item = batch[0]
    for key in optional_keys:
        if key in first_item:
            result[key] = torch.zeros(batch_size, max_len, dtype=first_item[key].dtype)
    if "lineup_home_player_ids" in first_item:
        result["lineup_home_player_ids"] = torch.zeros(batch_size, max_len, 11, dtype=first_item["lineup_home_player_ids"].dtype)
        result["lineup_away_player_ids"] = torch.zeros(batch_size, max_len, 11, dtype=first_item["lineup_away_player_ids"].dtype)
        result["lineup_home_mask"] = torch.zeros(batch_size, max_len, 11, dtype=first_item["lineup_home_mask"].dtype)
        result["lineup_away_mask"] = torch.zeros(batch_size, max_len, 11, dtype=first_item["lineup_away_mask"].dtype)
    if "spatial_home_xy" in first_item:
        n_visible = int(first_item["spatial_home_xy"].size(1)) if first_item["spatial_home_xy"].dim() == 3 else 11
        result["spatial_home_xy"] = torch.zeros(batch_size, max_len, n_visible, 2, dtype=first_item["spatial_home_xy"].dtype)
        result["spatial_away_xy"] = torch.zeros(batch_size, max_len, n_visible, 2, dtype=first_item["spatial_away_xy"].dtype)
        result["spatial_home_mask"] = torch.zeros(batch_size, max_len, n_visible, dtype=first_item["spatial_home_mask"].dtype)
        result["spatial_away_mask"] = torch.zeros(batch_size, max_len, n_visible, dtype=first_item["spatial_away_mask"].dtype)
    
    # Fill in actual values
    for i, item in enumerate(batch):
        seq_len = item["input_ids"].numel()
        
        result["input_ids"][i, :seq_len] = item["input_ids"]
        result["labels"][i, :seq_len] = item["labels"]
        result["attention_mask"][i, :seq_len] = item["attention_mask"]
        result["team_id"][i, :seq_len] = item["team_id"]
        result["team_season_id"][i, :seq_len] = item["team_season_id"]
        result["home_away_id"][i, :seq_len] = item["home_away_id"]
        result["player_id"][i, :seq_len] = item["player_id"]
        result["position_id"][i, :seq_len] = item["position_id"]
        result["loc_xy"][i, :seq_len] = item["loc_xy"]
        result["abs_time"][i, :seq_len] = item["abs_time"]
        result["delta_t"][i, :seq_len] = item["delta_t"]
        for key in optional_keys:
            if key in item:
                result[key][i, :seq_len] = item[key]
        if "lineup_home_player_ids" in item:
            result["lineup_home_player_ids"][i, :seq_len] = item["lineup_home_player_ids"]
            result["lineup_away_player_ids"][i, :seq_len] = item["lineup_away_player_ids"]
            result["lineup_home_mask"][i, :seq_len] = item["lineup_home_mask"]
            result["lineup_away_mask"][i, :seq_len] = item["lineup_away_mask"]
        if "spatial_home_xy" in item:
            result["spatial_home_xy"][i, :seq_len] = item["spatial_home_xy"]
            result["spatial_away_xy"][i, :seq_len] = item["spatial_away_xy"]
            result["spatial_home_mask"][i, :seq_len] = item["spatial_home_mask"]
            result["spatial_away_mask"][i, :seq_len] = item["spatial_away_mask"]
        result["home_goals"][i, :seq_len] = item["home_goals"]
        result["away_goals"][i, :seq_len] = item["away_goals"]
        result["lead_trail"][i, :seq_len] = item["lead_trail"]

        # Scalar values
        result["match_idx"][i] = item["match_idx"]
        result["win_start"][i] = item.get("win_start", 0)
        result["active_team_ids"][i] = item["active_team_ids"]
        result["seq_id_label"][i] = item.get("seq_id_label", 1)
    
    return result


def _train_val_indices(
    num_matches: int,
    val_ratio: float,
    seed: int,
) -> Tuple[List[int], List[int]]:
    """Split match indices into train and validation sets."""
    indices = list(range(num_matches))
    rng = random.Random(seed)
    rng.shuffle(indices)
    val_count = max(1, int(round(num_matches * val_ratio)))
    if val_count >= num_matches:
        val_count = max(1, num_matches // 5 or 1)
    val_indices = indices[:val_count]
    train_indices = indices[val_count:]
    if not train_indices:
        train_indices = val_indices
        val_indices = []
    return train_indices, val_indices

def create_dataloaders(
    data_path: Optional[str] = None,
    meta_path: Optional[str] = None,
    index_path: Optional[str] = None,
    batch_size: int = 8,
    max_events_per_window: int = 512,
    chunking: str = "fixed",
    train_fixed_chunk_offset: int = 0,
    include_segment_start_chunk: bool = True,
    min_tail_chunk_events: int = 2,
    val_ratio: float = 0.1,
    seed: int = 42,
    num_workers: int = 0,
    pin_memory: bool = False,
    persistent_workers: bool = False,
    shard_cache_size: int = 2,
    include_optional_features: bool = False,
    include_active_lineup_context: bool = False,
    include_spatial_context: bool = False,
    include_team_season_context: bool = False,
    max_visible_spatial_players: int = 11,
    # Rare event fine-tuning — all default to None/inert
    rare_index: Optional[Dict] = None,
    rare_mix_ratio: float = 0.25,
    rare_short_len: int = 250,
    rare_long_len: int = 1000,
    rare_long_prob: float = 0.1,
    # Long-time-gap fine-tuning — same window/mix shape as rare events, but the
    # underlying index is keyed by long delta_t positions instead of rare
    # token types. No curriculum: long_mix_ratio is applied flat.
    long_index: Optional[Dict] = None,
    long_mix_ratio: float = 0.25,
    long_short_len: int = 250,
    long_long_len: int = 1000,
    long_long_prob: float = 0.1,
) -> Tuple[
    DataLoader,
    Optional[DataLoader],
    Optional[DataLoader],
    Optional[RareEventWindowedDataset],
    StatsBombEventTokenizer,
    Optional[DataLoader],
    Optional[RareEventWindowedDataset],
]:
    """
    Create train/val DataLoaders.

    When rare_index=None this is identical to the original create_dataloaders.
    When rare_index is provided, rare-event sequences are mixed into the train
    loader at rare_mix_ratio, and a separate rare_val_loader is returned.

    Args:
        (original args unchanged)
        rare_index:      Output of build_rare_event_index. None = pretraining mode.
        rare_mix_ratio:  Fraction of each batch drawn from rare sequences.
        rare_short_len:  Short window length for rare sequences (clamped to max_events_per_window).
        rare_long_len:   Long window length for rare sequences (clamped to max_events_per_window).
        rare_long_prob:  Probability of sampling a long window.

    Returns:
        Tuple of (train_loader, val_loader, rare_val_loader,
                  rare_train_dataset, tokenizer).
        rare_val_loader and rare_train_dataset are None when rare_index=None.
        Call rare_train_dataset.set_epoch(epoch) at the start of each epoch.
    """
    base_dataset = StatsBombMatchDataset(
        data_path=None if data_path is None else Path(data_path),
        meta_path=None if meta_path is None else Path(meta_path),
        index_path=None if index_path is None else Path(index_path),
        shard_cache_size=shard_cache_size,
        include_optional_features=include_optional_features,
    )

    tokenizer = StatsBombEventTokenizer.from_dataset(base_dataset)
    train_idx, val_idx = _train_val_indices(len(base_dataset), val_ratio, seed)

    # ── Normal datasets ───────────────────────────────────────────────────────
    normal_train_dataset = StatsBombWindowedDataset(
        base_dataset=base_dataset,
        tokenizer=tokenizer,
        match_indices=train_idx,
        max_events_per_window=max_events_per_window,
        chunking=chunking,
        fixed_chunk_offset=train_fixed_chunk_offset,
        include_segment_start_chunk=include_segment_start_chunk,
        min_tail_chunk_events=min_tail_chunk_events,
        include_optional_features=include_optional_features,
        include_active_lineup_context=include_active_lineup_context,
        include_spatial_context=include_spatial_context,
        include_team_season_context=include_team_season_context,
        max_visible_spatial_players=max_visible_spatial_players,
    )

    normal_val_dataset = (
        StatsBombWindowedDataset(
            base_dataset=base_dataset,
            tokenizer=tokenizer,
            match_indices=val_idx,
            max_events_per_window=max_events_per_window,
            chunking=chunking,
            fixed_chunk_offset=0,
            include_segment_start_chunk=include_segment_start_chunk,
            min_tail_chunk_events=min_tail_chunk_events,
            include_optional_features=include_optional_features,
            include_active_lineup_context=include_active_lineup_context,
            include_spatial_context=include_spatial_context,
            include_team_season_context=include_team_season_context,
            max_visible_spatial_players=max_visible_spatial_players,
        )
        if val_idx else None
    )

    # ── Rare event / long-time datasets (fine-tuning only) ────────────────────
    rare_train_dataset: Optional[RareEventWindowedDataset] = None
    rare_val_dataset:   Optional[RareEventWindowedDataset] = None
    long_train_dataset: Optional[RareEventWindowedDataset] = None
    long_val_dataset:   Optional[RareEventWindowedDataset] = None

    if rare_index is not None:
        rare_train_dataset = RareEventWindowedDataset(
            base_dataset=base_dataset,
            tokenizer=tokenizer,
            rare_index=rare_index,
            match_indices=train_idx,
            max_events_per_window=max_events_per_window,
            short_len=rare_short_len,
            long_len=rare_long_len,
            long_prob=rare_long_prob,
            seed=seed,
            include_optional_features=include_optional_features,
            include_active_lineup_context=include_active_lineup_context,
            include_spatial_context=include_spatial_context,
            include_team_season_context=include_team_season_context,
            max_visible_spatial_players=max_visible_spatial_players,
        )
        if val_idx:
            rare_val_dataset = RareEventWindowedDataset(
                base_dataset=base_dataset,
                tokenizer=tokenizer,
                rare_index=rare_index,
                match_indices=val_idx,
                max_events_per_window=max_events_per_window,
                short_len=rare_short_len,
                long_len=rare_long_len,
                long_prob=rare_long_prob,
                seed=seed,
                include_optional_features=include_optional_features,
                include_active_lineup_context=include_active_lineup_context,
                include_spatial_context=include_spatial_context,
                include_team_season_context=include_team_season_context,
                max_visible_spatial_players=max_visible_spatial_players,
            )

    if long_index is not None:
        long_train_dataset = RareEventWindowedDataset(
            base_dataset=base_dataset,
            tokenizer=tokenizer,
            rare_index=long_index,
            match_indices=train_idx,
            max_events_per_window=max_events_per_window,
            short_len=long_short_len,
            long_len=long_long_len,
            long_prob=long_long_prob,
            seed=seed,
            include_optional_features=include_optional_features,
            include_active_lineup_context=include_active_lineup_context,
            include_spatial_context=include_spatial_context,
            include_team_season_context=include_team_season_context,
            max_visible_spatial_players=max_visible_spatial_players,
        )
        if val_idx:
            long_val_dataset = RareEventWindowedDataset(
                base_dataset=base_dataset,
                tokenizer=tokenizer,
                rare_index=long_index,
                match_indices=val_idx,
                max_events_per_window=max_events_per_window,
                short_len=long_short_len,
                long_len=long_long_len,
                long_prob=long_long_prob,
                seed=seed,
                include_optional_features=include_optional_features,
                include_active_lineup_context=include_active_lineup_context,
                include_spatial_context=include_spatial_context,
                include_team_season_context=include_team_season_context,
                max_visible_spatial_players=max_visible_spatial_players,
            )

    # ── Train loader ──────────────────────────────────────────────────────────
    # Build a weighted mixture over normal + (optionally) rare + (optionally) long.
    # Each non-normal source draws its mix ratio; the normal source gets the remainder.
    extras: List[Tuple[RareEventWindowedDataset, float]] = []
    if rare_train_dataset is not None:
        extras.append((rare_train_dataset, max(0.0, float(rare_mix_ratio))))
    if long_train_dataset is not None:
        extras.append((long_train_dataset, max(0.0, float(long_mix_ratio))))

    if extras:
        extras_sum = sum(r for _, r in extras)
        if extras_sum > 1.0:
            raise ValueError(
                f"Sum of mix ratios exceeds 1.0: rare={rare_mix_ratio}, long={long_mix_ratio}"
            )
        n_normal = len(normal_train_dataset)
        datasets: List[Any] = [normal_train_dataset] + [d for d, _ in extras]
        normal_w = (1.0 - extras_sum) / max(n_normal, 1)
        weights = [normal_w] * n_normal
        for d, r in extras:
            weights.extend([r / max(len(d), 1)] * len(d))
        combined_train = ConcatDataset(datasets)
        combined_train.base_dataset = base_dataset
        combined_train.match_indices = train_idx
        combined_train.team_season_vocab_size = getattr(normal_train_dataset, "team_season_vocab_size", 1)
        sampler = WeightedRandomSampler(
            weights=weights,
            num_samples=len(combined_train),
            replacement=True,
        )
        train_loader = DataLoader(
            combined_train,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers and num_workers > 0,
            collate_fn=windowed_collate_fn,
        )
    else:
        train_loader = DataLoader(
            normal_train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers and num_workers > 0,
            collate_fn=windowed_collate_fn,
        )

    # ── Val loaders ───────────────────────────────────────────────────────────
    def _make_val_loader(dataset):
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers and num_workers > 0,
            collate_fn=windowed_collate_fn,
        )

    val_loader      = _make_val_loader(normal_val_dataset) if normal_val_dataset else None
    rare_val_loader = _make_val_loader(rare_val_dataset)   if rare_val_dataset   else None
    long_val_loader = _make_val_loader(long_val_dataset)   if long_val_dataset   else None

    return (
        train_loader, val_loader, rare_val_loader, rare_train_dataset, tokenizer,
        long_val_loader, long_train_dataset,
    )
