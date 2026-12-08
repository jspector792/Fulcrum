"""
PyTorch dataset wrapper for the sharded StatsBomb format produced by
`data/prepare_statsbomb.py`.
"""

from __future__ import annotations

import json
import pickle
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import torch
from torch.utils.data import Dataset


class StatsBombMatchDataset(Dataset):
    """
    Dataset that yields per-match token sequences and lightweight metadata.

    Automatically detects the sharded dataset format (index + shards). If the
    new format is not available it falls back to loading the legacy monolithic
    `statsbomb_events.pt` file for backwards compatibility.
    """

    def __init__(
        self,
        data_path: Optional[Path] = None,
        meta_path: Optional[Path] = None,
        index_path: Optional[Path] = None,
        transform: Optional[Callable[[Dict[str, Any]], Any]] = None,
        map_location: str = "cpu",
        shard_cache_size: int = 2,
        include_optional_features: bool = False,
    ) -> None:
        base_dir = Path(__file__).resolve().parent.parent / "processed_fused"
        self.data_path = Path(data_path) if data_path else base_dir / "statsbomb_events.pt"
        self.index_path = Path(index_path) if index_path else base_dir / "statsbomb_index.json"
        self.meta_path = Path(meta_path) if meta_path else base_dir / "meta_statsbomb.pkl"
        self.transform = transform
        self.map_location = map_location
        self.shard_cache_size = max(1, shard_cache_size)
        self.include_optional_features = bool(include_optional_features)

        with self.meta_path.open("rb") as fh:
            self.meta = pickle.load(fh)

        if self.index_path.exists():
            self._is_sharded = True
            self._load_sharded()
        elif self.data_path.exists():
            self._is_sharded = False
            self._load_legacy()
        else:
            raise FileNotFoundError(
                f"Neither sharded index ({self.index_path}) nor legacy data file ({self.data_path}) was found."
            )

    def _load_sharded(self) -> None:
        with self.index_path.open("r", encoding="utf-8") as fh:
            index_payload = json.load(fh)

        matches = index_payload.get("matches", [])
        shards = index_payload.get("shards", [])

        for entry in matches:
            entry["num_events"] = int(entry.get("num_events", 0))
            entry["shard_id"] = int(entry.get("shard_id", -1))
            entry["shard_index"] = int(entry.get("shard_index", -1))

        self._match_metadata: List[Dict[str, Any]] = matches
        self._match_count = len(matches)
        self.match_metadata = self._match_metadata  # exposed for downstream reuse

        base_dir = self.index_path.parent
        self._shard_paths: Dict[int, Path] = {}
        self._optional_shard_paths: Dict[int, Path] = {}
        for shard in shards:
            shard_id = int(shard.get("shard_id", -1))
            filename = shard.get("filename")
            if shard_id < 0 or filename is None:
                raise ValueError(f"Invalid shard entry in index: {shard}")
            shard_path = base_dir / Path(filename)
            self._shard_paths[shard_id] = shard_path
            optional_filename = shard.get("optional_filename")
            if optional_filename:
                self._optional_shard_paths[shard_id] = base_dir / Path(optional_filename)

        self._shard_cache: "OrderedDict[int, Dict[str, Any]]" = OrderedDict()
        self._optional_shard_cache: "OrderedDict[int, Dict[str, Any]]" = OrderedDict()

        # For compatibility with older code expecting `dataset.matches`
        self.matches = self._match_metadata

    def _load_legacy(self) -> None:
        self._legacy_matches: List[Dict[str, Any]] = torch.load(self.data_path, map_location=self.map_location)
        self._match_count = len(self._legacy_matches)
        self.match_metadata = []
        self.matches = self._legacy_matches

    def clear_cache(self) -> None:
        if self._is_sharded:
            self._shard_cache.clear()
            self._optional_shard_cache.clear()

    def __len__(self) -> int:
        return self._match_count

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if self._is_sharded:
            record = self.get_match(idx)
        else:
            record = self._legacy_matches[idx]
        if self.transform:
            return self.transform(record)
        return record

    def get_match(self, idx: int, *, include_tokens: bool = True) -> Dict[str, Any]:
        if self._is_sharded:
            metadata = self._match_metadata[idx]
            record = dict(metadata)
            if include_tokens:
                record["tokens"] = self.get_tokens(idx)
            return record
        legacy_match = self._legacy_matches[idx]
        if include_tokens and "tokens" not in legacy_match:
            legacy_tokens = self._legacy_events_to_tensor(legacy_match)
            legacy_match = dict(legacy_match)
            legacy_match["tokens"] = legacy_tokens
        return legacy_match

    def get_num_events(self, idx: int) -> int:
        """Return match length without loading full token tensors when possible."""
        if self._is_sharded:
            metadata = self._match_metadata[idx]
            num_events = int(metadata.get("num_events", 0))
            if num_events > 0:
                return num_events
        return int(self.get_tokens(idx).numel())

    def get_tokens(self, idx: int) -> torch.Tensor:
        if self._is_sharded:
            metadata = self._match_metadata[idx]
            shard_id = metadata["shard_id"]
            shard_index = metadata["shard_index"]
            payload = self._load_shard(shard_id)
            tokens_list = payload.get("tokens", [])
            return tokens_list[shard_index]
        return self._legacy_events_to_tensor(self._legacy_matches[idx])

    def get_team_ids(self, idx: int) -> torch.Tensor:
        if self._is_sharded:
            metadata = self._match_metadata[idx]
            shard_id = metadata["shard_id"]
            shard_index = metadata["shard_index"]
            payload = self._load_shard(shard_id)
            team_list = payload.get("team_id", [])
            return team_list[shard_index]
        raise NotImplementedError("Legacy format does not support team_id")

    def get_player_ids(self, idx: int) -> torch.Tensor:
        if self._is_sharded:
            metadata = self._match_metadata[idx]
            shard_id = metadata["shard_id"]
            shard_index = metadata["shard_index"]
            payload = self._load_shard(shard_id)
            player_list = payload.get("player_id", [])
            return player_list[shard_index]
        raise NotImplementedError("Legacy format does not support player_id")

    def get_position_ids(self, idx: int) -> torch.Tensor:
        if self._is_sharded:
            metadata = self._match_metadata[idx]
            shard_id = metadata["shard_id"]
            shard_index = metadata["shard_index"]
            payload = self._load_shard(shard_id)
            position_list = payload.get("position_id", [])
            return position_list[shard_index]
        raise NotImplementedError("Legacy format does not support position_id")

    def _load_shard(self, shard_id: int) -> Dict[str, Any]:
        cached = self._shard_cache.get(shard_id)
        if cached is not None:
            self._shard_cache.move_to_end(shard_id)
            return cached

        shard_path = self._shard_paths.get(shard_id)
        if shard_path is None:
            raise KeyError(f"Shard id {shard_id} missing from index.")
        payload = torch.load(shard_path, map_location=self.map_location)
        if not isinstance(payload, dict):
            raise ValueError(f"Unexpected payload structure in shard {shard_path}")

        self._shard_cache[shard_id] = payload
        self._shard_cache.move_to_end(shard_id)
        while len(self._shard_cache) > self.shard_cache_size:
            self._shard_cache.popitem(last=False)
        return payload

    def _load_optional_shard(self, shard_id: int) -> Dict[str, Any]:
        cached = self._optional_shard_cache.get(shard_id)
        if cached is not None:
            self._optional_shard_cache.move_to_end(shard_id)
            return cached

        shard_path = self._optional_shard_paths.get(shard_id)
        if shard_path is None:
            raise KeyError(f"Optional shard id {shard_id} missing from index.")
        payload = torch.load(shard_path, map_location=self.map_location)
        if not isinstance(payload, dict):
            raise ValueError(f"Unexpected payload structure in optional shard {shard_path}")

        self._optional_shard_cache[shard_id] = payload
        self._optional_shard_cache.move_to_end(shard_id)
        while len(self._optional_shard_cache) > self.shard_cache_size:
            self._optional_shard_cache.popitem(last=False)
        return payload

    def _expand_sparse_pass_feature(
        self,
        idx: int,
        indices: torch.Tensor,
        values: torch.Tensor,
    ) -> torch.Tensor:
        num_events = self.get_num_events(idx)
        dense = torch.zeros(num_events, dtype=values.dtype, device=values.device)
        if indices.numel() > 0:
            dense[indices.to(dtype=torch.long)] = values
        return dense

    def get_loc_xy(self, idx: int) -> torch.Tensor:
        if self._is_sharded:
            metadata = self._match_metadata[idx]
            shard_id = metadata["shard_id"]
            shard_index = metadata["shard_index"]
            payload = self._load_shard(shard_id)
            loc_xy_list = payload.get("loc_xy", [])
            return loc_xy_list[shard_index]
        raise NotImplementedError("Legacy format does not support loc_xy")

    def get_abs_time(self, idx: int) -> torch.Tensor:
        if self._is_sharded:
            metadata = self._match_metadata[idx]
            shard_id = metadata["shard_id"]
            shard_index = metadata["shard_index"]
            payload = self._load_shard(shard_id)
            abs_time_list = payload.get("abs_time", [])
            return abs_time_list[shard_index]
        raise NotImplementedError("Legacy format does not support abs_time")

    def get_delta_t(self, idx: int) -> torch.Tensor:
        if self._is_sharded:
            metadata = self._match_metadata[idx]
            shard_id = metadata["shard_id"]
            shard_index = metadata["shard_index"]
            payload = self._load_shard(shard_id)
            delta_t_list = payload.get("delta_t", [])
            return delta_t_list[shard_index]
        raise NotImplementedError("Legacy format does not support delta_t")

    def get_under_pressure(self, idx: int) -> torch.Tensor:
        if not self.include_optional_features:
            raise NotImplementedError("Optional features are disabled")
        if self._is_sharded:
            metadata = self._match_metadata[idx]
            shard_id = metadata["shard_id"]
            shard_index = metadata["shard_index"]
            payload = self._load_optional_shard(shard_id)
            under_pressure_list = payload.get("under_pressure", [])
            return under_pressure_list[shard_index]
        raise NotImplementedError("Legacy format does not support under_pressure")

    def get_possession_change(self, idx: int) -> torch.Tensor:
        if not self.include_optional_features:
            raise NotImplementedError("Optional features are disabled")
        if self._is_sharded:
            metadata = self._match_metadata[idx]
            shard_id = metadata["shard_id"]
            shard_index = metadata["shard_index"]
            payload = self._load_optional_shard(shard_id)
            possession_change_list = payload.get("possession_change", [])
            return possession_change_list[shard_index]
        raise NotImplementedError("Legacy format does not support possession_change")

    def get_pass_length_bucket(self, idx: int) -> torch.Tensor:
        if not self.include_optional_features:
            raise NotImplementedError("Optional features are disabled")
        if self._is_sharded:
            metadata = self._match_metadata[idx]
            shard_id = metadata["shard_id"]
            shard_index = metadata["shard_index"]
            payload = self._load_optional_shard(shard_id)
            pass_length_list = payload.get("pass_length_bucket", [])
            if "pass_indices" in payload:
                pass_indices_list = payload.get("pass_indices", [])
                return self._expand_sparse_pass_feature(
                    idx,
                    pass_indices_list[shard_index],
                    pass_length_list[shard_index],
                )
            return pass_length_list[shard_index]
        raise NotImplementedError("Legacy format does not support pass_length_bucket")

    def get_pass_direction(self, idx: int) -> torch.Tensor:
        if not self.include_optional_features:
            raise NotImplementedError("Optional features are disabled")
        if self._is_sharded:
            metadata = self._match_metadata[idx]
            shard_id = metadata["shard_id"]
            shard_index = metadata["shard_index"]
            payload = self._load_optional_shard(shard_id)
            pass_direction_list = payload.get("pass_direction", [])
            if "pass_indices" in payload:
                pass_indices_list = payload.get("pass_indices", [])
                return self._expand_sparse_pass_feature(
                    idx,
                    pass_indices_list[shard_index],
                    pass_direction_list[shard_index],
                )
            return pass_direction_list[shard_index]
        raise NotImplementedError("Legacy format does not support pass_direction")

    def get_pass_height(self, idx: int) -> torch.Tensor:
        if not self.include_optional_features:
            raise NotImplementedError("Optional features are disabled")
        if self._is_sharded:
            metadata = self._match_metadata[idx]
            shard_id = metadata["shard_id"]
            shard_index = metadata["shard_index"]
            payload = self._load_optional_shard(shard_id)
            pass_height_list = payload.get("pass_height", [])
            if "pass_indices" in payload:
                pass_indices_list = payload.get("pass_indices", [])
                return self._expand_sparse_pass_feature(
                    idx,
                    pass_indices_list[shard_index],
                    pass_height_list[shard_index],
                )
            return pass_height_list[shard_index]
        raise NotImplementedError("Legacy format does not support pass_height")

    def get_lineup_home_state_ids(self, idx: int) -> torch.Tensor:
        if not self.include_optional_features:
            raise NotImplementedError("Optional features are disabled")
        if self._is_sharded:
            metadata = self._match_metadata[idx]
            shard_id = metadata["shard_id"]
            shard_index = metadata["shard_index"]
            payload = self._load_optional_shard(shard_id)
            values = payload.get("lineup_home_state_ids", [])
            return values[shard_index]
        raise NotImplementedError("Legacy format does not support lineup_home_state_ids")

    def get_lineup_away_state_ids(self, idx: int) -> torch.Tensor:
        if not self.include_optional_features:
            raise NotImplementedError("Optional features are disabled")
        if self._is_sharded:
            metadata = self._match_metadata[idx]
            shard_id = metadata["shard_id"]
            shard_index = metadata["shard_index"]
            payload = self._load_optional_shard(shard_id)
            values = payload.get("lineup_away_state_ids", [])
            return values[shard_index]
        raise NotImplementedError("Legacy format does not support lineup_away_state_ids")

    def get_lineup_state_players(self, idx: int) -> torch.Tensor:
        if not self.include_optional_features:
            raise NotImplementedError("Optional features are disabled")
        if self._is_sharded:
            metadata = self._match_metadata[idx]
            shard_id = metadata["shard_id"]
            shard_index = metadata["shard_index"]
            payload = self._load_optional_shard(shard_id)
            values = payload.get("lineup_state_players", [])
            return values[shard_index]
        raise NotImplementedError("Legacy format does not support lineup_state_players")

    def get_lineup_state_masks(self, idx: int) -> torch.Tensor:
        if not self.include_optional_features:
            raise NotImplementedError("Optional features are disabled")
        if self._is_sharded:
            metadata = self._match_metadata[idx]
            shard_id = metadata["shard_id"]
            shard_index = metadata["shard_index"]
            payload = self._load_optional_shard(shard_id)
            values = payload.get("lineup_state_masks", [])
            return values[shard_index]
        raise NotImplementedError("Legacy format does not support lineup_state_masks")

    def get_spatial_home_offsets(self, idx: int) -> torch.Tensor:
        if not self.include_optional_features:
            raise NotImplementedError("Optional features are disabled")
        if self._is_sharded:
            metadata = self._match_metadata[idx]
            shard_id = metadata["shard_id"]
            shard_index = metadata["shard_index"]
            payload = self._load_optional_shard(shard_id)
            values = payload.get("spatial_home_offsets", [])
            return values[shard_index]
        raise NotImplementedError("Legacy format does not support spatial_home_offsets")

    def get_spatial_home_xy_values(self, idx: int) -> torch.Tensor:
        if not self.include_optional_features:
            raise NotImplementedError("Optional features are disabled")
        if self._is_sharded:
            metadata = self._match_metadata[idx]
            shard_id = metadata["shard_id"]
            shard_index = metadata["shard_index"]
            payload = self._load_optional_shard(shard_id)
            values = payload.get("spatial_home_xy_values", [])
            return values[shard_index]
        raise NotImplementedError("Legacy format does not support spatial_home_xy_values")

    def get_spatial_away_offsets(self, idx: int) -> torch.Tensor:
        if not self.include_optional_features:
            raise NotImplementedError("Optional features are disabled")
        if self._is_sharded:
            metadata = self._match_metadata[idx]
            shard_id = metadata["shard_id"]
            shard_index = metadata["shard_index"]
            payload = self._load_optional_shard(shard_id)
            values = payload.get("spatial_away_offsets", [])
            return values[shard_index]
        raise NotImplementedError("Legacy format does not support spatial_away_offsets")

    def get_spatial_away_xy_values(self, idx: int) -> torch.Tensor:
        if not self.include_optional_features:
            raise NotImplementedError("Optional features are disabled")
        if self._is_sharded:
            metadata = self._match_metadata[idx]
            shard_id = metadata["shard_id"]
            shard_index = metadata["shard_index"]
            payload = self._load_optional_shard(shard_id)
            values = payload.get("spatial_away_xy_values", [])
            return values[shard_index]
        raise NotImplementedError("Legacy format does not support spatial_away_xy_values")

    def get_home_goals(self, idx: int) -> torch.Tensor:
        if self._is_sharded:
            metadata = self._match_metadata[idx]
            shard_id = metadata["shard_id"]
            shard_index = metadata["shard_index"]
            payload = self._load_shard(shard_id)
            home_goals_list = payload.get("home_goals", [])
            return home_goals_list[shard_index]
        raise NotImplementedError("Legacy format does not support home_goals")

    def get_away_goals(self, idx: int) -> torch.Tensor:
        if self._is_sharded:
            metadata = self._match_metadata[idx]
            shard_id = metadata["shard_id"]
            shard_index = metadata["shard_index"]
            payload = self._load_shard(shard_id)
            away_goals_list = payload.get("away_goals", [])
            return away_goals_list[shard_index]
        raise NotImplementedError("Legacy format does not support away_goals")

    def _legacy_events_to_tensor(self, match: Dict[str, Any]) -> torch.Tensor:
        events = match.get("events", [])
        if not events:
            return torch.zeros(0, dtype=torch.long)
        token_ids: List[int] = []
        for event in events:
            token_id = event.get("event_token_id")
            if token_id is None:
                continue
            token_ids.append(int(token_id))
        if not token_ids:
            return torch.zeros(0, dtype=torch.long)
        return torch.tensor(token_ids, dtype=torch.long)

    def id_to_event(self, event_token_id: int) -> str:
        events = self.meta.get("events", {})
        id_to_token = events.get("id_to_token", [])
        if 0 <= event_token_id < len(id_to_token):
            return id_to_token[event_token_id]
        return "<UNK>"
