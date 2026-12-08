"""Regenerate the three helper pickles that ``embedding_audit.py`` consumes.

These pickles are lightweight aggregates over the events dataset — they
carry no raw event, player, or team data and are trivially rebuildable
from the processed shards. We ship the builder rather than the pickles
themselves so this supplement contains no derived StatsBomb aggregates.

Outputs (into ``experiments/embedding_audit/data/``):

    player_to_position.pkl
        dict[player_vocab_id: int] -> list[(position_vocab_id, event_count)]
        Sorted by count descending; the first entry is the player's
        primary position by event volume.

    player_to_team.pkl
        dict[player_vocab_id: int] -> list[(team_vocab_id, event_count)]
        Sorted by count descending; the first entry is the player's
        primary team by event volume.

    position_categories.pkl
        dict[position_vocab_id: int] -> category_str  (e.g. "goalkeeper",
        "centre_back", ...).  Ids 0 and 1 are mapped to "unknown".

Usage
-----
    python build_audit_pkls.py \\
        --shards-dir  data/processed_fused/statsbomb_entity_active_spatial_shards \\
        --meta        data/processed_fused/meta_statsbomb_entity_active_spatial.pkl \\
        --out-dir     experiments/embedding_audit/data
"""
from __future__ import annotations

import argparse
import pickle
from collections import Counter
from pathlib import Path

import torch


# Minimal position-category taxonomy used by the audit. Every position
# vocab id in the model's positions table is mapped to one of these
# broad categories. Ids 0 (<UNK>) and 1 (game marker) are "unknown".
POSITION_CATEGORY_KEYWORDS = [
    ("goalkeeper",     ("goalkeeper",)),
    ("centre_back",    ("center_back",)),
    ("fullback",       ("back", "wing_back")),   # left_back / right_back / wing_back
    ("defensive_mid", ("defensive_midfield", "defensive_mid")),
    ("central_mid",    ("center_midfield", "central_midfield", "central_mid")),
    ("wide_mid",       ("wide_midfield", "left_midfield", "right_midfield")),
    ("attacking_mid",  ("attacking_midfield", "center_attacking_midfield")),
    ("winger",         ("wing",)),   # left_wing / right_wing (already excluded from wing_back)
    ("forward",        ("forward", "striker", "false_nine", "center_forward")),
    ("wing_back",      ("wing_back",)),
]


def classify_position(token: str) -> str:
    """Assign each position token to a broad category."""
    s = str(token).lower()
    if s in ("<unk>", "game", ""):
        return "unknown"
    # Strip the numeric prefix if present ("21:left_wing" -> "left_wing")
    if ":" in s:
        s = s.split(":", 1)[1]
    for category, kws in POSITION_CATEGORY_KEYWORDS:
        for kw in kws:
            if kw in s:
                return category
    return "unknown"


def build(shards_dir: Path, meta_path: Path, out_dir: Path) -> None:
    with meta_path.open("rb") as fh:
        meta = pickle.load(fh)
    position_id_to_token = list(meta["positions"]["id_to_token"])

    # 1) position_categories: pure meta lookup, no shard scan needed
    position_categories = {i: classify_position(tok) for i, tok in enumerate(position_id_to_token)}

    # 2) player_to_position + player_to_team: scan every shard's events
    player_pos_counts: dict[int, Counter] = {}
    player_team_counts: dict[int, Counter] = {}

    shard_files = sorted(shards_dir.glob("*.pt"))
    # Exclude the "_extra" companion shard which holds optional-feature
    # tensors (spatial / lineup) rather than player/position/team.
    shard_files = [p for p in shard_files if "_extra" not in p.name]
    if not shard_files:
        raise FileNotFoundError(f"No shard files found under {shards_dir}")

    for i, path in enumerate(shard_files, 1):
        print(f"  [{i}/{len(shard_files)}] {path.name}")
        shard = torch.load(path, map_location="cpu", weights_only=False)
        players    = shard["player_id"]
        positions  = shard["position_id"]
        teams      = shard["team_id"]
        # per-match: iterate parallel tensors and update counts
        for pid_tensor, pos_tensor, team_tensor in zip(players, positions, teams):
            pid_list  = pid_tensor.tolist()
            pos_list  = pos_tensor.tolist()
            team_list = team_tensor.tolist()
            for pid, pos, team in zip(pid_list, pos_list, team_list):
                pid = int(pid); pos = int(pos); team = int(team)
                if pid <= 1:   # skip <UNK> and game-marker
                    continue
                player_pos_counts.setdefault(pid, Counter())[pos] += 1
                player_team_counts.setdefault(pid, Counter())[team] += 1

    player_to_position = {
        pid: sorted(counter.items(), key=lambda kv: kv[1], reverse=True)
        for pid, counter in player_pos_counts.items()
    }
    player_to_team = {
        pid: sorted(counter.items(), key=lambda kv: kv[1], reverse=True)
        for pid, counter in player_team_counts.items()
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, obj in [
        ("player_to_position.pkl", player_to_position),
        ("player_to_team.pkl",     player_to_team),
        ("position_categories.pkl", position_categories),
    ]:
        p = out_dir / name
        with p.open("wb") as fh:
            pickle.dump(obj, fh)
        print(f"  wrote {p}  ({len(obj)} entries)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "")
    p.add_argument("--shards-dir", type=Path,
                   default=Path("data/processed_fused/statsbomb_entity_active_spatial_shards"))
    p.add_argument("--meta", type=Path,
                   default=Path("data/processed_fused/meta_statsbomb_entity_active_spatial.pkl"))
    p.add_argument("--out-dir", type=Path,
                   default=Path("experiments/embedding_audit/data"))
    args = p.parse_args()
    build(args.shards_dir, args.meta, args.out_dir)


if __name__ == "__main__":
    main()
