"""Load raw StatsBomb match files for derived team-season attributes.

The audit uses raw match results to compute league-season-normalized
performance tiers. This module keeps that file loading separate from the
embedding and probing logic.
"""

import json
from pathlib import Path
from typing import Any

DEFAULT_RAW_MATCHES_ROOT = Path("data/raw")

def normalize_raw_match(match: dict[str, Any], league: str, season: str) -> dict[str, Any] | None:
    """
    Convert one raw StatsBomb match record into the simple structure used by attributes.
    """
    if match["home_score"] is None or match["away_score"] is None:
        return None

    return {
        "league": league,
        "season": season,
        "match_id": match["match_id"],
        "home_team_id": int(match["home_team"]["home_team_id"]),
        "away_team_id": int(match["away_team"]["away_team_id"]),
        "home_score": int(match["home_score"]),
        "away_score": int(match["away_score"]),
    }

def load_raw_match_results(raw_matches_root: str | Path = DEFAULT_RAW_MATCHES_ROOT) -> list[dict[str, Any]]:
    """
    Load raw StatsBomb league-season matches.json files and normalize match scores.

    Expected file layout:
        raw_matches_root / <league> / <season> / matches.json
    """
    raw_matches_root = Path(raw_matches_root)
    if not raw_matches_root.exists():
        return []

    normalized_matches = []
    for matches_path in sorted(raw_matches_root.glob("*/*/matches.json")):
        league = matches_path.parent.parent.name
        season = matches_path.parent.name

        with matches_path.open("r") as f:
            matches = json.load(f)

        for match in matches:
            normalized_match = normalize_raw_match(match, league, season)
            if normalized_match is not None:
                normalized_matches.append(normalized_match)

    return normalized_matches
