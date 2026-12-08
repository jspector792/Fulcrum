"""Filter a StatsBomb dataset index to exclude specified (league, season) pairs.

The script always prints every unique (league, season) pair found in the
input index BEFORE filtering, so the operator can verify their --exclude
strings exactly match the index. The filter writes a new JSON file
containing only matches that do NOT belong to any excluded pair, plus a
summary of how many matches were dropped per pair.

Exclude format: "league_name::season_string" using a double-colon
separator (single colons appear inside many league names so single-colon
would be ambiguous).

Example invocation:
    python scripts/filter_index_holdout.py \\
      --input_index  data/processed_fused/statsbomb_entity_active_spatial_index.json \\
      --output_index data/processed_fused/statsbomb_holdout_index.json \\
      --exclude "England - FA Women's Super League::2024_2025" \\
      --exclude "England - Premier League::2024_2025" \\
      --exclude "Spain - La Liga::2024_2025" \\
      --exclude "Spain - Liga F::2024_2025"

NOTE: the PL league name in the source index is "England - Premier League",
NOT "English Premier League" — passing the wrong string would silently keep
all PL matches in the index, so always rely on the dry-run listing.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple


SEPARATOR = "::"


def _list_unique_pairs(matches: Iterable[Dict]) -> List[Tuple[str, str]]:
    pairs: Set[Tuple[str, str]] = set()
    for m in matches:
        if not isinstance(m, dict):
            continue
        league = str(m.get("league", "")).strip()
        season = str(m.get("season", "")).strip()
        if league or season:
            pairs.add((league, season))
    return sorted(pairs)


def _parse_exclude_strings(exclude: List[str]) -> Set[Tuple[str, str]]:
    out: Set[Tuple[str, str]] = set()
    for s in exclude or []:
        if SEPARATOR not in s:
            raise ValueError(
                f"--exclude entry {s!r} is missing the '{SEPARATOR}' separator. "
                f"Expected 'league::season'."
            )
        league, season = s.split(SEPARATOR, 1)
        out.add((league.strip(), season.strip()))
    return out


def filter_index(
    index_data: Dict,
    exclude_pairs: Set[Tuple[str, str]],
) -> Tuple[Dict, Dict[Tuple[str, str], int]]:
    """Return (filtered_index, drop_counts_per_pair).

    Matches that have empty league/season strings are kept (they wouldn't
    match any exclude entry anyway).
    """
    matches = index_data.get("matches", [])
    if not isinstance(matches, list):
        raise ValueError("index_data['matches'] must be a list.")

    kept: List[Dict] = []
    dropped: Counter = Counter()
    for m in matches:
        if not isinstance(m, dict):
            kept.append(m)
            continue
        league = str(m.get("league", "")).strip()
        season = str(m.get("season", "")).strip()
        pair = (league, season)
        if pair in exclude_pairs:
            dropped[pair] += 1
        else:
            kept.append(m)

    filtered = dict(index_data)
    filtered["matches"] = kept
    filtered["match_count"] = len(kept)
    return filtered, dict(dropped)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input_index", required=True, help="Path to input statsbomb index JSON.")
    p.add_argument("--output_index", required=True, help="Path to write the filtered index JSON.")
    p.add_argument(
        "--exclude",
        action="append",
        default=[],
        help=f"League/season pair to exclude, formatted 'league{SEPARATOR}season'. "
             "Repeat for multiple exclusions.",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    in_path = Path(args.input_index)
    out_path = Path(args.output_index)

    print(f"Reading index from {in_path}")
    with in_path.open("r", encoding="utf-8") as fh:
        index_data = json.load(fh)
    matches = index_data.get("matches", [])
    total_in = len(matches)
    print(f"  total matches: {total_in:,}")

    # Always print the unique (league, season) pairs, regardless of whether
    # --exclude was passed, so the operator can verify their exclude strings.
    print()
    print("Unique (league, season) pairs in the input index:")
    pairs = _list_unique_pairs(matches)
    for league, season in pairs:
        count = sum(
            1 for m in matches
            if isinstance(m, dict)
            and str(m.get("league", "")).strip() == league
            and str(m.get("season", "")).strip() == season
        )
        print(f"  {league!r}::{season!r:<14}  {count:>5,}")
    print(f"  ({len(pairs)} unique pairs)")
    print()

    exclude_pairs = _parse_exclude_strings(args.exclude)
    if not exclude_pairs:
        print("No --exclude arguments provided. Dry run complete — nothing written.")
        return

    # Warn loudly about any exclude entry that doesn't match the input.
    pair_set = set(pairs)
    misses = [p for p in exclude_pairs if p not in pair_set]
    if misses:
        print("WARNING: the following --exclude entries do not match any "
              "(league, season) pair in the input index:")
        for league, season in misses:
            print(f"  {league!r}::{season!r}")
        print("These exclusions will have no effect.")
        print()

    filtered, dropped_counts = filter_index(index_data, exclude_pairs)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(filtered, fh)

    total_dropped = sum(dropped_counts.values())
    total_out = len(filtered["matches"])
    print(f"Writing filtered index to {out_path}")
    print(f"  excluded pairs:")
    if dropped_counts:
        for pair, n in sorted(dropped_counts.items()):
            print(f"    {pair[0]!r}::{pair[1]!r}  -{n:,}")
    else:
        print("    (none matched)")
    print(f"  total in:      {total_in:,}")
    print(f"  total dropped: {total_dropped:,}")
    print(f"  total out:     {total_out:,}")


if __name__ == "__main__":
    main()
