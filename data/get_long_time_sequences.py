"""
Build an index of long-time-gap sequences for lazy loading by the dataloader.

Mirrors data/get_rare_sequences.py but selects positions by the magnitude of
their delta_t (top top_pct percentile) instead of rare token types. The output
JSON has the SAME keys as the rare-event index so RareEventWindowedDataset can
consume either file unchanged:
    match_ind        : int  - index of the match in dat['tokens']
    rare_event       : str  - token name at the long-delta position (label only)
    rare_event_index : int  - absolute event index within the match
"""

from __future__ import annotations

import random
from typing import Dict, List, Tuple

import torch
import pickle
import json


def find_long_time_threshold(dat: dict, top_pct: float = 1.0) -> float:
    """
    Return the delta_t value at the (1 - top_pct/100) quantile across all
    matches. Positions whose delta_t exceeds the threshold are considered
    "long-time" positions.

    Args:
        dat:     Loaded dataset dict (with key 'delta_t' — a list of per-match
                 tensors in minutes).
        top_pct: Percentage cutoff. top_pct=1.0 means keep the top 1% of
                 deltas (those above the 99th percentile).
    """
    all_deltas = torch.cat([dt.float().flatten() for dt in dat["delta_t"]])
    if all_deltas.numel() == 0:
        raise ValueError("No delta_t entries found in dataset.")
    q = max(0.0, min(1.0, 1.0 - top_pct / 100.0))
    threshold = float(torch.quantile(all_deltas, q).item())
    n_above = int((all_deltas > threshold).sum().item())
    print(f"Total delta_t entries:      {all_deltas.numel():,}")
    print(f"Top {top_pct}% threshold:        {threshold:.4f} minutes")
    print(f"Entries above threshold:    {n_above:,}")
    return threshold


def sample_window(
    match_len: int,
    event_pos: int,
    short_len: int = 250,
    long_len: int = 1000,
    long_prob: float = 0.1,
    rng: random.Random = None,
) -> Tuple[int, int]:
    """Sample a window [start, end) around event_pos. Mirrors get_rare_sequences."""
    win_len = long_len if rng.random() < long_prob else short_len
    win_len = min(win_len, match_len)
    offset = rng.randint(0, win_len - 1)
    start = event_pos - offset
    end = start + win_len
    if start < 0:
        start, end = 0, win_len
    if end > match_len:
        end = match_len
        start = max(0, match_len - win_len)
    return start, end


def build_long_time_index(
    dat: dict,
    meta: dict,
    top_pct: float = 1.0,
    max_total: int = 200_000,
    short_len: int = 250,
    long_len: int = 1000,
    long_prob: float = 0.1,
    seed: int = 42,
) -> Dict[str, list]:
    """
    Scan all matches for positions whose delta_t is in the top top_pct% and
    build a lightweight index for the dataloader. No token tensors are stored
    — just (match_idx, position) coordinates plus the token name at that
    position (purely for human inspection of the resulting index).

    Args:
        dat:        Loaded dataset dict.
        meta:       Loaded metadata dict.
        top_pct:    Percentile cutoff (1.0 = top 1%).
        max_total:  Hard cap on total entries to keep (subsampled uniformly).
        short_len:  Short window length in events.
        long_len:   Long window length in events.
        long_prob:  Probability of sampling a long window.
        seed:       Random seed for reproducibility.

    Returns:
        Dict with the SAME keys as build_rare_event_index so the existing
        RareEventWindowedDataset can load this file directly.
    """
    rng = random.Random(seed)
    threshold = find_long_time_threshold(dat, top_pct)
    id_to_token = meta["events"]["id_to_token"]

    # First pass: collect all (match_idx, event_pos) where delta_t > threshold.
    occurrences: List[Tuple[int, int]] = []
    for match_idx, dt in enumerate(dat["delta_t"]):
        dt_t = dt.float().flatten()
        hits = (dt_t > threshold).nonzero(as_tuple=False).view(-1).tolist()
        for pos in hits:
            occurrences.append((match_idx, int(pos)))
    print(f"\nTotal long-time positions:  {len(occurrences):,}")

    if len(occurrences) > max_total:
        occurrences = rng.sample(occurrences, max_total)
        print(f"Subsampled to:              {len(occurrences):,}")

    match_ind: List[int] = []
    rare_event: List[str] = []           # token name at the long-delta position
    rare_event_index: List[int] = []

    for match_idx, event_pos in occurrences:
        match_len = len(dat["tokens"][match_idx])
        # Window not stored (matches get_rare_sequences final output shape),
        # but kept here for parity; RareEventWindowedDataset re-samples per epoch.
        _ = sample_window(
            match_len, event_pos,
            short_len=short_len,
            long_len=long_len,
            long_prob=long_prob,
            rng=rng,
        )
        tok_id = int(dat["tokens"][match_idx][event_pos].item())
        name = id_to_token[tok_id] if 0 <= tok_id < len(id_to_token) else f"<id:{tok_id}>"
        match_ind.append(int(match_idx))
        rare_event.append(name)
        rare_event_index.append(int(event_pos))

    print(f"Index built: {len(match_ind):,} entries.")
    return {
        "match_ind": match_ind,
        "rare_event": rare_event,
        "rare_event_index": rare_event_index,
    }


# ── usage ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    index = json.load(open("statsbomb_index.json"))
    dat = torch.load("./statsbomb_shards/statsbomb_shard_00000.pt")
    with open("meta_statsbomb.pkl", "rb") as f:
        meta = pickle.load(f)

    long_time_index = build_long_time_index(dat, meta, top_pct=1.0)

    with open("long_time_index.json", "w") as f:
        json.dump(long_time_index, f)
    print("Wrote long_time_index.json")
