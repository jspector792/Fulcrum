"""
Build an index of rare-event sequences for lazy loading by the dataloader.

Outputs a dict with four parallel lists:
    match_ind          : int   - position of the match in the input dataset index
    sequence_start_stop: tuple - (start, end) token indices within that match
    rare_event         : str   - human-readable token name of the rare event
    rare_event_index   : int   - absolute index of the rare event within the match
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from collections import Counter
from typing import Dict, List, Set, Tuple

import torch
import pickle
import json


def find_rare_token_ids(
    dat: dict,
    meta: dict,
    threshold_pct: float = 0.1,
) -> Tuple[Set[int], Dict[int, str]]:
    """
    Return the set of rare token ids and a id->name mapping for them.
    Rare = occurring less than threshold_pct % of all events.
    """
    total_counts: Counter = Counter()
    for match_tokens in dat["tokens"]:
        total_counts.update(match_tokens.tolist())

    total_events = sum(total_counts.values())
    threshold = (threshold_pct / 100.0) * total_events

    id_to_token = meta["events"]["id_to_token"]
    rare_ids = {tok_id for tok_id, count in total_counts.items() if count < threshold}
    rare_id_to_name = {
        tok_id: (id_to_token[tok_id] if tok_id < len(id_to_token) else f"<id:{tok_id}>")
        for tok_id in rare_ids
    }

    print(f"Total events:       {total_events:,}")
    print(f"Threshold ({threshold_pct}%):  {threshold:,.0f}")
    print(f"Rare token types:   {len(rare_ids)}")
    for tok_id, name in sorted(rare_id_to_name.items(), key=lambda x: total_counts[x[0]]):
        print(f"  {name:<40} {total_counts[tok_id]:>6,}")

    return rare_ids, rare_id_to_name


def sample_window(
    match_len: int,
    event_pos: int,
    short_len: int = 250,
    long_len: int = 1000,
    long_prob: float = 0.1,
    rng: random.Random = None,
) -> Tuple[int, int]:
    """
    Sample a window [start, end) around event_pos.
    The rare event is placed at a uniformly random position within the window.
    Window length is long_len with probability long_prob, else short_len.
    """
    win_len = long_len if rng.random() < long_prob else short_len
    win_len = min(win_len, match_len)

    # Place the rare event at a random offset within the window
    offset = rng.randint(0, win_len - 1)
    start  = event_pos - offset
    end    = start + win_len

    # Clamp to match boundaries
    if start < 0:
        start, end = 0, win_len
    if end > match_len:
        end   = match_len
        start = max(0, match_len - win_len)

    return start, end


def build_rare_event_index(
    dat: dict,
    meta: dict,
    threshold_pct: float = 0.1,
    max_per_token: int = 4_000,
    short_len: int = 250,
    long_len: int = 1000,
    long_prob: float = 0.1,
    seed: int = 42,
) -> Dict[str, list]:
    """
    Scan all matches for rare events and build a lightweight index for the
    dataloader to use. No token tensors are stored — just coordinates.

    Args:
        dat:           Loaded dataset dict.
        meta:          Loaded metadata dict.
        threshold_pct: Rarity threshold as a percentage of total events.
        max_per_token: Max sequences per rare token type (all taken if fewer exist).
        short_len:     Short window length in events (used 1 - long_prob of the time).
        long_len:      Long window length in events (used long_prob of the time).
        long_prob:     Probability of sampling a long window.
        seed:          Random seed for reproducibility.

    Returns:
        Dict with parallel lists:
            match_ind           - match index in dat['tokens']
            sequence_start_stop - (start, end) slice within that match
            rare_event          - token name string
            rare_event_index    - absolute event index within the match
    """
    rng = random.Random(seed)
    rare_ids, rare_id_to_name = find_rare_token_ids(dat, meta, threshold_pct)

    # First pass: collect all occurrences of each rare token
    # occurrences[tok_id] = list of (match_idx, event_pos)
    occurrences: Dict[int, List[Tuple[int, int]]] = {tid: [] for tid in rare_ids}
    for match_idx, match_tokens in enumerate(dat["tokens"]):
        for event_pos, tok_id in enumerate(match_tokens.tolist()):
            if tok_id in rare_ids:
                occurrences[tok_id].append((match_idx, event_pos))

    # Second pass: subsample each token type to max_per_token
    selected: List[Tuple[int, int, int]] = []   # (match_idx, event_pos, tok_id)
    for tok_id, occ_list in occurrences.items():
        if len(occ_list) > max_per_token:
            sampled = rng.sample(occ_list, max_per_token)
        else:
            sampled = occ_list
        name = rare_id_to_name[tok_id]
        print(f"  {name:<40} {len(occ_list):>6,} occurrences → {len(sampled):>5,} selected")
        selected.extend((match_idx, event_pos, tok_id) for match_idx, event_pos in sampled)

    print(f"\nTotal rare event positions: {len(selected):,}")

    # Third pass: sample windows and build the output index
    match_ind:           List[int]        = []
    sequence_start_stop: List[Tuple[int, int]] = []
    rare_event:          List[str]        = []
    rare_event_index:    List[int]        = []
    sequence_length:     List[int]        = []

    for match_idx, event_pos, tok_id in selected:
        match_len = len(dat["tokens"][match_idx])

        start, end = sample_window(
            match_len, event_pos,
            short_len=short_len,
            long_len=long_len,
            long_prob=long_prob,
            rng=rng,
        )

        match_ind.append(match_idx)
        sequence_start_stop.append((start, end))
        rare_event.append(rare_id_to_name[tok_id])
        rare_event_index.append(event_pos)
        sequence_length.append(end-start)

    print(f"Index built: {len(match_ind):,} entries.")

    return {
        "match_ind":           match_ind,
        "rare_event":          rare_event,
        "rare_event_index":    rare_event_index,
    }


def load_index_as_dat(index_path: str, meta_path: str) -> Tuple[dict, dict]:
    """
    Load every match listed in a dataset index, in index order.

    Returns (dat, meta), where dat["tokens"][i] and dat["delta_t"][i] belong to
    the i-th match of the index. Match positions in the resulting curriculum
    index therefore line up with the positions train.py uses when it loads the
    same index (StatsBombMatchDataset), so an index built from a filtered index
    (e.g. the held-out index) must be paired with that same filtered index.
    """
    repo_root = Path(__file__).resolve().parent.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from data.statsbomb_dataset import StatsBombMatchDataset

    if not Path(index_path).exists():
        raise FileNotFoundError(f"Index not found: {index_path}")
    ds = StatsBombMatchDataset(meta_path=Path(meta_path), index_path=Path(index_path))
    n = len(ds)
    print(f"Loading {n:,} matches from {index_path}")
    dat = {
        "tokens":  [ds.get_tokens(i) for i in range(n)],
        "delta_t": [ds.get_delta_t(i) for i in range(n)],
    }
    return dat, ds.meta


def parse_args(default_output: str) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    p.add_argument("--index_path", default="data/processed_fused/statsbomb_entity_active_spatial_index.json",
                   help="dataset index to build from (use the held-out index for held-out runs)")
    p.add_argument("--meta_path", default="data/processed_fused/meta_statsbomb_entity_active_spatial.pkl")
    p.add_argument("--output", default=default_output)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threshold_pct", type=float, default=0.1)
    p.add_argument("--max_per_token", type=int, default=4_000)
    return p.parse_args()


# ── usage ─────────────────────────────────────────────────────────────────────
# Full index (base and in-sample models):
#   python data/get_rare_sequences.py
# Held-out index (held-out model):
#   python data/get_rare_sequences.py \
#       --index_path data/processed_fused/statsbomb_holdout_index.json \
#       --output     data/processed_fused/rare_event_index_holdout.json

if __name__ == "__main__":
    args = parse_args("data/processed_fused/rare_event_index.json")
    dat, meta = load_index_as_dat(args.index_path, args.meta_path)

    rare_index = build_rare_event_index(
        dat, meta,
        threshold_pct=args.threshold_pct,
        max_per_token=args.max_per_token,
        seed=args.seed,
    )

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(rare_index, f)
    print(f"Wrote {args.output}")