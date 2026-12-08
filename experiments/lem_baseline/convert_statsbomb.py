"""Convert raw StatsBomb event JSON to the LEM event standard.

One row per kept event, with columns:
    match_id, h, e, x, y, t, a, p, m, s, hg, ag, hr, ar, hy, ay
where h/e/x/y/t/a are the event (home side, LEM type id, 0-100 coordinates,
seconds since the previous kept event clipped to [0, 100], success flag), and
p/m/s/hg/... are the game state *before* the event: half, real clock of the
previous event (as upstream), and goals/cards counted exactly the way
lem_core.simulate counts them (goals = shots with a=1, so own goals are not
counted). Every mapping decision is in
`map_event` and documented in README.md ("Judgement calls").

Splits mirror the FULCRUM holdout model:
    train/val  matches of --holdout_index, split by megatron's own rule
               (data/statsbomb_sequence.py:_train_val_indices: index order,
               random.Random(42).shuffle, first round(0.1 * N) -> val)
    test       --test_league / --test_season matches from --full_index

Usage (from the supplement root):
    python experiments/lem_baseline/convert_statsbomb.py \
        --raw_root data/raw \
        --holdout_index data/processed_fused/statsbomb_holdout_index.json \
        --full_index data/processed_fused/statsbomb_entity_active_spatial_index.json \
        --out_dir out/lem_baseline/data --workers 16
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from lem_core import CONTEXT_VARS, EVENT_ID, EVENT_VARS, GAME_END_ID, FIRST_HALF_END_ID, RED_ID, SHOT_IDS, YELLOW_ID

# Pass length (StatsBomb yards) at or above which a pass is a long_pass.
# Wyscout defines a long pass as >= 45 m; 45 m = 49.2 yd.
LONG_PASS_YARDS = 49.2
MAX_T = 100
SB_PITCH_X, SB_PITCH_Y = 120.0, 80.0

SET_PIECE_PASS = {"Throw-in": "throw_in", "Corner": "corner", "Goal Kick": "goal_kick", "Free Kick": "free_kick"}
GK_SAVE = {"Shot Saved", "Shot Saved Off T", "Shot Saved To Post", "Penalty Saved", "Penalty Saved To Post", "Save"}
GK_FACED = {"Shot Faced", "Goal Conceded", "Penalty Conceded"}
GK_EXIT = {"Keeper Sweeper", "Collected", "Punch", "Smother"}
SUCCESS_OUTCOMES = {"Won", "Success", "Success In Play", "Success Out", "Success To Team", "Complete"}
SHOT_BODY = {"Head": "head_shot", "Other": "head_shot", "Right Foot": "right_foot_shot", "Left Foot": "left_foot_shot"}
# Event types that have no LEM counterpart and are dropped.
DROPPED_TYPES = {
    "Ball Receipt*", "Pressure", "Ball Recovery", "Foul Won", "Starting XI", "Half Start",
    "Substitution", "Tactical Shift", "Player On", "Player Off", "Own Goal For", "Error",
    "Camera On", "Camera off", "Camera Off", "Half End",
}


def _name(d: Optional[Dict[str, Any]], *keys: str) -> Optional[str]:
    for k in keys:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d.get("name") if isinstance(d, dict) else None


def _card(event: Dict[str, Any]) -> Optional[str]:
    card = _name(event.get("foul_committed"), "card") or _name(event.get("bad_behaviour"), "card")
    if card in {"Red Card", "Second Yellow"}:
        return "red_card"
    if card == "Yellow Card":
        return "yellow_card"
    return None


def map_event(event: Dict[str, Any]) -> Optional[Tuple[str, int]]:
    """Return (LEM type, success flag) for a StatsBomb event, or None to drop it."""
    etype = _name(event, "type")
    if etype in DROPPED_TYPES:
        return None

    card = _card(event)
    if card is not None:  # upstream overrides type_primary with the card
        return card, 0

    if etype == "Pass":
        p = event.get("pass") or {}
        a = 0 if p.get("outcome") else 1
        label = SET_PIECE_PASS.get(_name(p, "type"), "pass")
        # Upstream order: set-piece type first, then the cross flag, then the
        # long-pass flag, each overriding the previous.
        if p.get("cross"):
            label = "cross"
        if (p.get("length") or 0.0) >= LONG_PASS_YARDS:
            label = "long_pass"
        return label, a
    if etype == "Shot":
        s = event.get("shot") or {}
        return SHOT_BODY.get(_name(s, "body_part"), "right_foot_shot"), int(_name(s, "outcome") == "Goal")
    if etype == "Carry":
        return "carry", 1
    if etype == "Duel":
        d = event.get("duel") or {}
        if _name(d, "type") == "Aerial Lost":
            return "aerial_duel", 0
        return "defensive_duel", int(_name(d, "outcome") in SUCCESS_OUTCOMES)
    if etype == "50/50":
        return "loose_ball_duel", int(_name(event.get("50_50"), "outcome") in SUCCESS_OUTCOMES)
    if etype == "Dribble":
        return "dribble", int(_name(event.get("dribble"), "outcome") in SUCCESS_OUTCOMES)
    if etype == "Dribbled Past":
        return "defensive_duel", 0
    if etype == "Dispossessed":
        return "offensive_duel", 0
    if etype == "Clearance":
        return "clearance", 1
    if etype == "Interception":
        return "interception", int(_name(event.get("interception"), "outcome") in SUCCESS_OUTCOMES)
    if etype == "Block":
        return "interception", 1
    if etype == "Miscontrol":
        return "touch", 0
    if etype == "Shield":
        return "touch", 1
    if etype == "Goal Keeper":
        gk = _name(event.get("goalkeeper"), "type")
        if gk in GK_SAVE:
            return "save", 1
        if gk in GK_FACED:
            return "shot_against", int(gk == "Shot Faced")
        if gk in GK_EXIT:
            return "goalkeeper_exit", int(_name(event.get("goalkeeper"), "outcome") in SUCCESS_OUTCOMES | {None})
        return None
    if etype == "Foul Committed":
        return "infraction", 0
    if etype == "Offside":
        return "offside", 0
    if etype == "Own Goal Against":
        return "own_goal", 0
    if etype in {"Injury Stoppage", "Referee Ball-Drop"}:
        return "game_interruption", 1
    if etype == "Bad Behaviour":  # no card -> nothing to record
        return None
    return None


def _xy(event: Dict[str, Any]) -> Optional[Tuple[int, int]]:
    loc = event.get("location")
    if not loc or len(loc) < 2:
        return None
    x = int(round(min(max(loc[0] / SB_PITCH_X, 0.0), 1.0) * 100))
    y = int(round(min(max(loc[1] / SB_PITCH_Y, 0.0), 1.0) * 100))
    return x, y


def convert_match(events: List[Dict[str, Any]], home_team_id: int) -> Tuple[np.ndarray, Counter]:
    """LEM-standard rows (n, 15) for one match, plus a (StatsBomb -> LEM) mapping tally."""
    tally: Counter = Counter()
    rows: List[List[int]] = []
    clock_prev = 0  # clock (s) of the previous kept event; reset to 45:00 at half time
    p = 0
    hg = ag = hr = ar = hy = ay = 0
    last_xy = (50, 50)
    last_h = 1

    def emit(h: int, e: int, x: int, y: int, t: int, a: int) -> None:
        rows.append([h, e, x, y, t, a, p, clock_prev // 60, clock_prev % 60, hg, ag, hr, ar, hy, ay])

    events = sorted(events, key=lambda ev: ev.get("index", 0))
    for period in (1, 2):
        period_events = [ev for ev in events if ev.get("period") == period]
        for ev in period_events:
            mapped = map_event(ev)
            tally[(_name(ev, "type"), mapped[0] if mapped else "<dropped>")] += 1
            if mapped is None:
                continue
            label, a = mapped
            h = int((ev.get("team") or {}).get("id") == home_team_id)
            xy = _xy(ev) or last_xy
            clock = int(ev.get("minute", 0)) * 60 + int(ev.get("second", 0))
            t = int(min(max(clock - clock_prev, 0), MAX_T))
            e = EVENT_ID[label]
            emit(h, e, xy[0], xy[1], t, a)
            # State after the event.
            # Upstream builds the m/s context from the real clock of the previous
            # event (not the sum of clipped gaps), so the simulator's clock runs
            # slightly slow whenever a real gap exceeded 100 s. max() keeps it
            # monotonic when StatsBomb timestamps tie or step back.
            clock_prev = max(clock_prev, clock)
            if e in SHOT_IDS and a == 1:
                hg, ag = hg + h, ag + (1 - h)
            hy, ay = hy + (e == YELLOW_ID) * h, ay + (e == YELLOW_ID) * (1 - h)
            hr, ar = hr + (e == RED_ID) * h, ar + (e == RED_ID) * (1 - h)
            last_xy, last_h = xy, h
        # Upstream appends a copy of each period's last event as the end token.
        end_id = FIRST_HALF_END_ID if period == 1 else GAME_END_ID
        emit(last_h, end_id, last_xy[0], last_xy[1], 0, 0)
        tally[("<period end>", "first_half_end" if period == 1 else "game_end")] += 1
        p += 1
        clock_prev = 45 * 60
    return np.asarray(rows, dtype=np.int16), tally


# ── Split assignment ──────────────────────────────────────────────────────────

def megatron_train_val(index_matches: List[Dict[str, Any]], val_ratio: float = 0.1, seed: int = 42):
    """Replicates data/statsbomb_sequence.py:_train_val_indices exactly."""
    n = len(index_matches)
    indices = list(range(n))
    random.Random(seed).shuffle(indices)
    val_count = max(1, int(round(n * val_ratio)))
    if val_count >= n:
        val_count = max(1, n // 5 or 1)
    return [index_matches[i] for i in indices[val_count:]], [index_matches[i] for i in indices[:val_count]]


def _load_matches_meta(path: Path) -> Dict[str, Dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return {str(m["match_id"]): m for m in json.load(fh)}


def build_raw_lookup(raw_root: Path) -> Dict[str, Path]:
    """match_id -> events JSON path, over the whole raw tree.

    Matches are located by id rather than by the index's league/season strings,
    because raw folder names can differ from the names stored in the index
    (e.g. FA WSL: "England - FAWSL (FA Women's Super League)" on disk vs
    "England - FA Women's Super League" in the index).
    """
    lookup: Dict[str, Path] = {}
    for path in raw_root.glob("*/*/events/*.json"):
        if path.stem in lookup:
            raise SystemExit(f"match_id {path.stem} appears twice in the raw tree: {lookup[path.stem]} and {path}")
        lookup[path.stem] = path
    return lookup


def _matches_json_for(events_path: Path) -> Path:
    return events_path.parent.parent / "matches.json"


_META_CACHE: Dict[str, Dict[str, Dict[str, Any]]] = {}


def _convert_job(job: Tuple[str, str]) -> Tuple[str, Optional[np.ndarray], Counter, Optional[str]]:
    match_id, events_path = job
    try:
        if not events_path:
            raise FileNotFoundError("match not found in raw tree")
        mj = _matches_json_for(Path(events_path))
        meta = _META_CACHE.setdefault(str(mj), _load_matches_meta(mj))
        home_id = int(meta[match_id]["home_team"]["home_team_id"])
        with open(events_path, encoding="utf-8") as fh:
            events = json.load(fh)
        rows, tally = convert_match(events, home_id)
        return match_id, rows, tally, None
    except Exception as exc:  # report and skip; counted in the manifest
        return match_id, None, Counter(), f"{type(exc).__name__}: {exc}"


def convert_split(name: str, matches: List[Dict[str, Any]], lookup: Dict[str, Path],
                  args: argparse.Namespace, out_dir: Path) -> Dict[str, Any]:
    jobs = [(str(m["match_id"]), str(lookup.get(str(m["match_id"]), ""))) for m in matches]
    frames, tally, errors = [], Counter(), {}
    with Pool(args.workers) as pool:
        for k, (match_id, rows, t, err) in enumerate(pool.imap(_convert_job, jobs, chunksize=8)):
            if err:
                errors[match_id] = err
                continue
            df = pd.DataFrame(rows, columns=EVENT_VARS + CONTEXT_VARS).astype(np.int8)
            df.insert(0, "match_id", np.int64(match_id))
            frames.append(df)
            tally.update(t)
            if (k + 1) % 1000 == 0:
                print(f"  [{name}] {k + 1}/{len(jobs)} matches", flush=True)
    if not frames:
        raise SystemExit(f"[{name}] no matches converted; first errors: {list(errors.items())[:5]}")
    data = pd.concat(frames, ignore_index=True)
    data.to_parquet(out_dir / f"{name}.parquet", index=False)
    pd.DataFrame([(sb, lem, c) for (sb, lem), c in sorted(tally.items(), key=lambda kv: -kv[1])],
                 columns=["statsbomb_type", "lem_type", "count"]).to_csv(out_dir / f"mapping_tally_{name}.csv", index=False)
    n_matches = int(data.match_id.nunique())
    print(f"  [{name}] {n_matches} matches, {len(data):,} events ({len(data) / n_matches:.0f}/match), "
          f"{len(errors)} errors", flush=True)
    for mid, err in list(errors.items())[:10]:
        print(f"    error {mid}: {err}")
    return {"requested": len(matches), "matches": n_matches, "events": int(len(data)),
            "events_per_match": len(data) / n_matches, "errors": errors}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw_root", type=Path, required=True)
    p.add_argument("--holdout_index", type=Path, required=True)
    p.add_argument("--full_index", type=Path, required=True)
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--test_league", default="England - Premier League")
    p.add_argument("--test_season", default="2024_2025")
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--split_seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max_error_frac", type=float, default=0.01,
                   help="Exit non-zero if more than this fraction of any split fails to convert.")
    p.add_argument("--max_matches", type=int, default=None, help="Debug: cap matches per split.")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    holdout_index = json.loads(args.holdout_index.read_text())
    holdout = holdout_index["matches"]
    full = json.loads(args.full_index.read_text())["matches"]
    train, val = megatron_train_val(holdout, args.val_ratio, args.split_seed)
    test = [m for m in full if m.get("league") == args.test_league and str(m.get("season")) == args.test_season]
    if not test:
        raise SystemExit(f"no {args.test_league!r} {args.test_season!r} matches in {args.full_index}")
    leaked = {str(m["match_id"]) for m in test} & {str(m["match_id"]) for m in holdout}
    if leaked:
        raise SystemExit(f"{len(leaked)} test matches are in the holdout training index; wrong index?")
    if args.max_matches:
        train, val, test = train[:args.max_matches], val[:args.max_matches], test[:args.max_matches]

    print(f"Indexing raw tree under {args.raw_root} ...", flush=True)
    lookup = build_raw_lookup(args.raw_root)
    print(f"  {len(lookup):,} event files", flush=True)

    manifest: Dict[str, Any] = {
        "args": {k: str(v) for k, v in vars(args).items()},
        "holdout_index_matches": len(holdout),
        "holdout_index_match_count_field": holdout_index.get("match_count"),
    }
    failed = []
    for name, matches in (("train", train), ("val", val), ("test", test)):
        print(f"Converting {name}: {len(matches)} matches", flush=True)
        manifest[name] = convert_split(name, matches, lookup, args, args.out_dir)
        if len(manifest[name]["errors"]) > args.max_error_frac * len(matches):
            failed.append(name)

    # Fixture table for the test split (actual scores come from matches.json,
    # as in simulate_season.py, so they include own goals).
    fixtures = []
    for m in test:
        mid = str(m["match_id"])
        if mid not in lookup:
            continue
        mj = _matches_json_for(lookup[mid])
        meta = _META_CACHE.setdefault(str(mj), _load_matches_meta(mj))[mid]
        fixtures.append({
            "match_id": int(mid), "match_week": int(meta.get("match_week", 0)),
            "home_team": meta["home_team"]["home_team_name"], "away_team": meta["away_team"]["away_team_name"],
            "home_score_actual": int(meta.get("home_score", 0)), "away_score_actual": int(meta.get("away_score", 0)),
        })
    pd.DataFrame(fixtures).to_csv(args.out_dir / "test_fixtures.csv", index=False)
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Wrote {args.out_dir}")
    if failed:
        raise SystemExit(f"conversion error rate above {args.max_error_frac:.0%} in: {', '.join(failed)} "
                         f"(see {args.out_dir / 'manifest.json'})")


if __name__ == "__main__":
    main()
