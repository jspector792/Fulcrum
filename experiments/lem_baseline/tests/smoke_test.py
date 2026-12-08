"""End-to-end smoke test on synthetic StatsBomb-format data (CPU, ~1 min).

Builds a fake raw tree (two leagues, StatsBomb JSON layout), holdout/full
index files, then runs convert -> train (tiny MLP) -> simulate, and checks
the outputs have the schema game_diagnostics.py reads. It does not test
modelling quality.

    python experiments/lem_baseline/tests/smoke_test.py [--keep DIR]
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from convert_statsbomb import convert_match, map_event, megatron_train_val  # noqa: E402
from lem_core import EVENT_ID, MLP, n_params  # noqa: E402

TYPES = [
    ("Pass", 0.35), ("Ball Receipt*", 0.2), ("Carry", 0.2), ("Pressure", 0.08), ("Duel", 0.03),
    ("Clearance", 0.02), ("Interception", 0.01), ("Shot", 0.01), ("Goal Keeper", 0.01),
    ("Foul Committed", 0.01), ("Dribble", 0.01), ("Miscontrol", 0.01), ("Ball Recovery", 0.03),
    ("Block", 0.01), ("Dispossessed", 0.01), ("50/50", 0.005), ("Dribbled Past", 0.005),
]


def fake_event(rng: random.Random, idx: int, period: int, clock: int, team: int) -> dict:
    name = rng.choices([t for t, _ in TYPES], [w for _, w in TYPES])[0]
    ev = {"index": idx, "period": period, "minute": clock // 60, "second": clock % 60,
          "type": {"name": name}, "team": {"id": team}, "location": [rng.uniform(0, 120), rng.uniform(0, 80)]}
    if name == "Pass":
        ev["pass"] = {"length": rng.uniform(2, 70), "type": {"name": rng.choice(["Throw-in", "Corner", "Recovery", "Free Kick"])} if rng.random() < 0.15 else None,
                      "cross": rng.random() < 0.03}
        if ev["pass"]["type"] is None:
            del ev["pass"]["type"]
        if rng.random() < 0.2:
            ev["pass"]["outcome"] = {"name": "Incomplete"}
    elif name == "Shot":
        ev["shot"] = {"body_part": {"name": rng.choice(["Right Foot", "Left Foot", "Head"])},
                      "outcome": {"name": "Goal" if rng.random() < 0.12 else "Saved"}}
    elif name == "Duel":
        ev["duel"] = {"type": {"name": rng.choice(["Tackle", "Aerial Lost"])}, "outcome": {"name": "Won"}}
    elif name == "Goal Keeper":
        ev["goalkeeper"] = {"type": {"name": rng.choice(["Shot Saved", "Shot Faced", "Collected", "Goal Conceded"])}}
    elif name == "Foul Committed" and rng.random() < 0.15:
        ev["foul_committed"] = {"card": {"name": rng.choice(["Yellow Card", "Second Yellow", "Red Card"])}}
    return ev


def fake_match(rng: random.Random, home: int, away: int) -> list:
    events, idx = [{"index": 1, "period": 1, "minute": 0, "second": 0, "type": {"name": "Starting XI"}, "team": {"id": home}}], 2
    for period, (start, end) in ((1, (0, 47 * 60)), (2, (45 * 60, 93 * 60))):
        clock = start
        while clock < end:
            events.append(fake_event(rng, idx, period, clock, rng.choice([home, away])))
            idx += 1
            clock += rng.choice([0, 1, 2, 3, 4, 6, 10, 130])
        events.append({"index": idx, "period": period, "minute": clock // 60, "second": clock % 60,
                       "type": {"name": "Half End"}, "team": {"id": home}})
        idx += 1
    return events


def build_raw(root: Path, n_per_league: int = 12) -> None:
    rng = random.Random(0)
    index, mid = [], 1000
    # The FA WSL-style case: raw folder name differs from the index's league name.
    for league, folder, season in (("England - Premier League", "England - Premier League", "2023_2024"),
                                   ("England - Premier League", "England - Premier League", "2024_2025"),
                                   ("England - FA Women's Super League", "England - FAWSL (FA Women's Super League)", "2023_2024")):
        d = root / "raw" / folder / season
        (d / "events").mkdir(parents=True)
        matches = []
        for k in range(n_per_league):
            home, away = rng.sample(range(1, 21), 2)
            (d / "events" / f"{mid}.json").write_text(json.dumps(fake_match(rng, home, away)))
            matches.append({"match_id": mid, "match_week": k + 1, "home_score": rng.randint(0, 4), "away_score": rng.randint(0, 3),
                            "home_team": {"home_team_id": home, "home_team_name": f"Team{home}"},
                            "away_team": {"away_team_id": away, "away_team_name": f"Team{away}"}})
            index.append({"league": league, "season": season, "match_id": str(mid)})
            mid += 1
        (d / "matches.json").write_text(json.dumps(matches))
    full = {"matches": index}
    holdout = {"matches": [m for m in index if not (m["season"] == "2024_2025")]}
    (root / "full_index.json").write_text(json.dumps(full))
    (root / "holdout_index.json").write_text(json.dumps(holdout))


def unit_checks() -> None:
    # Paper parameter counts (seq_len 3, lib/lem.py MLP).
    assert n_params(MLP(3, [2220] * 3)) == 10_174_361
    assert n_params(MLP(3, [196] * 3)) == 104_961
    # A few mapping rules.
    assert map_event({"type": {"name": "Pass"}, "pass": {"length": 60}}) == ("long_pass", 1)
    assert map_event({"type": {"name": "Pass"}, "pass": {"type": {"name": "Corner"}, "cross": True, "length": 30}}) == ("cross", 1)
    assert map_event({"type": {"name": "Foul Committed"}, "foul_committed": {"card": {"name": "Second Yellow"}}}) == ("red_card", 0)
    assert map_event({"type": {"name": "Ball Receipt*"}}) is None
    # State bookkeeping: context is the state *before* the event.
    evs = [{"index": 1, "period": 1, "minute": 0, "second": 5, "type": {"name": "Shot"}, "team": {"id": 7},
            "shot": {"body_part": {"name": "Head"}, "outcome": {"name": "Goal"}}, "location": [110, 40]},
           {"index": 2, "period": 1, "minute": 0, "second": 9, "type": {"name": "Pass"}, "team": {"id": 8}, "pass": {"length": 5}},
           {"index": 3, "period": 2, "minute": 45, "second": 3, "type": {"name": "Pass"}, "team": {"id": 7}, "pass": {"length": 5}}]
    rows, _ = convert_match(evs, home_team_id=7)
    # cols: h e x y t a p m s hg ag ...
    assert rows[0, 1] == EVENT_ID["head_shot"] and rows[0, 9] == 0 and rows[1, 9] == 1, rows[:2]
    assert rows[1, 4] == 4 and rows[1, 8] == 5
    assert rows[2, 1] == EVENT_ID["first_half_end"]
    assert rows[3, 6] == 1 and rows[3, 7] == 45 and rows[3, 4] == 3, rows[3]
    assert rows[-1, 1] == EVENT_ID["game_end"]
    # Split rule replicates megatron's.
    tr, va = megatron_train_val([{"i": i} for i in range(100)])
    assert len(va) == 10 and len(tr) == 90
    print("unit checks passed")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", type=Path, default=None)
    args = ap.parse_args()
    unit_checks()
    root = args.keep or Path(tempfile.mkdtemp(prefix="lem_smoke_"))
    root.mkdir(parents=True, exist_ok=True)
    build_raw(root)
    py = sys.executable

    def run(*cmd):
        print("$", " ".join(map(str, cmd)))
        subprocess.run([py, *map(str, cmd)], check=True)

    run(HERE / "convert_statsbomb.py", "--raw_root", root / "raw", "--holdout_index", root / "holdout_index.json",
        "--full_index", root / "full_index.json", "--out_dir", root / "data", "--workers", 2)
    run(HERE / "train_lem.py", "--data_dir", root / "data", "--out_dir", root / "model", "--hidden", 64, 64, 64,
        "--epochs", 1, "--eval_every", 200, "--val_rows", 2000, "--max_batches", 400, "--batch_size", 256, "--device", "cpu")
    sims = root / "model" / "simulations"
    run(HERE / "simulate_lem.py", "--data_dir", root / "data", "--model_dir", root / "model", "--out_dir", sims,
        "--rollouts_per_game", 2, "--max_steps", 3000, "--device", "cpu")

    res = pd.read_csv(sims / "epl_2024_2025.csv")
    need = {"home_score_actual", "away_score_actual", "home_score_simulated", "away_score_simulated",
            "total_events_actual", "total_events_simulated", "match_week", "home_team", "away_team", "simulation_id"}
    assert need <= set(res.columns), need - set(res.columns)
    assert len(res) == 12 * 2, len(res)
    manifest = json.loads((root / "data" / "manifest.json").read_text())
    assert manifest["train"]["matches"] + manifest["val"]["matches"] == 24, manifest  # renamed folder found
    assert not manifest["train"]["errors"] and not manifest["val"]["errors"]
    dt = pd.read_csv(sims / "delta_t_by_event_base.csv")
    assert {"event_base", "reference_count_scaled", "generated_count", "reference_mean_delta_t",
            "generated_mean_delta_t"} <= set(dt.columns)
    print(res.describe().loc[["mean", "min", "max"]].to_string())
    print(f"smoke test passed; outputs in {root}")


if __name__ == "__main__":
    main()
