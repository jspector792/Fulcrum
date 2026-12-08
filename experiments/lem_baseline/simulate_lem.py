"""Simulate the test fixtures with a trained LEM and write game_diagnostics inputs.

Each fixture is seeded with its first --seed_events real events (LEM's
seq_len = 3 context, so the model sees exactly those events plus the game
state after them), then rolled out with lem_core.simulate until game_end.

Writes to --out_dir (pass a folder named "simulations"):
    epl_2024_2025.csv          one row per (fixture, rollout); schema read by
                               figure_scripts/game_diagnostics.py
    delta_t_by_event_base.csv  per LEM event type: reference (real post-seed
                               events of the same fixtures) vs generated counts
                               and inter-event times, in MINUTES like FULCRUM's
    traces.parquet             every generated event
    run_summary.json

Definitions mirror FULCRUM's simulate_season.py / goal_experiments_simplified.py:
  * home/away_score_actual come from matches.json (so they include own goals);
  * total_events_actual counts every event of the real match (here in the LEM
    event standard), total_events_simulated counts generated events only;
  * reference counts are scaled by rollouts_per_game.

Usage:
    python experiments/lem_baseline/simulate_lem.py --data_dir out/lem_baseline/data \
        --model_dir out/lem_baseline/holdout_mlp10m \
        --out_dir out/lem_baseline/holdout_mlp10m/simulations --rollouts_per_game 1
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from lem_core import (CONTEXT_VARS, EVENT_TYPES, EVENT_VARS, MLP, N_EVENT, UNK, build_match_features,
                      n_params, simulate)


def summarize(values: np.ndarray) -> dict:
    if len(values) == 0:
        return {"count": 0, "mean": 0.0, "median": 0.0, "p90": 0.0}
    return {"count": int(len(values)), "mean": float(values.mean()),
            "median": float(np.median(values)), "p90": float(np.quantile(values, 0.9))}


def delta_rows(ref_e: np.ndarray, ref_t: np.ndarray, gen_e: np.ndarray, gen_t: np.ndarray, rollouts: int):
    rows = []
    for e_id, name in enumerate(EVENT_TYPES):
        r, g = summarize(ref_t[ref_e == e_id] / 60.0), summarize(gen_t[gen_e == e_id] / 60.0)
        if r["count"] == 0 and g["count"] == 0:
            continue
        rows.append({
            "event_base": name,
            "reference_count": r["count"], "reference_count_scaled": r["count"] * rollouts,
            "generated_count": g["count"],
            "delta_count_vs_scaled_reference": g["count"] - r["count"] * rollouts,
            "reference_mean_delta_t": r["mean"], "reference_median_delta_t": r["median"],
            "reference_p90_delta_t": r["p90"],
            "generated_mean_delta_t": g["mean"], "generated_median_delta_t": g["median"],
            "generated_p90_delta_t": g["p90"],
        })
    return sorted(rows, key=lambda row: -row["generated_count"])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir", type=Path, required=True)
    p.add_argument("--model_dir", type=Path, required=True)
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--checkpoint", default="ckpt_best.pt")
    p.add_argument("--results_name", default="epl_2024_2025.csv")
    p.add_argument("--seed_events", type=int, default=3)
    p.add_argument("--rollouts_per_game", type=int, default=1)
    p.add_argument("--max_steps", type=int, default=6000)
    p.add_argument("--first_half_force_minute", type=int, default=52)
    p.add_argument("--game_end_force_minute", type=int, default=97)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--allow_tf32", action="store_true", help="TF32 matmuls on Ampere+ GPUs.")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    if args.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    cfg = json.loads((args.model_dir / "model_config.json").read_text())
    model = MLP(cfg["seq_len"], cfg["hidden"], dropout_rate=cfg["dropout"])
    model.load_state_dict(torch.load(args.model_dir / args.checkpoint, map_location="cpu", weights_only=True))
    model.to(device).eval()
    print(f"loaded {args.checkpoint}: {n_params(model):,} parameters")

    fixtures = pd.read_csv(args.data_dir / "test_fixtures.csv")
    test = pd.read_parquet(args.data_dir / "test.parquet")
    by_match = {mid: g[EVENT_VARS + CONTEXT_VARS].to_numpy(np.int16) for mid, g in test.groupby("match_id", sort=False)}
    fixtures = fixtures[fixtures.match_id.isin(by_match)].reset_index(drop=True)

    k = args.seed_events
    seeds, ref_e, ref_t, n_actual = [], [], [], []
    for mid in fixtures.match_id:
        ev = by_match[mid]
        feats, _ = build_match_features(ev, cfg["seq_len"])
        # Input for the event after the seed: context = state after event k-1,
        # c1..c3 = the k most recent seed events (k == seq_len by default).
        seeds.append(np.concatenate([np.full(N_EVENT, UNK, dtype=np.int16), feats[k]]))
        ref_e.append(ev[k:, 1])
        ref_t.append(ev[k:, 4])
        n_actual.append(len(ev))
    R = args.rollouts_per_game
    X0 = torch.from_numpy(np.repeat(np.stack(seeds), R, axis=0)).to(device)

    gen = torch.Generator(device=device).manual_seed(args.seed)
    t0 = time.time()
    out = simulate(model, X0, args.max_steps, args.first_half_force_minute, args.game_end_force_minute, gen)
    elapsed = time.time() - t0
    trace = pd.DataFrame(out["trace"], columns=out["trace_columns"])
    print(f"simulated {len(X0)} games ({out['finished'].mean():.1%} finished) in {elapsed:.0f}s")

    game = np.arange(len(X0))
    fx = fixtures.iloc[game // R].reset_index(drop=True)
    counts = trace.groupby("game").size().reindex(game, fill_value=0).to_numpy()
    results = pd.DataFrame({
        "match_week": fx.match_week, "home_team": fx.home_team, "away_team": fx.away_team,
        "match_id": fx.match_id, "simulation_id": game % R,
        "home_score_actual": fx.home_score_actual, "away_score_actual": fx.away_score_actual,
        "home_score_simulated": out["home_goals"], "away_score_simulated": out["away_goals"],
        "total_events_actual": np.asarray(n_actual)[game // R], "total_events_simulated": counts,
        "finished": out["finished"],
    })
    results.to_csv(args.out_dir / args.results_name, index=False)

    pd.DataFrame(delta_rows(np.concatenate(ref_e), np.concatenate(ref_t), trace.e.to_numpy(), trace.t.to_numpy(), R)) \
        .to_csv(args.out_dir / "delta_t_by_event_base.csv", index=False)

    trace.insert(1, "match_id", fixtures.match_id.to_numpy()[trace.game.to_numpy() // R])
    trace.insert(2, "simulation_id", trace.game.to_numpy() % R)
    trace["event"] = np.asarray(EVENT_TYPES)[trace.e.to_numpy()]
    trace.to_parquet(args.out_dir / "traces.parquet", index=False)

    (args.out_dir / "run_summary.json").write_text(json.dumps({
        "games": int(len(X0)), "fixtures": int(len(fixtures)), "rollouts_per_game": R,
        "finished_fraction": float(out["finished"].mean()), "sim_seconds": elapsed,
        "model": cfg, "args": {k_: str(v) for k_, v in vars(args).items()},
    }, indent=2))
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()
