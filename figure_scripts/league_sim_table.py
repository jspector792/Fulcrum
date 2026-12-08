"""
Cross-model / cross-league simulation-accuracy summary.

Scrapes two simulation output directories --

    out/retrain_curriculum/fixed_05_finetune/simulations          (model: "base")
    out/retrain_curriculum/ablations/holdout_finetune/simulations (model: "holdout")

-- and, in each, looks for the four league result files:

    epl_2024_2025.csv       -> league: "Premier League"
    la_liga_2024_2025.csv   -> league: "La Liga"
    fawsl_2024_2025.csv     -> league: "FAWSL"
    liga_f_2024_2025.csv    -> league: "Liga F"

Each file is expected to have the same schema used elsewhere in this repo
(e.g. make_accuracy_figure.py / analyze_season_results.py):

    home_score_actual, away_score_actual,
    home_score_simulated, away_score_simulated,
    total_events_actual, total_events_simulated,
    match_week, home_team, away_team, [simulation_id]

For every (model, league) pair this script computes:

    avg_simulated_goals        -- mean total goals (home+away) per match, simulated
    goals_mean_diff             -- mean(actual total goals - simulated total goals)
    goals_wasserstein           -- Wasserstein distance, actual vs. simulated goal dists
    avg_simulated_events        -- mean total_events_simulated per match
    events_mean_diff            -- mean(total_events_actual - total_events_simulated)
    events_wasserstein          -- Wasserstein distance, actual vs. simulated event dists
    table_points_spearman_r     -- Spearman correlation between each team's actual vs.
                                    simulated league-table points (3/1/0 points scheme)
    table_points_spearman_p     -- p-value for that Spearman correlation

Output: one CSV, rows = (model, league), written to --output
(default: model_accuracy_summary.csv in the current directory).

Usage:
    python summarize_model_accuracy.py [--root PATH] [--output CSV_PATH]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wasserstein_distance

# ── Directories to scrape: (relative path, model label) ─────────────────────
MODEL_DIRS = [
    ("out/retrain_curriculum/fixed_05_finetune/simulations", "base"),
    ("out/retrain_curriculum/ablations/holdout_finetune/simulations", "holdout"),
]

# ── Files to look for in each directory: (filename, league label) ───────────
LEAGUE_FILES = [
    ("epl_2024_2025.csv", "Premier League"),
    ("la_liga_2024_2025.csv", "La Liga"),
    ("fa_wsl_2024_2025.csv", "FAWSL"),
    ("liga_f_2024_2025.csv", "Liga F"),
]


# ── Data loading ──────────────────────────────────────────────────────────────

def load_results(csv_path: Path) -> pd.DataFrame:
    """
    Load a season results CSV. If multiple simulation_ids are present, only
    the first (sorted) one is used, matching the convention used in
    make_accuracy_figure.py / analyze_season_results.py.
    """
    df = pd.read_csv(csv_path)
    if "simulation_id" not in df.columns:
        df["simulation_id"] = 0

    unique_ids = sorted(df["simulation_id"].unique())
    if len(unique_ids) > 1:
        chosen_id = unique_ids[0]
        print(f"    Multiple simulation_ids detected ({len(unique_ids)} rollouts); "
              f"using simulation_id={chosen_id}.")
        df = df[df["simulation_id"] == chosen_id].copy()
    return df


# ── League table (points) construction ───────────────────────────────────────

def compute_table_points(df: pd.DataFrame, score_prefix: str) -> dict:
    """
    Standard 3/1/0 points table, keyed by team, built from
    home_team/away_team and home_score_{prefix}/away_score_{prefix}.
    """
    home_col = f"home_score_{score_prefix}"
    away_col = f"away_score_{score_prefix}"
    points: dict = {}

    def _add(team, pts):
        points[team] = points.get(team, 0) + pts

    for _, row in df.iterrows():
        h_team, a_team = row["home_team"], row["away_team"]
        h_score, a_score = row[home_col], row[away_col]
        if h_score > a_score:
            _add(h_team, 3)
            _add(a_team, 0)
        elif h_score < a_score:
            _add(h_team, 0)
            _add(a_team, 3)
        else:
            _add(h_team, 1)
            _add(a_team, 1)
    return points


def table_points_spearman(df: pd.DataFrame) -> tuple:
    """
    Spearman correlation (r, p) between each team's actual-table points and
    simulated-table points. Teams are aligned by name; only teams present in
    both tables are used (should normally be the full team set either way).
    """
    actual_pts = compute_table_points(df, "actual")
    sim_pts = compute_table_points(df, "simulated")

    teams = sorted(set(actual_pts) & set(sim_pts))
    missing = (set(actual_pts) | set(sim_pts)) - set(teams)
    if missing:
        print(f"    Note: {len(missing)} team(s) missing from one of the two "
              f"tables and excluded from the correlation: {sorted(missing)}")

    actual_vec = [actual_pts[t] for t in teams]
    sim_vec = [sim_pts[t] for t in teams]

    r, p = spearmanr(actual_vec, sim_vec)
    return float(r), float(p)


# ── Per-file stats ────────────────────────────────────────────────────────────

def compute_file_stats(df: pd.DataFrame) -> dict:
    actual_goals = (df["home_score_actual"] + df["away_score_actual"]).values
    sim_goals = (df["home_score_simulated"] + df["away_score_simulated"]).values

    actual_events = df["total_events_actual"].values
    sim_events = df["total_events_simulated"].values

    table_r, table_p = table_points_spearman(df)

    return {
        "avg_simulated_goals": float(np.mean(sim_goals)),
        "goals_mean_diff": float(np.mean(actual_goals - sim_goals)),
        "goals_wasserstein": float(wasserstein_distance(actual_goals, sim_goals)),
        "avg_simulated_events": float(np.mean(sim_events)),
        "events_mean_diff": float(np.mean(actual_events - sim_events)),
        "events_wasserstein": float(wasserstein_distance(actual_events, sim_events)),
        "table_points_spearman_r": table_r,
        "table_points_spearman_p": table_p,
    }


# ── Main scrape ───────────────────────────────────────────────────────────────

def scrape(root: Path) -> pd.DataFrame:
    rows = []
    for rel_dir, model_label in MODEL_DIRS:
        sims_dir = root / rel_dir
        if not sims_dir.exists():
            print(f"WARNING: directory not found, skipping: {sims_dir}")
            continue

        for filename, league_label in LEAGUE_FILES:
            csv_path = sims_dir / filename
            if not csv_path.exists():
                print(f"WARNING: file not found, skipping: {csv_path}")
                continue

            print(f"Processing model={model_label!r} league={league_label!r} "
                  f"({csv_path}) ...")
            df = load_results(csv_path)
            stats = compute_file_stats(df)
            rows.append({"model": model_label, "league": league_label, **stats})

    if not rows:
        raise SystemExit("No matching files were found under any of the "
                          "expected directories; nothing to summarize.")

    cols = ["model", "league",
            "avg_simulated_goals", "goals_mean_diff", "goals_wasserstein",
            "avg_simulated_events", "events_mean_diff", "events_wasserstein",
            "table_points_spearman_r", "table_points_spearman_p"]
    return pd.DataFrame(rows)[cols]


# ── Entry point ───────────────────────────────────────────────────────────────

def _parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=".", metavar="PATH",
                   help="Root directory the two 'out/retrain_curriculum/...' "
                        "paths are relative to (default: current directory).")
    p.add_argument("--output", default="model_accuracy_summary.csv", metavar="CSV_PATH",
                   help="Output CSV path (default: ./model_accuracy_summary.csv).")
    return p.parse_args()


def main():
    args = _parse_args()
    root = Path(args.root)

    summary_df = scrape(root)

    out_path = Path(args.output)
    summary_df.to_csv(out_path, index=False)

    print("\n" + "=" * 70)
    print(summary_df.to_string(index=False))
    print("=" * 70)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()