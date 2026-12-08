"""EPL 2024/25 summary table: every simulated model plus season-standings baselines.

Model rows
----------
One row per model directory that has ``simulations/epl_2024_2025.csv``:

    <out_root>/statsbomb_full              (config/no_curriculum.py)
    <out_root>/retrain/base_finetune
    <out_root>/retrain_curriculum/*
    <out_root>/retrain_curriculum/ablations/*

Columns 'n_games' .. 'points_spearman_p' follow docs/game_stats_summary.csv,
computed on the first simulation_id only (the analyze_season_results.py
convention) with that script's ``compute_stats`` / ``compute_spearman_standings``:

    {goal,event}_simulated_mean   mean per-match total goals / events, simulated
    {goal,event}_diff_mean, _sem  mean and SEM of per-match (simulated - actual)
    {goal,event}_wasserstein      Wasserstein distance, actual vs simulated
    {goal,event}_kl_divergence    KL(actual || simulated) on the histogram bins
    {goal,event}_mw_rank_biserial Mann-Whitney rank-biserial r (> 0: simulated higher)
    points_spearman_r, _p         Spearman of actual vs simulated 3/1/0 table points

Three match-level competition metrics are added, pooled over every row (all
rollouts) of the CSV:

    team_goals_mae        mean |actual - simulated| goals per team per match
                          (home and away sides of every fixture, 2 values per match)
    score_pearson_r       Pearson r between simulated and actual goals over those
                          same team-match values
    result_accuracy_pct   % of simulated matches whose result (home win / draw /
                          away win) matches the real match
    result_reversal_frac  fraction of matches whose simulated result is a win for
                          the team that lost the real match (real draws can't reverse)
    gd_shift_to_loser_ge{2,3,4}_frac
                          fraction of matches where the simulation moves the goal
                          differential at least k goals towards the real loser:
                          (winner - loser)_actual - (winner - loser)_simulated >= k.
                          Real draws have no loser and never count. Denominator is
                          all matches, as for result_reversal_frac.

and one distributional metric, on the first simulation_id like the goal_* columns:

    score_wasserstein_2d  exact 2-D Wasserstein-1 distance (Euclidean ground metric)
                          between the empirical (home goals, away goals) distributions
                          of the real and simulated matches

Baseline rows
-------------
Columns a baseline cannot produce are NaN:

    prior_season   points_spearman_r / _p only: Spearman of 2023/24 final points vs
                   2024/25 final points (teams present in both seasons; see n_teams).
                   It makes no per-match prediction.
    elo            Elo (K=20, H=100, start 1500) over every EPL match in the raw
                   tree before the target season, ratings carried across seasons;
                   W/D/L from Davidson's (1970) three-outcome extension of the
                   logistic model; season simulated --n_seeds times. Simulates
                   results, not scorelines, so only result_accuracy_pct and
                   result_reversal_frac are filled besides the Spearman columns
    poisson        Independent-Poisson attack/defence model (Maher 1982) with one
                   global home advantage, sum-to-zero attack constraint, fit by
                   maximum likelihood on the same matches; season simulated
                   --n_seeds times. Simulates scorelines, so every goal-based
                   column is filled (event columns stay NaN)

Both baselines Spearman-correlate mean simulated points (across seeds) with real
2024/25 points, from the full raw matches.json schedule. Seed n uses 1336 + n,
the convention of the season stability runs. As for the models, goal_* and
score_wasserstein_2d use the first seed only, and the match-level competition
metrics pool all seeds.

Outputs (in --out_dir):
    epl_2024_2025_summary_table.csv                 rounded to 3 decimals
    epl_2024_2025_summary_table_full_precision.csv  unrounded (p-values survive)
    epl_2024_2025_baselines.json                    fitted parameters, convergence,
                                                    per-seed Spearman spread

Usage (repo root):
    python scripts/epl_summary_table.py --out_root out --raw_data_dir data/raw
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import optimize, stats

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from analyze_season_results import compute_spearman_standings, compute_stats  # noqa: E402

LEAGUE = "England - Premier League"
TARGET_SEASON = "2024_2025"
SIM_FILE = "epl_2024_2025.csv"
MODEL_GLOBS = ("statsbomb_full", "retrain/base_finetune", "retrain_curriculum/*", "retrain_curriculum/ablations/*", "lem_baseline/holdout_mlp10m", "curriculum_order/simultaneous_025", "curriculum_order/long_first_stage2", "curriculum_order/rare_first_stage2")

ELO_START = 1500.0
ELO_K = 20.0      # clubelo.com / Hvattum & Arntzen (2010)
ELO_HOME = 100.0  # World Football Elo Ratings (eloratings.net)

# Column order of docs/game_stats_summary.csv.
GAME_STATS_COLS = [
    "model", "n_games",
    "goal_simulated_mean", "goal_diff_mean", "goal_diff_sem", "goal_wasserstein",
    "goal_kl_divergence", "goal_mw_rank_biserial",
    "event_simulated_mean", "event_diff_mean", "event_diff_sem", "event_wasserstein",
    "event_kl_divergence", "event_mw_rank_biserial",
    "points_spearman_r", "points_spearman_p",
]
GD_SHIFT_THRESHOLDS = (2, 3, 4)
COMPETITION_COLS = [
    "team_goals_mae", "score_pearson_r", "result_accuracy_pct",
    "result_reversal_frac",
    *[f"gd_shift_to_loser_ge{k}_frac" for k in GD_SHIFT_THRESHOLDS],
    "score_wasserstein_2d",
]
EXTRA_COLS = ["model_dir", "row_type", "target_season_in_training", "n_rollouts", "n_seeds", "n_teams"]
COLUMNS = GAME_STATS_COLS + COMPETITION_COLS + EXTRA_COLS


# ── Raw match data ────────────────────────────────────────────────────────────

def prior_season(season: str) -> str:
    start, end = (int(x) for x in season.split("_"))
    return f"{start - 1}_{end - 1}"


def load_raw_matches(raw_data_dir: Path, league: str, season: str) -> pd.DataFrame:
    path = raw_data_dir / league / season / "matches.json"
    with path.open(encoding="utf-8") as fh:
        raw = json.load(fh)
    rows = []
    for m in raw:
        if m.get("home_score") is None or m.get("away_score") is None:
            continue
        rows.append({
            "match_id": str(m["match_id"]),
            "season": season,
            "kickoff": f"{m.get('match_date', '')} {m.get('kick_off') or ''}",
            "home_team": m["home_team"]["home_team_name"],
            "away_team": m["away_team"]["away_team_name"],
            "home_score": int(m["home_score"]),
            "away_score": int(m["away_score"]),
        })
    return pd.DataFrame(rows).sort_values(["kickoff", "match_id"]).reset_index(drop=True)


def load_history(raw_data_dir: Path, league: str, target: str) -> pd.DataFrame:
    """Every match of ``league`` in seasons before ``target``, chronological."""
    seasons = sorted(p.parent.name for p in (raw_data_dir / league).glob("*/matches.json")
                     if p.parent.name < target)
    if not seasons:
        raise FileNotFoundError(f"no {league} seasons before {target} under {raw_data_dir}")
    df = pd.concat([load_raw_matches(raw_data_dir, league, s) for s in seasons], ignore_index=True)
    return df.sort_values(["kickoff", "match_id"]).reset_index(drop=True)


def table_points(home_team, away_team, home_goals, away_goals) -> pd.Series:
    """3/1/0 points per team. Goal arguments may be (n_matches,) or (n_seeds, n_matches)."""
    hg, ag = np.asarray(home_goals), np.asarray(away_goals)
    home_pts = np.where(hg > ag, 3, np.where(hg == ag, 1, 0))
    away_pts = np.where(ag > hg, 3, np.where(hg == ag, 1, 0))
    teams = sorted(set(home_team) | set(away_team))
    idx = {t: i for i, t in enumerate(teams)}
    pts = np.zeros(hg.shape[:-1] + (len(teams),))
    for j, (h, a) in enumerate(zip(home_team, away_team)):
        pts[..., idx[h]] += home_pts[..., j]
        pts[..., idx[a]] += away_pts[..., j]
    return pd.DataFrame(pts.reshape(-1, len(teams)), columns=teams)


def spearman_vs_real(sim_pts: pd.DataFrame, real_pts: pd.Series) -> Dict[str, float]:
    """Spearman of mean simulated points against real points, plus per-seed spread."""
    teams = sorted(set(sim_pts.columns) & set(real_pts.index))
    r, p = stats.spearmanr(sim_pts[teams].mean(axis=0).values, real_pts[teams].values)
    per_seed = [stats.spearmanr(row[teams].values, real_pts[teams].values)[0]
                for _, row in sim_pts.iterrows()]
    return {"r": float(r), "p": float(p), "n_teams": len(teams),
            "per_seed_r_mean": float(np.nanmean(per_seed)),
            "per_seed_r_std": float(np.nanstd(per_seed, ddof=1)) if len(per_seed) > 1 else float("nan")}


# ── Model rows ────────────────────────────────────────────────────────────────

def _distribution_stats(prefix: str, actual: np.ndarray, sim: np.ndarray, bins: np.ndarray) -> Dict[str, float]:
    s = compute_stats(actual, sim, bins)
    return {
        f"{prefix}_simulated_mean": s["simulated_mean"],
        f"{prefix}_diff_mean": float(np.mean(sim - actual)),
        f"{prefix}_diff_sem": float(stats.sem(sim - actual)),
        f"{prefix}_wasserstein": s["wasserstein"],
        f"{prefix}_kl_divergence": s["kl_divergence"],
        f"{prefix}_mw_rank_biserial": s["rank_biserial_r"],
    }


def goal_stats(df: pd.DataFrame) -> Dict[str, float]:
    """goal_* columns of docs/game_stats_summary.csv for one rollout (bins as in analyze_season_results)."""
    actual = (df["home_score_actual"] + df["away_score_actual"]).to_numpy(float)
    sim = (df["home_score_simulated"] + df["away_score_simulated"]).to_numpy(float)
    bins = np.arange(0, max(actual.max(), sim.max()) + 2) - 0.5
    return _distribution_stats("goal", actual, sim, bins)


def game_stats(df: pd.DataFrame) -> Dict[str, float]:
    """docs/game_stats_summary.csv columns for one rollout (bins as in analyze_season_results)."""
    out: Dict[str, float] = {"n_games": int(len(df)), **goal_stats(df)}
    events_actual = df["total_events_actual"].to_numpy(float)
    events_sim = df["total_events_simulated"].to_numpy(float)
    event_bins = np.linspace(min(events_actual.min(), events_sim.min()) - 50,
                             max(events_actual.max(), events_sim.max()) + 50, 30)
    out.update(_distribution_stats("event", events_actual, events_sim, event_bins))
    sp = compute_spearman_standings(df).iloc[0]
    out["points_spearman_r"] = float(sp["spearman_r"])
    out["points_spearman_p"] = float(sp["spearman_p"])
    return out


def score_wasserstein_2d(df: pd.DataFrame) -> float:
    """Exact W1 between empirical (home, away) goal distributions, Euclidean ground metric.

    Both samples are collapsed to histograms over their distinct scorelines and the
    transport problem is solved as a linear program.
    """
    actual = pd.Series(list(zip(df["home_score_actual"], df["away_score_actual"]))).value_counts(normalize=True)
    sim = pd.Series(list(zip(df["home_score_simulated"], df["away_score_simulated"]))).value_counts(normalize=True)
    xa = np.array(actual.index.tolist(), dtype=float)
    xs = np.array(sim.index.tolist(), dtype=float)
    cost = np.linalg.norm(xa[:, None, :] - xs[None, :, :], axis=-1)
    na, ns = len(xa), len(xs)
    # Plan P (na x ns), row sums = actual masses, column sums = simulated masses.
    a_eq = np.zeros((na + ns, na * ns))
    for i in range(na):
        a_eq[i, i * ns:(i + 1) * ns] = 1.0
    for j in range(ns):
        a_eq[na + j, j::ns] = 1.0
    b_eq = np.concatenate([actual.to_numpy(), sim.to_numpy()])
    res = optimize.linprog(cost.ravel(), A_eq=a_eq, b_eq=b_eq, bounds=(0, None), method="highs")
    if not res.success:
        raise RuntimeError(f"2-D Wasserstein LP failed: {res.message}")
    return float(res.fun)


def result_stats(df: pd.DataFrame) -> Dict[str, float]:
    """Match-result metrics; need only the sign of each simulated score difference."""
    result_actual = np.sign(df["home_score_actual"].values - df["away_score_actual"].values)
    result_sim = np.sign(df["home_score_simulated"].values - df["away_score_simulated"].values)
    return {
        "result_accuracy_pct": float(100.0 * np.mean(result_actual == result_sim)),
        "result_reversal_frac": float(np.mean((result_actual != 0) & (result_sim == -result_actual))),
    }


def scoreline_stats(df: pd.DataFrame) -> Dict[str, float]:
    """Match-level metrics that need simulated scorelines, not just results."""
    actual = np.concatenate([df["home_score_actual"].values, df["away_score_actual"].values])
    sim = np.concatenate([df["home_score_simulated"].values, df["away_score_simulated"].values])
    gd_actual = (df["home_score_actual"] - df["away_score_actual"]).to_numpy()
    gd_sim = (df["home_score_simulated"] - df["away_score_simulated"]).to_numpy()
    # Goal-differential change towards the real loser (positive = loser gained).
    shift_to_loser = np.sign(gd_actual) * (gd_actual - gd_sim)
    out = {
        "team_goals_mae": float(np.mean(np.abs(actual - sim))),
        "score_pearson_r": float(stats.pearsonr(actual, sim)[0]),
    }
    for k in GD_SHIFT_THRESHOLDS:
        out[f"gd_shift_to_loser_ge{k}_frac"] = float(np.mean((gd_actual != 0) & (shift_to_loser >= k)))
    return out


def competition_stats(df: pd.DataFrame) -> Dict[str, float]:
    return {**scoreline_stats(df), **result_stats(df)}


def target_in_training(model_dir: Path) -> object:
    """False if the model trained on the holdout index (2024/25 excluded), True otherwise."""
    cfg_path = model_dir / "config_used.json"
    if not cfg_path.exists():
        return np.nan
    with cfg_path.open(encoding="utf-8") as fh:
        cfg = json.load(fh)
    cfg = cfg.get("config", cfg)
    index_path = str(cfg.get("index_path", ""))
    if not index_path:
        return np.nan
    return "holdout" not in Path(index_path).name


def find_model_dirs(out_root: Path) -> List[Path]:
    dirs: List[Path] = []
    for pattern in MODEL_GLOBS:
        for d in sorted(out_root.glob(pattern)):
            if d.name == "ablations" or not (d / "simulations").is_dir():
                continue
            if not (d / "simulations" / SIM_FILE).exists():
                print(f"WARNING: {d}/simulations has no {SIM_FILE}; skipping")
                continue
            dirs.append(d)
    return dirs


def model_row(out_root: Path, model_dir: Path) -> Dict[str, object]:
    csv_path = model_dir / "simulations" / SIM_FILE
    df_all = pd.read_csv(csv_path)
    if "simulation_id" not in df_all.columns:
        df_all["simulation_id"] = 0
    df_single = df_all[df_all["simulation_id"] == sorted(df_all["simulation_id"].unique())[0]]
    if len(df_single) != 380:
        print(f"WARNING: {csv_path}: {len(df_single)} matches per rollout (full EPL season is 380)")
    return {
        "model": model_dir.name,
        "model_dir": str(model_dir.relative_to(out_root)),
        "row_type": "model",
        "target_season_in_training": target_in_training(model_dir),
        "n_rollouts": int(df_all["simulation_id"].nunique()),
        "n_teams": int(len(set(df_all["home_team"]) | set(df_all["away_team"]))),
        **game_stats(df_single),
        **competition_stats(df_all),
        "score_wasserstein_2d": score_wasserstein_2d(df_single),
    }


# ── Elo baseline ──────────────────────────────────────────────────────────────

def elo_ratings(history: pd.DataFrame, k: float, home_adv: float, start: float) -> Dict[str, float]:
    ratings: Dict[str, float] = {}
    for m in history.itertuples(index=False):
        rh = ratings.setdefault(m.home_team, start)
        ra = ratings.setdefault(m.away_team, start)
        e_home = 1.0 / (1.0 + 10.0 ** (-(rh + home_adv - ra) / 400.0))
        s_home = 1.0 if m.home_score > m.away_score else 0.5 if m.home_score == m.away_score else 0.0
        ratings[m.home_team] = rh + k * (s_home - e_home)
        ratings[m.away_team] = ra + k * ((1.0 - s_home) - (1.0 - e_home))
    return ratings


def davidson_probs(r_home, r_away, home_adv: float, nu: float):
    """Davidson (1970) W/D/L with strengths 10^(R/400): ties get nu * sqrt(pi_h * pi_a)."""
    pi_h = 10.0 ** ((np.asarray(r_home) + home_adv) / 400.0)
    pi_a = 10.0 ** (np.asarray(r_away) / 400.0)
    tie = nu * np.sqrt(pi_h * pi_a)
    total = pi_h + pi_a + tie
    return pi_h / total, tie / total, pi_a / total


def simulate_elo(fixtures, ratings, home_adv, nu, n_seeds, start):
    """(n_seeds, n_matches) home/away goals encoding results only: 1-0 / 0-0 / 0-1."""
    rh = np.array([ratings.get(t, start) for t in fixtures["home_team"]])
    ra = np.array([ratings.get(t, start) for t in fixtures["away_team"]])
    p_home, p_draw, _ = davidson_probs(rh, ra, home_adv, nu)
    hg = np.zeros((n_seeds, len(fixtures)), dtype=int)
    ag = np.zeros_like(hg)
    for i in range(n_seeds):
        u = np.random.default_rng(1337 + i).random(len(fixtures))
        # Encode results as goals (1-0 / 0-0 / 0-1) so table_points can score them.
        hg[i] = u < p_home
        ag[i] = u >= p_home + p_draw
    return hg, ag


# ── Poisson baseline ──────────────────────────────────────────────────────────

def fit_poisson(history: pd.DataFrame) -> Dict[str, object]:
    """MLE of log rate_home = att_h + def_a + home, log rate_away = att_a + def_h, sum(att) = 0."""
    teams = sorted(set(history["home_team"]) | set(history["away_team"]))
    n = len(teams)
    idx = {t: i for i, t in enumerate(teams)}
    h = history["home_team"].map(idx).to_numpy()
    a = history["away_team"].map(idx).to_numpy()
    yh = history["home_score"].to_numpy(float)
    ya = history["away_score"].to_numpy(float)

    def unpack(theta):
        att = np.append(theta[: n - 1], -theta[: n - 1].sum())
        return att, theta[n - 1: 2 * n - 1], theta[-1]

    def nll(theta):
        att, dfn, home = unpack(theta)
        eta_h = att[h] + dfn[a] + home
        eta_a = att[a] + dfn[h]
        mu_h, mu_a = np.exp(eta_h), np.exp(eta_a)
        loss = np.sum(mu_h - yh * eta_h) + np.sum(mu_a - ya * eta_a)
        g_att = np.bincount(h, mu_h - yh, n) + np.bincount(a, mu_a - ya, n)
        g_def = np.bincount(a, mu_h - yh, n) + np.bincount(h, mu_a - ya, n)
        g_home = np.sum(mu_h - yh)
        grad = np.concatenate([g_att[: n - 1] - g_att[n - 1], g_def, [g_home]])
        return loss, grad

    fits = []
    for init in (np.zeros(2 * n), np.random.default_rng(0).normal(0.0, 0.3, 2 * n)):
        res = optimize.minimize(nll, init, jac=True, method="L-BFGS-B",
                                options={"maxiter": 10000, "gtol": 1e-8, "ftol": 1e-14})
        fits.append(res)
    best, alt = fits
    grad_max = float(np.max(np.abs(nll(best.x)[1])))
    start_gap = float(np.max(np.abs(best.x - alt.x)))
    converged = bool(best.success and alt.success and grad_max < 1e-3 and start_gap < 1e-3)
    if not converged:
        raise RuntimeError(f"Poisson fit did not converge: success={best.success}/{alt.success} "
                           f"max|grad|={grad_max:.2e} two-start gap={start_gap:.2e} ({best.message})")
    att, dfn, home = unpack(best.x)
    return {
        "attack": dict(zip(teams, att.tolist())),
        "defense": dict(zip(teams, dfn.tolist())),
        "home_advantage": float(home),
        "convergence": {"iterations": int(best.nit), "neg_log_lik": float(best.fun),
                        "max_abs_grad": grad_max, "two_start_max_param_gap": start_gap},
    }


def simulate_poisson(fixtures, fit, n_seeds):
    mean_def = float(np.mean(list(fit["defense"].values())))
    att = lambda t: fit["attack"].get(t, 0.0)        # unseen team = average (sum-to-zero mean)
    dfn = lambda t: fit["defense"].get(t, mean_def)
    mu_h = np.exp([att(h) + dfn(a) + fit["home_advantage"]
                   for h, a in zip(fixtures["home_team"], fixtures["away_team"])])
    mu_a = np.exp([att(a) + dfn(h) for h, a in zip(fixtures["home_team"], fixtures["away_team"])])
    hg = np.zeros((n_seeds, len(fixtures)), dtype=int)
    ag = np.zeros_like(hg)
    for i in range(n_seeds):
        rng = np.random.default_rng(1337 + i)
        hg[i], ag[i] = rng.poisson(mu_h), rng.poisson(mu_a)
    return hg, ag


def baseline_rollouts(fixtures: pd.DataFrame, hg: np.ndarray, ag: np.ndarray) -> pd.DataFrame:
    """Season-simulation CSV layout (one row per seed x match) for the metric functions."""
    n_seeds = hg.shape[0]
    df = pd.concat([fixtures[["match_id", "home_team", "away_team"]]] * n_seeds, ignore_index=True)
    df["simulation_id"] = np.repeat(np.arange(n_seeds), len(fixtures))
    df["home_score_actual"] = np.tile(fixtures["home_score"].to_numpy(), n_seeds)
    df["away_score_actual"] = np.tile(fixtures["away_score"].to_numpy(), n_seeds)
    df["home_score_simulated"] = hg.ravel()
    df["away_score_simulated"] = ag.ravel()
    return df


# ── Baseline rows ─────────────────────────────────────────────────────────────

def baseline_rows(raw_data_dir: Path, n_seeds: int):
    target = load_raw_matches(raw_data_dir, LEAGUE, TARGET_SEASON)
    if len(target) != 380:
        print(f"WARNING: {TARGET_SEASON} matches.json has {len(target)} played matches (expected 380)")
    real_pts = table_points(target["home_team"], target["away_team"],
                            target["home_score"], target["away_score"]).iloc[0]
    history = load_history(raw_data_dir, LEAGUE, TARGET_SEASON)
    if history["kickoff"].max() >= target["kickoff"].min():
        raise RuntimeError("history overlaps the target season")
    target_teams = set(target["home_team"]) | set(target["away_team"])
    seen = set(history["home_team"]) | set(history["away_team"])
    unseen = sorted(target_teams - seen)
    if unseen:
        print(f"NOTE: no history for {unseen}; Elo starts them at {ELO_START}, Poisson at league average")

    # Prior season
    prior = load_raw_matches(raw_data_dir, LEAGUE, prior_season(TARGET_SEASON))
    prior_pts = table_points(prior["home_team"], prior["away_team"],
                             prior["home_score"], prior["away_score"])
    prior_sp = spearman_vs_real(prior_pts, real_pts)

    # Elo
    ratings = elo_ratings(history, ELO_K, ELO_HOME, ELO_START)
    draw_rate = float(np.mean(history["home_score"] == history["away_score"]))
    nu = 2.0 * draw_rate / (1.0 - draw_rate)   # P(draw | equal strengths) = training draw rate
    elo_hg, elo_ag = simulate_elo(target, ratings, ELO_HOME, nu, n_seeds, ELO_START)
    elo_sp = spearman_vs_real(table_points(target["home_team"], target["away_team"], elo_hg, elo_ag), real_pts)
    # Elo goals only encode results, so only result-level metrics are meaningful.
    elo_metrics = result_stats(baseline_rollouts(target, elo_hg, elo_ag))

    # Poisson
    fit = fit_poisson(history)
    pois_hg, pois_ag = simulate_poisson(target, fit, n_seeds)
    pois_sp = spearman_vs_real(table_points(target["home_team"], target["away_team"], pois_hg, pois_ag), real_pts)
    pois_all = baseline_rollouts(target, pois_hg, pois_ag)
    pois_first = pois_all[pois_all["simulation_id"] == 0]
    pois_metrics = {
        **goal_stats(pois_first),
        **competition_stats(pois_all),
        "score_wasserstein_2d": score_wasserstein_2d(pois_first),
    }

    rows = []
    for name, sp, seeds, metrics in (("baseline: prior season (2023/24)", prior_sp, np.nan, {}),
                                     ("baseline: Elo", elo_sp, n_seeds, elo_metrics),
                                     ("baseline: Poisson", pois_sp, n_seeds, pois_metrics)):
        rows.append({"model": name, "row_type": "baseline", "n_seeds": seeds,
                     "n_games": len(target), "n_teams": sp["n_teams"],
                     "points_spearman_r": sp["r"], "points_spearman_p": sp["p"], **metrics})

    details = {
        "target_season": TARGET_SEASON,
        "history_seasons": sorted(history["season"].unique().tolist()),
        "history_matches": int(len(history)),
        "target_matches": int(len(target)),
        "teams_without_history": unseen,
        "n_seeds": n_seeds, "seeds": f"{1337}..{1336 + n_seeds}",
        "prior_season": {**prior_sp, "season": prior_season(TARGET_SEASON),
                         "teams_excluded": sorted(target_teams ^ set(prior_pts.columns))},
        "elo": {**elo_sp, "K": ELO_K, "home_advantage": ELO_HOME, "start_rating": ELO_START,
                "davidson_nu": nu, "history_draw_rate": draw_rate,
                "ratings_at_cutoff": dict(sorted(ratings.items(), key=lambda kv: -kv[1]))},
        "poisson": {**pois_sp, **fit},
    }
    return rows, details


# ── Entry point ───────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out_root", type=Path, default=Path("out"))
    p.add_argument("--raw_data_dir", type=Path, default=Path("data/raw"))
    p.add_argument("--out_dir", type=Path, default=None, help="default: <out_root>")
    p.add_argument("--n_seeds", type=int, default=1000, help="season rollouts per baseline")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir or args.out_root
    out_dir.mkdir(parents=True, exist_ok=True)

    model_dirs = find_model_dirs(args.out_root)
    if not model_dirs:
        raise SystemExit(f"no model directories with simulations/{SIM_FILE} under {args.out_root}")
    rows = []
    for d in model_dirs:
        print(f"model: {d}")
        rows.append(model_row(args.out_root, d))

    b_rows, details = baseline_rows(args.raw_data_dir, args.n_seeds)
    rows.extend(b_rows)

    table = pd.DataFrame(rows).reindex(columns=COLUMNS)
    table = table.astype({c: "Int64" for c in ("n_games", "n_rollouts", "n_seeds", "n_teams")})
    table.to_csv(out_dir / "epl_2024_2025_summary_table_full_precision.csv", index=False)
    table.round(3).to_csv(out_dir / "epl_2024_2025_summary_table.csv", index=False)
    with (out_dir / "epl_2024_2025_baselines.json").open("w", encoding="utf-8") as fh:
        json.dump(details, fh, indent=2)

    with pd.option_context("display.max_columns", None, "display.width", 250):
        print("\n" + table.round(3).to_string(index=False))
    print(f"\nWrote epl_2024_2025_summary_table{{,_full_precision}}.csv and "
          f"epl_2024_2025_baselines.json to {out_dir}")


if __name__ == "__main__":
    main()
