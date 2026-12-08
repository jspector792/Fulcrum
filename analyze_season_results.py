"""
Season results analysis and visualization.

Usage:
    python analyze_season_results.py <results_directory>

Example:
    python analyze_season_results.py experiments/rollouts/minus_one_player

If the results contain multiple simulation_id values (multiple rollouts per game),
histograms are computed using only the first simulation_id, and the league table
trajectory shows mean +/- std across all rollouts.
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
from scipy import stats
from scipy.stats import mannwhitneyu, wasserstein_distance
from scipy.special import rel_entr


# ── Statistical utilities ─────────────────────────────────────────────────────

def kl_divergence(a: np.ndarray, b: np.ndarray, bins: np.ndarray) -> float:
    """
    KL divergence D_KL(A || B) computed over a shared histogram.
    A small epsilon is added to avoid log(0). Values are in nats.
    """
    eps = 1e-10
    p, _ = np.histogram(a, bins=bins, density=True)
    q, _ = np.histogram(b, bins=bins, density=True)
    p = p + eps
    q = q + eps
    p = p / p.sum()
    q = q / q.sum()
    return float(np.sum(rel_entr(p, q)))


def rank_biserial(u_stat: float, n1: int, n2: int) -> float:
    """Rank biserial correlation from Mann-Whitney U statistic."""
    return 1.0 - (2.0 * u_stat) / (n1 * n2)


def compute_stats(actual: np.ndarray, simulated: np.ndarray,
                  bins: np.ndarray) -> dict:
    """
    Compute the full suite of distributional statistics comparing actual
    and simulated arrays:
        - mean and std for each
        - Wasserstein distance
        - KL divergence D_KL(actual || simulated)
        - Mann-Whitney U p-value and rank biserial effect size
    Returns a flat dict suitable for printing or writing to CSV.
    """
    u_stat, p_value = mannwhitneyu(actual, simulated, alternative="two-sided")
    rb = rank_biserial(u_stat, len(actual), len(simulated))

    return {
        "actual_mean":        float(np.mean(actual)),
        "actual_std":         float(np.std(actual)),
        "simulated_mean":     float(np.mean(simulated)),
        "simulated_std":      float(np.std(simulated)),
        "wasserstein":        float(wasserstein_distance(actual, simulated)),
        "kl_divergence":      kl_divergence(actual, simulated, bins),
        "mannwhitney_p":      float(p_value),
        "rank_biserial_r":    float(rb),
    }


def format_stats(label: str, s: dict) -> str:
    """Return a compact human-readable summary of a stats dict."""
    return (
        f"  {label}\n"
        f"    actual:     mean={s['actual_mean']:.3f}  std={s['actual_std']:.3f}\n"
        f"    simulated:  mean={s['simulated_mean']:.3f}  std={s['simulated_std']:.3f}\n"
        f"    Wasserstein distance: {s['wasserstein']:.4f}\n"
        f"    KL divergence (actual||sim): {s['kl_divergence']:.4f} nats\n"
        f"    Mann-Whitney p: {s['mannwhitney_p']:.4e}  "
        f"rank-biserial r: {s['rank_biserial_r']:.4f}\n"
    )


# ── Data loading ──────────────────────────────────────────────────────────────

def load_season_results(results_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load season_results.csv.

    Returns
    -------
    df_single : DataFrame
        Rows for a single simulation_id only (used for histograms).
        If only one simulation_id exists this is the full dataframe.
    df_all : DataFrame
        Full dataframe with all simulation_ids (used for league table averaging).

    Also prints a notice if multiple rollouts are detected.
    """
    csv_path = results_dir / "season_results.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"season_results.csv not found at {csv_path}")

    df_all = pd.read_csv(csv_path)

    if "simulation_id" not in df_all.columns:
        print("Note: no 'simulation_id' column found — treating all rows as "
              "a single rollout.")
        df_all["simulation_id"] = 0

    unique_ids = sorted(df_all["simulation_id"].unique())
    if len(unique_ids) > 1:
        chosen_id = unique_ids[0]
        print(
            f"Multiple simulation_ids detected ({len(unique_ids)} rollouts: "
            f"{unique_ids}).\n"
            f"  Histograms will use simulation_id={chosen_id}.\n"
            f"  League table will show mean ± std across all rollouts."
        )
        df_single = df_all[df_all["simulation_id"] == chosen_id].copy()
    else:
        df_single = df_all.copy()

    return df_single, df_all


# ── Heatmap helpers (unchanged) ───────────────────────────────────────────────

def compute_score_heatmap(df: pd.DataFrame, col_prefix: str) -> np.ndarray:
    home_col = f"home_score_{col_prefix}"
    away_col = f"away_score_{col_prefix}"
    max_score = max(df[home_col].max(), df[away_col].max()) + 1
    heatmap = np.zeros((int(max_score), int(max_score)))
    for _, row in df.iterrows():
        heatmap[int(row[away_col]), int(row[home_col])] += 1
    return heatmap


# ── League table helpers ──────────────────────────────────────────────────────

def compute_league_table(df: pd.DataFrame, col_prefix: str) -> dict:
    """
    Compute cumulative league table points for each team from one simulation.
    Returns dict: team_name -> list of cumulative points after each match.
    """
    home_col = f"home_score_{col_prefix}"
    away_col = f"away_score_{col_prefix}"
    team_points = defaultdict(list)
    team_cumsum = defaultdict(int)
    for _, row in df.sort_values("match_week").iterrows():
        home, away = row["home_team"], row["away_team"]
        h, a = int(row[home_col]), int(row[away_col])
        if h > a:
            team_cumsum[home] += 3
        elif h < a:
            team_cumsum[away] += 3
        else:
            team_cumsum[home] += 1
            team_cumsum[away] += 1
        team_points[home].append(team_cumsum[home])
        team_points[away].append(team_cumsum[away])
    return team_points


def compute_league_table_multi(df_all: pd.DataFrame,
                                col_prefix: str) -> dict[str, np.ndarray]:
    """
    Compute mean and std of cumulative points across all simulation_ids.

    Returns
    -------
    dict: team_name -> {"mean": np.ndarray, "std": np.ndarray}
        Arrays are indexed by match number (0-based).
    """
    all_ids = df_all["simulation_id"].unique()
    # Collect per-rollout trajectories
    rollout_tables: list[dict] = []
    for sid in all_ids:
        df_sub = df_all[df_all["simulation_id"] == sid]
        rollout_tables.append(compute_league_table(df_sub, col_prefix))

    # Align trajectories across rollouts
    all_teams = set().union(*[t.keys() for t in rollout_tables])
    result = {}
    for team in all_teams:
        trajs = [np.array(t[team]) for t in rollout_tables if team in t]
        # Pad shorter trajectories to the longest length
        max_len = max(len(tr) for tr in trajs)
        padded = np.array(
            [np.pad(tr, (0, max_len - len(tr)), constant_values=tr[-1])
             for tr in trajs]
        )
        result[team] = {
            "mean": padded.mean(axis=0),
            "std":  padded.std(axis=0),
        }
    return result


def final_standings(table: dict) -> pd.Series:
    """
    Extract final (season-end) points from a compute_league_table() result.
    Returns a Series indexed by team name, sorted descending by points.
    """
    return pd.Series({team: pts[-1] for team, pts in table.items()}).sort_values(ascending=False)


def compute_spearman_standings(df_all: pd.DataFrame) -> pd.DataFrame:
    """
    Compute Spearman rank correlation between actual and simulated final
    standings for every simulation_id present in df_all.

    Returns a DataFrame with columns:
        simulation_id, spearman_r, spearman_p, n_teams
    Also prints a formatted summary to stdout.
    """
    # Actual standings are the same for every rollout — compute once from
    # any simulation_id (all share the same actual scores).
    any_id = df_all["simulation_id"].iloc[0]
    df_ref = df_all[df_all["simulation_id"] == any_id]
    actual_pts = final_standings(compute_league_table(df_ref, "actual"))

    rows = []
    unique_ids = sorted(df_all["simulation_id"].unique())

    print("\n── Spearman Rank Correlation: Actual vs Simulated Standings ─────────")
    for sid in unique_ids:
        df_sub = df_all[df_all["simulation_id"] == sid]
        sim_pts = final_standings(compute_league_table(df_sub, "simulated"))

        # Align on common teams (should always be all teams, but be safe)
        common = actual_pts.index.intersection(sim_pts.index)
        r, p = stats.spearmanr(actual_pts[common].values, sim_pts[common].values)

        rows.append({
            "simulation_id": sid,
            "spearman_r":    round(float(r), 4),
            "spearman_p":    float(p),
            "n_teams":       len(common),
        })
        print(f"  simulation_id={sid:>4}  r={r:.4f}  p={p:.4e}  n_teams={len(common)}")

    if len(unique_ids) > 1:
        rs = [row["spearman_r"] for row in rows]
        print(f"\n  Summary across {len(unique_ids)} rollouts: "
              f"mean r={np.mean(rs):.4f}  std r={np.std(rs):.4f}  "
              f"min={np.min(rs):.4f}  max={np.max(rs):.4f}")
    print("─" * 68)

    return pd.DataFrame(rows)


# ── Plot functions ────────────────────────────────────────────────────────────

def plot_heatmaps(df: pd.DataFrame, output_dir: Path) -> None:
    """Side-by-side heatmaps of actual vs simulated scores."""
    actual_heatmap = compute_score_heatmap(df, "actual")
    sim_heatmap    = compute_score_heatmap(df, "simulated")

    max_size = max(actual_heatmap.shape[0], sim_heatmap.shape[0],
                   actual_heatmap.shape[1], sim_heatmap.shape[1])
    actual_padded = np.zeros((max_size, max_size))
    actual_padded[:actual_heatmap.shape[0], :actual_heatmap.shape[1]] = actual_heatmap
    sim_padded = np.zeros((max_size, max_size))
    sim_padded[:sim_heatmap.shape[0], :sim_heatmap.shape[1]] = sim_heatmap

    actual_padded = np.flipud(actual_padded)
    sim_padded    = np.flipud(sim_padded)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    sns.heatmap(actual_padded, cmap="Blues",   ax=axes[0], cbar_kws={"label": "Count"})
    axes[0].set_title("Actual Match Scores")
    axes[0].set_xlabel("Home Score")
    axes[0].set_ylabel("Away Score")

    sns.heatmap(sim_padded, cmap="Oranges", ax=axes[1], cbar_kws={"label": "Count"})
    axes[1].set_title("Simulated Match Scores")
    axes[1].set_xlabel("Home Score")
    axes[1].set_ylabel("Away Score")

    diff_home = df["home_score_actual"] - df["home_score_simulated"]
    diff_away = df["away_score_actual"] - df["away_score_simulated"]
    max_diff  = max(abs(diff_home).max(), abs(diff_away).max())
    diff_range = np.arange(-int(max_diff) - 1, int(max_diff) + 2)
    diff_heatmap, _, _ = np.histogram2d(diff_away, diff_home, bins=diff_range)
    diff_heatmap = np.flipud(diff_heatmap)

    vmax = np.abs(diff_heatmap).max()
    sns.heatmap(diff_heatmap, cmap="RdBu_r", center=0, ax=axes[2],
                cbar_kws={"label": "Count"}, vmin=-vmax, vmax=vmax)

    zero_pos = np.where(diff_range == 0)[0][0]
    zero_pos_flipped = len(diff_range) - 1 - zero_pos
    axes[2].axhline(zero_pos_flipped, color="red", linestyle="--", linewidth=1.5)
    axes[2].axvline(zero_pos,         color="red", linestyle="--", linewidth=1.5)
    axes[2].set_title("Difference: Actual - Simulated Goal Differential")
    axes[2].set_xlabel("Home Goals (Actual - Simulated)")
    axes[2].set_ylabel("Away Goals (Actual - Simulated)")

    plt.tight_layout()
    plt.savefig(output_dir / "01_score_heatmaps.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved: 01_score_heatmaps.png")


def plot_total_goals_histogram(df: pd.DataFrame,
                                output_dir: Path) -> dict:
    actual = (df["home_score_actual"]    + df["away_score_actual"]).values
    sim    = (df["home_score_simulated"] + df["away_score_simulated"]).values

    max_val = max(actual.max(), sim.max())
    bins    = np.arange(0, max_val + 2) - 0.5

    s = compute_stats(actual, sim, bins)
    print(format_stats("Total Goals per Match", s))

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(actual, bins=bins, alpha=0.7, label="Actual",    color="blue",  edgecolor="black")
    ax.hist(sim,    bins=bins, alpha=0.7, label="Simulated", color="red",   edgecolor="black")
    _add_stat_box(ax, s)
    ax.set_xlabel("Total Goals per Match")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of Total Goals")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "02_total_goals_histogram.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved: 02_total_goals_histogram.png")
    return {"total_goals": s}


def plot_total_events_histogram(df: pd.DataFrame,
                                 output_dir: Path) -> dict:
    actual = df["total_events_actual"].values
    sim    = df["total_events_simulated"].values

    bins = np.linspace(min(actual.min(), sim.min()) - 50,
                       max(actual.max(), sim.max()) + 50, 30)

    s = compute_stats(actual, sim, bins)
    print(format_stats("Total Events per Match", s))

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(actual, bins=bins, alpha=0.7, label="Actual",    color="blue", edgecolor="black")
    ax.hist(sim,    bins=bins, alpha=0.7, label="Simulated", color="red",  edgecolor="black")
    _add_stat_box(ax, s)
    ax.set_xlabel("Total Events per Match")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of Total Events")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "03_total_events_histogram.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved: 03_total_events_histogram.png")
    return {"total_events": s}


def plot_total_time_histogram(df: pd.DataFrame,
                               output_dir: Path) -> dict:
    actual = df["total_time_actual"].values
    sim    = df["total_time_simulated"].values

    bins = np.linspace(80, 100, 25)

    s = compute_stats(actual, sim, bins)
    print(format_stats("Total Match Time (minutes)", s))

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(actual, bins=bins, alpha=0.7, label="Actual",    color="blue", edgecolor="black")
    ax.hist(sim,    bins=bins, alpha=0.7, label="Simulated", color="red",  edgecolor="black")
    _add_stat_box(ax, s)
    ax.set_xlabel("Total Match Time (minutes)")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of Match Duration")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "04_total_time_histogram.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved: 04_total_time_histogram.png")
    return {"total_time": s}


def plot_penalty_goals_histogram(df: pd.DataFrame, output_dir: Path) -> None:
    """Histogram of penalty goals per match (simulated only — no stats computed)."""
    fig, ax = plt.subplots(figsize=(10, 6))
    max_penalties = int(df["shot_penalty_goal_events"].max()) + 1
    bins = np.arange(0, max_penalties + 1) - 0.5
    ax.hist(df["shot_penalty_goal_events"], bins=bins, alpha=0.7,
            label="Simulated", color="red", edgecolor="black")
    ax.set_xlabel("Penalty Goals per Match")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of Penalty Goals (Simulated)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "05_penalty_goals_histogram.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved: 05_penalty_goals_histogram.png")


def plot_league_table_trajectory(df_single: pd.DataFrame,
                                  df_all: pd.DataFrame,
                                  output_dir: Path) -> None:
    """
    League table trajectory plot.
    - Single rollout: plain line plot (original behaviour).
    - Multiple rollouts: mean line with ±1 std shaded band.
    """
    multi_rollout = df_all["simulation_id"].nunique() > 1

    actual_points = compute_league_table(df_single, "actual")

    fig, axes = plt.subplots(2, 1, figsize=(14, 10))

    # ── Actual (always single, no rollout averaging needed) ───────────────────
    ax = axes[0]
    for team, points in sorted(actual_points.items()):
        ax.plot(range(1, len(points) + 1), points,
                marker="o", markersize=3, label=team, alpha=0.8)
        ax.text(len(points) + 0.5, points[-1], team, fontsize=8, va="center")
    ax.set_xlabel("Match Week")
    ax.set_ylabel("Cumulative Points")
    ax.set_title("League Table Trajectory — Actual Results")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=7, ncol=2)

    # ── Simulated ─────────────────────────────────────────────────────────────
    ax = axes[1]
    if multi_rollout:
        sim_stats = compute_league_table_multi(df_all, "simulated")
        for team, ts in sorted(sim_stats.items()):
            x = range(1, len(ts["mean"]) + 1)
            (line,) = ax.plot(x, ts["mean"],
                              marker="o", markersize=3, label=team, alpha=0.8)
            ax.fill_between(x,
                            ts["mean"] - ts["std"],
                            ts["mean"] + ts["std"],
                            alpha=0.15, color=line.get_color())
            ax.text(len(ts["mean"]) + 0.5, ts["mean"][-1],
                    team, fontsize=8, va="center")
        ax.set_title(
            f"League Table Trajectory — Simulated Results "
            f"(mean ± 1 std, {df_all['simulation_id'].nunique()} rollouts)"
        )
    else:
        sim_points = compute_league_table(df_single, "simulated")
        for team, points in sorted(sim_points.items()):
            ax.plot(range(1, len(points) + 1), points,
                    marker="o", markersize=3, label=team, alpha=0.8)
            ax.text(len(points) + 0.5, points[-1], team, fontsize=8, va="center")
        ax.set_title("League Table Trajectory — Simulated Results")

    ax.set_xlabel("Match Week")
    ax.set_ylabel("Cumulative Points")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=7, ncol=2)

    plt.tight_layout()
    plt.savefig(output_dir / "06_league_table_trajectory.png",
                dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved: 06_league_table_trajectory.png")


# ── Annotation helper ─────────────────────────────────────────────────────────

def _add_stat_box(ax: plt.Axes, s: dict) -> None:
    """Add a small statistics annotation box to the top-right of an axes."""
    text = (
        f"Actual   μ={s['actual_mean']:.2f}  σ={s['actual_std']:.2f}\n"
        f"Sim      μ={s['simulated_mean']:.2f}  σ={s['simulated_std']:.2f}\n"
        f"Wasserstein: {s['wasserstein']:.3f}\n"
        f"KL (A‖S): {s['kl_divergence']:.3f} nats\n"
        f"MW p: {s['mannwhitney_p']:.2e}  r={s['rank_biserial_r']:.3f}"
    )
    ax.text(0.97, 0.97, text,
            transform=ax.transAxes,
            fontsize=8,
            verticalalignment="top",
            horizontalalignment="right",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                      edgecolor="grey", alpha=0.8))


# ── Summary CSV ───────────────────────────────────────────────────────────────

def save_stats_csv(all_stats: dict, output_dir: Path) -> None:
    """Write all computed statistics to a single summary CSV."""
    rows = []
    for metric_name, s in all_stats.items():
        rows.append({"metric": metric_name, **s})
    pd.DataFrame(rows).to_csv(output_dir / "distributional_stats.csv", index=False)
    print("Saved: distributional_stats.csv")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    results_dir = Path(sys.argv[1])
    if not results_dir.exists():
        print(f"ERROR: results directory not found: {results_dir}")
        sys.exit(1)

    plots_dir = results_dir / "plots"
    plots_dir.mkdir(exist_ok=True)

    print(f"Loading season results from {results_dir}...")
    df_single, df_all = load_season_results(results_dir)
    print(f"Loaded {len(df_all)} total rows  "
          f"({df_all['simulation_id'].nunique()} simulation_id(s), "
          f"{len(df_single)} rows used for histograms)\n")

    print("Generating plots and computing statistics...\n")
    all_stats: dict = {}

    plot_heatmaps(df_single, plots_dir)
    all_stats.update(plot_total_goals_histogram(df_single, plots_dir))
    all_stats.update(plot_total_events_histogram(df_single, plots_dir))
    all_stats.update(plot_total_time_histogram(df_single, plots_dir))
    plot_penalty_goals_histogram(df_single, plots_dir)
    plot_league_table_trajectory(df_single, df_all, plots_dir)

    spearman_df = compute_spearman_standings(df_all)
    spearman_df.to_csv(plots_dir / "spearman_standings.csv", index=False)
    print("Saved: spearman_standings.csv")

    save_stats_csv(all_stats, plots_dir)
    print(f"\nAll outputs saved to {plots_dir}")


if __name__ == "__main__":
    main()