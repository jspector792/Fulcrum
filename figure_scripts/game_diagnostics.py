"""
Combined simulation-accuracy figure.

Combines panels from `analyze_season_results.py` and
`plot_simulation_diagnostics.py` into a single evaluation figure.

Usage:
    python make_accuracy_figure.py <simulations_directory>

The <simulations_directory> (its name should end in "simulations") must
contain:
    epl_2024_2025.csv          -- season-level actual vs. simulated results
                                   (same schema as season_results.csv:
                                   home_score_actual, away_score_actual,
                                   home_score_simulated, away_score_simulated,
                                   total_events_actual, total_events_simulated,
                                   match_week, home_team, away_team,
                                   [simulation_id])
    delta_t_by_event_base.csv  -- event-level timing diagnostics
                                   (event_base, reference_count_scaled,
                                   generated_count, reference_mean_delta_t,
                                   generated_mean_delta_t, ...)

Output:
    accuracy_figure.png written to <simulations_directory>

Layout
------
Row 1 (2 panels):  (a) total-goals histogram   (b) total-events histogram
Row 2 (2 panels):  (c) event-count scatter      (d) mean inter-event time
                       (log-log, no point labels)
Row 3 (3 panels):  score heatmaps -- actual | simulated | difference
                       (same total width as rows 1-2, via gridspec)

Notes on fixes applied relative to the original scripts
--------------------------------------------------------
1. Score-heatmap y-axis tick labels now correctly track the vertical flip
   applied so that low scores sit at the bottom of the axis. The
   difference heatmap is now binned so that 0 falls in the CENTER of a
   cell (not on a bin edge), and the reference gridlines are drawn through
   the center of that cell.
2. Histogram legends now show only the color/series label plus mean +/-
   std (combined into a single legend box). Wasserstein distance, KL
   divergence, and the Mann-Whitney test are printed to stdout instead of
   being drawn on the figure, so they can be cited in text.
3. Both scatter panels in row 2 are log-scaled on both axes, and the
   outlier point labels have been removed for a cleaner figure.
4. Panels (e) and (f) (actual/simulated score heatmaps) now share a single,
   unified score range so their x- and y-limits match each other exactly,
   making side-by-side comparison of cell positions valid.
5. Panel (g) (the difference heatmap) now uses matplotlib's "Purples"
   colormap instead of the diverging "RdBu_r".
6. Panel-label font sizes ((a)-(g) titles) increased by 20% (11 -> 13.2).
7. Panels (e) and (f) also share one colour range, [0, max count over both],
   so equal colours mean equal counts across the two panels.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import mannwhitneyu, wasserstein_distance
from scipy.special import rel_entr

# ── Palette ───────────────────────────────────────────────────────────────────
ACTUAL_COLOR = "#2563EB"   # blue
SIM_COLOR    = "#F97316"   # orange
DIAG_COLOR   = "#6B7280"   # grey reference / diagonal lines

# Panel-label ((a)-(g) title) font size, increased 20% over the original 11pt.
PANEL_LABEL_FONTSIZE = 11 * 1.2  # 13.2

plt.rcParams.update({
    "font.family":       "sans-serif",
    "axes.spines.top":   False,
    "axes.spines.right": False,
})


# ── Statistical utilities ─────────────────────────────────────────────────────

def kl_divergence(a: np.ndarray, b: np.ndarray, bins: np.ndarray) -> float:
    """KL divergence D_KL(A || B) over a shared histogram (nats)."""
    eps = 1e-10
    p, _ = np.histogram(a, bins=bins, density=True)
    q, _ = np.histogram(b, bins=bins, density=True)
    p = p + eps
    q = q + eps
    p = p / p.sum()
    q = q / q.sum()
    return float(np.sum(rel_entr(p, q)))


def rank_biserial(u_stat: float, n1: int, n2: int) -> float:
    return 1.0 - (2.0 * u_stat) / (n1 * n2)


def compute_stats(actual: np.ndarray, simulated: np.ndarray,
                   bins: np.ndarray) -> dict:
    u_stat, p_value = mannwhitneyu(actual, simulated, alternative="two-sided")
    rb = rank_biserial(u_stat, len(actual), len(simulated))
    return {
        "actual_mean":     float(np.mean(actual)),
        "actual_std":      float(np.std(actual)),
        "simulated_mean":  float(np.mean(simulated)),
        "simulated_std":   float(np.std(simulated)),
        "wasserstein":     float(wasserstein_distance(actual, simulated)),
        "kl_divergence":   kl_divergence(actual, simulated, bins),
        "mannwhitney_p":   float(p_value),
        "rank_biserial_r": float(rb),
    }


def print_stats(label: str, s: dict) -> None:
    """Print the distributional comparison stats (kept out of the figure)."""
    print(f"  {label}")
    print(f"    actual:     mean={s['actual_mean']:.3f}  std={s['actual_std']:.3f}")
    print(f"    simulated:  mean={s['simulated_mean']:.3f}  std={s['simulated_std']:.3f}")
    print(f"    Wasserstein distance:        {s['wasserstein']:.4f}")
    print(f"    KL divergence (actual||sim): {s['kl_divergence']:.4f} nats")
    print(f"    Mann-Whitney p: {s['mannwhitney_p']:.4e}   "
          f"rank-biserial r: {s['rank_biserial_r']:.4f}")
    print()


# ── Data loading ──────────────────────────────────────────────────────────────

def load_epl_results(csv_path: Path) -> pd.DataFrame:
    """
    Load epl_2024_2025.csv. If multiple simulation_ids are present, only the
    first is used (matches the histogram/heatmap behaviour of
    analyze_season_results.py).
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"{csv_path} not found")

    df = pd.read_csv(csv_path)
    if "simulation_id" not in df.columns:
        df["simulation_id"] = 0

    unique_ids = sorted(df["simulation_id"].unique())
    if len(unique_ids) > 1:
        chosen_id = unique_ids[0]
        print(f"Multiple simulation_ids detected ({len(unique_ids)} rollouts). "
              f"Using simulation_id={chosen_id} for this figure.\n")
        df = df[df["simulation_id"] == chosen_id].copy()
    return df


def load_event_timing(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"{csv_path} not found")
    return pd.read_csv(csv_path)


# ── Row 1: goals / events histograms ─────────────────────────────────────────

def _hist_panel(ax: plt.Axes, actual: np.ndarray, simulated: np.ndarray,
                 bins: np.ndarray, xlabel: str, title: str, label: str) -> dict:
    s = compute_stats(actual, simulated, bins)
    print_stats(label, s)

    actual_label = f"Actual (\u03bc={s['actual_mean']:.2f}, \u03c3={s['actual_std']:.2f})"
    sim_label    = f"Simulated (\u03bc={s['simulated_mean']:.2f}, \u03c3={s['simulated_std']:.2f})"

    ax.hist(actual,    bins=bins, alpha=0.7, label=actual_label,
            color=ACTUAL_COLOR, edgecolor="black")
    ax.hist(simulated, bins=bins, alpha=0.7, label=sim_label,
            color=SIM_COLOR, edgecolor="black")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Frequency")
    ax.set_title(title, fontsize=PANEL_LABEL_FONTSIZE, fontweight="bold", loc="left")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    return s


def plot_total_goals(ax: plt.Axes, df: pd.DataFrame) -> dict:
    actual = (df["home_score_actual"]    + df["away_score_actual"]).values
    sim    = (df["home_score_simulated"] + df["away_score_simulated"]).values
    max_val = max(actual.max(), sim.max())
    bins = np.arange(0, max_val + 2) - 0.5
    return _hist_panel(ax, actual, sim, bins,
                        "Total Goals per Match",
                        "(a) Distribution of Total Goals",
                        "Total Goals per Match")


def plot_total_events(ax: plt.Axes, df: pd.DataFrame) -> dict:
    actual = df["total_events_actual"].values
    sim    = df["total_events_simulated"].values
    bins = np.linspace(min(actual.min(), sim.min()) - 50,
                        max(actual.max(), sim.max()) + 50, 30)
    return _hist_panel(ax, actual, sim, bins,
                        "Total Events per Match",
                        "(b) Distribution of Total Events",
                        "Total Events per Match")


# ── Row 2: event-timing scatter plots (log-log, no point labels) ────────────

def _identity_line(ax: plt.Axes) -> None:
    """Draw a y = x reference line spanning the current (log) axis limits."""
    lo = min(ax.get_xlim()[0], ax.get_ylim()[0])
    hi = max(ax.get_xlim()[1], ax.get_ylim()[1])
    line = np.logspace(np.log10(lo), np.log10(hi), 50)
    ax.plot(line, line, color=DIAG_COLOR, lw=1.2, ls="--", zorder=0, label="y = x")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)


def plot_event_count_scatter(ax: plt.Axes, evt: pd.DataFrame) -> None:
    ax.scatter(evt["reference_count_scaled"], evt["generated_count"],
               color=SIM_COLOR, edgecolors=ACTUAL_COLOR, lw=0.8, s=70, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    _identity_line(ax)
    ax.set_xlabel("Reference count (scaled, log)")
    ax.set_ylabel("Generated count (log)")
    ax.set_title("(c) Event counts: reference vs. generated",
                 fontsize=PANEL_LABEL_FONTSIZE, fontweight="bold", loc="left")
    ax.legend(fontsize=8)


def plot_mean_delta_t_scatter(ax: plt.Axes, evt: pd.DataFrame) -> None:
    ax.scatter(evt["reference_mean_delta_t"], evt["generated_mean_delta_t"],
               color=SIM_COLOR, edgecolors=ACTUAL_COLOR, lw=0.8, s=70, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    _identity_line(ax)
    ax.set_xlabel("Reference mean \u0394t, min (log)")
    ax.set_ylabel("Generated mean \u0394t, min (log)")
    ax.set_title("(d) Mean inter-event time: reference vs. generated",
                 fontsize=PANEL_LABEL_FONTSIZE, fontweight="bold", loc="left")
    ax.legend(fontsize=8)


# ── Row 3: score heatmaps (with corrected ticks/centering) ──────────────────

def compute_score_heatmap(df: pd.DataFrame, col_prefix: str,
                           n: int = None) -> np.ndarray:
    """
    Build the (away_score, home_score) count heatmap for the given column
    prefix ("actual" or "simulated"). If `n` is given, the heatmap is built
    at that fixed size (n x n) instead of being sized off this dataframe's
    own max score, so that actual/simulated panels can share one scale.
    """
    home_col = f"home_score_{col_prefix}"
    away_col = f"away_score_{col_prefix}"
    if n is None:
        n = int(max(df[home_col].max(), df[away_col].max())) + 1
    heatmap = np.zeros((n, n))
    for _, row in df.iterrows():
        h, a = int(row[home_col]), int(row[away_col])
        if h < n and a < n:
            heatmap[a, h] += 1
    return heatmap


def _plot_score_heatmap(ax: plt.Axes, heatmap: np.ndarray, cmap: str,
                         title: str, vmax: float = None) -> None:
    """Actual/simulated score heatmap with correctly-oriented tick labels.

    ``vmax`` fixes the colour range to [0, vmax] (used so panels (e) and (f)
    share one colour scale); None lets seaborn pick it from this heatmap.
    """
    n = heatmap.shape[0]
    flipped = np.flipud(heatmap)
    # After flipping, row 0 (top) of `flipped` holds away-score = n-1, so the
    # y tick label for that row must read n-1, not 0.
    yticklabels = list(range(n - 1, -1, -1))
    xticklabels = list(range(n))
    sns.heatmap(flipped, cmap=cmap, ax=ax, cbar_kws={"label": "Count"},
                vmin=0 if vmax is not None else None, vmax=vmax,
                xticklabels=xticklabels, yticklabels=yticklabels)
    ax.set_title(title, fontsize=PANEL_LABEL_FONTSIZE, fontweight="bold", loc="left")
    ax.set_xlabel("Home Score")
    ax.set_ylabel("Away Score")


def _plot_diff_heatmap(ax: plt.Axes, df: pd.DataFrame, title: str) -> None:
    """Difference heatmap, binned so 0 sits at the CENTER of a cell."""
    diff_home = (df["home_score_actual"] - df["home_score_simulated"]).values
    diff_away = (df["away_score_actual"] - df["away_score_simulated"]).values
    max_diff = int(max(np.abs(diff_home).max(), np.abs(diff_away).max()))

    # Bin edges chosen so integer values land on bin CENTERS.
    edges = np.arange(-max_diff - 0.5, max_diff + 1.5, 1.0)
    centers = np.arange(-max_diff, max_diff + 1)  # length == len(edges) - 1

    diff_heatmap, _, _ = np.histogram2d(diff_away, diff_home, bins=edges)
    flipped = np.flipud(diff_heatmap)
    n = len(centers)

    yticklabels = list(centers[::-1])
    xticklabels = list(centers)

    vmax = np.abs(flipped).max()
    sns.heatmap(flipped, cmap="Purples", ax=ax,
                cbar_kws={"label": "Count"}, vmin=0, vmax=vmax,
                xticklabels=xticklabels, yticklabels=yticklabels)

    zero_idx = int(np.where(centers == 0)[0][0])
    zero_col = zero_idx + 0.5                    # center of the zero column
    zero_row_flipped = (n - 1 - zero_idx) + 0.5   # center of the zero row (post-flip)
    ax.axvline(zero_col, color="red", linestyle="--", linewidth=1.5)
    ax.axhline(zero_row_flipped, color="red", linestyle="--", linewidth=1.5)

    ax.set_title(title, fontsize=PANEL_LABEL_FONTSIZE, fontweight="bold", loc="left")
    ax.set_xlabel("Home Goals (Actual \u2212 Simulated)")
    ax.set_ylabel("Away Goals (Actual \u2212 Simulated)")


# ── Figure assembly ───────────────────────────────────────────────────────────

def make_figure(df_epl: pd.DataFrame, df_evt: pd.DataFrame,
                 out_path: Path) -> None:
    fig = plt.figure(figsize=(16, 16))
    # 6 columns so that row 1/2 (2 panels x 3 cols each) and row 3
    # (3 panels x 2 cols each) all span the same total width.
    gs = fig.add_gridspec(3, 6, hspace=0.45, wspace=0.55)

    ax_goals  = fig.add_subplot(gs[0, 0:3])
    ax_events = fig.add_subplot(gs[0, 3:6])
    ax_cnt    = fig.add_subplot(gs[1, 0:3])
    ax_meandt = fig.add_subplot(gs[1, 3:6])
    ax_hm_act = fig.add_subplot(gs[2, 0:2])
    ax_hm_sim = fig.add_subplot(gs[2, 2:4])
    ax_hm_dif = fig.add_subplot(gs[2, 4:6])

    print("── Distributional statistics (see figure text/caption) ──────────")
    plot_total_goals(ax_goals, df_epl)
    plot_total_events(ax_events, df_epl)
    print("───────────────────────────────────────────────────────────────\n")

    plot_event_count_scatter(ax_cnt, df_evt)
    plot_mean_delta_t_scatter(ax_meandt, df_evt)

    # Panels (e) and (f) share one unified score range so their x/y limits
    # match each other exactly (both computed off the combined actual +
    # simulated max score, across both home and away columns).
    shared_n = int(max(
        df_epl["home_score_actual"].max(),
        df_epl["away_score_actual"].max(),
        df_epl["home_score_simulated"].max(),
        df_epl["away_score_simulated"].max(),
    )) + 1

    # ... and one colour range, [0, max count over both panels].
    hm_act = compute_score_heatmap(df_epl, "actual", n=shared_n)
    hm_sim = compute_score_heatmap(df_epl, "simulated", n=shared_n)
    shared_vmax = float(max(hm_act.max(), hm_sim.max()))

    _plot_score_heatmap(ax_hm_act, hm_act, "Blues", "(e) Actual Match Scores",
                         vmax=shared_vmax)
    _plot_score_heatmap(ax_hm_sim, hm_sim, "Oranges", "(f) Simulated Match Scores",
                         vmax=shared_vmax)
    _plot_diff_heatmap(ax_hm_dif, df_epl,
                       "(g) Difference (Actual \u2212 Simulated)")

    fig.suptitle("Simulation Accuracy Evaluation", fontsize=15,
                 fontweight="bold", y=0.995)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    sims_dir = Path(sys.argv[1])
    if not sims_dir.exists():
        print(f"ERROR: directory not found: {sims_dir}")
        sys.exit(1)
    if sims_dir.name != "simulations":
        print(f"Note: directory name is '{sims_dir.name}', expected it to "
              f"end in 'simulations'. Proceeding anyway.")

    epl_csv = sims_dir / "epl_2024_2025.csv"
    evt_csv = sims_dir / "delta_t_by_event_base.csv"

    print(f"Loading {epl_csv} ...")
    df_epl = load_epl_results(epl_csv)
    print(f"  {len(df_epl)} rows loaded\n")

    print(f"Loading {evt_csv} ...")
    df_evt = load_event_timing(evt_csv)
    print(f"  {len(df_evt)} event-base rows loaded\n")

    out_path = sims_dir / "accuracy_figure.png"
    make_figure(df_epl, df_evt, out_path)


if __name__ == "__main__":
    main()