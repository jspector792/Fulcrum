"""Parse and plot results from the Liverpool counterfactual substitution sweep.

Expected directory layout (produced by simulate_counterfactual_lineup.py):

    <sweep_root>/tier_<n>_subs_<m>/<opponent_label>/
        run_summary.json       -- per-match aggregate + per-rollout list
        windowed_stats.csv      -- long-format per-rollout time-windowed stats (unused here)
        traces/rollout_<r>.csv  -- full per-event trace for rollout r

    n in {0, 1, 2}  -- schedule tier (0 = top table, 1 = mid table, 2 = relegation)
    m in {0..6}     -- number of Liverpool subs applied (cumulative)

This script pools all rollouts across the three opponents within a
tier/subs cell (60 games total: 3 opponents x 20 rollouts) and computes,
per cell:

    - goal differential (Liverpool goals - opponent goals), from
      run_summary.json's rollout_summaries (final_home_goals/final_away_goals)
    - shot differential (Liverpool shots - opponent shots), computed from
      the raw per-event traces since run_summary.json only stores a
      COMBINED shot count (total_shots), not split by team
    - Liverpool possession fraction, from rollout_summaries (home_possession)

For each metric it reports the pooled mean and a 95% confidence interval
(t-distribution if scipy is available, else a normal approximation),
then produces a single 1x3 sweep figure: x-axis = number of subs (0-6),
one line per tier, one panel per metric.

Besides sweep_pooled_stats.csv (long format, mean + 95% CI) it writes sweep_pooled_stats_wide.csv: one
row per (tier, subs) with, for each metric, <metric> (mean), <metric>_sem
(SEM over the cell's pooled games) and <metric>_p_value (two-sided Welch's
t-test of the per-game values against the same tier with one fewer sub;
NaN for subs = 0). The figure is unchanged.

Usage:
    python plot_liverpool_sweep.py \
        --sweep_root out/counterfactuals/liverpool_sweep \
        --out_dir out/counterfactuals/liverpool_sweep/analysis
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from scipy import stats as _scipy_stats
    _HAVE_SCIPY = True
except ImportError:
    _HAVE_SCIPY = False


TIER_LABELS = {
    0: "Top table\n(Arsenal / Man City / Chelsea)",
    1: "Mid table\n(Brentford / Bournemouth / Brighton)",
    2: "Relegation\n(Ipswich / Southampton / Leicester)",
}
TIER_COLORS = {0: "#1f77b4", 1: "#2ca02c", 2: "#d62728"}

CELL_DIR_RE = re.compile(r"^tier_(\d+)_subs_(\d+)$")

# event_base values that count as a shot. run_summary.json's total_shots is
# validated against this per rollout below; if the sets disagree the script
# raises rather than silently reporting the wrong differential.
SHOT_BASE_CANDIDATES = [
    {"shot"},
    {"shot", "shot_penalty"},
]


def discover_cells(sweep_root: Path) -> Dict[Tuple[int, int], Path]:
    """Map (tier, subs) -> cell directory path."""
    cells: Dict[Tuple[int, int], Path] = {}
    for child in sorted(sweep_root.iterdir()):
        if not child.is_dir():
            continue
        m = CELL_DIR_RE.match(child.name)
        if not m:
            continue
        tier, subs = int(m.group(1)), int(m.group(2))
        cells[(tier, subs)] = child
    return cells


def discover_opponents(cell_dir: Path) -> List[Path]:
    """Each opponent subfolder is identified by containing run_summary.json."""
    return sorted(p.parent for p in cell_dir.glob("*/run_summary.json"))


def resolve_shot_base_set(rollout_summary: dict, trace_rows: List[dict]) -> set:
    """Pick the event_base set whose count matches total_shots for this rollout.

    Tries SHOT_BASE_CANDIDATES in order; returns the first that matches.
    Raises if none match, so a silent miscount never reaches the plot.
    """
    expected = rollout_summary["total_shots"]
    for candidate in SHOT_BASE_CANDIDATES:
        n = sum(1 for r in trace_rows if r["event_base"] in candidate)
        if n == expected:
            return candidate
    counts = {tuple(sorted(c)): sum(1 for r in trace_rows if r["event_base"] in c)
              for c in SHOT_BASE_CANDIDATES}
    raise RuntimeError(
        f"Could not match total_shots={expected} to any shot-base definition. "
        f"Tried: {counts}. Trace may use different event_base names than expected "
        f"-- inspect distinct event_base values in the trace and update "
        f"SHOT_BASE_CANDIDATES."
    )


def load_trace(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def shot_differential_for_rollout(
    rollout_summary: dict,
    trace_path: Path,
    shot_base_set: set,
) -> int:
    rows = load_trace(trace_path)
    home_shots = sum(1 for r in rows if r["event_base"] in shot_base_set and int(r["home_away"]) == 1)
    away_shots = sum(1 for r in rows if r["event_base"] in shot_base_set and int(r["home_away"]) == 2)
    total = home_shots + away_shots
    if total != rollout_summary["total_shots"]:
        raise RuntimeError(
            f"{trace_path}: home({home_shots}) + away({away_shots}) = {total} shots "
            f"does not match run_summary.json total_shots={rollout_summary['total_shots']} "
            f"for this rollout. Refusing to report a possibly-wrong differential."
        )
    return home_shots - away_shots


def mean_ci95(values: List[float]) -> Tuple[float, float, float, int]:
    """Returns (mean, ci_low, ci_high, n)."""
    arr = np.asarray(values, dtype=np.float64)
    n = arr.size
    mean = float(arr.mean())
    if n < 2:
        return mean, mean, mean, n
    sem = float(arr.std(ddof=1) / math.sqrt(n))
    if _HAVE_SCIPY:
        half_width = _scipy_stats.t.ppf(0.975, df=n - 1) * sem
    else:
        half_width = 1.96 * sem  # normal approximation
    return mean, mean - half_width, mean + half_width, n


def collect_cell_stats(cell_dir: Path) -> Dict[str, List[float]]:
    """Pool goal diff, shot diff, and possession across all opponents/rollouts
    in one tier/subs cell. Returns {metric_name: [per-game values]}."""
    goal_diffs: List[float] = []
    possessions: List[float] = []
    shot_diffs: List[float] = []
    liverpool_goals: List[float] = []
    shots_allowed: List[float] = []

    shot_base_set = None  # resolved once per cell and reused, then spot-checked

    for opp_dir in discover_opponents(cell_dir):
        with (opp_dir / "run_summary.json").open("r", encoding="utf-8") as fh:
            summary = json.load(fh)

        for r_idx, rollout in enumerate(summary["rollout_summaries"]):
            goal_diffs.append(rollout["final_home_goals"] - rollout["final_away_goals"])
            possessions.append(rollout["home_possession"])
            liverpool_goals.append(rollout["final_home_goals"])

            trace_path = opp_dir / "traces" / f"rollout_{r_idx}.csv"
            if not trace_path.exists():
                raise FileNotFoundError(f"Expected trace not found: {trace_path}")
            trace_rows = load_trace(trace_path)

            if shot_base_set is None:
                shot_base_set = resolve_shot_base_set(rollout, trace_rows)

            home_shots = sum(1 for row in trace_rows
                              if row["event_base"] in shot_base_set and int(row["home_away"]) == 1)
            away_shots = sum(1 for row in trace_rows
                              if row["event_base"] in shot_base_set and int(row["home_away"]) == 2)
            total = home_shots + away_shots
            if total != rollout["total_shots"]:
                raise RuntimeError(
                    f"{trace_path}: shot-base set {shot_base_set} gives {total} shots, "
                    f"but run_summary.json total_shots={rollout['total_shots']} for this "
                    f"rollout. The shot-base definition may not be consistent across "
                    f"rollouts within this cell -- investigate before trusting this figure."
                )
            shot_diffs.append(home_shots - away_shots)
            shots_allowed.append(away_shots)

    n_games = len(goal_diffs)
    expected_n = sum(r["rollouts"] for r in [
        json.load((p / "run_summary.json").open("r", encoding="utf-8"))
        for p in discover_opponents(cell_dir)
    ])
    if n_games != expected_n:
        raise RuntimeError(
            f"{cell_dir}: pooled {n_games} rollouts but opponent run_summary.json "
            f"files declare {expected_n} total -- some rollouts may be missing."
        )

    # Per-game values; build_sweep_table() reduces them to mean + CI and
    # write_wide_csv() to mean / SEM / Welch p.
    return {
        "goal_differential": goal_diffs,
        "shot_differential": shot_diffs,
        "possession": possessions,
        "liverpool_goals": liverpool_goals,
        "shots_allowed": shots_allowed,
    }


def build_sweep_table(sweep_root: Path):
    """Returns (table, raw): table = {(tier, subs): {metric: (mean, ci_low, ci_high, n)}},
    raw = {(tier, subs): {metric: per-game values}}."""
    cells = discover_cells(sweep_root)
    if not cells:
        raise RuntimeError(f"No tier_<n>_subs_<m> directories found under {sweep_root}")

    table: Dict[Tuple[int, int], Dict[str, Tuple[float, float, float, int]]] = {}
    raw: Dict[Tuple[int, int], Dict[str, List[float]]] = {}
    for (tier, subs), cell_dir in cells.items():
        print(f"Processing tier={tier} subs={subs} ({cell_dir}) ...")
        raw[(tier, subs)] = collect_cell_stats(cell_dir)
        table[(tier, subs)] = {m: mean_ci95(v) for m, v in raw[(tier, subs)].items()}
    return table, raw


def plot_sweep(
    table: Dict[Tuple[int, int], Dict[str, Tuple[float, float, float, int]]],
    out_path: Path,
) -> None:
    tiers = sorted({t for t, _ in table})
    subs_values = sorted({s for _, s in table})

    metrics = [
        ("goal_differential", "Goal differential\n(Liverpool - opponent)", True),
        ("shot_differential", "Shot differential\n(Liverpool - opponent)", True),
        ("possession", "Liverpool possession fraction", False),
        ("liverpool_goals", "Liverpool goals scored", False),
        ("shots_allowed", "Shots allowed\n(opponent shots)", False),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharex=True)
    flat_axes = axes.flatten()

    for ax, (metric_key, ylabel, is_differential) in zip(flat_axes, metrics):
        for tier in tiers:
            xs, means, lo, hi = [], [], [], []
            for subs in subs_values:
                if (tier, subs) not in table:
                    continue
                m, ci_lo, ci_hi, _n = table[(tier, subs)][metric_key]
                xs.append(subs)
                means.append(m)
                lo.append(ci_lo)
                hi.append(ci_hi)
            color = TIER_COLORS.get(tier, None)
            ax.plot(xs, means, marker="o", color=color, label=TIER_LABELS.get(tier, f"Tier {tier}"))
            ax.fill_between(xs, lo, hi, color=color, alpha=0.2, linewidth=0)

        ax.set_xlabel("Number of Liverpool subs applied")
        ax.set_ylabel(ylabel)
        if is_differential:
            ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
        ax.set_xticks(subs_values)
        ax.grid(alpha=0.3)

    # Hide the unused 6th slot in the 2x3 grid and put the legend there instead.
    legend_ax = flat_axes[len(metrics)]
    legend_ax.axis("off")
    handles, labels = flat_axes[0].get_legend_handles_labels()
    legend_ax.legend(handles, labels, loc="center", fontsize=10, frameon=True)

    fig.suptitle("Liverpool counterfactual sweep: schedule tier x squad depth (95% CI, n=60/cell)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    print(f"Wrote figure to {out_path}")


def sem(values: List[float]) -> float:
    """Standard error of the mean (ddof=1); NaN with fewer than 2 values."""
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.std(ddof=1) / math.sqrt(arr.size)) if arr.size > 1 else float("nan")


def welch_p(a: List[float], b: List[float]) -> float:
    """Two-sided Welch's t-test p-value; NaN if either side has < 2 values,
    both have zero variance, or scipy is unavailable."""
    if not _HAVE_SCIPY or len(a) < 2 or len(b) < 2:
        return float("nan")
    a_arr, b_arr = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a_arr.std() == 0 and b_arr.std() == 0:
        return float("nan")
    return float(_scipy_stats.ttest_ind(a_arr, b_arr, equal_var=False).pvalue)


def write_wide_csv(raw: Dict[Tuple[int, int], Dict[str, List[float]]], out_path: Path) -> None:
    """One row per (tier, subs): for each metric its mean, SEM over the cell's
    games, and the Welch's t-test p-value against the same tier with one fewer
    sub (NaN for subs = 0 or when that cell is missing)."""
    metrics = list(next(iter(raw.values())).keys())
    header = ["tier", "subs", "n_games"]
    for m in metrics:
        header += [m, f"{m}_sem", f"{m}_p_value"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        for (tier, subs), values in sorted(raw.items()):
            prev = raw.get((tier, subs - 1))
            row = [tier, subs, len(next(iter(values.values())))]
            for m in metrics:
                v = values[m]
                row += [float(np.mean(v)), sem(v), welch_p(v, prev[m]) if prev is not None else float("nan")]
            writer.writerow(row)
    if not _HAVE_SCIPY:
        print("WARNING: scipy not available -- p-value columns are NaN")
    print(f"Wrote wide stats (mean / SEM / Welch p vs. subs-1) to {out_path}")


def write_tidy_csv(
    table: Dict[Tuple[int, int], Dict[str, Tuple[float, float, float, int]]],
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["tier", "subs", "metric", "mean", "ci95_low", "ci95_high", "n"])
        for (tier, subs), metrics in sorted(table.items()):
            for metric_key, (mean, lo, hi, n) in metrics.items():
                writer.writerow([tier, subs, metric_key, mean, lo, hi, n])
    print(f"Wrote tidy stats to {out_path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sweep_root", required=True,
                   help="Path to out/counterfactuals/liverpool_sweep")
    p.add_argument("--out_dir", required=True,
                   help="Where to write the figure and tidy CSV")
    args = p.parse_args()

    sweep_root = Path(args.sweep_root)
    out_dir = Path(args.out_dir)

    table, raw = build_sweep_table(sweep_root)
    write_tidy_csv(table, out_dir / "sweep_pooled_stats.csv")
    write_wide_csv(raw, out_dir / "sweep_pooled_stats_wide.csv")
    plot_sweep(table, out_dir / "liverpool_sweep_figure.png")


if __name__ == "__main__":
    main()