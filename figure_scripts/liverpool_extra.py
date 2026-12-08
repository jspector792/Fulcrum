"""Analyze whether the model simulates a more defensive Liverpool shape as
attacking subs are introduced, using the same tier/subs sweep traces as
plot_liverpool_sweep.py.

For each Liverpool event in each rollout trace, computes three per-event
fractions (denominator = all "meaningful" Liverpool events, i.e. excluding
administrative half_start/half_end rows which carry no real touch/location
information):

    1. own_half_frac  -- fraction of ALL events (both teams combined) with
       loc_x in Liverpool's defensive half (x < pitch_length_x / 2). This is
       a match-level positional measure, not scoped to Liverpool's own
       touches: an opponent shot or pass at low x is just as much "play
       happening in Liverpool's own half" as a Liverpool clearance there is.
       (Earlier versions of this script only counted Liverpool's own events
       here, which meant heavy opponent pressure in Liverpool's defensive
       third was invisible to this metric -- e.g. Man City attacking at low
       x wasn't counted at all. Fixed.)

       Assumes loc_x is a single fixed frame (not flipped per team/per
       possession) where Liverpool's defensive half is x < pitch_length_x/2
       -- confirmed against the actual data. Pitch length is PITCH_LENGTH_X
       (default 1.2, this dataset's normalized pitch length -- NOT raw 120).
       Verify PITCH_LENGTH_X against the actual data before trusting results.

    2. back_five_touch_frac -- fraction of events where the acting player is
       one of Liverpool's fixed back four + goalkeeper (BACK_FIVE_VOCAB_IDS
       below). These five players are never substituted anywhere in the
       sweep, so they can be hardcoded rather than re-derived per cell.
       (1 - back_five_touch_frac) is the attacking-six's touch share.

    3. pass_frac -- fraction of events where event_base == "pass".

As with plot_liverpool_sweep.py, all rollouts across the 3 opponents in a
tier/subs cell are pooled (60 games) before computing mean + 95% CI.

Besides shape_pooled_stats.csv (long format, mean + 95% CI) it writes shape_pooled_stats_wide.csv: one
row per (tier, subs) with, for each metric, <metric> (mean), <metric>_sem
(SEM over the cell's pooled games) and <metric>_p_value (two-sided Welch's
t-test of the per-game values against the same tier with one fewer sub;
NaN for subs = 0). The figure is unchanged.

Usage:
    python analyze_liverpool_defensive_shape.py \
        --sweep_root out/counterfactuals/liverpool_sweep \
        --out_dir out/counterfactuals/liverpool_sweep/analysis
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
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

# GK + back four. Fixed across the entire sweep -- these five are never part
# of liverpool_subs in any cell, so they're hardcoded rather than re-derived
# from each run_summary.json's liverpool_target_lineup/liverpool_subs.
BACK_FIVE_VOCAB_IDS = {
    1628,  # alisson_ramsés_becker (GK)
    854,   # virgil_van_dijk
    2364,  # jarell_quansah
    1294,  # andrew_robertson
    1394,  # trent_alexander_arnold
}

# Administrative event rows that don't represent a real touch/location and
# are excluded from all three metrics' denominators.
ADMIN_EVENT_BASES = {"half_start", "half_end"}

PITCH_LENGTH_X = 1.2  # normalized pitch length in this dataset (NOT raw 120); own-half threshold = half of this


def discover_cells(sweep_root: Path) -> Dict[Tuple[int, int], Path]:
    cells: Dict[Tuple[int, int], Path] = {}
    for child in sorted(sweep_root.iterdir()):
        if not child.is_dir():
            continue
        m = CELL_DIR_RE.match(child.name)
        if not m:
            continue
        cells[(int(m.group(1)), int(m.group(2)))] = child
    return cells


def discover_opponents(cell_dir: Path) -> List[Path]:
    return sorted(p.parent for p in cell_dir.glob("*/run_summary.json"))


def mean_ci95(values: List[float]) -> Tuple[float, float, float, int]:
    arr = np.asarray(values, dtype=np.float64)
    n = arr.size
    mean = float(arr.mean())
    if n < 2:
        return mean, mean, mean, n
    sem = float(arr.std(ddof=1) / math.sqrt(n))
    if _HAVE_SCIPY:
        half_width = _scipy_stats.t.ppf(0.975, df=n - 1) * sem
    else:
        half_width = 1.96 * sem
    return mean, mean - half_width, mean + half_width, n


def rollout_shape_fractions(trace_path: Path, pitch_length_x: float) -> Tuple[float, float, float]:
    """Returns (own_half_frac, back_five_touch_frac, pass_frac) for one
    rollout's trace.

    own_half_frac is computed over ALL non-admin events from BOTH teams
    (numerator and denominator both pool home_away in {1, 2}) -- it answers
    "what fraction of the match is being played in Liverpool's defensive
    half", regardless of which team is doing the acting there.

    back_five_touch_frac and pass_frac remain scoped to Liverpool's own
    events only (home_away == 1), since those are inherently about what
    Liverpool specifically is doing on the ball.
    """
    own_half_all = 0
    total_all = 0

    back_five_touches = 0
    passes = 0
    total_liverpool = 0

    half_line = pitch_length_x / 2.0

    with trace_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            ha = int(row["home_away"])
            if ha not in (1, 2):
                continue  # unattributed event, not real match play
            if row["event_base"] in ADMIN_EVENT_BASES:
                continue

            total_all += 1
            if float(row["loc_x"]) < half_line:
                own_half_all += 1

            if ha == 1:
                total_liverpool += 1
                if int(row["player_id"]) in BACK_FIVE_VOCAB_IDS:
                    back_five_touches += 1
                if row["event_base"] == "pass":
                    passes += 1

    if total_all == 0:
        raise RuntimeError(
            f"{trace_path}: found zero non-admin events from either team -- trace "
            f"may be empty, mislabeled, or ADMIN_EVENT_BASES is excluding too much."
        )
    if total_liverpool == 0:
        raise RuntimeError(
            f"{trace_path}: found zero non-admin Liverpool events -- trace "
            f"may be empty, mislabeled, or home_away convention has changed."
        )

    return own_half_all / total_all, back_five_touches / total_liverpool, passes / total_liverpool


def collect_cell_stats(cell_dir: Path, pitch_length_x: float) -> Dict[str, List[float]]:
    own_half_fracs: List[float] = []
    back_five_fracs: List[float] = []
    pass_fracs: List[float] = []

    n_pooled = 0
    n_expected = 0

    for opp_dir in discover_opponents(cell_dir):
        with (opp_dir / "run_summary.json").open("r", encoding="utf-8") as fh:
            summary = json.load(fh)
        n_expected += int(summary["rollouts"])

        for r_idx in range(int(summary["rollouts"])):
            trace_path = opp_dir / "traces" / f"rollout_{r_idx}.csv"
            if not trace_path.exists():
                raise FileNotFoundError(f"Expected trace not found: {trace_path}")
            own_half, back_five, passing = rollout_shape_fractions(trace_path, pitch_length_x)
            own_half_fracs.append(own_half)
            back_five_fracs.append(back_five)
            pass_fracs.append(passing)
            n_pooled += 1

    if n_pooled != n_expected:
        raise RuntimeError(
            f"{cell_dir}: pooled {n_pooled} rollouts but opponent run_summary.json "
            f"files declare {n_expected} total -- some rollouts may be missing."
        )

    # Per-game values; build_table() reduces them to mean + CI and
    # write_wide_csv() to mean / SEM / Welch p.
    return {
        "own_half_frac": own_half_fracs,
        "back_five_touch_frac": back_five_fracs,
        "pass_frac": pass_fracs,
    }


def build_table(sweep_root: Path, pitch_length_x: float):
    """Returns (table, raw): table = {(tier, subs): {metric: (mean, ci_low, ci_high, n)}},
    raw = {(tier, subs): {metric: per-game values}}."""
    cells = discover_cells(sweep_root)
    if not cells:
        raise RuntimeError(f"No tier_<n>_subs_<m> directories found under {sweep_root}")
    table: Dict[Tuple[int, int], Dict[str, Tuple[float, float, float, int]]] = {}
    raw: Dict[Tuple[int, int], Dict[str, List[float]]] = {}
    for (tier, subs), cell_dir in cells.items():
        print(f"Processing tier={tier} subs={subs} ({cell_dir}) ...")
        raw[(tier, subs)] = collect_cell_stats(cell_dir, pitch_length_x)
        table[(tier, subs)] = {m: mean_ci95(v) for m, v in raw[(tier, subs)].items()}
    return table, raw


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


def write_tidy_csv(table, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["tier", "subs", "metric", "mean", "ci95_low", "ci95_high", "n"])
        for (tier, subs), metrics in sorted(table.items()):
            for metric_key, (mean, lo, hi, n) in metrics.items():
                writer.writerow([tier, subs, metric_key, mean, lo, hi, n])
    print(f"Wrote tidy stats to {out_path}")


def plot_shape(table, out_path: Path) -> None:
    tiers = sorted({t for t, _ in table})
    subs_values = sorted({s for _, s in table})

    metrics = [
        ("own_half_frac", "Fraction of ALL events (both teams)\nin Liverpool's defensive half"),
        ("back_five_touch_frac", "Fraction of touches by\nback four + goalkeeper"),
        ("pass_frac", "Fraction of events\nthat are passes"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharex=True)

    for ax, (metric_key, ylabel) in zip(axes, metrics):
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
        ax.set_xticks(subs_values)
        ax.grid(alpha=0.3)

    axes[0].legend(loc="best", fontsize=8, frameon=True)
    fig.suptitle(
        "Liverpool positional/passing shape vs. schedule tier x squad depth\n"
        "(95% CI, n=60 games/cell)",
        fontsize=13,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    print(f"Wrote figure to {out_path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sweep_root", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--pitch_length_x", type=float, default=PITCH_LENGTH_X,
                   help="Pitch length along x, used to place the own-half threshold at half this value. "
                        "Default (1.2) matches this dataset's normalized coordinates -- override if your "
                        "data uses a different scale.")
    args = p.parse_args()

    sweep_root = Path(args.sweep_root)
    out_dir = Path(args.out_dir)

    table, raw = build_table(sweep_root, args.pitch_length_x)
    write_tidy_csv(table, out_dir / "shape_pooled_stats.csv")
    write_wide_csv(raw, out_dir / "shape_pooled_stats_wide.csv")
    plot_shape(table, out_dir / "liverpool_shape_figure.png")


if __name__ == "__main__":
    main()