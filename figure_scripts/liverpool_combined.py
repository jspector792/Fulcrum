"""Combine outputs from plot_liverpool_sweep.py and
analyze_liverpool_defensive_shape.py into one 2x2 summary figure.

Reads the two tidy CSVs those scripts already write (no re-parsing of
traces -- this just recombines already-pooled cell-level stats):

    sweep_pooled_stats.csv  (from plot_liverpool_sweep.py)
        columns: tier, subs, metric, mean, ci95_low, ci95_high, n
        metrics used here: goal_differential, shot_differential, possession

    shape_pooled_stats.csv  (from analyze_liverpool_defensive_shape.py)
        columns: tier, subs, metric, mean, ci95_low, ci95_high, n
        metric used here: back_five_touch_frac

Panels:
    a. Goal differential (Liverpool - opponent)
    b. Shot differential (Liverpool - opponent)
    c. Liverpool possession fraction
    d. Touch share held by back four + goalkeeper

Usage:
    python plot_liverpool_combined_figure.py \
        --sweep_stats out/counterfactuals/liverpool_sweep/analysis/sweep_pooled_stats.csv \
        --shape_stats out/counterfactuals/liverpool_sweep/analysis/shape_pooled_stats.csv \
        --out_dir out/counterfactuals/liverpool_sweep/analysis
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


TIER_LABELS = {
    0: "Top table\n(Arsenal / Man City / Chelsea)",
    1: "Mid table\n(Brentford / Bournemouth / Brighton)",
    2: "Relegation\n(Ipswich / Southampton / Leicester)",
}
TIER_COLORS = {0: "#05409e", 1: "#fccb05", 2: "#fc03df"}

# (source key, metric name in that CSV, panel label, letter, is_differential)
PANELS = [
    ("sweep", "goal_differential", "Goal differential\n(Liverpool - opponent)", "a", True),
    ("sweep", "shot_differential", "Shot differential\n(Liverpool - opponent)", "b", True),
    ("sweep", "possession", "Liverpool possession fraction", "c", False),
    ("shape", "back_five_touch_frac", "Touch share: back four + goalkeeper", "d", False),
]


def load_tidy_csv(path: Path) -> Dict[Tuple[int, int, str], Tuple[float, float, float, int]]:
    """Returns {(tier, subs, metric): (mean, ci_low, ci_high, n)}."""
    table: Dict[Tuple[int, int, str], Tuple[float, float, float, int]] = {}
    with path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            key = (int(row["tier"]), int(row["subs"]), row["metric"])
            table[key] = (
                float(row["mean"]),
                float(row["ci95_low"]),
                float(row["ci95_high"]),
                int(row["n"]),
            )
    return table


def check_cell_coverage(sweep_table, shape_table) -> None:
    sweep_cells = {(t, s) for (t, s, _m) in sweep_table}
    shape_cells = {(t, s) for (t, s, _m) in shape_table}
    if sweep_cells != shape_cells:
        only_sweep = sorted(sweep_cells - shape_cells)
        only_shape = sorted(shape_cells - sweep_cells)
        raise RuntimeError(
            f"sweep_pooled_stats.csv and shape_pooled_stats.csv cover different "
            f"tier/subs cells -- refusing to combine mismatched data.\n"
            f"  Cells only in sweep_pooled_stats.csv: {only_sweep}\n"
            f"  Cells only in shape_pooled_stats.csv: {only_shape}"
        )


def plot_combined(sweep_table, shape_table, out_path: Path) -> None:
    sources = {"sweep": sweep_table, "shape": shape_table}
    all_cells = {(t, s) for (t, s, _m) in sweep_table}
    tiers = sorted({t for t, _s in all_cells})
    subs_values = sorted({s for _t, s in all_cells})

    fig, axes = plt.subplots(2, 2, figsize=(12, 10), sharex=True)
    flat_axes = axes.flatten()

    for ax, (source_key, metric_key, ylabel, letter, is_differential) in zip(flat_axes, PANELS):
        table = sources[source_key]
        for tier in tiers:
            xs, means, lo, hi = [], [], [], []
            for subs in subs_values:
                key = (tier, subs, metric_key)
                if key not in table:
                    continue
                m, ci_lo, ci_hi, _n = table[key]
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
        ax.set_title(f"({letter})", loc="left", fontweight="bold", fontsize=11)

    flat_axes[0].legend(loc="best", fontsize=8, frameon=True)
    fig.suptitle(
        "Liverpool counterfactual sweep: outcomes and playing shape\n"
        "(95% CI, n=60 games/cell)",
        fontsize=13,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    print(f"Wrote figure to {out_path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sweep_stats", required=True,
                   help="Path to sweep_pooled_stats.csv from plot_liverpool_sweep.py")
    p.add_argument("--shape_stats", required=True,
                   help="Path to shape_pooled_stats.csv from analyze_liverpool_defensive_shape.py")
    p.add_argument("--out_dir", required=True)
    args = p.parse_args()

    sweep_table = load_tidy_csv(Path(args.sweep_stats))
    shape_table = load_tidy_csv(Path(args.shape_stats))
    check_cell_coverage(sweep_table, shape_table)

    plot_combined(sweep_table, shape_table, Path(args.out_dir) / "liverpool_combined_figure.png")


if __name__ == "__main__":
    main()