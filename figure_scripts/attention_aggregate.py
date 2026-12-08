"""Heatmaps of per-(layer, head) attention distance statistics.

Reads a CSV with columns:
    layer, head, mean_attn_distance_mean, mean_attn_distance_std,
    p95_attn_distance_mean, p95_attn_distance_std

Produces a 2-row, 1-column figure:
    row 1: mean attention distance, per (layer, head)
    row 2: 95th-percentile attention distance, per (layer, head)

Both heatmaps share the same color scale (vmin/vmax computed across both
matrices combined), and each colorbar explicitly labels that shared min and
max value as tick marks, so the two panels are directly comparable by eye.

Usage:
    python plot_attention_distance_heatmaps.py \
        --csv_path out/attention_aggregate/retrain_curriculum/attention_aggregate_stats.csv \
        --out_dir out/attention_aggregate/retrain_curriculum/analysis
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def build_grid(df: pd.DataFrame, value_col: str, n_layers: int, n_heads: int) -> np.ndarray:
    grid = np.full((n_layers, n_heads), np.nan)
    for _, row in df.iterrows():
        grid[int(row["layer"]), int(row["head"])] = row[value_col]
    if np.isnan(grid).any():
        missing = [(l, h) for l in range(n_layers) for h in range(n_heads) if np.isnan(grid[l, h])]
        raise RuntimeError(
            f"Missing (layer, head) combinations for column {value_col!r}: {missing}. "
            f"Expected a complete {n_layers}x{n_heads} grid."
        )
    return grid


def plot_heatmaps(mean_grid: np.ndarray, p95_grid: np.ndarray, out_path: Path) -> None:
    vmin = min(mean_grid.min(), p95_grid.min())
    vmax = max(mean_grid.max(), p95_grid.max())

    n_layers, n_heads = mean_grid.shape

    fig, axes = plt.subplots(2, 1, figsize=(max(8, n_heads * 0.6), max(8, n_layers * 0.9)))

    panels = [
        (mean_grid, "Mean attention distance"),
        (p95_grid, "95th-percentile attention distance"),
    ]

    for ax, (grid, title) in zip(axes, panels):
        im = ax.imshow(grid, vmin=vmin, vmax=vmax, cmap="viridis", aspect="auto", origin="lower")
        ax.set_title(title)
        ax.set_xlabel("head")
        ax.set_ylabel("layer")
        ax.set_xticks(range(n_heads))
        ax.set_yticks(range(n_layers))

        cbar = fig.colorbar(im, ax=ax)
        ticks = np.linspace(vmin, vmax, 5)
        cbar.set_ticks(ticks)
        cbar.set_ticklabels([f"{t:.2f}" for t in ticks])
        cbar.set_label(f"attention distance  (shared scale: {vmin:.2f} - {vmax:.2f})")

    fig.suptitle("Attention distance by layer/head", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    print(f"Wrote figure to {out_path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv_path", required=True)
    p.add_argument("--out_dir", required=True)
    args = p.parse_args()

    df = pd.read_csv(args.csv_path)
    n_layers = int(df["layer"].max()) + 1
    n_heads = int(df["head"].max()) + 1

    mean_grid = build_grid(df, "mean_attn_distance_mean", n_layers, n_heads)
    p95_grid = build_grid(df, "p95_attn_distance_mean", n_layers, n_heads)

    plot_heatmaps(mean_grid, p95_grid, Path(args.out_dir) / "attention_distance_heatmaps.png")


if __name__ == "__main__":
    main()