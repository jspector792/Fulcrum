"""Cross-run stability analysis for repeated season simulations.

Consumes N run CSVs produced by ``simulate_season.py`` (same fixtures, same
model, different rollout seeds) and reports how stable the summary metrics —
per-game goals, per-game events, and simulated-vs-actual standings
Spearman r — are across runs, with 95% CIs and per-team league-table
trajectory bands.

Usage:
    python scripts/analyze_season_stability.py \
        --results_dir out/season_simulation/stability \
        --name_format epl_2024_2025_run \
        --out_dir     out/season_simulation/stability/analysis

Files matching ``{name_format}*.csv`` in ``--results_dir`` are loaded; the
integer suffix after the prefix identifies each run (e.g. ``..._run10.csv``
→ run 10). Actual scores are checked for consistency across runs and a
warning is printed if any mismatches are found.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# analyze_season_results.py lives at the project root; scripts/ needs the
# parent on sys.path to import it (same shim run_predictive_fidelity.py uses).
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from analyze_season_results import (  # noqa: E402
    compute_league_table,
    compute_league_table_multi,
    compute_spearman_standings,
    final_standings,
)


REQUIRED_COLUMNS = (
    "home_team", "away_team", "match_week",
    "home_score_simulated", "away_score_simulated", "total_events_simulated",
    "home_score_actual",    "away_score_actual",
)

CI_Z = 1.96


# ── Data loading ──────────────────────────────────────────────────────────────

def _parse_run_number(path: Path, name_format: str) -> Optional[int]:
    """Return the integer run id from ``{name_format}<N>.csv`` filenames.

    Returns ``None`` if the suffix is not a pure integer (so the caller can
    skip non-conforming files rather than crash on stray outputs).
    """
    stem = path.stem
    if not stem.startswith(name_format):
        return None
    tail = stem[len(name_format):]
    if not tail:
        return None
    # Allow an optional single non-digit separator between prefix and number
    # (e.g. ``epl_2024_2025_run_10`` as well as ``epl_2024_2025_run10``).
    m = re.match(r"^_?(\d+)$", tail)
    return int(m.group(1)) if m else None


def load_runs(results_dir: Path, name_format: str) -> Dict[int, pd.DataFrame]:
    """Glob and load all matching run CSVs, keyed by parsed integer run id.

    Sorts numerically (not lexicographically) so run 10 comes after run 2.
    Raises ``FileNotFoundError`` if no matching files exist.
    """
    if not results_dir.exists():
        raise FileNotFoundError(f"--results_dir does not exist: {results_dir}")

    candidates = sorted(results_dir.glob(f"{name_format}*.csv"))
    runs: Dict[int, pd.DataFrame] = {}
    skipped: List[str] = []
    for p in candidates:
        run_id = _parse_run_number(p, name_format)
        if run_id is None:
            skipped.append(p.name)
            continue
        df = pd.read_csv(p)
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(
                f"{p.name} is missing required columns: {missing}. "
                f"Expected schema matches simulate_season.py's output."
            )
        runs[run_id] = df

    if not runs:
        raise FileNotFoundError(
            f"No run CSVs matched pattern '{name_format}*.csv' in {results_dir}. "
            f"(Checked {len(candidates)} candidates; skipped non-numeric "
            f"suffixes: {skipped})"
        )

    # Return in numeric order.
    runs = {rid: runs[rid] for rid in sorted(runs.keys())}
    print(f"Found {len(runs)} run CSV(s) in {results_dir}")
    print(f"  matched pattern: {name_format}*.csv")
    print(f"  run ids: {list(runs.keys())}")
    if skipped:
        print(f"  skipped (non-numeric suffix): {skipped}")
    return runs


def check_actuals_consistent(runs: Dict[int, pd.DataFrame]) -> None:
    """Warn (but don't fail) if the actual-score columns differ across runs.

    Fixtures are keyed by ``(home_team, away_team, match_week)``. Actuals are
    real match data and MUST be identical for the same fixture — a mismatch
    means the run CSVs are not directly comparable.
    """
    if len(runs) < 2:
        return

    key_cols = ["home_team", "away_team", "match_week"]
    actual_cols = ["home_score_actual", "away_score_actual"]
    run_ids = list(runs.keys())
    ref_id = run_ids[0]
    ref = runs[ref_id].set_index(key_cols)[actual_cols].sort_index()

    for rid in run_ids[1:]:
        other = runs[rid].set_index(key_cols)[actual_cols].sort_index()
        common = ref.index.intersection(other.index)
        if len(common) == 0:
            print(f"  WARNING: run {rid} shares no fixtures with run {ref_id} — "
                  f"skipping actuals consistency check for this run.")
            continue
        diff = (ref.loc[common] != other.loc[common]).any(axis=1)
        if diff.any():
            n_mismatch = int(diff.sum())
            example = ref.loc[common][diff].head(3).index.tolist()
            print(f"  WARNING: {n_mismatch} fixture(s) have different actual "
                  f"scores between run {ref_id} and run {rid}. "
                  f"Example keys: {example}")


# ── Per-run statistics ────────────────────────────────────────────────────────

def compute_per_run_stats(runs: Dict[int, pd.DataFrame]) -> pd.DataFrame:
    """Compute per-run summary statistics.

    Uses ``compute_spearman_standings`` from analyze_season_results.py by
    tagging each run's DataFrame with ``simulation_id = run_id`` and stacking
    them — that way the reference implementation's per-simulation loop
    yields one row per run without any reimplementation.
    """
    tagged: List[pd.DataFrame] = []
    for rid, df in runs.items():
        d = df.copy()
        d["simulation_id"] = rid
        tagged.append(d)
    df_all = pd.concat(tagged, ignore_index=True)

    spearman_df = compute_spearman_standings(df_all)
    spearman_df = spearman_df.rename(columns={"simulation_id": "run_id"})

    per_run_rows = []
    for rid, df in runs.items():
        goals = (df["home_score_simulated"] + df["away_score_simulated"]).astype(float)
        events = df["total_events_simulated"].astype(float)
        per_run_rows.append({
            "run_id":              rid,
            "n_matches":           int(len(df)),
            "mean_goals_per_game": float(goals.mean()),
            "std_goals_per_game":  float(goals.std(ddof=1)) if len(goals) > 1 else 0.0,
            "mean_events_per_game": float(events.mean()),
            "std_events_per_game":  float(events.std(ddof=1)) if len(events) > 1 else 0.0,
        })
    per_run = pd.DataFrame(per_run_rows)
    per_run = per_run.merge(spearman_df, on="run_id", how="left")
    per_run = per_run.sort_values("run_id").reset_index(drop=True)
    return per_run


# ── Aggregate statistics ──────────────────────────────────────────────────────

def _mean_std_ci(values: np.ndarray) -> dict:
    """Mean, sample-std, and 1.96 * std/sqrt(n) half-width CI.

    With n == 1 the std and half_width are 0.
    """
    n = len(values)
    mean = float(np.mean(values))
    std = float(np.std(values, ddof=1)) if n > 1 else 0.0
    half = CI_Z * std / np.sqrt(n) if n > 1 else 0.0
    return {
        "mean":       mean,
        "std":        std,
        "ci_half":    float(half),
        "ci_lower":   mean - half,
        "ci_upper":   mean + half,
        "n_runs":     n,
    }


def compute_aggregate_stats(per_run: pd.DataFrame) -> dict:
    """Flatten mean/std/CI for the three headline metrics into one dict."""
    out: dict = {"n_runs": int(len(per_run))}
    for label, col in [
        ("goals_per_game",  "mean_goals_per_game"),
        ("events_per_game", "mean_events_per_game"),
        ("spearman_r",      "spearman_r"),
    ]:
        s = _mean_std_ci(per_run[col].to_numpy())
        for k, v in s.items():
            if k == "n_runs":
                continue
            out[f"{label}_{k}"] = v
    return out


def print_aggregate_stats(aggregate: dict) -> None:
    """Human-readable summary of aggregate stats to stdout."""
    n = aggregate["n_runs"]
    print("\n── Aggregate stability across runs ──────────────────────────────────")
    print(f"  n_runs: {n}")
    for label in ("goals_per_game", "events_per_game", "spearman_r"):
        mean = aggregate[f"{label}_mean"]
        std = aggregate[f"{label}_std"]
        lo = aggregate[f"{label}_ci_lower"]
        hi = aggregate[f"{label}_ci_upper"]
        print(f"  {label:<16}  mean={mean:.4f}  std={std:.4f}  "
              f"95% CI=[{lo:.4f}, {hi:.4f}]")
    print("─" * 68)


# ── Plots ─────────────────────────────────────────────────────────────────────

def plot_league_table_stability(
    runs: Dict[int, pd.DataFrame],
    out_dir: Path,
) -> None:
    """Per-team mean-cumulative-points trajectory with ±1 std shaded band.

    Legend order = final-mean-points descending. Reuses
    ``compute_league_table_multi`` from analyze_season_results.py by tagging
    each run as a distinct ``simulation_id``.
    """
    tagged = []
    for rid, df in runs.items():
        d = df.copy()
        d["simulation_id"] = rid
        tagged.append(d)
    df_all = pd.concat(tagged, ignore_index=True)

    sim_stats = compute_league_table_multi(df_all, "simulated")

    # Sort teams by final mean points descending.
    teams_ranked = sorted(
        sim_stats.items(),
        key=lambda kv: float(kv[1]["mean"][-1]),
        reverse=True,
    )

    cmap = plt.get_cmap("tab20")
    fig, ax = plt.subplots(figsize=(14, 8))
    for i, (team, ts) in enumerate(teams_ranked):
        colour = cmap(i % cmap.N)
        x = np.arange(1, len(ts["mean"]) + 1)
        ax.plot(x, ts["mean"], color=colour, marker="o", markersize=3,
                alpha=0.9, label=team)
        ax.fill_between(x, ts["mean"] - ts["std"], ts["mean"] + ts["std"],
                        color=colour, alpha=0.15)
        ax.text(len(ts["mean"]) + 0.5, ts["mean"][-1], team,
                fontsize=8, va="center", color=colour)

    ax.set_xlabel("Match Week")
    ax.set_ylabel("Cumulative Points")
    ax.set_title(
        f"League Table Stability — mean ± 1 std across {len(runs)} runs "
        f"(teams sorted by final mean points)"
    )
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=7, ncol=2)
    plt.tight_layout()
    out_path = out_dir / "league_table_stability.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def plot_spearman_distribution(
    per_run: pd.DataFrame,
    aggregate: dict,
    out_dir: Path,
) -> None:
    """Histogram + per-run scatter of Spearman r with CI band."""
    r = per_run["spearman_r"].to_numpy()
    mean = aggregate["spearman_r_mean"]
    lo = aggregate["spearman_r_ci_lower"]
    hi = aggregate["spearman_r_ci_upper"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: histogram
    ax = axes[0]
    nbins = max(5, min(20, int(np.sqrt(len(r)))))
    ax.hist(r, bins=nbins, alpha=0.75, color="steelblue", edgecolor="black")
    ax.axvline(mean, color="red",   linestyle="-",  linewidth=1.5, label=f"mean={mean:.3f}")
    ax.axvline(lo,   color="red",   linestyle="--", linewidth=1.0, label=f"95% CI [{lo:.3f}, {hi:.3f}]")
    ax.axvline(hi,   color="red",   linestyle="--", linewidth=1.0)
    ax.set_xlabel("Spearman r (simulated vs actual standings)")
    ax.set_ylabel("Number of runs")
    ax.set_title("Distribution of Spearman r across runs")
    ax.legend(loc="best", fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    # Right: per-run scatter
    ax = axes[1]
    ax.scatter(per_run["run_id"], r, s=40, color="steelblue",
               edgecolor="black", zorder=3)
    ax.axhline(mean, color="red", linestyle="--", linewidth=1.2, zorder=2,
               label=f"mean={mean:.3f}")
    ax.fill_between([per_run["run_id"].min(), per_run["run_id"].max()],
                    lo, hi, color="red", alpha=0.15, zorder=1,
                    label=f"95% CI [{lo:.3f}, {hi:.3f}]")
    ax.set_xlabel("Run ID")
    ax.set_ylabel("Spearman r")
    ax.set_title("Spearman r per run")
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = out_dir / "spearman_distribution.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def plot_scoring_stability(
    per_run: pd.DataFrame,
    aggregate: dict,
    out_dir: Path,
) -> None:
    """Histograms of per-run mean goals and mean events, each with CI band."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, label, col in [
        (axes[0], "goals_per_game",  "mean_goals_per_game"),
        (axes[1], "events_per_game", "mean_events_per_game"),
    ]:
        vals = per_run[col].to_numpy()
        mean = aggregate[f"{label}_mean"]
        std = aggregate[f"{label}_std"]
        lo = aggregate[f"{label}_ci_lower"]
        hi = aggregate[f"{label}_ci_upper"]

        nbins = max(5, min(20, int(np.sqrt(len(vals)))))
        ax.hist(vals, bins=nbins, alpha=0.75, color="darkorange",
                edgecolor="black")
        ax.axvline(mean, color="red", linestyle="-",  linewidth=1.5,
                   label=f"mean={mean:.3f}")
        ax.axvline(lo,   color="red", linestyle="--", linewidth=1.0)
        ax.axvline(hi,   color="red", linestyle="--", linewidth=1.0,
                   label=f"95% CI [{lo:.3f}, {hi:.3f}]")
        ax.set_xlabel(f"Mean {label.replace('_', ' ')} per run")
        ax.set_ylabel("Number of runs")
        ax.set_title(f"Per-run mean {label.replace('_', ' ')}")
        ax.text(0.03, 0.97,
                f"μ = {mean:.3f}\nσ = {std:.3f}\n"
                f"95% CI [{lo:.3f}, {hi:.3f}]",
                transform=ax.transAxes, fontsize=9, va="top",
                bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                          edgecolor="grey", alpha=0.85))
        ax.legend(loc="upper right", fontsize=9)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out_path = out_dir / "scoring_stability.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


# ── CSV outputs ───────────────────────────────────────────────────────────────

def save_per_run_csv(per_run: pd.DataFrame, out_dir: Path) -> Path:
    p = out_dir / "per_run_stats.csv"
    per_run.to_csv(p, index=False)
    print(f"Saved: {p}")
    return p


def save_aggregate_csv(aggregate: dict, out_dir: Path) -> Path:
    p = out_dir / "aggregate_stats.csv"
    pd.DataFrame([aggregate]).to_csv(p, index=False)
    print(f"Saved: {p}")
    return p


# ── Entry point ───────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results_dir", type=Path, required=True,
                   help="Directory containing run CSVs.")
    p.add_argument("--name_format", type=str, required=True,
                   help="Filename prefix (e.g. 'epl_2024_2025_run'). Globs "
                        "for '{name_format}*.csv' in --results_dir.")
    p.add_argument("--out_dir", type=Path, default=None,
                   help="Output directory for figures and CSVs. "
                        "Defaults to <results_dir>/stability_analysis.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir: Path = args.out_dir or (args.results_dir / "stability_analysis")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading runs from {args.results_dir} matching "
          f"'{args.name_format}*.csv'...")
    runs = load_runs(args.results_dir, args.name_format)
    check_actuals_consistent(runs)

    per_run = compute_per_run_stats(runs)
    aggregate = compute_aggregate_stats(per_run)
    print_aggregate_stats(aggregate)

    save_per_run_csv(per_run, out_dir)
    save_aggregate_csv(aggregate, out_dir)

    plot_league_table_stability(runs, out_dir)

    if len(runs) < 2:
        print("\nOnly 1 run supplied — skipping distribution plots "
              "(std and CI are undefined with n=1).")
    else:
        plot_spearman_distribution(per_run, aggregate, out_dir)
        plot_scoring_stability(per_run, aggregate, out_dir)

    print(f"\nAll outputs written to: {out_dir}")


if __name__ == "__main__":
    main()
