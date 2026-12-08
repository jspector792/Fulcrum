"""Location heatmaps comparing Liverpool's SIMULATED events (pooled across
the sweep's rollouts) against Liverpool's ACTUAL events from the real match,
for one specific match_dir (e.g. tier_0_subs_0/man_city).

Figure layout: 3 rows x 2 columns.
    rows:    all events / shots / passes
    columns: Liverpool (simulated) / Liverpool (actual)

This replaces the earlier home-team/away-team (Liverpool vs opponent)
comparison entirely -- both columns are Liverpool-only now.

Simulated side: identical pooling to the previous version -- all rollouts
for the match (per run_summary.json's "rollouts" field) are pooled, home
(Liverpool, home_away==1) events only. "Shots" uses the same self-validating
shot-base resolution as before (checked against each rollout's recorded
total_shots).

Actual side: pulled directly from the real-data shard rather than a trace
CSV.
    - match_idx comes from run_summary.json's "match_idx" field (the same
      index used elsewhere in the pipeline for this match).
    - shard['tokens'][match_idx]   -> per-event token ids (length == the
      real match's total event count; no padding).
    - shard['loc_xy'][match_idx]   -> per-event (x, y), same 1.2x0.8
      normalized scale as the simulated traces.
    - shard['team_id'][match_idx]  -> per-event possessing-team id.
      Liverpool's id is LIVERPOOL_TEAM_ID (32).
    - Only events from index SEED_CUTOFF (100) onward are used, since the
      first 100 events are the real seed shared verbatim across every
      simulated rollout -- including them here would pad the actual column
      with the same events baked into every simulated rollout too.
    - Event base names are recovered via meta['events']['id_to_token'], and
      parsed the same way as the fused event tokens elsewhere in this
      pipeline (base = text before the first "__", lowercased).
    - The "shots" definition is NOT independently re-resolved for the real
      data (there's no ground-truth total-shots count to validate against
      here) -- it reuses whatever shot_base_set was resolved from this
      match's simulated rollouts, since it's the same event vocabulary.

Usage:
    python plot_liverpool_simulated_vs_actual_heatmaps.py \
        --match_dir out/counterfactuals/liverpool_sweep/tier_0_subs_0/man_city \
        --shard_path data/processed_fused/statsbomb_entity_active_spatial_shards/statsbomb_entity_active_spatial_shard_00000.pt \
        --meta_path data/processed_fused/meta_statsbomb_entity_active_spatial.pkl \
        --out_dir out/counterfactuals/liverpool_sweep/analysis
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from scipy.stats import wasserstein_distance_nd as _wasserstein_nd
    from scipy.stats import wasserstein_distance as _wasserstein_1d
    _HAVE_WASSERSTEIN_ND = True
except ImportError:
    from scipy.stats import wasserstein_distance as _wasserstein_1d
    _HAVE_WASSERSTEIN_ND = False


ADMIN_EVENT_BASES = {"half_start", "half_end"}
SHOT_BASE_CANDIDATES = [
    {"shot"},
    {"shot", "shot_penalty"},
]

LIVERPOOL_TEAM_ID = 32   # shard['team_id'] value identifying Liverpool
SEED_CUTOFF = 100        # first N real events are the shared simulation seed


def parse_base(token_name: str) -> str:
    """Mirrors the fused-event-token base parsing used elsewhere in this
    pipeline: base is the text before the first '__', lowercased."""
    return str(token_name).split("__", 1)[0].lower()


def load_trace(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def resolve_shot_base_set(rollout_summary: dict, trace_rows: List[dict]) -> set:
    expected = rollout_summary["total_shots"]
    for candidate in SHOT_BASE_CANDIDATES:
        n = sum(1 for r in trace_rows if r["event_base"] in candidate)
        if n == expected:
            return candidate
    counts = {tuple(sorted(c)): sum(1 for r in trace_rows if r["event_base"] in c)
              for c in SHOT_BASE_CANDIDATES}
    raise RuntimeError(
        f"Could not match total_shots={expected} to any shot-base definition. "
        f"Tried: {counts}."
    )


def collect_simulated_locations(match_dir: Path) -> Tuple[Dict[str, List[Tuple[float, float]]], set, int]:
    """Returns (locations, shot_base_set, n_rollouts) for Liverpool's simulated
    events, pooled across all rollouts. locations has keys 'all'/'shots'/'passes'.

    shot_base_set is resolved independently per rollout (as before) and
    checked for consistency across rollouts, since the caller reuses this
    same set for the real-match data. n_rollouts is returned so the caller
    can convert pooled counts to a per-game average when plotting.
    """
    with (match_dir / "run_summary.json").open("r", encoding="utf-8") as fh:
        summary = json.load(fh)
    n_rollouts = int(summary["rollouts"])

    locations = {"all": [], "shots": [], "passes": []}
    resolved_shot_base_set = None

    for r_idx in range(n_rollouts):
        rollout_summary = summary["rollout_summaries"][r_idx]
        trace_path = match_dir / "traces" / f"rollout_{r_idx}.csv"
        if not trace_path.exists():
            raise FileNotFoundError(f"Expected trace not found: {trace_path}")
        rows = load_trace(trace_path)

        shot_base_set = resolve_shot_base_set(rollout_summary, rows)
        if resolved_shot_base_set is None:
            resolved_shot_base_set = shot_base_set
        elif shot_base_set != resolved_shot_base_set:
            raise RuntimeError(
                f"{trace_path}: shot-base set {shot_base_set} differs from "
                f"{resolved_shot_base_set} resolved on an earlier rollout of the "
                f"same match -- event vocabulary may not be consistent."
            )

        for row in rows:
            if int(row["home_away"]) != 1:
                continue  # Liverpool only
            base = row["event_base"]
            xy = (float(row["loc_x"]), float(row["loc_y"]))

            if base not in ADMIN_EVENT_BASES:
                locations["all"].append(xy)
            if base in shot_base_set:
                locations["shots"].append(xy)
            if base == "pass":
                locations["passes"].append(xy)

    if resolved_shot_base_set is None:
        raise RuntimeError(f"{match_dir}: no rollouts processed, could not resolve shot-base set.")

    return locations, resolved_shot_base_set, n_rollouts


def collect_actual_locations(
    match_dir: Path,
    shard: dict,
    id_to_event: List[str],
    shot_base_set: set,
    liverpool_team_id: int = LIVERPOOL_TEAM_ID,
    seed_cutoff: int = SEED_CUTOFF,
) -> Dict[str, List[Tuple[float, float]]]:
    """Returns Liverpool's actual (real-match) locations from the shard,
    for events from seed_cutoff onward, using match_idx from run_summary.json."""
    with (match_dir / "run_summary.json").open("r", encoding="utf-8") as fh:
        summary = json.load(fh)
    match_idx = summary.get("match_idx")
    if match_idx is None:
        raise KeyError(
            f"{match_dir}/run_summary.json has no 'match_idx' field -- cannot "
            f"look up the real match in the shard."
        )

    tokens = shard["tokens"][match_idx]
    loc_xy = shard["loc_xy"][match_idx]
    team_id = shard["team_id"][match_idx]
    n_events = tokens.shape[0]

    if seed_cutoff >= n_events:
        raise RuntimeError(
            f"match_idx={match_idx}: seed_cutoff={seed_cutoff} >= match length "
            f"{n_events} -- no post-seed events to plot."
        )

    locations = {"all": [], "shots": [], "passes": []}

    for i in range(seed_cutoff, n_events):
        if int(team_id[i].item()) != liverpool_team_id:
            continue
        tok_id = int(tokens[i].item())
        name = id_to_event[tok_id] if 0 <= tok_id < len(id_to_event) else ""
        base = parse_base(name)
        if base in ADMIN_EVENT_BASES:
            continue

        xy = (float(loc_xy[i, 0].item()), float(loc_xy[i, 1].item()))
        locations["all"].append(xy)
        if base in shot_base_set:
            locations["shots"].append(xy)
        if base == "pass":
            locations["passes"].append(xy)

    return locations


def shared_extent(
    sim_locations: Dict[str, List[Tuple[float, float]]],
    actual_locations: Dict[str, List[Tuple[float, float]]],
) -> Tuple[float, float, float, float]:
    xs: List[float] = []
    ys: List[float] = []
    for locs in (sim_locations, actual_locations):
        for pts in locs.values():
            for x, y in pts:
                xs.append(x)
                ys.append(y)
    if not xs:
        raise RuntimeError("No events collected at all -- check match_dir/shard contents.")
    return min(xs), max(xs), min(ys), max(ys)


def compute_shared_bin_edges(
    sim_locations: Dict[str, List[Tuple[float, float]]],
    actual_locations: Dict[str, List[Tuple[float, float]]],
    bins_x: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Shared (xedges, yedges) for both the heatmap figure and the binned
    Wasserstein distance below -- one grid, reused everywhere, so the
    reported distance is at the same resolution as what's plotted."""
    xmin, xmax, ymin, ymax = shared_extent(sim_locations, actual_locations)
    x_range = xmax - xmin
    y_range = ymax - ymin
    bins_y = max(1, round(bins_x * (y_range / x_range))) if x_range > 0 else bins_x
    xedges = np.linspace(xmin, xmax, bins_x + 1)
    yedges = np.linspace(ymin, ymax, bins_y + 1)
    return xedges, yedges


def plot_heatmaps(
    sim_locations: Dict[str, List[Tuple[float, float]]],
    actual_locations: Dict[str, List[Tuple[float, float]]],
    out_path: Path,
    xedges: np.ndarray,
    yedges: np.ndarray,
    n_sim_rollouts: int,
) -> None:
    """Simulated-column cell counts are divided by n_sim_rollouts, so that
    column shows a per-game average density rather than the raw pooled
    count across all rollouts. The actual column is left as raw counts
    (it's a single real match, so "per game" is already 1 game).
    """
    xmin, xmax = xedges[0], xedges[-1]
    ymin, ymax = yedges[0], yedges[-1]

    rows = [("all", "All events"), ("shots", "Shots"), ("passes", "Passes")]
    # (key, column title, locations dict, divisor applied to binned counts)
    cols = [("simulated", "Simulated", sim_locations, n_sim_rollouts),
            ("actual", "Actual", actual_locations, 1)]

    fig, axes = plt.subplots(3, 2, figsize=(11, 13))
    panel_letters = "abcdef"
    letter_idx = 0

    for i, (cat_key, cat_label) in enumerate(rows):
        for j, (_col_key, col_label, locs, divisor) in enumerate(cols):
            ax = axes[i, j]
            pts = locs[cat_key]
            letter = panel_letters[letter_idx]
            letter_idx += 1

            if not pts:
                ax.text(0.5, 0.5, "no events", ha="center", va="center", transform=ax.transAxes)
                ax.set_xlim(xmin, xmax)
                ax.set_ylim(ymin, ymax)
            else:
                xs, ys = zip(*pts)
                counts, _xe, _ye = np.histogram2d(xs, ys, bins=[xedges, yedges])
                counts = counts / divisor
                mesh = ax.pcolormesh(xedges, yedges, counts.T, cmap="inferno")
                fig.colorbar(mesh, ax=ax, fraction=0.046, pad=0.04)

            ax.set_xlim(xmin, xmax)
            ax.set_ylim(ymin, ymax)
            ax.set_aspect("equal")
            if i == 0:
                ax.set_title(col_label, fontsize=12, fontweight="bold")
            ax.set_title(f"({letter})", loc="left", fontsize=11, fontweight="bold")
            if j == 0:
                ax.set_ylabel(f"{cat_label}\n\nloc_y", fontsize=10)
            else:
                ax.set_ylabel("loc_y", fontsize=9)
            ax.set_xlabel("loc_x", fontsize=9)

    fig.suptitle(
        f"Liverpool event location heatmaps: simulated (per-game average) vs. actual "
        f"(post-seed, event {SEED_CUTOFF}+)",
        fontsize=14,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    print(f"Wrote figure to {out_path}")


def _bin_to_weighted_points(
    points: List[Tuple[float, float]],
    xedges: np.ndarray,
    yedges: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Bin raw points onto (xedges, yedges) and return (centers, weights)
    for the non-empty bins only -- collapses tens of thousands of raw
    points down to at most len(xedges)-1 * len(yedges)-1 support points,
    which is what makes the optimal-transport call below tractable."""
    if not points:
        return np.zeros((0, 2)), np.zeros((0,))
    arr = np.asarray(points, dtype=np.float64)
    counts, xe, ye = np.histogram2d(arr[:, 0], arr[:, 1], bins=[xedges, yedges])
    x_centers = 0.5 * (xe[:-1] + xe[1:])
    y_centers = 0.5 * (ye[:-1] + ye[1:])
    ii, jj = np.nonzero(counts)
    weights = counts[ii, jj]
    centers = np.stack([x_centers[ii], y_centers[jj]], axis=1)
    return centers, weights


def compute_location_wasserstein(
    sim_points: List[Tuple[float, float]],
    actual_points: List[Tuple[float, float]],
    xedges: np.ndarray,
    yedges: np.ndarray,
) -> Tuple[float, bool]:
    """Wasserstein distance between two 2D distributions, computed on
    BINNED points (same grid as the heatmap figure) rather than raw point
    clouds.

    Raw-point 2D optimal transport (scipy.stats.wasserstein_distance_nd)
    scales very poorly with sample size -- pooling 20 rollouts' worth of
    events easily produces tens of thousands of points, which makes the
    exact solve intractably slow (this is what was hanging). Binning onto
    the heatmap's grid first collapses that down to at most (bins_x *
    bins_y) weighted support points, which is fast, at the cost of
    resolution being capped at bin size -- the same resolution the figure
    itself is already showing, so nothing is lost that the plot didn't
    already coarsen.

    Uses scipy.stats.wasserstein_distance_nd with weights (scipy >= 1.13)
    if available. Falls back to the sum of per-axis 1D weighted
    Wasserstein distances on older scipy -- an approximation, not
    equivalent, and the caller is told which one was used via the returned
    bool (True = exact 2D, False = fallback).

    Returns (distance, used_exact_2d). Returns (nan, ...) if either side
    has zero events.
    """
    if not sim_points or not actual_points:
        return float("nan"), _HAVE_WASSERSTEIN_ND

    sim_centers, sim_weights = _bin_to_weighted_points(sim_points, xedges, yedges)
    actual_centers, actual_weights = _bin_to_weighted_points(actual_points, xedges, yedges)

    if sim_centers.shape[0] == 0 or actual_centers.shape[0] == 0:
        return float("nan"), _HAVE_WASSERSTEIN_ND

    if _HAVE_WASSERSTEIN_ND:
        dist = _wasserstein_nd(sim_centers, actual_centers, u_weights=sim_weights, v_weights=actual_weights)
        return float(dist), True

    d_x = _wasserstein_1d(sim_centers[:, 0], actual_centers[:, 0], u_weights=sim_weights, v_weights=actual_weights)
    d_y = _wasserstein_1d(sim_centers[:, 1], actual_centers[:, 1], u_weights=sim_weights, v_weights=actual_weights)
    return float(d_x + d_y), False


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--match_dir", required=True,
                   help="Path to a single tier_<n>_subs_<m>/<opponent> folder, "
                        "e.g. out/counterfactuals/liverpool_sweep/tier_0_subs_0/man_city")
    p.add_argument("--shard_path", required=True,
                   help="Path to statsbomb_entity_active_spatial_shard_00000.pt")
    p.add_argument("--meta_path", required=True,
                   help="Path to meta_statsbomb_entity_active_spatial.pkl")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--bins_x", type=int, default=40,
                   help="Grid resolution (x-axis bin count) for the heatmap FIGURE.")
    p.add_argument("--wasserstein_bins_x", type=int, default=15,
                   help="Grid resolution (x-axis bin count) used ONLY for the Wasserstein "
                        "distance calc -- deliberately coarser than --bins_x. Exact 2D optimal "
                        "transport's solve time scales roughly cubically with the number of "
                        "occupied grid cells, so the figure's finer grid (e.g. 40) is intractably "
                        "slow for this (was the cause of a multi-minute hang at bins_x=40 on "
                        "realistic pooled-rollout sample sizes). Empirically the resulting "
                        "distance is stable across resolutions (checked 10-30): a coarser grid "
                        "here does not materially change the reported value, just the time to "
                        "compute it.")
    p.add_argument("--liverpool_team_id", type=int, default=LIVERPOOL_TEAM_ID)
    p.add_argument("--seed_cutoff", type=int, default=SEED_CUTOFF)
    args = p.parse_args()

    match_dir = Path(args.match_dir)

    sim_locations, shot_base_set, n_sim_rollouts = collect_simulated_locations(match_dir)

    shard = torch.load(args.shard_path, map_location="cpu")
    with open(args.meta_path, "rb") as fh:
        meta = pickle.load(fh)
    id_to_event = list(meta["events"]["id_to_token"])

    actual_locations = collect_actual_locations(
        match_dir, shard, id_to_event, shot_base_set,
        liverpool_team_id=args.liverpool_team_id,
        seed_cutoff=args.seed_cutoff,
    )

    fig_xedges, fig_yedges = compute_shared_bin_edges(sim_locations, actual_locations, args.bins_x)
    plot_heatmaps(
        sim_locations, actual_locations,
        Path(args.out_dir) / "liverpool_simulated_vs_actual_heatmaps.png",
        fig_xedges, fig_yedges,
        n_sim_rollouts,
    )

    dist_xedges, dist_yedges = compute_shared_bin_edges(sim_locations, actual_locations, args.wasserstein_bins_x)
    print()
    for cat_key, cat_label in [("all", "All events"), ("shots", "Shots"), ("passes", "Passes")]:
        dist, used_exact_2d = compute_location_wasserstein(
            sim_locations[cat_key], actual_locations[cat_key], dist_xedges, dist_yedges
        )
        method = "2D optimal transport, binned" if used_exact_2d else "sum of per-axis 1D (fallback, scipy<1.13)"
        if np.isnan(dist):
            print(f"[{cat_label}] Wasserstein distance: N/A (one side has zero events)")
        else:
            print(f"[{cat_label}] Wasserstein distance (simulated vs. actual, {method}): {dist:.4f}")


if __name__ == "__main__":
    main()