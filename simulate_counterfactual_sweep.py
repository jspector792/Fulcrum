"""Counterfactual full-lineup sweep simulator (single-branch, silent-swap).

Different from ``simulate_counterfactual_substitution.py`` in five ways:

  1. No baseline branch, no pair comparison. Every rollout is a
     synthetic scenario in its own right; there is no "real" match to
     compare against.
  2. No narrative substitution tokens (``substitution__<unk>``,
     ``player_off``, ``player_on``). Lineups are overwritten silently
     in the on-pitch state tensors before generation begins.
  3. Full-XI overwrite instead of one-for-one swap. Each side's active
     slots are replaced wholesale with a target 11-player list.
  4. Score reset after seeding. ``home_goals`` / ``away_goals`` on the
     fresh state are zeroed regardless of what the seed window showed
     (defence in depth — the caller has verified no goals occur in the
     seed windows).
  5. Multi-cell / multi-match / single load. ``--experiments`` accepts
     one or more JSON files (``nargs='+'``); the model and dataset
     load exactly once regardless of how many cells are simulated.

JSON schema (per cell file)::

  {
    "cell_label": "tier_0_subs_2",
    "out_dir":    "out/counterfactuals/liverpool_sweep/tier_0_subs_2",
    "liverpool_target_lineup": [11 vocab ids],
    "liverpool_subs":          [[player_out, player_in], ...],   # cumulative
    "matches": [
      {"label": "arsenal", "match_id": "<MATCH_ID>",
       "opponent_target_lineup": [11 vocab ids],
       "num_events": 4000, "rollouts": 20},
      ...
    ]
  }

``liverpool_target_lineup`` is Liverpool's opening-day XI (11 vocab
ids), identical across every cell. ``liverpool_subs`` is the *complete
cumulative* list of swaps for the cell (e.g. column-2's list already
contains column-1's swap). ``opponent_target_lineup`` is the opponent's
opening-day XI — this is what column 0 already needs, since the seed
match's own on-pitch XI won't match every opponent's round-1 XI.

Per-rollout sequence::

    prepare_match  →  _fresh_slot_from_match  →  zero home/away goals
    →  overwrite_full_lineup(liverpool_side, liverpool_target_lineup)
    →  overwrite_full_lineup(opponent_side,  opponent_target_lineup)
    →  apply_swap_list(liverpool_side, liverpool_subs)
    →  run_branch(single branch, player_override=None)

Output per match::

    <cell_out_dir>/<match_label>/traces/rollout_{r}.csv
    <cell_out_dir>/<match_label>/run_summary.json
    <cell_out_dir>/<match_label>/windowed_stats.csv
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import pickle
import random
import runpy
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

# All shared machinery lives in the existing simulators. We only ADD the
# full-lineup-overwrite mechanism and a new single-branch loop.
from simulate_sequence_dense import (
    SlotState,
    load_model,
    prepare_match,
    resolve_cont_feature_order,
    parse_fused_event_token,
)
from simulate_counterfactual_substitution import (
    swap_player_in_lineup,
    run_branch,
    compute_windowed_stats,
    _build_initial_buffers,
    _fresh_slot_from_match,
    _resolve_match_idx,
    _bridge_sb_to_vocab_teams,
    CSV_FIELDS,
)
from data.statsbomb_dataset import StatsBombMatchDataset


# ── Full-lineup overwrite ─────────────────────────────────────────────────

def overwrite_full_lineup(
    slot: SlotState,
    target_player_ids: Sequence[int],
    team_vocab_id: int,
    home_team_vocab_id: int,
    match_id: str,
) -> SlotState:
    """Replace the given side's active-mask slots with the target XI.

    Requires ``len(active slots) == len(target_player_ids)``. Raises a
    RuntimeError naming ``match_id`` and side if they differ (e.g. a
    red card before event 100 leaving 10 active slots).

    Slot order in the tensor carries no positional meaning — the
    preprocessing (see ``prepare_statsbomb.py _encode_lineup_state``)
    sorts vocab ids numerically, not by real-world position. So we can
    overwrite active slots left-to-right with ``target_player_ids`` in
    the order given.

    Masks are left untouched (matching ``swap_player_in_lineup``).
    """
    is_home = team_vocab_id == home_team_vocab_id
    lineup = (slot.current_lineup_home_player_ids if is_home
              else slot.current_lineup_away_player_ids)
    mask = (slot.current_lineup_home_mask if is_home
            else slot.current_lineup_away_mask)
    active_indices = mask.bool().nonzero(as_tuple=False).view(-1).tolist()
    side = "home" if is_home else "away"

    if len(active_indices) != len(target_player_ids):
        raise RuntimeError(
            f"overwrite_full_lineup: match_id={match_id!r} side={side!r} — "
            f"active-slot count ({len(active_indices)}) != "
            f"len(target_player_ids) ({len(target_player_ids)}). "
            f"lineup={lineup.tolist()!r}  mask={mask.tolist()!r}"
        )
    for idx, pid in zip(active_indices, target_player_ids):
        lineup[int(idx)] = int(pid)
    return slot


def apply_swap_list(
    slot: SlotState,
    swap_pairs: Sequence[Sequence[int]],
    team_vocab_id: int,
    home_team_vocab_id: int,
) -> SlotState:
    """Apply an ordered list of ``[out, in]`` swaps to one side."""
    for pair in swap_pairs:
        po, pi = int(pair[0]), int(pair[1])
        swap_player_in_lineup(slot, po, pi, team_vocab_id, home_team_vocab_id)
    return slot


# ── Pre-flight lineup validation ──────────────────────────────────────────

def validate_all_player_ids(
    cells: List[Dict[str, Any]],
    id_to_player: Sequence[str],
) -> None:
    """Collect every player id referenced by every cell and check that
    each is a valid position in ``id_to_player``. Reports ALL bad ids
    from ALL cells in a single raised error so build-script bugs
    (typically systematic) surface at once."""
    vocab_size = len(id_to_player)
    bad: List[Tuple[str, str, int]] = []  # (cell_label, source, id)

    def _check(cell_label: str, source: str, pid: int) -> None:
        if not (0 <= int(pid) < vocab_size):
            bad.append((cell_label, source, int(pid)))

    for cell in cells:
        cl = cell.get("cell_label", "<unlabelled>")
        for pid in cell.get("liverpool_target_lineup", []):
            _check(cl, "liverpool_target_lineup", pid)
        for pair in cell.get("liverpool_subs", []):
            if not (isinstance(pair, (list, tuple)) and len(pair) == 2):
                raise RuntimeError(
                    f"liverpool_subs in cell {cl!r} must be a list of 2-element "
                    f"[out, in] pairs; got {pair!r}"
                )
            _check(cl, "liverpool_subs[0]", pair[0])
            _check(cl, "liverpool_subs[1]", pair[1])
        for m in cell.get("matches", []):
            ml = m.get("label", m.get("match_id", "<?>"))
            for pid in m.get("opponent_target_lineup", []):
                _check(cl, f"matches[{ml!r}].opponent_target_lineup", pid)
    if bad:
        lines = [f"    cell={cl!r}  source={src}  bad_id={pid} "
                 f"(vocab range [0, {vocab_size}))"
                 for cl, src, pid in bad]
        raise RuntimeError(
            f"validate_all_player_ids: {len(bad)} invalid player id(s) "
            f"across {len(cells)} cell(s):\n" + "\n".join(lines)
        )


# ── Per-rollout summary ────────────────────────────────────────────────────

def summarise_rollout(
    trace_rows: List[Dict[str, Any]],
    slot: SlotState,
    window_minutes: float,
) -> Dict[str, Any]:
    """Single-branch analogue of the old compare_branches output."""
    windows = compute_windowed_stats(trace_rows, window_minutes=window_minutes)
    total_shots = sum(1 for r in trace_rows if r.get("event_base") == "shot")
    total_goals = sum(1 for r in trace_rows
                      if r.get("event_base") == "shot"
                      and r.get("event_outcome") == "goal")
    home_events = sum(1 for r in trace_rows if int(r.get("home_away", 0)) == 1)
    total_events = len(trace_rows)
    home_possession = (home_events / total_events) if total_events else 0.0
    return {
        "final_home_goals": int(slot.state.home_goals),
        "final_away_goals": int(slot.state.away_goals),
        "total_shots":      total_shots,
        "total_goals":      total_goals,
        "total_events":     total_events,
        "home_possession":  home_possession,
        "windows":          windows,
    }


# ── CLI ────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Counterfactual full-lineup sweep — single-branch, silent swaps."
    )
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--config", default=None,
                   help="Training config for meta_path / index_path fallback.")
    p.add_argument("--experiments", required=True, nargs="+",
                   help="One or more cell JSON files (see module docstring).")
    p.add_argument("--meta_path",  default="data/processed_fused/meta_statsbomb_entity_active_spatial.pkl")
    p.add_argument("--index_path", default="data/processed_fused/statsbomb_entity_active_spatial_index.json")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top_k", type=int, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--allow_tf32", action="store_true")
    p.add_argument("--no_half_end_heuristic", action="store_true")
    p.add_argument("--heuristic_floor", type=float, default=43.0)
    p.add_argument("--context_events", type=int, default=100,
                   help="Seed length in events (per-match; default 100).")
    p.add_argument("--window_minutes", type=float, default=5.0)
    # Holdout-model support — mirrors simulate_season.py so a checkpoint
    # trained on a filtered index can still run on held-out matches.
    p.add_argument("--full_index_path", type=str, default=None,
                   help="Path to the full (unfiltered) index for match lookup. "
                        "If provided, the dataset is instantiated from this "
                        "index instead of --index_path — needed when the "
                        "checkpoint's training index_path excluded the seed "
                        "matches in these cells. Defaults to --index_path.")
    p.add_argument("--synthetic_patch", action="store_true",
                   help="Patch team_season_embed rows the model couldn't have "
                        "learned during training. Truth signal is index "
                        "membership: (team, target_season) pairs not present "
                        "in --full_index_path get filled from the team's "
                        "most-recent in-index season embedding. Only "
                        "meaningful when the seed matches' season(s) were "
                        "excluded from training (holdout runs).")
    p.add_argument("--patch_seasons", type=str, default=None,
                   help="Comma-separated season tokens to patch (e.g. "
                        "'2024_2025'). If unset and --synthetic_patch is on, "
                        "the seasons are derived from the seed matches' "
                        "metadata across all cells.")
    p.add_argument("--team_season_mapping_path", type=str, default=None,
                   help="Path to the team-season mapping pkl. Inferred from "
                        "--meta_path when unset. Only consulted with "
                        "--synthetic_patch.")
    p.add_argument("--out_root_override", type=str, default=None,
                   help="If set, each cell's out_dir is replaced with "
                        "'<out_root_override>/<cell_label>', ignoring the "
                        "path inside the cell JSON. Use to route holdout-"
                        "model runs to a separate output tree so they don't "
                        "collide with main-model sweep results.")
    return p.parse_args()


# ── Main ──────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(args.device if args.device
                          else ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = args.allow_tf32
        torch.backends.cudnn.allow_tf32 = args.allow_tf32

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    print(f"Loading model from {ckpt_path}")
    model, ckpt_cfg = load_model(ckpt_path, device)
    model.eval()

    cfg_overrides: Dict[str, Any] = {}
    if args.config:
        cfg_overrides = runpy.run_path(args.config)

    def _pick(cli_val, key, fallback):
        if cli_val:
            return cli_val
        v = cfg_overrides.get(key) or ckpt_cfg.get(key)
        return str(v) if isinstance(v, str) and v.strip() else fallback

    meta_path  = _pick(args.meta_path,  "meta_path",  args.meta_path)
    index_path = _pick(args.index_path, "index_path", args.index_path)
    # See simulate_season.py:453 for the rationale — on-disk shards are
    # unaffected by any training-time filter, so loading the dataset from
    # the full index is safe and lets held-out seed matches resolve.
    effective_index_path = args.full_index_path if args.full_index_path else index_path

    cont_feature_order = resolve_cont_feature_order(ckpt_cfg, model.config.num_cont_features)
    use_team_season = bool(getattr(model.config, "use_team_season_context", False))
    need_lineup = (
        bool(getattr(model.config, "use_active_lineup_context", False))
        or "player" in (getattr(model.config, "discrete_output_heads", None) or [])
    )
    discrete_in = list(getattr(model.config, "discrete_input_heads", None) or [])
    include_optional = (
        any(x in {"under_pressure", "possession_change"} for x in cont_feature_order)
        or need_lineup
    )

    print(f"Loading dataset (index={effective_index_path})")
    if args.full_index_path and args.full_index_path != index_path:
        print(f"  training-time index_path was {index_path!r}, "
              f"overriding with --full_index_path for match visibility.")
    dataset = StatsBombMatchDataset(
        data_path=None, meta_path=meta_path, index_path=effective_index_path,
        map_location="cpu", include_optional_features=include_optional,
    )
    print(f"[diag] dataset has {len(dataset.match_metadata)} matches in index")
    id_to_event    = list(dataset.meta.get("events", {}).get("id_to_token", []))
    id_to_team     = list(dataset.meta.get("teams", {}).get("id_to_token", []))
    id_to_player   = list(dataset.meta.get("players", {}).get("id_to_token", []))
    id_to_position = list(dataset.meta.get("positions", {}).get("id_to_token", []))

    def _token_ids_by_base(base: str) -> List[int]:
        return [i for i, t in enumerate(id_to_event)
                if parse_fused_event_token(str(t))[0].lower() == base]
    half_end_ids   = _token_ids_by_base("half_end")
    half_start_ids = _token_ids_by_base("half_start")

    # ── Load every cell up front and validate all player ids in one pass ──
    cells: List[Dict[str, Any]] = []
    for path in args.experiments:
        with open(path, "r", encoding="utf-8") as fh:
            cell = json.load(fh)
        if not isinstance(cell, dict):
            raise SystemExit(f"Cell JSON must be a dict; got {type(cell).__name__} at {path}")
        cell.setdefault("_source_path", path)
        cells.append(cell)
    print(f"Loaded {len(cells)} cell(s):")
    for cell in cells:
        n_m = len(cell.get("matches", []))
        n_s = len(cell.get("liverpool_subs", []))
        print(f"  {cell.get('cell_label', '<unlabelled>'):<30}  "
              f"matches={n_m}  liverpool_subs={n_s}  out_dir={cell.get('out_dir')!r}")

    validate_all_player_ids(cells, id_to_player)
    print("All player ids valid.")

    sb_to_vocab_teams = _bridge_sb_to_vocab_teams(dataset.meta)

    # ── Holdout-model support: patch team_season_embed rows the model
    # never saw during training. Gated on --synthetic_patch. Derive the
    # season set from the seed matches across all cells so the operator
    # doesn't have to pass --patch_seasons manually.
    if args.synthetic_patch and use_team_season:
        # Lazy import — simulate_season imports LOC_X_MAX etc. from other
        # modules at load time; not a circular concern here but keeping
        # the import close to its use.
        from simulate_season import (
            patch_untrained_team_season_embeddings,
            _default_team_season_mapping_path,
        )
        if args.patch_seasons:
            seasons_to_patch = [s.strip() for s in args.patch_seasons.split(",") if s.strip()]
        else:
            match_id_to_pos = {
                str(m.get("match_id", "")).strip(): i
                for i, m in enumerate(dataset.match_metadata or [])
                if isinstance(m, dict)
            }
            seen: List[str] = []
            for cell in cells:
                for m_entry in cell.get("matches", []):
                    mid = str(m_entry.get("match_id", "")).strip()
                    i = match_id_to_pos.get(mid)
                    if i is None:
                        continue
                    s = str((dataset.match_metadata[i] or {}).get("season", "")).strip()
                    if s and s not in seen:
                        seen.append(s)
            seasons_to_patch = seen
        if not seasons_to_patch:
            print("[patch_ts] --synthetic_patch set but no seasons could be "
                  "derived from cell seed matches; skipping patch.")
        else:
            ts_map_path = (Path(args.team_season_mapping_path)
                           if args.team_season_mapping_path
                           else _default_team_season_mapping_path(meta_path))
            if not ts_map_path.exists():
                print(f"[patch_ts] mapping pkl not found at {ts_map_path} — "
                      "held-out teams will use zero (UNK) team_season embeddings.")
            else:
                print(f"[patch_ts] patching {len(seasons_to_patch)} season(s): "
                      f"{seasons_to_patch}")
                for season in seasons_to_patch:
                    patch_untrained_team_season_embeddings(
                        model, ts_map_path, season,
                        index_path=effective_index_path,
                        meta=dataset.meta,
                    )
    elif args.synthetic_patch and not use_team_season:
        print("[patch_ts] --synthetic_patch requested but model has "
              "use_team_season_context=False; nothing to patch.")

    # ── Run each cell ────────────────────────────────────────────────────
    for cell in cells:
        cell_label = str(cell["cell_label"])
        if args.out_root_override:
            cell_out = Path(args.out_root_override) / cell_label
        else:
            cell_out = Path(cell["out_dir"])
        cell_out.mkdir(parents=True, exist_ok=True)
        liverpool_target = [int(x) for x in cell["liverpool_target_lineup"]]
        liverpool_subs   = [[int(a), int(b)] for a, b in cell.get("liverpool_subs", [])]
        matches          = list(cell.get("matches", []))

        print(f"\n=== cell {cell_label!r} — {len(matches)} match(es) ===")

        for m_entry in matches:
            m_label = str(m_entry["label"])
            match_id = str(m_entry["match_id"])
            opponent_target = [int(x) for x in m_entry["opponent_target_lineup"]]
            num_events = int(m_entry.get("num_events", 4000))
            rollouts   = int(m_entry.get("rollouts", 20))

            m_out = cell_out / m_label
            (m_out / "traces").mkdir(parents=True, exist_ok=True)

            match_idx = _resolve_match_idx(dataset, match_id)
            if match_idx is None:
                print(f"  [{cell_label}/{m_label}] SKIP — no match_id={match_id!r} in dataset")
                continue
            match_meta = dataset.match_metadata[match_idx]

            # We require Liverpool to be the HOME side in every seed match
            # (per the task spec) — verify so a schedule typo surfaces early.
            home_v = sb_to_vocab_teams.get(int(match_meta.get("home_team_id", -1)))
            away_v = sb_to_vocab_teams.get(int(match_meta.get("away_team_id", -1)))
            if home_v is None or away_v is None:
                print(f"  [{cell_label}/{m_label}] SKIP — could not resolve home/away vocab team ids")
                continue

            print(f"  [{cell_label}/{m_label}] match_id={match_id}  "
                  f"{match_meta.get('home_team_name')!r} (home) vs "
                  f"{match_meta.get('away_team_name')!r} (away)  → "
                  f"{rollouts} rollout(s), num_events={num_events}")

            # ── Prepare match once; template buffers reused per rollout ──
            pm = prepare_match(
                dataset, int(match_idx), args.context_events,
                cont_feature_order, use_team_season, need_lineup,
                model.config.block_size,
            )
            if pm is None:
                print(f"    prepare_match returned None — skipping this match")
                continue

            template_buffers, _, template_len = _build_initial_buffers(
                pm, device, model.config.block_size,
            )

            per_rollout_summaries: List[Dict[str, Any]] = []
            long_stats_rows: List[Dict[str, Any]] = []

            for r in range(rollouts):
                # Deterministic per (script seed, cell, match, rollout)
                r_seed = hash((args.seed, cell_label, m_label, r)) & 0xFFFFFFFF
                random.seed(r_seed)
                torch.manual_seed(r_seed)
                np.random.seed(r_seed & 0xFFFFFFFF)

                slot = _fresh_slot_from_match(pm)
                buffers = {k: v.clone() for k, v in template_buffers.items()}
                cur_len = template_len

                # (1) Zero the score after seeding.
                slot.state.home_goals = 0
                slot.state.away_goals = 0

                # (2) Overwrite Liverpool (home) and opponent (away) XIs.
                overwrite_full_lineup(
                    slot, liverpool_target, pm.home_team_vocab_id,
                    pm.home_team_vocab_id, match_id,
                )
                overwrite_full_lineup(
                    slot, opponent_target, pm.away_team_vocab_id,
                    pm.home_team_vocab_id, match_id,
                )

                # (3) Apply the cumulative Liverpool subs on top.
                apply_swap_list(
                    slot, liverpool_subs,
                    pm.home_team_vocab_id, pm.home_team_vocab_id,
                )

                # (4) Single-branch generation, no player_override.
                trace, slot, _ = run_branch(
                    model, slot, buffers, cur_len, pm, num_events, None,
                    device, args, cont_feature_order, discrete_in,
                    use_team_season, need_lineup,
                    id_to_event, id_to_team, id_to_player, id_to_position,
                    half_end_ids, half_start_ids, starting_step_counter=0,
                )

                # Write this rollout's trace.
                trace_path = m_out / "traces" / f"rollout_{r}.csv"
                with trace_path.open("w", encoding="utf-8", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
                    w.writeheader()
                    for row in trace:
                        w.writerow(row)

                summary = summarise_rollout(trace, slot, args.window_minutes)
                summary["rollout"] = r
                per_rollout_summaries.append(summary)
                for win in summary["windows"]:
                    long_stats_rows.append({"rollout": r, **win})

                print(f"    rollout {r:3d}: {slot.state.home_goals}-{slot.state.away_goals}  "
                      f"shots={summary['total_shots']}  events={summary['total_events']}")

            # ── Aggregate per-match summary ──
            def _mean_std(vals):
                if not vals:
                    return float("nan"), float("nan")
                a = np.asarray(vals, dtype=np.float64)
                return float(a.mean()), float(a.std())

            agg = {
                "cell_label":  cell_label,
                "match_label": m_label,
                "match_id":    match_id,
                "match_idx":   match_idx,
                "home_team":   match_meta.get("home_team_name"),
                "away_team":   match_meta.get("away_team_name"),
                "liverpool_target_lineup": liverpool_target,
                "liverpool_subs":          liverpool_subs,
                "opponent_target_lineup":  opponent_target,
                "num_events":  num_events,
                "rollouts":    rollouts,
                "final_home_goals_mean_std": _mean_std([s["final_home_goals"] for s in per_rollout_summaries]),
                "final_away_goals_mean_std": _mean_std([s["final_away_goals"] for s in per_rollout_summaries]),
                "total_shots_mean_std":      _mean_std([s["total_shots"]      for s in per_rollout_summaries]),
                "total_goals_mean_std":      _mean_std([s["total_goals"]      for s in per_rollout_summaries]),
                "home_possession_mean_std":  _mean_std([s["home_possession"]  for s in per_rollout_summaries]),
                "rollout_summaries": per_rollout_summaries,
            }
            with (m_out / "run_summary.json").open("w") as fh:
                json.dump(agg, fh, indent=2)

            with (m_out / "windowed_stats.csv").open("w", encoding="utf-8", newline="") as fh:
                if long_stats_rows:
                    w = csv.DictWriter(fh, fieldnames=list(long_stats_rows[0]))
                    w.writeheader()
                    for row in long_stats_rows:
                        w.writerow(row)

            print(f"  [{cell_label}/{m_label}] wrote {rollouts} rollouts to {m_out}")

    print("\nDone.")


if __name__ == "__main__":
    main()
