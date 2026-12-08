"""Real-data reference artifacts for the hallucination / plausibility audit.

Builds four things from the processed StatsBomb shards (CPU only):

  1. roster.json — player vocab id → team vocab ids the player has ever acted
     for, over the whole corpus. This is an independent check that the acting
     player belongs to the acting team, unlike the trace's own lineup columns,
     which are sampler state.
  2. implied_follow_rules.json — "fused token A implies a following event of
     base B within K events". Mined from real sequences, so the rules match
     the deployed vocabulary rather than any hard-coded assumption.
  3. reference_traces/{paired,sample}/<match_id>.csv — real matches written in
     the same schema as the simulator's dense traces (source = "real"), so the
     audit can run identical checks on them. This gives each check's
     false-positive floor:
       paired — the real matches the simulated traces were seeded from
       sample  — a seeded random sample of the corpus
  4. event_vocab.json — fused-token inventory with corpus counts.

Usage:
    python scripts/export_reference_traces.py \
        --index_path data/processed_fused/statsbomb_entity_active_spatial_index.json \
        --meta_path  data/processed_fused/meta_statsbomb_entity_active_spatial.pkl \
        --seed_summaries 'out/counterfactuals/liverpool_sweep/*/*/run_summary.json' \
        --out_dir out/hallucination_audit/reference
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Set

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from data.statsbomb_dataset import StatsBombMatchDataset  # noqa: E402
from goal_experiments_simplified import parse_fused_event_token, prepare_match  # noqa: E402
from simulate_counterfactual_substitution import CSV_FIELDS  # noqa: E402
from simulate_sequence_dense import _lineup_ids_str, _lineup_names_str, _lookup, _strip_prefix  # noqa: E402

# Half boundaries are owned by the simulator's time heuristic, not the model,
# so rules with these antecedents would audit the heuristic, not the model.
HEURISTIC_BASES = {"half_start", "half_end"}


def _base(token: str) -> str:
    return parse_fused_event_token(str(token))[0].lower()


def build_roster(dataset: StatsBombMatchDataset, game_team_ids: Set[int]) -> Dict[int, List[int]]:
    roster: Dict[int, Set[int]] = defaultdict(set)
    n = len(dataset)
    for idx in range(n):
        teams = dataset.get_team_ids(idx).tolist()
        players = dataset.get_player_ids(idx).tolist()
        for t, p in zip(teams, players):
            if int(t) in game_team_ids or int(p) <= 0:
                continue
            roster[int(p)].add(int(t))
        if (idx + 1) % 2000 == 0 or idx + 1 == n:
            print(f"[roster] {idx + 1}/{n} matches")
    return {p: sorted(ts) for p, ts in roster.items()}


def mine_implied_follow_rules(
    dataset: StatsBombMatchDataset,
    match_indices: Sequence[int],
    id_to_event: Sequence[str],
    window: int,
    min_support: int,
    min_rate: float,
) -> Dict[str, object]:
    antecedent_counts: Counter = Counter()
    follow_counts: Dict[str, Counter] = defaultdict(Counter)
    for k, idx in enumerate(match_indices, 1):
        names = [_lookup(id_to_event, int(t)) for t in dataset.get_tokens(idx).tolist()]
        bases = [_base(nm) for nm in names]
        for i in range(len(names) - window):  # only fully observed windows
            antecedent_counts[names[i]] += 1
            for b in set(bases[i + 1: i + 1 + window]):
                follow_counts[names[i]][b] += 1
        if k % 1000 == 0 or k == len(match_indices):
            print(f"[rules] {k}/{len(match_indices)} matches")

    rules = []
    for token, count in sorted(antecedent_counts.items()):
        if count < min_support or _base(token) in HEURISTIC_BASES:
            continue
        for follow_base, hits in follow_counts[token].most_common():
            rate = hits / count
            if rate < min_rate:
                break
            rules.append({
                "antecedent": token,
                "consequent_base": follow_base,
                "window": window,
                "real_support": int(count),
                "real_rate": round(rate, 5),
            })
    print(f"[rules] mined {len(rules)} rules (window={window}, support>={min_support}, rate>={min_rate})")
    for r in rules:
        print(f"    {r['antecedent']:<36} → {r['consequent_base']:<22} "
              f"{100 * r['real_rate']:.2f}% of {r['real_support']}")
    return {
        "window": window,
        "min_support": min_support,
        "min_rate": min_rate,
        "n_matches": len(match_indices),
        "rules": rules,
    }


def write_reference_trace(
    dataset: StatsBombMatchDataset,
    match_idx: int,
    out_csv: Path,
    id_to_event: Sequence[str],
    id_to_team: Sequence[str],
    id_to_player: Sequence[str],
    id_to_position: Sequence[str],
) -> bool:
    pm = prepare_match(dataset, match_idx, 10 ** 9, [], False, True, 0)
    if pm is None:
        return False
    half_end_count = 0
    half_starts = 0
    # Each period's clock restarts at its nominal offset (45, 90, 105), so a
    # drop in abs_time also marks a new period when half tokens are missing.
    time_resets = 0
    rows = []
    for i in range(pm.seed_len):
        tok = int(pm.seed_tokens[i])
        name = _lookup(id_to_event, tok) or "<UNK>"
        base_raw, out_raw = parse_fused_event_token(name)
        base = base_raw.lower()
        if base == "half_start":
            half_starts += 1
        if base == "half_end":
            half_end_count += 1
        if i > 0 and float(pm.seed_abs_time[i]) < float(pm.seed_abs_time[i - 1]) - 0.5:
            time_resets += 1
        team, player, pos = int(pm.seed_team_ids[i]), int(pm.seed_player_ids[i]), int(pm.seed_position_ids[i])
        lh, lhm = pm.seed_lineup_home_player_ids[i], pm.seed_lineup_home_mask[i]
        la, lam = pm.seed_lineup_away_player_ids[i], pm.seed_lineup_away_mask[i]
        rows.append({
            "step": i, "source": "real",
            "abs_time": round(float(pm.seed_abs_time[i]), 4),
            "delta_t": round(float(pm.seed_delta_t[i]), 4),
            "current_half": max(half_starts, 1 + time_resets),
            "half_end_count": half_end_count,
            "event_id": tok, "event_name": name,
            "event_base": base, "event_outcome": (out_raw or "").lower(),
            "team_id": team, "team_name": _strip_prefix(_lookup(id_to_team, team)),
            "home_away": int(pm.seed_home_away_ids[i]),
            "player_id": player, "player_name": _strip_prefix(_lookup(id_to_player, player)),
            "position_id": pos, "position_name": _strip_prefix(_lookup(id_to_position, pos)),
            "loc_x": round(float(pm.seed_loc_xy[i, 0]), 4),
            "loc_y": round(float(pm.seed_loc_xy[i, 1]), 4),
            "under_pressure": float(pm.seed_under_pressure[i]),
            "possession_change": float(pm.seed_possession_change[i]),
            "home_goals": int(pm.seed_home_goals[i]),
            "away_goals": int(pm.seed_away_goals[i]),
            "lead_trail": float(pm.seed_lead_trail[i]),
            "lineup_home_player_ids": _lineup_ids_str(lh, lhm),
            "lineup_away_player_ids": _lineup_ids_str(la, lam),
            "lineup_home_player_names": _lineup_names_str(lh, lhm, id_to_player),
            "lineup_away_player_names": _lineup_names_str(la, lam, id_to_player),
        })
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)
    meta = dataset.match_metadata[match_idx]
    with out_csv.with_suffix(".summary.json").open("w", encoding="utf-8") as fh:
        json.dump({
            "match_idx": int(match_idx),
            "match_id": str(pm.match_id),
            "league": meta.get("league"),
            "season": meta.get("season"),
            "home_team": pm.home_team_name,
            "away_team": pm.away_team_name,
            "num_events": int(pm.seed_len),
        }, fh, indent=2)
    return True


def seed_match_indices(patterns: Iterable[str]) -> List[int]:
    found: Set[int] = set()
    for pattern in patterns:
        for path in glob.glob(pattern):
            with open(path, encoding="utf-8") as fh:
                summary = json.load(fh)
            if summary.get("match_idx") is not None:
                found.add(int(summary["match_idx"]))
    return sorted(found)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--index_path", default="data/processed_fused/statsbomb_entity_active_spatial_index.json")
    p.add_argument("--meta_path", default="data/processed_fused/meta_statsbomb_entity_active_spatial.pkl")
    p.add_argument("--out_dir", type=Path, default=Path("out/hallucination_audit/reference"))
    p.add_argument("--seed_summaries", nargs="*", default=[],
                   help="Globs of run_summary.json / comparison_summary.json / *.summary.json "
                        "whose match_idx values define the 'paired' reference set.")
    p.add_argument("--sample_matches", type=int, default=500)
    p.add_argument("--rule_matches", type=int, default=3000,
                   help="Matches used to mine implied-follow rules (0 = all).")
    p.add_argument("--rule_window", type=int, default=2)
    p.add_argument("--rule_min_support", type=int, default=500)
    p.add_argument("--rule_min_rate", type=float, default=0.97)
    p.add_argument("--seed", type=int, default=1337)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dataset = StatsBombMatchDataset(
        meta_path=Path(args.meta_path), index_path=Path(args.index_path),
        map_location="cpu", include_optional_features=True,
    )
    id_to_event = list(dataset.meta.get("events", {}).get("id_to_token", []))
    id_to_team = list(dataset.meta.get("teams", {}).get("id_to_token", []))
    id_to_player = list(dataset.meta.get("players", {}).get("id_to_token", []))
    id_to_position = list(dataset.meta.get("positions", {}).get("id_to_token", []))
    n = len(dataset)
    print(f"[data] {n} matches, {len(id_to_event)} event tokens, "
          f"{len(id_to_team)} teams, {len(id_to_player)} players")

    # Team vocab ids for non-team ("game") events and <UNK>.
    game_team_ids = {i for i, t in enumerate(id_to_team) if str(t).strip().lower() in {"game", "<unk>"}} | {0}

    roster = build_roster(dataset, game_team_ids)
    with (args.out_dir / "roster.json").open("w", encoding="utf-8") as fh:
        json.dump({"game_team_ids": sorted(game_team_ids),
                   "player_teams": {str(p): ts for p, ts in roster.items()}}, fh)
    print(f"[roster] {len(roster)} players → {args.out_dir / 'roster.json'}")

    rng = random.Random(args.seed)
    all_idx = list(range(n))
    rule_idx = sorted(rng.sample(all_idx, args.rule_matches)) if 0 < args.rule_matches < n else all_idx
    rules = mine_implied_follow_rules(
        dataset, rule_idx, id_to_event, args.rule_window, args.rule_min_support, args.rule_min_rate,
    )
    with (args.out_dir / "implied_follow_rules.json").open("w", encoding="utf-8") as fh:
        json.dump(rules, fh, indent=2)

    token_counts: Counter = Counter()
    for idx in rule_idx:
        token_counts.update(dataset.get_tokens(idx).tolist())
    with (args.out_dir / "event_vocab.json").open("w", encoding="utf-8") as fh:
        json.dump([{"id": i, "token": t, "count_in_rule_sample": int(token_counts.get(i, 0))}
                   for i, t in enumerate(id_to_event)], fh, indent=2)

    paired = seed_match_indices(args.seed_summaries)
    sample = sorted(rng.sample(all_idx, min(args.sample_matches, n)))
    print(f"[reference] paired={len(paired)} matches, sample={len(sample)} matches")
    for label, indices in (("paired", paired), ("sample", sample)):
        written = 0
        for idx in indices:
            match_id = str(dataset.match_metadata[idx].get("match_id", idx))
            out_csv = args.out_dir / "reference_traces" / label / f"{match_id}.csv"
            written += write_reference_trace(
                dataset, idx, out_csv, id_to_event, id_to_team, id_to_player, id_to_position,
            )
        print(f"[reference] wrote {written} {label} traces → {args.out_dir / 'reference_traces' / label}")


if __name__ == "__main__":
    main()
