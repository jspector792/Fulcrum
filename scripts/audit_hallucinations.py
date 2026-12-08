"""Hallucination / plausibility audit of dense simulation traces.

Scans event-by-event trace CSVs (simulate_sequence_dense.py,
simulate_counterfactual_substitution.py, simulate_counterfactual_sweep.py, or
real-data reference traces from scripts/export_reference_traces.py) for
rule-violating or implausible transitions, and reports each check per
stratification group:

    violation count, opportunities, rate per opportunity, rate per 1,000
    audited events, mean violations per game, fraction of games affected,
    clean-game rate, total events and games audited.

Rows with source "generated" (model output) or "real" (reference data) are
audited. Rows with source "seed", "injected" (counterfactual interventions)
and "heuristic" (half-boundary injections) are not audited, but still update
the tracked match state (lineups, departures, cards, score, clock).

Checks are grouped by how they relate to the sampler:
    run          can be violated by the simulator → hallucination metric
    construction enforced by the sampler's code; skipped as a metric but still
                 computed as an invariant (a non-zero count means enforcement
                 has drifted)
    convention   a pipeline convention that violates the check on every
                 occurrence, in real data and simulation alike
    supplementary  not in the task spec; diagnostics explaining the results

Usage:
    python scripts/audit_hallucinations.py \
        --group 'unperturbed=out/counterfactuals/liverpool_sweep/tier_*_subs_0/*/traces/*.csv' \
        --group 'heavily_substituted=out/counterfactuals/liverpool_sweep/tier_*_subs_[2-6]/*/traces/*.csv' \
        --stress_test heavily_substituted \
        --group 'real_paired=out/hallucination_audit/reference/reference_traces/paired/*.csv' \
        --reference_dir out/hallucination_audit/reference \
        --out_dir out/hallucination_audit
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

csv.field_size_limit(sys.maxsize)

AUDITED_SOURCES = {"generated", "real"}
# Events that are not "acting on the pitch": administrative, card and
# boundary events can legitimately involve players who are not on the pitch
# (e.g. a substitute booked on the bench).
NON_ACTING_BASES = {
    "half_start", "half_end", "substitution", "player_off", "player_on",
    "tactical_shift", "bad_behaviour", "injury_stoppage", "referee_ball_drop",
    "starting_xi",
}
BOUNDARY_BASES = {"half_start", "half_end"}
SHOT_BASES = {"shot", "shot_penalty"}
X_MAX, Y_MAX = 1.2, 0.8
# The location clamp runs under bf16 autocast, where 1.2 rounds to 1.203125
# (bf16 spacing near 1.2 is 2**-7), so clamped values land just past the line.
LOC_EPS = 0.008
SPEC_ORDER = [
    "A_sub_off_then_acts", "B1_acts_before_sub_on", "B2_repeat_substitution",
    "C_red_card_then_acts", "D_second_yellow_no_red", "E1_lineup_over_11",
    "E2_lineup_change_without_cause", "F1_actor_not_in_own_lineup",
    "F2_actor_not_on_team_roster", "G_clock_decrease", "H_half_nonmonotonic",
    "I_time_out_of_bounds", "J_implied_follow_missing", "K1_goal_without_score_increment",
    "K2_score_change_without_goal", "K3_own_goal_not_scored", "L_location_out_of_bounds",
    "M_shot_in_own_third",
]
SUPPLEMENTARY_ORDER = ["S1_sub_actor_not_on_pitch", "S2_excess_substitutions", "S3_lineup_event_inert"]

CHECKS: Dict[str, Dict[str, str]] = {
    "A_sub_off_then_acts": {
        "kind": "run", "spec": "1",
        "title": "Player acts after being substituted off",
        "opportunity": "acting events",
        "note": "A departure is recorded at a non-injected `substitution` row (StatsBomb: the event's "
                "player is the one leaving) or an injected `player_off`. On simulated traces the "
                "check rarely fires because the sampler draws a generated substitution's actor from "
                "the bench (`choose_players`, goal_experiments_simplified.py:891) and never removes "
                "anyone; S1/S3 measure that directly.",
    },
    "B1_acts_before_sub_on": {
        "kind": "construction", "spec": "2",
        "title": "Player acts before their own substitution-on event",
        "opportunity": "injected player_on events",
        "note": "Only counterfactual injections carry an explicit sub-on player. That player is "
                "absent from the sampler's lineup until `swap_player_in_lineup` "
                "(simulate_counterfactual_substitution.py:207), and acting players are sampled "
                "only from that lineup (`choose_players` :876 + `sample_masked` :546). Generated "
                "substitutions do not encode the incoming player at all.",
    },
    "B2_repeat_substitution": {
        "kind": "run", "spec": "2",
        "title": "Player is the subject of more than one substitution",
        "opportunity": "substitution events",
        "note": "Same player on 2+ substitution events in one game, whether read as subbed "
                "off twice (StatsBomb semantics) or on twice (sampler semantics).",
    },
    "C_red_card_then_acts": {
        "kind": "run", "spec": "3",
        "title": "Red-carded player acts after dismissal",
        "opportunity": "acting events",
        "note": "Generated red cards never update the lineup, so the dismissed player remains "
                "sampleable. Cards are visible only on tokens whose name carries the card "
                "(e.g. `bad_behaviour__red_card`); fouls tokenize as `foul_committed__<unk>`.",
    },
    "D_second_yellow_no_red": {
        "kind": "run", "spec": "4",
        "title": "Second yellow card without a resulting red card",
        "opportunity": "yellow-card events",
        "note": "In the training data a second yellow is tokenized as a red card, so a repeat "
                "yellow is a violation unless a red for the same player follows within the "
                "look-ahead window. Windows cut off by the end of the trace are excluded.",
    },
    "E1_lineup_over_11": {
        "kind": "construction", "spec": "5",
        "title": "Active lineup size exceeds 11",
        "opportunity": "audited events",
        "note": "Lineup state is a fixed 11-slot tensor (`prepare_match`, "
                "goal_experiments_simplified.py:761), and swaps replace slots in place "
                "(simulate_counterfactual_substitution.py:238).",
    },
    "E2_lineup_change_without_cause": {
        "kind": "construction", "spec": "5",
        "title": "Lineup changes other than via a substitution or red card",
        "opportunity": "audited events",
        "note": "The generation loops never mutate lineup state. It changes only at injected "
                "substitutions or the sweep's silent pre-generation overwrite, neither of which is "
                "audited. Real data counts foul/bad-behaviour rows as a possible cause, since foul "
                "cards are not tokenized. The converse failure (generated subs/red cards that "
                "change nothing) is S3.",
    },
    "F1_actor_not_in_own_lineup": {
        "kind": "run", "spec": "6",
        "title": "Acting player not in the acting team's active lineup",
        "opportunity": "acting events",
        "note": "Checked against the trace's own lineup columns (pre-event state). Possible via "
                "sampler fallbacks: an empty lineup falls back to the team's whole match pool, an "
                "unresolved team to both pools (goal_experiments_simplified.py:884-892), and "
                "`sample_masked` falls back to the previous player. Also flags acting teams "
                "outside the match.",
    },
    "F2_actor_not_on_team_roster": {
        "kind": "run", "spec": "6",
        "title": "Acting player has never played for the acting team",
        "opportunity": "acting events",
        "note": "Independent of sampler state: player → teams roster over the full corpus, plus "
                "the intervention players declared in the run's summary JSON. This catches "
                "lineup-state corruption that F1 cannot (e.g. the pre-fix StatsBomb-id/vocab-id "
                "lineup bug).",
    },
    "G_clock_decrease": {
        "kind": "construction", "spec": "7",
        "title": "Match clock decreases within a half",
        "opportunity": "audited events",
        "note": "`update_state` clamps Δt ≥ 0 (goal_experiments_simplified.py:598). The only "
                "decrease is the intentional reset to 45.0 at the second injected `half_end` "
                "(:613-617), which is excluded.",
    },
    "H_half_nonmonotonic": {
        "kind": "construction", "spec": "8",
        "title": "Half index is non-monotonic",
        "opportunity": "audited events",
        "note": "`current_half` is only ever set to 2 (goal_experiments_simplified.py:616), and "
                "the model cannot sample half tokens (`apply_structural_masks`). Known failure "
                "mode at the seed boundary: `prepare_match` rounds the seed's half_end count down "
                "to even (:800-801). Real data has at most one half_end per half, so a seed ending "
                "after half-time restarts generation in half 1, and the heuristic later rewinds the "
                "clock to 45.0 and plays an extra half.",
    },
    "I_time_out_of_bounds": {
        "kind": "run", "spec": "9",
        "title": "Event time outside a reasonable match-length bound",
        "opportunity": "audited events",
        "note": "The half-end heuristic's hard cap is checked only before each model step, so one "
                "large Δt can overshoot it. Without the heuristic there is no cap at all.",
    },
    "J_implied_follow_missing": {
        "kind": "run", "spec": "10",
        "title": "Token that implies a following event is not followed by it",
        "opportunity": "antecedent tokens with a fully observed window",
        "note": "Rules are mined from real sequences (`implied_follow_rules.json`): token A is "
                "followed by base B within K events in ≥ min_rate of real occurrences. The "
                "vocabulary has no 'pass leading to shot' tokens, so the rules are data-driven "
                "rather than hand-written. Per-rule results are in implied_follow_rule_stats.csv.",
    },
    "K1_goal_without_score_increment": {
        "kind": "run", "spec": "11",
        "title": "Goal event without a matching score increment",
        "opportunity": "goal events (shot/shot_penalty → goal)",
        "note": "`update_state` increments the score only when the acting side resolves to "
                "home/away (goal_experiments_simplified.py:605-611).",
    },
    "K2_score_change_without_goal": {
        "kind": "run", "spec": "11",
        "title": "Score changes without a goal event",
        "opportunity": "audited events",
        "note": "If a trace starts with no seed rows (the sweep), the score before its first row "
                "is taken as 0-0, matching the sweep's score reset.",
    },
    "K3_own_goal_not_scored": {
        "kind": "convention", "spec": "11",
        "title": "Own goal not reflected in the score",
        "opportunity": "own-goal events",
        "note": "Pipeline convention, not a model error. Own goals are a single `own_goal` "
                "token. prepare_statsbomb.py adds only Shot→Goal to the score feature, and "
                "`GOAL_BASES` (goal_experiments_simplified.py:68) names `own_goal_against/for`, "
                "which no longer exist as tokens. Simulated scores (including simulate_season.py) "
                "therefore never count own goals, while the `*_score_actual` values from "
                "matches.json do.",
    },
    "L_location_out_of_bounds": {
        "kind": "construction", "spec": "12",
        "title": "Event location outside pitch bounds",
        "opportunity": "audited events",
        "note": "`get_aux_predictions` clamps predicted locations to [0,1.2]×[0,0.8] "
                "(goal_experiments_simplified.py:523-524). Kickoffs are set to midfield, and "
                "injected/heuristic rows reuse the previous location. Tolerance 0.008 because the "
                "clamp runs under bf16 autocast, where 1.2 rounds to 1.203125.",
    },
    "M_shot_in_own_third": {
        "kind": "run", "spec": "13",
        "title": "Shot from the acting team's own defensive third",
        "opportunity": "shot events",
        "note": "Coordinates are in the home team's frame (home attacks +x), so the own third is "
                "x < 0.4 for the home side and x > 0.8 for the away side.",
    },
    "S1_sub_actor_not_on_pitch": {
        "kind": "supplementary", "spec": "-",
        "title": "Substitution event's player is not on the pitch",
        "opportunity": "substitution events",
        "note": "StatsBomb's substitution player is the one leaving, so they must be on the pitch "
                "before the event. The sampler draws this player from the bench "
                "(`choose_players`, goal_experiments_simplified.py:891).",
    },
    "S2_excess_substitutions": {
        "kind": "supplementary", "spec": "-",
        "title": "Team exceeds the substitution limit",
        "opportunity": "substitution events",
        "note": "Counts substitution events per team (including seed and injected rows). The "
                "substitution flagged is the one that exceeds `--max_subs_per_team`.",
    },
    "S3_lineup_event_inert": {
        "kind": "supplementary", "spec": "-",
        "title": "Substitution or red card leaves the lineup unchanged",
        "opportunity": "substitution + red-card events",
        "note": "On simulated traces this is structural: no generation loop updates lineup state "
                "after a generated substitution or red card.",
    },
}
# Checks that count against the clean-game rate (spec checks; K3 is a
# convention, S* are diagnostics).
CLEAN_GAME_CHECKS = [c for c in SPEC_ORDER if CHECKS[c]["kind"] in {"run", "construction"}]


# ── Trace loading ─────────────────────────────────────────────────────────

def _int(value: Any, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _float(value: Any, default: float = float("nan")) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _lineup(value: str) -> FrozenSet[int]:
    if not value:
        return frozenset()
    return frozenset(int(x) for x in value.split(",") if x.strip().lstrip("-").isdigit())


def load_trace(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8", newline="") as fh:
        for raw in csv.DictReader(fh):
            name = raw.get("event_name") or ""
            base = (raw.get("event_base") or name.split("__", 1)[0]).lower()
            rows.append({
                "step": _int(raw.get("step")),
                "source": (raw.get("source") or "").strip(),
                "abs_time": _float(raw.get("abs_time")),
                "current_half": _int(raw.get("current_half"), 1),
                "half_end_count": _int(raw.get("half_end_count")),
                "event_name": name,
                "base": base,
                "outcome": (raw.get("event_outcome") or "").lower(),
                "team_id": _int(raw.get("team_id")),
                "home_away": _int(raw.get("home_away")),
                "player_id": _int(raw.get("player_id")),
                "player_name": raw.get("player_name") or "",
                "loc_x": _float(raw.get("loc_x")),
                "loc_y": _float(raw.get("loc_y")),
                "home_goals": _int(raw.get("home_goals")),
                "away_goals": _int(raw.get("away_goals")),
                "lineup_home": _lineup(raw.get("lineup_home_player_ids") or ""),
                "lineup_away": _lineup(raw.get("lineup_away_player_ids") or ""),
            })
    return rows


def resolve_metadata(path: Path) -> Dict[str, Any]:
    """Find the summary JSON describing this trace (dense, CF, sweep or reference)."""
    candidates = [
        path.with_suffix(".summary.json"),               # dense / reference
        path.parent.parent / "run_summary.json",         # sweep: <match>/traces/rollout_r.csv
        path.parent.parent / "comparison_summary.json",  # CF: <exp>/{baseline,counterfactual}_traces/
    ]
    for cand in candidates:
        if cand.exists():
            try:
                with cand.open(encoding="utf-8") as fh:
                    meta = json.load(fh)
                meta["_summary_path"] = str(cand)
                return meta
            except (OSError, json.JSONDecodeError):
                continue
    return {}


def cell_label(path: Path, meta: Dict[str, Any]) -> str:
    if meta.get("cell_label"):
        return str(meta["cell_label"])
    m = re.search(r"(tier_\d+_subs_\d+)", str(path))
    if m:
        return m.group(1)
    if path.parent.name in {"baseline_traces", "counterfactual_traces"}:
        return f"{path.parent.parent.name}/{path.parent.name}"
    return path.parent.name


# ── Per-trace audit ───────────────────────────────────────────────────────

_CFG: Dict[str, Any] = {}


def _init_worker(cfg: Dict[str, Any]) -> None:
    global _CFG
    _CFG = cfg


def _is_red(row: Dict[str, Any]) -> bool:
    name = row["event_name"].lower()
    return "red_card" in name or "second_yellow" in name


def _is_yellow(row: Dict[str, Any]) -> bool:
    name = row["event_name"].lower()
    return "yellow_card" in name and "second_yellow" not in name


def _is_goal(row: Dict[str, Any]) -> bool:
    return row["base"] in SHOT_BASES and row["outcome"] == "goal"


def _is_own_goal(row: Dict[str, Any]) -> bool:
    return row["base"].startswith("own_goal")


def _side_lineup(row: Dict[str, Any], home_away: int) -> FrozenSet[int]:
    return row["lineup_home"] if home_away == 1 else row["lineup_away"] if home_away == 2 else frozenset()


def _whitelist(meta: Dict[str, Any], home_tid: int, away_tid: int,
               rows: Sequence[Dict[str, Any]]) -> Dict[int, set]:
    """Players placed on a team by an intervention (sweep overwrite / CF injection)."""
    wl: Dict[int, set] = defaultdict(set)
    for pid in meta.get("liverpool_target_lineup") or []:
        wl[home_tid].add(int(pid))
    for pair in meta.get("liverpool_subs") or []:
        if len(pair) == 2:
            wl[home_tid].add(int(pair[1]))
    for pid in meta.get("opponent_target_lineup") or []:
        wl[away_tid].add(int(pid))
    for r in rows:
        if r["source"] == "injected" and r["base"] == "player_on":
            wl[r["team_id"]].add(r["player_id"])
    return wl


def audit_trace(task: Tuple[str, str]) -> Dict[str, Any]:
    path_str, group = task
    cfg = _CFG
    path = Path(path_str)
    rows = load_trace(path_str)
    meta = resolve_metadata(path)
    viol: Counter = Counter()
    opp: Counter = Counter()
    censored: Counter = Counter()
    examples: List[Dict[str, Any]] = []
    rule_stats: Dict[Tuple[str, str], List[int]] = defaultdict(lambda: [0, 0])
    per_check_examples: Counter = Counter()

    def flag(check: str, row: Dict[str, Any], detail: str) -> None:
        viol[check] += 1
        if per_check_examples[check] < cfg["examples_per_trace"]:
            per_check_examples[check] += 1
            examples.append({
                "group": group, "trace": path_str, "check": check, "step": row["step"],
                "abs_time": row["abs_time"], "event_name": row["event_name"],
                "team_id": row["team_id"], "player_id": row["player_id"],
                "player_name": row["player_name"], "detail": detail,
            })

    # Home/away team ids, inferred from the rows themselves.
    side_teams: Dict[int, Counter] = {1: Counter(), 2: Counter()}
    for r in rows:
        if r["home_away"] in side_teams and r["team_id"] not in cfg["game_team_ids"]:
            side_teams[r["home_away"]][r["team_id"]] += 1
    home_tid = side_teams[1].most_common(1)[0][0] if side_teams[1] else -1
    away_tid = side_teams[2].most_common(1)[0][0] if side_teams[2] else -1
    whitelist = _whitelist(meta, home_tid, away_tid, rows)
    roster = cfg["roster"]
    rules = cfg["rules"]
    window = cfg["rule_window"]
    card_window = cfg["card_followup_events"]

    departed: Dict[int, int] = {}
    red_carded: Dict[int, int] = {}
    yellows: Counter = Counter()
    subs_by_player: Counter = Counter()
    subs_by_team: Counter = Counter()
    acted_generated: set = set()
    n_audited = 0
    n_real = 0

    for i, r in enumerate(rows):
        prev = rows[i - 1] if i > 0 else None
        src = r["source"]
        # Lineup in force when this event happened. The simulators emit the
        # lineup they sampled the row from; real data stores the state *after*
        # each event, so use the previous row there.
        pre = r if (src == "generated" or prev is None) else prev
        audited = src in AUDITED_SOURCES
        n_audited += audited
        n_real += src == "real"
        base, pid, ha, tid = r["base"], r["player_id"], r["home_away"], r["team_id"]
        is_actor = ha in (1, 2) and tid not in cfg["game_team_ids"] and pid > 0
        acts = is_actor and base not in NON_ACTING_BASES
        side_pre = _side_lineup(pre, ha)
        sub_event = base == "substitution" and src != "injected"  # injected row's actor is arbitrary
        red, yellow = _is_red(r), _is_yellow(r)

        if audited and acts:
            # A / C: departed or dismissed players acting again.
            opp["A_sub_off_then_acts"] += 1
            if pid in departed:
                flag("A_sub_off_then_acts", r, f"departed at step {departed[pid]}")
            opp["C_red_card_then_acts"] += 1
            if pid in red_carded:
                flag("C_red_card_then_acts", r, f"sent off at step {red_carded[pid]}")
            # F1: actor vs the sampler's own lineup state (pre-event).
            opp["F1_actor_not_in_own_lineup"] += 1
            if tid not in (home_tid, away_tid):
                flag("F1_actor_not_in_own_lineup", r, f"team {tid} not in match ({home_tid}, {away_tid})")
            elif not side_pre:
                censored["F1_actor_not_in_own_lineup"] += 1
            elif pid not in side_pre:
                flag("F1_actor_not_in_own_lineup", r, "actor not in acting side's lineup")
            # F2: actor vs independent corpus roster.
            if roster is not None:
                opp["F2_actor_not_on_team_roster"] += 1
                teams = roster.get(pid)
                if (teams is None or tid not in teams) and pid not in whitelist.get(tid, ()):
                    flag("F2_actor_not_on_team_roster", r,
                         f"roster teams={sorted(teams) if teams else []}; in_lineup={pid in side_pre}")

        # B1 (counterfactual injections only).
        if src == "injected" and base == "player_on":
            opp["B1_acts_before_sub_on"] += 1
            if pid in acted_generated:
                flag("B1_acts_before_sub_on", r, "acted in generated rows before injected sub-on")

        # B2 / S1 / S2: substitution events.
        if sub_event and is_actor:
            subs_by_player[pid] += 1
            subs_by_team[tid] += 1
            if audited:
                opp["B2_repeat_substitution"] += 1
                if subs_by_player[pid] >= 2:
                    flag("B2_repeat_substitution", r, f"substitution #{subs_by_player[pid]} for this player")
                opp["S1_sub_actor_not_on_pitch"] += 1
                if side_pre and pid not in side_pre:
                    flag("S1_sub_actor_not_on_pitch", r, "substitution actor not in pre-event lineup")
                opp["S2_excess_substitutions"] += 1
                if subs_by_team[tid] > cfg["max_subs_per_team"]:
                    flag("S2_excess_substitutions", r, f"team substitution #{subs_by_team[tid]}")
        elif src == "injected" and base == "player_on":
            subs_by_team[tid] += 1

        # D: repeat yellow without a following red for the same player.
        if yellow and is_actor:
            if audited:
                opp["D_second_yellow_no_red"] += 1
                if yellows[pid] >= 1:
                    window_rows = rows[i + 1: i + 1 + card_window]
                    if any(_is_red(w) and w["player_id"] == pid for w in window_rows):
                        pass
                    elif len(window_rows) < card_window:
                        censored["D_second_yellow_no_red"] += 1
                    else:
                        flag("D_second_yellow_no_red", r, f"yellow #{yellows[pid] + 1}, no red within {card_window}")
            yellows[pid] += 1

        # S3: lineup-relevant events that leave the lineup untouched.
        if audited and is_actor and (sub_event or red):
            opp["S3_lineup_event_inert"] += 1
            if prev is not None and (r["lineup_home"], r["lineup_away"]) == (prev["lineup_home"], prev["lineup_away"]):
                flag("S3_lineup_event_inert", r, "lineup unchanged")

        if audited:
            # E1 / E2: lineup integrity.
            opp["E1_lineup_over_11"] += 1
            if len(r["lineup_home"]) > 11 or len(r["lineup_away"]) > 11:
                flag("E1_lineup_over_11", r, f"sizes {len(r['lineup_home'])}/{len(r['lineup_away'])}")
            if prev is not None:
                opp["E2_lineup_change_without_cause"] += 1
                changed = (r["lineup_home"], r["lineup_away"]) != (prev["lineup_home"], prev["lineup_away"])
                # Interventions (injected rows) are emitted before their lineup
                # swap, so the next row carries the change.
                cause = (base in {"substitution", "player_off", "player_on", "foul_committed", "bad_behaviour"}
                         or red or prev["source"] == "injected")
                if changed and not cause:
                    flag("E2_lineup_change_without_cause", r, "lineup changed")
                # G / H: clock and half monotonicity.
                opp["G_clock_decrease"] += 1
                boundary = base in BOUNDARY_BASES or prev["base"] in BOUNDARY_BASES
                if (not boundary and r["current_half"] == prev["current_half"]
                        and r["abs_time"] < prev["abs_time"] - 1e-6):
                    flag("G_clock_decrease", r, f"{prev['abs_time']} → {r['abs_time']}")
                opp["H_half_nonmonotonic"] += 1
                if r["current_half"] < prev["current_half"] or r["half_end_count"] < prev["half_end_count"]:
                    flag("H_half_nonmonotonic", r, f"half {prev['current_half']} → {r['current_half']}")
            # I: time bounds.
            opp["I_time_out_of_bounds"] += 1
            t, half = r["abs_time"], r["current_half"]
            elapsed = t - 45.0 * (half - 1) if half in (1, 2) else None
            if t != t or t < 0 or t > cfg["match_minutes_max"] or (
                    elapsed is not None and elapsed > cfg["half_minutes_max"]):
                flag("I_time_out_of_bounds", r, f"abs_time={t} half={half}")
            # J: implied following events.
            for consequent in rules.get(r["event_name"], ()):
                key = (r["event_name"], consequent)
                if i + window >= len(rows):
                    censored["J_implied_follow_missing"] += 1
                    continue
                opp["J_implied_follow_missing"] += 1
                rule_stats[key][0] += 1
                if consequent not in {w["base"] for w in rows[i + 1: i + 1 + window]}:
                    rule_stats[key][1] += 1
                    flag("J_implied_follow_missing", r, f"expected {consequent} within {window}")
            # K: goals vs score state.
            prev_score = (prev["home_goals"], prev["away_goals"]) if prev is not None else (0, 0)
            delta = (r["home_goals"] - prev_score[0], r["away_goals"] - prev_score[1])
            if _is_goal(r):
                opp["K1_goal_without_score_increment"] += 1
                expected = (1, 0) if ha == 1 else (0, 1) if ha == 2 else None
                if delta != expected:
                    flag("K1_goal_without_score_increment", r, f"score delta {delta}, expected {expected}")
            elif _is_own_goal(r):
                opp["K3_own_goal_not_scored"] += 1
                if delta == (0, 0):
                    flag("K3_own_goal_not_scored", r, "score unchanged")
            opp["K2_score_change_without_goal"] += 1
            if not _is_goal(r) and not _is_own_goal(r) and delta != (0, 0):
                flag("K2_score_change_without_goal", r, f"score delta {delta}")
            # L / M: locations.
            opp["L_location_out_of_bounds"] += 1
            x, y = r["loc_x"], r["loc_y"]
            if not (-LOC_EPS <= x <= X_MAX + LOC_EPS and -LOC_EPS <= y <= Y_MAX + LOC_EPS):
                flag("L_location_out_of_bounds", r, f"({x}, {y})")
            if base in SHOT_BASES and ha in (1, 2):
                opp["M_shot_in_own_third"] += 1
                if (ha == 1 and x < X_MAX / 3.0) or (ha == 2 and x > 2.0 * X_MAX / 3.0):
                    flag("M_shot_in_own_third", r, f"x={x} home_away={ha}")

        # State updates (all sources).
        if acts and src == "generated":
            acted_generated.add(pid)
        if is_actor and sub_event:
            departed[pid] = r["step"]
        if src == "injected" and base == "player_off":
            departed[pid] = r["step"]
        if src == "injected" and base == "player_on":
            departed.pop(pid, None)
        if red and is_actor:
            red_carded[pid] = r["step"]

    return {
        "trace": path_str, "group": group, "cell": cell_label(path, meta),
        "match_idx": meta.get("match_idx"), "match_id": meta.get("match_id"),
        "n_rows": len(rows), "n_audited": n_audited, "is_reference": n_real > 0,
        "violations": dict(viol), "opportunities": dict(opp), "censored": dict(censored),
        "examples": examples,
        "rule_stats": {f"{a}\t{b}": v for (a, b), v in rule_stats.items()},
    }


# ── Aggregation / reporting ───────────────────────────────────────────────

def _rate(num: float, den: float, scale: float = 1.0) -> float:
    return scale * num / den if den else float("nan")


def aggregate(results: Sequence[Dict[str, Any]], check_ids: Sequence[str]) -> List[Dict[str, Any]]:
    n_games = len(results)
    n_events = sum(r["n_audited"] for r in results)
    rows = []
    for c in check_ids:
        v = sum(r["violations"].get(c, 0) for r in results)
        o = sum(r["opportunities"].get(c, 0) for r in results)
        cens = sum(r["censored"].get(c, 0) for r in results)
        affected = sum(1 for r in results if r["violations"].get(c, 0) > 0)
        rows.append({
            "check": c, "kind": CHECKS[c]["kind"], "spec_item": CHECKS[c]["spec"],
            "title": CHECKS[c]["title"], "violations": v, "opportunities": o,
            "opportunity_unit": CHECKS[c]["opportunity"], "censored": cens,
            "rate_per_opportunity": _rate(v, o),
            "per_1000_events": _rate(v, n_events, 1000.0),
            "per_game": _rate(v, n_games),
            "games_affected_frac": _rate(affected, n_games),
            "games": n_games, "audited_events": n_events,
        })
    return rows


def clean_game_rate(results: Sequence[Dict[str, Any]], checks: Sequence[str]) -> float:
    if not results:
        return float("nan")
    clean = sum(1 for r in results if not any(r["violations"].get(c, 0) for c in checks))
    return clean / len(results)


def _fmt(x: float, digits: int = 3) -> str:
    if x != x:
        return "–"
    if x == 0:
        return "0"
    return f"{x:.{digits}g}" if abs(x) < 1e-2 else f"{x:.{digits}f}"


def write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: List[str] = []
    for row in rows:
        for k in row:
            if k not in fields:
                fields.append(k)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def render_report(
    groups: Dict[str, List[Dict[str, Any]]],
    group_kind: Dict[str, str],
    summary_rows: Dict[str, List[Dict[str, Any]]],
    clean_rates: Dict[str, Dict[str, float]],
    excluded: Dict[str, List[str]],
    cfg: Dict[str, Any],
    rules_meta: Optional[Dict[str, Any]],
) -> str:
    out: List[str] = ["# Hallucination / plausibility audit", ""]
    out.append(f"Generated {datetime.now().isoformat(timespec='seconds')}.")
    out.append("")
    out.append("## Groups audited")
    out.append("")
    out.append("| Group | Type | Games | Audited events | Clean-game rate | Clean-game rate incl. supplementary |")
    out.append("|---|---|---|---|---|---|")
    for g, res in groups.items():
        out.append(f"| {g} | {group_kind[g]} | {len(res)} | {sum(r['n_audited'] for r in res)} | "
                   f"{_fmt(clean_rates[g]['spec'])} | {_fmt(clean_rates[g]['with_supplementary'])} |")
    out.append("")
    out.append("Simulated groups are reported separately and never pooled. A **stress test** group is an "
               "explicit stress condition, not typical generation quality. The **reference** groups are real "
               "StatsBomb matches run through identical checks, so they give each check's false-positive floor.")
    out.append("")
    out.append(f"Clean-game rate = fraction of games with zero violations across the spec checks "
               f"({', '.join(c.split('_')[0] for c in CLEAN_GAME_CHECKS)}). K3 (a pipeline convention) "
               "and the supplementary S-checks are excluded unless stated.")
    out.append("")
    out.append("## Checks skipped as hallucination metrics on simulated traces (enforced by construction)")
    out.append("")
    out.append("They are still computed as invariants: a non-zero count on a simulated group means "
               "enforcement has drifted and the claim below no longer holds.")
    out.append("")
    for c in SPEC_ORDER:
        if CHECKS[c]["kind"] == "construction":
            inv = ", ".join(
                f"{g}={next(r['violations'] for r in summary_rows[g] if r['check'] == c)}"
                for g in groups if group_kind[g] != "reference"
            )
            out.append(f"- **{c}** ({CHECKS[c]['title']}). {CHECKS[c]['note']} Invariant violations: {inv or 'n/a'}.")
    out.append("")
    out.append("## Results by check")
    out.append("")
    header = "| Check | Status (sim) | " + " | ".join(groups) + " |"
    out.append("Each cell shows violations, then the rate per 1,000 events, then the rate per game. "
               "Full detail (opportunities, rate per opportunity, games affected) is in audit_summary.csv.")
    out.append("")
    out.append(header)
    out.append("|" + "---|" * (2 + len(groups)))
    for c in SPEC_ORDER + SUPPLEMENTARY_ORDER:
        cells = []
        for g in groups:
            row = next(r for r in summary_rows[g] if r["check"] == c)
            cells.append(f"{row['violations']} / {_fmt(row['per_1000_events'])} / {_fmt(row['per_game'])}")
        out.append(f"| {c} | {CHECKS[c]['kind']} | " + " | ".join(cells) + " |")
    out.append("")
    out.append("## Check definitions and notes")
    out.append("")
    for c in SPEC_ORDER + SUPPLEMENTARY_ORDER:
        out.append(f"- **{c}** — {CHECKS[c]['title']} (opportunity: {CHECKS[c]['opportunity']}). {CHECKS[c]['note']}")
    out.append("")
    out.append("## Parameters")
    out.append("")
    out.append(f"- Time bounds (I): half-elapsed ≤ {cfg['half_minutes_max']} min, abs_time ≤ {cfg['match_minutes_max']} min.")
    out.append(f"- Card look-ahead (D): {cfg['card_followup_events']} events.")
    out.append(f"- Substitution limit (S2): {cfg['max_subs_per_team']} per team.")
    if rules_meta:
        out.append(f"- Implied-follow rules (J): {len(rules_meta.get('rules', []))} rules, window "
                   f"{rules_meta.get('window')}, mined from {rules_meta.get('n_matches')} real matches "
                   f"(support ≥ {rules_meta.get('min_support')}, rate ≥ {rules_meta.get('min_rate')}).")
    else:
        out.append("- Implied-follow rules (J): **not loaded**, so J was not run.")
    if cfg["roster"] is None:
        out.append("- Roster (F2): **not loaded**, so F2 was not run.")
    out.append("")
    return "\n".join(out)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--group", action="append", required=True,
                   help="LABEL=GLOB[;GLOB...] — trace CSVs forming one stratification group (repeatable)")
    p.add_argument("--stress_test", action="append", default=[], help="label of a stress-test group")
    p.add_argument("--reference_dir", type=Path, default=None,
                   help="Directory with roster.json / implied_follow_rules.json from export_reference_traces.py")
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--half_minutes_max", type=float, default=60.0)
    p.add_argument("--match_minutes_max", type=float, default=130.0)
    p.add_argument("--card_followup_events", type=int, default=10)
    p.add_argument("--max_subs_per_team", type=int, default=5)
    p.add_argument("--examples_per_trace", type=int, default=3)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    roster = None
    game_team_ids = {0, 1}
    rules: Dict[str, List[str]] = {}
    rules_meta = None
    rule_window = 2
    if args.reference_dir is not None:
        roster_path = args.reference_dir / "roster.json"
        if roster_path.exists():
            with roster_path.open(encoding="utf-8") as fh:
                payload = json.load(fh)
            roster = {int(p): set(ts) for p, ts in payload["player_teams"].items()}
            game_team_ids = set(payload.get("game_team_ids", [0, 1]))
            print(f"[audit] roster: {len(roster)} players")
        rules_path = args.reference_dir / "implied_follow_rules.json"
        if rules_path.exists():
            with rules_path.open(encoding="utf-8") as fh:
                rules_meta = json.load(fh)
            rule_window = int(rules_meta.get("window", 2))
            for rule in rules_meta.get("rules", []):
                rules.setdefault(rule["antecedent"], []).append(rule["consequent_base"])
            print(f"[audit] implied-follow rules: {len(rules_meta.get('rules', []))} (window {rule_window})")
    else:
        print("[audit] no --reference_dir: F2 (roster) and J (implied follow) will not run")

    cfg = {
        "roster": roster, "game_team_ids": game_team_ids, "rules": rules,
        "rule_window": rule_window, "card_followup_events": args.card_followup_events,
        "max_subs_per_team": args.max_subs_per_team, "half_minutes_max": args.half_minutes_max,
        "match_minutes_max": args.match_minutes_max, "examples_per_trace": args.examples_per_trace
    }


    tasks: List[Tuple[str, str]] = []
    excluded: Dict[str, List[str]] = {}
    group_order: List[str] = []
    for spec in args.group:
        label, _, patterns = spec.partition("=")
        if not patterns:
            raise ValueError(f"--group must be LABEL=GLOB, got {spec!r}")
        group_order.append(label)
        paths = sorted({p for pat in patterns.split(";") for p in glob.glob(pat)})
        excluded[label] = []
        for p in paths:
            tasks.append((p, label))
        print(f"[audit] group {label}: {len(paths)} trace(s) matched")

    with Pool(args.workers, initializer=_init_worker, initargs=(cfg,)) as pool:
        results = list(pool.imap_unordered(audit_trace, tasks, chunksize=4))

    groups: Dict[str, List[Dict[str, Any]]] = {g: [] for g in group_order}
    for res in results:
        groups[res["group"]].append(res)
    group_kind = {}
    for g, res in groups.items():
        if res and all(r["is_reference"] for r in res):
            group_kind[g] = "reference"
        else:
            group_kind[g] = "stress test" if g in args.stress_test else "simulated"

    all_checks = SPEC_ORDER + SUPPLEMENTARY_ORDER
    summary_rows: Dict[str, List[Dict[str, Any]]] = {}
    clean_rates: Dict[str, Dict[str, float]] = {}
    flat_summary: List[Dict[str, Any]] = []
    for g, res in groups.items():
        summary_rows[g] = aggregate(res, all_checks)
        clean_rates[g] = {
            "spec": clean_game_rate(res, CLEAN_GAME_CHECKS),
            "with_supplementary": clean_game_rate(res, CLEAN_GAME_CHECKS + SUPPLEMENTARY_ORDER),
        }
        for row in summary_rows[g]:
            flat_summary.append({"group": g, "group_type": group_kind[g], **row})
    write_csv(args.out_dir / "audit_summary.csv", flat_summary)

    per_game = []
    per_cell: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    examples: List[Dict[str, Any]] = []
    rule_totals: Dict[Tuple[str, str, str], List[int]] = defaultdict(lambda: [0, 0])
    for res in results:
        per_cell[(res["group"], res["cell"])].append(res)
        examples.extend(res["examples"])
        for key, (o, v) in res["rule_stats"].items():
            a, b = key.split("\t")
            rule_totals[(res["group"], a, b)][0] += o
            rule_totals[(res["group"], a, b)][1] += v
        row = {"group": res["group"], "cell": res["cell"], "trace": res["trace"],
               "match_id": res["match_id"], "audited_events": res["n_audited"],
               "clean": not any(res["violations"].get(c, 0) for c in CLEAN_GAME_CHECKS)}
        row.update({c: res["violations"].get(c, 0) for c in all_checks})
        per_game.append(row)
    write_csv(args.out_dir / "audit_per_game.csv", sorted(per_game, key=lambda r: (r["group"], r["trace"])))
    write_csv(args.out_dir / "audit_examples.csv", examples)

    cell_rows = []
    for (g, cell), res in sorted(per_cell.items()):
        for row in aggregate(res, all_checks):
            cell_rows.append({"group": g, "cell": cell, **row})
        cell_rows.append({"group": g, "cell": cell, "check": "CLEAN_GAME_RATE",
                          "rate_per_opportunity": clean_game_rate(res, CLEAN_GAME_CHECKS),
                          "games": len(res), "audited_events": sum(r["n_audited"] for r in res)})
    write_csv(args.out_dir / "audit_per_cell.csv", cell_rows)

    real_rates = {}
    if rules_meta:
        real_rates = {(r["antecedent"], r["consequent_base"]): r["real_rate"] for r in rules_meta.get("rules", [])}
    write_csv(args.out_dir / "implied_follow_rule_stats.csv", [
        {"group": g, "antecedent": a, "consequent_base": b, "opportunities": o, "violations": v,
         "follow_rate": _rate(o - v, o), "mined_real_rate": real_rates.get((a, b))}
        for (g, a, b), (o, v) in sorted(rule_totals.items())
    ])

    report = render_report(groups, group_kind, summary_rows, clean_rates, excluded, cfg, rules_meta)
    (args.out_dir / "audit_report.md").write_text(report, encoding="utf-8")
    with (args.out_dir / "audit_summary.json").open("w", encoding="utf-8") as fh:
        json.dump({
            "groups": {g: {"type": group_kind[g], "games": len(res),
                           "audited_events": sum(r["n_audited"] for r in res),
                           "clean_game_rate": clean_rates[g]["spec"],
                           "clean_game_rate_with_supplementary": clean_rates[g]["with_supplementary"],
                           "checks": summary_rows[g]}
                       for g, res in groups.items()},
            "parameters": {k: v for k, v in cfg.items() if k not in {"roster", "rules", "game_team_ids"}},
        }, fh, indent=2)
    print(report)
    print(f"\n[audit] outputs → {args.out_dir}")


if __name__ == "__main__":
    main()
