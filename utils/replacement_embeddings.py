"""Build replacement embeddings (player / team / team-season) from existing
embedding tables in a trained checkpoint.

Use cases:
  - When a player or team is missing from the training data (or is being
    held out for evaluation), produce a synthetic embedding that occupies
    a plausible region of the learned space.
  - Diagnostic inspection of the embedding geometry per position category.

Three public entry points are exposed:

    build_player_replacement_embeddings  -> one mean embedding per position
                                            category (filtered by primary
                                            position, optional league filter)
    build_team_replacement_embedding     -> per-call synthetic team /
                                            team-season pair built from a
                                            list of representative players
    get_replacement_embedding_for_player -> simple lookup of a player's
                                            category-mean embedding

Plus a CLI with two subcommands (`inspect-player`, `inspect-team`) for
diagnostics.

Known limitations
-----------------
1. The dataset metadata pickle does NOT contain a name-keyed team-season
   mapping. The team_season_embed table is indexed numerically by
   `1 + (season_id - 1) * (team_vocab_size - 1) + (team_id - 1)`. To bridge
   the gap, we read
   `data/processed_fused/statsbomb_entity_active_spatial_team_season_mapping.pkl`
   (produced by `data/export_team_season_mapping.py` and validated against
   the checkpoint's `team_season_embed.weight` row count). Pass an
   alternative path with `team_season_mapping_path=` if needed.

2. League labels live in the dataset INDEX file, not the metadata pickle.
   When `league_filter` is requested, the team-to-league mapping is built
   on the fly from `index_path` (a JSON with `match.league`,
   `match.home_team_id`, `match.away_team_id`). The StatsBomb source ids
   in the index are bridged to vocab ids by parsing
   `meta["teams"]["id_to_token"]` (tokens are formatted "{sb_id}:{slug}").

3. Position ids 0 (<UNK>) and 1 (game-marker) categorise as 'unknown' and
   are NEVER included in the per-category means.

The module performs no I/O at import time — every load happens inside a
function call.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch


DEFAULT_TEAM_SEASON_MAPPING_PATH = (
    "data/processed_fused/statsbomb_entity_active_spatial_team_season_mapping.pkl"
)
DEFAULT_INDEX_PATH = "data/processed_fused/statsbomb_entity_active_spatial_index.json"


# ── Result containers ────────────────────────────────────────────────────────

@dataclass
class PlayerReplacementResult:
    """Output of :func:`build_player_replacement_embeddings`.

    Attributes
    ----------
    embeddings : dict[str, torch.Tensor]
        Category name -> mean embedding (shape ``[d]``). Categories with
        zero contributing players are omitted.
    coverage : dict[str, int]
        Category name -> number of players whose embedding was averaged.
    """

    embeddings: Dict[str, torch.Tensor]
    coverage: Dict[str, int]


# ── Internal helpers (no I/O at import time) ─────────────────────────────────

def _load_state_dict(checkpoint_path: str | Path) -> Dict[str, torch.Tensor]:
    """Return the model state dict, stripping any ``_orig_mod.`` prefix.

    Ensures the repo root (where ``model.py`` lives) is on ``sys.path``
    before calling ``torch.load`` — the checkpoint pickles references to
    ``model.GPTConfig``, which Python needs to import to unpickle.
    """
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    sd = ckpt.get("model") or ckpt.get("state_dict") or ckpt
    return {
        (k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v
        for k, v in sd.items()
    }


def _team_vocab_id_to_sb_id(meta: dict) -> Dict[int, int]:
    """Bridge ``team_vocab_id`` -> StatsBomb numeric id by parsing the team
    token prefix (tokens are formatted ``"{sb_id}:{slug}"``).
    """
    id_to_token = meta["teams"]["id_to_token"]
    out: Dict[int, int] = {}
    for vid, tok in enumerate(id_to_token):
        s = str(tok)
        if ":" in s:
            head = s.split(":", 1)[0]
            if head.isdigit():
                out[vid] = int(head)
    return out


def _make_team_to_league(index_path: str | Path) -> Dict[int, str]:
    """Build ``sb_team_id -> league_name`` from the dataset index JSON.

    Each match dict must have keys: ``league``, ``home_team_id``, ``away_team_id``.
    Teams that appear under different leagues across matches take their first
    observed league. Teams that do not appear in any match are not in the
    output; a warning is printed if any are missing.
    """
    with open(index_path, "r", encoding="utf-8") as fh:
        index_data = json.load(fh)
    matches = index_data["matches"]
    team_ids: set = set()
    for match in matches:
        team_ids.add(match["home_team_id"])
        team_ids.add(match["away_team_id"])

    team_to_league: Dict[int, str] = {}
    for match in matches:
        league = match["league"]
        for team_id in (match["home_team_id"], match["away_team_id"]):
            if team_id in team_ids and team_id not in team_to_league:
                team_to_league[team_id] = league

    missing = team_ids - team_to_league.keys()
    if missing:
        print(f"[WARN] {len(missing)} team(s) not found in any match: {missing}")

    return team_to_league


def _load_team_season_mapping(
    path: str | Path,
) -> Tuple[Dict[Tuple[int, str], int], Dict[int, List[str]]]:
    """Load the team-season mapping pickle.

    Returns
    -------
    (combo_to_id, team_to_seasons)
        ``combo_to_id``: ``(team_vocab_id, season_token) -> team_season_id``
        ``team_to_seasons``: ``team_vocab_id -> [season_token, ...]``
        (used by :func:`_closest_season_for_team`).
    """
    with open(path, "rb") as fh:
        payload = pickle.load(fh)
    rows = payload["rows"]
    combo_to_id: Dict[Tuple[int, str], int] = {}
    team_to_seasons: Dict[int, List[str]] = {}
    for row in rows:
        key = (int(row["team_vocab_id"]), str(row["season_token"]))
        combo_to_id[key] = int(row["team_season_id"])
        team_to_seasons.setdefault(int(row["team_vocab_id"]), []).append(str(row["season_token"]))
    return combo_to_id, team_to_seasons


def _closest_season_for_team(
    team_vocab_id: int,
    target_season: str,
    team_to_seasons: Dict[int, List[str]],
) -> Optional[str]:
    """Return the team's exact season match, else the largest available
    season string for that team. Seasons are sortable as strings
    ("2015_2016" < "2024_2025"). Returns ``None`` if the team has no
    seasons recorded (e.g. UNK / game-marker).
    """
    avail = [
        s for s in team_to_seasons.get(team_vocab_id, [])
        if s and s != "<UNK_SEASON>"
    ]
    if not avail:
        return None
    if target_season in avail:
        return target_season
    return max(avail)


# ── Public functions ─────────────────────────────────────────────────────────

def build_player_replacement_embeddings(
    checkpoint_path: str | Path,
    player_to_position: Dict[int, List[Tuple[int, int]]],
    player_to_team: Dict[int, List[Tuple[int, int]]],
    position_categories: Dict[int, str],
    meta: dict,
    league_filter: Optional[List[str]] = None,
    index_path: Optional[str | Path] = None,
) -> PlayerReplacementResult:
    """Group every catalogued player by primary position-category and
    return the mean embedding per category from a trained checkpoint.

    Parameters
    ----------
    checkpoint_path
        Path to a checkpoint whose state dict contains ``player_embed.weight``.
    player_to_position
        ``player_vocab_id -> [(position_id, n_events), ...]`` sorted desc.
    player_to_team
        ``player_vocab_id -> [(team_vocab_id, n_events), ...]`` sorted desc.
        Used only when ``league_filter`` is set.
    position_categories
        ``position_id -> category_str``. Ids 0/1 (mapped to ``'unknown'``)
        are explicitly excluded from all category means.
    meta
        The metadata dict loaded from
        ``meta_statsbomb_entity_active_spatial.pkl``. Required regardless
        of filtering — used to verify the embedding shape and to bridge
        team vocab ids to StatsBomb source ids for league filtering.
    league_filter
        Optional list of league name strings. Only players whose primary
        team falls in one of these leagues contribute to the means.
    index_path
        Path to the dataset index JSON, used to build the ``sb_team_id ->
        league`` map when ``league_filter`` is provided. Defaults to
        :data:`DEFAULT_INDEX_PATH`.

    Returns
    -------
    PlayerReplacementResult
        Two dicts: ``embeddings`` (category -> mean tensor) and
        ``coverage`` (category -> number of contributing players).

    Notes
    -----
    Limitations: league labels are not in the meta pickle. They are
    constructed from the index file on the fly; if ``league_filter`` is
    set but no ``index_path`` is reachable, ``ValueError`` is raised.
    """
    sd = _load_state_dict(checkpoint_path)
    if "player_embed.weight" not in sd:
        raise KeyError(
            "Checkpoint state dict has no 'player_embed.weight'; "
            "cannot build player replacement embeddings."
        )
    player_emb = sd["player_embed.weight"]
    n_players_in_emb = player_emb.shape[0]
    n_players_in_meta = len(meta["players"]["token_to_id"])
    if n_players_in_emb != n_players_in_meta:
        print(
            f"[WARN] player_embed rows ({n_players_in_emb}) != meta players vocab "
            f"({n_players_in_meta}); checkpoint and meta may not match."
        )

    # Build optional league filter set of allowed team vocab ids.
    allowed_team_vocab_ids: Optional[set] = None
    if league_filter is not None:
        idx_path = Path(index_path) if index_path is not None else Path(DEFAULT_INDEX_PATH)
        if not idx_path.exists():
            raise ValueError(
                f"league_filter requested but index_path {idx_path!s} does not exist. "
                "Pass index_path= explicitly to a JSON with match.league and "
                "match.{home,away}_team_id fields."
            )
        sb_to_league = _make_team_to_league(idx_path)
        vocab_to_sb = _team_vocab_id_to_sb_id(meta)
        wanted = set(league_filter)
        allowed_team_vocab_ids = {
            vid for vid, sb in vocab_to_sb.items()
            if sb_to_league.get(sb) in wanted
        }
        if not allowed_team_vocab_ids:
            raise ValueError(
                f"league_filter {league_filter!r} matched zero teams. "
                f"Check league spelling against the index "
                f"(observed sample: {sorted(set(sb_to_league.values()))[:5]})."
            )

    # Accumulate per category.
    by_category: Dict[str, List[torch.Tensor]] = {}
    for player_id, positions in player_to_position.items():
        if not positions:
            continue
        primary_position_id = int(positions[0][0])
        category = position_categories.get(primary_position_id)
        if category is None or category == "unknown":
            continue
        if primary_position_id in (0, 1):
            continue  # belt-and-suspenders: never trust ids 0/1

        if allowed_team_vocab_ids is not None:
            teams = player_to_team.get(player_id) or []
            if not teams:
                continue
            primary_team_vocab_id = int(teams[0][0])
            if primary_team_vocab_id not in allowed_team_vocab_ids:
                continue

        if not (0 <= player_id < n_players_in_emb):
            continue
        by_category.setdefault(category, []).append(player_emb[player_id])

    embeddings: Dict[str, torch.Tensor] = {}
    coverage: Dict[str, int] = {}
    for cat, vecs in by_category.items():
        if not vecs:
            continue
        embeddings[cat] = torch.stack(vecs, dim=0).mean(dim=0)
        coverage[cat] = len(vecs)

    return PlayerReplacementResult(embeddings=embeddings, coverage=coverage)


def build_team_replacement_embedding(
    checkpoint_path: str | Path,
    team_name: str,
    season_name: str,
    player_ids: List[int],
    player_to_team: Dict[int, List[Tuple[int, int]]],
    meta: dict,
    team_season_mapping_path: Optional[str | Path] = None,
) -> Dict[str, torch.Tensor]:
    """Build a synthetic ``(team, team_season)`` embedding pair from a set
    of representative players.

    Logic
    -----
    1. Find each input player's primary team (first entry of
       ``player_to_team``) and the per-team event-count weight.
    2. Take a weight-normalised average of ``team_embed.weight[team_id]``
       across all contributing teams.
    3. For the ``team_season`` component, look up
       ``(contributing_team, season_name)`` in the team-season mapping
       pickle; fall back to the team's most recent season if the requested
       one is missing. Use the same player-event weights.

    Parameters
    ----------
    team_name
        Display label for the synthetic team. Not used in the maths —
        present so callers and CLI output stay consistent.
    season_name
        Target season token (e.g. ``"2024_2025"``).
    player_ids
        List of player vocab ids whose primary teams seed the synthetic.
    player_to_team
        ``player_vocab_id -> [(team_vocab_id, n_events), ...]`` sorted desc.
    team_season_mapping_path
        Path to the pkl produced by ``data/export_team_season_mapping.py``.
        Required for the ``team_season`` output; if ``None``, the
        ``team_season`` tensor is returned as zeros and a warning is
        printed (the meta pickle does not carry this mapping).

    Returns
    -------
    dict
        ``{"team": tensor[d], "team_season": tensor[d]}``.

    Raises
    ------
    ValueError
        If no input player has a primary team entry in ``player_to_team``,
        so the synthetic cannot be constructed.
    """
    sd = _load_state_dict(checkpoint_path)
    for required in ("team_embed.weight", "team_season_embed.weight"):
        if required not in sd:
            raise KeyError(
                f"Checkpoint state dict has no {required!r}; "
                "cannot build team replacement embedding."
            )
    team_emb = sd["team_embed.weight"]                  # (n_teams, d)
    team_season_emb = sd["team_season_embed.weight"]    # (n_team_season, d)
    n_teams = team_emb.shape[0]
    d = team_emb.shape[1]

    # Gather (team_vocab_id, weight) tuples for the input players.
    contributions: Dict[int, float] = {}
    for pid in player_ids:
        teams = player_to_team.get(int(pid))
        if not teams:
            continue
        team_id, n_events = teams[0]
        team_id = int(team_id)
        if not (0 <= team_id < n_teams):
            continue
        if team_id in (0, 1):  # <UNK>, game-marker
            continue
        contributions[team_id] = contributions.get(team_id, 0.0) + float(n_events)

    if not contributions:
        raise ValueError(
            "No input player had a usable primary team in player_to_team; "
            "cannot build a team replacement embedding."
        )

    total = sum(contributions.values())
    weights = {tid: w / total for tid, w in contributions.items()}

    team_vec = torch.zeros(d, dtype=team_emb.dtype)
    for tid, w in weights.items():
        team_vec = team_vec + w * team_emb[tid]

    # team_season: same weighted average, but each team contributes its
    # (team, season_name)-or-most-recent embedding.
    if team_season_mapping_path is None:
        path_to_try = Path(DEFAULT_TEAM_SEASON_MAPPING_PATH)
        if not path_to_try.exists():
            print(
                f"[WARN] No team_season_mapping_path passed and default "
                f"{path_to_try!s} not found — returning zeros for 'team_season'. "
                f"Run data/export_team_season_mapping.py to generate it."
            )
            return {
                "team": team_vec,
                "team_season": torch.zeros_like(team_vec),
            }
        team_season_mapping_path = path_to_try

    combo_to_id, team_to_seasons = _load_team_season_mapping(team_season_mapping_path)
    team_season_vec = torch.zeros(d, dtype=team_season_emb.dtype)
    for tid, w in weights.items():
        chosen = _closest_season_for_team(tid, season_name, team_to_seasons)
        if chosen is None:
            continue
        ts_id = combo_to_id.get((tid, chosen))
        if ts_id is None or not (0 <= ts_id < team_season_emb.shape[0]):
            continue
        team_season_vec = team_season_vec + w * team_season_emb[ts_id]

    return {"team": team_vec, "team_season": team_season_vec}


def get_replacement_embedding_for_player(
    player_id: int,
    player_replacement_embeddings: Dict[str, torch.Tensor],
    player_to_position: Dict[int, List[Tuple[int, int]]],
    position_categories: Dict[int, str],
) -> torch.Tensor:
    """Return the category-mean embedding for ``player_id``.

    Raises
    ------
    KeyError
        If the player has no primary position, or their position category
        is not in ``player_replacement_embeddings`` (likely "unknown" or a
        category for which no replacement was built).
    """
    positions = player_to_position.get(int(player_id))
    if not positions:
        raise KeyError(
            f"player_id {player_id} has no positions in player_to_position; "
            "cannot resolve a replacement embedding."
        )
    primary_position_id = int(positions[0][0])
    category = position_categories.get(primary_position_id, "unknown")
    if category not in player_replacement_embeddings:
        raise KeyError(
            f"position category {category!r} (from position_id {primary_position_id}) "
            "is not present in player_replacement_embeddings; "
            f"available: {sorted(player_replacement_embeddings)}"
        )
    return player_replacement_embeddings[category]


# ── CLI ──────────────────────────────────────────────────────────────────────

def _load_pickle(path: str | Path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def _cli_inspect_player(args: argparse.Namespace) -> None:
    p2pos = _load_pickle(args.player_to_position)
    p2team = _load_pickle(args.player_to_team)
    pos_cats = _load_pickle(args.position_categories)
    meta = _load_pickle(args.meta)

    league_filter = args.league or None
    result = build_player_replacement_embeddings(
        checkpoint_path=args.checkpoint,
        player_to_position=p2pos,
        player_to_team=p2team,
        position_categories=pos_cats,
        meta=meta,
        league_filter=league_filter,
        index_path=args.index_path,
    )

    print(f"{'category':<20} {'n_players':>10} {'norm':>10}   first_5_dims")
    print("-" * 80)
    for cat in sorted(result.embeddings):
        emb = result.embeddings[cat]
        n = result.coverage[cat]
        norm = float(emb.norm().item())
        head = "  ".join(f"{x:+.3f}" for x in emb[:5].tolist())
        print(f"{cat:<20} {n:>10d} {norm:>10.3f}   {head}")


def _cli_inspect_team(args: argparse.Namespace) -> None:
    p2team = _load_pickle(args.player_to_team)
    meta = _load_pickle(args.meta)

    out = build_team_replacement_embedding(
        checkpoint_path=args.checkpoint,
        team_name=args.team_name,
        season_name=args.season_name,
        player_ids=list(args.player_ids),
        player_to_team=p2team,
        meta=meta,
        team_season_mapping_path=args.team_season_mapping,
    )
    team_vec = out["team"]
    ts_vec = out["team_season"]

    # Compare against the real team table.
    sd = _load_state_dict(args.checkpoint)
    team_emb = sd["team_embed.weight"]
    norms = team_emb.norm(dim=1).clamp(min=1e-8)
    cos = (team_emb @ team_vec) / (norms * team_vec.norm().clamp(min=1e-8))
    top_vals, top_idx = torch.topk(cos, k=min(5, cos.numel()))
    id_to_team = meta["teams"]["id_to_token"]

    print(f"=== synthetic team for {args.team_name!r} (season={args.season_name!r}) ===")
    print(f"  team_norm        = {float(team_vec.norm().item()):.4f}")
    print(f"  team_season_norm = {float(ts_vec.norm().item()):.4f}")
    print(f"  team_season_zero = {bool(torch.allclose(ts_vec, torch.zeros_like(ts_vec)))}")
    print()
    print(f"  top-5 nearest real teams by cosine to 'team':")
    for v, i in zip(top_vals.tolist(), top_idx.tolist()):
        tok = id_to_team[i] if 0 <= i < len(id_to_team) else f"<id:{i}>"
        print(f"    {v:+.4f}   id={i:<4d} token={tok}")
    print()

    # Contributing players + their weights.
    contributions: Dict[int, float] = {}
    by_player: List[Tuple[int, int, int]] = []
    for pid in args.player_ids:
        entries = p2team.get(int(pid))
        if not entries:
            continue
        tid, n = entries[0]
        if int(tid) in (0, 1):
            continue
        contributions[int(tid)] = contributions.get(int(tid), 0.0) + float(n)
        by_player.append((int(pid), int(tid), int(n)))
    total = sum(contributions.values()) or 1.0

    id_to_player = meta["players"]["id_to_token"]
    print(f"  contributing players ({len(by_player)} of {len(args.player_ids)} requested):")
    for pid, tid, n in by_player:
        ptok = id_to_player[pid] if 0 <= pid < len(id_to_player) else f"<pid:{pid}>"
        ttok = id_to_team[tid] if 0 <= tid < len(id_to_team) else f"<tid:{tid}>"
        w = (float(n) / total)
        print(f"    pid={pid:<5d}  team_id={tid:<4d}  n_events={n:>6d}  weight={w:.3f}  "
              f"player={ptok}  team={ttok}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "")
    sub = parser.add_subparsers(dest="cmd", required=True)

    pp = sub.add_parser("inspect-player", help="Build per-category player replacement embeddings and print a summary.")
    pp.add_argument("--checkpoint", required=True)
    pp.add_argument("--player_to_position", required=True)
    pp.add_argument("--player_to_team", required=True)
    pp.add_argument("--position_categories", required=True)
    pp.add_argument("--meta", required=True)
    pp.add_argument("--league", action="append", default=None,
                    help="League name to keep (repeatable). Omitted = no filter.")
    pp.add_argument("--index_path", default=DEFAULT_INDEX_PATH,
                    help="Index JSON for league filtering. Default: %(default)s")
    pp.set_defaults(func=_cli_inspect_player)

    pt = sub.add_parser("inspect-team", help="Build a synthetic team embedding for an explicit set of players.")
    pt.add_argument("--checkpoint", required=True)
    pt.add_argument("--team_name", required=True)
    pt.add_argument("--season_name", required=True)
    pt.add_argument("--player_ids", type=int, nargs="+", required=True)
    pt.add_argument("--player_to_team", required=True)
    pt.add_argument("--meta", required=True)
    pt.add_argument("--team_season_mapping", default=DEFAULT_TEAM_SEASON_MAPPING_PATH,
                    help="Path to the team-season mapping pkl. Default: %(default)s")
    pt.set_defaults(func=_cli_inspect_team)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
