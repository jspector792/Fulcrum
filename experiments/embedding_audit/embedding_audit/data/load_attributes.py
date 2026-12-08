"""Load and derive metadata attributes for embedding-audit probes.

This module builds the labels used for probing team, team-season, and player
embeddings. Labels include league, sex, performance tier, player team,
position group, and broad position type.
"""

import json
import pickle
from typing import Any
from typing import Iterable

from scipy.stats import rankdata

from embedding_audit.data.load_match_index_files import load_raw_match_results

AttributeDict = dict[int, str]

# hardcoded position to position type keys
POSITION_TYPE_BY_POSITION = {
    "goalkeeper": "goalkeeper",
    "centre_back": "defender",
    "center_back": "defender",
    "fullback": "defender",
    "wing_back": "defender",
    "central_mid": "midfielder",
    "defensive_mid": "midfielder",
    "attacking_mid": "midfielder",
    "wide_mid": "midfielder",
    "forward": "attacker",
    "striker": "attacker",
    "winger": "attacker",
}

def load_index(index_path: str) -> dict[str, Any]:
    """
    Load the processed match index JSON
    It contains mathc information from statsbomb data

    :param index_path: path to the JSON file
    :return dict[str, Any] of the Json data as a Python object
    """
    with open(index_path, "r") as f:
        return json.load(f)

def load_pickle(path: str) -> Any:
    """
    Load a pickle sidecar file.
    """
    with open(path, "rb") as f:
        return pickle.load(f)

def _parse_id_from_token(token: str) -> int | None:
    """
    Parse integer ids from tokens like '749:tottenham_hotspur_women'.
    """
    raw_id = token.split(":", 1)[0]
    try:
        return int(raw_id)
    except ValueError:
        return None

def _primary_affiliation(entity_id: int, attribute_dict: dict, category_map: dict | None = None) -> Any:
    """
    Match the legacy audit rule: choose the affiliation with the largest count.
    """
    all_affiliations = attribute_dict[entity_id]
    primary_affiliation = max(all_affiliations, key=lambda x: x[1])[0]
    if category_map is not None:
        return category_map[primary_affiliation]
    return primary_affiliation

def position_to_position_type(position: Any) -> str | None:
    """
    Map detailed player position labels to broad paper-figure position types.

    :param position: Detailed position label.
    :return str | None: Broad position type label, or None when the position should be dropped.
    """
    normalized_position = str(position).strip().lower().replace(" ", "_").replace("-", "_")
    return POSITION_TYPE_BY_POSITION.get(normalized_position)

def make_league_dict(team_ids: Iterable[int], matches: list[dict[str, Any]]) -> AttributeDict:
    """
    Build {team_id: league} using the first match where each team appears.
    Basically loop through each match dict in the matches list of dicts, get the statsbomb ID numbers,
    check if this number is one we are looking for from the set we made from the team_ids and check
    if the number has been inserted in our team_to_league dict, and then if yes and no, it is added to the
    team_to_league dict where the league is the value and the ID is the key

    This mirrors the existing helper in tools.py without importing that module's
    full analysis dependency stack.
    :param team_ids: Iterable of team_ids to check for in the matches
    :param matches: list of matches to check for in the matches
    :return dict[str, Any] of the Json data as a Python object. Key is the teamID and value is the league
    """

    # convert the list of teams to a set for faster look up
    team_set = set(team_ids)
    # create the empty dict for the teamID, league pairs
    team_to_league: AttributeDict = {}

    # loop through the list of dicts of each match and get the team IDs involved
    # then assign these to their league. int is used for defensive programming
    for match in matches:
        league = str(match["league"])
        for team_id in (int(match["home_team_id"]), int(match["away_team_id"])):
            if team_id in team_set and team_id not in team_to_league:
                team_to_league[team_id] = league

    # alert the user if some team_set ids are not found in the team_to_league metadata
    missing = team_set - team_to_league.keys()
    if missing:
        print(f"[WARN] {len(missing)} team(s) not found in any match: {missing}")

    return team_to_league

def league_to_sex(league: str) -> str:
    """
    Match the legacy audit rule from tools.py.
    Check if league is of a lnown womens league and label sex as Women
    Put all others as Men
    :param league: legacy audit rule from tools.py of known female league's
    :return str: string of men or women label

    """
    womens = {
        "England - FAWSL (FA Women's Super League)",
        "England - FA Women's Super League",
        "Germany - Frauen Bundesliga",
        "Italy - Serie A Women",
        "Spain - Liga F",
        "USA - NWSL",
        "United States of America - NWSL",
    }
    return "women" if league in womens else "men"

def _performance_tier(percentile: float) -> str:
    """
    Bin normalized team quality into three class labels.
    """
    if percentile < 1 / 3:
        return "bottom"
    if percentile < 2 / 3:
        return "middle"
    return "top"

def _percentile_by_group_value(values: dict[Any, float]) -> dict[Any, float]:
    """
    Convert values within one group into 0-1 percentile ranks.

    Ties receive the average percentile of their tied ranks.
    """
    # catch cases where a league has no values or only 1
    if not values:
        return {}
    if len(values) == 1:
        return {next(iter(values)): 1.0}

    # rankdata ranks from 1 to N and gives tied values the average rank
    keys = list(values)
    ranks = rankdata([values[key] for key in keys], method="average") - 1
    # convert ranks from 0..N-1 into percentile-like values from 0..1
    percentiles = ranks / (len(keys) - 1)

    return {
        key: float(percentile)
        for key, percentile in zip(keys, percentiles)
    }

def compute_team_season_performance_scores(matches: list[dict[str, Any]]) -> dict[tuple[int, str, str], float]:
    """
    Compute league-season-normalized points-per-game percentiles.

    Returns {(team_id, league, season): percentile}.
    """
    # dict where keys are the string string int tuple id part, and the value is a dict of points or games as keys
    # and counts for those as the int
    records: dict[tuple[str, str, int], dict[str, int]] = {}

    for match in matches:
        home_score = int(match["home_score"])
        away_score = int(match["away_score"])
        league = str(match["league"])
        season = str(match["season"])
        home_team_id = int(match["home_team_id"])
        away_team_id = int(match["away_team_id"])

        if home_score > away_score:
            home_points, away_points = 3, 0
        elif home_score < away_score:
            home_points, away_points = 0, 3
        else:
            home_points, away_points = 1, 1

        for team_id, points in (
            (home_team_id, home_points),
            (away_team_id, away_points),
        ):
            key = (league, season, team_id)
            if key not in records:
                records[key] = {"points": 0, "games": 0}
            records[key]["points"] += points
            records[key]["games"] += 1

    ppg_by_group: dict[tuple[str, str], dict[int, float]] = {}
    # for key, value pair in record, avoid division by zero and formulate a new object layout
    for (league, season, team_id), stats in records.items():
        if stats["games"] <= 0:
            continue
        ppg_by_group.setdefault((league, season), {})[team_id] = stats["points"] / stats["games"]

    percentile_scores: dict[tuple[int, str, str], float] = {}
    for (league, season), ppg_by_team in ppg_by_group.items():
        # loop through dict output of percentile by group value and add to the wanted output dictionary
        for team_id, percentile in _percentile_by_group_value(ppg_by_team).items():
            percentile_scores[(team_id, league, season)] = percentile

    return percentile_scores

def make_team_performance_tier_dict(team_ids: Iterable[int], matches: list[dict[str, Any]]) -> AttributeDict:
    """
    Build {team_id: performance_tier} by averaging normalized team-season quality.
    """
    team_set = set(team_ids)
    scores = compute_team_season_performance_scores(matches)
    team_to_scores: dict[int, list[float]] = {}

    for (team_id, _league, _season), percentile in scores.items():
        if team_id in team_set:
            team_to_scores.setdefault(team_id, []).append(percentile)

    return {
        team_id: _performance_tier(sum(team_scores) / len(team_scores))
        for team_id, team_scores in team_to_scores.items()
        if team_scores
    }

def load_team_attributes(index_path: str, team_ids: Iterable[int]) -> dict[str, AttributeDict]:
    """
    Return Q1 team attributes keyed by real StatsBomb team id.

    Static team embeddings have one vector per team, so this only returns labels
    that naturally map one team id to one value.

    :param index_path: path to the JSON file
    :param team_ids: Iterable of team_ids to check for in the matches
    :return dict[str, dict[int, str]] of the Json data as a Python object
    dicitonary of dictionaries where the key is the team ID and the value is the metadata like league or sex
    """
    data_dict = load_index(index_path)
    matches = data_dict["matches"]
    raw_matches = load_raw_match_results()

    team_to_league = make_league_dict(team_ids, matches)
    team_to_sex = {
        team_id: league_to_sex(league)
        for team_id, league in team_to_league.items()
    }
    team_to_performance_tier = make_team_performance_tier_dict(team_ids, raw_matches)

    return {
        "league": team_to_league,
        "sex": team_to_sex,
        "performance_tier": team_to_performance_tier,
    }

def load_team_season_mapping(team_season_meta_path: str) -> dict[str, Any]:
    """
    Load the team-season mapping pickle.
    """
    return load_pickle(team_season_meta_path)

def load_team_season_attributes(
    index_path: str,
    team_season_ids: Iterable[int],
    team_season_meta_path: str,
) -> dict[str, AttributeDict]:
    """
    Return Q1 team-season attributes keyed by team_season_id.
    """
    data_dict = load_index(index_path)
    matches = data_dict["matches"]
    raw_matches = load_raw_match_results()
    team_season_mapping = load_team_season_mapping(team_season_meta_path)
    requested_ids = set(team_season_ids)

    team_ids = {
        int(row["team_sb_id"])
        for row in team_season_mapping["rows"]
        if int(row["team_season_id"]) in requested_ids
        and row.get("team_token") not in ("<UNK>", "game")
    }
    team_to_league = make_league_dict(team_ids, matches)

    team_attr: AttributeDict = {}
    league_attr: AttributeDict = {}
    season_attr: AttributeDict = {}
    sex_attr: AttributeDict = {}
    performance_tier_attr: AttributeDict = {}
    performance_scores = compute_team_season_performance_scores(raw_matches)

    for row in team_season_mapping["rows"]:
        team_season_id = int(row["team_season_id"])
        if team_season_id not in requested_ids:
            continue
        if row.get("team_token") in ("<UNK>", "game"):
            continue

        team_id = int(row["team_sb_id"])
        league = team_to_league.get(team_id)
        if league is None:
            continue

        team_attr[team_season_id] = str(team_id)
        league_attr[team_season_id] = league
        season = str(row["season_token"])
        season_attr[team_season_id] = season
        sex_attr[team_season_id] = league_to_sex(league)
        performance_score = performance_scores.get((team_id, league, season))
        if performance_score is not None:
            performance_tier_attr[team_season_id] = _performance_tier(performance_score)

    return {
        "team": team_attr,
        "league": league_attr,
        "season": season_attr,
        "sex": sex_attr,
        "performance_tier": performance_tier_attr,
    }

def load_meta(meta_path: str) -> dict[str, Any]:
    """
    Load the entity metadata pickle.
    """
    return load_pickle(meta_path)

def load_player_attributes(
    index_path: str,
    player_ids: Iterable[int],
    meta_path: str,
    player_to_team_path: str,
    player_to_position_path: str,
    position_categories_path: str,
) -> dict[str, AttributeDict]:
    """
    Return Q1 player attributes keyed by real player id.

    The legacy sidecar files are keyed by player vocab id, so this bridges from
    real player ids back to vocab ids using meta["players"]["token_to_id"].
    """
    data_dict = load_index(index_path)
    matches = data_dict["matches"]
    meta = load_meta(meta_path)
    player_to_team = load_pickle(player_to_team_path)
    player_to_position = load_pickle(player_to_position_path)
    position_categories = load_pickle(position_categories_path)
    requested_ids = set(player_ids)

    team_token_to_id = meta["teams"]["token_to_id"]
    player_token_to_id = meta["players"]["token_to_id"]

    real_team_ids = [
        team_id
        for token in team_token_to_id
        if (team_id := _parse_id_from_token(token)) is not None
    ]
    team_to_league = make_league_dict(real_team_ids, matches)
    team_vocab_to_real = {
        vocab_id: team_id
        for token, vocab_id in team_token_to_id.items()
        if (team_id := _parse_id_from_token(token)) is not None
    }
    player_real_to_vocab = {
        player_id: vocab_id
        for token, vocab_id in player_token_to_id.items()
        if (player_id := _parse_id_from_token(token)) is not None
    }

    team_attr: AttributeDict = {}
    league_attr: AttributeDict = {}
    position_attr: AttributeDict = {}
    position_group_attr: AttributeDict = {}
    position_type_attr: AttributeDict = {}
    sex_attr: AttributeDict = {}

    for player_id in requested_ids:
        lookup_id = player_real_to_vocab.get(player_id, player_id)
        if lookup_id not in player_to_team or lookup_id not in player_to_position:
            continue

        primary_team_vocab = _primary_affiliation(lookup_id, player_to_team)
        real_team_id = team_vocab_to_real.get(primary_team_vocab)
        if real_team_id is None:
            continue

        league = team_to_league.get(real_team_id)
        if league is None:
            continue

        primary_position = _primary_affiliation(lookup_id, player_to_position)
        position_group = _primary_affiliation(
            lookup_id,
            player_to_position,
            category_map=position_categories,
        )

        team_attr[player_id] = str(real_team_id)
        league_attr[player_id] = league
        position_attr[player_id] = str(primary_position)
        position_group_attr[player_id] = str(position_group)
        position_type = position_to_position_type(position_group)
        if position_type is not None:
            position_type_attr[player_id] = position_type
        sex_attr[player_id] = league_to_sex(league)

    return {
        "team": team_attr,
        "league": league_attr,
        "position_group": position_group_attr,
        "position_type": position_type_attr,
        "position": position_attr,
        "sex": sex_attr,
    }

def load_q1_attributes(embedding_type: str, index_path: str,
                       ids: Iterable[int],
                       team_season_meta_path: str | None = None,
                       meta_path: str | None = None,
                       player_to_team_path: str | None = None,
                       player_to_position_path: str | None = None,
                       position_categories_path: str | None = None) -> dict[str, AttributeDict]:
    """
    Load attribute dictionaries for static Q1 embedding audits.

    Currently implemented:
      - team: league, sex
    """
    if embedding_type == "team":
        return load_team_attributes(index_path, ids)

    if embedding_type == "team_season":
        if team_season_meta_path is None:
            raise ValueError(
                "team_season attribute loading requires team_season_meta_path."
            )
        return load_team_season_attributes(index_path, ids, team_season_meta_path)

    if embedding_type == "player":
        missing = [
            name
            for name, value in {
                "meta_path": meta_path,
                "player_to_team_path": player_to_team_path,
                "player_to_position_path": player_to_position_path,
                "position_categories_path": position_categories_path,
            }.items()
            if value is None
        ]
        if missing:
            raise ValueError(
                "player attribute loading requires: " + ", ".join(missing)
            )
        return load_player_attributes(
            index_path,
            ids,
            meta_path,
            player_to_team_path,
            player_to_position_path,
            position_categories_path,
        )
    raise NotImplementedError(f"Q1 attributes are not implemented for {embedding_type!r}.")
