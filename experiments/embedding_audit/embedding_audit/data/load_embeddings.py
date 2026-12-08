"""Load static embedding tables from trained model checkpoints.

These helpers map model checkpoint embedding rows back to the StatsBomb entity
ids used by the audit analyses. They are used by the general audit pipeline,
PLS table generation, and paper UMAP figure scripts.
"""

from pathlib import Path
import pickle
from typing import Any
import numpy as np
import torch

EmbeddingDict = dict[int, np.ndarray]

def load_checkpoint(checkpoint_path: str) -> dict[str, Any]:
    """
    Load a model checkpoint from disk.

    Q1 uses static embedding tables stored under ckpt["model"]
    some of these are: "team_embed.weight", "team_season_embed.weight", and "player_embed.weight".
    :param checkpoint_path: Path to checkpoint file
    :return: Dictionary of embeddings from that file
    """
    return torch.load(checkpoint_path, map_location="cpu", weights_only=False)

def load_meta(meta_path: str) -> dict[str, Any]:
    """
    Load a pickle metadata file

    :param meta_path: Path to metadata file
    :return: Dictionary of metadata from that file
    """
    with open(meta_path, "rb") as f:
        return pickle.load(f)

def _get_weight(ckpt: dict[str, Any], weight_key: str) -> torch.Tensor:
    """
    Return one static embedding table from ckpt['model'] with a clear error.

    :param ckpt: Dictionary of embeddings from that file
    :param weight_key: Specific embedding type to get weight matrix from
    :return: Static embedding matrix
    """

    try:
        return ckpt["model"][weight_key]
    # if the key is not found, tell user and store that as the new error description
    except KeyError as err:
        raise KeyError(
            f"Checkpoint does not contain {weight_key!r}. "
        ) from err

def _tensor_to_numpy(weight: torch.Tensor) -> np.ndarray:
    """
    Convert a full embedding matrix into a detached CPU numpy matrix so it can be used.

    :param weight: Static embedding matrix
    :return: Detached CPU numpy matrix
    """
    return weight.detach().cpu().numpy()

def _parse_id_from_token(token: str) -> int | None:
    """
    Parse the integer entity id from tokens like '749:tottenham_hotspur_women'
    or from a plain integer-like token.
    Split on the : and take the first value

    :param token: Token to parse
    :return: Integer entity id
    """
    raw_id = token.split(":", 1)[0]
    try:
        return int(raw_id)
    except ValueError:
        return None

def load_team_embeddings(checkpoint_path: str, meta_path: str) -> EmbeddingDict:
    """
    Return static team embeddings as {team_id: embedding_vector}.

    The team id is parsed from meta["teams"]["token_to_id"] tokens such as
    "749:tottenham_hotspur_women". Special/non-entity tokens are skipped.
    """

    # Run function to get the .pt checkpoint loaded into memory as a dictionary object
    ckpt = load_checkpoint(checkpoint_path)

    # Run function to load and convert the metadata pickle file to a dictionary object
    meta = load_meta(meta_path)

    # get the static embedding matrix from its key from the checkpoint dictionary
    # then convert it to a numpy matrix
    team_weight = _tensor_to_numpy(_get_weight(ckpt, "team_embed.weight"))

    # get the token to id value component of the metadata dict of dict of dict object
    team_token_to_id = meta["teams"]["token_to_id"]

    # loop through each value of the token to id dict gathered above and parse the key column
    # use this key's first value, if there, to be the key for the team_embeds dictionary, and match it
    # with the same order of index that the embedding dictionary had
    team_embeds: EmbeddingDict = {}
    for token, index in team_token_to_id.items():
        team_id = _parse_id_from_token(token)
        if team_id is None:
            continue
        if index >= len(team_weight):
            continue

        team_embeds[team_id] = team_weight[index].copy()

    return team_embeds

def load_player_embeddings(checkpoint_path: str, meta_path: str) -> EmbeddingDict:
    """
    Return static player embeddings as {player_id: embedding_vector}.

    The player id is parsed from meta["players"]["token_to_id"] tokens such as
    "23616:erling_haaland". Special/non-entity tokens are skipped.
    """
    ckpt = load_checkpoint(checkpoint_path)
    meta = load_meta(meta_path)

    player_weight = _tensor_to_numpy(_get_weight(ckpt, "player_embed.weight"))
    player_token_to_id = meta["players"]["token_to_id"]

    player_embeds: EmbeddingDict = {}
    for token, index in player_token_to_id.items():
        player_id = _parse_id_from_token(token)
        if player_id is None:
            continue
        if index >= len(player_weight):
            continue

        player_embeds[player_id] = player_weight[index].copy()

    return player_embeds

def load_team_season_mapping(team_season_meta_path: str) -> dict[str, Any]:
    """
    Load the team-season mapping pickle used to map rows to team-season ids.
    """
    with open(team_season_meta_path, "rb") as f:
        return pickle.load(f)

def load_team_season_embeddings(
    checkpoint_path: str,
    team_season_meta_path: str,
) -> EmbeddingDict:
    """
    Return static team-season embeddings as {team_season_id: embedding_vector}.

    The team-season mapping has one row per embedding row. Special rows such as
    '<UNK>' and 'game' are skipped, as are all-zero uninitialised embeddings.
    """
    ckpt = load_checkpoint(checkpoint_path)
    team_season_mapping = load_team_season_mapping(team_season_meta_path)

    team_season_weight = _tensor_to_numpy(_get_weight(ckpt, "team_season_embed.weight"))

    team_season_embeds: EmbeddingDict = {}
    for row_idx, row in enumerate(team_season_mapping["rows"]):
        if row.get("team_token") in ("<UNK>", "game"):
            continue
        if row_idx >= len(team_season_weight):
            continue
        if not np.any(team_season_weight[row_idx]):
            continue

        team_season_id = int(row["team_season_id"])
        team_season_embeds[team_season_id] = team_season_weight[row_idx].copy()

    return team_season_embeds

def load_q1_embedding(embedding_type: str,
                      checkpoint_path: Path,
                      meta_path: Path,
                      team_season_meta_path: Path | None = None) -> dict[int, np.ndarray]:
    """
    Load one static embedding dictionary for Q1.
    """
    if embedding_type == "team":
        return load_team_embeddings(str(checkpoint_path), str(meta_path))

    if embedding_type == "team_season":
        if team_season_meta_path is None:
            raise ValueError(
                "team_season embedding loading requires team_season_meta_path."
            )
        return load_team_season_embeddings(str(checkpoint_path), str(team_season_meta_path))

    if embedding_type == "player":
        return load_player_embeddings(str(checkpoint_path), str(meta_path))

    raise NotImplementedError(f"Q1 embedding loading is not implemented for {embedding_type!r}.")
