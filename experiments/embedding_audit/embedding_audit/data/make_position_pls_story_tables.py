#!/usr/bin/env python3
"""Make position-focused PLS story tables for paper interpretation.

This module refits the position-type PLS analysis for the fixed_05 and
holdout player embeddings and writes interpretation tables used for Panel D:
class effect sizes, component interpretations, extreme players, finer
position-group structure, and selected labeled-player scores.
"""

from __future__ import annotations

import argparse
import csv
import pickle
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

from embedding_audit.analysis.component_probes import _cohens_d
from embedding_audit.data.load_attributes import load_q1_attributes
from embedding_audit.data.load_embeddings import load_q1_embedding

MODELS = {
    "retrain_curriculum_fixed_05_finetune": "out/retrain_curriculum/fixed_05_finetune/ckpt_best.pt",
    "retrain_curriculum_holdout_finetune": "out/retrain_curriculum/ablations/holdout_finetune/ckpt_best.pt",
}
FAMOUS_PLAYER_IDS = {
    "Haaland": 23616,
    "Lamine Yamal": 316046,
    "Pedri": 30486,
    "Kimmich": 5579,
    "Dimarco": 12255,
    "A. Davies": 12365,
    "Van Dijk": 3669,
    "Alisson": 5547,
    "Courtois": 3509,
}

def parse_args() -> argparse.Namespace:
    """Parse command-line options for the position-type PLS story tables."""
    parser = argparse.ArgumentParser(
        description="Create position-type PLS interpretation and player-extreme tables."
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("out/embedding_audit_figures/position_pls_story_tables"),
    )
    parser.add_argument(
        "--meta_path",
        type=Path,
        default=Path(
            "data/processed_fused/meta_statsbomb_entity_active_spatial.pkl"
        ),
    )
    parser.add_argument(
        "--index_path",
        type=Path,
        default=Path(
            "data/processed_fused/statsbomb_entity_active_spatial_index.json"
        ),
    )
    parser.add_argument(
        "--player_to_team_path",
        type=Path,
        default=Path(
            "experiments/embedding_audit/data/player_to_team.pkl"
        ),
    )
    parser.add_argument(
        "--player_to_position_path",
        type=Path,
        default=Path(
            "experiments/embedding_audit/data/player_to_position.pkl"
        ),
    )
    parser.add_argument(
        "--position_categories_path",
        type=Path,
        default=Path(
            "experiments/embedding_audit/data/position_categories.pkl"
        ),
    )
    parser.add_argument("--max_pls_components", type=int, default=10)
    parser.add_argument("--n_extreme_players", type=int, default=15)
    return parser.parse_args()

def load_pickle(path: Path) -> Any:
    """Load a pickle file from disk."""
    with path.open("rb") as f:
        return pickle.load(f)

def parse_player_names(meta_path: Path) -> dict[int, str]:
    """Return readable player names keyed by StatsBomb player id."""
    meta = load_pickle(meta_path)
    names = {}
    for token in meta["players"]["token_to_id"]:
        raw_id = token.split(":", 1)[0]
        try:
            player_id = int(raw_id)
        except ValueError:
            continue
        raw_name = token.split(":", 1)[1] if ":" in token else token
        names[player_id] = format_name(raw_name)
    return names

def format_name(raw_name: str) -> str:
    """Convert metadata tokens such as first_last into display names."""
    return " ".join(part.capitalize() for part in raw_name.replace("_", " ").split())

def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    """Write a list of row dictionaries to a CSV with a fixed column order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

def component_sort_key(component_name: str) -> tuple[int, str]:
    """Sort component names numerically, so PLS10 follows PLS9."""
    match = re.search(r"(\d+)$", component_name)
    return (int(match.group(1)) if match else 10**9, component_name)

def fit_position_type_pls(
    checkpoint_path: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Load player embeddings and fit supervised PLS directions for position type."""
    embeddings = load_q1_embedding("player", checkpoint_path, args.meta_path)
    attrs = load_q1_attributes(
        "player",
        str(args.index_path),
        embeddings.keys(),
        meta_path=str(args.meta_path),
        player_to_team_path=str(args.player_to_team_path),
        player_to_position_path=str(args.player_to_position_path),
        position_categories_path=str(args.position_categories_path),
    )

    ids = sorted(set(embeddings) & set(attrs["position_type"]) & set(attrs["position_group"]))
    labels = [attrs["position_type"][player_id] for player_id in ids]
    label_encoder = LabelEncoder()
    y_int = label_encoder.fit_transform(labels)
    class_names = list(label_encoder.classes_)

    X = np.stack([embeddings[player_id] for player_id in ids], axis=0).astype(np.float64)
    X_scaled = StandardScaler().fit_transform(X)
    Y = OneHotEncoder(
        sparse_output=False,
        categories=[np.arange(len(class_names))],
    ).fit_transform(y_int.reshape(-1, 1))
    n_components = min(
        args.max_pls_components,
        X_scaled.shape[1],
        len(ids) - 1,
        len(class_names) - 1,
    )
    pls = PLSRegression(n_components=n_components, scale=False)
    pls.fit(X_scaled, Y)
    coords = pls.transform(X_scaled)

    return {
        "ids": ids,
        "attrs": attrs,
        "class_names": class_names,
        "y_int": y_int,
        "coords": coords,
    }

def class_effect_rows(model_name: str, fit: dict[str, Any]) -> list[dict[str, Any]]:
    """Compute Cohen's d for each position type on each PLS component."""
    rows = []
    coords = fit["coords"]
    y_int = fit["y_int"]
    for component_idx in range(coords.shape[1]):
        scores = coords[:, component_idx]
        component_name = f"PLS{component_idx + 1}"
        for class_idx, class_name in enumerate(fit["class_names"]):
            class_scores = scores[y_int == class_idx]
            rest_scores = scores[y_int != class_idx]
            effect_size = _cohens_d(class_scores, rest_scores)
            rows.append(
                {
                    "model_name": model_name,
                    "component": component_name,
                    "class_name": class_name,
                    "class_count": int(len(class_scores)),
                    "effect_size": effect_size,
                    "abs_effect_size": abs(effect_size),
                    "class_mean": float(np.mean(class_scores)),
                    "rest_mean": float(np.mean(rest_scores)),
                }
            )
    return rows

def interpretation_for_component(component_rows: pd.DataFrame) -> str:
    """Assign a short soccer-readable interpretation from class effect sizes."""
    strongest = component_rows.sort_values("abs_effect_size", ascending=False).iloc[0]
    effects = {
        row.class_name: float(row.effect_size)
        for row in component_rows.itertuples(index=False)
    }
    strongest_class = str(strongest["class_name"])

    if strongest_class == "goalkeeper" and abs(float(strongest["effect_size"])) >= 1.5:
        return "goalkeeper-specific direction"
    if effects.get("attacker", 0.0) > 1.0 and effects.get("defender", 0.0) < -0.8:
        return "attack-versus-defense role continuum"
    if effects.get("attacker", 0.0) < -1.0 and effects.get("defender", 0.0) > 0.8:
        return "defense-versus-attack role continuum"
    if abs(effects.get("midfielder", 0.0)) >= 0.9:
        side = "negative" if effects.get("midfielder", 0.0) < 0 else "positive"
        return f"midfielder-separating direction ({side} midfielder side)"
    return (
        f"{strongest_class}-separating direction; inspect player extremes for "
        "soccer interpretation"
    )

def interpretation_rows(model_name: str, effect_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Summarize strongest positive, negative, and absolute effects per component."""
    df = pd.DataFrame(effect_rows)
    rows = []
    for component_name, component_rows in df.groupby("component", sort=False):
        component_rows = component_rows.copy()
        strongest_positive = component_rows.sort_values("effect_size", ascending=False).iloc[0]
        strongest_negative = component_rows.sort_values("effect_size", ascending=True).iloc[0]
        strongest_abs = component_rows.sort_values("abs_effect_size", ascending=False).iloc[0]
        rows.append(
            {
                "model_name": model_name,
                "component": component_name,
                "strongest_positive_class": strongest_positive["class_name"],
                "strongest_positive_effect_size": strongest_positive["effect_size"],
                "strongest_negative_class": strongest_negative["class_name"],
                "strongest_negative_effect_size": strongest_negative["effect_size"],
                "largest_abs_class": strongest_abs["class_name"],
                "largest_abs_effect_size": strongest_abs["effect_size"],
                "interpretation": interpretation_for_component(component_rows),
            }
        )
    return sorted(rows, key=lambda row: component_sort_key(row["component"]))

def extreme_player_rows(
    model_name: str,
    fit: dict[str, Any],
    player_names: dict[int, str],
    n_extreme_players: int,
) -> list[dict[str, Any]]:
    """List players with the largest positive and negative scores per PLS component."""
    rows = []
    coords = fit["coords"]
    attrs = fit["attrs"]
    ids = fit["ids"]
    for component_idx in range(coords.shape[1]):
        component_name = f"PLS{component_idx + 1}"
        scores = coords[:, component_idx]
        orders = {
            "positive": np.argsort(-scores)[:n_extreme_players],
            "negative": np.argsort(scores)[:n_extreme_players],
        }
        for side, order in orders.items():
            for rank, row_idx in enumerate(order, start=1):
                player_id = ids[int(row_idx)]
                rows.append(
                    {
                        "model_name": model_name,
                        "component": component_name,
                        "side": side,
                        "rank": rank,
                        "player_id": player_id,
                        "player_name": player_names.get(player_id, str(player_id)),
                        "position_type": attrs["position_type"].get(player_id, ""),
                        "position_group": attrs["position_group"].get(player_id, ""),
                        "component_score": float(scores[row_idx]),
                    }
                )
    return rows

def position_group_on_axis_rows(model_name: str, fit: dict[str, Any]) -> list[dict[str, Any]]:
    """Project finer position groups onto the broad position-type PLS axes."""
    rows = []
    coords = fit["coords"]
    attrs = fit["attrs"]
    ids = fit["ids"]
    position_groups = np.array([attrs["position_group"][player_id] for player_id in ids])
    for component_idx in range(coords.shape[1]):
        scores = coords[:, component_idx]
        component_name = f"PLS{component_idx + 1}"
        for position_group in sorted(set(position_groups)):
            mask = position_groups == position_group
            group_scores = scores[mask]
            rest_scores = scores[~mask]
            effect_size = _cohens_d(group_scores, rest_scores)
            rows.append(
                {
                    "model_name": model_name,
                    "component": component_name,
                    "position_group": position_group,
                    "position_type": attrs["position_type"].get(ids[int(np.where(mask)[0][0])], ""),
                    "class_count": int(mask.sum()),
                    "mean_score": float(np.mean(group_scores)),
                    "effect_size_vs_rest": effect_size,
                    "abs_effect_size_vs_rest": abs(effect_size),
                }
            )
    return rows

def labeled_player_rows(
    model_name: str,
    fit: dict[str, Any],
    player_names: dict[int, str],
) -> list[dict[str, Any]]:
    """Record PLS scores for selected named players used in figure interpretation."""
    rows = []
    id_to_index = {player_id: index for index, player_id in enumerate(fit["ids"])}
    attrs = fit["attrs"]
    for label, player_id in FAMOUS_PLAYER_IDS.items():
        if player_id not in id_to_index:
            continue
        row_idx = id_to_index[player_id]
        row = {
            "model_name": model_name,
            "label": label,
            "player_id": player_id,
            "player_name": player_names.get(player_id, str(player_id)),
            "position_type": attrs["position_type"].get(player_id, ""),
            "position_group": attrs["position_group"].get(player_id, ""),
        }
        for component_idx in range(fit["coords"].shape[1]):
            row[f"PLS{component_idx + 1}_score"] = float(fit["coords"][row_idx, component_idx])
        rows.append(row)
    return rows

def main() -> None:
    """Generate all position-type PLS story tables for the configured models."""
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    player_names = parse_player_names(args.meta_path)

    all_interpretations = []
    all_effects = []
    all_extremes = []
    all_group_rows = []
    all_labeled_rows = []

    for model_name, checkpoint_path in MODELS.items():
        print(f"processing {model_name}")
        fit = fit_position_type_pls(Path(checkpoint_path), args)
        effects = class_effect_rows(model_name, fit)
        all_effects.extend(effects)
        all_interpretations.extend(interpretation_rows(model_name, effects))
        all_extremes.extend(
            extreme_player_rows(model_name, fit, player_names, args.n_extreme_players)
        )
        all_group_rows.extend(position_group_on_axis_rows(model_name, fit))
        all_labeled_rows.extend(labeled_player_rows(model_name, fit, player_names))

    write_csv(
        args.output_dir / "position_type_component_interpretations.csv",
        all_interpretations,
        [
            "model_name",
            "component",
            "strongest_positive_class",
            "strongest_positive_effect_size",
            "strongest_negative_class",
            "strongest_negative_effect_size",
            "largest_abs_class",
            "largest_abs_effect_size",
            "interpretation",
        ],
    )
    write_csv(
        args.output_dir / "position_type_class_effect_matrix_long.csv",
        all_effects,
        [
            "model_name",
            "component",
            "class_name",
            "class_count",
            "effect_size",
            "abs_effect_size",
            "class_mean",
            "rest_mean",
        ],
    )
    write_csv(
        args.output_dir / "position_type_component_extreme_players.csv",
        all_extremes,
        [
            "model_name",
            "component",
            "side",
            "rank",
            "player_id",
            "player_name",
            "position_type",
            "position_group",
            "component_score",
        ],
    )
    write_csv(
        args.output_dir / "position_group_on_position_type_pls_axes.csv",
        all_group_rows,
        [
            "model_name",
            "component",
            "position_group",
            "position_type",
            "class_count",
            "mean_score",
            "effect_size_vs_rest",
            "abs_effect_size_vs_rest",
        ],
    )
    labeled_columns = [
        "model_name",
        "label",
        "player_id",
        "player_name",
        "position_type",
        "position_group",
        "PLS1_score",
        "PLS2_score",
        "PLS3_score",
    ]
    write_csv(
        args.output_dir / "labeled_players_position_type_pls_scores.csv",
        all_labeled_rows,
        labeled_columns,
    )
    print(f"wrote outputs to {args.output_dir}")

if __name__ == "__main__":
    main()
