"""
Paper-ready UMAP plotting helpers for static embedding audits.
"""

from pathlib import Path
import pickle
import unicodedata
from typing import Optional

from matplotlib import patches as mpatches
from matplotlib import patheffects as path_effects
from matplotlib import pyplot as plt
import numpy as np

AttributeDict = dict[int, str]
EmbeddingDict = dict[int, np.ndarray]
Color = str | tuple[float, float, float, float]

PAPER_RC_PARAMS = {
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
}

SEX_ORDER = ["men", "women"]
SEX_COLORS = {
    "men": "#0072B2",
    "women": "#CC79A7",
}

POSITION_TYPE_ORDER = ["attacker", "midfielder", "defender", "goalkeeper"]
POSITION_TYPE_COLORS = {
    "attacker": "#D55E00",
    "midfielder": "#E69F00",
    "defender": "#009E73",
    "goalkeeper": "#0072B2",
}

POSITION_GROUP_ORDER = [
    "forward",
    "winger",
    "attacking_mid",
    "wide_mid",
    "central_mid",
    "defensive_mid",
    "wing_back",
    "fullback",
    "centre_back",
    "goalkeeper",
]
POSITION_GROUP_COLORS = {
    "forward": "#D55E00",
    "winger": "#CC79A7",
    "attacking_mid": "#E69F00",
    "wide_mid": "#F0E442",
    "central_mid": "#56B4E9",
    "defensive_mid": "#0072B2",
    "wing_back": "#009E73",
    "fullback": "#00A087",
    "centre_back": "#999999",
    "goalkeeper": "#000000",
}

EURO_LEAGUE_NAME = "Europe - UEFA Euro"
EURO_NATIONAL_TEAM_LABELS = {
    "england": "England",
    "germany": "Germany",
    "italy": "Italy",
    "spain": "Spain",
}
POINT_LABEL_OFFSETS = {
    "England": (-24, 0),
    "Germany": (10, 0),
    "Italy": (-18, 10),
    "Spain": (-14, -14),
    "Haaland": (5, -14),
    "Lamine Yamal": (8, -8),
    "Pedri": (8, -8),
    "Kimmich": (-8, 14),
    "Dimarco": (-10, 16),
    "A. Davies": (5, 1),
    "Van Dijk": (8, -11),
    "Alisson": (10, 10),
    "Courtois": (-14, -12),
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

def _ordered_labels(labels: list[str], preferred_order: Optional[list[str]] = None) -> list[str]:
    """
    Return labels in a stable, readable order.

    :param labels: Attribute labels present in the plot.
    :param preferred_order: Optional labels to place first.
    :return: Ordered unique labels.
    """
    unique = sorted(set(labels))
    if preferred_order is None:
        return unique

    preferred = [label for label in preferred_order if label in unique]
    remaining = [label for label in unique if label not in preferred]
    return preferred + remaining

def _default_order_and_colors(attribute_name: str | None) -> tuple[Optional[list[str]], Optional[dict[str, str]]]:
    """
    Return preferred label order and colors for known paper attributes.

    :param attribute_name: Name of the plotted attribute.
    :return: Preferred label order and fixed color map.
    """
    if attribute_name == "sex":
        return SEX_ORDER, SEX_COLORS
    if attribute_name == "position_group":
        return POSITION_GROUP_ORDER, POSITION_GROUP_COLORS
    if attribute_name == "position_type":
        return POSITION_TYPE_ORDER, POSITION_TYPE_COLORS
    return None, None

def _color_map_for_labels(
    labels: list[str],
    preferred_order: Optional[list[str]] = None,
    fixed_colors: Optional[dict[str, str]] = None,
) -> tuple[dict[str, Color], list[str]]:
    """
    Build a color map for categorical UMAP labels.

    :param labels: Attribute labels present in the plot.
    :param preferred_order: Optional labels to place first.
    :param fixed_colors: Optional manually selected colors.
    :return: Color map and ordered labels.
    """
    ordered = _ordered_labels(labels, preferred_order)
    if fixed_colors is not None and all(label in fixed_colors for label in ordered):
        return {label: fixed_colors[label] for label in ordered}, ordered

    cmap = plt.colormaps.get_cmap("tab20").resampled(max(len(ordered), 1))
    return {label: cmap(index) for index, label in enumerate(ordered)}, ordered

def _legend_columns(attribute_name: str | None, n_labels: int) -> int:
    """
    Choose a compact legend layout for known UMAP panels.

    :param attribute_name: Name of the plotted attribute.
    :param n_labels: Number of legend labels.
    :return: Number of legend columns.
    """
    if attribute_name == "league":
        return 1
    if attribute_name == "position_group":
        return 2
    if attribute_name == "position_type":
        return 4
    return min(2, max(1, n_labels))

def _figure_size(attribute_name: str | None) -> tuple[float, float]:
    """
    Return a paper-panel figure size for the plotted attribute.

    :param attribute_name: Name of the plotted attribute.
    :return: Figure size in inches.
    """
    if attribute_name == "league":
        return 5.6, 3.2
    return 3.35, 3.0

def _legend_kwargs(attribute_name: str | None, legend_columns: int) -> dict:
    """
    Return legend placement settings for the plotted attribute.

    :param attribute_name: Name of the plotted attribute.
    :param legend_columns: Number of legend columns.
    :return: Matplotlib legend keyword arguments.
    """
    base_kwargs = {
        "ncol": legend_columns,
        "frameon": False,
        "handlelength": 0.9,
        "columnspacing": 0.9,
        "handletextpad": 0.4,
    }
    if attribute_name == "league":
        return {
            **base_kwargs,
            "loc": "center left",
            "bbox_to_anchor": (1.02, 0.5),
        }
    return {
        **base_kwargs,
        "loc": "upper center",
        "bbox_to_anchor": (0.5, -0.08),
    }

def _format_label(label: str) -> str:
    """
    Return a readable legend label.

    :param label: Raw attribute label.
    :return: Display label.
    """
    return label.replace("_", " ")

def _load_meta(meta_path: Path) -> dict:
    """
    Load model metadata for paper annotation helpers.

    :param meta_path: Path to metadata pickle.
    :return: Metadata dictionary.
    """
    with open(meta_path, "rb") as f:
        return pickle.load(f)

def _parse_id_from_token(token: str) -> int | None:
    """
    Parse an integer entity id from a metadata token.

    :param token: Metadata token such as 1:england.
    :return: Integer entity id, or None for non-entity tokens.
    """
    raw_id = token.split(":", 1)[0]
    try:
        return int(raw_id)
    except ValueError:
        return None

def _entity_id_to_name(meta_path: Path, entity_key: str) -> dict[int, str]:
    """
    Build a real entity id to token-name mapping.

    :param meta_path: Path to metadata pickle.
    :param entity_key: Metadata entity key, such as teams or players.
    :return: Dictionary mapping entity ids to token names.
    """
    meta = _load_meta(meta_path)
    entity_names = {}
    for token in meta[entity_key]["token_to_id"]:
        entity_id = _parse_id_from_token(token)
        if entity_id is None:
            continue
        entity_names[entity_id] = token.split(":", 1)[1] if ":" in token else token
    return entity_names

def _normalize_team_name(team_name: str) -> str:
    """
    Normalize a team token name for national-team matching.

    :param team_name: Raw team token name.
    :return: Normalized lowercase token name.
    """
    normalized = unicodedata.normalize("NFKD", team_name)
    ascii_name = normalized.encode("ascii", "ignore").decode("ascii")
    return ascii_name.strip().lower().replace("-", "_").replace(" ", "_")

def build_paper_umap_point_labels(
    embedding_type: str,
    attribute: str,
    attributes_dicts: dict[str, AttributeDict],
    meta_path: Path,
    label_euro_national_teams: bool = False,
) -> dict[int, str]:
    """
    Build optional point labels for paper UMAP panels.

    :param embedding_type: Current embedding type.
    :param attribute: Current plotted attribute.
    :param attributes_dicts: Loaded Q1 attributes.
    :param meta_path: Path to metadata pickle.
    :param label_euro_national_teams: Whether to label selected Euro national teams.
    :return: Dictionary mapping ids to display labels.
    """
    if not label_euro_national_teams:
        return {}
    if embedding_type != "team" or attribute != "league":
        return {}

    league_attr = attributes_dicts.get("league", {})
    team_names = _entity_id_to_name(meta_path, "teams")
    point_labels = {}

    for team_id, league in league_attr.items():
        if league != EURO_LEAGUE_NAME or team_id not in team_names:
            continue

        team_name = team_names[team_id]
        normalized_name = _normalize_team_name(team_name)
        for country_key, country_label in EURO_NATIONAL_TEAM_LABELS.items():
            if normalized_name == country_key or normalized_name.startswith(f"{country_key}_"):
                point_labels[team_id] = country_label
                break

    return point_labels

def build_famous_player_point_labels(
    embedding_type: str,
    attribute: str,
    attr_dict: AttributeDict,
    meta_path: Path,
    label_famous_players: bool = False,
) -> dict[int, str]:
    """
    Build optional famous-player labels for the broad position-type paper UMAP.

    :param embedding_type: Current embedding type.
    :param attribute: Current plotted attribute.
    :param attr_dict: Current plotted attribute dictionary.
    :param meta_path: Path to metadata pickle.
    :param label_famous_players: Whether to label selected famous players.
    :return: Dictionary mapping player ids to display labels.
    """
    if not label_famous_players:
        return {}
    if embedding_type != "player" or attribute != "position_type":
        return {}

    return {
        player_id: display_label
        for display_label, player_id in FAMOUS_PLAYER_IDS.items()
        if player_id in attr_dict
    }

def _annotate_points(
    ax,
    xs: np.ndarray,
    ys: np.ndarray,
    ids: list[int],
    point_labels: dict[int, str],
) -> None:
    """
    Draw selected point labels with a white outline for readability.

    :param ax: Matplotlib axes to annotate.
    :param xs: X coordinates in id order.
    :param ys: Y coordinates in id order.
    :param ids: Ordered ids matching coordinates.
    :param point_labels: Dictionary mapping ids to display labels.
    """
    x_midpoint = float(np.median(xs))
    for item_id, x_coord, y_coord in zip(ids, xs, ys):
        if item_id not in point_labels:
            continue
        label = point_labels[item_id]
        x_offset, y_offset = POINT_LABEL_OFFSETS.get(
            label,
            (-64, 14) if x_coord > x_midpoint else (14, 14),
        )
        horizontal_alignment = "right" if x_offset < 0 else "left"
        text = ax.annotate(
            label,
            xy=(x_coord, y_coord),
            xytext=(x_offset, y_offset),
            textcoords="offset points",
            fontsize=7,
            fontweight="bold",
            color="#111111",
            ha=horizontal_alignment,
            va="center",
            zorder=4,
            bbox={
                "boxstyle": "round,pad=0.12",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.78,
            },
            arrowprops={
                "arrowstyle": "-",
                "color": "#333333",
                "linewidth": 0.7,
                "shrinkA": 0,
                "shrinkB": 2,
            },
        )
        text.set_path_effects(
            [
                path_effects.Stroke(linewidth=2.0, foreground="white"),
                path_effects.Normal(),
            ]
        )

def sample_umap_embeddings(
    embeds_dict: EmbeddingDict,
    attr_dict: AttributeDict,
    sample_size: int | None = None,
    random_state: int = 1337,
    required_ids: set[int] | None = None,
) -> tuple[EmbeddingDict, AttributeDict]:
    """
    Randomly sample aligned embeddings for paper UMAP plotting only.

    :param embeds_dict: Full embedding dictionary keyed by id.
    :param attr_dict: Full attribute dictionary keyed by id.
    :param sample_size: Number of items to sample. If None, keep all items.
    :param random_state: Random seed for reproducible sampling.
    :param required_ids: IDs to force into the sample when present.
    :return: Sampled embedding and attribute dictionaries.
    """
    shared_ids = sorted(set(embeds_dict) & set(attr_dict))
    if sample_size is not None and sample_size < 1:
        raise ValueError("sample_size must be a positive integer or None.")
    if sample_size is None or sample_size >= len(shared_ids):
        return (
            {item_id: embeds_dict[item_id] for item_id in shared_ids},
            {item_id: attr_dict[item_id] for item_id in shared_ids},
        )

    rng = np.random.default_rng(random_state)
    required = sorted((required_ids or set()) & set(shared_ids))
    n_random = max(sample_size - len(required), 0)
    candidates = [item_id for item_id in shared_ids if item_id not in required]
    random_ids = rng.choice(candidates, size=n_random, replace=False).tolist()
    sampled_ids = sorted(required + random_ids)
    return (
        {item_id: embeds_dict[item_id] for item_id in sampled_ids},
        {item_id: attr_dict[item_id] for item_id in sampled_ids},
    )

def plot_paper_umap(
    umap_coords: np.ndarray,
    ids: list[int],
    attribute_dict: AttributeDict,
    title: str = "UMAP",
    components: tuple[int, int] = (0, 1),
    attribute_name: str | None = None,
    figsize: tuple[float, float] | None = None,
    point_size: float | None = None,
    alpha: float | None = None,
    legend_columns: int | None = None,
    point_labels: dict[int, str] | None = None,
):
    """
    Plot UMAP coordinates as a publication-oriented categorical scatter plot.

    :param umap_coords: UMAP coordinate matrix.
    :param ids: Ordered ids matching UMAP coordinate rows.
    :param attribute_dict: Dictionary mapping ids to attribute labels.
    :param title: Figure title.
    :param components: Two UMAP dimensions to plot.
    :param attribute_name: Optional attribute name for color and legend defaults.
    :param figsize: Optional figure size in inches.
    :param point_size: Optional scatter point size.
    :param alpha: Optional scatter point transparency.
    :param legend_columns: Optional number of legend columns.
    :param point_labels: Optional id-to-label dictionary for selected annotations.
    :return: Matplotlib figure.
    """
    comp_x, comp_y = components
    xs = umap_coords[:, comp_x]
    ys = umap_coords[:, comp_y]
    labels = [attribute_dict.get(item_id) for item_id in ids]
    present_labels = [label for label in labels if label is not None]
    preferred_order, fixed_colors = _default_order_and_colors(attribute_name)
    color_map, ordered_labels = _color_map_for_labels(
        present_labels,
        preferred_order=preferred_order,
        fixed_colors=fixed_colors,
    )

    if point_size is None:
        point_size = 5.0 if len(ids) > 1000 else 18.0
    if alpha is None:
        alpha = 0.55 if len(ids) > 1000 else 0.85
    if legend_columns is None:
        legend_columns = _legend_columns(attribute_name, len(ordered_labels))
    if figsize is None:
        figsize = _figure_size(attribute_name)

    with plt.rc_context(PAPER_RC_PARAMS):
        fig, ax = plt.subplots(figsize=figsize)

        missing_mask = np.array([label is None for label in labels])
        if missing_mask.any():
            ax.scatter(
                xs[missing_mask],
                ys[missing_mask],
                c="#d0d0d0",
                s=point_size,
                alpha=0.25,
                linewidths=0,
                rasterized=True,
                zorder=1,
            )

        for label in ordered_labels:
            mask = np.array([item_label == label for item_label in labels])
            if not mask.any():
                continue
            ax.scatter(
                xs[mask],
                ys[mask],
                c=[color_map[label]],
                s=point_size,
                alpha=alpha,
                linewidths=0,
                rasterized=True,
                zorder=2,
            )

        if point_labels:
            _annotate_points(ax, xs, ys, ids, point_labels)

        handles = [
            mpatches.Patch(color=color_map[label], label=_format_label(label))
            for label in ordered_labels
        ]
        ax.legend(
            handles=handles,
            **_legend_kwargs(attribute_name, legend_columns),
        )

        ax.set_title(title, pad=6)
        ax.set_xlabel(f"UMAP {comp_x + 1}")
        ax.set_ylabel(f"UMAP {comp_y + 1}")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.tick_params(length=0)
        ax.margins(0.04)
        fig.tight_layout()
        return fig

def save_paper_figure(
    fig,
    output_base: Path,
    formats: tuple[str, ...] = ("svg",),
) -> dict[str, Path]:
    """
    Save a paper figure with tight bounds and consistent export settings.

    :param fig: Matplotlib figure.
    :param output_base: Output path without extension.
    :param formats: Output file formats.
    :return: Dictionary mapping format names to written paths.
    """
    output_base.parent.mkdir(parents=True, exist_ok=True)
    written = {}
    for file_format in formats:
        output_path = output_base.with_suffix(f".{file_format}")
        fig.savefig(output_path, bbox_inches="tight", pad_inches=0.02)
        written[file_format] = output_path
    return written
