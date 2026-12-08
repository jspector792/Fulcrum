"""
Command line entry point for static Q1 embedding audits.

Q1 asks which attributes are recoverable from static embedding dictionaries.
"""

import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from embedding_audit.configs.q1_configs import get_q1_config
from embedding_audit.analysis.component_probes import pca_component_class_probe, pls_component_class_probe
from embedding_audit.analysis.paper_umap import (
    FAMOUS_PLAYER_IDS,
    build_famous_player_point_labels,
    build_paper_umap_point_labels,
    plot_paper_umap,
    sample_umap_embeddings,
    save_paper_figure,
)
from embedding_audit.data.load_attributes import load_q1_attributes
from embedding_audit.data.load_embeddings import load_q1_embedding
from embedding_audit.analysis.static_q1 import (
    align_static_audit_data,
    block_coherence,
    cos_sim_mat,
    logistic_permutation_probe,
    logistic_probe,
    plot_heatmap,
    plot_logistic_axis,
    plot_umap,
    umap_embed,
)

def get_cli_args() -> argparse.Namespace:
    """
    Return parsed CLI arguments for the Q1 static embedding audit.
    """
    parser = argparse.ArgumentParser(
        description="Run static Q1 embedding audits for id -> vector embeddings."
    )
    parser.add_argument(
        "-e",
        "--embedding_type",
        type=str,
        default="team",
        help="Embedding type to audit"
    )
    parser.add_argument(
        "--checkpoint_path",
        type=Path,
        required=True,
        help="Path to the model checkpoint containing static embedding weights.",
    )
    parser.add_argument(
        "--meta_path",
        type=Path,
        required=True,
        help="Path to the metadata pickle used to map embedding rows to ids.",
    )
    parser.add_argument(
        "--index_path",
        type=Path,
        required=True,
        help="Path to the processed StatsBomb index JSON used to load attributes.",
    )
    parser.add_argument(
        "--team_season_meta_path",
        type=Path,
        default=None,
        help="Path to the team-season mapping pickle. Required for team_season embeddings.",
    )
    parser.add_argument(
        "--player_to_team_path",
        type=Path,
        default=None,
        help="Path to player-to-team affiliation pickle. Required for player attributes.",
    )
    parser.add_argument(
        "--player_to_position_path",
        type=Path,
        default=None,
        help="Path to player-to-position affiliation pickle. Required for player attributes.",
    )
    parser.add_argument(
        "--position_categories_path",
        type=Path,
        default=None,
        help="Path to position category mapping pickle. Required for player attributes.",
    )
    parser.add_argument(
        "-a",
        "--attributes",
        nargs="+",
        default=None,
        help="Attributes to audit. Defaults to all attributes available for the embedding type.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("outputs"),
        help="Base output directory.",
    )
    parser.add_argument(
        "--run_name",
        type=str,
        default="default",
        help="Name for this Q1 run under output-dir/q1/.",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default=None,
        help="Readable model name to store in the summary CSV.",
    )
    parser.add_argument(
        "--ablation_name",
        type=str,
        default=None,
        help="Readable ablation name to store in the summary CSV.",
    )
    parser.add_argument(
        "--component_n_permutations",
        type=int,
        default=100,
        help="Number of label shuffles for the PLS component probe.",
    )
    parser.add_argument(
        "--component_max_pca_components",
        type=int,
        default=10,
        help="Maximum PCA components to test in the component probe.",
    )
    parser.add_argument(
        "--component_max_pls_components",
        type=int,
        default=10,
        help="Maximum PLS components to test in the component probe.",
    )
    parser.add_argument(
        "--component_alpha",
        type=float,
        default=0.05,
        help="FDR alpha for PCA/PLS component probe significance.",
    )
    parser.add_argument(
        "--component_random_state",
        type=int,
        default=1337,
        help="Random seed for PLS component probe permutations.",
    )
    parser.add_argument(
        "--component_min_class_count",
        type=int,
        default=5,
        help="Minimum class count for PCA/PLS component probes.",
    )
    parser.add_argument(
        "--include_component_effect_sizes",
        action="store_true",
        help=(
            "Add significant_component_effect_sizes dictionaries to PCA/PLS "
            "class summary outputs."
        ),
    )
    parser.add_argument(
        "--skip_umap",
        action="store_true",
        help="Skip UMAP plotting for slower runs.",
    )
    parser.add_argument(
        "--umap_min_dist",
        type=float,
        default=0.1,
        help="UMAP min_dist value for regular and paper UMAP plots.",
    )
    parser.add_argument(
        "--paper_umap",
        action="store_true",
        help="Save an additional paper-ready SVG UMAP for each audited attribute.",
    )
    parser.add_argument(
        "--paper_umap_only",
        action="store_true",
        help="Only save paper-ready SVG UMAPs and skip the rest of the Q1 audit.",
    )
    parser.add_argument(
        "--paper_umap_sample_size",
        type=int,
        default=None,
        help="Randomly sample this many aligned items for paper UMAP SVGs only.",
    )
    parser.add_argument(
        "--paper_umap_random_state",
        type=int,
        default=1337,
        help="Random seed used when --paper_umap_sample_size is set.",
    )
    parser.add_argument(
        "--label_euro_national_teams",
        action="store_true",
        help="Label England/Germany/Italy/Spain national teams on team.league paper UMAPs.",
    )
    parser.add_argument(
        "--label_famous_players",
        action="store_true",
        help="Label selected famous players on player.position_type paper UMAPs.",
    )
    parser.add_argument(
        "--force_famous_player_sample",
        action="store_true",
        help="Force selected famous players into player.position_type paper UMAP samples without necessarily labeling them.",
    )
    return parser.parse_args()

def make_run_output_dirs(base_output_dir: Path, run_name: str, embedding_type: str) -> dict[str, Path]:
    run_dir = base_output_dir / run_name / embedding_type
    figures_dir = run_dir / "figures"

    run_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    return {
        "run_dir": run_dir,
        "figures_dir": figures_dir,
        "summary_path": run_dir / "summary.csv",
    }

def run_q1(args: argparse.Namespace, output_paths: dict[str, Path]) -> pd.DataFrame:

    embedding_type = args.embedding_type
    embedding_dict = load_q1_embedding(
        embedding_type,
        args.checkpoint_path,
        args.meta_path,
        team_season_meta_path=args.team_season_meta_path,
    )

    # grab attribute types if inputted
    user_attributes = [attribute.lower() for attribute in args.attributes] if args.attributes is not None else None
    # grab the entire attribute dictionary for that embedding type based on the config defaults
    attributes_dicts = load_q1_attributes(
        embedding_type,
        args.index_path,
        embedding_dict.keys(),
        team_season_meta_path=args.team_season_meta_path,
        meta_path=args.meta_path,
        player_to_team_path=args.player_to_team_path,
        player_to_position_path=args.player_to_position_path,
        position_categories_path=args.position_categories_path,
    )
    _, allowed_attributes = get_q1_config(embedding_type)

    # make sure that user inputted attributes are valid and skip if not
    attribute_list = []
    if user_attributes is not None:
        for attribute in user_attributes:
            if attribute in allowed_attributes:
                attribute_list.append(attribute)
            else:
                print(f"attribute {attribute} not recognized, skipping")
        if len(attribute_list) < 1:
            print(f"None of the inputted attributes are {allowed_attributes}, using defaults")
    else:
        attribute_list = allowed_attributes

    summary_rows = []
    pca_component_tables = []
    pca_class_summaries = []
    pca_component_summaries = []
    pls_component_tables = []
    pls_class_summaries = []
    pls_component_summaries = []

    for attribute in attribute_list:
        attribute_dict = attributes_dicts[attribute]

        filtered_embeds, filtered_attrs, metadata = align_static_audit_data(embedding_dict, attribute_dict)
        point_labels = build_paper_umap_point_labels(
            embedding_type=embedding_type,
            attribute=attribute,
            attributes_dicts=attributes_dicts,
            meta_path=args.meta_path,
            label_euro_national_teams=args.label_euro_national_teams,
        )
        point_labels.update(
            build_famous_player_point_labels(
                embedding_type=embedding_type,
                attribute=attribute,
                attr_dict=attribute_dict,
                meta_path=args.meta_path,
                label_famous_players=args.label_famous_players,
            )
        )
        required_umap_ids = set(point_labels)
        if (
            args.force_famous_player_sample
            and embedding_type == "player"
            and attribute == "position_type"
        ):
            required_umap_ids.update(
                player_id for player_id in FAMOUS_PLAYER_IDS.values() if player_id in filtered_attrs
            )

        if args.paper_umap_only:
            paper_embeds, paper_attrs = sample_umap_embeddings(
                embeds_dict=filtered_embeds,
                attr_dict=filtered_attrs,
                sample_size=args.paper_umap_sample_size,
                random_state=args.paper_umap_random_state,
                required_ids=required_umap_ids,
            )
            paper_umap_dict = umap_embed(
                paper_embeds,
                min_dist=args.umap_min_dist,
            )
            paper_umap_title = f"{embedding_type.replace('_', ' ').title()} embedding by {attribute.replace('_', ' ')}"
            paper_umap_fig = plot_paper_umap(
                umap_coords=paper_umap_dict["umap_coords"],
                ids=paper_umap_dict["ids"],
                attribute_dict=paper_attrs,
                title=paper_umap_title,
                attribute_name=attribute,
                point_labels=point_labels,
            )
            paper_umap_paths = save_paper_figure(
                paper_umap_fig,
                output_paths["figures_dir"] / f"{attribute}_paper_umap",
            )
            plt.close(paper_umap_fig)
            summary_rows.append(
                {
                    "embedding_type": embedding_type,
                    "attribute": attribute,
                    "run_name": args.run_name,
                    "model_name": args.model_name,
                    "ablation_name": args.ablation_name,
                    "checkpoint_path": str(args.checkpoint_path),
                    "meta_path": str(args.meta_path),
                    "index_path": str(args.index_path),
                    "team_season_meta_path": (
                        str(args.team_season_meta_path)
                        if args.team_season_meta_path is not None
                        else None
                    ),
                    "n_items": metadata["n_items"],
                    "n_classes": metadata["n_classes"],
                    "class_counts": metadata["class_counts"],
                    "paper_umap_n_items": len(paper_embeds),
                    "paper_umap_path": str(paper_umap_paths["svg"]),
                }
            )
            continue

        sim_matrix, heatmap_ids, heatmap_attrs = cos_sim_mat(filtered_embeds, filtered_attrs)

        heatmap_title = f"Cosine Similarity Matrix for {embedding_type} (embedding) and {attribute} (attribute)"
        heatmap_fig = plot_heatmap(sim_matrix, heatmap_ids, heatmap_attrs, title=heatmap_title)
        heatmap_path = output_paths["figures_dir"] / f"{attribute}_heatmap.png"
        heatmap_fig.savefig(heatmap_path, dpi=200, bbox_inches="tight")
        plt.close(heatmap_fig)

        umap_path = None
        if not args.skip_umap:
            umap_dict = umap_embed(
                filtered_embeds,
                min_dist=args.umap_min_dist,
            )

            umap_title = f"UMAP Embedding for {embedding_type} (embedding) and {attribute} (attribute)"
            umap_fig = plot_umap(
                umap_coords=umap_dict["umap_coords"],
                ids=umap_dict["ids"],
                attribute_dict=filtered_attrs,
                title=umap_title,
            )
            umap_path = output_paths["figures_dir"] / f"{attribute}_umap.png"
            umap_fig.savefig(umap_path, dpi=200, bbox_inches="tight")
            plt.close(umap_fig)

            if args.paper_umap:
                paper_embeds, paper_attrs = sample_umap_embeddings(
                    embeds_dict=filtered_embeds,
                    attr_dict=filtered_attrs,
                    sample_size=args.paper_umap_sample_size,
                    random_state=args.paper_umap_random_state,
                    required_ids=required_umap_ids,
                )
                paper_umap_dict = umap_embed(
                    paper_embeds,
                    min_dist=args.umap_min_dist,
                )
                paper_umap_title = f"{embedding_type.replace('_', ' ').title()} embedding by {attribute.replace('_', ' ')}"
                paper_umap_fig = plot_paper_umap(
                    umap_coords=paper_umap_dict["umap_coords"],
                    ids=paper_umap_dict["ids"],
                    attribute_dict=paper_attrs,
                    title=paper_umap_title,
                    attribute_name=attribute,
                    point_labels=point_labels,
                )
                save_paper_figure(
                    paper_umap_fig,
                    output_paths["figures_dir"] / f"{attribute}_paper_umap",
                )
                plt.close(paper_umap_fig)

        block_coherence_score = block_coherence(sim_matrix, heatmap_attrs)

        logistic_probe_dict = logistic_probe(embeds_dict=filtered_embeds, attr_dict=filtered_attrs)

        logistic_perm_dict = logistic_permutation_probe(embeds_dict=filtered_embeds, attr_dict=filtered_attrs)

        # run component-class probes and keep their table outputs for one combined CSV each
        pca_component_dict = pca_component_class_probe(
            embeds_dict=filtered_embeds,
            attr_dict=filtered_attrs,
            max_pca_components=args.component_max_pca_components,
            alpha=args.component_alpha,
            min_class_count=args.component_min_class_count,
            include_effect_sizes=args.include_component_effect_sizes,
        )
        pca_component_tables.append(
            pca_component_dict["component_class_table"].assign(
                embedding_type=embedding_type,
                attribute=attribute,
            )
        )
        pca_class_summaries.append(
            pca_component_dict["class_summary"].assign(
                embedding_type=embedding_type,
                attribute=attribute,
            )
        )
        pca_component_summaries.append(
            pca_component_dict["component_summary"].assign(
                embedding_type=embedding_type,
                attribute=attribute,
            )
        )

        pls_component_dict = pls_component_class_probe(
            embeds_dict=filtered_embeds,
            attr_dict=filtered_attrs,
            max_pls_components=args.component_max_pls_components,
            n_permutations=args.component_n_permutations,
            alpha=args.component_alpha,
            random_state=args.component_random_state,
            min_class_count=args.component_min_class_count,
            include_effect_sizes=args.include_component_effect_sizes,
        )
        pls_component_tables.append(
            pls_component_dict["component_class_table"].assign(
                embedding_type=embedding_type,
                attribute=attribute,
            )
        )
        pls_class_summaries.append(
            pls_component_dict["class_summary"].assign(
                embedding_type=embedding_type,
                attribute=attribute,
            )
        )
        pls_component_summaries.append(
            pls_component_dict["component_summary"].assign(
                embedding_type=embedding_type,
                attribute=attribute,
            )
        )

        logistic_axis_title = (f"Logistic Separating Axis for {embedding_type} (embedding) "
                               f"and {attribute} (attribute)")

        logistic_axis_fig = plot_logistic_axis(logistic_probe_dict["model"], title=logistic_axis_title)
        logistic_axis_path = output_paths["figures_dir"] / f"{attribute}_logistic_axis.png"
        logistic_axis_fig.savefig(logistic_axis_path, dpi=200, bbox_inches="tight")
        plt.close(logistic_axis_fig)

        summary_rows.append(
            {
                "embedding_type": embedding_type,
                "attribute": attribute,
                "run_name": args.run_name,
                "model_name": args.model_name,
                "ablation_name": args.ablation_name,
                "checkpoint_path": str(args.checkpoint_path),
                "meta_path": str(args.meta_path),
                "index_path": str(args.index_path),
                "team_season_meta_path": (
                    str(args.team_season_meta_path)
                    if args.team_season_meta_path is not None
                    else None
                ),
                "n_items": metadata["n_items"],
                "n_classes": metadata["n_classes"],
                "class_counts": metadata["class_counts"],
                "n_dropped_classes": len(metadata["dropped_class_counts"]),
                "majority_baseline": logistic_perm_dict["majority_baseline"],
                "block_coherence": block_coherence_score,
                "lr_accuracy": logistic_probe_dict["overall_accuracy"],
                "lr_permutation_mean_accuracy": logistic_perm_dict["permutation_mean_accuracy"],
                "lr_permutation_p_value": logistic_perm_dict["permutation_p_value"],
                "pca_component_n_components_tested": pca_component_dict["n_components_used"],
                "pca_component_n_significant_probes": pca_component_dict["n_significant_component_class_pairs"],
                "pls_component_n_components_tested": pls_component_dict["n_components_used"],
                "pls_component_n_significant_probes": pls_component_dict["n_significant_component_class_pairs"],
                "umap_path": str(umap_path) if umap_path is not None else None,
            }
        )

    if pca_component_tables:
        pd.concat(pca_component_tables, ignore_index=True).to_csv(
            output_paths["figures_dir"] / "pca_component_class_table.csv",
            index=False,
        )
    if pca_class_summaries:
        pd.concat(pca_class_summaries, ignore_index=True).to_csv(
            output_paths["figures_dir"] / "pca_class_summary.csv",
            index=False,
        )
    if pca_component_summaries:
        pd.concat(pca_component_summaries, ignore_index=True).to_csv(
            output_paths["figures_dir"] / "pca_component_summary.csv",
            index=False,
        )
    if pls_component_tables:
        pd.concat(pls_component_tables, ignore_index=True).to_csv(
            output_paths["figures_dir"] / "pls_component_class_table.csv",
            index=False,
        )
    if pls_class_summaries:
        pd.concat(pls_class_summaries, ignore_index=True).to_csv(
            output_paths["figures_dir"] / "pls_class_summary.csv",
            index=False,
        )
    if pls_component_summaries:
        pd.concat(pls_component_summaries, ignore_index=True).to_csv(
            output_paths["figures_dir"] / "pls_component_summary.csv",
            index=False,
        )

    summary_df = pd.DataFrame(summary_rows)
    return summary_df

def main() -> None:
    """
    Parse CLI args and run Q1.
    """
    args = get_cli_args()
    output_paths = make_run_output_dirs(args.output_dir, args.run_name, args.embedding_type)
    summary_df = run_q1(args, output_paths)
    summary_df.to_csv(output_paths["summary_path"], index=False)

if __name__ == "__main__":
    main()
