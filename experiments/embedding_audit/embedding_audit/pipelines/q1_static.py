from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from embedding_audit.analysis.output import write_json
from embedding_audit.analysis.static_q1 import (
    AttributeDict,
    EmbeddingDict,
    align_static_audit_data,
    block_coherence,
    cos_sim_mat,
    logistic_permutation_probe,
    logistic_probe,
    pca_component_probe,
    pcr_logistic_probe,
    plot_heatmap,
    plot_logistic_axis,
    plot_umap,
    pls_logistic_probe,
    pls_probe,
    umap_embed,
)

def run_static_attribute_audit(embeds_dict: EmbeddingDict, attr_dict: AttributeDict, embedding_type: str,
                               attribute: str, output_dir: Path, min_samples: int = 5, n_folds: int = 5,
                               run_pca_components: bool = True, run_pls: bool = False, max_heatmap_items: int = 60,
                               pca_variance_threshold: float = 0.95, random_state: int = 1337,
                               n_permutations: int = 100,
                               pcr_k_values: tuple[int, ...] = (2, 5, 10, 20, 50, 100),
                               pls_k_values: tuple[int, ...] = (1, 2, 5, 10),
                               run_umap: bool = True, run_logistic_axis: bool = True) -> dict[str, Any]:
    """
    Run and write the static Q1 audit suite for one embedding type and one attribute.

    This is pipeline orchestration: it calls analysis functions from static_q1
    and writes per-attribute outputs.
    """
    output_dir = Path(output_dir)
    figures_dir = output_dir / "figures"
    metrics_dir = output_dir / "metrics"
    figures_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    filtered_embeds, filtered_attrs, filter_meta = align_static_audit_data(
        embeds_dict,
        attr_dict,
        min_samples=min_samples,
    )
    n_items = filter_meta["n_items"]
    n_classes = filter_meta["n_classes"]
    if n_items == 0:
        raise ValueError(f"No items left after filtering {attribute!r}.")
    if n_classes < 2:
        raise ValueError(
            f"Static Q1 audit for {attribute!r} requires at least two classes "
            "after filtering."
        )

    result = {
        "embedding_type": embedding_type,
        "attribute": attribute,
        "n_items": n_items,
        "n_classes": n_classes,
        "chance": 1.0 / n_classes,
        "class_counts": filter_meta["class_counts"],
        "dropped_class_counts": filter_meta["dropped_class_counts"],
    }

    lr_res = logistic_probe(
        filtered_embeds,
        filtered_attrs,
        n_folds=n_folds,
        random_state=random_state,
    )
    result.update(
        {
            "lr_accuracy": lr_res["overall_accuracy"],
            "lr_cv_fold_accuracies": lr_res["cv_fold_accuracies"],
            "lr_n_folds_used": lr_res["n_folds_used"],
        }
    )
    lr_perm_res = logistic_permutation_probe(
        filtered_embeds,
        filtered_attrs,
        n_folds=n_folds,
        n_permutations=n_permutations,
        random_state=random_state,
    )
    result.update(
        {
            "majority_baseline": lr_perm_res["majority_baseline"],
            "lr_permutation_mean_accuracy": lr_perm_res["permutation_mean_accuracy"],
            "lr_permutation_p_value": lr_perm_res["permutation_p_value"],
            "n_permutations": n_permutations,
        }
    )
    (metrics_dir / f"classification_report_{embedding_type}_{attribute}.txt").write_text(
        lr_res["classification_report"]
    )
    write_json(
        metrics_dir / f"logistic_probe_{embedding_type}_{attribute}.json",
        {
            "overall_accuracy": lr_res["overall_accuracy"],
            "cv_fold_accuracies": lr_res["cv_fold_accuracies"],
            "per_class_accuracy": lr_res["per_class_accuracy"],
            "class_names": lr_res["class_names"],
            "confusion_matrix": lr_res["confusion_matrix"],
            "n_folds_used": lr_res["n_folds_used"],
        },
    )
    write_json(
        metrics_dir / f"logistic_permutation_{embedding_type}_{attribute}.json",
        lr_perm_res,
    )

    if run_logistic_axis:
        fig = plot_logistic_axis(
            lr_res["model"],
            top_n=20,
            title=f"{embedding_type}: logistic separating axis by {attribute}",
        )
        fig.savefig(
            figures_dir / f"logistic_axis_{embedding_type}_{attribute}.png",
            dpi=200,
            bbox_inches="tight",
        )
        plt.close(fig)

    sim_matrix, sorted_ids, sorted_attrs = cos_sim_mat(
        filtered_embeds,
        attribute_dict=filtered_attrs,
    )
    bc = block_coherence(sim_matrix, sorted_attrs)
    result["block_coherence"] = bc
    write_json(
        metrics_dir / f"block_coherence_{embedding_type}_{attribute}.json",
        {"block_coherence": bc},
    )

    if n_items <= max_heatmap_items:
        fig = plot_heatmap(
            sim_matrix,
            sorted_ids,
            sorted_attrs,
            title=f"{embedding_type}: cosine similarity by {attribute}",
        )
        fig.savefig(
            figures_dir / f"heatmap_{embedding_type}_{attribute}.png",
            dpi=200,
            bbox_inches="tight",
        )
        plt.close(fig)

    if run_umap:
        try:
            umap_res = umap_embed(
                filtered_embeds,
                random_state=random_state,
            )
            fig = plot_umap(
                umap_res["umap_coords"],
                umap_res["ids"],
                attribute_dict=filtered_attrs,
                title=f"{embedding_type}: UMAP by {attribute}",
            )
            fig.savefig(
                figures_dir / f"umap_{embedding_type}_{attribute}.png",
                dpi=200,
                bbox_inches="tight",
            )
            plt.close(fig)
            result["umap_error"] = None
        except Exception as err:
            result["umap_error"] = str(err)

    pcr_res = pcr_logistic_probe(
        filtered_embeds,
        filtered_attrs,
        k_values=pcr_k_values,
        n_folds=n_folds,
        n_permutations=n_permutations,
        random_state=random_state,
    )
    pcr_res["results_table"].to_csv(
        metrics_dir / f"pcr_logistic_{embedding_type}_{attribute}.csv",
        index=False,
    )
    result["pcr_best_accuracy"] = float(pcr_res["results_table"]["mean_accuracy"].max())

    pls_cv_res = pls_logistic_probe(
        filtered_embeds,
        filtered_attrs,
        k_values=pls_k_values,
        n_folds=n_folds,
        n_permutations=n_permutations,
        random_state=random_state,
    )
    pls_cv_res["results_table"].to_csv(
        metrics_dir / f"pls_logistic_{embedding_type}_{attribute}.csv",
        index=False,
    )
    result["pls_best_accuracy"] = float(pls_cv_res["results_table"]["mean_accuracy"].max())

    if run_pca_components:
        try:
            pca_res = pca_component_probe(
                filtered_embeds,
                filtered_attrs,
                variance_threshold=pca_variance_threshold,
                random_state=random_state,
            )
            pca_res["results_table"].to_csv(
                metrics_dir / f"pca_components_{embedding_type}_{attribute}.csv",
                index=False,
            )
            result.update(
                {
                    "pca_n_significant": len(pca_res["significant_components"]),
                    "pca_n_components": pca_res["n_components_used"],
                }
            )
        except Exception as err:
            result["pca_error"] = str(err)
            result["pca_n_significant"] = None
            result["pca_n_components"] = None

    if run_pls:
        try:
            pls_res = pls_probe(
                filtered_embeds,
                filtered_attrs,
                random_state=random_state,
            )
            pls_res["results_table"].to_csv(
                metrics_dir / f"pls_components_{embedding_type}_{attribute}.csv",
                index=False,
            )
            result.update(
                {
                    "pls_n_significant": len(pls_res["significant_components"]),
                    "pls_n_components": pls_res["n_components_used"],
                }
            )
        except Exception as err:
            result["pls_error"] = str(err)
            result["pls_n_significant"] = None
            result["pls_n_components"] = None
    else:
        result["pls_n_significant"] = None
        result["pls_n_components"] = None

    write_json(metrics_dir / f"summary_{embedding_type}_{attribute}.json", result)
    return result
