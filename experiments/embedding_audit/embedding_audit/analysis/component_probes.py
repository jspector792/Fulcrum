"""Component-level probes for static embedding audits."""

from collections import Counter
from collections.abc import Iterable
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from statsmodels.stats.multitest import multipletests

EmbeddingDict = dict[int, np.ndarray]
AttributeDict = dict[int, str]

def _sorted_ids(ids: Iterable[int]) -> list[int]:
    # sort ids so every run builds X and y in the same row order
    return sorted(ids)

def _cohens_d(group_a: np.ndarray, group_b: np.ndarray) -> float:
    # calculate class-vs-rest effect size using pooled standard deviation
    # group_a is usually the current class, and group_b is every other class
    n_a = len(group_a)
    n_b = len(group_b)
    # each side needs at least two rows to estimate a sample variance
    if n_a < 2 or n_b < 2:
        return float("nan")

    # ddof=1 gives the sample variance, which is what Cohen's d usually uses
    var_a = np.var(group_a, ddof=1)
    var_b = np.var(group_b, ddof=1)
    # combine the two variances while weighting by how many samples each group has
    pooled_variance = (((n_a - 1) * var_a) + ((n_b - 1) * var_b)) / (n_a + n_b - 2)
    # if both groups are basically constant, there is no spread to divide by
    if pooled_variance <= 0:
        return 0.0

    # positive means group_a is higher on this component, negative means lower
    return float((np.mean(group_a) - np.mean(group_b)) / np.sqrt(pooled_variance))

def _component_class_rows(
    coords: np.ndarray,
    y_int: np.ndarray,
    class_names: list[str],
    component_prefix: str,
) -> list[dict[str, Any]]:
    # build the detailed table before p-values are added
    # each row is one PCA/PLS component for one class-vs-rest comparison
    rows = []
    for component_idx in range(coords.shape[1]):
        # component_idx is zero-based inside python, but output labels start at PC1/PLS1
        for class_idx, class_name in enumerate(class_names):
            # split this component's scores into the current class and all other classes
            class_scores = coords[y_int == class_idx, component_idx]
            rest_scores = coords[y_int != class_idx, component_idx]
            # these means show which side of the component the class is on
            class_mean = float(np.mean(class_scores))
            rest_mean = float(np.mean(rest_scores))
            # effect_size makes the mean difference comparable across components
            effect_size = _cohens_d(class_scores, rest_scores)
            rows.append(
                {
                    "component": component_idx + 1,
                    "component_name": f"{component_prefix}{component_idx + 1}",
                    "class_index": class_idx,
                    "class_name": class_name,
                    "class_count": int(len(class_scores)),
                    "rest_count": int(len(rest_scores)),
                    "class_mean": class_mean,
                    "rest_mean": rest_mean,
                    "mean_difference": class_mean - rest_mean,
                    "effect_size": effect_size,
                    "abs_effect_size": abs(effect_size),
                }
            )
    return rows

def _build_class_summary(
    component_class_table: pd.DataFrame,
    include_effect_sizes: bool = False,
) -> pd.DataFrame:
    # convert the detailed component-class table into the main readable output:
    # one row per class with the significant PCA/PLS components listed together
    rows = []
    for class_name, class_table in component_class_table.groupby("class_name", sort=True):
        # keep only the component rows that passed the corrected p-value threshold
        significant_rows = class_table[class_table["significant"]].copy()
        # strongest overall can be nonsignificant, so keep its name explicit
        strongest_row = class_table.loc[class_table["abs_effect_size"].idxmax()]
        if significant_rows.empty:
            # still return this class even when nothing was significant
            strongest_significant_component = None
        else:
            # if more than one component is significant, report the largest significant effect
            strongest_sig_row = significant_rows.loc[significant_rows["abs_effect_size"].idxmax()]
            strongest_significant_component = strongest_sig_row["component_name"]
        row = {
            "class_name": class_name,
            "significant_components": significant_rows["component_name"].tolist(),
            "significant_component_numbers": significant_rows["component"].astype(int).tolist(),
            "n_significant_components": int(len(significant_rows)),
            "strongest_component_overall": strongest_row["component_name"],
            "strongest_effect_size_overall": float(strongest_row["effect_size"]),
            "strongest_corrected_p_value_overall": float(strongest_row["p_value_corrected"]),
            "strongest_significant_component": strongest_significant_component,
        }
        if include_effect_sizes:
            row["significant_component_effect_sizes"] = {
                component_name: float(effect_size)
                for component_name, effect_size in zip(
                    significant_rows["component_name"],
                    significant_rows["effect_size"],
                )
            }
        rows.append(row)
    return pd.DataFrame(rows)

def pca_component_class_probe(
    embeds_dict: EmbeddingDict,
    attr_dict: AttributeDict,
    n_components: Optional[int] = None,
    max_pca_components: int = 10,
    alpha: float = 0.05,
    min_class_count: int = 10,
    include_effect_sizes: bool = False,
) -> dict[str, Any]:
    """
    Test which unsupervised PCA components separate each class from all others.

    PCA is fit without using labels. Since the PCA directions are not chosen
    from the labels, each class-vs-rest component score comparison uses a
    standard two-sided Welch t-test.
    """
    # keep only rows that have both an embedding vector and an attribute label
    ids_before_filter = _sorted_ids(item_id for item_id in embeds_dict if item_id in attr_dict)
    if not ids_before_filter:
        raise ValueError("No overlap between embeds_dict and attr_dict keys.")

    # drop classes with too few examples, but return the dropped counts
    label_counts = Counter(attr_dict[item_id] for item_id in ids_before_filter)
    kept_labels = {label for label, count in label_counts.items() if count >= min_class_count}
    ids = [item_id for item_id in ids_before_filter if attr_dict[item_id] in kept_labels]
    dropped_class_counts = {
        label: count
        for label, count in sorted(label_counts.items())
        if label not in kept_labels
    }
    if not ids:
        raise ValueError("No items left after PCA class-count filtering.")

    # encode the readable class labels as integer labels for numpy indexing
    labels = [attr_dict[item_id] for item_id in ids]
    label_encoder = LabelEncoder()
    y_int = label_encoder.fit_transform(labels)
    class_names = list(label_encoder.classes_)
    n_classes = len(class_names)
    if n_classes < 2:
        raise ValueError("PCA component-class probe requires at least two classes.")

    # build one row per embedding vector and standardize dimensions before PCA
    X = np.stack([embeds_dict[item_id] for item_id in ids], axis=0).astype(np.float64)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # PCA can use at most the number of dimensions or samples minus one
    mathematical_max = min(X_scaled.shape[1], len(ids) - 1)
    if mathematical_max < 1:
        raise ValueError("PCA component-class probe requires at least one valid component.")
    if n_components is not None:
        n_used = min(int(n_components), mathematical_max)
    else:
        n_used = min(max_pca_components, mathematical_max)

    # fit PCA without labels, then project each item onto PC1, PC2, ...
    pca = PCA(n_components=n_used)
    coords = pca.fit_transform(X_scaled)

    # build the same detailed class/component table shape used by the PLS probe
    component_class_table = pd.DataFrame(_component_class_rows(coords, y_int, class_names, "PC"))

    # PCA is unsupervised, so use a normal Welch t-test for class vs rest scores
    p_values_raw = []
    for row in component_class_table.itertuples(index=False):
        component_idx = int(row.component) - 1
        class_idx = int(row.class_index)
        class_scores = coords[y_int == class_idx, component_idx]
        rest_scores = coords[y_int != class_idx, component_idx]
        _, p_value = ttest_ind(class_scores, rest_scores, equal_var=False, nan_policy="omit")
        if np.isnan(p_value):
            p_value = 1.0
        p_values_raw.append(float(p_value))

    # correct across all class-component t-tests together
    reject, p_values_corrected, _, _ = multipletests(
        np.array(p_values_raw),
        alpha=alpha,
        method="fdr_bh",
    )
    component_class_table["p_value_raw"] = p_values_raw
    component_class_table["p_value_corrected"] = p_values_corrected
    component_class_table["significant"] = reject
    component_class_table = component_class_table.sort_values(["class_name", "component"]).reset_index(drop=True)

    # concise summaries keep classes with zero significant components too
    class_summary = _build_class_summary(
        component_class_table,
        include_effect_sizes=include_effect_sizes,
    )
    component_summary = _build_component_summary(component_class_table)

    return {
        "ids": ids,
        "label_encoder": label_encoder,
        "class_names": class_names,
        "dropped_class_counts": dropped_class_counts,
        "scaler": scaler,
        "pca": pca,
        "coords": coords,
        "n_components_used": n_used,
        "component_class_table": component_class_table,
        "class_summary": class_summary,
        "component_summary": component_summary,
        "n_significant_component_class_pairs": int(component_class_table["significant"].sum()),
        "n_classes_with_significant_components": int(
            (class_summary["n_significant_components"] > 0).sum()
        ),
        "explained_variance_ratio": pca.explained_variance_ratio_,
        "alpha": alpha,
        "min_class_count": min_class_count,
        "max_pca_components": max_pca_components,
        "mathematical_max_components": mathematical_max,
    }

def _build_component_summary(component_class_table: pd.DataFrame) -> pd.DataFrame:
    # inverse view of the class summary:
    # one row per component listing which classes it significantly separates
    rows = []
    for component, component_table in component_class_table.groupby("component", sort=True):
        # this is the list of classes this component separated after correction
        significant_rows = component_table[component_table["significant"]].copy()
        # strongest_class is descriptive and can be nonsignificant
        strongest_row = component_table.loc[component_table["abs_effect_size"].idxmax()]
        rows.append(
            {
                "component": int(component),
                "component_name": strongest_row["component_name"],
                "significant_classes": significant_rows["class_name"].tolist(),
                "n_significant_classes": int(len(significant_rows)),
                "strongest_class": strongest_row["class_name"],
                "strongest_effect_size": float(strongest_row["effect_size"]),
            }
        )
    return pd.DataFrame(rows)

def pls_component_class_probe(
    embeds_dict: EmbeddingDict,
    attr_dict: AttributeDict,
    n_components: Optional[int] = None,
    max_pls_components: int = 10,
    n_permutations: int = 100,
    alpha: float = 0.05,
    random_state: int = 1337,
    min_class_count: int = 10,
    include_effect_sizes: bool = False,
) -> dict[str, Any]:
    """
    Test which supervised PLS components separate each class from all others.

    PLS is refit for every label permutation. The null distribution for each
    class is the strongest absolute class-vs-rest effect found across all
    permuted PLS components. This is conservative and avoids assuming that
    permuted component numbers align with observed component numbers.
    """
    # keep only rows that have both an embedding vector and an attribute label
    # this is the main alignment between the embeddings dict and the attribute dict
    ids_before_filter = _sorted_ids(item_id for item_id in embeds_dict if item_id in attr_dict)
    if not ids_before_filter:
        raise ValueError("No overlap between embeds_dict and attr_dict keys.")

    # drop classes with too few examples for stable class-vs-rest inference
    # dropped counts are returned so this filtering is visible to the caller
    label_counts = Counter(attr_dict[item_id] for item_id in ids_before_filter)
    # kept_labels are the classes that have enough rows to be tested
    kept_labels = {label for label, count in label_counts.items() if count >= min_class_count}
    # ids after this point only includes rows from kept classes
    ids = [item_id for item_id in ids_before_filter if attr_dict[item_id] in kept_labels]
    dropped_class_counts = {
        label: count
        for label, count in sorted(label_counts.items())
        if label not in kept_labels
    }
    if not ids:
        raise ValueError("No items left after PLS class-count filtering.")

    # convert string class labels into integer ids for sklearn and numpy indexing
    labels = [attr_dict[item_id] for item_id in ids]
    label_encoder = LabelEncoder()
    y_int = label_encoder.fit_transform(labels)
    # class_names maps integer labels back to the original readable class names
    class_names = list(label_encoder.classes_)
    n_classes = len(class_names)
    if n_classes < 2:
        raise ValueError("PLS component-class probe requires at least two classes.")

    # build X as one embedding vector per row, then standardize embedding dimensions
    X = np.stack([embeds_dict[item_id] for item_id in ids], axis=0).astype(np.float64)
    scaler = StandardScaler()
    # standardization keeps large-scale embedding dimensions from dominating PLS
    X_scaled = scaler.fit_transform(X)

    # PLSRegression expects a continuous target matrix, so categorical labels become one-hot columns
    # for example, three classes become three target columns
    one_hot_encoder = OneHotEncoder(
        sparse_output=False,
        categories=[np.arange(n_classes)],
    )
    Y = one_hot_encoder.fit_transform(y_int.reshape(-1, 1))

    # cap the number of PLS components so high-cardinality attributes do not explode runtime
    # n_classes - 1 is the supervised-label limit for this one-hot PLS setup
    mathematical_max = min(X_scaled.shape[1], len(ids) - 1, n_classes - 1)
    if mathematical_max < 1:
        raise ValueError("PLS component-class probe requires at least one valid component.")
    if n_components is not None:
        n_used = min(int(n_components), mathematical_max)
    else:
        n_used = min(max_pls_components, mathematical_max)

    # fit observed PLS using the real labels
    # scale=False because X was already standardized above
    pls = PLSRegression(n_components=n_used, scale=False)
    pls.fit(X_scaled, Y)
    # coords are each item projected onto PLS1, PLS2, ...
    coords = pls.transform(X_scaled)

    # compute observed class-vs-rest effect sizes for every class and every PLS component
    component_class_table = pd.DataFrame(_component_class_rows(coords, y_int, class_names, "PLS"))
    rng = np.random.default_rng(random_state)
    # for each shuffle and class, store the strongest abs effect across all permuted components
    # this gives one conservative null distribution per class
    permuted_max_abs_effects = np.zeros((n_permutations, n_classes), dtype=float)

    for permutation_idx in range(n_permutations):
        # shuffle labels to break any real embedding-label relationship
        y_permuted = rng.permutation(y_int)
        # rebuild one-hot labels because PLS uses Y to learn its components
        Y_permuted = one_hot_encoder.transform(y_permuted.reshape(-1, 1))
        # refit PLS from scratch because PLS directions depend on the labels
        pls_permuted = PLSRegression(n_components=n_used, scale=False)
        pls_permuted.fit(X_scaled, Y_permuted)
        permuted_coords = pls_permuted.transform(X_scaled)

        for class_idx in range(n_classes):
            # compare against the strongest shuffled component for this class
            # this avoids assuming permuted PLS1 corresponds exactly to observed PLS1
            component_effects = []
            for component_idx in range(n_used):
                # use the shuffled labels here because this is the fake-label null comparison
                class_scores = permuted_coords[y_permuted == class_idx, component_idx]
                rest_scores = permuted_coords[y_permuted != class_idx, component_idx]
                component_effects.append(abs(_cohens_d(class_scores, rest_scores)))
            permuted_max_abs_effects[permutation_idx, class_idx] = np.nanmax(component_effects)

    # empirical p-value: how often shuffled labels produced a stronger class separation
    p_values_raw = []
    for row in component_class_table.itertuples(index=False):
        class_idx = int(row.class_index)
        observed_effect = abs(float(row.effect_size))
        # add-one smoothing prevents exact zero p-values with finite permutations
        p_value = (
            1
            + np.sum(permuted_max_abs_effects[:, class_idx] >= observed_effect)
        ) / (n_permutations + 1)
        p_values_raw.append(float(p_value))

    # correct across all class-component tests together
    reject, p_values_corrected, _, _ = multipletests(
        np.array(p_values_raw),
        alpha=alpha,
        method="fdr_bh",
    )
    component_class_table["p_value_raw"] = p_values_raw
    component_class_table["p_value_corrected"] = p_values_corrected
    # significant means it passed FDR correction at alpha
    component_class_table["significant"] = reject
    component_class_table = component_class_table.sort_values(["class_name", "component"]).reset_index(drop=True)

    # build concise summaries after p-values/significance have been added
    class_summary = _build_class_summary(
        component_class_table,
        include_effect_sizes=include_effect_sizes,
    )
    component_summary = _build_component_summary(component_class_table)
    # y weights are descriptive PLS output only, not statistical p-values
    y_weights_table = pd.DataFrame(
        pls.y_weights_,
        index=class_names,
        columns=[f"PLS{i + 1}" for i in range(n_used)],
    )

    # return detailed tables, summaries, fitted sklearn objects, and run parameters
    return {
        "ids": ids,
        "label_encoder": label_encoder,
        "class_names": class_names,
        "dropped_class_counts": dropped_class_counts,
        "scaler": scaler,
        "pls": pls,
        "coords": coords,
        "n_components_used": n_used,
        "component_class_table": component_class_table,
        "class_summary": class_summary,
        "component_summary": component_summary,
        "n_significant_component_class_pairs": int(component_class_table["significant"].sum()),
        "n_classes_with_significant_components": int(
            (class_summary["n_significant_components"] > 0).sum()
        ),
        "x_weights": pls.x_weights_,
        "x_loadings": pls.x_loadings_,
        "x_rotations": pls.x_rotations_,
        "y_weights": pls.y_weights_,
        "y_loadings": pls.y_loadings_,
        "y_weights_table": y_weights_table,
        "n_permutations": n_permutations,
        "alpha": alpha,
        "min_class_count": min_class_count,
        "max_pls_components": max_pls_components,
        "mathematical_max_components": mathematical_max,
    }
