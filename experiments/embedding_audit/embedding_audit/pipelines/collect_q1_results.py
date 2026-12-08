"""
Collect Q1 audit outputs into compact reporting tables.
"""

import argparse
from pathlib import Path

import pandas as pd

SUMMARY_ORDER = [
    "embedding_type",
    "attribute",
    "model_name",
    "ablation_name",
    "run_name",
]

COMPACT_SUMMARY_COLUMNS = [
    "model_name",
    "ablation_name",
    "embedding_type",
    "attribute",
    "n_items",
    "n_classes",
    "n_dropped_classes",
    "majority_baseline",
    "block_coherence",
    "lr_accuracy",
    "lr_permutation_mean_accuracy",
    "lr_permutation_p_value",
    "pls_component_n_components_tested",
    "pls_component_n_significant_probes",
]

PLS_COMPONENT_COLUMNS = [
    "model_name",
    "ablation_name",
    "run_name",
    "embedding_type",
    "attribute",
    "class_name",
    "component_name",
    "effect_size",
    "abs_effect_size",
    "p_value_raw",
    "p_value_corrected",
    "significant",
]

PLS_CLASS_COLUMNS = [
    "model_name",
    "ablation_name",
    "run_name",
    "embedding_type",
    "attribute",
    "class_name",
    "significant_components",
    "significant_component_effect_sizes",
    "n_significant_components",
    "strongest_component_overall",
    "strongest_effect_size_overall",
    "strongest_corrected_p_value_overall",
    "strongest_significant_component",
]

PLS_COMPONENT_SUMMARY_COLUMNS = [
    "model_name",
    "ablation_name",
    "run_name",
    "embedding_type",
    "attribute",
    "component",
    "component_name",
    "significant_classes",
    "n_significant_classes",
    "strongest_class",
    "strongest_effect_size",
]

def get_cli_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect recursive Q1 summary outputs into compact CSV tables."
    )
    parser.add_argument(
        "--input_dir",
        type=Path,
        required=True,
        help="Directory containing run_name/embedding_type output folders.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=None,
        help="Directory to write collected CSVs. Defaults to input_dir.",
    )
    return parser.parse_args()

def _ordered_existing_columns(df: pd.DataFrame, desired_columns: list[str]) -> list[str]:
    """
    Return desired columns that are present, then any extra columns afterward.
    """
    desired = [column for column in desired_columns if column in df.columns]
    extras = [column for column in df.columns if column not in desired]
    return desired + extras

def _read_summary_files(input_dir: Path) -> pd.DataFrame:
    """
    Read all per-run summary.csv files under input_dir.
    """
    summary_paths = sorted(input_dir.rglob("summary.csv"))
    if not summary_paths:
        raise FileNotFoundError(f"No summary.csv files found under {input_dir}")

    summary_frames = []
    for summary_path in summary_paths:
        summary_df = pd.read_csv(summary_path)
        summary_df.insert(0, "summary_path", str(summary_path))
        summary_frames.append(summary_df)

    summary = pd.concat(summary_frames, ignore_index=True)
    return summary.sort_values(SUMMARY_ORDER).reset_index(drop=True)

def _compact_summary(summary: pd.DataFrame) -> pd.DataFrame:
    """
    Keep the small columns we want for the main reporting table.
    """
    columns = _ordered_existing_columns(summary, COMPACT_SUMMARY_COLUMNS)
    compact = summary[columns].copy()
    return compact.sort_values(SUMMARY_ORDER).reset_index(drop=True)

def _run_metadata(summary: pd.DataFrame) -> pd.DataFrame:
    """
    Build run-level metadata so component tables get model labels too.
    """
    columns = [
        column
        for column in ["run_name", "embedding_type", "attribute", "model_name", "ablation_name"]
        if column in summary.columns
    ]
    return summary[columns].drop_duplicates()

def _read_pls_tables(input_dir: Path, summary: pd.DataFrame, table_name: str) -> pd.DataFrame:
    """
    Read all PLS output tables with run/model labels attached.
    """
    table_paths = sorted(
        table_path
        for table_path in input_dir.rglob(table_name)
        if table_path.parent.name == "figures"
    )
    if not table_paths:
        return pd.DataFrame()

    metadata = _run_metadata(summary)
    frames = []
    for table_path in table_paths:
        table_df = pd.read_csv(table_path)
        run_name = table_path.parents[2].name
        if "run_name" not in table_df.columns:
            table_df.insert(0, "run_name", run_name)
        if "source_path" not in table_df.columns:
            table_df.insert(0, "source_path", str(table_path))
        frames.append(table_df)

    table = pd.concat(frames, ignore_index=True)
    merge_keys = [
        key
        for key in ["run_name", "embedding_type", "attribute"]
        if key in table.columns and key in metadata.columns
    ]
    if merge_keys:
        metadata_columns = merge_keys + [
            column for column in metadata.columns if column not in table.columns
        ]
        if len(metadata_columns) > len(merge_keys):
            table = table.merge(metadata[metadata_columns], on=merge_keys, how="left")
    return table

def _collect_pls_component_tables(input_dir: Path, summary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Return all PLS class-component p-values and the significant subset.
    """
    table = _read_pls_tables(input_dir, summary, "pls_component_class_table.csv")
    if table.empty:
        return table, table

    columns = _ordered_existing_columns(table, PLS_COMPONENT_COLUMNS)
    table = table[columns].copy()
    table = table.sort_values(
        ["embedding_type", "attribute", "model_name", "ablation_name", "class_name", "component_name"]
    ).reset_index(drop=True)

    significant = table[table["significant"].astype(bool)].copy()
    significant = significant.reset_index(drop=True)
    return table, significant

def _collect_pls_class_summaries(input_dir: Path, summary: pd.DataFrame) -> pd.DataFrame:
    """
    Return one PLS class-summary table with model labels attached.
    """
    table = _read_pls_tables(input_dir, summary, "pls_class_summary.csv")
    if table.empty:
        return table

    columns = _ordered_existing_columns(table, PLS_CLASS_COLUMNS)
    table = table[columns].copy()
    return table.sort_values(
        ["embedding_type", "attribute", "model_name", "ablation_name", "class_name"]
    ).reset_index(drop=True)

def _collect_pls_component_summaries(input_dir: Path, summary: pd.DataFrame) -> pd.DataFrame:
    """
    Return one PLS component-summary table with model labels attached.
    """
    table = _read_pls_tables(input_dir, summary, "pls_component_summary.csv")
    if table.empty:
        return table

    columns = _ordered_existing_columns(table, PLS_COMPONENT_SUMMARY_COLUMNS)
    table = table[columns].copy()
    return table.sort_values(
        ["embedding_type", "attribute", "model_name", "ablation_name", "component"]
    ).reset_index(drop=True)

def collect_q1_results(input_dir: Path, output_dir: Path) -> dict[str, Path]:
    """
    Collect recursive run outputs and write reporting CSVs.
    """
    input_dir = input_dir.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = _read_summary_files(input_dir)
    compact = _compact_summary(summary)
    pls_components, significant_pls = _collect_pls_component_tables(input_dir, summary)
    pls_classes = _collect_pls_class_summaries(input_dir, summary)
    pls_component_summary = _collect_pls_component_summaries(input_dir, summary)

    output_paths = {
        "combined_summary": output_dir / "combined_summary.csv",
        "compact_summary": output_dir / "compact_summary.csv",
        "pls_component_p_values": output_dir / "pls_component_p_values.csv",
        "pls_significant_components": output_dir / "pls_significant_components.csv",
        "pls_class_summary": output_dir / "pls_class_summary.csv",
        "pls_component_summary": output_dir / "pls_component_summary.csv",
    }

    summary.to_csv(output_paths["combined_summary"], index=False)
    compact.to_csv(output_paths["compact_summary"], index=False)
    pls_components.to_csv(output_paths["pls_component_p_values"], index=False)
    significant_pls.to_csv(output_paths["pls_significant_components"], index=False)
    pls_classes.to_csv(output_paths["pls_class_summary"], index=False)
    pls_component_summary.to_csv(output_paths["pls_component_summary"], index=False)

    print("summary rows:", len(summary))
    print("compact rows:", len(compact))
    print("PLS component rows:", len(pls_components))
    print("significant PLS component rows:", len(significant_pls))
    print("PLS class-summary rows:", len(pls_classes))
    print("PLS component-summary rows:", len(pls_component_summary))
    for name, path in output_paths.items():
        print(f"{name}: {path}")

    return output_paths

def main() -> None:
    args = get_cli_args()
    output_dir = args.output_dir if args.output_dir is not None else args.input_dir
    collect_q1_results(args.input_dir, output_dir)

if __name__ == "__main__":
    main()
