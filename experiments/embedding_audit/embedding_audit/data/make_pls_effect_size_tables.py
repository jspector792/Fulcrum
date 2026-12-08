#!/usr/bin/env python3
"""Create per-model PLS component effect-size tables.

This module converts the collected PLS class-component output from the
embedding audit pipeline into compact CSV tables that are easier to inspect
for the figure and supplement. It does not refit models; it only reorganizes
the already-computed PLS p-values and Cohen's d effect sizes.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

DEFAULT_INPUT_NAME = "pls_component_p_values.csv"
ID_COLUMNS = ["model_name", "ablation_name", "embedding_type", "attribute"]

def parse_args() -> argparse.Namespace:
    """Parse command-line options for building PLS effect-size tables."""
    parser = argparse.ArgumentParser(
        description=(
            "Split collected PLS class-component results into readable "
            "per-model/per-attribute effect-size tables."
        )
    )
    parser.add_argument(
        "input",
        type=Path,
        help=(
            "Path to pls_component_p_values.csv, or a directory containing "
            "pls_component_p_values.csv."
        ),
    )
    parser.add_argument(
        "-o",
        "--output_dir",
        type=Path,
        help="Output directory. Defaults to INPUT/pls_effect_size_tables.",
    )
    parser.add_argument("--model-name", action="append", help="Optional model_name filter.")
    parser.add_argument("--embedding-type", action="append", help="Optional embedding_type filter.")
    parser.add_argument("--attribute", action="append", help="Optional attribute filter.")
    parser.add_argument(
        "--include-nonsignificant",
        action="store_true",
        help="Also write long rows for nonsignificant class-component pairs.",
    )
    return parser.parse_args()

def input_csv_path(path: Path) -> Path:
    """Return the concrete collected PLS CSV path from a file or directory input."""
    if path.is_dir():
        return path / DEFAULT_INPUT_NAME
    return path

def safe_name(value: str) -> str:
    """Convert a model, embedding, or attribute label into a filesystem-safe name."""
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9_.-]+", "_", value)
    value = re.sub(r"_+", "_", value).strip("_")
    return value or "unknown"

def parse_bool_series(series: pd.Series) -> pd.Series:
    """Normalize string or boolean significance columns into a boolean Series."""
    if series.dtype == bool:
        return series
    return series.astype(str).str.lower().isin({"true", "1", "yes"})

def filter_table(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    """Apply optional model, embedding, and attribute filters to the collected table."""
    out = df.copy()
    if args.model_name:
        out = out[out["model_name"].isin(args.model_name)]
    if args.embedding_type:
        out = out[out["embedding_type"].isin(args.embedding_type)]
    if args.attribute:
        out = out[out["attribute"].isin(args.attribute)]
    return out

def ordered_components(columns: list[str]) -> list[str]:
    """Sort component names numerically, so PLS10 follows PLS9 rather than PLS1."""
    def key(component: str) -> tuple[int, str]:
        """Return a numeric sort key for one component label."""
        match = re.search(r"(\d+)$", component)
        return (int(match.group(1)) if match else 10**9, component)

    return sorted(columns, key=key)

def write_combo_tables(
    combo_df: pd.DataFrame,
    output_dir: Path,
    combo: tuple[str, str, str, str],
) -> dict[str, str]:
    """Write all readable PLS tables for one model/embedding/attribute combination."""
    model_name, ablation_name, embedding_type, attribute = combo
    combo_dir = (
        output_dir
        / safe_name(model_name)
        / safe_name(embedding_type)
        / safe_name(attribute)
    )
    combo_dir.mkdir(parents=True, exist_ok=True)

    combo_df = combo_df.copy()
    combo_df["significant"] = parse_bool_series(combo_df["significant"])
    combo_df["effect_size"] = pd.to_numeric(combo_df["effect_size"], errors="coerce")
    combo_df["abs_effect_size"] = pd.to_numeric(combo_df["abs_effect_size"], errors="coerce")
    combo_df["p_value_corrected"] = pd.to_numeric(combo_df["p_value_corrected"], errors="coerce")

    matrix = combo_df.pivot_table(
        index="class_name",
        columns="component_name",
        values="effect_size",
        aggfunc="first",
    )
    matrix = matrix.reindex(columns=ordered_components(list(matrix.columns)))
    effect_matrix_path = combo_dir / "effect_size_matrix.csv"
    matrix.to_csv(effect_matrix_path)

    significant_matrix = matrix.copy()
    significant_lookup = combo_df.pivot_table(
        index="class_name",
        columns="component_name",
        values="significant",
        aggfunc="first",
    ).reindex(index=matrix.index, columns=matrix.columns)
    significant_matrix = significant_matrix.where(significant_lookup.fillna(False), "")
    significant_matrix_path = combo_dir / "significant_effect_size_matrix.csv"
    significant_matrix.to_csv(significant_matrix_path)

    significant_rows = combo_df[combo_df["significant"]].copy()
    significant_rows = significant_rows.sort_values(
        ["class_name", "abs_effect_size"],
        ascending=[True, False],
    )
    significant_long_path = combo_dir / "significant_components_long.csv"
    significant_rows.to_csv(significant_long_path, index=False)

    summary_rows = []
    for class_name, class_df in combo_df.groupby("class_name", sort=True):
        sig_df = class_df[class_df["significant"]].sort_values(
            "abs_effect_size",
            ascending=False,
        )
        strongest = class_df.sort_values("abs_effect_size", ascending=False).iloc[0]
        summary_rows.append(
            {
                "model_name": model_name,
                "ablation_name": ablation_name,
                "embedding_type": embedding_type,
                "attribute": attribute,
                "class_name": class_name,
                "n_significant_components": int(len(sig_df)),
                "significant_components": ", ".join(sig_df["component_name"].astype(str)),
                "significant_component_effect_sizes": "; ".join(
                    f"{row.component_name}: {row.effect_size:.4g}"
                    for row in sig_df.itertuples(index=False)
                ),
                "strongest_component_overall": strongest["component_name"],
                "strongest_effect_size_overall": strongest["effect_size"],
                "strongest_corrected_p_value_overall": strongest["p_value_corrected"],
            }
        )
    class_summary_path = combo_dir / "class_component_summary.csv"
    pd.DataFrame(summary_rows).to_csv(class_summary_path, index=False)

    return {
        "model_name": model_name,
        "ablation_name": ablation_name,
        "embedding_type": embedding_type,
        "attribute": attribute,
        "n_classes": combo_df["class_name"].nunique(),
        "n_components": combo_df["component_name"].nunique(),
        "n_significant_pairs": int(combo_df["significant"].sum()),
        "effect_size_matrix": str(effect_matrix_path),
        "significant_effect_size_matrix": str(significant_matrix_path),
        "significant_components_long": str(significant_long_path),
        "class_component_summary": str(class_summary_path),
    }

def main() -> None:
    """Load collected PLS rows and write one table set per model/attribute group."""
    args = parse_args()
    input_path = input_csv_path(args.input)
    if not input_path.exists():
        raise SystemExit(f"Input not found: {input_path}")

    output_dir = args.output_dir or input_path.with_name("pls_effect_size_tables")
    df = pd.read_csv(input_path)
    required = set(ID_COLUMNS + ["class_name", "component_name", "effect_size", "significant"])
    missing = sorted(required - set(df.columns))
    if missing:
        raise SystemExit(f"Missing required columns: {', '.join(missing)}")

    df = filter_table(df, args)
    if df.empty:
        raise SystemExit("No rows left after filters.")

    index_rows = []
    for combo, combo_df in df.groupby(ID_COLUMNS, sort=True):
        index_rows.append(write_combo_tables(combo_df, output_dir, combo))

    index_path = output_dir / "index.csv"
    pd.DataFrame(index_rows).to_csv(index_path, index=False)

    if args.include_nonsignificant:
        df.to_csv(output_dir / "filtered_component_effects_long.csv", index=False)

    print(f"wrote {len(index_rows)} table set(s)")
    print(f"index: {index_path}")

if __name__ == "__main__":
    main()
