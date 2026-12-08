#!/usr/bin/env python3
"""Summarize significant PLS components and their effect sizes.

This module reads the collected PLS class summary table and writes compact
CSV outputs showing which PLS components were significant for each class and
the corresponding Cohen's d effect sizes.
"""

from __future__ import annotations

import argparse
import ast
import csv
from pathlib import Path
from typing import Any

DEFAULT_INPUT_NAME = "pls_class_summary.csv"

def parse_args() -> argparse.Namespace:
    """Parse command-line options for summarizing significant PLS effects."""
    parser = argparse.ArgumentParser(
        description=(
            "Create readable summaries of significant PLS components from a "
            "collected pls_class_summary.csv file."
        )
    )
    parser.add_argument(
        "input",
        type=Path,
        help=(
            "Path to pls_class_summary.csv, or a directory containing "
            "pls_class_summary.csv."
        ),
    )
    parser.add_argument(
        "-o",
        "--output_csv",
        type=Path,
        help="Compact output CSV. Defaults to INPUT/pls_significant_effects_summary.csv.",
    )
    parser.add_argument(
        "--long-output-csv",
        type=Path,
        help="Long output CSV with one row per significant component.",
    )
    parser.add_argument(
        "--only-significant",
        action="store_true",
        help="Drop classes with no significant PLS components.",
    )
    parser.add_argument(
        "--sigfigs",
        type=int,
        default=4,
        help="Number of significant figures for effect sizes. Default: 4.",
    )
    return parser.parse_args()

def input_csv_path(path: Path) -> Path:
    """Return the concrete collected PLS class-summary path from a file or directory."""
    if path.is_dir():
        return path / DEFAULT_INPUT_NAME
    return path

def sniff_dialect(sample: str) -> csv.Dialect:
    """Infer whether an input table is comma- or tab-delimited."""
    first_line = sample.splitlines()[0] if sample.splitlines() else ""
    if "\t" in first_line:
        class ExcelTab(csv.excel_tab):
            pass

        return ExcelTab

    try:
        return csv.Sniffer().sniff(sample, delimiters=",\t")
    except csv.Error:
        return csv.excel

def parse_literal(value: str | None, fallback: Any) -> Any:
    """Safely parse a Python-literal string from collected CSV fields."""
    if value in (None, ""):
        return fallback
    try:
        return ast.literal_eval(value)
    except (SyntaxError, ValueError):
        return fallback

def parse_int(value: str | None, default: int = 0) -> int:
    """Parse integer-like CSV values while tolerating blanks."""
    if value in (None, ""):
        return default
    try:
        return int(float(value))
    except ValueError:
        return default

def format_effect(value: Any, sigfigs: int) -> str:
    """Format an effect size to a fixed number of significant figures."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    return f"{number:.{sigfigs}g}"

def read_rows(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    """Read a CSV/TSV file into dictionaries while preserving field names."""
    text = path.read_text()
    dialect = sniff_dialect(text[:4096])
    reader = csv.DictReader(text.splitlines(), dialect=dialect)
    return list(reader), list(reader.fieldnames or [])

def summarize_rows(
    rows: list[dict[str, str]],
    only_significant: bool,
    sigfigs: int,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Build compact and long summaries of significant class-component effects."""
    compact_rows: list[dict[str, str]] = []
    long_rows: list[dict[str, str]] = []

    for row in rows:
        n_significant = parse_int(row.get("n_significant_components"))
        if only_significant and n_significant == 0:
            continue

        components = parse_literal(row.get("significant_components"), [])
        effect_sizes = parse_literal(row.get("significant_component_effect_sizes"), {})
        if not isinstance(components, list):
            components = []
        if not isinstance(effect_sizes, dict):
            effect_sizes = {}

        component_effect_pairs = []
        for component in components:
            component_name = str(component)
            effect = effect_sizes.get(component_name, "")
            formatted_effect = format_effect(effect, sigfigs)
            component_effect_pairs.append(f"{component_name}: {formatted_effect}")
            long_rows.append(
                {
                    "model_name": row.get("model_name", ""),
                    "ablation_name": row.get("ablation_name", ""),
                    "embedding_type": row.get("embedding_type", ""),
                    "attribute": row.get("attribute", ""),
                    "class_name": row.get("class_name", ""),
                    "component": component_name,
                    "effect_size": formatted_effect,
                    "n_significant_components": str(n_significant),
                    "strongest_significant_component": row.get(
                        "strongest_significant_component", ""
                    ),
                }
            )

        compact_rows.append(
            {
                "model_name": row.get("model_name", ""),
                "ablation_name": row.get("ablation_name", ""),
                "embedding_type": row.get("embedding_type", ""),
                "attribute": row.get("attribute", ""),
                "class_name": row.get("class_name", ""),
                "n_significant_components": str(n_significant),
                "significant_components": ", ".join(str(component) for component in components),
                "significant_component_effect_sizes": "; ".join(component_effect_pairs),
                "strongest_significant_component": row.get("strongest_significant_component", ""),
                "strongest_effect_size_overall": format_effect(
                    row.get("strongest_effect_size_overall", ""),
                    sigfigs,
                ),
            }
        )

    return compact_rows, long_rows

def write_csv(path: Path, rows: list[dict[str, str]], columns: list[str]) -> None:
    """Write output rows with a stable column order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

def main() -> None:
    """Read collected PLS summaries and write compact and long effect tables."""
    args = parse_args()
    input_path = input_csv_path(args.input)
    if not input_path.exists():
        raise SystemExit(f"Input not found: {input_path}")

    rows, columns = read_rows(input_path)
    required_columns = {
        "model_name",
        "embedding_type",
        "attribute",
        "class_name",
        "significant_components",
        "significant_component_effect_sizes",
    }
    missing = sorted(required_columns - set(columns))
    if missing:
        raise SystemExit(
            "Missing required columns. Did you collect a run made with "
            f"--include_component_effect_sizes? Missing: {', '.join(missing)}"
        )

    output_csv = args.output_csv or input_path.with_name("pls_significant_effects_summary.csv")
    long_output_csv = args.long_output_csv or input_path.with_name(
        "pls_significant_effects_long.csv"
    )

    compact_rows, long_rows = summarize_rows(
        rows,
        only_significant=args.only_significant,
        sigfigs=args.sigfigs,
    )

    compact_columns = [
        "model_name",
        "ablation_name",
        "embedding_type",
        "attribute",
        "class_name",
        "n_significant_components",
        "significant_components",
        "significant_component_effect_sizes",
        "strongest_significant_component",
        "strongest_effect_size_overall",
    ]
    long_columns = [
        "model_name",
        "ablation_name",
        "embedding_type",
        "attribute",
        "class_name",
        "component",
        "effect_size",
        "n_significant_components",
        "strongest_significant_component",
    ]

    write_csv(output_csv, compact_rows, compact_columns)
    write_csv(long_output_csv, long_rows, long_columns)

    print(f"input rows: {len(rows)}")
    print(f"compact rows: {len(compact_rows)}")
    print(f"long rows: {len(long_rows)}")
    print(f"wrote: {output_csv}")
    print(f"wrote: {long_output_csv}")

if __name__ == "__main__":
    main()
