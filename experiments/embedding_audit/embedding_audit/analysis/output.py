import json
from pathlib import Path
from typing import Any
import pandas as pd

def make_q1_output_dirs(base_output_dir: str = "outputs", run_name: str = "default",
                        embedding_type: str = "team", attribute: str = "league") -> dict[str, Path]:
    """
    Create and return the standard Q1 output directory structure.

    Relative base_output_dir paths are resolved from the current working
    directory, which is useful for local runs and container jobs that cd into
    the project. Cluster runs can pass an absolute scratch path.
    """
    run_dir = Path(base_output_dir) / "q1" / run_name
    summaries_dir = run_dir / "summaries"
    attribute_dir = run_dir / embedding_type / attribute
    figures_dir = attribute_dir / "figures"
    metrics_dir = attribute_dir / "metrics"

    for directory in (run_dir, summaries_dir, attribute_dir, figures_dir, metrics_dir):
        directory.mkdir(parents=True, exist_ok=True)

    return {
        "run_dir": run_dir,
        "summaries_dir": summaries_dir,
        "attribute_dir": attribute_dir,
        "figures_dir": figures_dir,
        "metrics_dir": metrics_dir,
    }

def _json_default(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return str(value)

def write_json(path: str | Path, data: Any) -> Path:
    """
    Write JSON data with support for NumPy-like objects and Path values.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=_json_default))
    return path

def write_q1_summary(base_output_dir: str, run_name: str, rows: list[dict[str, Any]]) -> dict[str, Path]:
    """
    Write one combined Q1 summary table for a run.

    Returns paths for the CSV and JSON files.
    """
    summaries_dir = Path(base_output_dir) / "q1" / run_name / "summaries"
    summaries_dir.mkdir(parents=True, exist_ok=True)

    csv_path = summaries_dir / "q1_summary.csv"
    json_path = summaries_dir / "q1_summary.json"

    pd.DataFrame(rows).to_csv(csv_path, index=False)
    write_json(json_path, rows)

    return {
        "csv": csv_path,
        "json": json_path,
    }
