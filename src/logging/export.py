"""Export simulation data to file formats for analysis.

Supports CSV (human-readable, git-friendly) and Parquet (smaller,
faster for large datasets). Both produce one file containing the
full simulation DataFrame.
"""

import os

import pandas as pd


def export_to_csv(df: pd.DataFrame, path: str) -> None:
    """Write simulation data to a CSV file.

    Args:
        df: Simulation DataFrame from DataCollector.to_dataframe().
        path: Output file path (e.g., "output/data/run_01.csv").
    """
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    df.to_csv(path, index=False)


def export_to_parquet(df: pd.DataFrame, path: str) -> None:
    """Write simulation data to a Parquet file.

    Parquet is a columnar format that's ~5x smaller than CSV and much
    faster to read for analysis. Use this for large experiments.

    Args:
        df: Simulation DataFrame from DataCollector.to_dataframe().
        path: Output file path (e.g., "output/data/run_01.parquet").
    """
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    df.to_parquet(path, index=False)
