"""Data collection system for simulation records.

DataCollector accumulates TimeStepRecord objects during a simulation
run and converts them to a pandas DataFrame for analysis. Think of it
as the database for a clinical trial — every observation is recorded
so causal methods can operate on the data afterwards.

Scale: 1,000 creators × 100 timesteps = 100,000 rows. Each row has
12 columns. This fits easily in memory (~10 MB as a DataFrame), so
there's no need for disk-based storage or chunked processing.
"""

from dataclasses import asdict
from typing import List

import pandas as pd

from src.engine.state import TimeStepRecord


class DataCollector:
    """Collects TimeStepRecord objects and converts to a pandas DataFrame.

    This is the bridge between the simulation engine (which produces
    records) and the causal analysis (which consumes a DataFrame).

    Usage:
        collector = DataCollector()

        # Inside simulation loop:
        collector.add_record(record)
        # or for a full timestep:
        collector.add_batch(timestep_records)

        # After simulation:
        df = collector.to_dataframe()
        # df has columns: timestep, creator_id, content_id, content_quality,
        # content_category, creator_true_quality, creator_history_score,
        # follower_count, visibility_allocated, engagement_received,
        # engagement_rate, algorithm_score
    """

    def __init__(self):
        self._records: List[TimeStepRecord] = []

    def add_record(self, record: TimeStepRecord) -> None:
        """Append a single TimeStepRecord."""
        self._records.append(record)

    def add_batch(self, records: List[TimeStepRecord]) -> None:
        """Append a list of TimeStepRecords (typically one timestep's worth)."""
        self._records.extend(records)

    def to_dataframe(self) -> pd.DataFrame:
        """Convert all collected records to a pandas DataFrame.

        Returns:
            DataFrame with one row per content item per timestep.
            Empty DataFrame if no records have been collected.
        """
        if not self._records:
            return pd.DataFrame()
        return pd.DataFrame([asdict(r) for r in self._records])

    def get_timestep_data(self, timestep: int) -> pd.DataFrame:
        """Get all records for a specific timestep.

        Args:
            timestep: The timestep to filter for.

        Returns:
            DataFrame containing only records from the given timestep.
        """
        df = self.to_dataframe()
        if df.empty:
            return df
        return df[df["timestep"] == timestep]

    @property
    def n_records(self) -> int:
        """Total number of records collected."""
        return len(self._records)

    def clear(self) -> None:
        """Clear all records. Use between experiment runs."""
        self._records.clear()
