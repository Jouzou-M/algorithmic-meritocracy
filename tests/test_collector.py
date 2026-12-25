"""Tests for the data collection system."""

from src.engine.state import TimeStepRecord
from src.logging.collector import DataCollector


def _make_record(timestep: int = 0, creator_id: int = 0) -> TimeStepRecord:
    """Helper to create a TimeStepRecord with sensible defaults."""
    return TimeStepRecord(
        timestep=timestep,
        creator_id=creator_id,
        content_id=creator_id * 10000 + timestep,
        content_quality=0.5,
        content_category="comedy",
        creator_true_quality=0.45,
        creator_history_score=0.3,
        follower_count=200,
        visibility_allocated=100,
        engagement_received=25,
    )


def test_record_engagement_rate_computed():
    """Engagement rate should be auto-computed in __post_init__."""
    record = _make_record()
    assert record.engagement_rate == 25 / 100  # 0.25


def test_record_engagement_rate_zero_visibility():
    """Engagement rate should be None when visibility is 0."""
    record = TimeStepRecord(
        timestep=0,
        creator_id=0,
        content_id=0,
        content_quality=0.5,
        content_category="comedy",
        creator_true_quality=0.45,
        creator_history_score=0.3,
        follower_count=200,
        visibility_allocated=0,
        engagement_received=0,
    )
    assert record.engagement_rate is None


def test_collector_add_and_count():
    """DataCollector should track record count."""
    collector = DataCollector()
    assert collector.n_records == 0

    collector.add_record(_make_record())
    assert collector.n_records == 1


def test_collector_add_batch():
    """add_batch should add multiple records at once."""
    collector = DataCollector()
    records = [_make_record(creator_id=i) for i in range(10)]
    collector.add_batch(records)
    assert collector.n_records == 10


def test_collector_to_dataframe():
    """to_dataframe should produce correct columns and row count."""
    collector = DataCollector()
    for i in range(5):
        collector.add_record(_make_record(timestep=0, creator_id=i))

    df = collector.to_dataframe()
    assert len(df) == 5
    assert "timestep" in df.columns
    assert "creator_id" in df.columns
    assert "content_quality" in df.columns
    assert "visibility_allocated" in df.columns
    assert "engagement_received" in df.columns
    assert "engagement_rate" in df.columns


def test_collector_empty_dataframe():
    """Empty collector should return empty DataFrame."""
    collector = DataCollector()
    df = collector.to_dataframe()
    assert len(df) == 0


def test_collector_get_timestep_data():
    """get_timestep_data should filter by timestep."""
    collector = DataCollector()
    for t in range(3):
        for i in range(5):
            collector.add_record(_make_record(timestep=t, creator_id=i))

    df_t1 = collector.get_timestep_data(1)
    assert len(df_t1) == 5
    assert all(df_t1["timestep"] == 1)


def test_collector_clear():
    """clear should remove all records."""
    collector = DataCollector()
    collector.add_batch([_make_record(creator_id=i) for i in range(10)])
    assert collector.n_records == 10

    collector.clear()
    assert collector.n_records == 0


def test_dataframe_column_types():
    """DataFrame columns should have expected types."""
    collector = DataCollector()
    collector.add_record(_make_record())
    df = collector.to_dataframe()

    assert df["timestep"].dtype in ("int64", "int32")
    assert df["content_quality"].dtype == "float64"
    assert df["visibility_allocated"].dtype in ("int64", "int32")
    assert df["engagement_rate"].dtype == "float64"
