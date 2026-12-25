"""Simulation state and per-timestep observation records.

TimeStepRecord is the fundamental data unit for downstream causal
analysis. There is one record per content item per timestep — think
of it as one row in a clinical trial dataset.

SimulationState holds the full mutable state of a running simulation:
populations, the current timestep, and accumulated records.

These are in a separate file from simulation.py to avoid circular
imports — the logging module needs to import TimeStepRecord without
pulling in the entire simulation engine.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional

from src.models.creator import Creator
from src.models.user import User


@dataclass
class TimeStepRecord:
    """One observation in the simulation output dataset.

    Every field needed for causal inference is recorded here:
    - Treatment: visibility_allocated (how many users saw it)
    - Outcome: engagement_received (how many users engaged)
    - Confounders: creator_history_score, follower_count
    - Ground truth: content_quality, creator_true_quality

    The causal analysis methods use these columns as follows:
    - Ground truth comparison: correlate content_quality with engagement
    - Covariate adjustment: regress engagement on quality + visibility + history
    - IPW: treat visibility as treatment, engagement as outcome, history as confounder

    Attributes:
        timestep: Which simulation step this record belongs to.
        creator_id: Which creator produced this content.
        content_id: Unique content identifier.
        content_quality: Ground truth intrinsic appeal of this content
            item. Only available because this is a simulation.
        content_category: Category of the content.
        creator_true_quality: The creator's fixed true quality.
        creator_history_score: Algorithm's history score for this creator
            AT THE TIME of this timestep (before update).
        follower_count: Creator's follower count at this timestep.
        visibility_allocated: Number of users shown this content (TREATMENT).
        engagement_received: Number of users who engaged (OUTCOME).
        engagement_rate: engagement / visibility. None if visibility is 0.
        algorithm_score: Raw score the algorithm computed (for debugging).
    """
    timestep: int
    creator_id: int
    content_id: int
    content_quality: float
    content_category: str
    creator_true_quality: float
    creator_history_score: float
    follower_count: int
    visibility_allocated: int
    engagement_received: int
    engagement_rate: Optional[float] = None
    algorithm_score: float = 0.0

    def __post_init__(self):
        if self.visibility_allocated > 0 and self.engagement_rate is None:
            self.engagement_rate = (
                self.engagement_received / self.visibility_allocated
            )


@dataclass
class SimulationState:
    """Holds the full mutable state of a running simulation.

    This is passed between components during each timestep. It contains
    the current timestep counter, all creator/user populations, and the
    accumulated records.

    Attributes:
        timestep: Current simulation step (0-indexed).
        creators: List of all Creator objects (mutable — history_score
            and current_followers get updated each step).
        users: List of all User objects (immutable during simulation).
        records: Accumulated TimeStepRecord objects across all timesteps.
        creator_lookup: Dict mapping creator_id → Creator for fast access.
    """
    timestep: int = 0
    creators: List[Creator] = field(default_factory=list)
    users: List[User] = field(default_factory=list)
    records: List[TimeStepRecord] = field(default_factory=list)
    creator_lookup: Dict[int, Creator] = field(default_factory=dict)

    def build_creator_lookup(self) -> None:
        """Build the creator_id → Creator mapping from the creators list.

        Call this after populating the creators list and before running
        the simulation loop.
        """
        self.creator_lookup = {c.creator_id: c for c in self.creators}
