"""Abstract interface for recommendation algorithms.

Any recommendation algorithm must implement the RecommendationAlgorithm
Protocol. This uses Python's structural subtyping (duck typing with type
checker support) — any class with the right method signatures works,
no inheritance required.

Why Protocol instead of ABC (Abstract Base Class):
- No boilerplate: you don't need `class MyAlgo(BaseAlgo)` inheritance
- Works cleanly with dataclasses
- More Pythonic — "if it quacks like a duck..."
- The type checker still validates implementations

The algorithm has two responsibilities:
1. compute_visibility_scores: Given content items and creator state,
   decide how much visibility each content item gets.
2. update_creator_history: After engagement is observed, update the
   creator's history score. This is where the feedback loop lives.
"""

from typing import Protocol, List, Tuple

from numpy.random import Generator

from src.config import AlgorithmConfig
from src.models.content import Content
from src.models.creator import Creator


class RecommendationAlgorithm(Protocol):
    """Interface that any recommendation algorithm must implement.

    The algorithm's job: given content items and current simulation state,
    compute a visibility score for each item. The simulation engine then
    uses these scores to allocate visibility (how many users see each
    piece of content).
    """

    def compute_visibility_scores(
        self,
        content_items: List[Content],
        creator_lookup: dict[int, Creator],
        config: AlgorithmConfig,
        rng: Generator,
    ) -> List[Tuple[int, float]]:
        """Compute visibility score for each content item.

        Args:
            content_items: All content produced in this timestep.
            creator_lookup: Dict mapping creator_id → Creator object,
                so the algorithm can look up history_score, etc.
            config: Algorithm configuration (alpha, beta, gamma, noise_std).
            rng: Seeded random number generator for reproducibility.

        Returns:
            List of (content_id, visibility_score) tuples. Higher scores
            mean more visibility. The simulation engine normalises these
            into actual user-impression counts.
        """
        ...

    def update_creator_history(
        self,
        creator: Creator,
        engagement_received: int,
        visibility_allocated: int,
        timestep: int,
    ) -> float:
        """Update a creator's history score after a timestep.

        This is where the feedback loop lives: engagement data from
        this step becomes the history that influences next step's
        visibility allocation.

        Args:
            creator: The Creator object to update.
            engagement_received: How many users engaged with their content.
            visibility_allocated: How many users were shown their content.
            timestep: Current simulation step.

        Returns:
            The updated history_score (also mutates creator.history_score).
        """
        ...
