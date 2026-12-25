"""Content data model and generation function.

Each creator produces one piece of content per timestep. The content's
intrinsic appeal is the creator's true quality plus random noise (clipped
to [0, 1]). This means a high-quality creator usually produces good
content, but there's natural variation.

Key design decisions:
- Content is lightweight — it only stores intrinsic properties.
  Engagement and visibility are recorded in TimeStepRecord, not here,
  because they are outcomes of the system, not properties of the content.
- intrinsic_appeal = clip(true_quality + Normal(0, consistency), 0, 1).
  The noise represents natural variation in creative output.
"""

from dataclasses import dataclass
from typing import List

import numpy as np
from numpy.random import Generator

from src.models.creator import Creator
from src.utils import clip_01_array


@dataclass
class Content:
    """A single piece of content produced by a creator at a given timestep.

    Attributes:
        content_id: Unique identifier.
        creator_id: Which creator produced this content.
        intrinsic_appeal: Actual quality of this piece, in [0, 1].
            Computed as clip(creator.true_quality + noise, 0, 1).
        category: Content category, inherited from the creator.
        timestep: When this content was produced.
    """
    content_id: int
    creator_id: int
    intrinsic_appeal: float
    category: str
    timestep: int


def generate_content(
    creators: List[Creator], timestep: int, rng: Generator
) -> List[Content]:
    """Generate one piece of content per creator for a given timestep.

    Each content's intrinsic_appeal is:
        clip(creator.true_quality + Normal(0, creator.consistency), 0, 1)

    This means the content quality fluctuates around the creator's true
    skill level, with the amount of fluctuation controlled by their
    consistency parameter.

    Args:
        creators: List of all Creator objects.
        timestep: Current simulation timestep.
        rng: Seeded random number generator.

    Returns:
        List of Content objects, one per creator.

    Example:
        contents = generate_content(creators, timestep=0, rng=rng)
        print(f"Generated {len(contents)} content items")
    """
    n = len(creators)

    # Extract creator qualities and consistencies as arrays for vectorised ops
    qualities = np.array([c.true_quality for c in creators])
    consistencies = np.array([c.consistency for c in creators])

    # Draw noise for each creator: Normal(0, creator.consistency)
    noise = rng.normal(0.0, consistencies)

    # Compute intrinsic appeal = quality + noise, clipped to [0, 1]
    appeals = clip_01_array(qualities + noise)

    # Build Content objects
    contents = []
    for i, creator in enumerate(creators):
        contents.append(Content(
            content_id=creator.creator_id * 10000 + timestep,  # unique ID
            creator_id=creator.creator_id,
            intrinsic_appeal=float(appeals[i]),
            category=creator.content_category,
            timestep=timestep,
        ))

    return contents
