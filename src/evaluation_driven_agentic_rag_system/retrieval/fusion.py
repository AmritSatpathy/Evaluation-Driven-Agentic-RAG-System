"""Rank fusion independent of either retriever's score scale."""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from math import fsum, isfinite


@dataclass(frozen=True, slots=True)
class FusedRank:
    key: str
    score: float


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]],
    *,
    k: int = 60,
    weights: Sequence[float] | None = None,
) -> list[FusedRank]:
    """Sum one-based reciprocal ranks after dropping repeated keys within each list."""
    weights = (1.0,) * len(rankings) if weights is None else tuple(weights)
    if k < 0 or len(weights) != len(rankings):
        raise ValueError("RRF requires k >= 0 and one weight per ranking")
    if any(not isfinite(weight) or weight <= 0 for weight in weights):
        raise ValueError("RRF weights must be finite and positive")

    contributions: dict[str, list[float]] = defaultdict(list)
    for ranking, weight in zip(rankings, weights, strict=True):
        for rank, key in enumerate(dict.fromkeys(ranking), start=1):
            contributions[key].append(weight / (k + rank))
    return sorted(
        (FusedRank(key, fsum(scores)) for key, scores in contributions.items()),
        key=lambda hit: (-hit.score, hit.key),
    )
