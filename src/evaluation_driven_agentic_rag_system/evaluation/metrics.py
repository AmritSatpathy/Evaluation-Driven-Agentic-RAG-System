"""Deterministic metrics over positive, possibly incomplete evidence labels."""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from math import log2


@dataclass(frozen=True, slots=True)
class RankingMetrics:
    recall: float
    known_precision: float
    hit: bool
    reciprocal_rank: float
    ndcg: float
    all_required: bool
    retrieved: int
    ranks_with_known_evidence: int


def score_ranking(
    ranked: Sequence[tuple[str, Collection[str]]],
    grades: Mapping[str, int],
    cutoff: int,
) -> RankingMetrics:
    """Credit distinct retrieved units and count each evidence label once."""
    if not grades or cutoff < 1 or any(grade < 1 for grade in grades.values()):
        raise ValueError("Ranking metrics require positive labels and cutoff")
    distinct = {}
    for key, labels in ranked:
        distinct.setdefault(key, labels)
        if len(distinct) == cutoff:
            break
    seen: set[str] = set()
    first = None
    credited = 0
    known = 0
    dcg = 0.0
    for rank, matches in enumerate(distinct.values(), start=1):
        labels = set(matches) & grades.keys()
        known += bool(labels)
        fresh = labels - seen
        if fresh:
            grade = max(grades[label] for label in fresh)
            dcg += (2**grade - 1) / log2(rank + 1)
            first = first or rank
            credited += 1
            seen.update(fresh)
    ideal = sum(
        (2**grade - 1) / log2(rank + 1)
        for rank, grade in enumerate(
            sorted(grades.values(), reverse=True)[:cutoff], start=1
        )
    )
    return RankingMetrics(
        len(seen) / len(grades),
        credited / cutoff,
        first is not None,
        0.0 if first is None else 1 / first,
        dcg / ideal,
        len(seen) == len(grades),
        len(distinct),
        known,
    )
