"""Deterministic query planning and lexical coverage for bounded retrieval."""

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import StrEnum

from ..generation.prompt import Citation
from ..retrieval.fusion import reciprocal_rank_fusion
from ..retrieval.hybrid import RetrievalHit

_ALIASES = {
    "ANN": "approximate nearest neighbor",
    "HNSW": "hierarchical navigable small world",
    "HPA": "horizontal pod autoscaler",
    "MVCC": "multiversion concurrency control",
    "RRF": "reciprocal rank fusion",
    "K8s": "Kubernetes",
}
_QUOTED = re.compile(r'`+[^`]+`+|"[^"]+"')
_TERMS = re.compile(r"[^\W_]+", re.UNICODE)
_CLAUSE_BOUNDARY = re.compile(
    r"(?:[?;,]\s*(?:(?:and(?:\s+then)?|then)\s+)?|\s+(?:and(?:\s+then)?|then)\s+)"
    r"(?=(?:what|which|who|how|why|where|when|explain|describe)\s)",
    re.IGNORECASE,
)
_COMPARISON = re.compile(
    r"^(?:compare|contrast|(?:what is (?:the )?)?difference between)\s+"
    r"(.+?)\s+(?:with|versus|vs\.?|and)\s+(.+?)\??$",
    re.IGNORECASE,
)
_BRIDGE_CUE = re.compile(
    r"\b(?:that|this|such)\s+(field|identifier|setting|option|code|type|resource)\b",
    re.IGNORECASE,
)
_IDENTIFIER = re.compile(r"`(\.?[A-Za-z0-9][A-Za-z0-9_.:-]{0,79})`")
_STOP = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "between",
        "both",
        "by",
        "can",
        "compare",
        "contrast",
        "could",
        "define",
        "describe",
        "did",
        "difference",
        "do",
        "does",
        "each",
        "explain",
        "field",
        "find",
        "finally",
        "for",
        "from",
        "give",
        "had",
        "happen",
        "happens",
        "has",
        "have",
        "how",
        "i",
        "in",
        "is",
        "it",
        "its",
        "make",
        "me",
        "of",
        "on",
        "option",
        "or",
        "please",
        "resource",
        "say",
        "setting",
        "should",
        "show",
        "so",
        "such",
        "tell",
        "than",
        "that",
        "the",
        "their",
        "then",
        "these",
        "they",
        "this",
        "to",
        "type",
        "use",
        "uses",
        "using",
        "was",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
    ]
)


class PlanKind(StrEnum):
    SINGLE = "single"
    COMPOUND = "compound"
    BRIDGE = "bridge"


class SearchPurpose(StrEnum):
    ORIGINAL = "original"
    EXPANSION = "expansion"
    CLAUSE = "clause"
    BRIDGE_SEED = "bridge_seed"
    BRIDGE_FOLLOWUP = "bridge_followup"
    HYBRID_RETRY = "hybrid_retry"


@dataclass(frozen=True, slots=True)
class QueryPlan:
    original: str
    clauses: tuple[str, ...]
    kind: PlanKind


@dataclass(frozen=True, slots=True)
class SearchQuery:
    text: str
    purpose: SearchPurpose


@dataclass(frozen=True, slots=True)
class RetrievedBatch:
    query: SearchQuery
    hits: tuple[RetrievalHit, ...]


@dataclass(frozen=True, slots=True)
class Bridge:
    identifier: str
    source: str
    chunk_id: str

    @property
    def leaf(self) -> str:
        return self.identifier.rsplit(".", 1)[-1]


@dataclass(frozen=True, slots=True)
class Coverage:
    chunk_ids: tuple[str | None, ...]

    @property
    def complete(self) -> bool:
        return all(self.chunk_ids)


def _mask_quotes(text: str) -> str:
    return _QUOTED.sub(lambda match: "x" * len(match[0]), text)


def plan_query(query: str) -> QueryPlan:
    masked = _mask_quotes(query)
    comparison = _COMPARISON.fullmatch(masked)
    if comparison is not None:
        sides = tuple(
            query[start:end].strip()
            for start, end in (comparison.span(1), comparison.span(2))
        )
        if all(_terms(side) for side in sides):
            return QueryPlan(query, sides, PlanKind.COMPOUND)
    for boundary in _CLAUSE_BOUNDARY.finditer(masked):
        first = query[: boundary.start()].strip()
        second = query[boundary.end() :].strip()
        if not _terms(first) or not _terms(second):
            continue
        kind = (
            PlanKind.BRIDGE
            if _BRIDGE_CUE.search(_mask_quotes(second))
            else PlanKind.COMPOUND
        )
        return QueryPlan(query, (first, second), kind)
    return QueryPlan(query, (query,), PlanKind.SINGLE)


def first_search(plan: QueryPlan) -> SearchQuery:
    if plan.kind == PlanKind.BRIDGE:
        return SearchQuery(plan.clauses[0], SearchPurpose.BRIDGE_SEED)
    return SearchQuery(plan.original, SearchPurpose.ORIGINAL)


def expanded_query(query: str, max_bytes: int) -> str | None:
    """Keep the search text intact and append known expansions when they fit."""
    masked = _mask_quotes(query)
    additions = [
        expansion
        for short, expansion in _ALIASES.items()
        if re.search(rf"\b{re.escape(short)}\b", masked)
        and expansion.casefold() not in query.casefold()
    ]
    candidate = " ".join((query, *additions))
    return candidate if additions and len(candidate.encode()) <= max_bytes else None


def _terms(text: str) -> set[str]:
    for short, expansion in _ALIASES.items():
        text = re.sub(rf"\b{re.escape(short)}\b", expansion, text)
    return {
        word.removesuffix("s")
        if len(word) > 3 and not word.endswith(("ss", "us", "is"))
        else word
        for word in _TERMS.findall(text.casefold())
        if len(word) >= 2 and word not in _STOP
    }


def _matches(clause: str, text: str, title: str = "") -> bool:
    required = _terms(clause)
    body = _terms(text)
    present = required & (body | _terms(title))
    quoted = tuple(
        match[0].strip('`"').casefold() for match in _QUOTED.finditer(clause)
    )
    return (
        bool(required & body)
        and len(present) >= (len(required) + 1) // 2
        and all(
            re.search(rf"(?<!\w){re.escape(key)}(?!\w)", text.casefold())
            for key in quoted
        )
    )


def discover_bridge(clause: str, hits: Sequence[RetrievalHit]) -> Bridge | None:
    """Select an inline identifier in the most clause-relevant local evidence."""
    terms = _terms(clause)
    best: tuple[int, Bridge] | None = None
    for hit in hits:
        chunk = hit.chunk
        if not _matches(clause, chunk.text, chunk.title):
            continue
        relation_terms = terms - _terms(chunk.title)
        for line in re.split(r"\n|[.!?]\s+", chunk.text):
            overlap = len(relation_terms & _terms(line))
            if not overlap or (best and overlap <= best[0]):
                continue
            for match in _IDENTIFIER.finditer(line):
                identifier = match[1]
                # A Kubernetes field path, UUID-like code, snake_case or camelCase identifier.
                if (
                    re.search(r"[._:-]|[a-z][A-Z]|[0-9]", identifier)
                    or identifier.isupper()
                ):
                    best = (overlap, Bridge(identifier, chunk.source, chunk.chunk_id))
                    break
    return best[1] if best else None


def bridge_search(
    plan: QueryPlan, bridge: Bridge, max_bytes: int
) -> SearchQuery | None:
    clause = plan.clauses[1]
    cue = _BRIDGE_CUE.search(_mask_quotes(clause))
    if cue is None:
        return None
    rewritten = clause[: cue.start()] + f"`{bridge.leaf}`" + clause[cue.end() :]
    return (
        SearchQuery(rewritten, SearchPurpose.BRIDGE_FOLLOWUP)
        if len(rewritten.encode()) <= max_bytes
        else None
    )


def _matches_bridge_followup(query: str, text: str, title: str, leaf: str) -> bool:
    if not _matches(query, text, title):
        return False
    # A generic mention of the identifier cannot support a clause about its absence.
    absence = rf"\b(?:no|without|missing|omit(?:ted)?)\s+(?:(?:a|the)\s+)?`?{re.escape(leaf)}s?`?(?!\w)"
    if re.search(absence, query, re.IGNORECASE):
        return bool(re.search(absence, text, re.IGNORECASE))
    return True


def merge_batches(batches: Sequence[RetrievedBatch], *, k: int) -> list[RetrievalHit]:
    if len(batches) == 1:
        return list({hit.chunk.chunk_id: hit for hit in batches[0].hits}.values())
    hits: dict[str, RetrievalHit] = {}
    rankings = []
    for batch in batches:
        ranking = []
        for hit in batch.hits:
            key = hit.chunk.chunk_id
            ranking.append(key)
            hits.setdefault(key, hit)
        rankings.append(ranking)
    return [
        replace(hits[entry.key], score=entry.score)
        for entry in reciprocal_rank_fusion(rankings, k=k)
    ]


@dataclass(frozen=True, slots=True)
class Passage:
    chunk_id: str
    source: str
    title: str
    text: str


def hit_passage(hit: RetrievalHit) -> Passage:
    chunk = hit.chunk
    return Passage(chunk.chunk_id, chunk.source, chunk.title, chunk.text)


def prompt_passage(citation: Citation) -> Passage:
    return Passage(citation.chunk_id, citation.source, citation.title, citation.excerpt)


def evidence_coverage(
    plan: QueryPlan,
    passages: Sequence[Passage],
    *,
    bridge: Bridge | None = None,
    followup: SearchQuery | None = None,
    followup_chunk_ids: frozenset[str] = frozenset(),
) -> Coverage:
    if plan.kind == PlanKind.BRIDGE:
        if bridge is None:
            return Coverage((None, None))
        seed = next(
            (
                p.chunk_id
                for p in passages
                if p.chunk_id == bridge.chunk_id
                and bridge.identifier in p.text
                and _matches(plan.clauses[0], p.text, p.title)
            ),
            None,
        )
        linked = next(
            (
                p.chunk_id
                for p in passages
                if followup is not None
                and p.chunk_id in followup_chunk_ids
                and p.source != bridge.source
                and _matches_bridge_followup(
                    followup.text, p.text, p.title, bridge.leaf
                )
            ),
            None,
        )
        return Coverage((seed, linked))
    return Coverage(
        tuple(
            next(
                (p.chunk_id for p in passages if _matches(clause, p.text, p.title)),
                None,
            )
            for clause in plan.clauses
        )
    )


def next_search(
    plan: QueryPlan,
    batches: Sequence[RetrievedBatch],
    coverage: Coverage,
    *,
    bridge: Bridge | None,
    max_bytes: int,
) -> SearchQuery | None:
    if coverage.complete:
        return None
    tried = {batch.query.text.casefold() for batch in batches}
    if plan.kind == PlanKind.BRIDGE and bridge is not None:
        followup = bridge_search(plan, bridge, max_bytes)
        if followup is not None and followup.text.casefold() not in tried:
            return followup
        return None
    for clause, supporting_id in zip(plan.clauses, coverage.chunk_ids, strict=True):
        if supporting_id is not None:
            continue
        if plan.kind == PlanKind.COMPOUND and clause.casefold() not in tried:
            return SearchQuery(clause, SearchPurpose.CLAUSE)
        expanded = expanded_query(clause, max_bytes)
        if expanded is not None and expanded.casefold() not in tried:
            return SearchQuery(expanded, SearchPurpose.EXPANSION)
        if plan.kind == PlanKind.BRIDGE:
            break
    return None
