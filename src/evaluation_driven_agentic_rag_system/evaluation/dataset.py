"""Dataset records, split integrity checks and seeded case selection."""

import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from enum import StrEnum
from hashlib import sha256
from pathlib import Path
from random import Random


class Split(StrEnum):
    DEVELOPMENT = "development"
    VALIDATION = "validation"
    TEST = "test"


class Expectation(StrEnum):
    ANSWER = "answer"
    ABSTAIN = "abstain"
    TOOL = "tool"


class Category(StrEnum):
    EXACT = "exact"
    SEMANTIC = "semantic"
    TROUBLESHOOTING = "troubleshooting"
    MULTI_DOCUMENT = "multi_document"
    MULTI_HOP = "multi_hop"
    TOOL = "tool"
    AMBIGUOUS = "ambiguous"
    UNANSWERABLE = "unanswerable"
    OUT_OF_DOMAIN = "out_of_domain"
    ADVERSARIAL = "adversarial"


class ReviewStatus(StrEnum):
    UNREVIEWED = "unreviewed"
    HUMAN_REVIEWED = "human_reviewed"


@dataclass(frozen=True, slots=True)
class Evidence:
    source: str
    anchor: str
    grade: int = 1


@dataclass(frozen=True, slots=True)
class ToolExpectation:
    name: str
    arguments: dict
    result: dict


@dataclass(frozen=True, slots=True)
class Example:
    id: str
    split: Split
    family: str
    category: Category
    query: str
    expected: Expectation
    review_status: ReviewStatus
    reference: str | None
    evidence: tuple[Evidence, ...]
    tool: ToolExpectation | None = None


@dataclass(frozen=True, slots=True)
class Dataset:
    version: str
    sha256: str
    sources_path: Path
    source_manifest_sha256: str
    split_hashes: dict[Split, str]
    examples: tuple[Example, ...]

    def select(
        self, split: Split, *, seed: int, limit: int | None = None
    ) -> tuple[Example, ...]:
        if limit is not None and limit < 1:
            raise ValueError("Example limit must be positive")
        cases = sorted(
            (case for case in self.examples if case.split == split), key=lambda x: x.id
        )
        Random(seed).shuffle(cases)
        return tuple(cases[:limit])

    def describe(self) -> dict:
        return {
            "version": self.version,
            "dataset_sha256": self.sha256,
            "source_manifest_sha256": self.source_manifest_sha256,
            "split_sha256": self.split_hashes,
            "splits": {
                split: {
                    "categories": dict(
                        Counter(c.category for c in self.examples if c.split == split)
                    ),
                    "review": dict(
                        Counter(
                            c.review_status for c in self.examples if c.split == split
                        )
                    ),
                }
                for split in Split
            },
        }


_WORD = re.compile(r"[^\W_]+")


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _string(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected a nonempty string")
    return value.strip()


def _read_case(row: dict, split: Split, filenames: set[str]) -> Example:
    evidence = tuple(Evidence(**item) for item in row.get("evidence", []))
    if any(
        item.source not in filenames
        or not isinstance(item.anchor, str)
        or len(normalize(item.anchor)) < 10
        or type(item.grade) is not int
        or not 1 <= item.grade <= 3
        for item in evidence
    ):
        raise ValueError("Bad evidence label")
    if len({(item.source, normalize(item.anchor)) for item in evidence}) != len(
        evidence
    ):
        raise ValueError("Duplicate evidence label")
    expected = Expectation(row["expected"])
    category = Category(row["category"])
    reference = row.get("reference")
    if reference is not None:
        reference = _string(reference)
    tool = ToolExpectation(**row["tool"]) if "tool" in row else None
    if expected == Expectation.ANSWER and (not reference or not evidence):
        raise ValueError("Answerable cases require a reference and evidence")
    if expected == Expectation.ABSTAIN and (reference is not None or evidence):
        raise ValueError("Abstention cases cannot carry answer labels")
    if (tool is not None) != (expected == Expectation.TOOL):
        raise ValueError("A tool task requires a tool expectation")
    if (category == Category.TOOL) != (expected == Expectation.TOOL):
        raise ValueError("Tool category and expectation disagree")
    if tool is not None and not (
        _string(tool.name)
        and isinstance(tool.arguments, dict)
        and tool.arguments
        and isinstance(tool.result, dict)
        and tool.result
        and reference
        and not evidence
    ):
        raise ValueError("Bad tool expectation")
    if (
        category in (Category.MULTI_DOCUMENT, Category.MULTI_HOP)
        and len({item.source for item in evidence}) < 2
    ):
        raise ValueError("Multi-source questions need at least two sources")
    return Example(
        _string(row["id"]),
        split,
        _string(row["family"]),
        category,
        _string(row["query"]),
        expected,
        ReviewStatus(row["review_status"]),
        reference,
        evidence,
        tool,
    )


def _check_split_integrity(cases: list[Example]) -> None:
    ids, queries = set(), set()
    families: dict[str, Split] = {}
    tokens: list[tuple[Example, set[str]]] = []
    anchors: dict[str, list[tuple[str, Example]]] = {}
    for case in cases:
        words = _WORD.findall(normalize(case.query))
        normalized = " ".join(words)
        if case.id in ids or normalized in queries or not words:
            raise ValueError(f"Duplicate or empty evaluation query or ID: {case.id}")
        if families.setdefault(case.family, case.split) != case.split:
            raise ValueError(f"Family spans splits: {case.family}")
        ids.add(case.id)
        queries.add(normalized)
        vocabulary = set(words)
        for other, other_vocabulary in tokens:
            union = vocabulary | other_vocabulary
            if (
                case.split != other.split
                and len(union) >= 5
                and len(vocabulary & other_vocabulary) / len(union) >= 0.82
            ):
                raise ValueError(
                    f"Near-duplicate queries across splits: {case.id}, {other.id}"
                )
        tokens.append((case, vocabulary))
        for label in case.evidence:
            anchor = normalize(label.anchor)
            related = anchors.setdefault(label.source, [])
            if any(
                case.split != other.split
                and (anchor in other_anchor or other_anchor in anchor)
                for other_anchor, other in related
            ):
                raise ValueError(f"Evidence anchor spans splits: {case.id}")
            related.append((anchor, case))


def load_dataset(path: Path) -> Dataset:
    manifest_raw = path.read_bytes()
    manifest = json.loads(manifest_raw)
    if manifest["schema_version"] != 1 or set(manifest["splits"]) != set(Split):
        raise ValueError("Expected a version 1 three-split dataset manifest")
    source_path = path.parent / manifest["source_manifest"]
    source_raw = source_path.read_bytes()
    source_hash = sha256(source_raw).hexdigest()
    if source_hash != manifest["source_manifest_sha256"]:
        raise ValueError("Source manifest checksum mismatch")
    filenames = {doc["filename"] for doc in json.loads(source_raw)["documents"]}
    rows = []
    hashes = {}
    for split in Split:
        entry = manifest["splits"][split]
        raw = (path.parent / entry["file"]).read_bytes()
        hashes[split] = sha256(raw).hexdigest()
        if hashes[split] != entry["sha256"]:
            raise ValueError(f"Dataset checksum mismatch: {split}")
        lines = raw.decode().splitlines()
        if not lines:
            raise ValueError(f"Empty evaluation split: {split}")
        for index, line in enumerate(lines, start=1):
            try:
                rows.append(_read_case(json.loads(line), split, filenames))
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError(f"{split} line {index}: {exc}") from exc
    _check_split_integrity(rows)
    return Dataset(
        _string(manifest["version"]),
        sha256(manifest_raw).hexdigest(),
        source_path,
        source_hash,
        hashes,
        tuple(rows),
    )
