"""Native Qdrant BM25 over the indexed chunk text payload."""

from dataclasses import dataclass
from math import isfinite

from qdrant_client import models

BM25_FIELD = "text"
BM25_INDEX = models.TextIndexParams(
    type=models.TextIndexType.TEXT,
    tokenizer=models.TokenizerType.CODE,
    lowercase=True,
    scoring=models.TextScoringParams(type=models.TextScoringType.BM25),
)


def has_bm25_index(info: models.CollectionInfo) -> bool:
    index = info.payload_schema.get(BM25_FIELD)
    return index is not None and index.params == BM25_INDEX


@dataclass(frozen=True, slots=True)
class Bm25Config:
    k1: float = 1.2
    b: float = 0.75

    def __post_init__(self) -> None:
        if not isfinite(self.k1) or self.k1 < 0 or not 0 <= self.b <= 1:
            raise ValueError("BM25 requires finite k1 >= 0 and 0 <= b <= 1")

    def query(self, text: str) -> models.TextQuery:
        return models.TextQuery(
            text=models.TextQueryInput(
                query=text,
                scoring=models.TextQueryScoring(
                    bm25=models.Bm25Params(k=self.k1, b=self.b)
                ),
            ),
        )
