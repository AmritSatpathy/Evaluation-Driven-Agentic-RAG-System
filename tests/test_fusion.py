from math import isclose

import pytest

from evaluation_driven_agentic_rag_system.retrieval.fusion import reciprocal_rank_fusion


def test_rrf_matches_manual_one_based_example_with_repeated_keys():
    result = reciprocal_rank_fusion([["a", "a", "b", "c"], ["b", "d", "a"]], k=2)
    expected = {
        "a": 1 / 3 + 1 / 5,
        "b": 1 / 4 + 1 / 3,
        "c": 1 / 5,
        "d": 1 / 4,
    }
    assert [item.key for item in result] == ["b", "a", "d", "c"]
    assert all(isclose(item.score, expected[item.key]) for item in result)


def test_rrf_ties_weighting_and_empty_candidates():
    assert [hit.key for hit in reciprocal_rank_fusion([["b"], ["a"]], k=0)] == [
        "a",
        "b",
    ]
    result = reciprocal_rank_fusion([["b"], ["a"]], k=0, weights=(3, 1))
    assert [(hit.key, hit.score) for hit in result] == [("b", 3), ("a", 1)]
    assert reciprocal_rank_fusion([[], []]) == []
    with pytest.raises(ValueError, match="weight per ranking"):
        reciprocal_rank_fusion([["a"]], weights=(1.0, 1.0))
    with pytest.raises(ValueError, match="positive"):
        reciprocal_rank_fusion([["a"]], weights=(float("nan"),))
