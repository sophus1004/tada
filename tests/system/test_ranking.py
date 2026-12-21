"""검색 목록과 정답 순위의 동점 규칙."""

import numpy as np
import pytest

from tada.system.ranking import answer_ranks, ndcg_at, top_indices


@pytest.mark.parametrize("count", [2, 16, 17, 200])
def test_ties_use_document_order_even_at_the_cutoff(count):
    scores = np.ones(count)
    ids = list(range(count))
    ranks = answer_ranks(scores, ids)
    assert top_indices(scores, 10) == ids[:10]
    assert list(ranks.values()) == list(range(1, count + 1))
    assert ndcg_at(ranks, dict.fromkeys(ids, 1)) == pytest.approx(1.0)


def test_top_and_ranks_match_stable_sort():
    scores = np.random.default_rng(2026).integers(0, 7, size=1000).astype(float)
    order = np.argsort(-scores, kind="stable").tolist()
    for limit in (0, 1, 10, 999, 1001):
        assert top_indices(scores, limit) == order[:limit]
    for ids in (order[:4], list(range(1000))):
        assert answer_ranks(scores, ids) == {doc: order.index(doc) + 1 for doc in ids}


def test_bad_scores_are_not_ranked():
    with pytest.raises(ValueError):
        top_indices(np.array([0.1, np.nan]), 1)
