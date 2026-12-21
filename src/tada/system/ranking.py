"""검색 학습, 검증, 추론에서 공유하는 순서와 지표. 동점이면 코퍼스 순서(문서 번호순)를 따른다."""

import math
from collections.abc import Iterable

import numpy as np

RANK_AT = 10


def top_indices(scores: np.ndarray, limit: int) -> list[int]:
    """상위 경계와 동점인 문서를 앞에서부터 채운다. 전체 코퍼스를 정렬하지 않는다."""
    count = min(limit, len(scores))
    if count <= 0:
        return []
    if not np.isfinite(scores).all():
        raise ValueError("검색 점수에 유한하지 않은 값이 있습니다.")
    cutoff = np.partition(scores, -count)[-count]
    ahead = np.flatnonzero(scores > cutoff)
    ordered = ahead[np.argsort(-scores[ahead], kind="stable")]
    tied = np.flatnonzero(scores == cutoff)[: count - len(ahead)]
    return ordered.tolist() + tied.tolist()


def answer_ranks(scores: np.ndarray, documents: Iterable[int]) -> dict[int, int]:
    """정답이 많으면 역순위 배열을 한 번 만들고, 소수면 해당 문서의 앞자리만 센다."""
    ids = list(documents)
    if len(ids) > 16:
        order = np.argsort(-scores, kind="stable")
        ranks = np.empty_like(order)
        ranks[order] = np.arange(1, len(order) + 1)
        return {doc: int(ranks[doc]) for doc in ids}
    return {
        doc: 1
        + int(np.count_nonzero(scores > scores[doc]))
        + int(np.count_nonzero(scores[:doc] == scores[doc]))
        for doc in ids
    }


def answer_units(
    ranks: dict[int, int], grades: dict[int, int], units: dict[int, int] | None
) -> tuple[dict[int, int], dict[int, int]]:
    """정답 묶음마다 (가장 위의 순위, 가장 높은 등급). 순위를 모르는 묶음은 순위 칸에 없다."""
    unit_rank: dict[int, int] = {}
    unit_grade: dict[int, int] = {}
    for document, grade in grades.items():
        unit = units.get(document, document) if units else document
        unit_grade[unit] = max(unit_grade.get(unit, 0), grade)
        if document in ranks:
            unit_rank[unit] = min(unit_rank.get(unit, ranks[document]), ranks[document])
    return unit_rank, unit_grade


def ndcg_at(
    ranks: dict[int, int], grades: dict[int, int], units: dict[int, int] | None = None
) -> float:
    """nDCG@10: 이득 = 판정 등급, 할인 = log2(순위 + 1) (BEIR의 ndcg_cut_10과 같음).

    한 정답 묶음(units: 문서 → 묶음, 같은 글 · 근접 중복)은 정답 하나로 센다(가장 위의 자리 · 가장 높은 등급).
    TADA가 평가 점수를 세는 규칙과 같다(복사본마다 세면 같은 글이 많은 정답에서 점수가 틀어진다).
    """
    return unit_ndcg(*answer_units(ranks, grades, units))


def unit_ndcg(unit_rank: dict[int, int], unit_grade: dict[int, int]) -> float:
    dcg = sum(
        unit_grade[unit] / math.log2(rank + 1)
        for unit, rank in unit_rank.items()
        if rank <= RANK_AT
    )
    best = sorted(unit_grade.values(), reverse=True)[:RANK_AT]
    ideal = sum(grade / math.log2(position + 2) for position, grade in enumerate(best))
    return dcg / ideal if ideal else 0.0
