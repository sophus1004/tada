"""Local cross-encoder and preview contracts. No network or model downloads."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from dent.modules.retrieval import rerank
from dent.modules.retrieval.schemas import SearchPreviewCreate
from dent.modules.retrieval.search_index import Match
from dent.modules.retrieval.search_order import Order
from tests.modules.retrieval.test_combined import PARTS, prepare


def test_literal_does_not_use_a_model():
    with pytest.raises(ValidationError):
        SearchPreviewCreate(text="검색", mode="literal", rerank=True)
    assert not SearchPreviewCreate(text="검색", mode="semantic").rerank


def ranked(rows, qs, values, bodies=None, organized=False):
    bodies = bodies or {row.document_id: "문서" for row in rows}
    matrix = {i: dict(enumerate(scores, 1)) for i, scores in enumerate(values)}
    return rerank.reorder(
        rows, dict(enumerate(qs)), matrix, Order(bodies, None) if organized else None, set(), bodies
    )[0]


def test_each_part_and_its_exception_survive_a_shared_winner():
    rows = [Match(i, 0.5) for i in range(1, 5)]
    rows[1].parts = [1]
    result = ranked(
        rows, ["전체", "일반 규정", "예외 규정"], [[1, 2, 3, 5], [7, 4, 1, 0], [7, 0, 4, 1]]
    )
    assert [r.document_id for r in result] == [1, 2, 3, 4]
    assert result[0].parts == [1, 2]
    assert rows[1].parts == [1] and not rows[0].parts


def test_keeps_counterpart_and_preserves_existing_scores():
    rows = [Match(i, 0.5) for i in range(1, 5)]
    rows[3].paired_with = 3
    out = ranked(rows, ["요금"], [[6, 1, 3, 4]])
    assert [r.document_id for r in out] == [1, 4, 3, 2]
    assert out[2].paired_with == 4 and out[2].score == 0.5
    out = ranked(rows, ["요금", "일반", "단체"], [[6, 4, 3, 0], [8, 2, 0, 0], [1, 9, 0, 0]])
    assert [r.document_id for r in out[:2]] == [1, 2]


def test_conflict_does_not_displace_a_much_more_relevant_original():
    rows = [Match(i, 0.5) for i in range(1, 5)]
    rows[3].paired_with = 3
    out = ranked(rows, ["요금"], [[6, 5, -3, -3]])
    assert [r.document_id for r in out] == [1, 2, 3, 4]


def test_personal_and_group_conditions():
    rows = [Match(1, 0.5), Match(2, 0.4)]
    bodies = {1: "단체는 3시 입장", 2: "개인은 4시 입장"}
    assert ranked(rows, ["개인 입장"], [[4, 3]], bodies)[0].document_id == 2
    assert ranked(rows, ["개인과 단체의 입장"], [[4, 3]], bodies)[0].document_id == 1


def test_close_scores_preserve_first_hit_but_strong_signal_can_replace_it():
    rows = [Match(1, 0.8), Match(2, 0.7)]
    assert ranked(rows, ["요금"], [[1, 2]])[0].document_id == 1
    assert ranked(rows, ["요금"], [[1, 5]])[0].document_id == 2


def test_protected_two_and_boundary_pair():
    rows = [Match(i, 0.5) for i in range(1, 5)]
    rows[3].paired_with = 3
    assert [m.document_id for m in ranked(rows, ["요금"], [[5, 4, 3, 3]])] == [1, 2, 3, 4]
    rows[3].paired_with = 2
    assert [m.document_id for m in ranked(rows, ["요금"], [[5, 3, 4, 3]])] == [1, 2, 4, 3]


def test_dates_and_day_are_respected():
    rows = [Match(i, 0.5) for i in range(1, 3)]
    bodies = {
        1: "센터 요금 (시행 2024-05-01) 개인 900원",
        2: "센터 요금 (시행 2026-03-01) 개인 1200원",
    }
    assert ranked(rows, ["현재 요금"], [[8, 1]], bodies, True)[0].document_id == 2
    assert ranked(rows, ["2024년 요금"], [[1, 8]], bodies, True)[0].document_id == 1
    assert (
        ranked(rows, ["월요일 첫차"], [[4, 3]], {1: "일요일에 출발", 2: "월요일에 출발"})[
            0
        ].document_id
        == 2
    )
    assert (
        ranked(rows, ["월요일과 일요일 첫차"], [[4, 3]], {1: "일요일에 출발", 2: "월요일에 출발"})[
            0
        ].document_id
        == 1
    )


@pytest.mark.parametrize("failure", ["missing", "busy", "broken", "nan", "length", "timeout"])
async def test_unavailable_or_invalid_returns_the_same_objects(monkeypatch, failure):
    rows = [Match(1, 0.6), Match(2, 0.5)]
    monkeypatch.setattr(rerank, "folder", lambda: None if failure == "missing" else Path("."))

    def fail(path, pairs):
        if failure == "busy":
            raise BlockingIOError
        if failure == "broken":
            raise RuntimeError("private model path")
        if failure == "nan":
            return [(float("nan"), False)] * 2
        return []

    monkeypatch.setattr(rerank.local, "predict", fail)
    if failure == "timeout":
        monkeypatch.setattr(rerank, "TIMEOUT_S", 0)
    warnings = []
    got, info, scores = await rerank.apply(
        rows, ["질문"], {1: "첫째", 2: "둘째"}, [], None, set(), warnings
    )
    assert got is rows and not scores
    assert info.status == ("unavailable" if failure == "missing" else "failed")
    assert warnings and "private" not in warnings[0]


async def test_skip_and_partial_subquestion(monkeypatch):
    rows = [Match(1, 0.6), Match(2, 0.5)]
    monkeypatch.setattr(rerank, "folder", lambda: Path("."))
    seen = []

    def predict(path, pairs):
        seen.extend(pairs)
        return [(1, True), (3, False), (4, False), (1, False)]

    monkeypatch.setattr(rerank.local, "predict", predict)
    warnings = []
    for count in (0, 1, 2):
        got, info, _ = await rerank.apply(
            rows[:count],
            ["전체", "성공", "실패"],
            {1: "첫째", 2: "둘째"},
            [2],
            None,
            set(),
            warnings,
        )
        if count < 2:
            assert info.status == "skipped"
    assert seen == [("전체", "첫째"), ("전체", "둘째"), ("성공", "첫째"), ("성공", "둘째")]
    assert info.truncated == 1 and warnings and got[0].parts == [1]


@pytest.mark.parametrize("mode", ["hybrid", "semantic"])
async def test_api_opt_in_comparison_and_automatic_fallback(client, db_session, monkeypatch, mode):
    url, body = await prepare(client, db_session, monkeypatch)
    body["mode"] = mode
    if mode == "semantic":
        del body["version"], body["run_id"]
    body["parts"] = PARTS
    original = (await client.post(url, json=body)).json()
    assert original["rerank"] is None
    body["rerank"] = True
    monkeypatch.setattr(rerank, "folder", lambda: None)
    failed = (await client.post(url, json=body)).json()
    assert failed["hits"] == original["hits"] and failed["warnings"]
    monkeypatch.setattr(rerank, "folder", lambda: Path("."))
    monkeypatch.setattr(
        rerank.local,
        "predict",
        lambda path, pairs: [(float(i), False) for i, _ in enumerate(pairs)],
    )
    out = (await client.post(url, json=body)).json()
    assert out["rerank"]["status"] == "applied"
    assert out["before_rerank"] == original["hits"]
    assert out["snapshot"] != original["snapshot"]
    for k in ["baseline", "split_originals", "unsplit"]:
        assert out[k] == original[k]
    assert all(h["previous_rank"] and h["rerank_score"] is not None for h in out["hits"])
