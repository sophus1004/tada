"""원문 · 같은 글 · 원문 속성 · 정답 모양 · 코퍼스 내보내기의 세 층 테스트."""

import json
import zipfile

from fastapi import status
from sqlalchemy import func, select

from tada.modules.retrieval import origins
from tada.modules.retrieval.jobs import run_export_job
from tada.modules.retrieval.models import Document, Judgment, Query
from tada.system import exports as exports_service
from tada.system import jobs
from tada.system.text import make_text_hash
from tests.modules.retrieval.helpers import import_csv

API = "/api/v1/retrieval"

# 가상 회사 규정: 원문 칸(원문) · 원문 속성 칸(시행일). '규칙'과 'FAQ'에 같은 글(이월 5일)이 있다.
CARRY = "연차는 다음 해로 최대 5일까지 넘길 수 있다."
APPLY = "이월 신청은 12월 15일까지 한다."
USE_BY = "넘긴 연차는 다음 해 6월 30일까지 쓴다."
NOTICE = "연차 사용 촉진 통보는 7월에 한다."
HALF = "반차는 오전과 오후로 나눈다."
DOCUMENT_ROWS = [
    ["취업규칙", CARRY, "규칙", "2026-01-01"],
    ["취업규칙", APPLY, "규칙", "2026-01-01"],
    ["휴가 지침", USE_BY, "지침", "2025-07-01"],
    ["자주 묻는 질문", CARRY, "FAQ", ""],
    ["취업규칙", NOTICE, "규칙", "2026-01-01"],
    ["공지", HALF, "", ""],
]
DOCUMENT_MAPPING = {
    "shape": "documents",
    "text": "본문",
    "title": "제목",
    "group_column": "원문",
    "attribute_columns": ["시행일"],
}


async def _company(db_session) -> tuple[int, dict[str, int]]:
    """문서 여섯을 가져온다. (데이터셋 번호, {이름: 문서 번호})."""
    finished = await import_csv(
        db_session,
        header=["제목", "본문", "원문", "시행일"],
        rows=DOCUMENT_ROWS,
        mapping=DOCUMENT_MAPPING,
    )
    names = ["carry", "apply", "use_by", "faq_carry", "notice", "half"]
    ids = list(await db_session.scalars(select(Document.id).order_by(Document.id)))
    return finished.dataset_id, dict(zip(names, ids, strict=True))


async def _query(db_session, *, dataset_id: int, text: str, positives: list[int]) -> int:
    """질의 하나와 정답 판정들을 바로 넣는다."""
    query = Query(dataset_id=dataset_id, text=text, text_hash=make_text_hash(text))
    db_session.add(query)
    await db_session.flush()
    for document_id in positives:
        db_session.add(
            Judgment(query_id=query.id, document_id=document_id, dataset_id=dataset_id, grade=1)
        )
    await db_session.commit()
    return query.id


async def _shapes(db_session, *, dataset_id: int) -> dict[int, str]:
    rows = await db_session.execute(origins.answer_shapes(dataset_id))
    return {row.query_id: row.shape for row in rows}


def test_compute_layers_orders_chunks_and_picks_smallest_numbers():
    # 준비: 원문 1을 청크 2 · 3으로, 청크 3을 다시 4 · 5로 나눔 · 원문 칸 'x'의 문서 6 · 7 · 같은 본문 8
    rows = [
        origins.LayerRow(1, None, None, None, "a", active=False),
        origins.LayerRow(2, 1, 0, None, "b", active=True),
        origins.LayerRow(3, 1, 1, None, "c", active=False),
        origins.LayerRow(5, 3, 1, None, "e", active=True),
        origins.LayerRow(4, 3, 0, None, "d", active=True),
        origins.LayerRow(7, None, None, "x", "f", active=True),
        origins.LayerRow(6, None, None, "x", "b", active=True),
        origins.LayerRow(8, None, None, None, "f", active=True),
        origins.LayerRow(9, None, None, None, "g", active=False),
    ]

    # 실행
    layers = origins.compute_layers(rows)

    # 확인
    assert {doc: layers.origin[doc] for doc in (2, 4, 5)} == {2: 1, 4: 1, 5: 1}
    assert layers.members[1] == [2, 4, 5]
    assert [layers.order[doc] for doc in (2, 4, 5)] == [0, 1, 2]
    assert layers.origin[6] == layers.origin[7] == 6
    assert layers.origin_by == {1: "split", 6: "group", 8: "single"}
    assert layers.parts == {1: 3, 6: 2, 8: 1}
    assert layers.same_body[6] == 2
    assert layers.same_body[7] == layers.same_body[8] == 7
    assert 9 not in layers.origin
    assert layers.roots[5] == 1


async def test_import_keeps_attribute_columns_out_of_extra(db_session):
    # 실행
    _dataset_id, ids = await _company(db_session)

    # 확인: 빈 값은 두지 않고, 속성 칸은 남는 열(extra)에 들지 않는다.
    carry = await db_session.get(Document, ids["carry"])
    faq = await db_session.get(Document, ids["faq_carry"])
    assert carry.attributes == {"시행일": "2026-01-01"}
    assert carry.group_key == "규칙"
    assert "시행일" not in carry.extra
    assert faq.attributes == {}


async def test_answer_shapes_separate_four_cases(db_session):
    # 준비
    dataset_id, ids = await _company(db_session)
    single = await _query(db_session, dataset_id=dataset_id, text="반차", positives=[ids["half"]])
    one_origin = await _query(
        db_session,
        dataset_id=dataset_id,
        text="이월 신청과 촉진",
        positives=[ids["apply"], ids["notice"]],
    )
    repeated = await _query(
        db_session, dataset_id=dataset_id, text="이월 일수", positives=[ids["carry"]]
    )
    covered = await _query(
        db_session,
        dataset_id=dataset_id,
        text="이월 일수와 신청",
        positives=[ids["faq_carry"], ids["apply"]],
    )
    scattered = await _query(
        db_session,
        dataset_id=dataset_id,
        text="이월 일수와 사용 기한",
        positives=[ids["carry"], ids["use_by"]],
    )

    # 실행
    shapes = await _shapes(db_session, dataset_id=dataset_id)

    # 확인: 판정한 문서가 FAQ · 규칙이어도 규칙 하나가 두 조각을 모두 가지면 흩어지지 않았다.
    assert shapes == {
        single: "single",
        one_origin: "one_origin",
        repeated: "repeated",
        covered: "repeated",
        scattered: "scattered",
    }


async def test_overview_counts_answer_shapes_of_included_queries(client, db_session):
    # 준비
    dataset_id, ids = await _company(db_session)
    await _query(db_session, dataset_id=dataset_id, text="반차", positives=[ids["half"]])
    scattered = await _query(
        db_session,
        dataset_id=dataset_id,
        text="이월 일수와 사용 기한",
        positives=[ids["carry"], ids["use_by"]],
    )
    await _query(
        db_session,
        dataset_id=dataset_id,
        text="이월 일수와 사용 기한은",
        positives=[ids["carry"], ids["use_by"]],
    )
    await client.patch(f"{API}/queries/{scattered}", json={"excluded": True, "row_version": 1})

    # 실행
    response = await client.get(f"{API}/datasets/{dataset_id}/overview")

    # 확인: 학습에서 뺀 질의는 세지 않는다.
    assert response.status_code == status.HTTP_200_OK
    bins = {item["key"]: item["count"] for item in response.json()["answer_shapes"]}
    assert bins == {"single": 1, "one_origin": 0, "repeated": 0, "scattered": 1}


async def test_overview_has_no_answer_shapes_without_positives(client, db_session):
    # 준비
    dataset_id, _ids = await _company(db_session)

    # 실행
    response = await client.get(f"{API}/datasets/{dataset_id}/overview")

    # 확인
    assert response.json()["answer_shapes"] == []


async def test_list_queries_filters_by_answer_shape(client, db_session):
    # 준비
    dataset_id, ids = await _company(db_session)
    await _query(db_session, dataset_id=dataset_id, text="반차", positives=[ids["half"]])
    scattered = await _query(
        db_session,
        dataset_id=dataset_id,
        text="이월 일수와 사용 기한",
        positives=[ids["carry"], ids["use_by"]],
    )

    # 실행
    response = await client.get(f"{API}/datasets/{dataset_id}/queries?answer=scattered")

    # 확인
    assert response.status_code == status.HTTP_200_OK
    assert [item["id"] for item in response.json()["items"]] == [scattered]
    assert response.json()["total"] == 1


async def test_list_queries_returns_422_for_unknown_answer_shape(client, db_session):
    # 준비
    dataset_id, _ids = await _company(db_session)

    # 실행
    response = await client.get(f"{API}/datasets/{dataset_id}/queries?answer=everywhere")

    # 확인
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT


async def test_document_detail_shows_origin_siblings_and_same_body(client, db_session):
    # 준비
    _dataset_id, ids = await _company(db_session)

    # 실행
    response = await client.get(f"{API}/documents/{ids['apply']}")

    # 확인: 원문 칸 '규칙'의 조각 셋 · 번호는 가장 작은 문서
    assert response.status_code == status.HTTP_200_OK
    detail = response.json()
    assert detail["document"]["attributes"] == {"시행일": "2026-01-01"}
    assert detail["layers"]["origin"] == ids["carry"]
    assert detail["layers"]["order"] == 1
    assert detail["layers"]["parts"] == 3
    assert detail["layers"]["origin_by"] == "group"
    assert [item["id"] for item in detail["siblings"]] == [ids["carry"], ids["notice"]]
    assert detail["layers"]["same_body"] == []
    carry = (await client.get(f"{API}/documents/{ids['carry']}")).json()
    assert [item["id"] for item in carry["layers"]["same_body"]] == [ids["faq_carry"]]


async def test_split_chunks_inherit_attributes_and_keep_origin_order(client, db_session):
    # 준비: 원문 칸 없이 속성만 고른 긴 문서 하나
    text = "\n".join(f"{index}번째 문장은 휴가 규정의 한 줄이다." for index in range(120))
    await import_csv(
        db_session,
        header=["제목", "본문", "부서"],
        rows=[["휴가 규정", text, "인사팀"]],
        mapping={
            "shape": "documents",
            "text": "본문",
            "title": "제목",
            "attribute_columns": ["부서"],
        },
    )
    original = await db_session.scalar(select(Document.id))

    # 실행
    split = await client.post(f"{API}/documents/{original}/split")

    # 확인
    assert split.status_code == status.HTTP_200_OK
    chunks = list(
        await db_session.scalars(
            select(Document).where(Document.source_document_id == original).order_by(Document.id)
        )
    )
    assert len(chunks) >= 2
    assert all(chunk.attributes == {"부서": "인사팀"} for chunk in chunks)
    last = (await client.get(f"{API}/documents/{chunks[-1].id}")).json()
    assert last["layers"]["origin"] == original
    assert last["layers"]["origin_by"] == "split"
    assert last["layers"]["order"] == len(chunks) - 1
    assert [item["id"] for item in last["siblings"]] == [chunk.id for chunk in chunks[:-1]]
    replaced = (await client.get(f"{API}/documents/{original}")).json()
    assert replaced["layers"] is None


async def test_export_corpus_writes_layers_and_origins(client, db_session):
    # 준비: 원문 칸 문서들 + 나눈 긴 문서 하나
    dataset_id, ids = await _company(db_session)
    text = "\n".join(f"{index}번째 문장은 휴가 규정의 한 줄이다." for index in range(120))
    await import_csv(
        db_session,
        header=["제목", "본문"],
        rows=[["휴가 규정", text]],
        mapping={"shape": "documents", "text": "본문", "title": "제목"},
        dataset_id=dataset_id,
    )
    long_id = await db_session.scalar(select(Document.id).where(Document.text == text))
    await client.post(f"{API}/documents/{long_id}/split")

    # 실행
    response = await client.post(
        f"{API}/datasets/{dataset_id}/exports", json={"formats": ["corpus"]}
    )
    [made] = response.json()
    await run_export_job(await jobs.get_job(db_session, job_id=made["job_id"]))

    # 확인
    _export, path = await exports_service.find_file(db_session, export_id=made["id"])
    with zipfile.ZipFile(path) as archive:
        corpus = {
            line["_id"]: line
            for line in map(json.loads, archive.read("corpus.jsonl").decode().splitlines())
        }
        origin_lines = {
            line["_id"]: line
            for line in map(json.loads, archive.read("origins.jsonl").decode().splitlines())
        }
        rules = json.loads(archive.read("rules.json"))
    apply = corpus[str(ids["apply"])]
    assert apply["origin"] == str(ids["carry"])
    assert apply["order"] == 1
    assert apply["metadata"]["attributes"] == {"시행일": "2026-01-01"}
    assert corpus[str(ids["faq_carry"])]["same_body"] == str(ids["carry"])
    assert str(long_id) not in corpus
    chunks = [line for line in corpus.values() if line["origin"] == str(long_id)]
    assert sorted(line["order"] for line in chunks) == list(range(len(chunks)))
    assert origin_lines[str(long_id)]["text"] == text
    assert origin_lines[str(long_id)]["by"] == "split"
    assert origin_lines[str(ids["carry"])]["parts"] == 3
    assert origin_lines[str(ids["carry"])]["text"] == f"{CARRY}\n\n{APPLY}\n\n{NOTICE}"
    assert rules["version"] == 2
    assert set(rules["layers"]) == {"origin", "order", "same_body", "metadata.attributes"}
    assert rules["origins"] == {"group": 3, "split": 1, "single": 1}


# ---------- 코퍼스 탭 ----------


async def _scattered_and_single(
    db_session, *, dataset_id: int, ids: dict[str, int]
) -> tuple[int, int]:
    """흩어진 질의(규칙의 이월 + 지침의 사용 기한) · 하나 질의(반차)."""
    scattered = await _query(
        db_session,
        dataset_id=dataset_id,
        text="이월 일수와 사용 기한",
        positives=[ids["carry"], ids["use_by"]],
    )
    single = await _query(db_session, dataset_id=dataset_id, text="반차", positives=[ids["half"]])
    return scattered, single


async def test_origin_summary_counts_origins_documents_and_same_body(client, db_session):
    # 준비: 원문 칸 원문 셋(규칙 3 · 지침 · FAQ) · 문서 하나(공지) + 나눈 긴 문서 · 질의 둘
    dataset_id, ids = await _company(db_session)
    text = "\n".join(f"{index}번째 문장은 휴가 규정의 한 줄이다." for index in range(120))
    await import_csv(
        db_session,
        header=["제목", "본문"],
        rows=[["휴가 규정", text]],
        mapping={"shape": "documents", "text": "본문", "title": "제목"},
        dataset_id=dataset_id,
    )
    long_id = await db_session.scalar(select(Document.id).where(Document.text == text))
    await client.post(f"{API}/documents/{long_id}/split")
    await _scattered_and_single(db_session, dataset_id=dataset_id, ids=ids)
    chunk_count = await db_session.scalar(
        select(func.count()).where(Document.source_document_id == long_id)
    )

    # 실행
    response = await client.get(f"{API}/datasets/{dataset_id}/origins/summary")

    # 확인
    assert response.status_code == status.HTTP_200_OK
    assert response.json() == {
        "origins": 5,
        "by_group": 3,
        "by_split": 1,
        "by_single": 1,
        "documents": 6 + chunk_count,
        "max_parts": max(3, chunk_count),
        "same_groups": 1,
        "same_documents": 2,
        "attribute_columns": ["시행일"],
        "with_attributes": 2,
        "answer_shapes": {"scattered": 1, "single": 1},
    }


async def test_list_origins_sorts_by_parts_and_filters(client, db_session):
    # 준비
    dataset_id, ids = await _company(db_session)
    await _scattered_and_single(db_session, dataset_id=dataset_id, ids=ids)

    # 실행
    response = await client.get(f"{API}/datasets/{dataset_id}/origins")
    single = await client.get(f"{API}/datasets/{dataset_id}/origins?by=single")
    by_attribute = await client.get(f"{API}/datasets/{dataset_id}/origins?q=2025")
    by_queries = await client.get(f"{API}/datasets/{dataset_id}/origins?sort=queries")

    # 확인: 조각 많은 원문 먼저, 같으면 번호 순
    assert response.status_code == status.HTTP_200_OK
    body = response.json()
    assert body["total"] == 4
    assert [item["id"] for item in body["items"]] == [
        ids["carry"],
        ids["use_by"],
        ids["faq_carry"],
        ids["half"],
    ]
    rule = body["items"][0]
    assert rule == {
        "id": ids["carry"],
        "title": "취업규칙",
        "snippet": CARRY,
        "origin_by": "group",
        "group_key": "규칙",
        "parts": 3,
        "same_body": 1,
        "queries": 1,
        "attributes": {"시행일": "2026-01-01"},
    }
    assert [item["id"] for item in single.json()["items"]] == [ids["half"]]
    assert [item["id"] for item in by_attribute.json()["items"]] == [ids["use_by"]]
    assert by_queries.json()["items"][-1]["id"] == ids["faq_carry"]


async def test_list_answer_queries_puts_scattered_first_with_counts(client, db_session):
    # 준비
    dataset_id, ids = await _company(db_session)
    scattered, single = await _scattered_and_single(db_session, dataset_id=dataset_id, ids=ids)

    # 실행
    response = await client.get(f"{API}/datasets/{dataset_id}/origins/queries")
    only_single = await client.get(f"{API}/datasets/{dataset_id}/origins/queries?shape=single")

    # 확인: 이월 글은 규칙 · FAQ에 있어 조각 둘이 원문 셋에 있다.
    assert response.status_code == status.HTTP_200_OK
    body = response.json()
    assert body["counts"] == {"scattered": 1, "single": 1}
    assert body["items"][0] == {
        "id": scattered,
        "text": "이월 일수와 사용 기한",
        "shape": "scattered",
        "pieces": 2,
        "origins": 3,
    }
    assert [item["id"] for item in only_single.json()["items"]] == [single]
    assert only_single.json()["total"] == 1


async def test_origin_graph_shows_chunks_in_order_same_body_and_queries(client, db_session):
    # 준비
    dataset_id, ids = await _company(db_session)
    scattered, _single = await _scattered_and_single(db_session, dataset_id=dataset_id, ids=ids)

    # 실행
    response = await client.get(f"{API}/datasets/{dataset_id}/origins/{ids['carry']}/graph")

    # 확인: 고른 원문의 조각 셋(차례대로) + 같은 글로 이어진 FAQ의 조각
    assert response.status_code == status.HTTP_200_OK
    graph = response.json()
    assert [
        (origin["id"], origin["selected"], origin["hidden"]) for origin in graph["origins"]
    ] == [
        (ids["carry"], True, 0),
        (ids["faq_carry"], False, 0),
    ]
    assert [(chunk["document"]["id"], chunk["order"]) for chunk in graph["chunks"]] == [
        (ids["carry"], 0),
        (ids["apply"], 1),
        (ids["notice"], 2),
        (ids["faq_carry"], 0),
    ]
    faq_chunk = graph["chunks"][-1]
    assert faq_chunk["body"] == ids["carry"]
    assert graph["chunks"][0]["positives"] == 1
    assert {body["id"]: body["documents"] for body in graph["bodies"]}[ids["carry"]] == 2
    assert len(graph["bodies"]) == 3
    assert [query["id"] for query in graph["queries"]] == [scattered]
    assert graph["queries"][0]["shape"] == "scattered"
    assert graph["query_total"] == 1
    assert graph["hidden_documents"] == 0
    assert graph["query"] is None


async def test_origin_graph_counts_hidden_when_over_origin_limit(client, db_session, monkeypatch):
    # 준비: 다른 원문을 하나도 그리지 않게
    dataset_id, ids = await _company(db_session)
    monkeypatch.setattr(origins, "GRAPH_ORIGINS_SHOWN", 0)

    # 실행
    response = await client.get(f"{API}/datasets/{dataset_id}/origins/{ids['carry']}/graph")

    # 확인
    graph = response.json()
    assert [origin["id"] for origin in graph["origins"]] == [ids["carry"]]
    assert graph["hidden_documents"] == 1


async def test_query_graph_marks_positive_and_same_body_pieces(client, db_session):
    # 준비
    dataset_id, ids = await _company(db_session)
    scattered, _single = await _scattered_and_single(db_session, dataset_id=dataset_id, ids=ids)

    # 실행
    response = await client.get(f"{API}/queries/{scattered}/graph")

    # 확인: 정답이 든 원문(규칙 · 지침) 먼저, 판정 없는 같은 글(FAQ)은 same
    assert response.status_code == status.HTTP_200_OK
    graph = response.json()
    assert graph["query"] == {
        "id": scattered,
        "text": "이월 일수와 사용 기한",
        "shape": "scattered",
        "pieces": 2,
        "origins": 3,
    }
    assert [origin["id"] for origin in graph["origins"]] == [
        ids["carry"],
        ids["use_by"],
        ids["faq_carry"],
    ]
    marks = {chunk["document"]["id"]: (chunk["mark"], chunk["piece"]) for chunk in graph["chunks"]}
    assert marks == {
        ids["carry"]: ("positive", 1),
        ids["apply"]: (None, None),
        ids["notice"]: (None, None),
        ids["use_by"]: ("positive", 2),
        ids["faq_carry"]: ("same", 1),
    }
    assert {body["id"]: body["piece"] for body in graph["bodies"]}[ids["carry"]] == 1
    assert graph["queries"] == []


async def test_query_graph_is_empty_without_positives(client, db_session):
    # 준비
    dataset_id, _ids = await _company(db_session)
    lonely = await _query(db_session, dataset_id=dataset_id, text="정답 없는 질의", positives=[])

    # 실행
    response = await client.get(f"{API}/queries/{lonely}/graph")

    # 확인
    graph = response.json()
    assert graph["origins"] == []
    assert graph["query"]["shape"] is None


async def test_origin_graph_returns_404_when_number_is_not_an_origin(client, db_session):
    # 준비: '이월 신청'은 규칙 원문의 조각이지 원문 번호가 아니다.
    dataset_id, ids = await _company(db_session)

    # 실행
    member = await client.get(f"{API}/datasets/{dataset_id}/origins/{ids['apply']}/graph")
    missing = await client.get(f"{API}/datasets/{dataset_id}/origins/999999/graph")

    # 확인
    assert member.status_code == status.HTTP_404_NOT_FOUND
    assert member.json() == {"detail": "원문을 찾을 수 없습니다."}
    assert missing.status_code == status.HTTP_404_NOT_FOUND


async def test_list_origins_returns_422_for_unknown_sort(client, db_session):
    # 준비
    dataset_id, _ids = await _company(db_session)

    # 실행
    response = await client.get(f"{API}/datasets/{dataset_id}/origins?sort=size")

    # 확인
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
