"""학습 전 검색 API. 실제 문서 · 원문 · pgvector 캐시를 쓰고 임베딩 서버 응답만 대신한다."""

from datetime import UTC, datetime

import pytest
from fastapi import status
from sqlalchemy import func, select, update

from dent.modules.retrieval import preview
from dent.modules.retrieval.models import DatasetSettings, Document, Query
from dent.modules.retrieval.schemas import SearchPreviewCreate
from dent.system import embedding
from dent.system.models import Dataset, Embedding
from dent.system.text import make_text_hash
from tests.modules.retrieval.helpers import connect_embedding, import_csv
from tests.system.helpers import vector_transport

API = "/api/v1/retrieval/datasets/{}/search/preview"


async def _dataset(db_session):
    imported = await import_csv(
        db_session,
        header=["제목", "본문", "원문"],
        rows=[
            ["할인", "여름 할인 50%_OFF", "기획"],
            ["숙박", "여름 숙박 예약", "기획"],
            ["기차", "여름 할인 50만원 OFF", "교통"],
            ["취소", "예약 취소 수수료", "취소"],
        ],
        mapping={"shape": "documents", "text": "본문", "title": "제목", "group_column": "원문"},
    )
    return imported.dataset_id


async def test_literal_filters_body_merges_parts_and_keeps_original_rank(client, db_session):
    path = API.format(await _dataset(db_session))
    response = await client.post(
        path, json={"mode": "literal", "text": " 여름 ", "parts": ["취소", "숙박", "예약"]}
    )
    assert response.status_code == status.HTTP_200_OK
    result = response.json()
    assert result["model"] is None
    assert result["documents"] == 4
    assert result["text"] == "여름"
    assert [hit["title"] for hit in result["baseline"]] == ["할인", "숙박", "기차"]
    assert all(hit["parts"] == [] for hit in result["baseline"])
    first, second, third = result["hits"]
    assert [hit["title"] for hit in result["hits"]] == ["취소", "숙박", "할인"]
    assert first["parts"] == [1]
    assert second["parts"] == [2, 3]
    assert second["origin"] == third["document_id"] != second["document_id"]
    assert third["rank"] == 3 and third["score"] is None and third["parts"] == []

    escaped = await client.post(path, json={"mode": "literal", "text": "50%_off"})
    assert [hit["title"] for hit in escaped.json()["hits"]] == ["할인"]
    missing = await client.post(path, json={"mode": "literal", "text": "기차"})
    assert missing.json()["hits"] == []  # 제목만 일치
    assert await db_session.scalar(select(func.count()).select_from(Embedding)) == 0


async def test_long_body_has_separate_excerpts_for_original_and_part(client, db_session):
    text = "등록비 20원 " + "한글" * 800 + " 신청일 50%_OFF"
    imported = await import_csv(
        db_session, header=["본문"], rows=[[text]], mapping={"shape": "documents", "text": "본문"}
    )
    response = await client.post(
        API.format(imported.dataset_id),
        json={"mode": "literal", "text": "등록비", "parts": ["50%_off", "안내"]},
    )
    data = response.json()
    assert data["baseline"][0]["text"].startswith("등록비")
    hit = data["hits"][0]
    assert hit["text"].endswith("50%_OFF")
    assert len(hit["text"]) <= preview.EXCERPT_LENGTH + 2
    original = await client.get(f"/api/v1/retrieval/documents/{hit['document_id']}/original")
    assert original.json()["text"] == text


async def test_semantic_reuses_current_model_and_caches_only_training_texts(
    client, db_session, monkeypatch
):
    dataset_id = await _dataset(db_session)
    await connect_embedding(db_session)
    await embedding.register_model(db_session, name="대상", dim=2)
    await db_session.execute(
        update(DatasetSettings)
        .where(DatasetSettings.dataset_id == dataset_id)
        .values(target_model="대상")
    )
    await db_session.execute(
        update(Document)
        .where(Document.title == "할인")
        .values(input_text="학습용", input_hash=make_text_hash("학습용"))
    )
    await db_session.commit()

    calls = []
    values = {"주제": [9, 0], "학습용": [1, 0], "취소 예약 취소 수수료": [0, 2], "환불": [0, 3]}

    async def fake(connection, texts, **kwargs):
        assert connection.model == "대상"
        calls.append(texts)
        return [values.get(text, [-1, 1]) for text in texts]

    monkeypatch.setattr(embedding, "embed_texts", fake)
    path = API.format(dataset_id)
    body = {"mode": "semantic", "text": "주제", "parts": ["환불", "기타"]}
    response = await client.post(path, json=body)
    assert response.status_code == status.HTTP_200_OK
    result = response.json()
    assert result["model"] == "대상"
    assert result["hits"][0]["title"] == "취소"
    assert result["hits"][0]["score"] == pytest.approx(1)
    assert result["baseline"][0]["text"] == "여름 할인 50%_OFF"
    assert result["baseline"][0]["score"] == pytest.approx(1)
    assert "학습용" in calls[0] and "여름 할인 50%_OFF" not in calls[0]
    assert (await client.post(path, json=body)).json()["hits"] == result["hits"]
    assert calls[1] == ["주제", "환불", "기타"]
    assert await db_session.scalar(select(func.count()).select_from(Embedding)) == 4
    assert await db_session.scalar(select(func.count()).select_from(Query)) == 0


async def test_search_skips_replaced_trashed_and_other_datasets(client, db_session):
    dataset_id = await _dataset(db_session)
    await import_csv(
        db_session,
        header=["본문"],
        rows=[["여름 다른 데이터"]],
        name="별도 데이터",
        mapping={"shape": "documents", "text": "본문"},
    )
    stamp = datetime.now(UTC)
    replaced = await db_session.scalar(select(Document.id).where(Document.title == "기차"))
    await db_session.execute(
        update(Document).where(Document.id == replaced).values(replaced_at=stamp)
    )
    await db_session.execute(
        update(Document).where(Document.title == "할인").values(trashed_at=stamp)
    )
    await db_session.execute(
        update(Document)
        .where(Document.title == "취소")
        .values(source_document_id=replaced, group_key=None, section="예약", chunk_index=0)
    )
    await db_session.commit()

    path = API.format(dataset_id)
    body = {"mode": "literal", "text": "여름", "parts": ["취소", "없는 질문"]}
    response = await client.post(path, json=body)
    assert response.status_code == status.HTTP_200_OK
    result = response.json()
    assert result["documents"] == 2
    assert [hit["title"] for hit in result["baseline"]] == ["숙박"]
    assert [hit["title"] for hit in result["hits"]] == ["취소", "숙박"]
    assert result["hits"][0]["origin"] == replaced
    assert result["hits"][0]["section"] == "예약"

    await db_session.execute(
        update(Document).where(Document.dataset_id == dataset_id).values(trashed_at=stamp)
    )
    await db_session.commit()
    empty = await client.post(path, json=body)
    assert empty.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert "검색할 문서" in empty.json()["detail"]


async def test_validation_rejects_bad_inputs_and_unconfigured_embedding(client, db_session):
    path = API.format(await _dataset(db_session))
    for changes in (
        {"parts": ["하나"]},
        {"parts": ["하나", " "]},
        {"parts": ["하나", " 하나 "]},
        {"parts": ["가", "나", "다", "라"]},
        {"text": "   "},
        {"text": "\x00"},
        {"top": 2},
        {"top": 11},
        {"mode": "unknown"},
    ):
        response = await client.post(path, json={"mode": "literal", "text": "여름", **changes})
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    body = {"mode": "semantic", "text": "여름"}
    assert (
        await client.post(API.format(123456), json=body)
    ).status_code == status.HTTP_404_NOT_FOUND
    no_model = await client.post(path, json=body)
    assert no_model.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert "임베딩 미연결" in no_model.json()["detail"]


async def test_previews_refuse_large_uncached_runs_and_invalid_vectors(
    client, db_session, monkeypatch
):
    path = API.format(await _dataset(db_session))
    await connect_embedding(db_session)
    await embedding.register_model(db_session, name="test-embedding", dim=2)
    body = {"mode": "semantic", "text": "여름"}
    monkeypatch.setattr(preview, "MAX_UNCACHED", 3)
    bad = [1, 1, 1]

    async def fake(connection, texts, **kwargs):
        return [bad] * len(texts)

    monkeypatch.setattr(embedding, "embed_texts", fake)
    large = await client.post(path, json=body)
    assert large.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert "뜻 분석" in large.json()["detail"]

    monkeypatch.setattr(preview, "MAX_UNCACHED", 4)
    wrong_dim = await client.post(path, json=body)
    assert wrong_dim.status_code == status.HTTP_502_BAD_GATEWAY
    assert "차원" in wrong_dim.json()["detail"]
    bad = [0, 0]
    zero = await client.post(path, json=body)
    assert zero.status_code == status.HTTP_502_BAD_GATEWAY
    assert await db_session.scalar(select(func.count()).select_from(Embedding)) == 0


async def test_changed_dataset_does_not_return_mixed_results(client, db_session, monkeypatch):
    dataset_id = await _dataset(db_session)
    await connect_embedding(db_session)
    await embedding.register_model(db_session, name="test-embedding", dim=2)

    async def fake(connection, texts, **kwargs):
        await db_session.execute(
            update(Dataset).where(Dataset.id == dataset_id).values(updated_at=datetime.now(UTC))
        )
        await db_session.commit()
        return [[1, 0]] * len(texts)

    monkeypatch.setattr(embedding, "embed_texts", fake)
    response = await client.post(API.format(dataset_id), json={"mode": "semantic", "text": "여름"})
    assert response.status_code == status.HTTP_409_CONFLICT
    assert "다시 검색" in response.json()["detail"]


async def test_unregistered_model_and_one_modified_document(db_session):
    dataset_id = await _dataset(db_session)
    await connect_embedding(db_session)
    transport = vector_transport()
    data = SearchPreviewCreate(mode="semantic", text="새 기차표", top=10)
    first = await preview.search(db_session, dataset_id=dataset_id, data=data, transport=transport)
    assert len(first.hits) == first.documents == 4
    assert first.baseline == first.hits
    assert first.model == "test-embedding"
    assert len(transport.requests) == 2  # 등록할 모델 차원 확인 + 미등록 글 · 질문 벡터

    await db_session.execute(
        update(Document)
        .where(Document.title == "기차")
        .values(input_text="새 기차표", input_hash=make_text_hash("새 기차표"), row_version=2)
    )
    await db_session.commit()
    transport.inputs.clear()
    current = await preview.search(
        db_session, dataset_id=dataset_id, data=data, transport=transport
    )
    assert transport.inputs == ["새 기차표"]  # 바뀐 글과 질문이 같아 한 번만 보낸다.
    assert current.hits[0].title == "기차"
    assert current.hits[0].row_version == 2
    assert current.hits[0].score == pytest.approx(1.0, abs=1e-5)
