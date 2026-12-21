"""주제 경계는 LLM이 고르고 원문과 정답 배치는 서버가 보존한다."""

import json

import pytest
from sqlalchemy import select

from tada.modules.retrieval import text_rules, topic_split
from tada.modules.retrieval.models import Document, Judgment
from tada.system import llm
from tada.system.exceptions import ExternalServiceError
from tests.modules.retrieval.helpers import import_csv
from tests.modules.retrieval.test_helper import _connect_llm

TEXT = "회원은 책을 빌린다. 반납 기한은 14일이다.\n주차는 지하에서 한다. 무료 회차는 10분이다."


async def test_topic_preview_preserves_text_replays_once_and_undo(client, db_session, monkeypatch):
    await _connect_llm(db_session)
    await import_csv(
        db_session,
        header=["q", "p", "a"],
        rows=[["무료 회차 시간은?", TEXT, "10분"]],
        mapping={"shape": "mrc", "query": "q", "positive": "p", "answer": "a"},
    )
    original = await db_session.scalar(select(Document.id))
    url = f"/api/v1/retrieval/documents/{original}/split"
    requests = []

    async def complete(connection, *, messages, max_tokens):
        requests.append(json.loads(messages[-1].content))
        return '{"starts":[3]}'

    monkeypatch.setattr(llm, "complete", complete)
    result = await client.post(url + "/semantic-preview")
    assert result.status_code == 200, result.text
    plan = result.json()
    assert plan["starts"] == [3]
    assert [p["positives"] for p in plan["pieces"]] == [0, 1]
    assert len(requests[0]["sentences"]) == 4
    assert (await client.post(url, json={"starts": [3]})).status_code == 422
    params = {"preview_key": plan["preview_key"]}
    assert (await client.post(url, params=params, json={"starts": [2]})).status_code == 409
    assert (await client.post(url, params=params, json={"starts": [3]})).json()["changed"] == 2
    assert len(requests) == 1
    parts = list(
        await db_session.scalars(
            select(Document)
            .where(Document.source_document_id == original)
            .order_by(Document.chunk_index)
        )
    )
    assert [p.text for p in parts] == TEXT.splitlines()
    assert (
        await db_session.scalar(
            select(Judgment.document_id).where(Judgment.document_id != original)
        )
    ) == parts[1].id
    restored = await client.post(f"/api/v1/retrieval/documents/{original}/unsplit")
    assert restored.json()["changed"] == 2
    assert (await db_session.get(Document, original, populate_existing=True)).text == TEXT


@pytest.mark.parametrize(
    "reply",
    [
        '{"starts":[999]}',
        '{"starts":[true]}',
        '{"starts":[1]}',
        '{"starts":["2"]}',
        "내용 바꾸기",
        "{}",
    ],
)
async def test_invalid_boundaries_are_rejected(reply):
    async def ask(messages):
        return reply

    with pytest.raises(ExternalServiceError):
        await topic_split.suggest(text_rules.topic_units(TEXT), ask)


async def test_multiple_windows_preserve_sections_and_sentences():
    text = (
        "# 안내\n"
        + "\n".join(f"항목 {i}을 설명하는 문장입니다." for i in range(100))
        + "\n# 이용료\n요금은 삼천 원입니다."
    )
    units = text_rules.topic_units(text)
    windows = []

    async def ask(messages):
        ids = json.loads(messages[1].content)["sentences"]
        windows.append(ids)
        return json.dumps({"starts": [ids[1]["id"]]})

    starts = await topic_split.suggest(units, ask)
    assert len(windows) == 2 and windows[1][0] == windows[0][-1]
    pieces = topic_split.chunks(units, starts, max_tokens=100, overlap=0, count=len)
    assert "\n".join(x.text for x in pieces) == text
    assert all(x.tokens <= 100 for x in pieces)
    assert pieces[-1].section == "이용료"
    # 두 주제 사이로는 오버랩을 붙이지 않는다.
    chunks = topic_split.chunks(
        text_rules.topic_units(TEXT), [3], max_tokens=200, overlap=20, count=len
    )
    assert [p.text for p in chunks] == TEXT.splitlines()


async def test_late_failure_in_batch_does_not_leave_partial_chunks(db_session):
    from tada.modules.retrieval import edits

    data = await import_csv(
        db_session,
        header=["text"],
        rows=[[f"{name} 안내. " + TEXT * 20] for name in ["도서관", "문화관"]],
        mapping={"shape": "documents", "text": "text"},
    )
    attempts = 0

    async def ask(messages):
        nonlocal attempts
        attempts += 1
        await db_session.commit()  # 실제 에이전트도 LLM 사용량을 호출마다 커밋한다.
        if attempts == 1:
            return '{"starts":[3]}'
        raise ExternalServiceError("연결 실패")

    log = edits.ChangeLog()
    with pytest.raises(ExternalServiceError, match="연결 실패"):
        await edits.split_long_documents(db_session, dataset_id=data.dataset_id, log=log, ask=ask)
    assert attempts == 2
    rows = list(
        await db_session.scalars(select(Document).execution_options(populate_existing=True))
    )
    assert len(rows) == 2 and all(row.replaced_at is None for row in rows)
