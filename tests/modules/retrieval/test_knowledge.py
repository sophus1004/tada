"""지식 초안 생성부터 원문 확인, 결정, 원문 변경까지 실제 DB와 API로 검증한다."""

import json
from datetime import UTC, datetime

import pytest
from sqlalchemy import select

from tada.modules.retrieval import edits, knowledge, records
from tada.modules.retrieval.models import Document, DocumentRevision, Query
from tada.system import connections, jobs, llm
from tada.system.models import ConnectionRole, LlmProvider
from tests.modules.retrieval.helpers import import_csv

TEXTS = [
    "일반석은 하루 4시간.",
    "일반석 한도는 일 4시간.",
    "시험 기간에는 2시간.",
    "인쇄료 60원.",
    "인쇄료 90원.",
]
RESULTS = [
    {"facts": [{"source": i, "statement": text} for i, text in enumerate(TEXTS, 1)]},
    [
        {"left": 1, "right": 2, "kind": "same", "reason": "일반 한도 동일"},
        {"left": 2, "right": 3, "kind": "exception", "reason": "시험 기간만"},
        {"left": 4, "right": 5, "kind": "conflict", "reason": "금액이 다름"},
    ],
    {"topics": [{"title": "일반석 이용", "members": [1, 3]}, {"title": "인쇄", "members": [4, 5]}]},
]


async def setup_data(db, texts=None):
    imported = await import_csv(
        db,
        header=["제목", "본문", "키"],
        rows=[["규정", t, str(i)] for i, t in enumerate(texts or TEXTS + [TEXTS[0]])],
        mapping={"shape": "documents", "text": "본문", "title": "제목", "doc_key": "키"},
    )
    await connections.save_connection(
        db,
        role=ConnectionRole.LLM,
        base_url="http://llm.test/v1",
        model="test",
        provider=LlmProvider.VLLM,
    )
    return f"/api/v1/retrieval/datasets/{imported.dataset_id}/knowledge"


async def enqueue(client, path, **options):
    plan = (await client.post(path + "/plan", json=options)).json()
    body = {**plan["scope"], "fingerprint": plan["fingerprint"]}
    response = await client.post(path + "/preview", json=body)
    assert response.status_code == 202, response.text
    assert (await client.post(path + "/preview", json=body)).status_code == 409
    return path + "/" + str(response.json()["id"])


async def execute(db, monkeypatch, results=RESULTS):
    replies = iter(results)

    async def chat(*args, **kwargs):
        assert not kwargs["tools"]
        return llm.ChatReply(json.dumps(next(replies)), [], 11, 5)

    monkeypatch.setattr(llm, "chat", chat)
    job = await jobs.claim_next_job(db)
    assert job.kind == "knowledge"
    await db.commit()
    await knowledge.run_job(job)


async def test_review_conflict_evidence_versions_undo_and_purge(client, db_session, monkeypatch):
    path = await setup_data(db_session)
    run = await enqueue(client, path)
    await execute(db_session, monkeypatch)
    result = (await client.get(path)).json()[0]
    assert result["status"] == "done", result
    assert result["calls"] == 3 and result["tokens"] == 48
    assert "sample" not in result["plan"]

    async def read(number):
        return (await client.get(run, params={"number": number})).json()

    data = await read(1)
    assert data["kinds"] == {"fact": 4, "topic": 2}
    assert data["counts"]["conflict"] == 2
    item = data["selected"]
    assert item["relations"] == ["exception"] and item["related"][0]["number"] == 3
    assert len(item["proofs"]) == 2
    sources = item["proofs"][0]["sources"]
    assert [s["key"] for s in sources] == ["0", "5"]
    assert len({s["line"] for s in sources}) == 2
    assert all(s["matches"] for s in sources)
    original = (
        await client.get(f"/api/v1/retrieval/documents/{item['proofs'][0]['document_id']}/original")
    ).json()
    assert original["positions"] == sources
    assert item["topics"][0]["state"] == "blocked"
    assert (
        await client.get(run.replace("/datasets/" + path.split("/")[-2] + "/", "/datasets/999999/"))
    ).status_code == 404
    version = data["version"]

    async def act(action, number, expected=200, **options):
        nonlocal version
        response = await client.post(
            run + "/decisions",
            json={"number": number, "action": action, "version": version, **options},
        )
        assert response.status_code == expected, response.text
        if expected == 200:
            version = response.json()["version"]

    await act("approve", 4, 409)
    await act("approve", 6, 409)
    await act("hold", 4)
    await act("approve", 1, 409, version=data["version"])
    await act("separate", 4, reason="다른 지점")
    assert not (await read(4))["selected"]["conflicts"]
    await act("undo", 4)
    assert (await read(4))["selected"]["state"] == "held"
    await act("choose", 5, reason="현행 안내판")
    assert (await read(4))["selected"]["state"] == "rejected"
    await act("edit", 7, text="인쇄 요금", members=[5], reason="현재 가격만")
    await act("approve", 7)
    await act("approve", 1)
    await act("approve", 3)
    await act("approve", 6)
    await act("edit", 1, text="일반석 하루 4시간", reason="간결하게")
    assert (await read(6))["selected"]["state"] == "blocked"
    await act("undo", 1)
    assert (await read(6))["selected"]["state"] == "approved"
    assert (await db_session.scalar(select(Query.id))) is None
    docs = list(await db_session.scalars(select(Document).order_by(Document.id)))
    assert [d.text for d in docs] == TEXTS
    doc = docs[-1]
    doc.text = "인쇄료 80원."
    doc.row_version += 1
    await db_session.commit()
    stale = (await read(5))["selected"]
    assert stale["state"] == "stale" and stale["proofs"][0]["quote"] == TEXTS[-1]
    assert (await read(7))["selected"]["state"] == "stale"
    await act("approve", 5, 409)
    doc.trashed_at = datetime.now(UTC)
    await db_session.commit()
    assert await records.empty_trash(db_session, dataset_id=doc.dataset_id, kind="documents") == 1
    after = await read(5)
    assert (
        after["selected"] is None
        and not after["history"]
        and after["kinds"] == {"fact": 3, "topic": 1}
    )
    assert not await db_session.scalar(
        select(DocumentRevision.id).where(DocumentRevision.document_id == doc.id)
    )


@pytest.mark.parametrize("case", ["invalid", "budget", "changed", "cancel"])
async def test_agent_fails_closed(client, db_session, monkeypatch, case):
    path = await setup_data(db_session)
    run = await enqueue(client, path, max_calls=1 if case == "budget" else 10)
    if case == "cancel":
        assert (await client.post(run + "/cancel")).status_code == 200
    else:
        if case == "changed":
            doc = await db_session.scalar(select(Document))
            doc.title = "개정"
            await db_session.commit()
        await execute(
            db_session,
            monkeypatch,
            [
                {"facts": [{"source": 9, "statement": "가짜"}]},
                {"facts": [{"source": 1, "statement": "999시간"}]},
            ]
            if case == "invalid"
            else RESULTS,
        )
    info = (await client.get(path)).json()[0]
    assert info["status"] == ("canceled" if case == "cancel" else "failed"), info
    assert info["calls"] == {"cancel": 0, "changed": 0, "budget": 1, "invalid": 2}[case]
    assert not (await client.get(run)).json()["rows"]


async def test_citations_after_split_and_undo(client, db_session, monkeypatch):
    path = await setup_data(
        db_session, ["\n".join(f"{i}번째 대출 규정입니다." for i in range(100))]
    )
    root = await db_session.scalar(select(Document.id))
    parts = await edits.split_document(db_session, document_id=root, max_tokens=80)
    await db_session.commit()
    run = await enqueue(client, path, document_id=parts[0])
    fact = {"statement": "0번째 대출 규정입니다.", "source": 1}
    await execute(db_session, monkeypatch, [{"facts": [fact]}, [{"title": "대출", "members": [1]}]])

    async def proof():
        return (await client.get(run + "?number=1")).json()["selected"]["proofs"][0]

    assert (await proof())["leaf_id"] == parts[0]
    await edits.unsplit_document(db_session, document_id=root)
    await db_session.commit()
    assert (await proof())["leaf_id"] == root


async def test_selected_sources_keep_question_conflicts_separate(client, db_session, monkeypatch):
    path = await setup_data(db_session)
    dataset_id = int(path.split("/")[-2])
    await import_csv(
        db_session,
        dataset_id=dataset_id,
        header=["질문", "문서", "점수"],
        rows=[["열람실 한도?", TEXTS[0], 0], ["열람실 한도?", TEXTS[0], 1]],
        mapping={"shape": "scored", "query": "질문", "document": "문서", "score": "점수"},
    )
    ids = list(await db_session.scalars(select(Document.id).order_by(Document.id)))
    selected = {"document_ids": [ids[0], ids[2]]}
    plan = (await client.post(path + "/plan", json=selected)).json()
    assert plan["documents"] == 2 and plan["sample"][1]["quote"] == TEXTS[2]
    mismatch = await client.post(
        path + "/preview", json={"document_ids": ids[:2], "fingerprint": plan["fingerprint"]}
    )
    assert mismatch.status_code == 409
    run = await enqueue(client, path, **selected)
    await execute(
        db_session,
        monkeypatch,
        [
            [{"source": 1, "statement": TEXTS[0]}, {"source": 2, "statement": TEXTS[2]}],
            [{"left": 1, "right": 2, "kind": "condition", "reason": "기간"}],
            [{"title": "이용", "members": [1, 2]}],
        ],
    )
    response = (await client.get(run + "?number=1")).json()
    assert not response["counts"]["conflict"]
    assert response["selected"]["questions"][0]["conflict"]
    positions = response["selected"]["proofs"][0]["sources"]
    assert len(positions) == 4
    assert len({p["import_id"] for p in positions}) == 2
    for action, status in [("hold", 200), ("approve", 409)]:
        result = await client.post(
            run + "/decisions", json={"number": 3, "version": response["version"], "action": action}
        )
        assert result.status_code == status
        response = (await client.get(run)).json()


async def test_false_same_and_repeated_topic_members_are_checked(client, db_session, monkeypatch):
    path = await setup_data(db_session, TEXTS[-2:])
    run = await enqueue(client, path)
    await execute(
        db_session,
        monkeypatch,
        [
            [{"source": 1, "statement": TEXTS[3]}, {"source": 2, "statement": TEXTS[4]}],
            [{"left": 1, "right": 2, "kind": "same", "reason": "동일 요금"}],
            [{"title": "인쇄", "members": [1, 1]}],
            [{"title": "인쇄", "members": [1, 2]}],
        ],
    )
    assert (await client.get(path)).json()[0]["calls"] == 4
    data = (await client.get(run)).json()
    assert data["counts"]["conflict"] == 2
    assert data["selected"]["related"][0]["text"] == TEXTS[-1]


@pytest.mark.parametrize("case", ["trash", "model", "cancel"])
async def test_inflight_change_prevents_publication(client, db_session, monkeypatch, case):
    path = await setup_data(db_session, [TEXTS[0]])
    run = await enqueue(client, path)
    job = await jobs.claim_next_job(db_session)
    await db_session.commit()

    async def chat(*args, **kwargs):
        if case == "trash":
            doc = await db_session.scalar(select(Document))
            doc.trashed_at = datetime.now(UTC)
            await db_session.commit()
            doc.trashed_at = None
            await db_session.commit()
        elif case == "model":
            await connections.save_connection(
                db_session,
                role=ConnectionRole.LLM,
                base_url="http://llm.test/v1",
                model="replacement",
                provider=LlmProvider.VLLM,
            )
        else:
            assert (await client.post(run + "/cancel")).status_code == 200
        return llm.ChatReply(json.dumps([{"source": 1, "statement": TEXTS[0]}]), [], 1, 1)

    monkeypatch.setattr(llm, "chat", chat)
    await knowledge.run_job(job)
    info = (await client.get(path)).json()[0]
    assert info["status"] == ("canceled" if case == "cancel" else "failed")
    assert info["calls"] == 1
    assert (await client.get(run)).json()["total"] == 0
