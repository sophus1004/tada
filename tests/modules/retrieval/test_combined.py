"""실제 검색·검토본에서 결합 및 분해를 비교한다. 외부 LLM과 임베딩 응답만 대신한다."""

import json

import pytest
from sqlalchemy import func, select, update

from dent.modules.retrieval import question_agent, search_index
from dent.modules.retrieval.models import Document, KnowledgeRun, Query
from dent.system import embedding, llm
from dent.system.exceptions import ExternalServiceError
from dent.system.models import Embedding
from tests.modules.retrieval.helpers import connect_embedding
from tests.modules.retrieval.test_knowledge import TEXTS, enqueue, execute, setup_data

QUESTION = "일반석과 시험 기간 시간은?"
PARTS = ["일반석 한도", "시험 기간 한도"]


async def prepare(client, db, monkeypatch):
    path = await setup_data(db)
    run = await enqueue(client, path)
    await execute(db, monkeypatch)
    for number in (1, 3):
        version = (await client.get(run)).json()["version"]
        result = await client.post(
            run + "/decisions", json={"action": "approve", "number": number, "version": version}
        )
        assert result.is_success
    url = path.removesuffix("knowledge") + "search/"
    options = (await client.get(url + "options")).json()
    approved = options["runs"][0]
    assert approved["approved"] == 2
    await connect_embedding(db)
    await embedding.register_model(db, name="test-embedding", dim=3)
    await db.commit()
    vectors = {QUESTION: [0, 1, 0], PARTS[0]: [1, 0, 0], PARTS[1]: [0, 1, 0]}
    for i, text in enumerate(TEXTS):
        vector = [1, 0, 0] if i < 2 else [0, 1, 0] if i == 2 else [0, 0, 1]
        vectors[text] = vectors["규정 " + text] = vector

    async def fake(connection, texts, **kwargs):
        return [vectors.get(t, [1, 0, 0]) for t in texts]

    monkeypatch.setattr(embedding, "embed_texts", fake)
    search_index._cache.clear()
    body = {
        "mode": "hybrid",
        "text": QUESTION,
        "run_id": approved["id"],
        "version": approved["version"],
        "agent_key": options["agent"]["key"],
    }
    return url + "preview", body


async def test_hybrid_compares_four_paths_keeps_only_originals_and_reuses_facts(
    client, db_session, monkeypatch
):
    url, body = await prepare(client, db_session, monkeypatch)
    prompts = []

    async def answer(c, **kw):
        assert not kw["tools"]
        prompts.append(json.loads(kw["messages"][-1].content))
        return llm.ChatReply(json.dumps({"parts": PARTS}), [], 7, 3)

    monkeypatch.setattr(llm, "chat", answer)
    data = (await client.post(url, json={**body, "auto_split": True})).json()
    assert prompts == [{"question": QUESTION}]
    assert data["split"]["tokens"] == 10 and data["parts"] == PARTS
    assert data["index"]["available"]
    assert (
        data["index"]["facts"] == 2
        and data["index"]["passages"] == 3
        and not data["index"]["cached"]
    )
    assert data["hits"][0]["parts"] == [1] and data["hits"][1]["parts"] == [2]
    first = data["hits"][0]["evidence"][0]
    assert first["quote"] == TEXTS[0] and first["alternatives"][0]["quote"] == TEXTS[1]
    assert first["score"] == pytest.approx((first["fact_score"] + first["passage_score"]) / 2)
    assert data["baseline"][0]["text"] == data["unsplit"][0]["text"] == TEXTS[2]
    assert data["split_originals"][0]["text"] == TEXTS[0]
    assert not any(row["evidence"] for row in data["baseline"] + data["split_originals"])
    assert all(hit["text"] in TEXTS for hit in data["hits"])
    manual = (await client.post(url, json={**body, "parts": PARTS})).json()
    assert manual["split"]["method"] == "manual" and len(prompts) == 1
    assert manual["index"]["cached"] and manual["snapshot"] == data["snapshot"]
    assert manual["hits"] == data["hits"]
    assert await db_session.scalar(select(func.count()).select_from(Query)) == 0
    assert await db_session.scalar(select(func.count()).select_from(Embedding)) == len(TEXTS)


@pytest.mark.parametrize(
    "case", ["malformed", "offline", "part", "unchanged", "model_changed", "excess"]
)
async def test_agent_failure_or_single_question_keeps_original(
    client, db_session, monkeypatch, case
):
    url, body = await prepare(client, db_session, monkeypatch)
    calls = []

    async def reply(c, **kwargs):
        calls.append(c.model)
        if case == "offline":
            raise ExternalServiceError("offline")
        parts = {"unchanged": [QUESTION], "excess": ["가", "나", "다", "라"]}.get(case, PARTS)
        return llm.ChatReply(
            "hello" if case == "malformed" else json.dumps({"parts": parts}), [], 0, 0
        )

    monkeypatch.setattr(llm, "chat", reply)
    if case == "model_changed":
        body["agent_key"] = "f" * 64
    if case == "part":
        original = embedding.embed_texts

        async def fail_part(c, texts, **kwargs):
            if PARTS[1] in texts:
                raise ExternalServiceError("busy")
            return await original(c, texts, **kwargs)

        monkeypatch.setattr(embedding, "embed_texts", fail_part)
    response = await client.post(url, json={**body, "auto_split": True})
    assert response.is_success, response.text
    result = response.json()
    assert len(calls) == (0 if case == "model_changed" else 1)
    expected = {
        "malformed": "failed",
        "offline": "failed",
        "part": "partial",
        "unchanged": "original",
        "model_changed": "unavailable",
        "excess": "overflow",
    }
    assert result["split"]["status"] == expected[case]
    if case == "part":
        assert result["split"]["failed_parts"] == [2] and result["hits"][0]["parts"] == [1]
    else:
        assert result["hits"] == result["unsplit"] and not result["parts"]
    assert result["baseline"] and (result["warnings"] or case == "unchanged")


async def test_review_version_and_source_changes_exclude_old_evidence(
    client, db_session, monkeypatch
):
    url, body = await prepare(client, db_session, monkeypatch)
    assert (await client.post(url, json={**body, "version": 1})).status_code == 409
    assert (await client.post(url, json={**body, "run_id": 999999})).status_code == 404
    before = (await client.post(url, json=body)).json()
    await db_session.execute(
        update(Document)
        .where(Document.text == TEXTS[2])
        .values(text="시험 기간 변경", row_version=2)
    )
    await db_session.commit()
    after = (await client.post(url, json=body)).json()
    assert after["index"]["facts"] == 1 and not after["index"]["cached"]
    assert before["snapshot"] != after["snapshot"]
    assert all(e["quote"] != TEXTS[2] for row in after["hits"] for e in row["evidence"])

    async def change(c, **kwargs):
        await db_session.execute(update(KnowledgeRun).values(version=KnowledgeRun.version + 1))
        await db_session.commit()
        return llm.ChatReply('{"parts":[]}', [], 4, 2)

    monkeypatch.setattr(llm, "chat", change)
    assert (await client.post(url, json={**body, "auto_split": True})).status_code == 409


async def test_conflicts_visible_unapproved_not_indexed_and_literal_stays_local(
    client, db_session, monkeypatch
):
    url, body = await prepare(client, db_session, monkeypatch)
    data = (await client.post(url, json={**body, "top": 5})).json()
    printing = [x for x in data["hits"] if x["text"] in TEXTS[3:]]
    assert printing and all(not x["evidence"] for x in printing)
    assert {p["quote"] for p in printing[0]["conflicts"]} == set(TEXTS[3:])
    for change in (
        {"mode": "literal", "auto_split": True},
        {"mode": "semantic", "parts": PARTS, "auto_split": True},
    ):
        assert (await client.post(url, json={"text": QUESTION, **change})).status_code == 422


async def test_index_timeout_shows_only_originals(client, db_session, monkeypatch):
    url, body = await prepare(client, db_session, monkeypatch)

    async def timeout(*args, **kwargs):
        raise TimeoutError

    monkeypatch.setattr(search_index.Index, "prepare", timeout)
    data = (await client.post(url, json=body)).json()
    assert data["index"]["facts"] and not data["index"]["available"]
    assert data["warnings"] and data["hits"] == data["baseline"]


async def test_partial_review_keeps_stronger_unreviewed_original(client, db_session, monkeypatch):
    url, body = await prepare(client, db_session, monkeypatch)
    result = (await client.post(url, json={**body, "text": TEXTS[3]})).json()
    assert result["hits"][0]["text"] == result["baseline"][0]["text"] == TEXTS[3]
    assert result["index"]["available"] and result["hits"][0]["conflicts"]


def test_agent_does_not_invent_quantities_or_drop_negation():
    for text, parts in [
        ("신청일과 금액", ["신청일이 3일?", "금액은?"]),
        ("2시간 이용 시 인쇄료와 주차비는?", ["2시 이용 시 인쇄료", "주차비는?"]),
        ("주말 제외 이용료와 시간", ["이용료", "시간"]),
    ]:
        with pytest.raises(ValueError):
            question_agent.parse(text, json.dumps({"parts": parts}))
    assert question_agent.parse(QUESTION, json.dumps({"parts": [*PARTS, PARTS[0]]})).parts == PARTS


async def test_reviewed_order_is_reversible_and_keeps_original_sources(
    client, db_session, monkeypatch
):
    url, body = await prepare(client, db_session, monkeypatch)
    normal = (await client.post(url, json={**body, "top": 10})).json()
    legacy = (await client.post(url, json={**body, "top": 10, "organize": False})).json()
    assert normal["organized"] and not legacy["organized"]
    assert normal["snapshot"] != legacy["snapshot"]
    assert normal["baseline"] == legacy["baseline"]
    assert any(h["related"] for h in normal["hits"])
    assert any(h["paired_with"] for h in normal["hits"])
    assert not any(h["related"] or h["paired_with"] for h in legacy["hits"])


def test_single_agent_rewrite_never_replaces_the_users_question():
    assert not question_agent.parse("첫차 시간", '{"parts":["요금은 500원?"]}').parts


async def test_search_reports_length_risk_without_claiming_remote_data_loss(
    client, db_session, monkeypatch
):
    url, body = await prepare(client, db_session, monkeypatch)
    await db_session.execute(update(Document).values(token_count=3000))
    await db_session.commit()
    data = (await client.post(url, json={**body, "text": "긴 질문입니다. " * 80})).json()
    assert data["hits"]
    assert any("가장 긴 질문" in w for w in data["warnings"])
    assert any("3000토큰" in w for w in data["warnings"])


def test_context_is_per_part_and_never_rewrites_explicit_scope():
    text = "청솔센터 개인 요금과 학교 동아리 요금은?"
    raw = {
        "parts": ["개인 요금은?", "학교 동아리 요금은?"],
        "bindings": [
            {"text": "청솔센터", "targets": [1, 2]},
            {"text": "개인", "targets": [1]},
            {"text": "학교 동아리", "targets": [2]},
        ],
    }
    restored = []
    result = question_agent.parse(text, json.dumps(raw), restored=restored)
    assert restored == [1, 2]
    assert result.parts == ["청솔센터 개인 요금은?", "청솔센터 학교 동아리 요금은?"]
    for bad in [
        {"text": "성인", "targets": [1]},
        {"text": "동아리", "targets": [3]},
        {"text": "개인", "targets": [2]},
        {"text": "개인", "targets": [1, 1]},
    ]:
        with pytest.raises(ValueError):
            question_agent.parse(text, json.dumps({**raw, "bindings": [bad]}))


def test_preserve_shared_subject_and_qualification_across_followups():
    names = question_agent.subject_names(
        ["청솔센터 · 개관", "청솔센터 · 요금", "남부센터 · 개관", "남부센터 · 요금"]
    )
    text = "청솔센터에 단체로 들어가면 몇 시부터 입장하고 뭘 보여주나요?"
    parts = ["청솔센터 단체 입장 시간은?", "그때 보여줄 것은?"]
    restored = []
    result = question_agent.parse(
        text, json.dumps({"parts": parts}), subjects=names, restored=restored
    )
    assert restored == [2]
    assert result.parts == [parts[0], "청솔센터 단체 그때 보여줄 것은?"]
    assert (
        question_agent.parse(text, json.dumps({"parts": result.parts}), subjects=names).parts
        == result.parts
    )
    sites = ["청솔센터 입장료", "남부센터 입장료"]
    assert (
        question_agent.parse(
            "청솔센터와 남부센터 입장료는?", json.dumps({"parts": sites}), subjects=names
        ).parts
        == sites
    )
    with pytest.raises(ValueError):
        question_agent.parse(
            "센터 개인과 학교 모임의 환불 기한은?",
            json.dumps({"parts": ["센터 개인 모임 환불", "센터 학교 모임 환불"]}),
        )


def test_shared_date_and_multiple_years():
    data = {"parts": ["회원 가격", "일반 가격"]}
    result = question_agent.parse("2025년 기준 회원과 일반 가격", json.dumps(data))
    assert result.parts == ["2025년 기준 회원 가격", "2025년 기준 일반 가격"]
    data = {"parts": ["2024년 이용료", "2025년 이용료"]}
    result = question_agent.parse("2024년 기준 이용료와 2025년 이용료 비교", json.dumps(data))
    assert result.parts == data["parts"]


async def test_split_reports_restored_context_and_sends_only_original(
    client, db_session, monkeypatch
):
    url, body = await prepare(client, db_session, monkeypatch)

    async def reply(c, **kwargs):
        assert json.loads(kwargs["messages"][-1].content) == {"question": body["text"]}
        return llm.ChatReply(
            json.dumps(
                {
                    "parts": ["일반석 시간은?", "시험 기간 한도는?"],
                    "bindings": [{"text": "시간", "targets": [1, 2]}],
                }
            ),
            [],
            7,
            3,
        )

    monkeypatch.setattr(llm, "chat", reply)
    result = (await client.post(url, json={**body, "auto_split": True})).json()
    assert result["split"]["restored"] == [2]
    assert result["parts"][1] == "시간 시험 기간 한도는?"


def test_explicit_subject_scope_takes_precedence_over_local_hint():
    raw = {
        "parts": ["별빛 센터 입장료", "익명 시설 입장료"],
        "bindings": [{"text": "별빛 센터", "targets": [1]}],
    }
    result = question_agent.parse(
        "별빛 센터 입장료, 익명 시설 입장료", json.dumps(raw), subjects={"별빛 센터"}
    )
    assert result.parts == raw["parts"]
