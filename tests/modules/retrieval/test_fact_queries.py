"""확정한 사실 → 임시 질문 → 실제 정답과 분할 → 학습 입력."""

import json

import pytest
from sqlalchemy import func, select, update

from dent.modules.retrieval.models import Document, Judgment, KnowledgeItem, Query
from dent.modules.retrieval.training_inputs import training_data
from dent.system import llm
from tests.modules.retrieval.test_knowledge import TEXTS, enqueue, execute, setup_data


async def ready(client, db, monkeypatch):
    path = await setup_data(db)
    run = await enqueue(client, path)
    await execute(db, monkeypatch)
    for n in [1, 3]:
        v = (await client.get(run)).json()["version"]
        assert (
            await client.post(
                run + "/decisions", json={"version": v, "number": n, "action": "approve"}
            )
        ).is_success
    return run + "/questions", int(path.split("/")[-2])


async def propose(client, path, monkeypatch):
    plan = (await client.get(path + "/plan")).json()
    assert [f["number"] for f in plan["facts"]] == [1, 3]
    calls = []

    async def chat(c, **kw):
        calls.append(json.loads(kw["messages"][1].content))
        assert not kw["tools"]
        return llm.ChatReply(
            json.dumps(
                {
                    "items": [
                        {
                            "number": 1,
                            "questions": [
                                "일반석 이용 한도는?",
                                "일반석 이용 한도는",
                                "좌석 이용 55시간 가능?",
                                TEXTS[0],
                                "일반석을 얼마나 쓸 수 있나요?",
                            ],
                        },
                        {"number": 3, "questions": ["다른 사실의 질문"]},
                    ]
                }
            ),
            [],
            12,
            20,
        )

    monkeypatch.setattr(llm, "chat", chat)
    body = {
        "version": plan["version"],
        "numbers": [1],
        "count": 4,
        "fingerprint": plan["fingerprint"],
    }
    response = await client.post(path + "/generate", json=body)
    assert response.is_success, response.text
    assert response.json() == {"requested": 4, "added": 2, "tokens": 32}
    assert len(calls) == 1 and [f["number"] for f in calls[0]["facts"]] == [1]
    assert (await client.post(path + "/generate", json=body)).json()["added"] == 0
    current = (await client.get(path + "/plan")).json()
    return {
        "version": plan["version"],
        "choices": [{"id": d["id"], "text": d["text"]} for d in current["drafts"]],
    }


async def test_human_holdout_and_multisource_training(client, db_session, monkeypatch):
    path, did = await ready(client, db_session, monkeypatch)
    plan = (await client.get(path + "/plan")).json()
    assert (
        await client.post(
            path + "/evaluation",
            json={"number": 3, "version": plan["version"], "text": "시험 기간에는 몇 시간인가요?"},
        )
    ).is_success
    assert (
        await client.post(
            path + "/generate",
            json={
                "version": plan["version"],
                "numbers": [3],
                "fingerprint": plan["fingerprint"],
                "count": 2,
            },
        )
    ).status_code == 409
    body = await propose(client, path, monkeypatch)
    assert await db_session.scalar(select(func.count()).select_from(Query)) == 1
    body["choices"][1]["text"] = "일반석은 하루 몇 시간까지 이용 가능한가요?"
    r = await client.post(path + "/apply", json=body)
    assert r.is_success, r.text
    assert len(r.json()["ids"]) == 2
    assert (await client.post(path + "/apply", json=body)).status_code == 409
    assert await db_session.scalar(select(func.count()).select_from(Judgment)) == 5
    data = await training_data(db_session, dataset_id=did)
    assert len(data.eval) == 1 and not data.eval[0].synthetic
    assert data.fact_queries == len(data.train) == 2 and data.leak_groups == 0
    assert all(len(q.grades) == 2 and q.synthetic for q in data.train)
    assert set(data.eval[0].grades) <= set(data.train[0].skip)
    assert data.train[1].text == body["choices"][1]["text"]
    await db_session.execute(
        update(KnowledgeItem).where(KnowledgeItem.number == 1).values(state="held")
    )
    await db_session.commit()
    after = await training_data(db_session, dataset_id=did)
    assert not after.train and after.dropped == 2


@pytest.mark.parametrize("case", ["edit", "duplicate", "wrong", "discard", "source"])
async def test_immutable_review(client, db_session, monkeypatch, case):
    path, _did = await ready(client, db_session, monkeypatch)
    body = await propose(client, path, monkeypatch)
    if case == "duplicate":
        body["choices"][1]["text"] = body["choices"][0]["text"]
    if case == "wrong":
        body["choices"][0]["id"] += 99
    if case == "edit":
        body["version"] += 1
    if case == "source":
        await db_session.execute(
            update(Document).where(Document.text == TEXTS[0]).values(text="변경", row_version=2)
        )
        await db_session.commit()
    if case == "discard":
        assert (
            await client.post(
                path + "/discard",
                json={"version": body["version"], "ids": [body["choices"][1]["id"]]},
            )
        ).is_success
    assert (await client.post(path + "/apply", json=body)).status_code == 409
    assert await db_session.scalar(select(func.count()).select_from(Query)) == 0
    assert await db_session.scalar(select(func.count()).select_from(Judgment)) == 0


async def test_regenerate_edited_draft_ignores_original(client, db_session, monkeypatch):
    path, _did = await ready(client, db_session, monkeypatch)
    body = await propose(client, path, monkeypatch)
    body["choices"][0]["text"] = "일반석의 하루 이용 제한 시간은?"
    assert (await client.post(path + "/apply", json=body)).is_success
    plan = (await client.get(path + "/plan")).json()
    response = await client.post(
        path + "/generate",
        json={
            "version": plan["version"],
            "numbers": [1],
            "count": 4,
            "fingerprint": plan["fingerprint"],
        },
    )
    assert response.is_success, response.text
    assert response.json()["added"] == 0
    assert not (await client.get(path + "/plan")).json()["drafts"]


async def test_missing_trained_model_does_not_fall_back(client, db_session, monkeypatch):
    _, did = await ready(client, db_session, monkeypatch)
    response = await client.post(
        f"/api/v1/retrieval/datasets/{did}/search/preview",
        json={"mode": "semantic", "text": "이용 시간", "trained_version": 999},
    )
    assert response.status_code == 404


def test_parse_agent_with_trailing_brace():
    from dent.modules.retrieval import fact_queries
    from dent.system.exceptions import ExternalServiceError

    fact = fact_queries.Fact(
        1,
        "마을 도서관은 월요일에 쉽니다.",
        "",
        "",
        [{"quote": "마을 도서관은 월요일에 쉽니다."}],
        "key",
        set(),
    )
    payload = json.dumps(
        {
            "items": [
                {
                    "number": 1,
                    "questions": ["마을 도서관 개관일은?", "마을 도서관 휴무일은?", fact.statement],
                }
            ]
        }
    )
    assert fact_queries.parse(payload + "}", {1: fact}, 3) == {1: ["마을 도서관 휴무일은?"]}
    with pytest.raises(ExternalServiceError):
        fact_queries.parse(payload + " 설명", {1: fact}, 3)


def test_lora_updates_only_selected_layers_and_masks_related_negatives():
    torch = pytest.importorskip("torch")
    from dent import fact_lora

    model = torch.nn.ModuleDict({k: torch.nn.Linear(4, 4) for k in ("query", "key", "value")})
    before = model["query"].weight.detach().clone()
    layers = fact_lora.attach(model)
    assert set(layers) == {"query", "value"}
    assert torch.equal(model["query"].weight, before)
    assert not model["key"].weight.requires_grad
    model["query"](torch.eye(4)).sum().backward()
    assert model["query"].parametrizations.weight[0].up.grad.abs().sum() > 0
    scores = torch.tensor([[0.0, 0.0, 100.0, 0.0]], requires_grad=True)
    loss = fact_lora.loss(scores, [1, 2, 3, 4], [{1: 2, 2: 2}], [{1, 2, 3}])
    loss.backward()
    grad = scores.grad[0]
    assert grad[0] == grad[1] < 0
    assert grad[2] == 0 and grad[3] > 0


async def test_both_training_and_generation_link_nested_chunks(client, db_session, monkeypatch):
    from dent.modules.retrieval import splitting

    _, did = await ready(client, db_session, monkeypatch)
    docs = list(
        await db_session.scalars(
            select(Document).where(Document.dataset_id == did).order_by(Document.id)
        )
    )
    # 서로 다른 중간 조각에서 두 번 나눈 형제 가지는 하나의 원문을 공유한다.
    root, left, right, first, second = docs
    left.source_document_id = right.source_document_id = root.id
    first.source_document_id = left.id
    second.source_document_id = right.id
    await db_session.flush()
    groups = await splitting.link_queries(
        db_session, dataset_id=did, positives={-1: [first.id], 2: [second.id]}
    )
    roots = groups.representatives()
    assert roots[-1] == roots[2]


async def test_generation_exclusion_covers_secondary_evidence(client, db_session, monkeypatch):
    path, _ = await ready(client, db_session, monkeypatch)
    body = await propose(client, path, monkeypatch)
    await db_session.execute(
        update(Document).where(Document.text == TEXTS[1]).values(skip_generation=True)
    )
    await db_session.commit()
    plan = (await client.get(path + "/plan")).json()
    assert [(f["number"], f["protected"]) for f in plan["facts"]] == [(1, True), (3, False)]
    assert all(d["stale"] for d in plan["drafts"])
    assert (await client.post(path + "/apply", json=body)).status_code == 409

    async def no_llm(*args, **kwargs):
        pytest.fail("제외한 자료는 AI에 보내면 안 된다")

    monkeypatch.setattr(llm, "chat", no_llm)
    request = {
        "version": plan["version"],
        "numbers": [1],
        "count": 2,
        "fingerprint": plan["fingerprint"],
    }
    assert (await client.post(path + "/generate", json=request)).status_code == 409
