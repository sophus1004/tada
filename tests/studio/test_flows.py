"""스튜디오 워크플로우: LLM이 요청을 읽고 짜고(가짜 LLM), 규칙이 버전 · 문턱 · 물을 것 · 시험 길을 정하는지.

만들기 → 묻는 중(웹훅 주소 · 짐작한 표) → 답하기 → 다 짬(바뀐 단계 · 로드한 버전으로 시험), 모양이 틀린 답은 한 번 더 묻고
그래도 틀리면 실패, 규칙 위반(LLM 없음 422 · 짜는 중 409 · 묻지 않는데 답 409 · 없는 워크플로우 404).
"""

import json
from typing import Any

import httpx
import pytest
from fastapi import status
from sqlalchemy import select

from tada.studio import builder
from tada.studio.jobs import run_build_job
from tada.studio.models import FlowVersion
from tada.system import connections as connections_service
from tada.system import devices, jobs, serving, training
from tada.system.config import get_settings
from tada.system.devices import Device
from tada.system.models import ConnectionRole, LlmProvider
from tests.system.helpers import (
    LLM_KEY,
    LLM_URL,
    make_loadable_line,
    trained_server_transport,
)

API = "/api/v1/studio"

# 평가셋 문턱 표(평가셋 100): 0.8부터 자동이 모두 맞는다
THRESHOLDS = [
    {"th": 0.5, "auto": 98, "correct": 95},
    {"th": 0.8, "auto": 90, "correct": 90},
    {"th": 0.9, "auto": 85, "correct": 85},
]
REQUEST = "고객 문의가 들어오면 유형을 나눠 담당 팀 웹훅으로 보내 줘. 헷갈리면 사람이 먼저 보게 하고 거의 틀리지 않게."
WEBHOOK = "https://hooks.example.co.kr/cs"


@pytest.fixture(autouse=True)
def fake_devices(monkeypatch):
    monkeypatch.setattr(
        devices, "list_devices", lambda: [Device(key="cpu", label="CPU", name="10코어")]
    )


def _plan(model_id: int, *, url: str | None = None, guessed: bool = True) -> dict[str, Any]:
    return {
        "name": "고객 문의 → 담당 팀",
        "summary": "API 입구 → 유형 분류 → 헷갈리면 사람 확인 → 담당 팀 웹훅",
        "model_id": model_id,
        "model_why": "라벨이 문의 유형과 맞음",
        "entry": "api",
        "max_chars": 500,
        "review": True,
        "target_accuracy": 0.99,
        "review_labels": [],
        "map": {
            "field": "team",
            "table": {"인사": "안내팀", "환불": "정산팀", "배송": "물류팀"},
            "guessed": guessed,
        },
        "outputs": [{"kind": "webhook", "url": url}],
        "questions": [] if url else [{"key": "webhook_url", "question": "웹훅 주소"}],
        "examples": ["환불해 주세요", "택배가 안 와요", "안녕하세요"],
    }


def fake_llm(model_id: int, *, garbage: bool = False) -> httpx.MockTransport:
    """가짜 LLM: 계획은 JSON(답이 오면 웹훅 주소를 채우고 짐작을 거둠), 보고는 두 줄. garbage면 계획 대신 모양이 틀린 글."""
    seen: list[dict[str, Any]] = []

    def reply(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        system = body["messages"][0]["content"]
        user = body["messages"][-1]["content"]
        if system == builder.REPORT_SYSTEM:
            content = json.dumps(
                {"ready": "목표는 맞는다.", "improve": "학습 데이터를 더한다."}, ensure_ascii=False
            )
        elif garbage:
            content = "모르겠습니다"
        elif "사람의 답" in user:
            content = json.dumps(_plan(model_id, url=WEBHOOK, guessed=False), ensure_ascii=False)
        else:
            content = json.dumps(_plan(model_id), ensure_ascii=False)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            },
        )

    transport = httpx.MockTransport(reply)
    transport.seen = seen  # type: ignore[attr-defined]
    return transport


async def _connect_llm(db_session) -> None:
    await connections_service.save_connection(
        db_session,
        role=ConnectionRole.LLM,
        base_url=LLM_URL,
        model="test-chat",
        provider=LlmProvider.OPENAI,
        api_key=LLM_KEY,
    )


async def _version_line(db_session) -> tuple[int, int]:
    """로드할 수 있는 버전(문턱 표 · 평가셋 100)이 있는 데이터셋 번호와 버전 기록 번호."""
    dataset = await make_loadable_line(db_session)
    model = await training.get_model(db_session, dataset_id=dataset.id, number=1)
    model.metrics = {"thresholds": THRESHOLDS}
    model.eval_count = 100
    await db_session.commit()
    return dataset.id, model.id


async def _run_latest(db_session, body: dict[str, Any], **transports: Any) -> None:
    """가장 새 버전의 짜기 작업을 작업 실행기처럼 돌린다."""
    flow_id = body["id"]
    version = await db_session.scalar(
        select(FlowVersion)
        .where(FlowVersion.flow_id == flow_id)
        .order_by(FlowVersion.number.desc())
        .limit(1)
    )
    assert version is not None and version.job_id is not None
    job = await jobs.get_job(db_session, job_id=version.job_id)
    await run_build_job(job, **transports)


async def test_create_flow_returns_422_without_an_llm_connection(client, db_session):
    # 실행
    response = await client.post(f"{API}/flows", json={"request": REQUEST})

    # 확인
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert "LLM 연결" in response.json()["detail"]


async def test_build_asks_for_the_webhook_then_finishes_with_the_answer(client, db_session):
    # 준비
    dataset_id, model_id = await _version_line(db_session)
    await _connect_llm(db_session)
    llm = fake_llm(model_id)

    # 실행: 만들기 → 짜기 → 답하기 → 짜기(버전을 로드한 뒤)
    created = await client.post(f"{API}/flows", json={"request": REQUEST})
    await _run_latest(db_session, created.json(), llm_transport=llm)
    asking = (await client.get(f"{API}/flows/{created.json()['id']}")).json()
    await serving.load(
        db_session,
        settings=get_settings(),
        dataset_id=dataset_id,
        number=1,
        device="cpu",
        training_active=False,
    )
    answered = await client.post(
        f"{API}/flows/{created.json()['id']}/answer", json={"text": f"웹훅은 {WEBHOOK}, 표는 맞음"}
    )
    await _run_latest(
        db_session, answered.json(), llm_transport=llm, model_transport=trained_server_transport()
    )
    ready = (await client.get(f"{API}/flows/{created.json()['id']}")).json()
    listed = (await client.get(f"{API}/flows")).json()

    # 확인: 첫 버전은 묻는 중(웹훅 주소 · 짐작한 표), 문턱은 규칙(0.99를 맞는 가장 낮은 0.8), 버전이 언로드되어 있어 시험은 건너뜀
    assert created.status_code == status.HTTP_201_CREATED
    first = asking["versions"][0]
    assert first["status"] == "asking"
    assert asking["name"] == "고객 문의 → 담당 팀"
    assert [step["key"] for step in first["spec"]["steps"]] == [
        "in",
        "clean",
        "cls",
        "gate",
        "map",
        "out",
        "review",
        "out2",
    ]
    assert first["report"]["threshold"] == 0.8
    assert {item["key"] for item in first["report"]["questions"]} == {"webhook_url", "map_check"}
    assert first["report"]["tests"]["skipped"]
    assert [step["key"] for step in first["steps"]] == [
        "plan",
        "model",
        "shape",
        "threshold",
        "test",
        "ask",
        "report",
    ]
    # 확인: 답한 버전은 다 짬, 바뀐 단계(출구 · 표) · 로드한 버전으로 시험(환불 0.95 ≥ 0.8 → 정산팀)
    second = ready["versions"][0]
    assert (second["number"], second["kind"], second["status"]) == (2, "answer", "ready")
    assert set(second["report"]["changed"]) >= {"out", "map"}
    route = second["report"]["tests"]["rows"][0]
    assert (route["label"], route["route"], route["value"]) == ("환불", "auto", "정산팀")
    assert [item["q"] for item in second["report"]["say"]] == [
        "배포해도 되나?",
        "무엇을 하면 나아지나?",
    ]
    assert second["tokens"] > 0
    assert listed[0]["model_name"] == "고객 문의 #1"
    assert "사람의 답" in llm.seen[-2]["messages"][-1]["content"]
    training.remove_dataset_models(get_settings(), dataset_id=dataset_id)


async def test_build_fails_when_the_plan_shape_stays_wrong(client, db_session):
    # 준비
    dataset_id, model_id = await _version_line(db_session)
    await _connect_llm(db_session)

    # 실행
    created = await client.post(f"{API}/flows", json={"request": REQUEST})
    await _run_latest(db_session, created.json(), llm_transport=fake_llm(model_id, garbage=True))
    flow = (await client.get(f"{API}/flows/{created.json()['id']}")).json()

    # 확인: 한 번 더 묻고도 틀리면 버전은 실패(까닭)
    version = flow["versions"][0]
    assert version["status"] == "failed"
    assert "정해진 모양" in version["error"]
    training.remove_dataset_models(get_settings(), dataset_id=dataset_id)


async def test_requests_are_refused_while_building_or_when_nothing_is_asked(client, db_session):
    # 준비
    dataset_id, model_id = await _version_line(db_session)
    await _connect_llm(db_session)
    created = await client.post(f"{API}/flows", json={"request": REQUEST})
    flow_id = created.json()["id"]

    # 실행 · 확인: 짜는 중에는 고치기 · 답하기 409, 없는 워크플로우 404
    busy = await client.post(f"{API}/flows/{flow_id}/change", json={"text": "문턱을 올려 줘"})
    missing = await client.get(f"{API}/flows/{flow_id + 999}")
    assert busy.status_code == status.HTTP_409_CONFLICT
    assert missing.status_code == status.HTTP_404_NOT_FOUND

    # 실행 · 확인: 다 짠 뒤(묻는 중)에는 고치기를 받고, 고친 버전이 짜는 중이면 답하기도 409
    await _run_latest(db_session, created.json(), llm_transport=fake_llm(model_id))
    changed = await client.post(
        f"{API}/flows/{flow_id}/change", json={"text": "AS는 늘 사람이 보게 해 줘"}
    )
    refused = await client.post(f"{API}/flows/{flow_id}/answer", json={"text": "맞음"})
    assert changed.status_code == status.HTTP_201_CREATED
    assert changed.json()["versions"][0]["kind"] == "change"
    assert refused.status_code == status.HTTP_409_CONFLICT
    training.remove_dataset_models(get_settings(), dataset_id=dataset_id)


async def test_candidates_list_versions_the_llm_can_pick(client, db_session):
    # 준비
    dataset_id, model_id = await _version_line(db_session)

    # 실행
    response = await client.get(f"{API}/candidates")

    # 확인: 파일 · 라벨 이름이 있는 버전만, LLM에 보이는 모양 그대로
    assert response.status_code == status.HTTP_200_OK
    assert [(item["id"], item["name"], item["loaded"]) for item in response.json()] == [
        (model_id, "고객 문의 #1", False)
    ]
    training.remove_dataset_models(get_settings(), dataset_id=dataset_id)
