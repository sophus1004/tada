"""평가 모듈 테스트 에이전트: 실행 기록 줄 만들기, 올려서 가져오기를 끝까지 돌리기, 가짜 임베딩 · 판정 모델 · LLM 서버.

파일 올리기는 시스템 에이전트(tests.system.helpers)를 쓴다.
"""

import hashlib
import json
from typing import Any

import httpx
from sqlalchemy.ext.asyncio import AsyncSession

from tada.modules.evaluation import analysis
from tada.modules.evaluation import service as evaluation_service
from tada.modules.evaluation.jobs import run_analysis_job, run_import_job
from tada.modules.evaluation.schemas import ImportCreate
from tada.system import connections as connections_service
from tada.system import imports as imports_service
from tada.system import jobs
from tada.system.models import ConnectionRole, Import, LlmProvider
from tests.system.helpers import (
    DECISION_MODEL_URL,
    EMBEDDING_MODEL,
    EMBEDDING_URL,
    LLM_KEY,
    LLM_URL,
    upload,
)

API = "/api/v1/evaluation"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_order",
            "description": "주문 상태를 찾는다",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cancel_order",
            "description": "주문을 취소한다",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_orders",
            "description": "기간으로 주문 목록을 찾는다",
            "parameters": {
                "type": "object",
                "properties": {"period": {"type": "string"}, "status": {"type": "string"}},
                "required": ["period"],
            },
        },
    },
]

# 실행 기록의 필드 맞춤 (테스트 파일의 칸 이름)
RUNS_MAPPING: dict[str, Any] = {
    "kind": "runs",
    "messages": "messages",
    "tools": "tools",
    "task_key": "task_id",
    "run_key": "run_id",
    "outcome": "outcome",
    "failed_step": "failed_step",
    "failure": "failure",
    "rater": "rater",
    "reason": "reason",
    "judge_score": "judge_score",
}


def _call(call_id: str, name: str, arguments: dict[str, Any] | str) -> dict[str, Any]:
    text = arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False)
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": text}}
        ],
    }


def lookup_run(user: str, order: str, status: str, answer: str) -> list[dict[str, Any]]:
    """주문을 찾아 답하는 실행: 사용자 · 호출(2번) · 결과 · 답(4번)."""
    return [
        {"role": "user", "content": user},
        _call("c1", "get_order", {"order_id": order}),
        {
            "role": "tool",
            "tool_call_id": "c1",
            "content": json.dumps({"status": status}, ensure_ascii=False),
        },
        {"role": "assistant", "content": answer},
    ]


def cancel_run(user: str, order: str, *, confirm: bool) -> list[dict[str, Any]]:
    """주문을 취소하는 실행. confirm이면 취소 전에 확인을 묻고 동의를 받는다."""
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": user},
        _call("c1", "get_order", {"order_id": order}),
        {"role": "tool", "tool_call_id": "c1", "content": '{"status": "결제 완료"}'},
    ]
    if confirm:
        messages += [
            {"role": "assistant", "content": f"{order} 주문을 취소할까요? 되돌릴 수 없습니다."},
            {"role": "user", "content": "네, 취소해 주세요."},
        ]
    messages += [
        _call("c2", "cancel_order", {"order_id": order}),
        {"role": "tool", "tool_call_id": "c2", "content": '{"result": "취소 완료"}'},
        {"role": "assistant", "content": f"{order} 주문을 취소했습니다."},
    ]
    return messages


def broken_run(user: str) -> list[dict[str, Any]]:
    """인자 JSON이 깨진 호출이 든 실행 (도구 호출 형식)."""
    return [
        {"role": "user", "content": user},
        _call("c1", "get_order", '{"order_id": "D1"'),
        {"role": "tool", "tool_call_id": "c1", "content": '{"error": "잘못된 요청"}'},
        {"role": "assistant", "content": "확인 중 오류가 났습니다."},
    ]


def row(
    task_id: str,
    run_id: str,
    messages: list[dict[str, Any]],
    *,
    outcome: str = "",
    failed_step: int | str = "",
    failure: str = "",
    rater: str = "",
    reason: str = "",
    judge_score: float | str = "",
) -> dict[str, Any]:
    """실행 기록 파일의 한 줄."""
    return {
        "task_id": task_id,
        "run_id": run_id,
        "messages": messages,
        "tools": TOOLS,
        "outcome": outcome,
        "failed_step": failed_step,
        "failure": failure,
        "rater": rater,
        "reason": reason,
        "judge_score": judge_score,
    }


def jsonl_bytes(rows: list[dict[str, Any]]) -> bytes:
    """줄들을 JSONL 파일 내용으로."""
    return "\n".join(json.dumps(item, ensure_ascii=False) for item in rows).encode()


async def import_rows(
    db_session: AsyncSession,
    rows: list[dict[str, Any]],
    *,
    mapping: dict[str, Any] | None = None,
    name: str = "평가 시험",
    dataset_id: int | None = None,
) -> Import:
    """줄들을 올리고 가져오기를 끝까지 돌린다(새 데이터셋 · 또는 dataset_id에 더하기)."""
    preview = await upload(db_session, "runs.jsonl", jsonl_bytes(rows))
    data = ImportCreate.model_validate(
        {
            **({"dataset_id": dataset_id} if dataset_id else {"new_dataset_name": name}),
            "source": "file",
            "upload_id": preview.upload_id,
            "mapping": mapping or RUNS_MAPPING,
        }
    )
    created = await evaluation_service.create_import(db_session, data=data)
    assert created.job_id is not None
    job = await jobs.get_job(db_session, job_id=created.job_id)
    await run_import_job(job)
    return await imports_service.get_import(db_session, import_id=created.id)


async def import_references(
    db_session: AsyncSession, *, dataset_id: int, texts: list[str]
) -> Import:
    """대조할 학습 데이터 글들을 데이터셋에 더한다."""
    return await import_rows(
        db_session,
        [{"text": text} for text in texts],
        mapping={"kind": "reference", "text": "text"},
        dataset_id=dataset_id,
    )


# ---------- 가짜 서버 ----------


def embedding_transport(groups: dict[str, int] | None = None) -> httpx.MockTransport:
    """가짜 임베딩: groups의 낱말이 든 글은 그 무리 벡터(같은 무리는 코사인 ≥ 0.99), 아니면 글마다 다른 벡터."""
    groups = groups or {}

    def vector(text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        noise = [digest[index] / 255 - 0.5 for index in range(8)]
        for word, slot in groups.items():
            if word in text:
                base = [0.0] * 8
                base[slot] = 1.0
                return [value + 0.02 * shake for value, shake in zip(base, noise, strict=True)]
        return [shake * 2 for shake in noise]

    def reply(request: httpx.Request) -> httpx.Response:
        texts = json.loads(request.content)["input"]
        data = [{"index": i, "embedding": vector(text)} for i, text in enumerate(texts)]
        return httpx.Response(200, json={"data": data})

    return httpx.MockTransport(reply)


# 가짜 판정 모델이 '아니오 · 실패'로 보는 표시 · 순서에 따라 답이 뒤집히는 표시
NO_MARK = "D9"
FLIP_MARK = "흔들림"


def decision_model_transport() -> httpx.MockTransport:
    """가짜 판정 모델: 상태에 NO_MARK가 있으면 아니오 · 실패, 아니면 예 · 성공. FLIP_MARK가 있으면 늘 첫 선택지를 고른다
    (선택지 순서를 바꾸면 답이 바뀐다). 확신은 0.9, 뒤집히는 판정은 0.55. 받은 요청은 .requests에."""
    requests: list[dict[str, Any]] = []

    def reply(request: httpx.Request) -> httpx.Response:
        if request.url.path != "/v1/systemone":
            return httpx.Response(404)
        body = json.loads(request.content)
        requests.append(body)
        state = json.dumps(body["state"], ensure_ascii=False)
        answers = {}
        for name, question in body["questions"].items():
            options = list(question["criteria"])
            good = "success" if "success" in options else "yes"
            bad = "fail" if "fail" in options else "no"
            if FLIP_MARK in state:
                choice, confidence = options[0], 0.55
            elif NO_MARK in state:
                choice, confidence = bad, 0.9
            else:
                choice, confidence = good, 0.9
            probabilities = {
                option: (1 - confidence) / max(len(options) - 1, 1) for option in options
            }
            probabilities[choice] = confidence
            answers[name] = {
                "type": "choice",
                "choice": choice,
                "probabilities": probabilities,
                "confidence": confidence,
            }
        return httpx.Response(200, json={"model": "laya-test", "answers": answers})

    transport = httpx.MockTransport(reply)
    transport.requests = requests  # type: ignore[attr-defined]
    return transport


def llm_message(content: str, tool_calls: list[dict[str, Any]] | None = None) -> httpx.Response:
    """가짜 LLM(OpenAI 모양)의 답 하나."""
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return httpx.Response(
        200,
        json={
            "choices": [{"message": message}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
        },
    )


async def connect_models(
    db_session: AsyncSession,
    *,
    embedding: bool = True,
    decision_model: bool = True,
    llm: bool = False,
) -> None:
    """가짜 임베딩 · 판정 모델 · LLM 서버를 연결한 것처럼 저장한다."""
    if embedding:
        await connections_service.save_connection(
            db_session, role=ConnectionRole.EMBEDDING, base_url=EMBEDDING_URL, model=EMBEDDING_MODEL
        )
    if decision_model:
        await connections_service.save_connection(
            db_session, role=ConnectionRole.DECISION_MODEL, base_url=DECISION_MODEL_URL, model=None
        )
    if llm:
        await connections_service.save_connection(
            db_session,
            role=ConnectionRole.LLM,
            base_url=LLM_URL,
            model="test-chat",
            provider=LlmProvider.OPENAI,
            api_key=LLM_KEY,
        )


async def build_analysis(
    db_session: AsyncSession,
    *,
    dataset_id: int,
    transport: httpx.AsyncBaseTransport | None = None,
    decision_model: httpx.AsyncBaseTransport | None = None,
    llm: httpx.AsyncBaseTransport | None = None,
) -> analysis.AnalysisState:
    """[분석 만들기]를 누르고 작업 실행기처럼 끝까지 돌린 뒤 상태를 돌려준다."""
    state = await analysis.start_analysis(db_session, dataset_id=dataset_id)
    assert state.run is not None and state.run.job_id is not None
    job = await jobs.get_job(db_session, job_id=state.run.job_id)
    await run_analysis_job(
        job, transport=transport, decision_model_transport=decision_model, llm_transport=llm
    )
    return await analysis.get_analysis_state(db_session, dataset_id=dataset_id)
