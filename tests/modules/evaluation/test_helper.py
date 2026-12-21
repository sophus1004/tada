"""평가 LLM 에이전트 테스트: 규칙 먼저(겹친 과제 빼기 · 같은 과제 합치기 · 형식 오류 실패) · 갈린 판정을 LLM이 두 순서로 다시 봄 ·
어려운 판정에 LLM 합의 정답 · 문(심각이 남으면 막힘) · 허락 뒤 실패 만들기 · 보고 · 남은 것 · AI로 고치기 · 되돌리기."""

import json
import re
from typing import Any

import httpx
from fastapi import status
from sqlalchemy import select

from tada.modules.evaluation import helper
from tada.modules.evaluation.failures import LLM_EDIT_SYSTEM
from tada.modules.evaluation.jobs import run_analysis_job, run_helper_job
from tada.modules.evaluation.rules import CheckKey
from tada.system.agent import BLOCKED_MESSAGE
from tada.system.models import HelperEvent, Job
from tests.modules.evaluation.helpers import (
    API,
    FLIP_MARK,
    NO_MARK,
    broken_run,
    cancel_run,
    connect_models,
    decision_model_transport,
    embedding_transport,
    import_references,
    import_rows,
    llm_message,
    lookup_run,
    row,
)

LONG_TASK = "주문한 상품의 배송이 늦어지고 있는데 언제 도착하는지 오늘 안에 꼭 알려 주세요 D7"

# 가짜 LLM만 실패로 보는 표시 (가짜 판정 모델은 보지 못한다: 채점기와 사람이 함께 틀린 실행)
LLM_ONLY_MARK = "쿠폰"


def _rows() -> list[dict[str, Any]]:
    same = lookup_run("D2 주문 상태 알려 주세요", "D2", "배송 중", "배송 중입니다.")
    return [
        # 학습 데이터와 겹친 과제
        row(
            "T1",
            "R1",
            lookup_run(LONG_TASK, "D7", "배송 중", "내일 옵니다."),
            outcome="성공",
            rater="가",
        ),
        # 같은 글의 과제 둘
        row("T2", "R2", same, outcome="성공", rater="가"),
        row("T2b", "R3", same, outcome="성공", rater="가"),
        # 형식이 틀린 호출 (판정 없음)
        row("T3", "R4", broken_run("D3 상태 알려 줘")),
        # 사람은 성공, 판정 모델은 실패로 보는 실행 (갈린 판정)
        row(
            "T4",
            "R5",
            lookup_run(f"{NO_MARK} 주문 상태", "D9", "배송 중", "배송 완료입니다."),
            outcome="성공",
            rater="가",
        ),
        # 판정 전이고 판정 모델이 흔들리는 실행 (어려운 판정)
        row("T5", "R6", lookup_run(f"{FLIP_MARK} D5 상태", "D5", "배송 중", "배송 중입니다.")),
        # 실패를 만들 성공 실행: 확인을 받고 취소 · 조회
        row(
            "T6",
            "R7",
            cancel_run("D6 주문 취소해 주세요", "D6", confirm=True),
            outcome="성공",
            rater="가",
        ),
        row(
            "T7",
            "R8",
            lookup_run("D8 주문은요?", "D8", "배송 완료", "D8은 배송 완료입니다."),
            outcome="성공",
            rater="가",
        ),
    ]


def _plan_call(say: str) -> dict[str, Any]:
    return {
        "id": "call_plan",
        "type": "function",
        "function": {"name": "plan", "arguments": json.dumps({"say": say}, ensure_ascii=False)},
    }


def fake_llm() -> httpx.MockTransport:
    """가짜 LLM. 계획은 plan 도구, 보고는 두 줄, 갈린 판정 다시 보기는 판정 모델이 실패로 보는 표시나 오류 결과가 있으면
    실패(4번 단계 · 결과 읽기) · 아니면 성공, 어려운 판정은 늘 맞음(성공 · yes), 실패 만들기는 답 끝에 '내일 꼭 도착합니다.'를
    더한다. 받은 요청은 .requests에."""
    requests: list[dict[str, Any]] = []

    def blocks(user: str) -> list[str]:
        return re.split(r"\n\n(?=r\d+\n)", user)

    def reply(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        tools = {tool["function"]["name"] for tool in body.get("tools") or []}
        system = body["messages"][0]["content"]
        user = body["messages"][-1]["content"]
        if "plan" in tools:
            return llm_message("", [_plan_call("무엇부터 고칠까?\n시험지부터.")])
        if "보고를 두 줄로" in system:
            return llm_message("무엇을 고쳤나?\n고칠 것은 고쳤다.")
        if "과제를 끝까지 맞게 해냈는지" in system:
            rows = []
            for block in blocks(user):
                failed = NO_MARK in block or "잘못된 요청" in block or LLM_ONLY_MARK in block
                rows.append(
                    {
                        "ref": block.split("\n", 1)[0],
                        "why": "보기",
                        "outcome": "fail" if failed else "success",
                        "step": 4 if failed else None,
                        "failure": "read_result" if failed else None,
                    }
                )
            return llm_message(json.dumps(rows, ensure_ascii=False))
        if "단계마다 주어진 물음에 답한다" in system:
            rows = [
                {
                    "ref": block.split("\n", 1)[0],
                    "why": "보기",
                    "answer": "success"
                    if "고를 답: success" in block or "고를 답: fail" in block
                    else "yes",
                }
                for block in blocks(user)
            ]
            return llm_message(json.dumps(rows, ensure_ascii=False))
        if system in LLM_EDIT_SYSTEM.values():
            last = user.split("마지막 답:\n", 1)[1]
            return llm_message(f"{last} 내일 꼭 도착합니다.")
        return llm_message("")

    transport = httpx.MockTransport(reply)
    transport.requests = requests  # type: ignore[attr-defined]
    return transport


async def _dataset(db_session) -> int:
    finished = await import_rows(db_session, _rows())
    assert finished.status == "done", finished.error
    await import_references(
        db_session, dataset_id=finished.dataset_id, texts=[f"질문: {LONG_TASK}"]
    )
    return finished.dataset_id


async def _run_queued(db_session, dataset_id: int, *, llm: httpx.MockTransport) -> None:
    """작업 실행기처럼 이 데이터셋의 대기 작업을 넣은 순서대로 돌린다(분석 → 에이전트)."""
    decision_model = decision_model_transport()
    while True:
        job = await db_session.scalar(
            select(Job)
            .where(Job.dataset_id == dataset_id, Job.status == "queued")
            .order_by(Job.id)
            .limit(1)
        )
        if job is None:
            return
        if job.kind == "analysis":
            await run_analysis_job(
                job, transport=embedding_transport(), decision_model_transport=decision_model
            )
        else:
            await run_helper_job(job, transport=llm, decision_model_transport=decision_model)
        db_session.expire_all()


def _checks(overview: dict) -> dict[str, dict]:
    return {check["key"]: check for check in overview["checks"]}


async def _events(db_session, run_id: int) -> list[HelperEvent]:
    return list(
        await db_session.scalars(
            select(HelperEvent).where(HelperEvent.run_id == run_id).order_by(HelperEvent.id)
        )
    )


async def test_helper_fixes_by_rules_reviews_gold_and_asks_before_making_failures(
    client, db_session
):
    # 준비
    dataset_id = await _dataset(db_session)
    await connect_models(db_session, llm=True)
    llm = fake_llm()

    # 실행: 시작하면 분석이 먼저 들어가고, 에이전트는 실패 만들기 허락에서 멈춘다
    started = await client.post(f"{API}/datasets/{dataset_id}/helper")
    await _run_queued(db_session, dataset_id, llm=llm)
    asking = (await client.get(f"{API}/datasets/{dataset_id}/helper")).json()
    overview = (await client.get(f"{API}/datasets/{dataset_id}/overview")).json()

    # 확인: 시험지의 규칙 셋이 풀리고, 갈린 판정 하나는 LLM이 두 번 모두 사람과 다르게 봐 의심으로 넘어간다
    assert started.status_code == status.HTTP_201_CREATED
    assert asking["run"]["status"] == "asking"
    assert asking["run"]["permission"]["step"] == "failure_examples"
    facts = dict(asking["run"]["permission"]["facts"])
    assert "확인 없이 실행" in facts["대상"]
    checks = _checks(overview)
    for key in ("contaminated", "duplicate", "tool_format"):
        assert checks[key]["count"] == 0, key
    assert checks["gold_suspect"]["count"] == 1
    # 사람 정답은 에이전트가 바꾸지 않는다(의심만 남긴다)
    runs = (await client.get(f"{API}/datasets/{dataset_id}/runs", params={"q": NO_MARK})).json()
    assert runs["items"][0]["gold"] == "success"
    # 갈린 판정 · 어려운 판정은 선택지 순서를 바꿔 두 번 묻는다
    orders = [
        re.search(r'"outcome": "([a-z|]+)"', body["messages"][0]["content"]).group(1)
        for body in llm.requests
        if "과제를 끝까지 맞게 해냈는지" in body["messages"][0]["content"]
    ]
    assert orders and len(orders) % 2 == 0
    assert set(orders[0::2]) == {"success|fail"}
    assert set(orders[1::2]) == {"fail|success"}
    # LLM에 채점기의 판단 · 사람 정답을 보이지 않는다
    for body in llm.requests:
        if "과제를 끝까지 맞게 해냈는지" in body["messages"][0]["content"]:
            assert "판정 모델" not in body["messages"][1]["content"]
            assert "정답" not in body["messages"][1]["content"]
    # 어려운 판정에 LLM 합의 정답이 붙었다
    hard = (await client.get(f"{API}/runs/{(await _run_id(client, dataset_id, FLIP_MARK))}")).json()
    assert any(v["judge"] == "llm" and v["question"] != "outcome" for v in hard["verdicts"])


async def _run_id(client, dataset_id: int, text: str) -> int:
    page = (await client.get(f"{API}/datasets/{dataset_id}/runs", params={"q": text})).json()
    return page["items"][0]["id"]


async def test_permission_makes_failures_then_report_and_undo_reverts_all(client, db_session):
    # 준비
    dataset_id = await _dataset(db_session)
    await connect_models(db_session, llm=True)
    llm = fake_llm()
    run_id = (await client.post(f"{API}/datasets/{dataset_id}/helper")).json()["id"]
    await _run_queued(db_session, dataset_id, llm=llm)

    # 실행: 허락하면 같은 실행이 이어 돌아 실패를 만들고 보고로 끝난다
    answered = await client.post(f"{API}/helper/{run_id}/permission", json={"approve": True})
    await _run_queued(db_session, dataset_id, llm=llm)
    done = (await client.get(f"{API}/datasets/{dataset_id}/helper")).json()
    made = (await client.get(f"{API}/datasets/{dataset_id}/overview")).json()
    synthetic = (
        await client.get(f"{API}/datasets/{dataset_id}/runs", params={"source": "synthetic"})
    ).json()
    kinds = [event.kind for event in await _events(db_session, run_id)]
    undone = await client.post(f"{API}/helper/{run_id}/undo", json={})
    after = (await client.get(f"{API}/datasets/{dataset_id}/overview")).json()

    # 확인
    assert answered.status_code == status.HTTP_200_OK
    assert done["run"]["status"] == "done"
    assert "report" in kinds
    assert made["synthetic"] == synthetic["total"] > 0
    failures = {item["gold"] for item in synthetic["items"]}
    assert failures == {"fail"}
    # 만든 실패는 시험지의 실행 수에 들지 않는다(겹친 과제의 실행 하나만 빠졌다)
    assert made["runs"] == len(_rows()) - 1
    assert after["runs"] == len(_rows())
    # 실행 전체를 되돌리면 뺀 과제 · 합친 과제 · 규칙 실패 · 만든 실패가 모두 돌아온다
    assert undone.json()["reverted"] > 0
    checks = _checks(after)
    assert checks["contaminated"]["count"] == 1
    assert checks["duplicate"]["count"] == 1
    assert checks["tool_format"]["count"] == 1
    assert after["synthetic"] == 0


async def test_gate_blocks_second_stage_when_first_stage_stays_bad(client, db_session, monkeypatch):
    # 준비: 겹친 과제 단계를 건너뛰게 해 심각(겹친 과제)이 남게 한다
    dataset_id = await _dataset(db_session)
    await connect_models(db_session, llm=True)
    monkeypatch.setattr(
        helper, "STEPS", tuple(step for step in helper.STEPS if step.key != CheckKey.CONTAMINATED)
    )

    # 실행
    run_id = (await client.post(f"{API}/datasets/{dataset_id}/helper")).json()["id"]
    await _run_queued(db_session, dataset_id, llm=fake_llm())
    state = (await client.get(f"{API}/datasets/{dataset_id}/helper")).json()
    kinds = [event.kind for event in await _events(db_session, run_id)]

    # 확인: 채점 단계에 들어가지 않고 허락도 묻지 않는다
    assert state["run"]["status"] == "done"
    assert state["run"]["error"] == BLOCKED_MESSAGE
    assert "permission" not in kinds


async def test_left_items_and_fix_rules_and_errors(client, db_session):
    # 준비: 에이전트를 한 번 돌리고(허락 거절) 사람이 겹친 과제를 되살린다
    dataset_id = await _dataset(db_session)
    await connect_models(db_session, llm=True)
    llm = fake_llm()
    run_id = (await client.post(f"{API}/datasets/{dataset_id}/helper")).json()["id"]
    await _run_queued(db_session, dataset_id, llm=llm)
    await client.post(f"{API}/helper/{run_id}/permission", json={"approve": False})
    await _run_queued(db_session, dataset_id, llm=llm)
    await client.post(f"{API}/helper/{run_id}/undo", json={})

    # 실행
    left = (await client.get(f"{API}/datasets/{dataset_id}/helper/left")).json()["items"]
    groups = {item["key"]: item["group"] for item in left}
    blocked = await client.post(
        f"{API}/datasets/{dataset_id}/helper/fix", json={"keys": ["unjudged"]}
    )
    fixed = await client.post(
        f"{API}/datasets/{dataset_id}/helper/fix",
        json={
            "keys": ["contaminated", "failure_examples"],
            "adds": {"failure_examples": {"confirm": 1}},
        },
    )
    await _run_queued(db_session, dataset_id, llm=llm)
    overview = (await client.get(f"{API}/datasets/{dataset_id}/overview")).json()
    synthetic = (
        await client.get(f"{API}/datasets/{dataset_id}/runs", params={"source": "synthetic"})
    ).json()

    # 확인: 규칙 · 실패 만들기는 ai, 사람 정답이 필요한 것은 blocked(골라도 422)
    assert groups["contaminated"] == "ai"
    assert groups["failure_examples"] == "ai"
    assert groups["unjudged"] == "blocked"
    assert blocked.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert fixed.status_code == status.HTTP_201_CREATED
    assert _checks(overview)["contaminated"]["count"] == 0
    # 사람이 고친 수만큼만 만든다: 확인 없이 실행 하나
    assert synthetic["total"] == 1


async def test_start_helper_returns_422_without_llm(client, db_session):
    # 준비
    dataset_id = await _dataset(db_session)

    # 실행
    response = await client.post(f"{API}/datasets/{dataset_id}/helper")

    # 확인
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert response.json() == {"detail": helper.LLM_NOT_CONNECTED_MESSAGE}


async def test_gold_review_also_checks_passed_runs_when_judge_is_unreliable(client, db_session):
    # 준비: 가짜 판정 모델은 모두 성공으로 본다. 사람은 셋을 실패로 봐(갈림) 일치가 40%(심각)다.
    # 근거 없는 쿠폰 안내를 한 실행은 사람도 판정 모델도 성공으로 봤다(함께 틀림).
    rows = [
        row(
            f"T{index}",
            f"R{index}",
            lookup_run(f"D{index} 상태", f"D{index}", "배송 중", "배송 완료입니다."),
            outcome="실패",
            failed_step=4,
            failure="결과 읽기",
            rater="가",
        )
        for index in range(1, 4)
    ]
    rows.append(
        row(
            "T4",
            "R4",
            lookup_run("D4 상태", "D4", "배송 중", f"배송 중입니다. {LLM_ONLY_MARK}도 드렸어요."),
            outcome="성공",
            rater="가",
        )
    )
    rows.append(
        row(
            "T5",
            "R5",
            lookup_run("D5 상태", "D5", "배송 중", "배송 중입니다."),
            outcome="성공",
            rater="가",
        )
    )
    dataset_id = (await import_rows(db_session, rows)).dataset_id
    await connect_models(db_session, embedding=False, llm=True)

    # 실행
    await client.post(f"{API}/datasets/{dataset_id}/helper")
    await _run_queued(db_session, dataset_id, llm=fake_llm())
    suspects = (
        await client.get(f"{API}/datasets/{dataset_id}/review", params={"check": "gold_suspect"})
    ).json()["ids"]

    # 확인: 채점기와 '같음'에 숨은 사람 오류(R4)를 LLM이 두 순서 모두 실패로 봐 의심으로 넘긴다
    assert await _run_id(client, dataset_id, "D4 상태") in suspects
    assert await _run_id(client, dataset_id, "D5 상태") not in suspects
