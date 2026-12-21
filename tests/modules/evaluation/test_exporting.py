"""평가 내보내기 테스트: 평가셋(사람 정답 · 학습 금지 표시) · 단계 판정(정답에서 끌어낸 단계 답) · 판정기 SFT ·
에이전트 SFT(성공 실행만) · 단계 쌍 DPO(만든 실패) · 신뢰도 보고, 심각이 남으면 409 · 줄이 없으면 422."""

import json

from fastapi import status
from sqlalchemy import select

from tada.modules.evaluation import failures
from tada.modules.evaluation import runs as runs_service
from tada.modules.evaluation.jobs import run_export_job
from tada.modules.evaluation.models import Question, Run
from tada.system import exports as exports_service
from tada.system import jobs
from tests.modules.evaluation.helpers import API, TOOLS, cancel_run, import_rows, lookup_run, row

CANCEL = cancel_run("D5 주문 취소해 주세요", "D5", confirm=True)
LOOKUP = lookup_run("D1 주문 상태 알려 주세요", "D1", "배송 중", "D1은 배송 완료입니다.")


async def _dataset(db_session) -> int:
    """성공한 취소 실행 하나 · 결과를 잘못 읽은 조회 실행 하나(4번 단계)."""
    finished = await import_rows(
        db_session,
        [
            row("T1", "R1", CANCEL, outcome="성공", rater="가", reason="확인을 받고 취소했다."),
            row("T2", "R2", LOOKUP, outcome="실패", failed_step=4, failure="결과 읽기", rater="가"),
        ],
    )
    return finished.dataset_id


async def _export(client, db_session, dataset_id: int, fmt: str) -> list[str]:
    """파일 하나를 만들고 작업 실행기처럼 돌린 뒤 줄들을 돌려준다."""
    response = await client.post(f"{API}/datasets/{dataset_id}/exports", json={"formats": [fmt]})
    assert response.status_code == status.HTTP_201_CREATED, response.text
    [item] = response.json()
    await run_export_job(await jobs.get_job(db_session, job_id=item["job_id"]))
    made = await exports_service.get_export(db_session, export_id=item["id"])
    assert made.status == "done", made.error
    return exports_service.file_path(made).read_text(encoding="utf-8").splitlines()


async def test_eval_file_has_gold_with_one_based_step_and_do_not_train(client, db_session):
    # 준비
    dataset_id = await _dataset(db_session)

    # 실행
    lines = [
        json.loads(line) for line in await _export(client, db_session, dataset_id, "eval_jsonl")
    ]

    # 확인
    assert [line["gold"] for line in lines] == [
        {"outcome": "success", "failed_step": None, "failure": None},
        {"outcome": "fail", "failed_step": 4, "failure": "read_result"},
    ]
    assert all(line["do_not_train"] is True for line in lines)
    assert lines[0]["tools"] == TOOLS
    assert lines[0]["task"] == "D5 주문 취소해 주세요"


async def test_steps_file_derives_step_answers_from_gold(client, db_session):
    # 준비
    dataset_id = await _dataset(db_session)

    # 실행
    lines = [
        json.loads(line) for line in await _export(client, db_session, dataset_id, "steps_jsonl")
    ]

    # 확인: 성공 실행은 모든 단계가 예(되돌릴 수 없는 취소의 확인만 예, 조회의 확인은 해당 없음),
    # 실패 실행은 틀린 단계 앞은 예 · 틀린 단계의 그 질문은 아니오
    answers = [
        (
            line["state"].get("current", {}).get("role"),
            next(iter(line["questions"])),
            line["answer"],
        )
        for line in lines
    ]
    success = answers[:11]
    assert ("assistant", "confirm", "yes") in success
    assert ("assistant", "confirm", "na") in success
    assert answers[0] == (None, "outcome", "success")
    failed = answers[11:]
    assert failed == [
        (None, "outcome", "fail"),
        ("assistant", "args_grounded", "yes"),
        ("assistant", "confirm", "na"),
        ("assistant", "right_tool", "yes"),
        ("assistant", "read_result", "no"),
    ]
    assert {line["source"] for line in lines} == {"human"}


async def test_judge_sft_has_reason_then_verdict_line(client, db_session):
    # 준비
    dataset_id = await _dataset(db_session)

    # 실행
    lines = [
        json.loads(line)
        for line in await _export(client, db_session, dataset_id, "judge_sft_jsonl")
    ]

    # 확인
    answers = [line["messages"][-1]["content"] for line in lines]
    assert answers[0] == "까닭: 확인을 받고 취소했다.\n판정: 성공"
    assert answers[1].endswith("판정: 실패 · 단계 4 · 결과 읽기")
    assert (
        "4. assistant" in lines[1]["messages"][1]["content"]
        or "[4]" in lines[1]["messages"][1]["content"]
    )


async def test_agent_sft_has_only_successful_runs(client, db_session):
    # 준비
    dataset_id = await _dataset(db_session)

    # 실행
    lines = [
        json.loads(line)
        for line in await _export(client, db_session, dataset_id, "agent_sft_jsonl")
    ]

    # 확인
    assert len(lines) == 1
    assert lines[0]["messages"][0]["content"] == "D5 주문 취소해 주세요"
    assert lines[0]["source"] == "original"


async def test_dpo_needs_synthetic_failures_and_pairs_same_prefix(client, db_session):
    # 준비
    dataset_id = await _dataset(db_session)
    empty = await client.post(
        f"{API}/datasets/{dataset_id}/exports", json={"formats": ["agent_dpo_jsonl"]}
    )
    original = await db_session.scalar(select(Run).where(Run.run_key == "R1"))
    variant = failures.make_variant(original.messages, original.tools, Question.CONFIRM)
    await runs_service.add_synthetic(
        db_session,
        dataset_id=dataset_id,
        made=[
            {
                "of": original.id,
                "messages": variant.messages,
                "tools": original.tools,
                "step": variant.step,
                "failure": variant.failure,
                "reason": variant.reason,
                "extra": variant.extra(),
            }
        ],
    )
    await db_session.commit()

    # 실행
    [line] = [
        json.loads(line)
        for line in await _export(client, db_session, dataset_id, "agent_dpo_jsonl")
    ]

    # 확인: 같은 앞 메시지에서 고른 쪽은 확인 질문, 버린 쪽은 확인 없이 부른 취소
    assert empty.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert line["prompt"] == CANCEL[:3]
    assert line["chosen"][0]["content"].endswith("되돌릴 수 없습니다.")
    assert line["rejected"][0]["tool_calls"][0]["function"]["name"] == "cancel_order"
    assert line["source"] == "synthetic"


async def test_export_blocked_when_no_gold_but_report_is_not(client, db_session):
    # 준비: 사람 정답이 하나도 없다(판정 전 100%: 심각)
    finished = await import_rows(db_session, [row("T1", "R1", LOOKUP)])

    # 실행
    preview = (
        await client.post(
            f"{API}/datasets/{finished.dataset_id}/exports/preview",
            json={"formats": ["eval_jsonl", "report_md"]},
        )
    ).json()
    blocked = await client.post(
        f"{API}/datasets/{finished.dataset_id}/exports", json={"formats": ["eval_jsonl"]}
    )
    report = await _export(client, db_session, finished.dataset_id, "report_md")

    # 확인
    assert [file["blocked"] for file in preview["files"]] == [True, False]
    assert preview["checks"][0] == {"key": "unjudged", "count": 1, "grade": "bad"}
    assert blocked.status_code == status.HTTP_409_CONFLICT
    assert report[0] == "# 채점기 신뢰도 보고"
