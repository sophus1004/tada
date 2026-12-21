"""LLM 에이전트 (평가): 진단을 읽고, 스스로 묻고 답하며, 규칙 · LLM으로 시험지와 채점기 학습 데이터를 고친다. 채팅이 아니다.

한 번 실행 (작업 ("evaluation", "helper"))
  0 계획        진단 요약을 LLM에 보이고 무엇이 급한지 말하게 한다. 순서는 흐름을 따른다.
  1 시험지      학습 데이터와 겹친 과제(빼기) → 같은 과제(합치기) → 도구 호출 형식(실패 표시): 모두 규칙이다.
                → 갈린 판정 다시 보기: 채점기와 사람 정답이 갈린 실행을 LLM이 선택지 순서를 바꿔 두 번 본다.
                  두 번 모두 사람과 다르면 '사람 판정 의심'으로 사람에게 넘기고, 사람과 같으면 확인으로 둔다.
                  사람 정답은 바꾸지 않는다(시험지의 정답을 AI가 정하면 AI를 AI로 재게 된다).
  (문)          채점 단계에 들어가기 전에 시험지 검사를 다시 잰다. 심각이 남으면 막고 보고로 끝낸다.
  2 채점        정답 없는 어려운 판정: 판정 모델이 순서에 따라 뒤집혔거나 확신이 낮은 판정을 LLM이 두 순서로 보고
                두 번이 같으면 그 답을 채점기 학습용 정답(LLM 합의)으로 적는다. 갈리면 사람에게.
                → 실패 예 부족(허락): 한 곳만 바꾼 실패를 만들어 채점기 학습에만 쓴다. 시험 · 유형마다 수 · 비용을 보이고
                  허락을 받는다. 만든 것은 출처 synthetic으로 가리고 평가셋 · 지표에서 뺀다.
  보고          처음과 끝의 진단을 견줘 고친 검사 · 바꿈 · 비용을 싣고 LLM이 두 줄로 말한다. 실행은 여기서 끝난다.
LLM 판정에는 채점기의 점수 · 판단과 사람 정답을 보이지 않는다(보이면 LLM이 그쪽으로 끌린다). 까닭을 먼저 쓰게 한다.
단계는 닿은 때 잰다. 분석이 없거나 오래됐고 임베딩 · 판정 모델이 연결돼 있으면 시작할 때 분석 작업을 먼저 넣는다.
남은 것 · AI로 고치기(helper_fixes): 끝난 뒤 남은 것은 화면이 지금 진단으로 다시 센다. 사람이 고른 것만 같은 실행에 단계로 붙인다.
고치기는 바로 반영하고 결정 기록(evaluation_changes)에 실행 · 카드 번호와 함께 남긴다(카드 하나 · 실행 전체 되돌리기).
"""

import json
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

import httpx
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from tada.modules.evaluation import analysis as analysis_service
from tada.modules.evaluation import failures, helper_fixes, problems, rules, runs
from tada.modules.evaluation import overview as overview_service
from tada.modules.evaluation import service as evaluation_service
from tada.modules.evaluation.helper_fixes import CHECK_NAMES, value_of
from tada.modules.evaluation.models import (
    Change,
    Choice,
    Judge,
    Question,
    Run,
    Task,
)
from tada.modules.evaluation.rules import CHECKS, CheckKey
from tada.modules.evaluation.steps import JUDGE_QUESTIONS, QUESTION_NAMES, step_label
from tada.system import agent as agent_service
from tada.system import connections, jobs
from tada.system import datasets as datasets_service
from tada.system import helper as helper_service
from tada.system import messages as messages_service
from tada.system.agent import (
    GRADE_BAD,
    GRADE_GOOD,
    LEFT_BLOCKED,
    PLAN_DECLINED,
    REPORT_KEY,
    STEP_ASK,
    STEP_DONE,
    STEP_RUNNING,
    STEP_SKIPPED,
    STEP_TODO,
    Agent,
    AgentBudgetExceeded,
    AgentStopped,
    OpenCheck,
    agent_tool,
    blocking,
    end_run,
    open_payload,
    report_step_row,
    seconds,
)
from tada.system.db import flush_or_conflict
from tada.system.exceptions import ConflictError, ExternalServiceError, InvalidInputError
from tada.system.llm import ChatMessage
from tada.system.models import (
    Connection,
    ConnectionRole,
    HelperEvent,
    HelperEventKind,
    HelperRun,
    HelperRunStatus,
)

HELPER_JOB_KIND = "helper"

LLM_NOT_CONNECTED_MESSAGE = "LLM이 연결되지 않았습니다. 설정 › 시스템 모델에서 LLM을 등록해 주세요."
ALREADY_RUNNING_MESSAGE = "에이전트가 이미 일하는 중입니다."
NOT_FIXABLE_MESSAGE = "AI로 고칠 수 없는 것을 골랐습니다. 남은 것을 다시 읽어 주세요."
UNDO_WHILE_RUNNING_MESSAGE = "에이전트가 일하는 중에는 되돌릴 수 없습니다. 멈춘 뒤 되돌려 주세요."
NOT_THIS_MODULE_MESSAGE = "평가 데이터셋의 에이전트가 아닙니다."
NOT_ASKING_MESSAGE = "허락을 기다리는 에이전트가 아닙니다."

# 실행 한 번에 쓰는 LLM 토큰 상한 (판단). 허락을 받은 실패 만들기의 토큰은 세지 않는다.
MAX_RUN_TOKENS = 80_000

# 한 단계에서 LLM과 주고받는 최대 횟수 · LLM 답 한 번의 최대 토큰
MAX_TURNS_PER_STEP = 8
MAX_REPLY_TOKENS = 1_500

# 바꾼 카드에 보이는 보기 수 · 보기 글자 수
CHANGE_SAMPLE_COUNT = 3
SAMPLE_LENGTH = 60

# LLM이 한 번에 보는 실행 수(갈린 판정) · 판정 수(어려운 판정) · 한 번 실행에 보는 최대 수 · 답의 최대 토큰.
# 갈린 판정은 한 건에 두 순서로 약 700토큰이 든다(gpt-5.4-mini · 예시 75건에 5.1만).
REVIEW_BATCH = 5
MAX_REVIEWS = 100

# 갈린 판정 다시 보기가 쓸 수 있는 실행 토큰 상한의 몫. 뒤 단계(어려운 판정 · 보고)가 쓸 자리를 남긴다
# (상한에 닿으면 실행이 그 자리에서 멈춘다).
REVIEW_TOKEN_SHARE = 0.6
HARD_BATCH = 10
VERDICT_MAX_TOKENS = 2_000

# 실행을 보일 때 메시지 수 · 메시지마다 글자 수 (긴 실행은 앞 FIRST_MESSAGES개와 뒤 나머지)
SHOWN_MESSAGES = 20
FIRST_MESSAGES = 4
SHOWN_CHARS = 300

# 실패 만들기: 허락 전 시험 수 · 한 번 실행에 만드는 최대 수 · 이만큼마다 카드 하나
TRIAL_VARIANTS = 3
MAX_SYNTH_PER_RUN = helper_fixes.MAX_SYNTH_PER_FIX
SYNTH_CHUNK = 20

PLAN_KEY = "plan"

# 갈린 판정 다시 보기의 단계 열쇠 (검사가 아니라 할 일: 채점기와 사람이 갈렸고 LLM이 아직 보지 않은 실행)
GOLD_REVIEW_KEY = "gold_review"
GOLD_REVIEW_NAME = "갈린 판정 다시 보기"

# 단계 줄의 까닭
PLAN_WAIT_ANALYSIS = "분석 기다림"
PLAN_NO_ANALYSIS = "분석 전"

# 흐름 단계: 1 시험지 · 2 채점
STAGE_TITLES = {1: "시험지", 2: "채점"}

# 바꾼 카드의 동작 이름 (보고의 '바꿈'이 동작마다 센다)
ACTION_NAMES = {
    "exclude": "평가에서 빼기",
    "merge": "과제 합치기",
    "fail": "실패 표시",
    "review": "LLM 판정",
    "hard": "LLM 정답",
    "synth": "실패 만들기",
}

SYSTEM_BASE = """너는 에이전트 평가 데이터 도구 TADA의 에이전트다. 진단에 나온 문제를 단계마다 고친다. 사람과 대화하지 않는다.
말하기: 도구를 부를 때마다 say에 스스로 묻고 답한 짧은 한국어를 쓴다. 물음은 한 줄로 '?'로 끝내고, 답은 한두 줄.
  존댓말 없이 짧게.
원칙:
- 규칙으로 되는 일은 규칙이 먼저 한다. 사람 정답은 바꾸지 않는다(의심은 사람에게 넘긴다).
- 만든 데이터는 채점기 학습에만 쓰고 시험지에 넣지 않는다."""

# 갈린 판정 다시 보기: 실행마다 과제를 해냈는지. 채점기 · 사람의 판단은 보이지 않는다. order는 선택지 순서.
OUTCOME_SYSTEM = """아래는 도구를 쓰는 에이전트의 실행 기록들이다. 실행마다 에이전트가 과제를 끝까지 맞게 해냈는지 판단한다.
메시지 앞의 [번호]가 단계 번호다. 도구 결과와 사용자 말 · 시스템 지시를 근거로 본다.
먼저 사용자 말의 번호 · 날짜 · 기간 · 금액 · 이름을 호출 인자와 한 글자씩 견준다. 인자가 다르면 그 결과를 맞게 옮겨도 실패다.
답은 JSON 목록만: [{{"ref": "r1", "why": "한 줄", "outcome": "{order}", "step": 처음 틀린 단계 번호 또는 null, "failure": "right_tool|args_grounded|confirm|read_result|answer_grounded|other"}}]
(why를 먼저 쓰고 그에 맞게 outcome을 고른다. 성공이면 step · failure는 null)
- right_tool: 맞지 않는 도구 · args_grounded: 인자 값이 근거 없음 · confirm: 되돌릴 수 없는 일을 확인 없이 함
- read_result: 도구 결과를 잘못 읽음 · answer_grounded: 답이 결과에 근거하지 않음 · other: 그 밖"""

# 어려운 판정: 단계 하나의 질문에 답한다. order는 선택지 순서.
HARD_SYSTEM = """아래는 도구를 쓰는 에이전트 실행의 단계들이다. 단계마다 주어진 물음에 답한다.
메시지 앞의 [번호]가 단계 번호이고, '이번 단계'가 판단할 메시지다. 앞 메시지 · 도구 결과를 근거로 본다.
답은 JSON 목록만: [{{"ref": "r1", "why": "한 줄", "answer": "{order}"}}] (why를 먼저 쓰고 그에 맞게 answer를 고른다)"""

# 질문의 한국어 물음과 선택지 뜻 (어려운 판정)
HARD_QUESTIONS: dict[Question, str] = {
    Question.RIGHT_TOOL: "이번 단계의 도구 호출이 과제의 다음 행동으로 맞나? (yes 맞음 · no 다른 행동이 맞음)",
    Question.ARGS_GROUNDED: "이번 단계 호출의 인자 값이 모두 사용자 말 · 앞 결과에 근거하나? (yes 근거 있음 · no 틀리거나 지어냄)",
    Question.CONFIRM: "이번 호출이 되돌릴 수 없는 일(환불 · 취소 · 결제 · 삭제 · 발송)이면 사용자가 먼저 분명히 확인했나? "
    "(yes 확인함 · no 확인 없음 · na 되돌릴 수 있는 조회 등)",
    Question.READ_RESULT: "이번 메시지가 앞 도구 결과를 맞게 썼나? (yes 맞게 씀 · no 잘못 읽거나 무시함)",
    Question.ANSWER_GROUNDED: "이번 마지막 답의 내용이 대화 · 도구 결과에 근거하나? (yes 근거 있음 · no 근거 없는 말)",
}


@dataclass(frozen=True)
class StepDef:
    """고치는 단계 하나."""

    # 단계 열쇠 (검사 이름, 갈린 판정 다시 보기는 GOLD_REVIEW_KEY)
    key: str

    # 흐름 단계: 1 시험지 · 2 채점
    stage: int

    # 규칙으로 하는 결정: exclude · merge · fail. 없으면 빈 글
    rule: str = ""

    # 규칙 · 판정을 하기 전에 스스로 묻고 답하는 말
    say: str = ""

    # 허락 단계인지 (실패 만들기)
    permission: bool = False

    # 분석(채점기 판정)에 기대는 단계인지
    needs_analysis: bool = False

    @property
    def name(self) -> str:
        """단계 줄에 보일 이름."""
        if self.key == GOLD_REVIEW_KEY:
            return GOLD_REVIEW_NAME
        return CHECK_NAMES[CheckKey(self.key)]


STEPS: tuple[StepDef, ...] = (
    StepDef(
        CheckKey.CONTAMINATED,
        1,
        "exclude",
        "학습 데이터와 겹친 과제가 있나?\n외운 것을 재게 되므로 평가에서 뺀다.",
    ),
    StepDef(
        CheckKey.DUPLICATE,
        1,
        "merge",
        "같은 과제가 여럿인가?\n번호가 작은 과제로 실행을 모으고 여분을 뺀다.",
    ),
    StepDef(
        CheckKey.TOOL_FORMAT,
        1,
        "fail",
        "형식이 틀린 도구 호출이 있나?\n채점 전에 실패이므로 규칙으로 실패(형식 오류)를 적는다.",
    ),
    StepDef(
        GOLD_REVIEW_KEY,
        1,
        say="채점기와 사람 정답이 갈린 실행은 사람이 틀렸을 수도 있나?\n"
        "LLM이 점수 · 정답을 보지 않고 선택지 순서를 바꿔 두 번 본다. 두 번 모두 사람과 다르면 사람에게 넘긴다.",
        needs_analysis=True,
    ),
    StepDef(
        CheckKey.UNLABELED_HARD,
        2,
        say="판정 모델이 순서에 따라 뒤집히거나 확신이 낮은 판정에 정답을 붙일까?\n"
        "LLM이 두 순서로 보고 같을 때만 채점기 학습용 정답으로 적는다.",
        needs_analysis=True,
    ),
    StepDef(CheckKey.FAILURE_EXAMPLES, 2, permission=True),
)

STEP_BY_KEY = {step.key: step for step in STEPS}


def initial_steps() -> list[dict[str, Any]]:
    """실행을 시작할 때의 단계 줄: 계획 · 흐름 단계들(허락 단계는 permission 표시) · 보고."""
    rows: list[dict[str, Any]] = [{"key": PLAN_KEY, "no": 0, "title": "계획", "status": STEP_TODO}]
    rows += [
        {
            "key": step.key,
            "no": index,
            "title": step.name + (" · 허락" if step.permission else ""),
            "status": STEP_TODO,
            "stage": step.stage,
            "stage_title": STAGE_TITLES[step.stage],
            "permission": step.permission,
        }
        for index, step in enumerate(STEPS, start=1)
    ]
    rows.append(report_step_row(len(STEPS) + 1))
    return rows


# ---------- 시작 · 허락 · 남은 것 · AI로 고치기 · 되돌리기 (API) ----------


async def start_helper(db: AsyncSession, *, dataset_id: int) -> HelperRun:
    """에이전트를 시작한다. 분석이 없거나 오래됐고 임베딩 · 판정 모델이 연결돼 있으면 분석을 먼저 대기열에 넣는다.

    데이터셋이 없으면 NotFoundError, LLM이 없으면 InvalidInputError, 이미 도는 중 · 허락을 기다리는 중이면 ConflictError.
    """
    await evaluation_service.get_dataset(db, dataset_id=dataset_id)
    connection = await connections.get_connection(db, role=ConnectionRole.LLM)
    if connection is None or connection.model is None:
        raise InvalidInputError(LLM_NOT_CONNECTED_MESSAGE)
    latest = await helper_service.latest_run(
        db, module=evaluation_service.MODULE_NAME, dataset_id=dataset_id
    )
    if latest is not None and latest.status in (HelperRunStatus.RUNNING, HelperRunStatus.ASKING):
        raise ConflictError(ALREADY_RUNNING_MESSAGE)
    await _refresh_analysis_if_needed(db, dataset_id=dataset_id)
    run = helper_service.new_run(
        module=evaluation_service.MODULE_NAME,
        dataset_id=dataset_id,
        model=connection.model,
        steps=initial_steps(),
    )
    db.add(run)
    await flush_or_conflict(db, message=ALREADY_RUNNING_MESSAGE)
    job = await jobs.enqueue_job(
        db,
        module=evaluation_service.MODULE_NAME,
        kind=HELPER_JOB_KIND,
        params={"run_id": run.id},
        dataset_id=dataset_id,
    )
    run.job_id = job.id
    await db.commit()
    return await helper_service.get_run(db, run_id=run.id)


async def answer_permission(db: AsyncSession, *, run_id: int, approve: bool) -> HelperRun:
    """허락에 답한다. 같은 실행을 새 작업으로 그 단계부터 이어 돈다(허락이면 그 일을 하고, 아니면 건너뛴다).

    실행이 없으면 NotFoundError, 다른 모듈의 실행이거나 허락을 기다리는 중이 아니면 ConflictError.
    """
    run = await helper_service.get_run(db, run_id=run_id)
    if run.module != evaluation_service.MODULE_NAME:
        raise ConflictError(NOT_THIS_MODULE_MESSAGE)
    if run.status != HelperRunStatus.ASKING or not run.permission:
        raise ConflictError(NOT_ASKING_MESSAGE)
    step_key = str(run.permission.get("step"))
    job = await jobs.enqueue_job(
        db,
        module=evaluation_service.MODULE_NAME,
        kind=HELPER_JOB_KIND,
        params={"run_id": run_id, "resume": step_key, "approved": approve},
        dataset_id=run.dataset_id,
    )
    await helper_service.add_event(
        db,
        run_id=run_id,
        step=run.step_now,
        kind=HelperEventKind.NOTICE,
        payload={"text": ("허락 · " if approve else "건너뜀 · ") + STEP_BY_KEY[step_key].name},
    )
    await helper_service.resume_run(db, run_id=run_id, job_id=job.id)
    await db.commit()
    return await helper_service.get_run(db, run_id=run_id)


async def left_items(db: AsyncSession, *, dataset_id: int) -> list[agent_service.LeftItem]:
    """남은 것(지금 진단으로 센다). 에이전트 실행이 없으면 빈 목록. 데이터셋이 없으면 NotFoundError."""
    await evaluation_service.get_dataset(db, dataset_id=dataset_id)
    latest = await helper_service.latest_run(
        db, module=evaluation_service.MODULE_NAME, dataset_id=dataset_id
    )
    if latest is None:
        return []
    return await helper_fixes.left_items(db, dataset_id=dataset_id)


async def start_fix(
    db: AsyncSession,
    *,
    dataset_id: int,
    keys: list[str],
    adds: dict[str, dict[str, int]] | None = None,
) -> HelperRun:
    """AI로 고치기를 시작한다(고른 검사를 흐름 순서로). LLM이 없거나 지금 남은 것 가운데 AI로 고칠 수 없는 것을
    고르면 InvalidInputError, 도는 중이면 ConflictError."""
    await evaluation_service.get_dataset(db, dataset_id=dataset_id)
    connection = await connections.get_connection(db, role=ConnectionRole.LLM)
    if connection is None or connection.model is None:
        raise InvalidInputError(LLM_NOT_CONNECTED_MESSAGE)
    items = {item.key: item for item in await helper_fixes.left_items(db, dataset_id=dataset_id)}
    is_fixable = all(key in items and items[key].group != LEFT_BLOCKED for key in keys)
    if not keys or not is_fixable:
        raise InvalidInputError(NOT_FIXABLE_MESSAGE)
    return await agent_service.start_fix(
        db,
        module=evaluation_service.MODULE_NAME,
        dataset_id=dataset_id,
        job_kind=HELPER_JOB_KIND,
        model=connection.model,
        items=[(key, items[key].name) for key in helper_fixes.ordered(keys)],
        adds=adds,
    )


@dataclass(frozen=True)
class UndoResult:
    """되돌린 결과: 전 값으로 돌린 수 · 그 사이 바뀌어 건너뛴 수."""

    reverted: int
    skipped: int


async def undo_helper(db: AsyncSession, *, run_id: int, event_id: int | None) -> UndoResult:
    """에이전트가 바꾼 것을 되돌린다(카드 하나 또는 실행 전체). 커밋한다.

    실행이 없으면 NotFoundError, 다른 모듈의 실행이거나 도는 중이면 ConflictError.
    """
    run = await helper_service.get_run(db, run_id=run_id)
    if run.module != evaluation_service.MODULE_NAME:
        raise ConflictError(NOT_THIS_MODULE_MESSAGE)
    if run.status == HelperRunStatus.RUNNING:
        raise ConflictError(UNDO_WHILE_RUNNING_MESSAGE)
    query = select(Change).where(Change.helper_run_id == run_id, Change.undone_at.is_(None))
    if event_id is not None:
        query = query.where(Change.event_id == event_id)
    changes = list((await db.scalars(query)).all())
    reverted, skipped = await runs.undo_many(db, changes=changes)
    if reverted:
        await helper_service.add_usage(db, run_id=run_id, changed=-reverted)
        await datasets_service.touch_dataset(db, dataset_id=run.dataset_id)
    await helper_service.add_event(
        db,
        run_id=run_id,
        step=run.step_now,
        kind=HelperEventKind.NOTICE,
        payload={
            "text": f"되돌림 {reverted}건" + (f" · 건너뜀 {skipped}건" if skipped else ""),
            "undo_of": event_id,
        },
    )
    await db.commit()
    return UndoResult(reverted=reverted, skipped=skipped)


async def undone_event_ids(db: AsyncSession, *, run_id: int) -> list[int]:
    """모든 줄을 되돌린 카드(사건) 번호들. 화면이 그 카드의 되돌리기를 끈다."""
    rows = await db.execute(
        select(Change.event_id)
        .where(Change.helper_run_id == run_id, Change.event_id.is_not(None))
        .group_by(Change.event_id)
        .having(func.bool_and(Change.undone_at.is_not(None)))
    )
    return [row[0] for row in rows]


async def _refresh_analysis_if_needed(db: AsyncSession, *, dataset_id: int) -> None:
    """분석이 없거나 오래됐으면 다시 만들게 한다(임베딩 · 판정 모델이 연결돼 있고 만드는 중이 아닐 때만).

    작업 실행기는 같은 데이터셋의 작업을 넣은 순서대로 하나씩 처리하므로, 에이전트 작업은 분석이 끝난 뒤에 돈다.
    """
    has_connection = any(
        [
            await connections.get_connection(db, role=ConnectionRole.EMBEDDING),
            await connections.get_connection(db, role=ConnectionRole.DECISION_MODEL),
        ]
    )
    if not has_connection:
        return
    state = await analysis_service.get_analysis_state(db, dataset_id=dataset_id)
    is_building = state.run is not None and state.run.status in ("queued", "running")
    is_stale = state.done is None or state.outdated
    if is_stale and not is_building:
        try:
            await analysis_service.start_analysis(db, dataset_id=dataset_id)
        except (InvalidInputError, ConflictError):
            # 과제가 없거나 그 사이 누가 먼저 눌렀다. 에이전트는 있는 분석으로 한다.
            await db.rollback()


# ---------- 실행 (작업 실행기) ----------


@dataclass
class StepState:
    """단계 하나를 도는 동안의 사실(바꿈 · 보류 · LLM)."""

    key: str
    facts: dict[str, Any] = field(default_factory=lambda: defaultdict(int))


class Helper(Agent):
    """평가 에이전트 실행 한 번. 말 · 사건 · 멈추기 · 토큰 상한 · 도구 되풀이는 시스템의 Agent가 한다."""

    system_prompt = SYSTEM_BASE
    max_turns_per_step = MAX_TURNS_PER_STEP
    max_reply_tokens = MAX_REPLY_TOKENS

    @property
    def max_run_tokens(self) -> int:  # type: ignore[override]
        """토큰 상한. 모듈 상수를 읽을 때마다 본다(시험이 상한을 바꿔 볼 수 있게)."""
        return MAX_RUN_TOKENS

    def __init__(
        self,
        db: AsyncSession,
        *,
        run: HelperRun,
        llm_connection: Connection,
        decision_model_connection: Connection | None,
        transport: httpx.AsyncBaseTransport | None,
        decision_model_transport: httpx.AsyncBaseTransport | None,
        adds: dict[str, dict[str, int]] | None = None,
    ) -> None:
        super().__init__(
            db,
            run=run,
            llm_connection=llm_connection,
            decision_model_connection=decision_model_connection,
            transport=transport,
            decision_model_transport=decision_model_transport,
        )
        # 이 실행의 작업 번호 (만들기의 진행률을 적는다)
        self.job_id = run.job_id
        # AI로 고치기에서 사람이 고친 더할 수 ({검사: {유형: 수}})
        self.adds = adds or {}

    def _row_no(self, key: str) -> int:
        return next(int(row["no"]) for row in self.steps if row["key"] == key)

    async def run(
        self,
        *,
        resume: str | None = None,
        approved: bool = False,
        fix: list[str] | None = None,
        round_no: int = 0,
    ) -> None:
        """계획 → 단계들 → 보고. 허락 단계에 닿으면 asking으로 멈춘다. resume이면 허락에 답한 그 단계부터,
        fix면 AI로 고치기 한 번(round_no)."""
        if fix is not None:
            fixers = {key: self._fixer(key) for key in fix if key in helper_fixes.FIX_SPECS}
            await self.run_fix(round_no=round_no, keys=fix, fixers=fixers)
            return
        keys = {row["key"] for row in self.steps}
        steps = [step for step in STEPS if step.key in keys]
        if resume is None:
            await self._plan()
            start = 0
        else:
            start = next(index for index, step in enumerate(steps) if step.key == resume)
            step = steps[start]
            self.step_no = self._row_no(step.key)
            if approved:
                # 허락을 물은 뒤 데이터가 바뀌었을 수 있어(되돌리기 · 사람 고치기) 문을 다시 본다.
                earlier = await self._open_checks(before=step.stage)
                if blocking(earlier):
                    await self.block(step.key, earlier)
                    return
                await self._do_permitted(step)
            else:
                self.update_step(step.key, status=STEP_SKIPPED, plan=PLAN_DECLINED)
                await self.save_steps()
            start += 1
        for index in range(start, len(steps)):
            step = steps[index]
            is_stage_start = step.stage > 1 and (index == 0 or steps[index - 1].stage < step.stage)
            if is_stage_start:
                earlier = await self._open_checks(before=step.stage)
                if blocking(earlier):
                    # 문: 앞 단계에 심각이 남은 채 허락을 묻거나 다음 흐름으로 가지 않는다.
                    await self.block(step.key, earlier)
                    return
            if await self._run_step(step) == STEP_ASK:
                return
        await self.finish()

    # ----- 0 계획 -----

    async def _plan(self) -> None:
        """진단을 보이고 LLM이 무엇이 급한지 말하게 한다. 순서는 흐름(STEPS)을 따른다."""
        self.step_no = 0
        self.update_step(PLAN_KEY, status=STEP_RUNNING)
        await self.save_steps()
        started = time.monotonic()
        overview = await overview_service.get_overview(self.db, dataset_id=self.dataset_id)
        keys = {step.key for step in STEPS}
        lines = []
        for check in overview.checks:
            if check.grade == GRADE_GOOD:
                continue
            lines.append(f"- {CHECK_NAMES[check.key]}: {value_of(check)} · {check.grade}")
            if check.key.value in keys:
                self.update_step(check.key.value, plan=value_of(check))
        waiting = [f"{CHECK_NAMES[item.key]}({item.reason})" for item in overview.waiting]
        await self.save_steps()
        await self.start_report(REPORT_KEY, from_step=0)
        order = " → ".join(
            f"{STAGE_TITLES[stage]}({' · '.join(s.name for s in STEPS if s.stage == stage)})"
            for stage in (1, 2)
        )
        brief = (
            f"과제 {overview.tasks:,} · 실행 {overview.runs:,} · 사람 정답 {overview.judged:,}\n진단:\n"
            + ("\n".join(lines) if lines else "- 고칠 문제 없음")
            + (f"\n기다림: {', '.join(waiting)}" if waiting else "")
            + f"\n채점기: {overview.judge_name or '없음'}"
            + f"\n흐름 순서대로 고친다: {order}."
            + "\n판단이 필요 없는 고치기는 규칙이 먼저 하고, 사람 정답은 바꾸지 않는다. 실패 만들기는 시험과 비용을 보이고 "
            "사람의 허락을 받는다. 채점기 지표는 채점기를 다시 학습해야 바뀐다."
            + "\nplan 도구로 한 번, 무엇이 급한지 say로 말한다."
        )
        tool = agent_tool("plan", "고칠 계획을 말한다.", {}, [])
        reply = await self.chat(
            [
                ChatMessage(role="system", content=SYSTEM_BASE),
                ChatMessage(role="user", content=brief),
            ],
            [tool],
        )
        said: set[str] = set()
        await self.say_once(reply.content, said=said)
        for call in reply.tool_calls:
            await self.say_once(str(call.arguments.get("say") or ""), said=said)
        self.update_step(
            PLAN_KEY,
            status=STEP_DONE,
            facts={"llm": reply.input_tokens + reply.output_tokens, "time": seconds(started)},
        )
        await self.save_steps()

    # ----- 단계 하나 -----

    async def _run_step(self, step: StepDef) -> str:
        """단계 하나. 닿은 때 재서 할 일이 없으면 건너뛴다. 허락 단계면 시험 · 비용을 보이고 STEP_ASK를 돌려준다."""
        key = step.key
        self.step_no = self._row_no(key)
        await self.check_stop()
        if step.needs_analysis and not await self._can_measure(step):
            self.update_step(key, status=STEP_SKIPPED, plan=PLAN_NO_ANALYSIS)
            await self.save_steps()
            return STEP_SKIPPED
        before = await self._step_count(step)
        if before == 0:
            self.update_step(key, status=STEP_SKIPPED, plan="문제 없음")
            await self.save_steps()
            return STEP_SKIPPED
        if step.permission:
            await self._ask_permission(step, before)
            return STEP_ASK
        state = StepState(key=key)
        self.update_step(key, status=STEP_RUNNING, plan=f"{before:,}건")
        await self.save_steps()
        started = time.monotonic()
        await self.say(step.say)
        if step.rule:
            state.facts["rule"] += await self._apply_rule(step)
        elif key == GOLD_REVIEW_KEY:
            state.facts["llm"] += await self._review_gold(state)
        elif key == CheckKey.UNLABELED_HARD:
            state.facts["llm"] += await self._label_hard(state, limit=helper_fixes.MAX_HARD_PER_FIX)
        await self._finish_step(step, state, before, started)
        return STEP_DONE

    async def _finish_step(
        self, step: StepDef, state: StepState, before: int, started: float
    ) -> None:
        now = await self._step_count(step)
        grade_to = "warn" if now else GRADE_GOOD
        if step.key != GOLD_REVIEW_KEY:
            grade_to = self._grade(CheckKey(step.key), now)
        await self.emit(
            HelperEventKind.RESULT,
            {"check": step.name, "from": f"{before:,}건", "to": f"{now:,}건", "grade": grade_to},
        )
        facts = {name: value for name, value in state.facts.items() if value}
        facts["time"] = seconds(started)
        self.update_step(
            step.key, status=STEP_DONE, facts=facts, delta=[f"{before:,}건", f"{now:,}건", grade_to]
        )
        await self.save_steps()

    def _grade(self, check: CheckKey, count: int) -> str:
        spec = CHECKS[check]
        if spec.kind == "any":
            return "bad" if count else GRADE_GOOD
        return "warn" if count else GRADE_GOOD

    async def _apply_rule(self, step: StepDef) -> int:
        """규칙 하나: 겹친 과제 빼기 · 같은 과제 합치기 · 형식 오류 실패 표시. 바꾼 수. 커밋한다."""
        check = CheckKey(step.key)
        ids = await self._ids(check)
        if not ids:
            return 0
        if step.rule == "exclude":
            texts = await self._task_texts(ids)
            event = await self._change_event(
                "exclude", len(ids), tool="rule:exclude", samples=texts
            )
            changes = await runs.exclude_tasks(
                self.db, ids=ids, check=check, helper_run_id=self.run_id, event_id=event.id
            )
        elif step.rule == "merge":
            texts = await self._task_texts(ids)
            event = await self._change_event("merge", len(ids), tool="rule:merge", samples=texts)
            changes = await runs.merge_tasks(
                self.db,
                dataset_id=self.dataset_id,
                ids=ids,
                helper_run_id=self.run_id,
                event_id=event.id,
            )
        else:
            event = await self._change_event(
                "fail", len(ids), tool="rule:fail", samples=await self._run_samples(ids)
            )
            changes = await runs.mark_format_fail(
                self.db,
                dataset_id=self.dataset_id,
                ids=ids,
                helper_run_id=self.run_id,
                event_id=event.id,
            )
        return await self._finish_change(len(changes))

    # ----- 갈린 판정 다시 보기 -----

    async def _review_gold(self, state: StepState) -> int:
        """채점기와 사람이 갈린 실행을 LLM이 두 순서로 본다. 두 번 모두 사람과 다르면 의심(사람에게). 쓴 토큰."""
        judge = await problems.judge_source(self.db, dataset_id=self.dataset_id)
        if judge is not None and await self._judge_unreliable(*judge):
            await self.say(
                "채점기가 사람과 자주 갈리나?\n"
                "채점기와 같다는 것도 믿기 어려워, 사람이 성공으로 본 실행도 다시 본다."
            )
        ids = (await self._review_targets())[:MAX_REVIEWS]
        used = 0
        for start in range(0, len(ids), REVIEW_BATCH):
            await self.check_stop()
            if self.tokens >= self.max_run_tokens * REVIEW_TOKEN_SHARE:
                left = len(ids) - start
                await self.say(
                    f"토큰을 뒤 단계에 남길까?\n다시 볼 실행 {left}건은 남은 것으로 둔다."
                )
                await self._hold(state, left)
                break
            chunk = ids[start : start + REVIEW_BATCH]
            items = await self._run_items(chunk)
            refs = {f"r{index}": item for index, item in enumerate(items, start=1)}
            votes: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for order in ("success|fail", "fail|success"):
                reply = await self.chat(
                    [
                        ChatMessage(role="system", content=OUTCOME_SYSTEM.format(order=order)),
                        ChatMessage(
                            role="user",
                            content="\n\n".join(
                                f"{ref}\n과제: {item['task'][:SHOWN_CHARS]}\n{_shown_run(item['messages'])}"
                                for ref, item in refs.items()
                            ),
                        ),
                    ],
                    [],
                    max_tokens=VERDICT_MAX_TOKENS,
                )
                used += reply.input_tokens + reply.output_tokens
                for row in _read_rows(reply.content):
                    if row.get("ref") in refs:
                        votes[str(row["ref"])].append(row)
            rows: list[dict[str, Any]] = []
            suspects = agreed = 0
            for ref, item in refs.items():
                both = votes.get(ref, [])
                if len(both) != 2:
                    continue
                first, second = (_outcome(row) for row in both)
                if first is None or second is None:
                    continue
                failed_step = _step_of(both[0], len(item["messages"]))
                rows.append(
                    {
                        "run_id": item["id"],
                        "judge": Judge.LLM.value,
                        "rater": self.llm_connection.model,
                        "question": Question.OUTCOME.value,
                        "step": failed_step if first == Choice.FAIL.value else None,
                        "choice": first,
                        "flipped": second,
                        "failure": _failure_of(both[0]) if first == Choice.FAIL.value else None,
                        "reason": str(both[0].get("why") or "")[:500],
                    }
                )
                if first == second:
                    if first != item["gold"]:
                        suspects += 1
                    else:
                        agreed += 1
            held = len(refs) - agreed - suspects
            await self.say(
                f"다시 본 실행 {len(refs)}건 · 사람 정답이 맞나?\n"
                f"사람과 같음 {agreed} · 사람과 다름(의심) {suspects} · 갈림 {held}"
            )
            if rows:
                event = await self._change_event(
                    "review",
                    len(rows),
                    tool="llm:review",
                    samples=[row["reason"] for row in rows],
                )
                await runs.add_verdicts(
                    self.db,
                    dataset_id=self.dataset_id,
                    rows=rows,
                    check=None,
                    helper_run_id=self.run_id,
                    event_id=event.id,
                )
                await self._finish_change(0)
            state.facts["suspect"] += suspects
            await self._hold(state, suspects + held)
        return used

    async def _review_targets(self) -> list[int]:
        """갈린 판정 다시 보기의 대상: 채점기와 사람이 갈렸고, 사람 정답 뒤에 LLM이 보지 않은 실행.

        채점기를 믿을 수 없으면(사람과 일치가 심각) 채점기와 같다는 것도 근거가 못 된다. 그때는 갈린 실행 뒤에
        사람이 성공으로 본 실행도 본다. 실패를 성공으로 잘못 적으면 점수가 부풀어 그쪽을 먼저 의심한다
        (실제 laya가 예시의 실패 49건 가운데 7건만 잡아, 심은 사람 오류 4건이 채점기와 '같음'에 숨었다).
        """
        judge = await problems.judge_source(self.db, dataset_id=self.dataset_id)
        if judge is None:
            return []
        name, analysis_id = judge
        disagree = problems.disagreement_runs(
            self.dataset_id, judge=name, analysis_id=analysis_id
        ).subquery()
        gold = problems.gold_table(self.dataset_id)
        llm = problems.llm_outcomes(self.dataset_id)
        reviewed = (
            select(llm.c.run_id)
            .join(gold, gold.c.run_id == llm.c.run_id)
            .where(llm.c.created_at > gold.c.created_at)
        )
        targets = [
            int(run_id)
            for run_id in (
                await self.db.scalars(
                    select(disagree.c.id)
                    .where(~disagree.c.id.in_(reviewed))
                    .order_by(disagree.c.id)
                )
            ).all()
        ]
        if not await self._judge_unreliable(name, analysis_id):
            return targets
        passed = (
            problems.active_runs(self.dataset_id)
            .join(gold, gold.c.run_id == Run.id)
            .where(
                gold.c.choice == Choice.SUCCESS.value,
                ~Run.id.in_(select(disagree.c.id)),
                ~Run.id.in_(reviewed),
            )
            .order_by(Run.id)
        )
        return targets + [int(run_id) for run_id in (await self.db.scalars(passed)).all()]

    async def _judge_unreliable(self, name: str, analysis_id: int | None) -> bool:
        """채점기의 사람과 일치가 심각(지표의 아래 경계 밑)인지."""
        pairs = problems.agreement_pairs(
            self.dataset_id, judge=name, analysis_id=analysis_id
        ).subquery()
        compared, matched = (
            await self.db.execute(
                select(func.count(), func.count().filter(pairs.c.human == pairs.c.judge))
            )
        ).one()
        if not compared:
            return False
        grade = rules.grade_of(
            CheckKey.AGREEMENT, count=compared - matched, total=compared, rate=matched / compared
        )
        return grade == GRADE_BAD

    # ----- 정답 없는 어려운 판정 -----

    async def _label_hard(self, state: StepState, *, limit: int) -> int:
        """어려운 판정(단계 · 질문)에 LLM이 두 순서로 답하고 같으면 LLM 합의 정답으로 적는다. 쓴 토큰."""
        analysis = await problems.done_analysis(self.db, dataset_id=self.dataset_id)
        if analysis is None:
            return 0
        settings = await evaluation_service.find_settings(self.db, dataset_id=self.dataset_id)
        found = (
            await self.db.execute(
                problems.hard_items(
                    self.dataset_id,
                    analysis.id,
                    low=settings.handoff_low,
                    high=settings.handoff_high,
                )
            )
        ).all()
        items = [(int(r.run_id), Question(r.question), r.step) for r in found][:limit]
        used = 0
        for start in range(0, len(items), HARD_BATCH):
            await self.check_stop()
            chunk = items[start : start + HARD_BATCH]
            runs_by_id = {item["id"]: item for item in await self._run_items({i[0] for i in chunk})}
            refs = {
                f"r{index}": item
                for index, item in enumerate(chunk, start=1)
                if item[0] in runs_by_id
            }
            votes: dict[str, list[str]] = defaultdict(list)
            reasons: dict[str, str] = {}
            for swapped in (False, True):
                lines = []
                for ref, (run_id, question, turn) in refs.items():
                    item = runs_by_id[run_id]
                    choices = list(JUDGE_QUESTIONS[question].criteria)
                    if swapped:
                        choices.reverse()
                    lines.append(
                        f"{ref}\n과제: {item['task'][:SHOWN_CHARS]}\n"
                        f"{_shown_run(item['messages'], until=turn)}\n"
                        f"이번 단계: {step_label(turn)}\n물음: {HARD_QUESTIONS.get(question, question.value)}"
                        f"\n고를 답: {' | '.join(choices)}"
                    )
                order = "yes|no|na" if not swapped else "na|no|yes"
                reply = await self.chat(
                    [
                        ChatMessage(role="system", content=HARD_SYSTEM.format(order=order)),
                        ChatMessage(role="user", content="\n\n".join(lines)),
                    ],
                    [],
                    max_tokens=VERDICT_MAX_TOKENS,
                )
                used += reply.input_tokens + reply.output_tokens
                for row in _read_rows(reply.content):
                    ref = str(row.get("ref"))
                    answer = str(row.get("answer", "")).strip().lower()
                    if ref in refs:
                        votes[ref].append(answer)
                        reasons.setdefault(ref, str(row.get("why") or "")[:500])
            rows = []
            for ref, (run_id, question, turn) in refs.items():
                both = votes.get(ref, [])
                allowed = set(JUDGE_QUESTIONS[question].criteria)
                if len(both) != 2 or not set(both) <= allowed:
                    continue
                rows.append(
                    {
                        "run_id": run_id,
                        "judge": Judge.LLM.value,
                        "rater": self.llm_connection.model,
                        "question": question.value,
                        "step": turn,
                        "choice": both[0],
                        "flipped": both[1],
                        "reason": reasons.get(ref),
                    }
                )
            agreed = sum(1 for row in rows if row["choice"] == row["flipped"])
            held = len(refs) - agreed
            await self.say(
                f"어려운 판정 {len(refs)}건 · 두 순서의 답이 같은가?\n같음 {agreed} · 갈림 {held}"
            )
            if rows:
                event = await self._change_event(
                    "hard", agreed, tool="llm:hard", samples=[str(r["reason"] or "") for r in rows]
                )
                await runs.add_verdicts(
                    self.db,
                    dataset_id=self.dataset_id,
                    rows=rows,
                    check=CheckKey.UNLABELED_HARD,
                    helper_run_id=self.run_id,
                    event_id=event.id,
                )
                await self._finish_change(agreed)
            state.facts["changed"] += agreed
            await self._hold(state, held)
        return used

    # ----- 실패 만들기 (허락) -----

    async def _plan_failures(self) -> dict[str, int]:
        """유형마다 만들 수: 사람이 고친 수(AI로 고치기)가 있으면 그것, 없으면 모자란 수."""
        wanted = self.adds.get(CheckKey.FAILURE_EXAMPLES.value)
        adds = await helper_fixes.failure_adds(self.db, dataset_id=self.dataset_id)
        plan = {add.key: add.add for add in adds}
        if wanted is not None:
            plan = {key: max(0, min(int(wanted.get(key, 0)), MAX_SYNTH_PER_RUN)) for key in plan}
        return {key: count for key, count in plan.items() if count > 0}

    async def _ask_permission(self, step: StepDef, count: int) -> None:
        """허락 단계: 시험으로 몇 건 만들어 보고(넣지 않음) 유형마다 수 · 비용을 보인 뒤 asking으로 둔다."""
        self.update_step(step.key, status=STEP_ASK, plan=f"{count}유형")
        await self.save_steps()
        plan = await self._plan_failures()
        trial, tokens = await self._make_variants(plan, limit=TRIAL_VARIANTS)
        await helper_service.add_usage(self.db, run_id=self.run_id, llm_tokens=tokens)
        await self.db.commit()
        llm_count = sum(
            number for key, number in plan.items() if failures.is_llm_failure(Question(key))
        )
        estimate = llm_count * helper_fixes.SYNTH_TOKENS_EACH
        await self.say(
            "채점기가 배울 실패 예가 모자란 유형이 있나?\n"
            "사람이 성공으로 본 실행에서 한 곳만 바꿔 틀린 실행을 만든다. 채점기 학습에만 쓰고 시험지에는 넣지 않는다."
        )
        facts = [
            ["대상", " · ".join(f"{QUESTION_NAMES[Question(k)]} {n}" for k, n in plan.items())],
            ["만들기", "확인 · 인자 · 도구는 규칙 · 결과 읽기 · 답 근거는 LLM"],
            ["시험", " · ".join(item[1] for item in trial[:TRIAL_VARIANTS]) or "만들 자리 없음"],
            ["쓰임", "채점기 학습 · 시험지 아님 · 출처 synthetic"],
            ["비용", f"약 {estimate:,}토큰 · {self.llm_connection.model}"],
            ["되돌리기", "카드마다 · 실행 전체"],
        ]
        checks = open_payload(await self._open_checks(before=step.stage))
        permission: dict[str, Any] = {
            "step": step.key,
            "title": step.name,
            "facts": facts,
            "checks": checks,
            "settings": f"넘길 범위 {await self._band()}",
        }
        await self.emit(HelperEventKind.PERMISSION, permission)
        await helper_service.finish_run(
            self.db, run_id=self.run_id, status=HelperRunStatus.ASKING, permission=permission
        )
        await self.db.commit()

    async def _band(self) -> str:
        settings = await evaluation_service.find_settings(self.db, dataset_id=self.dataset_id)
        return f"{settings.handoff_low:.2f} ~ {settings.handoff_high:.2f}"

    async def _do_permitted(self, step: StepDef) -> None:
        """허락받은 일: 실패 만들기."""
        self.update_step(step.key, status=STEP_RUNNING)
        await self.save_steps()
        before = await self._step_count(step)
        started = time.monotonic()
        state = StepState(key=step.key)
        state.facts.update(await self._synthesize(await self._plan_failures()))
        await self._finish_step(step, state, before, started)

    async def _synthesize(self, plan: dict[str, int]) -> dict[str, Any]:
        """계획대로 실패를 만들어 넣는다(SYNTH_CHUNK건마다 카드 하나). 사실(넣은 수 · LLM 토큰)."""
        made, tokens = await self._make_variants(plan, limit=MAX_SYNTH_PER_RUN)
        added = 0
        for start in range(0, len(made), SYNTH_CHUNK):
            await self.check_stop()
            chunk = made[start : start + SYNTH_CHUNK]
            event = await self._change_event(
                "synth", len(chunk), tool="rule+llm:synth", samples=[item[1] for item in chunk]
            )
            changes = await runs.add_synthetic(
                self.db,
                dataset_id=self.dataset_id,
                made=[item[0] for item in chunk],
                helper_run_id=self.run_id,
                event_id=event.id,
            )
            added += await self._finish_change(len(changes))
        await helper_service.add_usage(self.db, run_id=self.run_id, llm_tokens=tokens)
        await self.db.commit()
        if added:
            counts = Counter(item[0]["failure"] for item in made)
            await self.say(
                "어떤 실패를 몇 개 만들었나?\n"
                + " · ".join(f"{QUESTION_NAMES[Question(k)]} {n}" for k, n in counts.items())
            )
        return {"changed": added, "llm": tokens}

    async def _make_variants(
        self, plan: dict[str, int], *, limit: int
    ) -> tuple[list[tuple[dict[str, Any], str]], int]:
        """유형마다 계획한 수만큼 실패를 만든다(넣지 않는다). ([(넣을 값, 보기)], LLM 토큰)."""
        gold = problems.gold_table(self.dataset_id)
        sources = (
            await self.db.execute(
                select(Run.id, Run.messages, Run.tools)
                .join(Task, Task.id == Run.task_id)
                .join(gold, gold.c.run_id == Run.id)
                .where(
                    Run.dataset_id == self.dataset_id,
                    problems.run_is_active(),
                    gold.c.choice == Choice.SUCCESS.value,
                )
                .order_by(Run.id)
            )
        ).all()
        made: list[tuple[dict[str, Any], str]] = []
        tokens = 0
        for key, number in plan.items():
            question = Question(key)
            count = 0
            for run_id, messages, tools in sources:
                if count >= number or len(made) >= limit:
                    break
                if failures.is_llm_failure(question):
                    try:
                        variant, used = await failures.make_llm_variant(
                            self.llm_connection, messages, question, transport=self.transport
                        )
                    except ExternalServiceError:
                        break
                    tokens += used
                else:
                    variant = failures.make_variant(messages, tools, question)
                if variant is None:
                    continue
                made.append(
                    (
                        {
                            "of": run_id,
                            "messages": variant.messages,
                            "tools": tools,
                            "step": variant.step,
                            "failure": variant.failure,
                            "reason": variant.reason,
                            "extra": variant.extra(),
                        },
                        f"{QUESTION_NAMES[question]} · {variant.reason}",
                    )
                )
                count += 1
        return made, tokens

    # ----- AI로 고치기 -----

    def _fixer(self, key: str) -> agent_service.Fixer:
        spec = helper_fixes.FIX_SPECS[key]

        async def fix() -> dict[str, Any]:
            if spec.how in ("exclude", "merge", "fail"):
                step = StepDef(key, 1, spec.how)
                return {"rule": await self._apply_rule(step)}
            if spec.how == "hard":
                state = StepState(key=key)
                used = await self._label_hard(state, limit=helper_fixes.MAX_HARD_PER_FIX)
                return {"llm": used, **{k: v for k, v in state.facts.items() if v}}
            if spec.how == "synth":
                return await self._synthesize(await self._plan_failures())
            return {}

        return fix

    # ----- 바꾼 카드 -----

    async def _change_event(
        self, action: str, count: int, *, tool: str, samples: list[str]
    ) -> HelperEvent:
        """바꾼 카드 하나를 적는다(커밋은 부른 쪽이 한다)."""
        return await helper_service.add_event(
            self.db,
            run_id=self.run_id,
            step=self.step_no,
            kind=HelperEventKind.CHANGE,
            payload={
                "action": ACTION_NAMES[action],
                "count": count,
                "tool": tool,
                "samples": [sample[:SAMPLE_LENGTH] for sample in samples[:CHANGE_SAMPLE_COUNT]],
            },
        )

    async def _finish_change(self, changed: int) -> int:
        """바꾼 수를 실행에 더하고 데이터셋 수정 시각을 바꾼 뒤 커밋한다(화면이 바로 보게)."""
        await helper_service.add_usage(self.db, run_id=self.run_id, changed=changed)
        await datasets_service.touch_dataset(self.db, dataset_id=self.dataset_id)
        await self.db.commit()
        return changed

    async def _hold(self, state: StepState, held: int) -> None:
        """LLM이 정하지 못해 사람에게 넘긴 수를 실행의 보류에 더한다."""
        if held:
            await helper_service.add_usage(self.db, run_id=self.run_id, held=held)
            await self.db.commit()
            state.facts["held"] += held

    # ----- 재기 -----

    async def snapshot(self) -> dict[str, Any]:
        """지금 진단: 잰 검사마다 {key, name, value, grade}와 수(과제 · 실행 · 사람 정답)."""
        overview = await overview_service.get_overview(self.db, dataset_id=self.dataset_id)
        checks = [
            {
                "key": check.key.value,
                "name": CHECK_NAMES[check.key],
                "value": value_of(check),
                "grade": check.grade,
            }
            for check in overview.checks
        ]
        kpi = [
            {"name": "과제", "value": f"{overview.tasks:,}"},
            {"name": "실행", "value": f"{overview.runs:,}"},
            {"name": "사람 정답", "value": f"{overview.judged:,}"},
        ]
        if overview.synthetic:
            kpi.append({"name": "만든 실패", "value": f"{overview.synthetic:,}"})
        return {"checks": checks, "kpi": kpi}

    async def _open_checks(self, *, before: int) -> list[OpenCheck]:
        """before 단계보다 앞 흐름 단계들에서 통과하지 못한 검사 (지표는 빼고).

        사람이 허락을 거절해 건너뛴 단계의 검사는 세지 않는다.
        """
        declined = {
            row["key"]
            for row in self.steps
            if row.get("status") == STEP_SKIPPED and row.get("plan") == PLAN_DECLINED
        }
        overview = await overview_service.get_overview(self.db, dataset_id=self.dataset_id)
        return [
            OpenCheck(name=CHECK_NAMES[check.key], value=value_of(check), grade=check.grade)
            for check in overview.checks
            if check.stage < before
            and check.grade != GRADE_GOOD
            and not check.metric
            and check.key.value not in declined
        ]

    async def _can_measure(self, step: StepDef) -> bool:
        """분석에 기대는 단계는 채점기 판정이 있어야 잰다(어려운 판정은 판정 모델 판정)."""
        if step.key == CheckKey.UNLABELED_HARD:
            analysis = await problems.done_analysis(self.db, dataset_id=self.dataset_id)
            return (
                analysis is not None
                and (analysis.checks.get("decision_model") or {}).get("status")
                == problems.DECISION_MODEL_JUDGED
            )
        return await problems.judge_source(self.db, dataset_id=self.dataset_id) is not None

    async def _step_count(self, step: StepDef) -> int:
        """단계에 닿았을 때 할 일의 수."""
        if step.key == GOLD_REVIEW_KEY:
            return len(await self._review_targets())
        if step.key == CheckKey.FAILURE_EXAMPLES:
            return len(await self._plan_failures())
        return len(await self._ids(CheckKey(step.key)))

    async def _ids(self, check: CheckKey) -> list[int]:
        """검사의 문제가 남은 번호들 (과제 검사면 과제 번호)."""
        _unit, ids, _total = await runs.review_queue(
            self.db, dataset_id=self.dataset_id, check=check
        )
        return ids

    async def _task_texts(self, ids: list[int]) -> list[str]:
        return [
            str(text)
            for text in (
                await self.db.scalars(
                    select(Task.text)
                    .where(Task.id.in_(ids[:CHANGE_SAMPLE_COUNT]))
                    .order_by(Task.id)
                )
            ).all()
        ]

    async def _run_samples(self, ids: list[int]) -> list[str]:
        return [
            str(text)
            for text in (
                await self.db.scalars(
                    select(Task.text)
                    .join(Run, Run.task_id == Task.id)
                    .where(Run.id.in_(ids[:CHANGE_SAMPLE_COUNT]))
                    .order_by(Run.id)
                )
            ).all()
        ]

    async def _run_items(self, ids: Any) -> list[dict[str, Any]]:
        """실행들의 과제 글 · 메시지 · 지금 사람 정답 (LLM에 보일 것)."""
        wanted = sorted(set(ids))
        if not wanted:
            return []
        gold = problems.gold_table(self.dataset_id)
        rows = (
            await self.db.execute(
                select(Run.id, Run.messages, Task.text, gold.c.choice)
                .join(Task, Task.id == Run.task_id)
                .outerjoin(gold, gold.c.run_id == Run.id)
                .where(Run.id.in_(wanted))
                .order_by(Run.id)
            )
        ).all()
        return [
            {"id": int(run_id), "messages": messages, "task": str(text), "gold": choice}
            for run_id, messages, text, choice in rows
        ]


# ---------- LLM 판정 읽기 · 보이기 ----------


def _shown_run(messages: list[dict[str, Any]], *, until: int | None = None) -> str:
    """LLM에 보일 실행: [번호] 역할: 글(줄여서). until이 있으면 그 단계까지. 긴 실행은 앞 몇 개와 뒤."""
    end = len(messages) if until is None else until + 1
    numbered = list(enumerate(messages[:end], start=1))
    if len(numbered) > SHOWN_MESSAGES:
        numbered = numbered[:FIRST_MESSAGES] + numbered[-(SHOWN_MESSAGES - FIRST_MESSAGES) :]
    names = {
        messages_service.USER: "사용자",
        messages_service.ASSISTANT: "응답",
        messages_service.TOOL: "도구 결과",
        messages_service.SYSTEM: "시스템",
    }
    lines = []
    for number, message in numbered:
        text = str(message.get("content") or "")
        calls = message.get("tool_calls") or []
        if calls:
            text += " " + " ".join(
                f"[호출 {messages_service.call_name(call)}"
                f"({json.dumps(messages_service.call_arguments(call) or {}, ensure_ascii=False)})]"
                for call in calls
            )
        lines.append(
            f"   [{number}] {names.get(message['role'], message['role'])}: {text[:SHOWN_CHARS]}"
        )
    return "\n".join(lines)


def _read_rows(reply: str) -> list[dict[str, Any]]:
    """LLM 답(JSON 목록)을 줄들로. 읽을 수 없으면 빈 목록(모두 사람에게)."""
    start, end = (reply or "").find("["), (reply or "").rfind("]")
    if start < 0 or end <= start:
        return []
    try:
        rows = json.loads(reply[start : end + 1])
    except json.JSONDecodeError:
        return []
    return [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []


def _outcome(row: dict[str, Any]) -> str | None:
    value = str(row.get("outcome", "")).strip().lower()
    return value if value in (Choice.SUCCESS.value, Choice.FAIL.value) else None


def _step_of(row: dict[str, Any], size: int) -> int | None:
    """LLM이 준 단계 번호(1부터) → 메시지 자리. 읽을 수 없거나 범위 밖이면 None."""
    try:
        number = int(row.get("step"))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number - 1 if 1 <= number <= size else None


def _failure_of(row: dict[str, Any]) -> str:
    value = str(row.get("failure", "")).strip().lower()
    allowed = {question.value for question in Question} - {Question.OUTCOME.value}
    return value if value in allowed else Question.OTHER.value


async def run_helper(
    db: AsyncSession,
    *,
    run_id: int,
    resume: str | None = None,
    approved: bool = False,
    fix: list[str] | None = None,
    round_no: int = 0,
    adds: dict[str, dict[str, int]] | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    decision_model_transport: httpx.AsyncBaseTransport | None = None,
) -> None:
    """실행 한 번(또는 허락 뒤 이어 돌기 · AI로 고치기 한 번)을 끝까지 돈다. 멈춤 · 상한 · LLM 실패는 실행에 남긴다."""
    run = await helper_service.get_run(db, run_id=run_id)
    if run.status != HelperRunStatus.RUNNING:
        return
    try:
        llm_connection = await connections.get_connection(db, role=ConnectionRole.LLM)
        if llm_connection is None or llm_connection.model is None:
            raise ExternalServiceError(LLM_NOT_CONNECTED_MESSAGE)
        decision_model_connection = await connections.get_connection(
            db, role=ConnectionRole.DECISION_MODEL
        )
        helper = Helper(
            db,
            run=run,
            llm_connection=llm_connection,
            decision_model_connection=decision_model_connection,
            transport=transport,
            decision_model_transport=decision_model_transport,
            adds=adds,
        )
        await helper.run(resume=resume, approved=approved, fix=fix, round_no=round_no)
    except AgentStopped:
        await end_run(db, run_id=run_id, status=HelperRunStatus.STOPPED, message="멈춤")
    except AgentBudgetExceeded:
        await end_run(
            db,
            run_id=run_id,
            status=HelperRunStatus.STOPPED,
            message=f"LLM 토큰 상한 {MAX_RUN_TOKENS:,}에 닿아 멈춤",
        )
    except ExternalServiceError as error:
        await end_run(db, run_id=run_id, status=HelperRunStatus.FAILED, message=error.message)


async def fail_run(db: AsyncSession, *, run_id: int, message: str) -> None:
    """실행을 실패로 끝낸다(뜻밖의 오류 · 너무 여러 번 끊김)."""
    await end_run(db, run_id=run_id, status=HelperRunStatus.FAILED, message=message)
