"""실행 · 과제 보기, 목록, 검토 큐, 결정(사람 판정 · 과제 빼기 · 합치기 · 그대로 두기), 되돌리기, 휴지통.

사람 판정은 쌓기만 한다: 화면에서 정하면 평가자 '검토'의 판정을 더하고, 그것이 지금 정답이 된다(problems.gold_table과
같은 규칙을 파이썬으로도 쓴다: 화면 → 규칙 → 가져온 판정이 모두 같을 때). 되돌리면 그 판정에 undone_at을 적는다.
과제를 '평가에서 빼기'는 휴지통이고, 같은 과제 합치기는 실행을 대표 과제로 옮긴 뒤 여분 과제를 뺀다.
에이전트도 여기의 반영 함수(exclude_tasks · merge_tasks · mark_format_fail · add_llm_verdicts · add_synthetic)를 쓴다.
"""

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import delete, func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from tada.modules.evaluation import problems, rules
from tada.modules.evaluation import service as evaluation_service
from tada.modules.evaluation.models import (
    Action,
    Change,
    Choice,
    Contamination,
    Judge,
    NearDuplicate,
    Question,
    Reference,
    Run,
    Source,
    Task,
    Verdict,
)
from tada.modules.evaluation.problems import SCREEN_RATER
from tada.modules.evaluation.rules import CHECKS, CheckKey
from tada.modules.evaluation.schemas import (
    ChangeRead,
    ContaminationRead,
    GoldRead,
    MessageRead,
    PartnerRead,
    ProblemFilter,
    RunListItemRead,
    RunRead,
    RunSourceFilter,
    RunStatusFilter,
    StepProblemRead,
    SuggestRead,
    TaskBulkUpdate,
    TaskDecisionCreate,
    TaskRead,
    TaskRunRead,
    VerdictCreate,
    VerdictRead,
)
from tada.modules.evaluation.steps import steps_of
from tada.system import datasets as datasets_service
from tada.system import messages as messages_service
from tada.system.exceptions import ConflictError, InvalidInputError, NotFoundError

# 목록 한 쪽의 최대 크기 · 검토 큐의 최대 번호 수 · 결정 기록 한 쪽 크기
MAX_PAGE_SIZE = 200
REVIEW_MAX = 5_000
CHANGE_PAGE_SIZE = 30

RUN_NOT_FOUND_MESSAGE = "실행을 찾을 수 없습니다."
TASK_NOT_FOUND_MESSAGE = "과제를 찾을 수 없습니다."
CHANGE_NOT_FOUND_MESSAGE = "결정 기록을 찾을 수 없습니다."
UNDONE_MESSAGE = "이미 되돌린 결정입니다."
STALE_UNDO_MESSAGE = "그 뒤에 바뀌어 되돌릴 수 없습니다."
NO_PARTNER_MESSAGE = "합칠 같은 과제가 없습니다."
NOT_TASK_CHECK_MESSAGE = "과제 검사가 아닙니다."
STEP_OUT_OF_RANGE_MESSAGE = "틀린 단계가 실행의 메시지 범위를 벗어났습니다."
SYNTHETIC_DECISION_MESSAGE = "만든 실패에는 사람 판정을 적지 않습니다."

# 화면에 보이는 '과제 글' 앞부분 글자 수 (목록)
TASK_TEXT_PREVIEW = 120


@dataclass(frozen=True)
class RunFacts:
    """실행 하나의 판정을 정리한 것: 지금 정답 · 평가자마다 정답 · 채점기 제안 · LLM 합의 · 판정들."""

    gold: Verdict | None
    raters: list[Verdict]
    suggest: SuggestRead | None
    llm: SuggestRead | None
    verdicts: list[Verdict]


# ---------- 정답 · 제안 (파이썬) ----------


def gold_of(verdicts: list[Verdict]) -> Verdict | None:
    """지금 사람 정답 (problems.gold_table과 같은 규칙): 화면의 가장 최근 → 규칙 → 가져온 판정이 모두 같을 때."""
    outcomes = [
        v
        for v in verdicts
        if v.question == Question.OUTCOME.value
        and v.undone_at is None
        and v.judge in (Judge.HUMAN.value, Judge.RULE.value)
    ]
    screen = [v for v in outcomes if v.judge == Judge.HUMAN.value and v.rater == SCREEN_RATER]
    if screen:
        return max(screen, key=lambda v: v.id)
    rule = [v for v in outcomes if v.judge == Judge.RULE.value]
    if rule:
        return max(rule, key=lambda v: v.id)
    imported = [v for v in outcomes if v.judge == Judge.HUMAN.value and v.rater != SCREEN_RATER]
    if imported and len({v.choice for v in imported}) == 1:
        return max(imported, key=lambda v: v.id)
    return None


def rater_verdicts(verdicts: list[Verdict]) -> list[Verdict]:
    """평가자마다 가장 최근 사람 판정 (가져온 것과 화면의 것)."""
    latest: dict[str | None, Verdict] = {}
    for v in sorted(verdicts, key=lambda item: item.id):
        if v.undone_at is None and v.judge == Judge.HUMAN.value and v.question == Question.OUTCOME:
            latest[v.rater] = v
    return list(latest.values())


def suggest_of(
    verdicts: list[Verdict], *, judge: tuple[str, int | None] | None, messages: list[dict[str, Any]]
) -> SuggestRead | None:
    """채점기의 제안: 과제 성공 판정과 처음으로 '아니오'인 단계 (판정 모델이면 단계 판정까지, 가져온 점수면 과제 성공만)."""
    if judge is None:
        return None
    name, analysis_id = judge
    mine = [
        v
        for v in verdicts
        if v.undone_at is None
        and v.judge == name
        and (name != Judge.DECISION_MODEL.value or v.analysis_id == analysis_id)
    ]
    if not mine:
        return None
    outcome = max(
        (v for v in mine if v.question == Question.OUTCOME.value), key=lambda v: v.id, default=None
    )
    first_no = _first_no([v for v in mine if v.question != Question.OUTCOME.value], messages)
    return SuggestRead(
        outcome=outcome.choice if outcome else (Choice.FAIL.value if first_no else None),
        probability=outcome.probability if outcome else None,
        flipped=any(v.flipped is not None and v.flipped != v.choice for v in mine),
        step=first_no.step if first_no else None,
        failure=first_no.question if first_no else None,
        judge=name,
    )


def llm_of(verdicts: list[Verdict]) -> SuggestRead | None:
    """LLM이 두 순서로 본 가장 최근 과제 성공 판정 (합의면 flipped false)."""
    found = max(
        (
            v
            for v in verdicts
            if v.undone_at is None
            and v.judge == Judge.LLM.value
            and v.question == Question.OUTCOME.value
        ),
        key=lambda v: v.id,
        default=None,
    )
    if found is None:
        return None
    return SuggestRead(
        outcome=found.choice,
        probability=None,
        flipped=found.flipped is not None and found.flipped != found.choice,
        step=found.step,
        failure=found.failure,
        judge=Judge.LLM.value,
    )


def _first_no(step_verdicts: list[Verdict], messages: list[dict[str, Any]]) -> Verdict | None:
    """단계 판정 가운데 처음(메시지 순서)으로 '아니오'인 것. 질문 순서는 단계의 질문 순서."""
    order = {
        (step.turn, question.value): index
        for index, (step, question) in enumerate(
            (step, question) for step in steps_of(messages) for question in step.questions
        )
    }
    noes = [v for v in step_verdicts if v.choice == Choice.NO.value]
    if not noes:
        return None
    return min(noes, key=lambda v: order.get((v.step, v.question), len(order)))


# ---------- 읽기 ----------


async def get_run_model(db: AsyncSession, *, run_id: int) -> Run:
    """실행 한 줄. 없으면 NotFoundError."""
    run = await db.get(Run, run_id, populate_existing=True)
    if run is None:
        raise NotFoundError(RUN_NOT_FOUND_MESSAGE)
    return run


async def get_task_model(db: AsyncSession, *, task_id: int) -> Task:
    """과제 한 줄. 없으면 NotFoundError."""
    task = await db.get(Task, task_id, populate_existing=True)
    if task is None:
        raise NotFoundError(TASK_NOT_FOUND_MESSAGE)
    return task


async def facts_of(db: AsyncSession, *, run: Run) -> RunFacts:
    """실행 하나의 판정을 읽어 정리한다."""
    verdicts = list(
        (
            await db.scalars(select(Verdict).where(Verdict.run_id == run.id).order_by(Verdict.id))
        ).all()
    )
    judge = await problems.judge_source(db, dataset_id=run.dataset_id)
    return RunFacts(
        gold=gold_of(verdicts),
        raters=rater_verdicts(verdicts),
        suggest=suggest_of(verdicts, judge=judge, messages=run.messages),
        llm=llm_of(verdicts),
        verdicts=[v for v in verdicts if v.undone_at is None],
    )


async def get_run(db: AsyncSession, *, run_id: int) -> RunRead:
    """실행 한 건 (메시지 · 판정들 · 정답 · 제안 · 남은 문제). 없으면 NotFoundError."""
    run = await get_run_model(db, run_id=run_id)
    task = await get_task_model(db, task_id=run.task_id)
    facts = await facts_of(db, run=run)
    open_checks = await run_problems(db, dataset_id=run.dataset_id, ids=[run.id])
    return RunRead(
        id=run.id,
        dataset_id=run.dataset_id,
        task_id=task.id,
        task_text=task.text,
        task_key=task.task_key,
        run_key=run.run_key,
        messages=[_message_read(message) for message in run.messages],
        tools=run.tools,
        source=run.source,
        synthetic_of=run.synthetic_of,
        problems=open_checks.get(run.id, []),
        step_problems=_step_problems(run),
        verdicts=[VerdictRead.model_validate(v) for v in facts.verdicts],
        gold=_gold_read(facts.gold),
        raters=[read for v in facts.raters if (read := _gold_read(v)) is not None],
        suggest=facts.suggest,
        llm=facts.llm,
        trashed=run.trashed_at is not None or task.trashed_at is not None,
        extra=run.extra,
        created_at=run.created_at,
    )


async def run_problems(
    db: AsyncSession, *, dataset_id: int, ids: list[int]
) -> dict[int, list[CheckKey]]:
    """실행들마다 남은 문제(검사 이름, 검사 순서). 실행 단위 검사만 본다."""
    if not ids:
        return {}
    settings = await evaluation_service.find_settings(db, dataset_id=dataset_id)
    analysis = await problems.done_analysis(db, dataset_id=dataset_id)
    judge = await problems.judge_source(db, dataset_id=dataset_id)
    found: dict[int, list[CheckKey]] = {run_id: [] for run_id in ids}
    for key in CHECKS:
        if CHECKS[key].unit != "run" or key == CheckKey.FAILURE_SKEW:
            continue
        query = problems.run_ids_for(
            dataset_id,
            key,
            analysis_id=analysis.id if analysis else None,
            judge=judge,
            low=settings.handoff_low,
            high=settings.handoff_high,
        )
        if query is None:
            continue
        sub = query.subquery()
        column = sub.c[0]
        for run_id in await db.scalars(select(column).where(column.in_(ids))):
            found[int(run_id)].append(key)
    return found


async def list_runs(
    db: AsyncSession,
    *,
    dataset_id: int,
    status: RunStatusFilter,
    problem: ProblemFilter | None,
    source: RunSourceFilter,
    q: str | None,
    limit: int,
    offset: int,
) -> tuple[list[RunListItemRead], int]:
    """실행 목록 한 쪽과 거른 전체 수. 상태(평가에 쓰는 것 · 휴지통) · 문제 · 출처 · 검색어(과제 글)로 거른다."""
    await evaluation_service.get_dataset(db, dataset_id=dataset_id)
    query = select(Run.id).join(Task, Task.id == Run.task_id).where(Run.dataset_id == dataset_id)
    if status == "trash":
        query = query.where(or_(Run.trashed_at.is_not(None), Task.trashed_at.is_not(None)))
    else:
        query = query.where(Run.trashed_at.is_(None), Task.trashed_at.is_(None))
    if source != "all":
        query = query.where(Run.source == source)
    if q:
        query = query.where(Task.text.ilike(f"%{q}%"))
    if problem is not None:
        query = await _with_problem(db, query, dataset_id=dataset_id, problem=problem)
    total = await problems.count(db, query)
    ids = list((await db.scalars(query.order_by(Run.id).limit(limit).offset(offset))).all())
    return await _list_items(db, dataset_id=dataset_id, ids=ids), total


async def _with_problem(
    db: AsyncSession, query: Any, *, dataset_id: int, problem: ProblemFilter
) -> Any:
    """문제 거르기: 검사 이름이면 그 검사가 남은 실행, any면 문제가 있는 실행, none이면 없는 실행."""
    if problem in ("any", "none"):
        found = problems.problem_runs(dataset_id).subquery()
        condition = Run.id.in_(select(found.c[0]))
        return query.where(condition if problem == "any" else ~condition)
    check = CheckKey(problem)
    if CHECKS[check].unit == "task":
        analysis = await problems.done_analysis(db, dataset_id=dataset_id)
        tasks = problems.task_ids_for(
            dataset_id, check, analysis_id=analysis.id if analysis else None
        )
        if tasks is None:
            return query.where(problems.literal_true().is_(False))
        sub = tasks.subquery()
        return query.where(Run.task_id.in_(select(sub.c[0])))
    settings = await evaluation_service.find_settings(db, dataset_id=dataset_id)
    analysis = await problems.done_analysis(db, dataset_id=dataset_id)
    judge = await problems.judge_source(db, dataset_id=dataset_id)
    found_runs = problems.run_ids_for(
        dataset_id,
        check,
        analysis_id=analysis.id if analysis else None,
        judge=judge,
        low=settings.handoff_low,
        high=settings.handoff_high,
    )
    if found_runs is None:
        return query.where(problems.literal_true().is_(False))
    sub = found_runs.subquery()
    return query.where(Run.id.in_(select(sub.c[0])))


async def _list_items(
    db: AsyncSession, *, dataset_id: int, ids: list[int]
) -> list[RunListItemRead]:
    if not ids:
        return []
    rows = {run.id: run for run in (await db.scalars(select(Run).where(Run.id.in_(ids)))).all()}
    tasks = {
        task.id: task
        for task in (
            await db.scalars(select(Task).where(Task.id.in_({r.task_id for r in rows.values()})))
        ).all()
    }
    verdicts: dict[int, list[Verdict]] = {run_id: [] for run_id in ids}
    for v in (await db.scalars(select(Verdict).where(Verdict.run_id.in_(ids)))).all():
        verdicts[v.run_id].append(v)
    judge = await problems.judge_source(db, dataset_id=dataset_id)
    open_checks = await run_problems(db, dataset_id=dataset_id, ids=ids)
    items = []
    for run_id in ids:
        run = rows[run_id]
        task = tasks[run.task_id]
        gold = gold_of(verdicts[run_id])
        suggest = suggest_of(verdicts[run_id], judge=judge, messages=run.messages)
        items.append(
            RunListItemRead(
                id=run.id,
                task_id=task.id,
                task_text=task.text[:TASK_TEXT_PREVIEW],
                steps=len(steps_of(run.messages)),
                answer_length=run.answer_length,
                source=run.source,
                gold=gold.choice if gold else None,
                gold_step=gold.step if gold else None,
                judge=suggest.outcome if suggest else None,
                judge_probability=suggest.probability if suggest else None,
                problems=open_checks.get(run_id, []),
                trashed=run.trashed_at is not None or task.trashed_at is not None,
            )
        )
    return items


async def get_task(db: AsyncSession, *, task_id: int) -> TaskRead:
    """과제 한 건: 글 · 실행들 · 겹친 학습 글 · 같은 과제 짝 · 남은 문제. 없으면 NotFoundError."""
    task = await get_task_model(db, task_id=task_id)
    dataset_id = task.dataset_id
    analysis = await problems.done_analysis(db, dataset_id=dataset_id)
    analysis_id = analysis.id if analysis else None
    run_rows = list(
        (await db.scalars(select(Run).where(Run.task_id == task.id).order_by(Run.id))).all()
    )
    verdicts: dict[int, list[Verdict]] = {run.id: [] for run in run_rows}
    if run_rows:
        for v in (
            await db.scalars(select(Verdict).where(Verdict.run_id.in_(list(verdicts))))
        ).all():
            verdicts[v.run_id].append(v)
    judge = await problems.judge_source(db, dataset_id=dataset_id)
    runs = []
    for run in run_rows:
        gold = gold_of(verdicts[run.id])
        suggest = suggest_of(verdicts[run.id], judge=judge, messages=run.messages)
        runs.append(
            TaskRunRead(
                id=run.id,
                source=run.source,
                gold=gold.choice if gold else None,
                judge=suggest.outcome if suggest else None,
            )
        )
    contamination = None
    if analysis_id is not None:
        found = (
            await db.execute(
                select(Contamination, Reference.text)
                .join(Reference, Reference.id == Contamination.reference_id)
                .where(Contamination.analysis_id == analysis_id, Contamination.task_id == task.id)
            )
        ).first()
        if found is not None:
            row, text = found
            contamination = ContaminationRead(
                reference_id=row.reference_id,
                text=text,
                method=row.method,
                coverage=row.coverage,
                similarity=row.similarity,
            )
    partners = await _partners(db, task=task, analysis_id=analysis_id)
    open_checks = []
    for key in (CheckKey.CONTAMINATED, CheckKey.DUPLICATE, CheckKey.TOO_EASY):
        query = problems.task_ids_for(dataset_id, key, analysis_id=analysis_id)
        if query is None:
            continue
        sub = query.subquery()
        if await db.scalar(select(sub.c[0]).where(sub.c[0] == task.id)) is not None:
            open_checks.append(key)
    return TaskRead(
        id=task.id,
        dataset_id=dataset_id,
        text=task.text,
        task_key=task.task_key,
        source=task.source,
        trashed=task.trashed_at is not None,
        kept=[CheckKey(key) for key in task.kept if key in CheckKey._value2member_map_],
        problems=open_checks,
        runs=runs,
        contamination=contamination,
        partners=partners,
    )


async def _partners(db: AsyncSession, *, task: Task, analysis_id: int | None) -> list[PartnerRead]:
    """글이 같거나 뜻이 거의 같은 다른 과제들 (번호 순)."""
    found: dict[int, float | None] = {}
    for other_id in await db.scalars(
        select(Task.id).where(
            Task.dataset_id == task.dataset_id,
            Task.text_hash == task.text_hash,
            Task.id != task.id,
            Task.source == Source.ORIGINAL.value,
        )
    ):
        found[int(other_id)] = None
    if analysis_id is not None:
        for task_a, task_b, similarity in await db.execute(
            select(NearDuplicate.task_a, NearDuplicate.task_b, NearDuplicate.similarity).where(
                NearDuplicate.analysis_id == analysis_id,
                or_(NearDuplicate.task_a == task.id, NearDuplicate.task_b == task.id),
            )
        ):
            other = task_b if task_a == task.id else task_a
            found.setdefault(int(other), float(similarity))
    if not found:
        return []
    others = (await db.scalars(select(Task).where(Task.id.in_(list(found))))).all()
    return [
        PartnerRead(
            task_id=other.id,
            text=other.text,
            similarity=found[other.id],
            trashed=other.trashed_at is not None,
        )
        for other in sorted(others, key=lambda item: item.id)
    ]


async def review_queue(
    db: AsyncSession, *, dataset_id: int, check: CheckKey
) -> tuple[str, list[int], int]:
    """검토 큐: (단위, 번호들(번호 순, 최대 REVIEW_MAX), 전체 수). 잴 수 없으면 빈 큐."""
    await evaluation_service.get_dataset(db, dataset_id=dataset_id)
    analysis = await problems.done_analysis(db, dataset_id=dataset_id)
    analysis_id = analysis.id if analysis else None
    if CHECKS[check].unit == "task":
        query = problems.task_ids_for(dataset_id, check, analysis_id=analysis_id)
        unit = "task"
    else:
        settings = await evaluation_service.find_settings(db, dataset_id=dataset_id)
        query = problems.run_ids_for(
            dataset_id,
            check,
            analysis_id=analysis_id,
            judge=await problems.judge_source(db, dataset_id=dataset_id),
            low=settings.handoff_low,
            high=settings.handoff_high,
        )
        unit = "run"
    if query is None:
        return unit, [], 0
    sub = query.subquery()
    column = sub.c[0]
    total = int(await db.scalar(select(func.count()).select_from(sub)) or 0)
    ids = [
        int(i) for i in (await db.scalars(select(column).order_by(column).limit(REVIEW_MAX))).all()
    ]
    return unit, ids, total


# ---------- 결정 ----------


async def decide_run(
    db: AsyncSession, *, run_id: int, data: VerdictCreate
) -> tuple[RunRead, Change]:
    """사람 판정 하나를 적는다(평가자 '검토', 지금 정답이 된다). 결정 기록을 남기고 커밋한다.

    실행이 없으면 NotFoundError, 만든 실패이거나 단계가 범위 밖이면 InvalidInputError.
    """
    run = await get_run_model(db, run_id=run_id)
    if run.source == Source.SYNTHETIC.value:
        raise InvalidInputError(SYNTHETIC_DECISION_MESSAGE)
    if data.step is not None and data.step >= len(run.messages):
        raise InvalidInputError(STEP_OUT_OF_RANGE_MESSAGE)
    is_fail = data.outcome == Choice.FAIL.value
    verdict = Verdict(
        dataset_id=run.dataset_id,
        run_id=run.id,
        judge=Judge.HUMAN.value,
        rater=SCREEN_RATER,
        question=Question.OUTCOME.value,
        step=data.step if is_fail else None,
        choice=data.outcome,
        failure=data.failure.value if is_fail and data.failure else None,
        reason=data.reason,
    )
    db.add(verdict)
    await db.flush()
    change = Change(
        dataset_id=run.dataset_id,
        run_id=run.id,
        check_key=data.check.value if data.check else None,
        action=Action.VERDICT.value,
        before={},
        after={"verdicts": [verdict.id]},
    )
    db.add(change)
    await datasets_service.touch_dataset(db, dataset_id=run.dataset_id)
    await db.commit()
    return await get_run(db, run_id=run.id), change


async def decide_task(
    db: AsyncSession, *, task_id: int, data: TaskDecisionCreate
) -> tuple[TaskRead, Change]:
    """과제 결정 하나(평가에서 빼기 · 같은 과제 합치기 · 그대로 두기). 결정 기록을 남기고 커밋한다.

    과제가 없으면 NotFoundError, 과제 검사가 아니면 InvalidInputError, 합칠 짝이 없으면 ConflictError.
    """
    task = await get_task_model(db, task_id=task_id)
    if CHECKS[data.check].unit != "task":
        raise InvalidInputError(NOT_TASK_CHECK_MESSAGE)
    if data.action == "exclude":
        [change] = await exclude_tasks(db, ids=[task.id], check=data.check)
    elif data.action == "merge":
        changes = await merge_tasks(db, dataset_id=task.dataset_id, ids=[task.id])
        if not changes:
            raise ConflictError(NO_PARTNER_MESSAGE)
        [change] = changes
    else:
        [change] = await keep_tasks(db, ids=[task.id], check=data.check)
    await datasets_service.touch_dataset(db, dataset_id=task.dataset_id)
    await db.commit()
    return await get_task(db, task_id=task.id), change


# ---------- 반영 (사람의 결정 · 에이전트가 같이 쓴다. 커밋은 부른 쪽이 한다) ----------


async def exclude_tasks(
    db: AsyncSession,
    *,
    ids: list[int],
    check: CheckKey | None,
    helper_run_id: int | None = None,
    event_id: int | None = None,
) -> list[Change]:
    """과제들을 평가에서 뺀다(휴지통). 이미 뺀 과제는 건너뛴다. 결정 기록들."""
    now = datetime.now(UTC)
    changes = []
    for task in (await db.scalars(select(Task).where(Task.id.in_(ids)).order_by(Task.id))).all():
        if task.trashed_at is not None:
            continue
        task.trashed_at = now
        changes.append(
            _change(
                task.dataset_id,
                Action.EXCLUDE,
                check,
                task_id=task.id,
                before={"trashed": False},
                after={"trashed": True},
                helper_run_id=helper_run_id,
                event_id=event_id,
            )
        )
    db.add_all(changes)
    await db.flush()
    return changes


async def keep_tasks(
    db: AsyncSession,
    *,
    ids: list[int],
    check: CheckKey,
    helper_run_id: int | None = None,
    event_id: int | None = None,
) -> list[Change]:
    """과제들을 그 검사에서 '그대로 두기'로 둔다. 결정 기록들."""
    changes = []
    for task in (await db.scalars(select(Task).where(Task.id.in_(ids)).order_by(Task.id))).all():
        if check.value in task.kept:
            continue
        task.kept = [*task.kept, check.value]
        changes.append(
            _change(
                task.dataset_id,
                Action.KEEP,
                check,
                task_id=task.id,
                before={},
                after={"kept": check.value},
                helper_run_id=helper_run_id,
                event_id=event_id,
            )
        )
    db.add_all(changes)
    await db.flush()
    return changes


async def merge_tasks(
    db: AsyncSession,
    *,
    dataset_id: int,
    ids: list[int],
    helper_run_id: int | None = None,
    event_id: int | None = None,
) -> list[Change]:
    """같은 과제의 여분들을 대표 과제(더 작은 번호)로 합친다: 실행을 옮기고 여분을 뺀다. 대표가 없으면 건너뛴다."""
    analysis = await problems.done_analysis(db, dataset_id=dataset_id)
    analysis_id = analysis.id if analysis else None
    now = datetime.now(UTC)
    changes = []
    for task_id in sorted(ids):
        task = await db.get(Task, task_id)
        if task is None or task.trashed_at is not None:
            continue
        target = await db.scalar(problems.representative_of(dataset_id, task_id, analysis_id))
        if target is None:
            continue
        moved = list((await db.scalars(select(Run.id).where(Run.task_id == task_id))).all())
        if moved:
            await db.execute(
                update(Run)
                .where(Run.id.in_(moved))
                .values(task_id=int(target))
                .execution_options(synchronize_session=False)
            )
        task.trashed_at = now
        changes.append(
            _change(
                dataset_id,
                Action.MERGE,
                CheckKey.DUPLICATE,
                task_id=task_id,
                before={"trashed": False, "runs": moved, "task_id": task_id},
                after={"trashed": True, "runs": moved, "task_id": int(target)},
                helper_run_id=helper_run_id,
                event_id=event_id,
            )
        )
    db.add_all(changes)
    await db.flush()
    return changes


async def mark_format_fail(
    db: AsyncSession,
    *,
    dataset_id: int,
    ids: list[int],
    helper_run_id: int | None = None,
    event_id: int | None = None,
) -> list[Change]:
    """도구 호출 형식이 틀린 실행들에 규칙으로 실패(형식 오류, 첫 문제 단계)를 적는다. 결정 기록들."""
    changes = []
    for run in (await db.scalars(select(Run).where(Run.id.in_(ids)).order_by(Run.id))).all():
        marks = run.marks.get(CheckKey.TOOL_FORMAT.value) or []
        turns = [mark.get("turn") for mark in marks if mark.get("turn") is not None]
        verdict = Verdict(
            dataset_id=dataset_id,
            run_id=run.id,
            judge=Judge.RULE.value,
            question=Question.OUTCOME.value,
            step=min(turns) if turns else None,
            choice=Choice.FAIL.value,
            failure=Question.FORMAT.value,
            reason="도구 호출 형식이 틀림",
            helper_run_id=helper_run_id,
            event_id=event_id,
        )
        db.add(verdict)
        await db.flush()
        changes.append(
            _change(
                dataset_id,
                Action.FAIL,
                CheckKey.TOOL_FORMAT,
                run_id=run.id,
                before={},
                after={"verdicts": [verdict.id]},
                helper_run_id=helper_run_id,
                event_id=event_id,
            )
        )
    db.add_all(changes)
    await db.flush()
    return changes


async def add_verdicts(
    db: AsyncSession,
    *,
    dataset_id: int,
    rows: list[dict[str, Any]],
    check: CheckKey | None,
    helper_run_id: int | None = None,
    event_id: int | None = None,
) -> list[Change]:
    """판정들(LLM 합의 · 만든 실패의 정답)을 적고 실행마다 결정 기록을 남긴다. rows는 Verdict 칸들."""
    by_run: dict[int, list[int]] = {}
    for values in rows:
        verdict = Verdict(
            dataset_id=dataset_id, helper_run_id=helper_run_id, event_id=event_id, **values
        )
        db.add(verdict)
        await db.flush()
        by_run.setdefault(verdict.run_id, []).append(verdict.id)
    changes = [
        _change(
            dataset_id,
            Action.VERDICT,
            check,
            run_id=run_id,
            before={},
            after={"verdicts": verdict_ids},
            helper_run_id=helper_run_id,
            event_id=event_id,
        )
        for run_id, verdict_ids in by_run.items()
    ]
    db.add_all(changes)
    await db.flush()
    return changes


async def add_synthetic(
    db: AsyncSession,
    *,
    dataset_id: int,
    made: list[dict[str, Any]],
    helper_run_id: int | None = None,
    event_id: int | None = None,
) -> list[Change]:
    """만든 실패들을 넣는다(출처 synthetic, 원래 실행의 과제에) · 규칙 정답(실패 · 단계 · 유형)을 적는다.

    made는 {"of": 원래 실행 번호, "messages", "tools", "step", "failure", "reason", "extra"(짝)}. 결정 기록들.
    """
    changes = []
    for item in made:
        original = await db.get(Run, int(item["of"]))
        if original is None:
            continue
        run = Run(
            dataset_id=dataset_id,
            task_id=original.task_id,
            messages=item["messages"],
            tools=item.get("tools"),
            marks=rules.measure(item["messages"], item.get("tools")),
            answer_length=rules.answer_length(item["messages"]),
            source=Source.SYNTHETIC.value,
            synthetic_of=original.id,
            extra=item.get("extra") or {},
        )
        db.add(run)
        await db.flush()
        verdict = Verdict(
            dataset_id=dataset_id,
            run_id=run.id,
            judge=Judge.RULE.value,
            question=Question.OUTCOME.value,
            step=item["step"],
            choice=Choice.FAIL.value,
            failure=item["failure"],
            reason=item.get("reason"),
            helper_run_id=helper_run_id,
            event_id=event_id,
        )
        db.add(verdict)
        changes.append(
            _change(
                dataset_id,
                Action.SYNTH,
                CheckKey.FAILURE_EXAMPLES,
                run_id=run.id,
                before={},
                after={"runs": [run.id]},
                helper_run_id=helper_run_id,
                event_id=event_id,
            )
        )
    db.add_all(changes)
    await db.flush()
    return changes


def _change(
    dataset_id: int,
    action: Action,
    check: CheckKey | None,
    *,
    before: dict[str, Any],
    after: dict[str, Any],
    task_id: int | None = None,
    run_id: int | None = None,
    helper_run_id: int | None = None,
    event_id: int | None = None,
) -> Change:
    return Change(
        dataset_id=dataset_id,
        task_id=task_id,
        run_id=run_id,
        check_key=check.value if check else None,
        action=action.value,
        before=before,
        after=after,
        helper_run_id=helper_run_id,
        event_id=event_id,
    )


# ---------- 되돌리기 · 기록 ----------


async def list_changes(
    db: AsyncSession, *, dataset_id: int, limit: int = CHANGE_PAGE_SIZE
) -> list[Change]:
    """되돌리지 않은 결정 기록, 최근 것부터."""
    await evaluation_service.get_dataset(db, dataset_id=dataset_id)
    return list(
        (
            await db.scalars(
                select(Change)
                .where(Change.dataset_id == dataset_id, Change.undone_at.is_(None))
                .order_by(Change.id.desc())
                .limit(limit)
            )
        ).all()
    )


async def undo_change(db: AsyncSession, *, change_id: int) -> Change:
    """결정 하나를 되돌린다. 없으면 NotFoundError, 이미 되돌렸거나 그 뒤에 바뀌었으면 ConflictError."""
    change = await db.get(Change, change_id, populate_existing=True)
    if change is None:
        raise NotFoundError(CHANGE_NOT_FOUND_MESSAGE)
    if change.undone_at is not None:
        raise ConflictError(UNDONE_MESSAGE)
    await _revert(db, change)
    await datasets_service.touch_dataset(db, dataset_id=change.dataset_id)
    await db.commit()
    return change


async def undo_many(db: AsyncSession, *, changes: list[Change]) -> tuple[int, int]:
    """결정들을 되돌린다(최근 것부터). 그 사이 바뀐 것은 건너뛴다. (되돌린 수, 건너뛴 수). 커밋은 부른 쪽이 한다."""
    reverted = skipped = 0
    for change in sorted(changes, key=lambda item: item.id, reverse=True):
        try:
            await _revert(db, change)
        except ConflictError:
            skipped += 1
            continue
        reverted += 1
    return reverted, skipped


async def _revert(db: AsyncSession, change: Change) -> None:
    """결정 하나를 '전'으로 돌리고 되돌린 시각을 적는다. 그 사이 바뀌었으면 ConflictError."""
    action = Action(change.action)
    now = datetime.now(UTC)
    if action in (Action.EXCLUDE, Action.MERGE, Action.KEEP):
        task = await db.get(Task, change.task_id) if change.task_id else None
        if task is None:
            raise ConflictError(STALE_UNDO_MESSAGE)
        if action == Action.KEEP:
            task.kept = [key for key in task.kept if key != change.check_key]
        else:
            if task.trashed_at is None:
                raise ConflictError(STALE_UNDO_MESSAGE)
            task.trashed_at = None
            if action == Action.MERGE:
                await db.execute(
                    update(Run)
                    .where(Run.id.in_(change.before.get("runs") or []))
                    .values(task_id=task.id)
                    .execution_options(synchronize_session=False)
                )
    elif action in (Action.VERDICT, Action.FAIL):
        ids = change.after.get("verdicts") or []
        await db.execute(
            update(Verdict)
            .where(Verdict.id.in_(ids), Verdict.undone_at.is_(None))
            .values(undone_at=now)
            .execution_options(synchronize_session=False)
        )
    elif action == Action.SYNTH:
        await db.execute(
            delete(Run)
            .where(Run.id.in_(change.after.get("runs") or []), Run.source == Source.SYNTHETIC.value)
            .execution_options(synchronize_session=False)
        )
    change.undone_at = now


# ---------- 휴지통 ----------


async def bulk_update_tasks(db: AsyncSession, *, dataset_id: int, data: TaskBulkUpdate) -> int:
    """여러 과제를 평가에서 빼거나 되살린다. 실제로 바뀐 수. 커밋한다."""
    await evaluation_service.get_dataset(db, dataset_id=dataset_id)
    is_exclude = data.action == "exclude"
    state = Task.trashed_at.is_(None) if is_exclude else Task.trashed_at.is_not(None)
    result = await db.execute(
        update(Task)
        .where(Task.dataset_id == dataset_id, Task.id.in_(data.ids), state)
        .values(trashed_at=datetime.now(UTC) if is_exclude else None)
        .execution_options(synchronize_session=False)
    )
    changed = int(result.rowcount or 0)  # type: ignore[attr-defined]
    if changed:
        await datasets_service.touch_dataset(db, dataset_id=dataset_id)
    await db.commit()
    return changed


async def empty_trash(db: AsyncSession, *, dataset_id: int) -> int:
    """휴지통 비우기: 평가에서 뺀 과제(와 그 실행 · 판정)를 영구히 지운다. 지운 과제 수. 커밋한다."""
    await evaluation_service.get_dataset(db, dataset_id=dataset_id)
    result = await db.execute(
        delete(Task)
        .where(Task.dataset_id == dataset_id, Task.trashed_at.is_not(None))
        .execution_options(synchronize_session=False)
    )
    deleted = int(result.rowcount or 0)  # type: ignore[attr-defined]
    if deleted:
        await datasets_service.touch_dataset(db, dataset_id=dataset_id)
    await db.commit()
    return deleted


# ---------- 응답 모양 ----------


def change_read(change: Change) -> ChangeRead:
    return ChangeRead.model_validate(change)


def _message_read(message: dict[str, Any]) -> MessageRead:
    return MessageRead(
        role=str(message.get("role")),
        content=str(message.get("content") or ""),
        tool_calls=message.get("tool_calls"),
        tool_call_id=message.get("tool_call_id"),
    )


def _gold_read(verdict: Verdict | None) -> GoldRead | None:
    if verdict is None:
        return None
    return GoldRead(
        outcome=verdict.choice,
        step=verdict.step,
        failure=verdict.failure,
        rater=verdict.rater,
        reason=verdict.reason,
        at=verdict.created_at,
    )


def _step_problems(run: Run) -> list[StepProblemRead]:
    """규칙 문제의 자리와 낱말 (도구 호출 형식)."""
    found = []
    for mark in run.marks.get(CheckKey.TOOL_FORMAT.value) or []:
        turn = mark.get("turn")
        text = "대화 구조"
        if turn is not None and turn < len(run.messages):
            message = run.messages[turn]
            texts = [
                problem
                for call in message.get("tool_calls") or []
                if (problem := messages_service.tool_problem_text(call, run.tools))
            ]
            if texts:
                text = texts[0]
            elif message["role"] == messages_service.TOOL:
                text = "가리키는 호출 없음"
            else:
                text = "결과 없는 호출"
        found.append(StepProblemRead(turn=turn, text=text))
    return found
