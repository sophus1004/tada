"""데이터셋 진단: 검사마다 수 · 비율 · 등급, 아직 재지 못한 검사, 흐름에서 지금 단계.

모든 수는 SQL 집계로 DB가 센다(problems.py). 지표 검사(채점기 ↔ 사람 일치 · 순서 뒤집힘 · 긴 답 편향 · 사람끼리 일치)는
채점기가 바뀌어야 바뀌므로 흐름의 지금 단계를 붙잡지 않는다. 기다림은 종합 상태 · 지금 단계에 세지 않는다.
"""

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from tada.modules.evaluation import problems, rules
from tada.modules.evaluation import service as evaluation_service
from tada.modules.evaluation.models import Judge, Question, Reference, Run, Source, Task, Verdict
from tada.modules.evaluation.rules import CHECKS, CheckKey
from tada.modules.evaluation.schemas import CheckRead, OverviewRead, WaitingRead
from tada.modules.evaluation.steps import FAILURE_TYPES, QUESTION_NAMES

# 흐름의 '내보내기' 단계 번호 (1 시험지 · 2 채점 다음)
EXPORT_STAGE = 3

# 실패 예 부족을 재는 실패 유형 (형식 오류는 규칙이 잡고, 그 밖은 채점기가 배울 질문이 없다)
TRAINABLE_FAILURES = tuple(
    question for question in FAILURE_TYPES if question not in (Question.FORMAT, Question.OTHER)
)

# 기다림의 까닭
NOT_ANALYZED = "분석 전"
NO_DECISION_MODEL = "판정 모델 미연결"
DECISION_MODEL_FAILED = "판정 모델 실패"
NO_REFERENCE = "학습 데이터 없음"
NO_GOLD = "사람 판정 없음"
NO_JUDGE = "채점기 판정 없음"
ONE_RATER = "평가자 한 명"
NO_LLM = "LLM 판정 전"
FEW_RUNS = "실행이 적음"
FEW_DOUBLE_RATED = "겹쳐 본 실행이 적음"

# 채점기 이름 (가져온 점수)
IMPORT_JUDGE_NAME = "가져온 점수"


async def get_overview(db: AsyncSession, *, dataset_id: int) -> OverviewRead:
    """데이터셋 진단을 계산한다. 데이터셋이 없으면 NotFoundError."""
    await evaluation_service.get_dataset(db, dataset_id=dataset_id)
    settings = await evaluation_service.find_settings(db, dataset_id=dataset_id)
    analysis = await problems.done_analysis(db, dataset_id=dataset_id)
    analysis_id = analysis.id if analysis is not None else None
    judge = await problems.judge_source(db, dataset_id=dataset_id)

    tasks = await problems.count(db, problems.active_tasks(dataset_id))
    runs = await problems.count(db, problems.active_runs(dataset_id))
    judged = await problems.count(db, problems.judged_runs(dataset_id))
    synthetic = await problems.count(
        db, select(Run.id).where(Run.dataset_id == dataset_id, Run.source == Source.SYNTHETIC.value)
    )
    references = int(
        await db.scalar(
            select(func.count()).select_from(Reference).where(Reference.dataset_id == dataset_id)
        )
        or 0
    )
    trashed = int(
        await db.scalar(
            select(func.count())
            .select_from(Task)
            .where(
                Task.dataset_id == dataset_id,
                Task.trashed_at.is_not(None),
                Task.source == Source.ORIGINAL.value,
            )
        )
        or 0
    )

    checks: list[CheckRead] = []
    waiting: list[WaitingRead] = []

    def add(
        key: CheckKey, *, count: int, total: int, rate: float | None = None, **extra: Any
    ) -> None:
        checks.append(_check_read(key, count=count, total=total, rate=rate, **extra))

    def wait(key: CheckKey, reason: str) -> None:
        waiting.append(WaitingRead(key=key, stage=CHECKS[key].stage, reason=reason))

    # ----- 1 시험지 -----
    decision_model_status = (
        (analysis.checks.get("decision_model") or {}).get("status") if analysis else None
    )
    contamination_done = bool(analysis and (analysis.checks.get("contamination") or {}).get("done"))
    if references == 0:
        wait(CheckKey.CONTAMINATED, NO_REFERENCE)
    elif not contamination_done or analysis_id is None:
        wait(CheckKey.CONTAMINATED, NOT_ANALYZED)
    else:
        found = await problems.count(db, problems.contaminated_tasks(dataset_id, analysis_id))
        add(
            CheckKey.CONTAMINATED,
            count=found,
            total=tasks,
            kept=await _kept_tasks(db, dataset_id, CheckKey.CONTAMINATED),
        )

    duplicates = await problems.count(db, problems.duplicate_extras(dataset_id, analysis_id))
    add(
        CheckKey.DUPLICATE,
        count=duplicates,
        total=tasks,
        kept=await _kept_tasks(db, dataset_id, CheckKey.DUPLICATE),
    )

    has_tools_marks = await problems.count(
        db,
        select(Run.id).where(
            Run.dataset_id == dataset_id, Run.marks.has_key(CheckKey.TOOL_FORMAT.value)
        ),
    )
    with_tools = await problems.count(
        db, select(Run.id).where(Run.dataset_id == dataset_id, Run.tools.is_not(None))
    )
    if with_tools or has_tools_marks:
        add(
            CheckKey.TOOL_FORMAT,
            count=await problems.count(db, problems.tool_format_runs(dataset_id)),
            total=runs,
        )

    has_llm = await db.scalar(select(func.count()).select_from(problems.llm_outcomes(dataset_id)))
    if has_llm:
        add(
            CheckKey.GOLD_SUSPECT,
            count=await problems.count(db, problems.gold_suspect_runs(dataset_id)),
            total=judged,
        )
    else:
        wait(CheckKey.GOLD_SUSPECT, NO_LLM)

    add(CheckKey.UNJUDGED, count=runs - judged, total=runs)

    if judged == 0:
        wait(CheckKey.FAILURE_SKEW, NO_GOLD)
        wait(CheckKey.TOO_EASY, NO_GOLD)
    else:
        failures = {
            str(failure or Question.OTHER.value): int(number)
            for failure, number in await db.execute(problems.failure_counts(dataset_id))
        }
        failed = sum(failures.values())
        if failed < problems.MIN_FAILURES_FOR_SKEW:
            wait(CheckKey.FAILURE_SKEW, FEW_RUNS)
        else:
            top, top_count = max(failures.items(), key=lambda item: (item[1], item[0]))
            add(
                CheckKey.FAILURE_SKEW,
                count=top_count,
                total=failed,
                rate=top_count / failed,
                detail=QUESTION_NAMES.get(Question(top), top),
            )
        rows = (await db.execute(problems.task_success(dataset_id))).all()
        if rows:
            easy = sum(1 for _task, is_easy in rows if is_easy)
            add(CheckKey.TOO_EASY, count=easy, total=len(rows), rate=easy / len(rows))
        else:
            wait(CheckKey.TOO_EASY, FEW_RUNS)

    # ----- 2 채점 -----
    judge_reason = _judge_reason(analysis, decision_model_status)
    if judge is None:
        wait(CheckKey.AGREEMENT, judge_reason if judge_reason != NOT_ANALYZED else NO_JUDGE)
        wait(CheckKey.LENGTH_BIAS, judge_reason if judge_reason != NOT_ANALYZED else NO_JUDGE)
    elif judged == 0:
        wait(CheckKey.AGREEMENT, NO_GOLD)
        wait(CheckKey.LENGTH_BIAS, NO_GOLD)
    else:
        name, judge_analysis = judge
        pairs = problems.agreement_pairs(
            dataset_id, judge=name, analysis_id=judge_analysis
        ).subquery()
        compared, matched = (
            await db.execute(
                select(
                    func.count(),
                    func.count().filter(pairs.c.human == pairs.c.judge),
                )
            )
        ).one()
        if compared:
            add(
                CheckKey.AGREEMENT,
                count=int(compared) - int(matched),
                total=int(compared),
                rate=int(matched) / int(compared),
            )
        else:
            wait(CheckKey.AGREEMENT, NO_GOLD)
        bias = await problems.length_bias(
            db, dataset_id=dataset_id, judge=name, analysis_id=judge_analysis
        )
        if bias is None:
            wait(CheckKey.LENGTH_BIAS, FEW_RUNS)
        else:
            gap, long_count = bias
            add(
                CheckKey.LENGTH_BIAS,
                count=await problems.count(
                    db, problems.long_runs(dataset_id, judge=name, analysis_id=judge_analysis)
                ),
                total=long_count,
                rate=gap,
            )

    if analysis_id is None or decision_model_status != problems.DECISION_MODEL_JUDGED:
        reason = judge_reason
        wait(CheckKey.ORDER_FLIP, reason)
        wait(CheckKey.UNLABELED_HARD, reason)
    else:
        found = problems.decision_model_verdicts(dataset_id, analysis_id).subquery()
        asked, flipped = (
            await db.execute(
                select(
                    func.count().filter(found.c.flipped.is_not(None)),
                    func.count().filter(
                        found.c.flipped.is_not(None), found.c.flipped != found.c.choice
                    ),
                )
            )
        ).one()
        add(
            CheckKey.ORDER_FLIP,
            count=int(flipped),
            total=int(asked),
            rate=int(flipped) / int(asked) if asked else 0.0,
        )
        add(
            CheckKey.UNLABELED_HARD,
            count=await problems.count(
                db,
                problems.unlabeled_hard_runs(
                    dataset_id,
                    analysis_id,
                    low=settings.handoff_low,
                    high=settings.handoff_high,
                ),
            ),
            total=runs,
        )

    rater_rows = problems.rater_rows(dataset_id).subquery()
    double_rated, agreeing = (
        await db.execute(select(func.count(), func.count().filter(rater_rows.c.agree)))
    ).one()
    if int(double_rated) == 0:
        wait(CheckKey.RATER_AGREEMENT, ONE_RATER)
    elif int(double_rated) < problems.MIN_DOUBLE_RATED:
        wait(CheckKey.RATER_AGREEMENT, FEW_DOUBLE_RATED)
    else:
        add(
            CheckKey.RATER_AGREEMENT,
            count=int(double_rated) - int(agreeing),
            total=int(double_rated),
            rate=int(agreeing) / int(double_rated),
        )

    if judged == 0:
        wait(CheckKey.FAILURE_EXAMPLES, NO_GOLD)
    else:
        examples = await problems.failure_examples(db, dataset_id=dataset_id)
        short = [
            question
            for question in TRAINABLE_FAILURES
            if examples.get(question.value, 0) < problems.MIN_FAILURE_EXAMPLES
        ]
        add(
            CheckKey.FAILURE_EXAMPLES,
            count=len(short),
            total=len(TRAINABLE_FAILURES),
            detail=" · ".join(QUESTION_NAMES[question] for question in short),
        )

    raters = int(await db.scalar(_raters_query(dataset_id)) or 0)
    judge_name = None
    if judge is not None:
        judge_name = (
            (analysis.checks.get("decision_model") or {}).get("model") or "판정 모델"
            if judge[0] == Judge.DECISION_MODEL.value and analysis is not None
            else IMPORT_JUDGE_NAME
        )
    return OverviewRead(
        dataset_id=dataset_id,
        tasks=tasks,
        runs=runs,
        judged=judged,
        synthetic=synthetic,
        references=references,
        trashed=trashed,
        judge=judge[0] if judge else None,  # type: ignore[arg-type]
        judge_name=judge_name,
        raters=raters,
        checks=checks,
        waiting=waiting,
        now_stage=_now_stage(checks),
        computed_at=datetime.now(UTC),
    )


async def blocking_checks(db: AsyncSession, *, dataset_id: int) -> list[CheckRead]:
    """내보내기를 막는 검사들 (1 시험지의 심각)."""
    overview = await get_overview(db, dataset_id=dataset_id)
    return [check for check in overview.checks if check.grade == "bad" and check.stage == 1]


def check_value(check: CheckRead) -> str:
    """검사 값 글 (보고 · 남은 것 · 에이전트의 말): 지표 · 몫은 %, 나머지는 건수."""
    if check.kind in ("floor", "share") or (check.kind == "rate" and check.metric):
        return f"{round(check.rate * 100)}%"
    if check.kind == "rate":
        return f"{check.count:,}건 · {round(check.rate * 100)}%"
    if check.unit == "type":
        return f"{check.count}유형"
    return f"{check.count:,}건"


async def _kept_tasks(db: AsyncSession, dataset_id: int, key: CheckKey) -> int:
    return await problems.count(
        db, problems.active_tasks(dataset_id).where(Task.kept.contains([key.value]))
    )


def _judge_reason(analysis: Any, decision_model_status: str | None) -> str:
    if analysis is None:
        return NOT_ANALYZED
    if decision_model_status == "not_connected":
        return NO_DECISION_MODEL
    if decision_model_status == "failed":
        return DECISION_MODEL_FAILED
    return NOT_ANALYZED


def _raters_query(dataset_id: int) -> Any:
    """사람 판정을 준 평가자 수 (화면에서 적은 '검토'도 한 명으로 센다)."""
    return select(func.count(func.distinct(Verdict.rater))).where(
        Verdict.dataset_id == dataset_id,
        Verdict.judge == Judge.HUMAN.value,
        Verdict.question == Question.OUTCOME.value,
        Verdict.undone_at.is_(None),
        Verdict.rater.is_not(None),
    )


def _check_read(
    key: CheckKey,
    *,
    count: int,
    total: int,
    rate: float | None = None,
    kept: int = 0,
    detail: str = "",
) -> CheckRead:
    spec = CHECKS[key]
    value = rate if rate is not None else (count / total if total else 0.0)
    return CheckRead(
        key=key,
        stage=spec.stage,
        unit=spec.unit,
        count=count,
        total=total,
        rate=value,
        kept=kept,
        detail=detail,
        grade=rules.grade_of(key, count=count, total=total, rate=rate),  # type: ignore[arg-type]
        kind=spec.kind,
        good_max=spec.good_max,
        warn_max=spec.warn_max,
        who=list(spec.who),
        actions=list(spec.actions),
        metric=spec.metric,
    )


def _now_stage(checks: list[CheckRead]) -> int:
    """흐름의 지금 단계: 지표가 아닌 검사의 문제가 남은 첫 단계, 없으면 내보내기."""
    for stage in (1, 2):
        if any(c.stage == stage and c.grade != "good" and not c.metric for c in checks):
            return stage
    return EXPORT_STAGE
