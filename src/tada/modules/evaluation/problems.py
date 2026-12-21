"""검사 조건: 진단의 수 · 검토 큐 · 데이터 탭의 문제 거르기가 같이 쓰는 SQL. 모든 수는 DB가 센다.

평가에 쓰는 것 = 휴지통 밖 과제의 휴지통 밖 원본 실행. 만든 실패(synthetic)는 채점기 학습에만 쓰고 여기서 뺀다.

지금 사람 정답(gold) = 실행마다 다음 가운데 앞의 것:
1. 화면(검토)에서 사람이 적은 가장 최근 판정 (평가자 '검토')
2. 규칙이 적은 실패 (도구 호출 형식)
3. 가져온 사람 판정이 모두 같을 때 그 판정 (평가자들이 갈리면 정답이 없다: 사람끼리 일치 · 판정 전)
되돌린 판정은 세지 않는다.

채점기 = 다 만든 분석에 판정 모델 판정이 있으면 판정 모델, 없으면 가져온 점수(사용자의 채점기).
"""

from typing import Any

from sqlalchemy import (
    ColumnElement,
    Select,
    and_,
    case,
    distinct,
    exists,
    func,
    literal,
    or_,
    select,
)
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased
from sqlalchemy.sql import Subquery

from tada.modules.evaluation.models import (
    Analysis,
    AnalysisStatus,
    Choice,
    Contamination,
    Judge,
    NearDuplicate,
    Question,
    Run,
    Source,
    Task,
    Verdict,
)
from tada.modules.evaluation.rules import CheckKey

# 화면(검토)에서 사람이 적은 판정의 평가자 이름
SCREEN_RATER = "검토"

# 긴 답으로 보는 몫: 답 길이 위 1/3
LONG_ANSWER_QUANTILE = 2 / 3

# 실패 예 부족: 실패 유형마다 '아니오' 예(사람 정답 · LLM 합의 · 만든 실패)가 이만큼은 있어야 채점기가 그 실패를 배운다
MIN_FAILURE_EXAMPLES = 20

# 실패 유형 쏠림을 재는 최소 실패 수 (적으면 우연이다)
MIN_FAILURES_FOR_SKEW = 10

# 사람끼리 일치를 재는 최소 실행 수 (평가자 둘 이상이 본 실행)
MIN_DOUBLE_RATED = 10

# 긴 답 편향을 재는 최소 실행 수 (사람 정답 · 채점기 판정이 함께 있는 것)
MIN_RUNS_FOR_LENGTH = 20

# 채점기 상태 (분석의 checks["decision_model"]["status"])
DECISION_MODEL_JUDGED = "judged"


# ---------- 바탕 ----------


def active_tasks(dataset_id: int) -> Select[Any]:
    """평가에 쓰는 과제 번호들 (휴지통 밖 원본)."""
    return select(Task.id).where(
        Task.dataset_id == dataset_id,
        Task.trashed_at.is_(None),
        Task.source == Source.ORIGINAL.value,
    )


def run_is_active(*, source: Source | None = Source.ORIGINAL) -> ColumnElement[bool]:
    """실행이 평가에 쓰이는지 (Task와 이어 쓴다). source가 None이면 출처를 가리지 않는다."""
    conditions = [Run.trashed_at.is_(None), Task.trashed_at.is_(None)]
    if source is not None:
        conditions.append(Run.source == source.value)
    return and_(*conditions)


def active_runs(dataset_id: int, *, source: Source | None = Source.ORIGINAL) -> Select[Any]:
    """평가에 쓰는 실행 번호들 (휴지통 밖 과제의 휴지통 밖 실행, 기본은 원본만)."""
    return (
        select(Run.id)
        .join(Task, Task.id == Run.task_id)
        .where(Run.dataset_id == dataset_id, run_is_active(source=source))
    )


async def count(db: AsyncSession, query: Any) -> int:
    """번호 쿼리의 줄 수."""
    return int(await db.scalar(select(func.count()).select_from(query.subquery())) or 0)


async def done_analysis(db: AsyncSession, *, dataset_id: int) -> Analysis | None:
    """다 만든 가장 최근 분석. 없으면 None."""
    return await db.scalar(
        select(Analysis)
        .where(Analysis.dataset_id == dataset_id, Analysis.status == AnalysisStatus.DONE.value)
        .order_by(Analysis.id.desc())
        .limit(1)
    )


def _live(dataset_id: int) -> list[ColumnElement[bool]]:
    return [Verdict.dataset_id == dataset_id, Verdict.undone_at.is_(None)]


# ---------- 사람 정답 ----------


def gold_table(dataset_id: int) -> Subquery:
    """실행마다 지금 사람 정답 (run_id · verdict_id · choice · step · failure · created_at). 없으면 줄이 없다."""
    base = [*_live(dataset_id), Verdict.question == Question.OUTCOME.value]
    is_screen = and_(Verdict.judge == Judge.HUMAN.value, Verdict.rater == SCREEN_RATER)
    is_rule = Verdict.judge == Judge.RULE.value
    is_imported = and_(
        Verdict.judge == Judge.HUMAN.value,
        or_(Verdict.rater.is_(None), Verdict.rater != SCREEN_RATER),
    )
    agreed = (
        select(Verdict.run_id)
        .where(*base, is_imported)
        .group_by(Verdict.run_id)
        .having(func.count(distinct(Verdict.choice)) == 1)
    )
    priority = case((is_screen, 0), (is_rule, 1), else_=2)
    candidates = select(
        Verdict.run_id,
        Verdict.id.label("verdict_id"),
        Verdict.choice,
        Verdict.step,
        Verdict.failure,
        Verdict.created_at,
        priority.label("priority"),
    ).where(*base, or_(is_screen, is_rule, and_(is_imported, Verdict.run_id.in_(agreed))))
    found = candidates.subquery()
    return (
        select(
            found.c.run_id,
            found.c.verdict_id,
            found.c.choice,
            found.c.step,
            found.c.failure,
            found.c.created_at,
        )
        .distinct(found.c.run_id)
        .order_by(found.c.run_id, found.c.priority, found.c.verdict_id.desc())
        .subquery("gold")
    )


def judged_runs(dataset_id: int) -> Select[Any]:
    """사람 정답이 있는 평가 실행 번호들."""
    gold = gold_table(dataset_id)
    return active_runs(dataset_id).join(gold, gold.c.run_id == Run.id)


def unjudged_runs(dataset_id: int) -> Select[Any]:
    """사람 정답이 없는 평가 실행 번호들 (판정 전 · 평가자들이 갈림)."""
    gold = gold_table(dataset_id)
    return active_runs(dataset_id).where(~Run.id.in_(select(gold.c.run_id)))


# ---------- 채점기 판정 ----------


def judge_outcomes(dataset_id: int, *, judge: str, analysis_id: int | None) -> Subquery:
    """채점기의 과제 성공 판정 (run_id · choice · probability · flipped). 판정 모델은 그 분석의 것, 가져온 점수는 가장 최근 것."""
    conditions = [
        *_live(dataset_id),
        Verdict.question == Question.OUTCOME.value,
        Verdict.judge == judge,
    ]
    if judge == Judge.DECISION_MODEL.value:
        conditions.append(Verdict.analysis_id == analysis_id)
    return (
        select(Verdict.run_id, Verdict.choice, Verdict.probability, Verdict.flipped)
        .where(*conditions)
        .distinct(Verdict.run_id)
        .order_by(Verdict.run_id, Verdict.id.desc())
        .subquery("judged")
    )


async def judge_source(db: AsyncSession, *, dataset_id: int) -> tuple[str, int | None] | None:
    """지표를 잴 채점기: (decision_model, 분석 번호) · (import, None) · 없으면 None."""
    analysis = await done_analysis(db, dataset_id=dataset_id)
    if (
        analysis is not None
        and (analysis.checks.get("decision_model") or {}).get("status") == DECISION_MODEL_JUDGED
    ):
        return Judge.DECISION_MODEL.value, analysis.id
    has_import = await db.scalar(
        select(Verdict.id).where(*_live(dataset_id), Verdict.judge == Judge.IMPORT.value).limit(1)
    )
    if has_import is not None:
        return Judge.IMPORT.value, None
    return None


def llm_outcomes(dataset_id: int) -> Subquery:
    """LLM이 두 순서로 본 과제 성공 판정 가운데 가장 최근 것 (run_id · choice · flipped · created_at)."""
    return (
        select(
            Verdict.run_id,
            Verdict.choice,
            Verdict.flipped,
            Verdict.step,
            Verdict.failure,
            Verdict.reason,
            Verdict.created_at,
        )
        .where(
            *_live(dataset_id),
            Verdict.judge == Judge.LLM.value,
            Verdict.question == Question.OUTCOME.value,
        )
        .distinct(Verdict.run_id)
        .order_by(Verdict.run_id, Verdict.id.desc())
        .subquery("llm")
    )


# ---------- 1 시험지 ----------


def contaminated_tasks(dataset_id: int, analysis_id: int) -> Select[Any]:
    """학습 데이터와 겹친 평가 과제 (그대로 둔 것은 빼고)."""
    return (
        active_tasks(dataset_id)
        .join(Contamination, Contamination.task_id == Task.id)
        .where(
            Contamination.analysis_id == analysis_id,
            ~Task.kept.contains([CheckKey.CONTAMINATED.value]),
        )
    )


def duplicate_extras(dataset_id: int, analysis_id: int | None) -> Select[Any]:
    """같은 과제의 여분: 번호가 더 작은 평가 과제와 글이 같거나(해시) 분석의 근접 중복 짝인 과제."""
    other = aliased(Task)
    same_text = exists().where(
        other.dataset_id == dataset_id,
        other.text_hash == Task.text_hash,
        other.id < Task.id,
        other.trashed_at.is_(None),
        other.source == Source.ORIGINAL.value,
    )
    condition: ColumnElement[bool] = same_text
    if analysis_id is not None:
        near = exists().where(
            NearDuplicate.analysis_id == analysis_id,
            NearDuplicate.task_b == Task.id,
            NearDuplicate.task_a.in_(active_tasks(dataset_id)),
        )
        condition = or_(same_text, near)
    return active_tasks(dataset_id).where(
        condition, ~Task.kept.contains([CheckKey.DUPLICATE.value])
    )


def representative_of(dataset_id: int, task_id: int, analysis_id: int | None) -> Select[Any]:
    """같은 과제 여분의 대표(글이 같거나 근접 중복인 더 작은 번호의 평가 과제, 가장 작은 것)."""
    own = select(Task.text_hash).where(Task.id == task_id).scalar_subquery()
    candidates = [
        active_tasks(dataset_id).where(Task.text_hash == own, Task.id < task_id),
    ]
    if analysis_id is not None:
        candidates.append(
            select(NearDuplicate.task_a).where(
                NearDuplicate.analysis_id == analysis_id,
                NearDuplicate.task_b == task_id,
                NearDuplicate.task_a.in_(active_tasks(dataset_id)),
            )
        )
    union = candidates[0].union(*candidates[1:]).subquery()
    return select(func.min(union.c[0]))


def tool_format_runs(dataset_id: int) -> Select[Any]:
    """도구 호출 형식이 틀렸는데 아직 실패로 적지 않은 평가 실행 (그대로 둔 것은 빼고)."""
    marked_fail = exists().where(
        Verdict.run_id == Run.id,
        Verdict.undone_at.is_(None),
        Verdict.judge == Judge.RULE.value,
        Verdict.question == Question.OUTCOME.value,
    )
    return active_runs(dataset_id).where(
        Run.marks.has_key(CheckKey.TOOL_FORMAT.value),
        ~Run.kept.contains([CheckKey.TOOL_FORMAT.value]),
        ~marked_fail,
    )


def gold_suspect_runs(dataset_id: int) -> Select[Any]:
    """LLM이 두 순서 모두 사람 정답과 다르게 본 평가 실행 (그 뒤에 사람이 다시 적지 않은 것)."""
    gold = gold_table(dataset_id)
    llm = llm_outcomes(dataset_id)
    return (
        active_runs(dataset_id)
        .join(gold, gold.c.run_id == Run.id)
        .join(llm, llm.c.run_id == Run.id)
        .where(
            llm.c.choice == llm.c.flipped,
            llm.c.choice != gold.c.choice,
            llm.c.created_at > gold.c.created_at,
        )
    )


def failure_counts(dataset_id: int) -> Select[Any]:
    """사람 정답의 실패 유형마다 실패한 평가 실행 수 (failure · 수)."""
    gold = gold_table(dataset_id)
    return (
        select(gold.c.failure, func.count())
        .select_from(Run)
        .join(Task, Task.id == Run.task_id)
        .join(gold, gold.c.run_id == Run.id)
        .where(
            Run.dataset_id == dataset_id,
            run_is_active(),
            gold.c.choice == Choice.FAIL.value,
        )
        .group_by(gold.c.failure)
    )


def task_success(dataset_id: int) -> Select[Any]:
    """사람 정답이 둘 이상인 평가 과제마다 (과제 번호, 모두 성공인지)."""
    gold = gold_table(dataset_id)
    return (
        select(Task.id, func.bool_and(gold.c.choice == Choice.SUCCESS.value).label("easy"))
        .select_from(Run)
        .join(Task, Task.id == Run.task_id)
        .join(gold, gold.c.run_id == Run.id)
        .where(Run.dataset_id == dataset_id, run_is_active(), Task.source == Source.ORIGINAL.value)
        .group_by(Task.id)
        .having(func.count() >= 2)
    )


def easy_tasks(dataset_id: int) -> Select[Any]:
    """모든 실행이 성공한 평가 과제 (사람 정답이 둘 이상)."""
    found = task_success(dataset_id).subquery()
    return select(found.c.id).where(found.c.easy)


# ---------- 2 채점 ----------


def agreement_pairs(dataset_id: int, *, judge: str, analysis_id: int | None) -> Select[Any]:
    """사람 정답과 채점기 판정이 함께 있는 평가 실행 (run_id · 사람 · 채점기 · 확률 · 답 길이)."""
    gold = gold_table(dataset_id)
    judged = judge_outcomes(dataset_id, judge=judge, analysis_id=analysis_id)
    return (
        select(
            Run.id,
            gold.c.choice.label("human"),
            judged.c.choice.label("judge"),
            judged.c.probability,
            judged.c.flipped,
            Run.answer_length,
        )
        .select_from(Run)
        .join(Task, Task.id == Run.task_id)
        .join(gold, gold.c.run_id == Run.id)
        .join(judged, judged.c.run_id == Run.id)
        .where(Run.dataset_id == dataset_id, run_is_active())
    )


def disagreement_runs(dataset_id: int, *, judge: str, analysis_id: int | None) -> Select[Any]:
    """채점기와 사람 정답이 갈린 평가 실행 번호들."""
    pairs = agreement_pairs(dataset_id, judge=judge, analysis_id=analysis_id).subquery()
    return select(pairs.c.id).where(pairs.c.human != pairs.c.judge)


def decision_model_verdicts(dataset_id: int, analysis_id: int) -> Select[Any]:
    """분석의 판정 모델 판정들 (평가 실행 것만): 번호 · 실행 · 질문 · 단계 · 답 · 순서 바꾼 답 · 확률."""
    return (
        select(
            Verdict.id,
            Verdict.run_id,
            Verdict.question,
            Verdict.step,
            Verdict.choice,
            Verdict.flipped,
            Verdict.probability,
        )
        .join(Run, Run.id == Verdict.run_id)
        .join(Task, Task.id == Run.task_id)
        .where(
            *_live(dataset_id),
            Verdict.judge == Judge.DECISION_MODEL.value,
            Verdict.analysis_id == analysis_id,
            run_is_active(),
        )
    )


def flipped_runs(dataset_id: int, analysis_id: int) -> Select[Any]:
    """판정 모델이 선택지 순서에 따라 답을 바꾼 판정이 있는 평가 실행 번호들."""
    found = decision_model_verdicts(dataset_id, analysis_id).subquery()
    return (
        select(found.c.run_id)
        .where(found.c.flipped.is_not(None), found.c.flipped != found.c.choice)
        .distinct()
    )


def long_runs(dataset_id: int, *, judge: str, analysis_id: int | None) -> Select[Any]:
    """긴 답(답 길이 위 1/3)인데 채점기는 성공, 사람은 실패로 본 평가 실행 (긴 답 편향의 보기)."""
    pairs = agreement_pairs(dataset_id, judge=judge, analysis_id=analysis_id).subquery()
    threshold = (
        select(func.percentile_cont(LONG_ANSWER_QUANTILE).within_group(pairs.c.answer_length))
    ).scalar_subquery()
    return select(pairs.c.id).where(
        pairs.c.answer_length >= threshold,
        pairs.c.judge == Choice.SUCCESS.value,
        pairs.c.human == Choice.FAIL.value,
    )


async def length_bias(
    db: AsyncSession, *, dataset_id: int, judge: str, analysis_id: int | None
) -> tuple[float, int] | None:
    """긴 답에서 채점기의 성공률 − 사람의 성공률 (%p를 0~1로)과 잰 긴 답 수. 견줄 실행이 모자라면 None."""
    pairs = agreement_pairs(dataset_id, judge=judge, analysis_id=analysis_id).subquery()
    total = await db.scalar(select(func.count()).select_from(pairs))
    if not total or total < MIN_RUNS_FOR_LENGTH:
        return None
    threshold = (
        select(func.percentile_cont(LONG_ANSWER_QUANTILE).within_group(pairs.c.answer_length))
    ).scalar_subquery()
    row = (
        await db.execute(
            select(
                func.count(),
                func.avg(case((pairs.c.judge == Choice.SUCCESS.value, 1.0), else_=0.0)),
                func.avg(case((pairs.c.human == Choice.SUCCESS.value, 1.0), else_=0.0)),
            ).where(pairs.c.answer_length >= threshold)
        )
    ).one()
    long_count, judge_rate, human_rate = row
    if not long_count:
        return None
    return max(0.0, float(judge_rate or 0) - float(human_rate or 0)), int(long_count)


def rater_rows(dataset_id: int) -> Select[Any]:
    """평가자 둘 이상이 가져온 판정을 준 평가 실행마다 (run_id, 모두 같은지)."""
    is_imported = and_(
        Verdict.judge == Judge.HUMAN.value,
        or_(Verdict.rater.is_(None), Verdict.rater != SCREEN_RATER),
    )
    return (
        select(
            Verdict.run_id,
            (func.count(distinct(Verdict.choice)) == 1).label("agree"),
        )
        .join(Run, Run.id == Verdict.run_id)
        .join(Task, Task.id == Run.task_id)
        .where(
            *_live(dataset_id),
            is_imported,
            Verdict.question == Question.OUTCOME.value,
            run_is_active(),
        )
        .group_by(Verdict.run_id)
        .having(func.count(distinct(Verdict.rater)) >= 2)
    )


def rater_disagreement_runs(dataset_id: int) -> Select[Any]:
    """평가자들이 갈렸고 그 뒤 화면에서 사람이 정하지 않은 평가 실행 번호들."""
    rows = rater_rows(dataset_id).subquery()
    screen = exists().where(
        Verdict.run_id == rows.c.run_id,
        Verdict.undone_at.is_(None),
        Verdict.judge == Judge.HUMAN.value,
        Verdict.rater == SCREEN_RATER,
        Verdict.question == Question.OUTCOME.value,
    )
    return select(rows.c.run_id).where(~rows.c.agree, ~screen)


def unlabeled_hard_runs(
    dataset_id: int, analysis_id: int, *, low: float, high: float
) -> Select[Any]:
    """정답 없는 어려운 판정이 있는 평가 실행: 판정 모델이 순서에 따라 뒤집혔거나 확신이 낮은데(low~high),
    사람 정답도 LLM 합의도 없는 것."""
    found = decision_model_verdicts(dataset_id, analysis_id).subquery()
    gold = gold_table(dataset_id)
    llm = aliased(Verdict)
    agreed = exists().where(
        llm.run_id == found.c.run_id,
        llm.undone_at.is_(None),
        llm.judge == Judge.LLM.value,
        llm.question == found.c.question,
        llm.step.is_not_distinct_from(found.c.step),
        llm.choice == llm.flipped,
    )
    is_hard = or_(
        and_(found.c.flipped.is_not(None), found.c.flipped != found.c.choice),
        found.c.probability.between(low, high),
    )
    return (
        select(found.c.run_id)
        .where(is_hard, ~found.c.run_id.in_(select(gold.c.run_id)), ~agreed)
        .distinct()
    )


def hard_items(dataset_id: int, analysis_id: int, *, low: float, high: float) -> Select[Any]:
    """정답 없는 어려운 판정 하나하나 (run_id · question · step). LLM이 두 순서로 정답을 만든다."""
    found = decision_model_verdicts(dataset_id, analysis_id).subquery()
    gold = gold_table(dataset_id)
    llm = aliased(Verdict)
    agreed = exists().where(
        llm.run_id == found.c.run_id,
        llm.undone_at.is_(None),
        llm.judge == Judge.LLM.value,
        llm.question == found.c.question,
        llm.step.is_not_distinct_from(found.c.step),
        llm.choice == llm.flipped,
    )
    is_hard = or_(
        and_(found.c.flipped.is_not(None), found.c.flipped != found.c.choice),
        found.c.probability.between(low, high),
    )
    return (
        select(found.c.run_id, found.c.question, found.c.step)
        .where(is_hard, ~found.c.run_id.in_(select(gold.c.run_id)), ~agreed)
        .order_by(found.c.run_id, found.c.step, found.c.question)
    )


async def failure_examples(db: AsyncSession, *, dataset_id: int) -> dict[str, int]:
    """실패 유형마다 채점기가 배울 '아니오' 예의 수: 사람 정답의 실패 + LLM이 두 순서로 합의한 '아니오' + 만든 실패."""
    found: dict[str, int] = {}
    for failure, number in await db.execute(failure_counts(dataset_id)):
        if failure:
            found[str(failure)] = found.get(str(failure), 0) + int(number)
    llm_no = (
        select(Verdict.question, func.count())
        .join(Run, Run.id == Verdict.run_id)
        .join(Task, Task.id == Run.task_id)
        .where(
            *_live(dataset_id),
            Verdict.judge == Judge.LLM.value,
            Verdict.question != Question.OUTCOME.value,
            Verdict.choice == Choice.NO.value,
            Verdict.flipped == Choice.NO.value,
            run_is_active(),
        )
        .group_by(Verdict.question)
    )
    for question, number in await db.execute(llm_no):
        found[str(question)] = found.get(str(question), 0) + int(number)
    synthetic = (
        select(Verdict.failure, func.count())
        .join(Run, Run.id == Verdict.run_id)
        .join(Task, Task.id == Run.task_id)
        .where(
            *_live(dataset_id),
            Verdict.judge == Judge.RULE.value,
            Verdict.question == Question.OUTCOME.value,
            Run.source == Source.SYNTHETIC.value,
            run_is_active(source=None),
        )
        .group_by(Verdict.failure)
    )
    for failure, number in await db.execute(synthetic):
        if failure:
            found[str(failure)] = found.get(str(failure), 0) + int(number)
    return found


def problem_runs(dataset_id: int) -> Select[Any]:
    """문제가 남은 평가 실행: 도구 호출 형식이 남았거나 사람 정답이 없다 (목록의 '문제' 수)."""
    return tool_format_runs(dataset_id).union(unjudged_runs(dataset_id))


def run_ids_for(
    dataset_id: int,
    check: CheckKey,
    *,
    analysis_id: int | None,
    judge: tuple[str, int | None] | None,
    low: float,
    high: float,
) -> Select[Any] | None:
    """검사의 문제가 남은 실행 번호들 (검토 큐 · 데이터 탭 거르기). 실행 단위가 아니거나 잴 수 없으면 None."""
    if check == CheckKey.TOOL_FORMAT:
        return tool_format_runs(dataset_id)
    if check == CheckKey.GOLD_SUSPECT:
        return gold_suspect_runs(dataset_id)
    if check == CheckKey.UNJUDGED:
        return unjudged_runs(dataset_id)
    if check == CheckKey.RATER_AGREEMENT:
        return rater_disagreement_runs(dataset_id)
    if check == CheckKey.FAILURE_SKEW:
        gold = gold_table(dataset_id)
        return (
            active_runs(dataset_id)
            .join(gold, gold.c.run_id == Run.id)
            .where(gold.c.choice == Choice.FAIL.value)
        )
    if check in (CheckKey.AGREEMENT, CheckKey.LENGTH_BIAS) and judge is not None:
        name, judge_analysis = judge
        if check == CheckKey.AGREEMENT:
            return disagreement_runs(dataset_id, judge=name, analysis_id=judge_analysis)
        return long_runs(dataset_id, judge=name, analysis_id=judge_analysis)
    if analysis_id is not None and check == CheckKey.ORDER_FLIP:
        return flipped_runs(dataset_id, analysis_id)
    if analysis_id is not None and check == CheckKey.UNLABELED_HARD:
        return unlabeled_hard_runs(dataset_id, analysis_id, low=low, high=high)
    return None


def task_ids_for(
    dataset_id: int, check: CheckKey, *, analysis_id: int | None
) -> Select[Any] | None:
    """과제 검사의 문제가 남은 과제 번호들. 과제 검사가 아니거나 잴 수 없으면 None."""
    if check == CheckKey.DUPLICATE:
        return duplicate_extras(dataset_id, analysis_id)
    if check == CheckKey.CONTAMINATED and analysis_id is not None:
        return contaminated_tasks(dataset_id, analysis_id)
    if check == CheckKey.TOO_EASY:
        return easy_tasks(dataset_id)
    return None


def literal_true() -> ColumnElement[bool]:
    """늘 참인 조건 (거르기가 없을 때)."""
    return literal(True)
