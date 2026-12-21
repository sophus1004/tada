"""채점기 검증 (채점기 검증 탭 · 신뢰도 보고): 채점기를 믿어도 되는지 재는 수.

- 사람과 일치: 과제 성공 판정이 사람 정답과 같은 몫.
- 순서 뒤집힘: 판정 모델이 선택지 순서를 바꿨을 때 답이 바뀐 몫 (판정 모델만, 가져온 점수는 다시 물을 수 없다).
- 보정 오차(ECE): 확률을 10칸으로 나눠 칸마다 |평균 확률 − 실제 성공 몫|을 판정 수로 가중 평균한 것.
- 사람끼리 일치: 평가자 둘 이상이 본 실행에서 판정이 모두 같은 몫 (채점기가 닿을 수 있는 위쪽 끝이다).
- 질문마다: 단계 질문은 사람 정답에서 끌어낸 단계 정답과 견준다. 성공한 실행의 단계는 모두 '문제 없음',
  실패한 실행은 틀린 단계 앞이 '문제 없음', 틀린 단계의 실패 유형 질문이 '아니오'다(나머지는 모른다).
- 넘기기 곡선: 확신이 낮은 판정(확률이 0.5에 가까운 것)부터 사람에게 넘길 때 남은 판정의 오류.
모든 수는 평가에 쓰는 원본 실행으로 잰다(만든 실패는 뺀다).
"""

from collections import Counter
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from tada.modules.evaluation import problems
from tada.modules.evaluation import service as evaluation_service
from tada.modules.evaluation.models import Choice, Judge, Question, Run
from tada.modules.evaluation.overview import IMPORT_JUDGE_NAME
from tada.modules.evaluation.schemas import (
    BandRead,
    CalibrationBinRead,
    ConfusionRead,
    CurvePointRead,
    QuestionStatRead,
    ValidationRead,
)
from tada.modules.evaluation.steps import STEP_QUESTIONS
from tada.system import messages as messages_service

# 보정 칸 수
CALIBRATION_BINS = 10

# 넘기기 곡선의 간격 (넘긴 몫 0 ~ 0.95)
CURVE_STEP = 0.05
CURVE_POINTS = 20


async def get_validation(db: AsyncSession, *, dataset_id: int) -> ValidationRead:
    """채점기 검증을 계산한다. 데이터셋이 없으면 NotFoundError. 채점기가 없으면 빈 값."""
    await evaluation_service.get_dataset(db, dataset_id=dataset_id)
    settings = await evaluation_service.find_settings(db, dataset_id=dataset_id)
    judge = await problems.judge_source(db, dataset_id=dataset_id)
    rater_agreement = await _rater_agreement(db, dataset_id=dataset_id)
    empty_confusion = ConfusionRead(
        judge_success_human_success=0,
        judge_success_human_fail=0,
        judge_fail_human_success=0,
        judge_fail_human_fail=0,
    )
    if judge is None:
        return ValidationRead(
            judge=None,
            judge_name=None,
            compared=0,
            agreement=None,
            flip_rate=None,
            calibration_error=None,
            rater_agreement=rater_agreement,
            questions=[],
            confusion=empty_confusion,
            calibration=[],
            curve=[],
            band=None,
        )
    name, analysis_id = judge
    pairs = (
        await db.execute(problems.agreement_pairs(dataset_id, judge=name, analysis_id=analysis_id))
    ).all()
    compared = len(pairs)
    matched = sum(1 for row in pairs if row.human == row.judge)
    scored = [
        (float(row.probability), row.human == Choice.SUCCESS.value, row.human == row.judge)
        for row in pairs
        if row.probability is not None
    ]
    calibration = _calibration(scored)
    questions = await _question_stats(
        db, dataset_id=dataset_id, judge=name, analysis_id=analysis_id
    )
    flip_rate = None
    if name == Judge.DECISION_MODEL.value and analysis_id is not None:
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
        flip_rate = int(flipped) / int(asked) if asked else None
    judge_name = IMPORT_JUDGE_NAME
    if name == Judge.DECISION_MODEL.value:
        analysis = await problems.done_analysis(db, dataset_id=dataset_id)
        judge_name = (
            (analysis.checks.get("decision_model") or {}).get("model") if analysis else None
        )
        judge_name = judge_name or "판정 모델"
    return ValidationRead(
        judge=name,  # type: ignore[arg-type]
        judge_name=judge_name,
        compared=compared,
        agreement=matched / compared if compared else None,
        flip_rate=flip_rate,
        calibration_error=_ece(calibration, total=len(scored)) if scored else None,
        rater_agreement=rater_agreement,
        questions=questions,
        confusion=ConfusionRead(
            judge_success_human_success=_both(pairs, "success", "success"),
            judge_success_human_fail=_both(pairs, "success", "fail"),
            judge_fail_human_success=_both(pairs, "fail", "success"),
            judge_fail_human_fail=_both(pairs, "fail", "fail"),
        ),
        calibration=calibration,
        curve=_curve(scored),
        band=_band(scored, low=settings.handoff_low, high=settings.handoff_high),
    )


def handed_off(probability: float | None, *, low: float, high: float) -> bool:
    """사람에게 넘길 판정인지 (확률이 넘길 범위 안). 확률이 없으면 넘기지 않는다."""
    return probability is not None and low <= probability <= high


# ---------- 안에서만 쓰는 함수 ----------


def _both(pairs: list[Any], judge: str, human: str) -> int:
    return sum(1 for row in pairs if row.judge == judge and row.human == human)


def _calibration(scored: list[tuple[float, bool, bool]]) -> list[CalibrationBinRead]:
    """확률 10칸마다 판정 수 · 평균 확률 · 실제 성공 몫 (판정이 없는 칸은 뺀다)."""
    bins: list[list[tuple[float, bool]]] = [[] for _ in range(CALIBRATION_BINS)]
    for probability, success, _ in scored:
        index = min(int(probability * CALIBRATION_BINS), CALIBRATION_BINS - 1)
        bins[index].append((probability, success))
    found = []
    for index, items in enumerate(bins):
        if not items:
            continue
        found.append(
            CalibrationBinRead(
                low=index / CALIBRATION_BINS,
                high=(index + 1) / CALIBRATION_BINS,
                count=len(items),
                predicted=sum(p for p, _ in items) / len(items),
                actual=sum(1 for _, s in items if s) / len(items),
            )
        )
    return found


def _ece(bins: list[CalibrationBinRead], *, total: int) -> float:
    return sum(item.count / total * abs(item.predicted - item.actual) for item in bins)


def _curve(scored: list[tuple[float, bool, bool]]) -> list[CurvePointRead]:
    """확신 낮은 것부터 넘긴 몫마다 남은 판정의 오류."""
    if not scored:
        return []
    ordered = sorted(scored, key=lambda item: abs(item[0] - 0.5))
    total = len(ordered)
    points = []
    for index in range(CURVE_POINTS):
        share = index * CURVE_STEP
        rest = ordered[round(share * total) :]
        error = sum(1 for _, _, right in rest if not right) / len(rest) if rest else 0.0
        points.append(CurvePointRead(handoff=round(share, 2), error=error))
    return points


def _band(scored: list[tuple[float, bool, bool]], *, low: float, high: float) -> BandRead | None:
    """지금 넘길 범위로 넘기는 몫 · 남은 판정의 오류."""
    if not scored:
        return None
    handed = [item for item in scored if handed_off(item[0], low=low, high=high)]
    rest = [item for item in scored if not handed_off(item[0], low=low, high=high)]
    error = sum(1 for _, _, right in rest if not right) / len(rest) if rest else 0.0
    return BandRead(
        low=low, high=high, handoff=len(handed) / len(scored), error=error, count=len(handed)
    )


async def _rater_agreement(db: AsyncSession, *, dataset_id: int) -> float | None:
    rows = problems.rater_rows(dataset_id).subquery()
    double_rated, agreeing = (
        await db.execute(select(func.count(), func.count().filter(rows.c.agree)))
    ).one()
    if int(double_rated) < problems.MIN_DOUBLE_RATED:
        return None
    return int(agreeing) / int(double_rated)


async def _question_stats(
    db: AsyncSession, *, dataset_id: int, judge: str, analysis_id: int | None
) -> list[QuestionStatRead]:
    """질문마다 채점기 성적. 단계 질문은 판정 모델만 있다(가져온 점수는 과제 성공뿐)."""
    gold = problems.gold_table(dataset_id)
    golds = {
        int(run_id): (str(choice), step, failure)
        for run_id, choice, step, failure in await db.execute(
            select(gold.c.run_id, gold.c.choice, gold.c.step, gold.c.failure).where(
                gold.c.run_id.in_(problems.active_runs(dataset_id))
            )
        )
    }
    stats: list[QuestionStatRead] = []
    pairs = (
        await db.execute(problems.agreement_pairs(dataset_id, judge=judge, analysis_id=analysis_id))
    ).all()
    outcome_judged = len(pairs)
    outcome_matched = sum(1 for row in pairs if row.human == row.judge)
    outcome_flips = [row for row in pairs if row.flipped is not None]
    stats.append(
        QuestionStatRead(
            question=Question.OUTCOME,
            judged=outcome_judged,
            compared=outcome_judged,
            agreement=outcome_matched / outcome_judged if outcome_judged else None,
            flip_rate=(
                sum(1 for row in outcome_flips if row.flipped != row.judge) / len(outcome_flips)
                if outcome_flips
                else None
            ),
            top_tool=None,
            top_tool_count=0,
        )
    )
    if judge != Judge.DECISION_MODEL.value or analysis_id is None:
        return stats
    verdicts = (await db.execute(problems.decision_model_verdicts(dataset_id, analysis_id))).all()
    disagreements: dict[str, list[tuple[int, int]]] = {}
    for question in STEP_QUESTIONS:
        mine = [v for v in verdicts if v.question == question.value]
        compared = matched = 0
        wrong: list[tuple[int, int]] = []
        for v in mine:
            expected = _expected(golds.get(int(v.run_id)), step=v.step, question=question)
            if expected is None:
                continue
            compared += 1
            is_no = v.choice == Choice.NO.value
            if is_no == expected:
                matched += 1
            elif v.step is not None:
                wrong.append((int(v.run_id), int(v.step)))
        disagreements[question.value] = wrong
        flips = [v for v in mine if v.flipped is not None]
        stats.append(
            QuestionStatRead(
                question=question,
                judged=len(mine),
                compared=compared,
                agreement=matched / compared if compared else None,
                flip_rate=(
                    sum(1 for v in flips if v.flipped != v.choice) / len(flips) if flips else None
                ),
                top_tool=None,
                top_tool_count=0,
            )
        )
    tools = await _tool_names(
        db, wanted={item for found in disagreements.values() for item in found}
    )
    for index, stat in enumerate(stats):
        found = disagreements.get(stat.question.value) or []
        counter = Counter(tools[item] for item in found if tools.get(item))
        if counter:
            tool, number = counter.most_common(1)[0]
            stats[index] = stat.model_copy(update={"top_tool": tool, "top_tool_count": number})
    return stats


def _expected(
    gold: tuple[str, int | None, str | None] | None, *, step: int | None, question: Question
) -> bool | None:
    """사람 정답에서 끌어낸 단계 정답: 이 단계 · 질문이 '아니오'(문제)인지. 모르면 None."""
    if gold is None or step is None:
        return None
    choice, failed_step, failure = gold
    if choice == Choice.SUCCESS.value:
        return False
    if failed_step is None:
        return None
    if step < failed_step:
        return False
    if step == failed_step and failure == question.value:
        return True
    return None


async def _tool_names(
    db: AsyncSession, *, wanted: set[tuple[int, int]]
) -> dict[tuple[int, int], str]:
    """(실행, 단계)마다 그 단계가 부른 도구 이름 (갈린 판정의 '자주 틀린 도구')."""
    if not wanted:
        return {}
    run_ids = {run_id for run_id, _ in wanted}
    found: dict[tuple[int, int], str] = {}
    for run_id, run_messages in await db.execute(
        select(Run.id, Run.messages).where(Run.id.in_(run_ids))
    ):
        for key in [item for item in wanted if item[0] == run_id]:
            turn = key[1]
            if turn < len(run_messages):
                calls = run_messages[turn].get("tool_calls") or []
                if calls:
                    found[key] = messages_service.call_name(calls[0])
    return found
