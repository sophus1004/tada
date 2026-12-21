"""에이전트가 끝난 뒤 남은 것 (평가): 지금 진단으로 검사마다 한 줄(LeftItem)을 만든다. 저장하지 않는다.

사람이 직접 고치면(검토 결정) 줄이 줄거나 사라진다. 묶음과 AI로 고치면 하는 일:
- ai: 규칙으로 되는 것(겹친 과제 빼기 · 같은 과제 합치기 · 도구 호출 형식 실패 표시), LLM이 두 순서로 정답 만들기
  (정답 없는 어려운 판정), 한 곳만 바꾼 실패 만들기(실패 예 부족: 유형마다 만들 수를 사람이 고친다).
- blocked: AI로 못 고침. 사람 정답이 필요하거나(판정 전 · 사람 판정 의심 · 사람끼리 일치), 과제를 더해야 하거나
  (실패 유형 쏠림 · 너무 쉬운 과제), 채점기를 다시 학습해야 바뀌는 지표(사람과 일치 · 순서 뒤집힘 · 긴 답 편향)다.
  사람 정답은 AI가 대신 적지 않는다(시험지의 정답을 AI가 정하면 AI를 AI로 재게 된다).
"""

from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncSession

from tada.modules.evaluation import overview as overview_service
from tada.modules.evaluation import problems
from tada.modules.evaluation.overview import TRAINABLE_FAILURES, check_value
from tada.modules.evaluation.rules import CheckKey
from tada.modules.evaluation.schemas import CheckRead
from tada.modules.evaluation.steps import QUESTION_NAMES
from tada.system.agent import LEFT_AI, LEFT_BLOCKED, LeftAdd, LeftItem

# 검사 이름 (진단 · 검토 화면과 같은 낱말)
CHECK_NAMES: dict[CheckKey, str] = {
    CheckKey.CONTAMINATED: "학습 데이터와 겹친 과제",
    CheckKey.DUPLICATE: "같은 과제",
    CheckKey.TOOL_FORMAT: "도구 호출 형식",
    CheckKey.GOLD_SUSPECT: "사람 판정 의심",
    CheckKey.UNJUDGED: "판정 전 실행",
    CheckKey.FAILURE_SKEW: "실패 유형 쏠림",
    CheckKey.TOO_EASY: "너무 쉬운 과제",
    CheckKey.AGREEMENT: "채점기 ↔ 사람 일치",
    CheckKey.ORDER_FLIP: "순서 바꾸면 뒤집힘",
    CheckKey.LENGTH_BIAS: "긴 답 편향",
    CheckKey.RATER_AGREEMENT: "사람끼리 일치",
    CheckKey.UNLABELED_HARD: "정답 없는 어려운 판정",
    CheckKey.FAILURE_EXAMPLES: "실패 예 부족",
}

# AI로 고치기 한 번에 LLM이 정답을 만드는 최대 판정 수 · 만드는 최대 실패 수
MAX_HARD_PER_FIX = 120
MAX_SYNTH_PER_FIX = 200

# 어림 토큰: LLM 판정 한 건(두 순서) · LLM이 만든 실패 한 건
JUDGE_TOKENS_EACH = 500
SYNTH_TOKENS_EACH = 700


@dataclass(frozen=True)
class FixSpec:
    """검사 하나를 AI로 고치는 방법."""

    # 묶음: ai · blocked
    group: str

    # 고치는 방법: exclude · merge · fail (규칙) · hard (LLM 두 순서 정답) · synth (실패 만들기) · none
    how: str

    # 화면에 보일 하는 일 (blocked면 사람이 할 일)
    text: str


# 검사마다 고치는 방법. 순서가 AI로 고치기의 순서다(에이전트 흐름과 같다: 시험지 → 채점).
FIX_SPECS: dict[str, FixSpec] = {
    CheckKey.CONTAMINATED: FixSpec(LEFT_AI, "exclude", "평가에서 빼기 · 규칙"),
    CheckKey.DUPLICATE: FixSpec(LEFT_AI, "merge", "하나로 합치기 · 규칙"),
    CheckKey.TOOL_FORMAT: FixSpec(LEFT_AI, "fail", "실패로 표시 · 규칙"),
    CheckKey.GOLD_SUSPECT: FixSpec(LEFT_BLOCKED, "none", "검토에서 사람이 다시 판정"),
    CheckKey.UNJUDGED: FixSpec(LEFT_BLOCKED, "none", "검토에서 사람이 판정"),
    CheckKey.FAILURE_SKEW: FixSpec(LEFT_BLOCKED, "none", "다른 실패가 나오는 과제 더하기"),
    CheckKey.TOO_EASY: FixSpec(LEFT_BLOCKED, "none", "어려운 과제 더하기"),
    CheckKey.UNLABELED_HARD: FixSpec(LEFT_AI, "hard", "LLM이 두 순서로 정답 만들기"),
    CheckKey.FAILURE_EXAMPLES: FixSpec(
        LEFT_AI, "synth", "한 곳만 바꾼 실패 만들기 · 채점기 학습용"
    ),
    CheckKey.AGREEMENT: FixSpec(LEFT_BLOCKED, "none", "채점기 학습 데이터로 다시 학습"),
    CheckKey.ORDER_FLIP: FixSpec(LEFT_BLOCKED, "none", "채점기 학습 데이터로 다시 학습"),
    CheckKey.LENGTH_BIAS: FixSpec(LEFT_BLOCKED, "none", "긴 답의 실패 예 더하기 · 다시 학습"),
    CheckKey.RATER_AGREEMENT: FixSpec(LEFT_BLOCKED, "none", "기준 고치기 · 갈린 판정 합의"),
}

# AI로 고치기의 순서
FIX_ORDER = list(FIX_SPECS)


def ordered(keys: list[str]) -> list[str]:
    """고른 검사들을 흐름 순서로."""
    order = {str(key): index for index, key in enumerate(FIX_ORDER)}
    return sorted(keys, key=lambda key: order.get(key, len(order)))


async def left_items(db: AsyncSession, *, dataset_id: int) -> list[LeftItem]:
    """지금 진단에서 통과하지 못한 검사마다 한 줄 (흐름 순서)."""
    overview = await overview_service.get_overview(db, dataset_id=dataset_id)
    by_key = {check.key: check for check in overview.checks}
    items = []
    for key in FIX_ORDER:
        check = by_key.get(CheckKey(key))
        if check is None or check.grade == "good":
            continue
        adds = []
        if key == CheckKey.FAILURE_EXAMPLES:
            adds = await failure_adds(db, dataset_id=dataset_id)
        items.append(_item(check, FIX_SPECS[key], adds=adds))
    return items


async def failure_adds(db: AsyncSession, *, dataset_id: int) -> list[LeftAdd]:
    """실패 예 부족의 더할 수 칸: 유형마다 지금 수 · 모자란 수(만들 수) · 상한."""
    examples = await problems.failure_examples(db, dataset_id=dataset_id)
    adds = []
    for question in TRAINABLE_FAILURES:
        have = examples.get(question.value, 0)
        need = max(problems.MIN_FAILURE_EXAMPLES - have, 0)
        if need:
            adds.append(
                LeftAdd(
                    key=question.value,
                    name=QUESTION_NAMES[question],
                    now=have,
                    add=need,
                    max=MAX_SYNTH_PER_FIX,
                )
            )
    return adds


def _item(check: CheckRead, spec: FixSpec, *, adds: list[LeftAdd]) -> LeftItem:
    count = check.count
    tokens = 0
    sub = ""
    if spec.how == "hard":
        tokens = min(count, MAX_HARD_PER_FIX) * JUDGE_TOKENS_EACH
        sub = f"한 번에 {MAX_HARD_PER_FIX}건" if count > MAX_HARD_PER_FIX else ""
    elif spec.how == "synth":
        tokens = sum(add.add for add in adds) * SYNTH_TOKENS_EACH // 2
        sub = check.detail
    is_rate = check.kind in ("floor", "share") or check.metric
    return LeftItem(
        key=check.key.value,
        name=CHECK_NAMES[check.key],
        value=str(round(check.rate * 100)) if is_rate else f"{count:,}",
        unit="%" if is_rate else ("유형" if check.unit == "type" else "건"),
        sub=sub,
        grade=check.grade,
        group=spec.group,
        how="" if spec.group == LEFT_BLOCKED else spec.text,
        tokens=tokens,
        action=spec.text if spec.group == LEFT_BLOCKED else "",
        view_problem=check.key.value,
        adds=adds,
        adds_note="유형마다 만들 수 · 채점기 학습에만 씀" if adds else "",
    )


def value_of(check: CheckRead) -> str:
    """보고 · 문 · 허락 카드의 값 글."""
    return check_value(check)
