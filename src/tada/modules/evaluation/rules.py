"""평가 검사 규칙: 검사 이름 · 단계 · 등급 규칙, 실행을 넣을 때 한 번 재는 규칙 표시(도구 호출 형식).

검사는 두 갈래다.
- 1 시험지: 과제 · 실행 · 사람 정답이 평가셋으로 쓸 만한지(겹친 과제 · 같은 과제 · 도구 호출 형식 · 사람 판정 의심 ·
  판정 전 실행 · 실패 유형 쏠림 · 너무 쉬운 과제). 심각이 남으면 내보내기를 막는다.
- 2 채점: 채점기(판정 모델 · 가져온 점수)를 믿어도 되는지 재는 지표(사람과 일치 · 순서 뒤집힘 · 긴 답 편향 · 사람끼리 일치)와,
  채점기 학습 데이터의 빈 곳(정답 없는 어려운 판정 · 실패 예 부족). 지표는 채점기를 다시 학습해야 바뀌므로
  흐름의 '지금 단계'를 붙잡지 않고 내보내기를 막지 않는다(종합 상태에는 든다).
규칙은 모양만 본다(분야를 가정하지 않는다). 뜻을 봐야 하는 판정은 판정 모델 · LLM · 사람이 한다(CHECKS의 who).
"""

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal

from tada.system import messages as messages_service


class CheckKey(StrEnum):
    """검사 이름. 진단의 줄 · 검토 큐 · 데이터 탭의 문제 거르기가 같이 쓴다."""

    # 1 시험지
    CONTAMINATED = "contaminated"
    DUPLICATE = "duplicate"
    TOOL_FORMAT = "tool_format"
    GOLD_SUSPECT = "gold_suspect"
    UNJUDGED = "unjudged"
    FAILURE_SKEW = "failure_skew"
    TOO_EASY = "too_easy"
    # 2 채점
    AGREEMENT = "agreement"
    ORDER_FLIP = "order_flip"
    LENGTH_BIAS = "length_bias"
    RATER_AGREEMENT = "rater_agreement"
    UNLABELED_HARD = "unlabeled_hard"
    FAILURE_EXAMPLES = "failure_examples"


# 등급 매기는 방식
# any = 하나라도 있으면 심각, warn_any = 하나라도 있으면 주의, rate = 비율(good_max 미만 통과 · warn_max 미만 주의 · 그 위 심각),
# share = 몫이 good_max 이상이면 주의(심각 없음), floor = 높을수록 좋은 비율(good_max 이상 통과 · warn_max 이상 주의 · 그 아래 심각)
GradeKind = Literal["any", "warn_any", "rate", "share", "floor"]

# 고치는 쪽: rule(규칙) · decision_model · llm · human(사람). 화면이 '찾기 → 고치기'로 보인다.
Who = Literal["rule", "decision_model", "llm", "human"]

# 재는 데 필요한 것: rule(가져올 때 잼) · analysis(분석) · reference(분석 + 대조할 학습 데이터) · decision_model(분석의 판정 모델 판정)
# · judge(채점기 판정: 판정 모델 또는 가져온 점수) · gold(사람 정답) · llm(에이전트의 LLM 판정)
Needs = Literal["rule", "analysis", "reference", "decision_model", "judge", "gold", "llm"]

# 검사의 단위: task(과제) · run(실행) · type(실패 유형)
Unit = Literal["task", "run", "type"]


@dataclass(frozen=True)
class CheckSpec:
    """검사 하나의 단계 · 등급 규칙 · 단위 · 검토 결정."""

    # 흐름 단계: 1 시험지 · 2 채점
    stage: int

    # 등급 매기는 방식과 경계 (비율)
    kind: GradeKind
    good_max: float = 0.0
    warn_max: float = 0.0

    # 고치는 쪽
    who: tuple[Who, ...] = ("rule",)

    # 검토에서 고를 수 있는 과제 결정 (실행 검사는 사람 판정을 적는다). 앞의 것이 규칙이 권하는 것이다.
    actions: tuple[str, ...] = ()

    # 재는 데 필요한 것
    needs: Needs = "rule"

    # 단위
    unit: Unit = "run"

    # 채점기를 재는 지표인지 (지금 단계를 붙잡지 않고 내보내기를 막지 않는다)
    metric: bool = False


# 검사마다의 규칙. 경계의 까닭은 docs/reports/evaluation.md에 적는다.
CHECKS: dict[CheckKey, CheckSpec] = {
    # 학습 데이터에 든 과제로 재면 외운 것을 잰다(점수 부풀림). 하나라도 있으면 심각.
    CheckKey.CONTAMINATED: CheckSpec(
        stage=1, kind="any", actions=("exclude", "keep"), needs="reference", unit="task"
    ),
    # 같은 과제가 여럿이면 한 문제가 점수에 여러 번 든다.
    CheckKey.DUPLICATE: CheckSpec(stage=1, kind="warn_any", actions=("merge", "keep"), unit="task"),
    # 형식이 틀린 호출은 채점 전에 실패다(정답을 규칙으로 적는다).
    CheckKey.TOOL_FORMAT: CheckSpec(stage=1, kind="warn_any"),
    # LLM이 두 순서 모두 사람 정답과 다르게 본 실행. 사람이 다시 본다.
    CheckKey.GOLD_SUSPECT: CheckSpec(stage=1, kind="warn_any", who=("llm", "human"), needs="llm"),
    # 사람 정답이 없는 실행은 평가셋에 들지 않는다. 전부 없으면 평가셋이 없다(심각).
    CheckKey.UNJUDGED: CheckSpec(stage=1, kind="rate", good_max=0.05, warn_max=1.0, who=("human",)),
    # 실패가 한 유형에 몰리면 다른 실패를 잴 수 없다.
    CheckKey.FAILURE_SKEW: CheckSpec(
        stage=1, kind="share", good_max=0.40, who=("human",), needs="gold"
    ),
    # 모든 실행이 성공하는 과제가 많으면 모델 사이를 가르지 못한다.
    CheckKey.TOO_EASY: CheckSpec(
        stage=1, kind="share", good_max=0.30, who=("human",), needs="gold", unit="task"
    ),
    # 2 채점 (지표)
    CheckKey.AGREEMENT: CheckSpec(
        stage=2,
        kind="floor",
        good_max=0.85,
        warn_max=0.70,
        who=("decision_model", "human"),
        needs="judge",
        metric=True,
    ),
    CheckKey.ORDER_FLIP: CheckSpec(
        stage=2,
        kind="rate",
        good_max=0.05,
        warn_max=0.10,
        who=("decision_model",),
        needs="decision_model",
        metric=True,
    ),
    # 긴 답에서 채점기의 성공률이 사람보다 이만큼(%p) 높으면 길이에 끌린 것이다.
    CheckKey.LENGTH_BIAS: CheckSpec(
        stage=2,
        kind="share",
        good_max=0.15,
        who=("decision_model", "human"),
        needs="judge",
        metric=True,
    ),
    CheckKey.RATER_AGREEMENT: CheckSpec(
        stage=2,
        kind="floor",
        good_max=0.80,
        warn_max=0.60,
        who=("human",),
        needs="gold",
        metric=True,
    ),
    # 2 채점 (채점기 학습 데이터)
    CheckKey.UNLABELED_HARD: CheckSpec(
        stage=2, kind="warn_any", who=("decision_model", "llm"), needs="decision_model"
    ),
    CheckKey.FAILURE_EXAMPLES: CheckSpec(
        stage=2, kind="warn_any", who=("rule", "llm"), needs="gold", unit="type"
    ),
}


def grade_of(key: CheckKey, *, count: int, total: int, rate: float | None = None) -> str:
    """검사의 등급 (good · warn · bad). rate를 주면(지표 · 몫) 그것으로, 아니면 count / total로 잰다."""
    spec = CHECKS[key]
    if spec.kind == "any":
        return "bad" if count else "good"
    if spec.kind == "warn_any":
        return "warn" if count else "good"
    value = rate if rate is not None else (count / total if total else 0.0)
    if spec.kind == "share":
        return "warn" if value >= spec.good_max else "good"
    if spec.kind == "floor":
        if value >= spec.good_max:
            return "good"
        return "warn" if value >= spec.warn_max else "bad"
    if value < spec.good_max or count == 0:
        return "good"
    return "warn" if value < spec.warn_max else "bad"


# ---------- 넣을 때 재기 ----------


def measure(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> dict[str, Any]:
    """실행 하나를 재 규칙 표시를 돌려준다. {검사: [{"turn": 메시지 자리}]} (문제가 없으면 빈 사전).

    도구 호출 형식: 역할 순서가 깨졌거나(자리 없음) 호출 · 결과의 짝 · 인자가 도구 정의와 맞지 않는 메시지.
    """
    turns: list[int | None] = []
    if not messages_service.is_well_formed(messages):
        turns.append(None)
    turns += messages_service.tool_problems(messages, tools)
    if not turns:
        return {}
    return {CheckKey.TOOL_FORMAT.value: [{"turn": turn} for turn in turns]}


def answer_length(messages: list[dict[str, Any]]) -> int:
    """마지막 답의 글자 수. 마지막 메시지가 도구를 부르지 않은 응답이 아니면 0."""
    if not messages:
        return 0
    last = messages[-1]
    if last["role"] != messages_service.ASSISTANT or last.get("tool_calls"):
        return 0
    return len(str(last.get("content") or ""))
