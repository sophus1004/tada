"""워크플로우의 모양과 규칙: LLM이 낸 계획(JSON)을 검사해 워크플로우(spec)로 만들고, 문턱 · 물을 것 · 시험 길을 규칙으로 정한다.

LLM은 정해진 단계 종류 안에서만 고른다(입구 · 다듬기 · 분류 · 갈림 · 바꾸기 · 사람 확인 · 출구).
지어낼 수 없는 값(웹훅 주소)은 비우고 물을 것에 넣는다. 문턱은 LLM이 고르지 않고 버전의 평가셋 문턱 표로 정한다
(목표 자동 정확도를 맞는 가장 낮은 문턱). 그림은 단계 열쇠로 그린다: in → clean → cls → gate → (map → out | review → out2).
"""

from dataclasses import dataclass
from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, ValidationError

# 목표 자동 정확도: 요청이 말하지 않을 때 · 받는 범위
DEFAULT_TARGET = 0.99
MIN_TARGET = 0.5
MAX_TARGET = 0.999

# 다듬기: 기본 · 받는 범위(글자 수)
DEFAULT_MAX_CHARS = 500
MIN_MAX_CHARS = 50
MAX_MAX_CHARS = 20_000

# 시험에 넣는 예시 입력 수
EXAMPLES_MAX = 3

# 워크플로우 이름 · 짧은 글의 최대 길이
NAME_MAX_LENGTH = 200
SHORT_MAX_LENGTH = 500

# 입구 · 출구 종류의 화면 이름
ENTRY_TITLES = {"api": "API 호출", "file": "파일", "schedule": "일정"}
OUTPUT_TITLES = {"response": "응답", "webhook": "웹훅", "file": "파일로"}

# 물을 것의 열쇠
ASK_WEBHOOK = "webhook_url"
ASK_MAP_MISSING = "map_missing"
ASK_MAP_CHECK = "map_check"


class PlanMap(BaseModel):
    """바꾸기 단계: 라벨 → 값 표."""

    model_config = ConfigDict(extra="ignore")

    # 값의 칸 이름(예: team) · 라벨 이름 → 값 · 요청에 값이 없어 LLM이 짐작했는지
    field: str = Field(default="value", min_length=1, max_length=64)
    table: dict[str, str] = Field(default_factory=dict)
    guessed: bool = False


class PlanOutput(BaseModel):
    """출구 하나."""

    model_config = ConfigDict(extra="ignore")

    # 종류 · 웹훅 주소(모르면 None)
    kind: Literal["response", "webhook", "file"] = "response"
    url: str | None = None


class PlanQuestion(BaseModel):
    """사람에게 물을 것 하나."""

    model_config = ConfigDict(extra="ignore")

    # 열쇠 · 물음(짧게)
    key: str = Field(min_length=1, max_length=64)
    question: str = Field(min_length=1, max_length=SHORT_MAX_LENGTH)


class Plan(BaseModel):
    """LLM이 내는 계획(JSON 하나). 모르는 칸은 버린다."""

    model_config = ConfigDict(extra="ignore")

    # 워크플로우 이름 · 한 줄 계획
    name: str = Field(min_length=1, max_length=NAME_MAX_LENGTH)
    summary: str = Field(default="", max_length=SHORT_MAX_LENGTH)

    # 쓸 버전(후보의 id) · 고른 까닭
    model_id: int
    model_why: str = Field(default="", max_length=SHORT_MAX_LENGTH)

    # 입구 · 일정(일정이면)
    entry: Literal["api", "file", "schedule"] = "api"
    schedule: str | None = Field(default=None, max_length=SHORT_MAX_LENGTH)

    # 다듬기: 넘으면 자르는 글자 수
    max_chars: int = Field(default=DEFAULT_MAX_CHARS, ge=MIN_MAX_CHARS, le=MAX_MAX_CHARS)

    # 사람 확인: 둘지 · 목표 자동 정확도(없으면 기본) · 확률과 상관없이 늘 사람이 볼 라벨
    review: bool = True
    target_accuracy: float | None = Field(default=None, ge=MIN_TARGET, le=MAX_TARGET)
    review_labels: list[str] = Field(default_factory=list)

    # 바꾸기 · 출구 · 물을 것 · 시험에 넣을 예시 입력
    map: PlanMap | None = None
    outputs: list[PlanOutput] = Field(default_factory=lambda: [PlanOutput()])
    questions: list[PlanQuestion] = Field(default_factory=list)
    examples: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class Candidate:
    """쓸 수 있는 버전 하나(파일이 있고 라벨 이름이 있는 다 학습한 버전)."""

    # 버전 기록 번호 · 데이터셋 · 버전 번호 · 화면 이름 · 베이스 모델 · 점수 · 라벨 이름 · 평가셋 문턱 표 · 평가셋 수 · 로드됐는지
    id: int
    dataset_id: int
    number: int
    name: str
    base_model: str
    score: float | None
    labels: list[str]
    thresholds: list[dict[str, Any]]
    eval_count: int
    loaded: bool


def read_plan(raw: Any) -> Plan:
    """LLM 답(JSON)을 계획으로 읽는다. 모양이 틀리면 ValueError(까닭)."""
    try:
        return Plan.model_validate(raw)
    except ValidationError as error:
        first = error.errors()[0]
        where = ".".join(str(part) for part in first["loc"])
        raise ValueError(f"{where}: {first['msg']}") from None


def threshold_rows(candidate: Candidate) -> list[dict[str, Any]]:
    """문턱마다 자동 몫 · 자동 정확도(평가셋)."""
    total = max(candidate.eval_count, 1)
    rows = []
    for row in candidate.thresholds:
        auto, correct = int(row["auto"]), int(row["correct"])
        rows.append(
            {
                "th": float(row["th"]),
                "auto": auto,
                "correct": correct,
                "share": round(auto / total, 4),
                "accuracy": round(correct / auto, 4) if auto else None,
            }
        )
    return rows


def pick_threshold(rows: list[dict[str, Any]], target: float) -> float:
    """목표 자동 정확도를 맞는 가장 낮은 문턱. 맞는 문턱이 없으면 가장 높은 문턱(표가 없으면 0.9)."""
    for row in rows:
        if row["auto"] and row["accuracy"] is not None and row["accuracy"] >= target:
            return float(row["th"])
    return float(rows[-1]["th"]) if rows else 0.9


def build_spec(
    plan: Plan, candidate: Candidate, *, threshold: float, target: float
) -> dict[str, Any]:
    """계획 · 버전 · 문턱으로 워크플로우를 만든다(단계 열쇠는 그림의 자리)."""
    rows = threshold_rows(candidate)
    chosen = next((row for row in rows if row["th"] == threshold), None)
    labels = set(candidate.labels)
    review_labels = [label for label in plan.review_labels if label in labels]
    steps: list[dict[str, Any]] = [
        {
            "key": "in",
            "kind": "entry",
            "entry": plan.entry,
            "title": ENTRY_TITLES[plan.entry],
            "facts": {
                "api": "POST · text",
                "file": "csv · 줄마다",
                "schedule": plan.schedule or "일정",
            }[plan.entry],
        },
        {
            "key": "clean",
            "kind": "clean",
            "title": "공백 · 길이",
            "facts": f"{plan.max_chars:,}자 넘으면 자름",
            "max_chars": plan.max_chars,
        },
        {
            "key": "cls",
            "kind": "classify",
            "title": candidate.name,
            "facts": f"{candidate.base_model.split('/')[-1]} · F1 {candidate.score or 0:.3f} · 버전 고정",
            "model_id": candidate.id,
        },
    ]
    if plan.review:
        title = f"확률 ≥ {threshold:.2f}" + (
            " · " + " · ".join(review_labels) + " 늘 확인" if review_labels else ""
        )
        share = chosen["share"] if chosen else None
        facts = (
            f"평가셋 자동 {share * 100:.1f}% · 확인 {(1 - share) * 100:.1f}%"
            if share is not None
            else "문턱 표 없음"
        )
        steps.append(
            {
                "key": "gate",
                "kind": "gate",
                "title": title,
                "facts": facts,
                "threshold": threshold,
                "target": target,
                "review_labels": review_labels,
            }
        )
    if plan.map is not None and plan.map.table:
        table = {label: value for label, value in plan.map.table.items() if label in labels}
        steps.append(
            {
                "key": "map",
                "kind": "map",
                "title": f"라벨 → {plan.map.field}",
                "facts": f"{len(table)} → {len(set(table.values()))}",
                "field": plan.map.field,
                "table": table,
                "guessed": plan.map.guessed,
            }
        )
    output = plan.outputs[0] if plan.outputs else PlanOutput()
    steps.append(
        {
            "key": "out",
            "kind": output.kind,
            "title": OUTPUT_TITLES[output.kind]
            + (f" · {plan.map.field}" if plan.map and output.kind == "webhook" else ""),
            "facts": output.url if output.kind == "webhook" and output.url else "label · prob",
            "url": output.url,
        }
    )
    if plan.review:
        steps.append({"key": "review", "kind": "review", "title": "확인 큐", "facts": "문턱 아래"})
        steps.append(
            {
                "key": "out2",
                "kind": "response" if plan.entry == "api" else "file",
                "title": "응답 · 확인 중" if plan.entry == "api" else "파일 · 확인 칸",
                "facts": "review_id",
            }
        )
    return {
        "name": plan.name,
        "summary": plan.summary,
        "model": {
            "id": candidate.id,
            "dataset_id": candidate.dataset_id,
            "number": candidate.number,
            "name": candidate.name,
            "base_model": candidate.base_model,
            "score": candidate.score,
            "labels": candidate.labels,
        },
        "steps": steps,
    }


def questions_of(plan: Plan, spec: dict[str, Any]) -> list[dict[str, str]]:
    """사람에게 물을 것: 규칙(웹훅 주소 없음 · 값 없는 라벨 · 짐작한 표) + LLM이 낸 물음(열쇠가 겹치면 한 번)."""
    asked: dict[str, str] = {}
    steps = {step["key"]: step for step in spec["steps"]}
    out = steps.get("out", {})
    if out.get("kind") == "webhook" and not is_web_url(out.get("url")):
        asked[ASK_WEBHOOK] = "웹훅 주소"
    mapping = steps.get("map")
    if mapping is not None:
        missing = [label for label in spec["model"]["labels"] if label not in mapping["table"]]
        if missing:
            asked[ASK_MAP_MISSING] = "값이 없는 라벨 · " + " · ".join(missing)
        elif mapping.get("guessed"):
            asked[ASK_MAP_CHECK] = f"{mapping['field']} 표가 맞나?"
    for question in plan.questions:
        asked.setdefault(question.key, question.question)
    return [{"key": key, "question": text} for key, text in asked.items()]


def is_web_url(value: Any) -> bool:
    """http · https 주소인지."""
    if not isinstance(value, str) or not value:
        return False
    parsed = urlparse(value)
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


def trace(spec: dict[str, Any], labels: list[tuple[str, float]]) -> dict[str, Any]:
    """예측 하나(라벨 · 확률, 높은 것부터)가 워크플로우를 지나는 길: 자동 · 사람 확인과 출구 값."""
    steps = {step["key"]: step for step in spec["steps"]}
    label, prob = labels[0]
    gate = steps.get("gate")
    is_review = gate is not None and (
        prob < gate["threshold"] or label in gate.get("review_labels", [])
    )
    mapping = steps.get("map")
    value = mapping["table"].get(label) if mapping and not is_review else None
    return {
        "label": label,
        "prob": round(prob, 4),
        "route": "review" if is_review else "auto",
        "value": value,
        "path": [
            "in",
            "clean",
            "cls",
            *(["gate"] if gate else []),
            *(["review", "out2"] if is_review else [*(["map"] if mapping else []), "out"]),
        ],
    }


def changed_steps(before: dict[str, Any], after: dict[str, Any]) -> list[str]:
    """두 워크플로우에서 바뀐 단계 열쇠(더하거나 뺀 단계 포함)."""
    old = {step["key"]: step for step in before.get("steps", [])}
    new = {step["key"]: step for step in after.get("steps", [])}
    keys = list(dict.fromkeys([*old, *new]))
    return [key for key in keys if old.get(key) != new.get(key)]
