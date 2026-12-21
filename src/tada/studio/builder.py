"""워크플로우 만들기(작업 ("studio", "build") 하나 = 버전 하나): 요청을 LLM이 읽고 짜고, 규칙이 검사 · 계산한다.

단계: 0 계획 · 1 버전 고르기 · 2 단계 짜기(모양 검사) — LLM 한 번(계획 JSON, 모양이 틀리면 까닭을 주고 한 번 더)
     3 문턱(규칙: 버전의 평가셋 문턱 표로 목표 정확도를 맞는 가장 낮은 문턱)
     4 시험(버전이 로드되어 있으면 LLM이 쓴 예시 입력을 로드한 버전으로 예측해 길을 그린다, 언로드되어 있으면 건너뜀)
     5 물어볼 것(규칙: 웹훅 주소 없음 · 값 없는 라벨 · 짐작한 표 + LLM의 물음) — 있으면 버전은 '묻는 중'
     6 보고(LLM 한 번: 배포해도 되나 · 무엇을 하면 나아지나, 두 줄)
고치기 · 답하기는 앞 버전의 워크플로우와 요청 기록을 함께 주고 같은 길을 다시 돈다(바뀐 단계를 보고에 적는다).
단계마다 커밋해 화면이 1초마다 읽는다. 실패하면 버전을 같은 문장으로 실패로 두고 작업도 실패로 끝낸다.
"""

import json
import time
from datetime import UTC, datetime
from typing import Any

import httpx
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from tada.studio import spec as spec_rules
from tada.studio.models import Flow, FlowRequestKind, FlowVersion, FlowVersionStatus
from tada.system import connections, llm, serving
from tada.system.agent import parse_json_object
from tada.system.config import get_settings
from tada.system.exceptions import AppError, ExternalServiceError
from tada.system.models import ConnectionRole, Dataset, TrainedModel, TrainingStatus

# LLM 한 번에 받는 최대 토큰: 계획(JSON) · 보고(두 줄)
PLAN_MAX_TOKENS = 2_000
REPORT_MAX_TOKENS = 400

# 버전 후보를 이만큼만 LLM에 보인다(점수가 높은 것부터)
CANDIDATES_MAX = 20

NO_LLM_MESSAGE = "LLM 연결이 없습니다. TADA의 설정 › 시스템 모델에서 LLM을 등록하세요."
NO_CANDIDATE_MESSAGE = (
    "쓸 수 있는 버전이 없습니다 · TADA에서 학습한 버전(파일 · 라벨 이름이 있는 버전)이 필요합니다."
)
BAD_PLAN_MESSAGE = "LLM이 정해진 모양의 워크플로우를 내지 못했습니다 · {detail}"

PLAN_SYSTEM = """너는 TADA Studio의 워크플로우 설계자다. 사람의 요청을 읽고, 버전 후보 가운데 하나와 정해진 단계로 워크플로우를 JSON 하나로 짠다.
규칙:
- 버전은 후보 목록의 id만 고른다. 라벨이 요청의 분류 대상과 맞는 버전을, 여럿이면 점수가 높은 버전을 고른다.
- 단계는 입구(entry: api · file · schedule) · 다듬기(max_chars) · 분류 · 사람 확인(review, review_labels) · 바꾸기(map: 라벨 → 값 표) · 출구(outputs: response · webhook · file)뿐이다.
- map.table의 열쇠는 고른 버전의 라벨 이름 그대로 쓴다. 요청에 값이 없으면 라벨에 맞게 짐작하고 guessed를 true로 둔다.
- 웹훅 주소 · 키처럼 요청과 답에 없는 값은 지어내지 않는다. url을 null로 두고 questions에 짧게 묻는다.
- target_accuracy: 요청이 자동 처리의 정확도를 말하면 그 값(0.5~0.999), '거의 틀리지 않게'처럼 말하면 0.99, 말이 없으면 null.
- examples: 이 워크플로우가 받을 법한 입력 문장 3개(서로 다른 라벨, 하나는 둘 사이에서 헷갈리는 것).
- name: '입력 → 결과' 모양의 짧은 이름. summary: 한 줄 계획.
- 지금 워크플로우와 고치기 요청이 주어지면, 요청한 곳만 바꾼 전체 계획을 다시 낸다.
JSON 모양:
{"name": "...", "summary": "...", "model_id": 0, "model_why": "...", "entry": "api", "schedule": null, "max_chars": 500,
 "review": true, "target_accuracy": null, "review_labels": [], "map": {"field": "team", "table": {"라벨": "값"}, "guessed": true},
 "outputs": [{"kind": "webhook", "url": null}], "questions": [{"key": "webhook_url", "question": "웹훅 주소"}], "examples": ["...", "...", "..."]}
JSON 하나만 답한다."""

REPORT_SYSTEM = """너는 TADA Studio의 워크플로우 보고자다. 규칙이 잰 사실을 읽고 보고를 두 줄로 쓴다.
ready: '배포해도 되나?'에 대한 답 한 문장(목표를 맞는지 · 남은 위험).
improve: '무엇을 하면 나아지나?'에 대한 답 한 문장(문턱으로 못 막는 것은 학습 데이터 보강 등).
사실에 없는 숫자를 지어내지 않는다. JSON 하나만 답한다: {"ready": "...", "improve": "..."}"""


class Builder:
    """버전 하나를 만드는 한 번. 단계마다 버전에 적고 커밋한다."""

    def __init__(
        self,
        db: AsyncSession,
        *,
        version: FlowVersion,
        llm_transport: httpx.AsyncBaseTransport | None,
        model_transport: httpx.AsyncBaseTransport | None,
    ) -> None:
        self.db = db
        self.version = version
        self.llm_transport = llm_transport
        self.model_transport = model_transport
        self.started = time.monotonic()
        self.tokens = 0
        self.steps: list[dict[str, Any]] = []

    # ----- 단계 줄 -----

    async def step(
        self, key: str, title: str, *, status: str = "running", facts: str = ""
    ) -> dict[str, Any]:
        row = {"key": key, "title": title, "status": status, "facts": facts, "say": []}
        self.steps.append(row)
        await self.save()
        return row

    async def done(self, row: dict[str, Any], *, facts: str = "", status: str = "done") -> None:
        row["status"] = status
        if facts:
            row["facts"] = facts
        await self.save()

    async def save(self) -> None:
        self.version.steps = [dict(row, say=list(row["say"])) for row in self.steps]
        self.version.tokens = self.tokens
        await self.db.commit()

    # ----- LLM -----

    async def ask(self, connection: Any, *, system: str, user: str, max_tokens: int) -> Any:
        reply = await llm.chat(
            connection,
            messages=[
                llm.ChatMessage(role="system", content=system),
                llm.ChatMessage(role="user", content=user),
            ],
            tools=[],
            max_tokens=max_tokens,
            transport=self.llm_transport,
        )
        self.tokens += reply.input_tokens + reply.output_tokens
        return parse_json_object(reply.content)

    # ----- 흐름 -----

    async def run(self) -> None:
        connection = await connections.get_connection(self.db, role=ConnectionRole.LLM)
        if connection is None:
            raise ExternalServiceError(NO_LLM_MESSAGE)
        candidates = await list_candidates(self.db)
        if not candidates:
            raise ExternalServiceError(NO_CANDIDATE_MESSAGE)
        previous = await previous_version(self.db, version=self.version)
        history = await request_history(self.db, version=self.version)

        plan_row = await self.step("plan", "계획")
        plan = await self.plan(
            connection, candidates=candidates, previous=previous, history=history
        )
        plan_row["say"].append({"q": "무엇을 만드나?", "a": plan.summary or plan.name})
        await self.done(plan_row)

        pick_row = await self.step("model", "버전 고르기")
        candidate = next((item for item in candidates if item.id == plan.model_id), None)
        if candidate is None:
            candidate = candidates[0]
            pick_row["say"].append(
                {
                    "q": "어떤 버전을 쓰나?",
                    "a": f"{candidate.name} · LLM이 고른 버전이 후보에 없어 점수가 가장 높은 버전",
                }
            )
        else:
            pick_row["say"].append(
                {"q": "어떤 버전을 쓰나?", "a": f"{candidate.name} · {plan.model_why}".rstrip(" ·")}
            )
        await self.done(
            pick_row, facts=f"{candidate.base_model.split('/')[-1]} · F1 {candidate.score or 0:.3f}"
        )

        target = plan.target_accuracy or spec_rules.DEFAULT_TARGET
        rows = spec_rules.threshold_rows(candidate)
        threshold = spec_rules.pick_threshold(rows, target)
        shape_row = await self.step("shape", "단계 짜기")
        built = spec_rules.build_spec(plan, candidate, threshold=threshold, target=target)
        await self.done(shape_row, facts=f"단계 {len(built['steps'])} · 모양 검사 통과")

        threshold_row = await self.step("threshold", "문턱")
        chosen = next((row for row in rows if row["th"] == threshold), None)
        if plan.review and chosen is not None:
            share = chosen["share"] * 100
            accuracy = (chosen["accuracy"] or 0) * 100
            facts = f"목표 자동 정확도 ≥ {target * 100:.0f}% · {threshold:.2f} · 평가셋 자동 {share:.1f}% · 정확도 {accuracy:.1f}%"
        else:
            facts = "사람 확인 없음" if not plan.review else "문턱 표 없음 · 0.90"
        await self.done(threshold_row, facts=facts)

        tests = await self.test(built, candidate, examples=plan.examples)

        questions = spec_rules.questions_of(plan, built)
        if questions:
            ask_row = await self.step(
                "ask", "물어볼 것", status="ask", facts=f"{len(questions)} · 답 기다림"
            )
            await self.done(ask_row, status="ask")

        report_row = await self.step("report", "보고")
        report = {
            "target": target,
            "threshold": threshold,
            "thresholds": rows,
            "tests": tests,
            "questions": questions,
            "checks": checks_of(built, candidate),
            "changed": spec_rules.changed_steps(previous.spec, built)
            if previous is not None
            else [],
        }
        lines = await self.ask(
            connection,
            system=REPORT_SYSTEM,
            user=json.dumps(report_facts(built, report), ensure_ascii=False),
            max_tokens=REPORT_MAX_TOKENS,
        )
        say = []
        if isinstance(lines, dict):
            if lines.get("ready"):
                say.append({"q": "배포해도 되나?", "a": str(lines["ready"])})
            if lines.get("improve"):
                say.append({"q": "무엇을 하면 나아지나?", "a": str(lines["improve"])})
        report_row["say"] = say
        report["say"] = say
        report["seconds"] = round(time.monotonic() - self.started, 1)
        await self.done(report_row)

        flow = await self.db.get(Flow, self.version.flow_id)
        if flow is not None:
            flow.name = plan.name
        self.version.spec = built
        self.version.report = report
        self.version.status = (
            FlowVersionStatus.ASKING if questions else FlowVersionStatus.READY
        ).value
        self.version.finished_at = datetime.now(UTC)
        await self.save()

    async def plan(
        self,
        connection: Any,
        *,
        candidates: list[spec_rules.Candidate],
        previous: FlowVersion | None,
        history: list[FlowVersion],
    ) -> spec_rules.Plan:
        """LLM에 계획을 묻는다. 모양이 틀리면 까닭을 주고 한 번 더 묻는다."""
        user = plan_prompt(self.version, candidates=candidates, previous=previous, history=history)
        raw = await self.ask(connection, system=PLAN_SYSTEM, user=user, max_tokens=PLAN_MAX_TOKENS)
        try:
            return spec_rules.read_plan(raw)
        except ValueError as error:
            retry = f"{user}\n\n앞의 답이 모양에 맞지 않았다({error}). 정해진 JSON 모양으로 다시 답한다."
            raw = await self.ask(
                connection, system=PLAN_SYSTEM, user=retry, max_tokens=PLAN_MAX_TOKENS
            )
            try:
                return spec_rules.read_plan(raw)
            except ValueError as again:
                raise ExternalServiceError(BAD_PLAN_MESSAGE.format(detail=again)) from None

    async def test(
        self, built: dict[str, Any], candidate: spec_rules.Candidate, *, examples: list[str]
    ) -> dict[str, Any]:
        """버전이 로드되어 있으면 예시 입력을 로드한 버전으로 예측해 길을 그린다. 언로드되어 있거나 예시가 없으면 건너뛴다."""
        texts = [text.strip() for text in examples if text.strip()][: spec_rules.EXAMPLES_MAX]
        row = await self.step("test", "시험")
        if not candidate.loaded or not texts:
            why = "버전이 언로드됨 · 로드하면 시험" if not candidate.loaded else "예시 없음"
            await self.done(row, facts=why, status="skipped")
            return {"skipped": why, "rows": []}
        try:
            result = await serving.predict(
                self.db,
                settings=get_settings(),
                dataset_id=candidate.dataset_id,
                number=candidate.number,
                texts=texts,
                transport=self.model_transport,
            )
        except AppError as error:
            await self.done(row, facts=f"시험 못 함 · {error}", status="skipped")
            return {"skipped": str(error), "rows": []}
        rows = []
        for prediction in result.rows:
            labels = [(name, prob) for name, _logit, prob in prediction.labels]
            rows.append(
                {"text": prediction.text, "cut": prediction.cut, **spec_rules.trace(built, labels)}
            )
        auto = sum(1 for item in rows if item["route"] == "auto")
        await self.done(
            row,
            facts=f"예시 {len(rows)} · 자동 {auto} · 확인 {len(rows) - auto} · {result.ms:.0f}ms",
        )
        return {"skipped": None, "rows": rows, "ms": result.ms}


# ---------- 읽기 ----------


async def list_candidates(db: AsyncSession) -> list[spec_rules.Candidate]:
    """쓸 수 있는 버전: 다 학습했고 파일과 라벨 이름이 있는 버전(점수가 높은 것부터, 상한까지)."""
    settings = get_settings()
    loaded = await serving.loaded_model_ids(db)
    rows = await db.execute(
        select(TrainedModel, Dataset.name)
        .join(Dataset, Dataset.id == TrainedModel.dataset_id)
        .where(TrainedModel.status == TrainingStatus.DONE, TrainedModel.folder.is_not(None))
        .order_by(TrainedModel.score.desc().nulls_last(), TrainedModel.id)
    )
    candidates = []
    for model, name in rows:
        labels = model.settings.get("label_names") or []
        if not labels or serving.model_path(settings, model) is None:
            continue
        candidates.append(
            spec_rules.Candidate(
                id=model.id,
                dataset_id=model.dataset_id,
                number=model.number,
                name=f"{name} #{model.number}",
                base_model=model.base_model,
                score=model.score,
                labels=[str(label) for label in labels],
                thresholds=list(model.metrics.get("thresholds") or []),
                eval_count=model.eval_count,
                loaded=model.id in loaded,
            )
        )
        if len(candidates) >= CANDIDATES_MAX:
            break
    return candidates


async def previous_version(db: AsyncSession, *, version: FlowVersion) -> FlowVersion | None:
    """같은 워크플로우의 바로 앞 버전 가운데 워크플로우가 있는 것(고치기 · 답하기의 바탕). 없으면 None."""
    return await db.scalar(
        select(FlowVersion)
        .where(
            FlowVersion.flow_id == version.flow_id,
            FlowVersion.number < version.number,
            FlowVersion.status.in_([FlowVersionStatus.READY, FlowVersionStatus.ASKING]),
        )
        .order_by(FlowVersion.number.desc())
        .limit(1)
    )


async def request_history(db: AsyncSession, *, version: FlowVersion) -> list[FlowVersion]:
    """이 버전 앞의 요청들(오래된 것부터)."""
    return list(
        await db.scalars(
            select(FlowVersion)
            .where(FlowVersion.flow_id == version.flow_id, FlowVersion.number < version.number)
            .order_by(FlowVersion.number)
        )
    )


def plan_prompt(
    version: FlowVersion,
    *,
    candidates: list[spec_rules.Candidate],
    previous: FlowVersion | None,
    history: list[FlowVersion],
) -> str:
    """계획을 묻는 글: 요청 · 버전 후보(라벨 · 점수 · 로드됨) · 지금 워크플로우 · 요청 기록 · 물었던 것."""
    lines = ["버전 후보:"]
    for item in candidates:
        state = "로드됨" if item.loaded else "언로드됨"
        score = f"{item.score:.3f}" if item.score is not None else "—"
        lines.append(
            f"- id {item.id} · {item.name} · {item.base_model} · F1 {score} · {state} · 라벨: {', '.join(item.labels)}"
        )
    if previous is None:
        lines += ["", f"요청: {version.request}"]
        return "\n".join(lines)
    lines += ["", "요청 기록(오래된 것부터):"]
    lines += [f"- v{item.number} ({item.kind}): {item.request}" for item in history]
    lines += ["", "지금 워크플로우(JSON):", json.dumps(previous.spec, ensure_ascii=False)]
    asked = previous.report.get("questions") or []
    if version.kind == FlowRequestKind.ANSWER and asked:
        lines += [
            "",
            "물었던 것: " + " · ".join(item["question"] for item in asked),
            f"사람의 답: {version.request}",
        ]
    else:
        lines += ["", f"고치기 요청: {version.request}"]
    return "\n".join(lines)


def checks_of(built: dict[str, Any], candidate: spec_rules.Candidate) -> list[dict[str, Any]]:
    """규칙 검사: 모양 · 체크포인트 · 로드됨 · 표에 모든 라벨 · 웹훅 주소."""
    steps = {step["key"]: step for step in built["steps"]}
    checks = [
        {"name": f"모양 · 단계 {len(built['steps'])}", "ok": True},
        {"name": "체크포인트 있음", "ok": True},
        {
            "name": "버전 로드됨" if candidate.loaded else "버전 언로드됨 · 시험 못 함",
            "ok": candidate.loaded,
        },
    ]
    mapping = steps.get("map")
    if mapping is not None:
        missing = [label for label in candidate.labels if label not in mapping["table"]]
        checks.append(
            {
                "name": "라벨마다 값 있음" if not missing else f"값 없는 라벨 {len(missing)}",
                "ok": not missing,
            }
        )
    out = steps.get("out", {})
    if out.get("kind") == "webhook":
        has_url = spec_rules.is_web_url(out.get("url"))
        checks.append({"name": "웹훅 주소 있음" if has_url else "웹훅 주소 없음", "ok": has_url})
    return checks


def report_facts(built: dict[str, Any], report: dict[str, Any]) -> dict[str, Any]:
    """보고 LLM에 주는 사실(규칙이 잰 것만)."""
    chosen = next((row for row in report["thresholds"] if row["th"] == report["threshold"]), None)
    return {
        "워크플로우": built["name"],
        "버전": built["model"]["name"],
        "목표 자동 정확도": report["target"],
        "문턱": report["threshold"],
        "평가셋에서 문턱의 자동 몫 · 자동 정확도": chosen,
        "시험": report["tests"].get("rows") or report["tests"].get("skipped"),
        "물을 것": [item["question"] for item in report["questions"]],
        "규칙 검사": report["checks"],
        "바뀐 단계": report["changed"],
    }
