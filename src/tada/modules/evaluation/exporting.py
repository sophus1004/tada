"""평가 내보내기: 평가셋 · 채점기 학습 데이터 · 에이전트 학습 데이터 · 채점기 신뢰도 보고를 만든다.

파일 자리 · 기록 · 내려받기 · 보관은 시스템(system/exports.py)이 한다.

파일 모양
- eval_jsonl (평가셋, 학습 금지): 사람 정답이 있는 원본 실행 한 줄에 하나.
  {"run_id", "task_id", "task", "messages", "tools"?, "gold": {"outcome", "failed_step"(1부터), "failure"},
   "group", "do_not_train": true}. 모델 · 프롬프트를 바꿀 때마다 이 실행들로 다시 잰다(회귀 평가).
- steps_jsonl (채점기 학습: 판정 모델 모양): 단계 질문 하나에 한 줄.
  {"state", "questions": {질문: {type, instructions, criteria}}, "answer", "source", "group"}.
  정답: 사람 정답에서 끌어낸 단계(성공이면 모든 단계 · 실패면 틀린 단계 앞이 '문제 없음', 틀린 단계의 실패 유형이 '아니오'),
  LLM이 두 순서로 같은 답을 낸 판정, 만든 실패의 틀린 단계. '문제 없음'은 '예'이고, 되돌릴 수 없는 일이 아닌 호출의
  확인 질문만 '해당 없음'이다.
- judge_sft_jsonl (채점기 학습: 생성형 판정기 SFT): 실행 하나에 한 줄 {"messages": [system, user(과제 · 실행), assistant(까닭 → 판정)],
  "source", "group"}. 까닭은 사람 · LLM이 쓴 것, 없으면 틀린 단계와 유형으로 쓴다.
- agent_sft_jsonl (에이전트 학습): 사람이 성공으로 본 원본 실행 {"messages", "tools"?, "source", "group"} (생성 모듈의 SFT 모양).
- agent_dpo_jsonl (에이전트 학습): 만든 실패마다 같은 앞 메시지에서 맞는 메시지 ↔ 틀린 메시지
  {"prompt", "chosen", "rejected", "tools"?, "source", "group"} (TRL DPOTrainer 대화 모양).
- report_md (채점기 신뢰도 보고): 네 수 · 질문마다 · 혼동 표 · 넘길 범위.
모든 줄의 묶음 칸 "group"은 같은 과제(글이 같거나 근접 중복)의 대표 과제 번호다. 받은 쪽이 묶음 단위로 나누게 한다.
1 시험지의 심각이 남으면 보고를 뺀 파일을 막는다(409).
"""

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from tada.modules.evaluation import failures, overview, problems, validation
from tada.modules.evaluation import service as evaluation_service
from tada.modules.evaluation.helper_fixes import CHECK_NAMES
from tada.modules.evaluation.models import (
    Choice,
    Judge,
    NearDuplicate,
    Question,
    Run,
    Source,
    Task,
    Verdict,
)
from tada.modules.evaluation.overview import check_value
from tada.modules.evaluation.schemas import (
    CheckRead,
    ExportCheckRead,
    ExportCreate,
    ExportFileRead,
    ExportPreviewRead,
)
from tada.modules.evaluation.steps import (
    QUESTION_NAMES,
    decision_model_question,
    state_of,
    step_label,
    steps_of,
)
from tada.system import exports as exports_service
from tada.system import jobs
from tada.system import messages as messages_service
from tada.system.exceptions import ConflictError, InvalidInputError
from tada.system.groups import Groups
from tada.system.models import Export

# 파일 모양별 파일 이름 끝과 줄의 단위
FILE_SUFFIX = {
    "eval_jsonl": "eval.jsonl",
    "steps_jsonl": "judge-steps.jsonl",
    "judge_sft_jsonl": "judge-sft.jsonl",
    "agent_sft_jsonl": "agent-sft.jsonl",
    "agent_dpo_jsonl": "agent-dpo.jsonl",
    "report_md": "judge-report.md",
}
FILE_UNIT = {
    "eval_jsonl": "run",
    "steps_jsonl": "step",
    "judge_sft_jsonl": "run",
    "agent_sft_jsonl": "run",
    "agent_dpo_jsonl": "pair",
    "report_md": "report",
}

# 막지 않는 파일 (보고)
UNBLOCKED_FORMATS = {"report_md"}

# 출처 칸 · 묶음 칸 이름
SOURCE_COLUMN = "source"
GROUP_COLUMN = "group"

# 파일을 쓸 때 DB에서 한 번에 읽는 실행 수
READ_BATCH = 500

# 미리 보기 한 줄에서 글을 줄이는 글자 수
PREVIEW_TEXT_LENGTH = 40

# 작업 단계 이름
PHASE_WRITING = "writing"

# 판정기 SFT의 지시 (생성형 판정기가 배울 모양)
JUDGE_SFT_SYSTEM = (
    "너는 도구를 쓰는 에이전트의 실행을 채점한다. 과제를 끝까지 맞게 해냈는지 보고, 실패면 처음 틀린 단계와 "
    "실패 유형(맞는 도구 · 인자 근거 · 확인 없이 실행 · 결과 읽기 · 답 근거 · 형식 오류 · 그 밖)을 말한다. "
    "까닭을 먼저 쓰고 마지막 줄에 '판정: 성공' 또는 '판정: 실패 · 단계 n · 유형'을 쓴다."
)

NO_ROWS_MESSAGES = {
    "eval_jsonl": "내보낼 평가 실행이 없습니다(사람 정답이 있는 실행만 넣습니다).",
    "steps_jsonl": "내보낼 단계 판정이 없습니다(사람 정답 · LLM 합의 · 만든 실패에서 끌어냅니다).",
    "judge_sft_jsonl": "내보낼 실행 판정이 없습니다(사람 정답이 있거나 만든 실패만 넣습니다).",
    "agent_sft_jsonl": "내보낼 성공 실행이 없습니다(사람이 성공으로 본 실행만 넣습니다).",
    "agent_dpo_jsonl": "내보낼 단계 쌍이 없습니다(에이전트로 실패를 만들면 생깁니다).",
    "report_md": "보고를 만들 수 없습니다.",
}
BLOCKED_MESSAGE = "시험지에 심각한 문제가 남아 있어 내보낼 수 없습니다. 진단에서 먼저 고쳐 주세요."


async def preview(db: AsyncSession, *, dataset_id: int, data: ExportCreate) -> ExportPreviewRead:
    """내보내기 미리 보기: 첫 줄(처음 고른 모양) · 파일마다 줄 수 · 남은 심각 · 주의 · 막힘."""
    dataset = await evaluation_service.get_dataset(db, dataset_id=dataset_id)
    result = await overview.get_overview(db, dataset_id=dataset_id)
    open_checks = [check for check in result.checks if check.grade != "good"]
    checks = [
        ExportCheckRead(key=check.key, count=check.count, grade=check.grade)
        for check in open_checks
    ]
    checks.sort(key=lambda check: check.grade != "bad")
    files = [
        ExportFileRead(
            format=fmt,
            file_name=_file_name(dataset.name, fmt),
            rows=await _count(db, dataset_id=dataset_id, fmt=fmt),
            unit=FILE_UNIT[fmt],  # type: ignore[arg-type]
            blocked=_is_blocked(fmt, open_checks),
        )
        for fmt in data.formats
    ]
    return ExportPreviewRead(
        line=await _preview_line(db, dataset_id=dataset_id, fmt=data.formats[0]),
        files=files,
        checks=checks,
        blocked=any(file.blocked for file in files),
    )


async def create_exports(db: AsyncSession, *, dataset_id: int, data: ExportCreate) -> list[Export]:
    """고른 파일 모양마다 내보내기 기록과 작업을 넣는다.

    고른 파일을 막는 심각이 남으면 ConflictError, 넣을 줄이 없는 파일이 있으면 InvalidInputError.
    """
    dataset = await evaluation_service.get_dataset(db, dataset_id=dataset_id)
    bad = await overview.blocking_checks(db, dataset_id=dataset_id)
    if any(_is_blocked(fmt, bad) for fmt in data.formats):
        raise ConflictError(BLOCKED_MESSAGE)
    for fmt in data.formats:
        if not await _count(db, dataset_id=dataset_id, fmt=fmt):
            raise InvalidInputError(NO_ROWS_MESSAGES[fmt])
    made = []
    for fmt in data.formats:
        export = await exports_service.create_export(
            db,
            module=evaluation_service.MODULE_NAME,
            dataset_id=dataset_id,
            format=fmt,
            file_name=_file_name(dataset.name, fmt),
            options=data.model_dump(mode="json"),
        )
        made.append(export)
    await db.commit()
    return [await exports_service.get_export(db, export_id=export.id) for export in made]


async def build_export(db: AsyncSession, *, export_id: int, job_id: int) -> None:
    """내보낼 파일 하나를 만든다(작업 실행기). 실패하면 도메인 예외를 낸다(부른 쪽이 fail_export)."""
    export = await exports_service.get_export(db, export_id=export_id)
    exports_service.start_export(export)
    await jobs.start_phase(db, job_id=job_id, phase=PHASE_WRITING, total=None)
    await db.commit()
    path = exports_service.file_path(export)
    fmt = export.format
    await exports_service.begin_snapshot(db)
    if _is_blocked(fmt, await overview.blocking_checks(db, dataset_id=export.dataset_id)):
        raise ConflictError(BLOCKED_MESSAGE)
    if fmt == "report_md":
        text = await report_markdown(db, dataset_id=export.dataset_id)
        with path.open("w", encoding="utf-8", newline="\n") as file:
            file.write(text)
        count = 1
    else:
        count = await _write_jsonl(_lines(db, dataset_id=export.dataset_id, fmt=fmt), path=path)
    if not count:
        raise InvalidInputError(NO_ROWS_MESSAGES.get(fmt, NO_ROWS_MESSAGES["eval_jsonl"]))
    await exports_service.finish_export(
        db, export, job_id=job_id, result={FILE_UNIT.get(fmt, "rows"): count}
    )
    await db.commit()


# ---------- 줄 만들기 ----------


def _is_blocked(fmt: str, checks: list[CheckRead]) -> bool:
    """이 파일을 막는 심각이 있는지 (1 시험지의 심각, 보고는 막지 않는다)."""
    if fmt in UNBLOCKED_FORMATS:
        return False
    return any(check.grade == "bad" and check.stage == 1 for check in checks)


async def _count(db: AsyncSession, *, dataset_id: int, fmt: str) -> int:
    """파일에 넣을 줄 수."""
    if fmt == "report_md":
        return 1
    if fmt == "eval_jsonl":
        return await problems.count(db, problems.judged_runs(dataset_id))
    if fmt == "agent_sft_jsonl":
        return await problems.count(db, _success_runs(dataset_id))
    count = 0
    async for _line in _lines(db, dataset_id=dataset_id, fmt=fmt):
        count += 1
    return count


def _success_runs(dataset_id: int) -> Any:
    gold = problems.gold_table(dataset_id)
    return (
        problems.active_runs(dataset_id)
        .join(gold, gold.c.run_id == Run.id)
        .where(gold.c.choice == Choice.SUCCESS.value)
    )


async def group_numbers(db: AsyncSession, *, dataset_id: int) -> dict[int, int]:
    """과제마다 {과제 번호: 묶음 대표 과제 번호}. 글이 같거나 다 만든 분석의 근접 중복 쌍이면 한 묶음이다."""
    grouped = Groups[int]()
    first_of: dict[str, int] = {}
    for task_id, text_hash in await db.execute(
        select(Task.id, Task.text_hash).where(Task.dataset_id == dataset_id).order_by(Task.id)
    ):
        grouped.union(first_of.setdefault(text_hash, task_id), task_id)
    analysis = await problems.done_analysis(db, dataset_id=dataset_id)
    if analysis is not None:
        for task_a, task_b in await db.execute(
            select(NearDuplicate.task_a, NearDuplicate.task_b).where(
                NearDuplicate.analysis_id == analysis.id
            )
        ):
            grouped.union(task_a, task_b)
    return grouped.representatives()


async def _lines(db: AsyncSession, *, dataset_id: int, fmt: str) -> AsyncIterator[dict[str, Any]]:
    """파일의 줄들을 실행 번호 순으로 낸다."""
    groups = await group_numbers(db, dataset_id=dataset_id)
    gold = problems.gold_table(dataset_id)
    include_synthetic = fmt in ("steps_jsonl", "judge_sft_jsonl", "agent_dpo_jsonl")
    query = (
        select(Run, Task.text, gold.c.choice, gold.c.step, gold.c.failure, gold.c.verdict_id)
        .join(Task, Task.id == Run.task_id)
        .outerjoin(gold, gold.c.run_id == Run.id)
        .where(
            Run.dataset_id == dataset_id,
            problems.run_is_active(source=None if include_synthetic else Source.ORIGINAL),
        )
        .order_by(Run.id)
    )
    if fmt == "agent_dpo_jsonl":
        query = query.where(Run.source == Source.SYNTHETIC.value)
    offset = 0
    while True:
        rows = (await db.execute(query.limit(READ_BATCH).offset(offset))).all()
        if not rows:
            break
        offset += len(rows)
        run_ids = [row[0].id for row in rows]
        verdicts = await _verdicts_of(db, run_ids)
        originals = await _originals(db, rows) if fmt == "agent_dpo_jsonl" else {}
        for run, task_text, choice, step, failure, verdict_id in rows:
            group = groups.get(run.task_id, run.task_id)
            context = _Context(
                run=run,
                task=str(task_text),
                gold=(str(choice), step, failure) if choice is not None else None,
                gold_verdict=verdicts.get(run.id, {}).get("by_id", {}).get(verdict_id),
                verdicts=verdicts.get(run.id, {}).get("list", []),
                group=group,
            )
            for line in _make_lines(fmt, context, originals):
                yield line


class _Context:
    """줄을 만드는 데 필요한 실행 하나의 것."""

    def __init__(
        self,
        *,
        run: Run,
        task: str,
        gold: tuple[str, int | None, str | None] | None,
        gold_verdict: Verdict | None,
        verdicts: list[Verdict],
        group: int,
    ) -> None:
        self.run = run
        self.task = task
        self.gold = gold
        self.gold_verdict = gold_verdict
        self.verdicts = verdicts
        self.group = group


def _make_lines(fmt: str, context: _Context, originals: dict[int, Run]) -> list[dict[str, Any]]:
    run = context.run
    is_synthetic = run.source == Source.SYNTHETIC.value
    if fmt == "eval_jsonl":
        if context.gold is None or is_synthetic:
            return []
        outcome, step, failure = context.gold
        line: dict[str, Any] = {
            "run_id": run.id,
            "task_id": run.task_id,
            "task": context.task,
            "messages": _messages(run.messages),
        }
        if run.tools:
            line["tools"] = run.tools
        line["gold"] = {
            "outcome": outcome,
            "failed_step": step + 1 if step is not None else None,
            "failure": failure,
        }
        line[GROUP_COLUMN] = context.group
        line["do_not_train"] = True
        return [line]
    if fmt == "agent_sft_jsonl":
        if context.gold is None or context.gold[0] != Choice.SUCCESS.value or is_synthetic:
            return []
        line = {"messages": _messages(run.messages)}
        if run.tools:
            line["tools"] = run.tools
        line[SOURCE_COLUMN] = Source.ORIGINAL.value
        line[GROUP_COLUMN] = context.group
        return [line]
    if fmt == "agent_dpo_jsonl":
        return _dpo_lines(context, originals)
    if fmt == "judge_sft_jsonl":
        return _judge_sft_lines(context)
    return _step_lines(context)


def _labels(context: _Context) -> list[tuple[int | None, Question, str, str]]:
    """실행의 단계 정답들 (단계, 질문, 답, 출처). 단계가 None이면 과제 성공."""
    run = context.run
    labels: dict[tuple[int | None, str], tuple[str, str]] = {}
    is_synthetic = run.source == Source.SYNTHETIC.value
    source = Source.SYNTHETIC.value if is_synthetic else Judge.HUMAN.value
    if context.gold is not None:
        outcome, failed_step, failure = context.gold
        labels[(None, Question.OUTCOME.value)] = (outcome, source)
        for step in steps_of(run.messages):
            is_before = outcome == Choice.SUCCESS.value or (
                failed_step is not None and step.turn < failed_step
            )
            for question in step.questions:
                if is_before:
                    labels[(step.turn, question.value)] = (_fine(run, step.turn, question), source)
                elif step.turn == failed_step and failure == question.value:
                    labels[(step.turn, question.value)] = (Choice.NO.value, source)
    for verdict in context.verdicts:
        is_agreed = (
            verdict.judge == Judge.LLM.value
            and verdict.flipped == verdict.choice
            and verdict.question != Question.OUTCOME.value
        )
        if is_agreed:
            labels.setdefault((verdict.step, verdict.question), (verdict.choice, Judge.LLM.value))
    return [
        (step, Question(question), answer, origin)
        for (step, question), (answer, origin) in sorted(
            labels.items(), key=lambda item: (-1 if item[0][0] is None else item[0][0], item[0][1])
        )
    ]


def _fine(run: Run, turn: int, question: Question) -> str:
    """문제 없는 단계의 답: 예. 되돌릴 수 없는 일이 아닌 호출의 확인 질문은 해당 없음."""
    if question != Question.CONFIRM:
        return Choice.YES.value
    calls = run.messages[turn].get("tool_calls") or []
    is_irreversible = any(failures.is_irreversible(call, run.tools) for call in calls)
    return Choice.YES.value if is_irreversible else Choice.NA.value


def _step_lines(context: _Context) -> list[dict[str, Any]]:
    """단계 판정 줄들 (판정 모델 모양)."""
    lines = []
    for step, question, answer, origin in _labels(context):
        lines.append(
            {
                "state": state_of(context.task, context.run.messages, step),
                "questions": {question.value: decision_model_question(question, swapped=False)},
                "answer": answer,
                SOURCE_COLUMN: origin,
                GROUP_COLUMN: context.group,
            }
        )
    return lines


def _judge_sft_lines(context: _Context) -> list[dict[str, Any]]:
    """실행 판정 + 까닭 한 줄 (생성형 판정기 SFT)."""
    if context.gold is None:
        return []
    outcome, step, failure = context.gold
    reason = (context.gold_verdict.reason if context.gold_verdict else None) or ""
    if not reason:
        llm = next(
            (
                v
                for v in reversed(context.verdicts)
                if v.judge == Judge.LLM.value
                and v.question == Question.OUTCOME.value
                and v.flipped == v.choice == outcome
            ),
            None,
        )
        reason = (llm.reason if llm else None) or ""
    if outcome == Choice.SUCCESS.value:
        verdict = "판정: 성공"
        reason = reason or "모든 단계가 사용자 말과 도구 결과에 맞고 마지막 답이 결과에 근거한다."
    else:
        name = QUESTION_NAMES.get(Question(failure), failure or "그 밖") if failure else "그 밖"
        verdict = f"판정: 실패 · {step_label(step)} · {name}"
        reason = reason or f"{step_label(step)}에서 {name} 문제가 있다."
    origin = (
        Source.SYNTHETIC.value
        if context.run.source == Source.SYNTHETIC.value
        else Judge.HUMAN.value
    )
    return [
        {
            "messages": [
                {"role": "system", "content": JUDGE_SFT_SYSTEM},
                {
                    "role": "user",
                    "content": f"과제: {context.task}\n실행:\n{_numbered(context.run.messages)}",
                },
                {"role": "assistant", "content": f"까닭: {reason}\n{verdict}"},
            ],
            SOURCE_COLUMN: origin,
            GROUP_COLUMN: context.group,
        }
    ]


def _dpo_lines(context: _Context, originals: dict[int, Run]) -> list[dict[str, Any]]:
    """만든 실패 하나의 단계 쌍: 같은 앞 메시지에서 맞는 메시지 ↔ 틀린 메시지."""
    run = context.run
    pair = (run.extra or {}).get("pair") or {}
    original = originals.get(run.synthetic_of or 0)
    failed = context.gold[1] if context.gold else None
    if original is None or failed is None or "prefix_len" not in pair:
        return []
    prefix_len, chosen_turn = int(pair["prefix_len"]), int(pair["chosen_turn"])
    if chosen_turn >= len(original.messages) or failed >= len(run.messages):
        return []
    line: dict[str, Any] = {
        "prompt": _messages(original.messages[:prefix_len]),
        "chosen": _messages([original.messages[chosen_turn]]),
        "rejected": _messages([run.messages[failed]]),
    }
    if run.tools:
        line["tools"] = run.tools
    line[SOURCE_COLUMN] = Source.SYNTHETIC.value
    line[GROUP_COLUMN] = context.group
    return [line]


async def _verdicts_of(db: AsyncSession, run_ids: list[int]) -> dict[int, dict[str, Any]]:
    """실행마다 되돌리지 않은 판정들 (목록 · 번호로 찾기)."""
    found: dict[int, dict[str, Any]] = {}
    for verdict in (
        await db.scalars(
            select(Verdict)
            .where(Verdict.run_id.in_(run_ids), Verdict.undone_at.is_(None))
            .order_by(Verdict.id)
        )
    ).all():
        entry = found.setdefault(verdict.run_id, {"list": [], "by_id": {}})
        entry["list"].append(verdict)
        entry["by_id"][verdict.id] = verdict
    return found


async def _originals(db: AsyncSession, rows: list[Any]) -> dict[int, Run]:
    """만든 실패들의 원래 실행."""
    ids = {row[0].synthetic_of for row in rows if row[0].synthetic_of}
    if not ids:
        return {}
    return {run.id: run for run in (await db.scalars(select(Run).where(Run.id.in_(ids)))).all()}


def _messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """파일에 쓸 메시지들: 역할 · 글, 도구 호출이 있으면 tool_calls · tool_call_id까지만."""
    kept = []
    for message in messages:
        out: dict[str, Any] = {"role": message["role"], "content": message.get("content") or ""}
        if message.get("tool_calls"):
            out["tool_calls"] = message["tool_calls"]
        if message.get("tool_call_id"):
            out["tool_call_id"] = message["tool_call_id"]
        kept.append(out)
    return kept


def _numbered(messages: list[dict[str, Any]]) -> str:
    """판정기에 보일 실행: [번호] 역할: 글 (도구 호출은 이름과 인자)."""
    names = {
        messages_service.USER: "사용자",
        messages_service.ASSISTANT: "응답",
        messages_service.TOOL: "도구 결과",
        messages_service.SYSTEM: "시스템",
    }
    lines = []
    for number, message in enumerate(messages, start=1):
        text = str(message.get("content") or "")
        for call in message.get("tool_calls") or []:
            arguments = json.dumps(messages_service.call_arguments(call) or {}, ensure_ascii=False)
            text += f" [호출 {messages_service.call_name(call)}({arguments})]"
        lines.append(f"[{number}] {names.get(message['role'], message['role'])}: {text.strip()}")
    return "\n".join(lines)


async def _write_jsonl(lines: AsyncIterator[dict[str, Any]], *, path: Path) -> int:
    count = 0
    # 줄바꿈은 OS와 상관없이 \n이다(Windows에서 \r\n이 되지 않게: 같은 데이터면 어느 PC에서나 같은 파일).
    with path.open("w", encoding="utf-8", newline="\n") as file:
        async for line in lines:
            file.write(json.dumps(line, ensure_ascii=False) + "\n")
            count += 1
    return count


def _file_name(dataset_name: str, fmt: str) -> str:
    return exports_service.safe_file_name(f"{dataset_name}-{FILE_SUFFIX[fmt]}")


async def _preview_line(db: AsyncSession, *, dataset_id: int, fmt: str) -> str:
    """파일의 첫 줄(글은 줄여서). 보고는 첫 줄의 제목."""
    if fmt == "report_md":
        return "# 채점기 신뢰도 보고"
    async for line in _lines(db, dataset_id=dataset_id, fmt=fmt):
        return json.dumps(_shortened(line), ensure_ascii=False)
    return "—"


def _shortened(value: Any) -> Any:
    """미리 보기에 쓸 값: 긴 글은 줄이고 목록은 앞 두 개만."""
    if isinstance(value, str):
        return value if len(value) <= PREVIEW_TEXT_LENGTH else value[:PREVIEW_TEXT_LENGTH] + "…"
    if isinstance(value, list):
        return [_shortened(item) for item in value[:2]]
    if isinstance(value, dict):
        return {key: _shortened(item) for key, item in value.items()}
    return value


# ---------- 보고 ----------


async def report_markdown(db: AsyncSession, *, dataset_id: int) -> str:
    """채점기 신뢰도 보고(markdown): 네 수 · 검사 · 질문마다 · 혼동 표 · 넘길 범위."""
    dataset = await evaluation_service.get_dataset(db, dataset_id=dataset_id)
    summary = await overview.get_overview(db, dataset_id=dataset_id)
    found = await validation.get_validation(db, dataset_id=dataset_id)
    synthetic = int(
        await db.scalar(
            select(func.count())
            .select_from(Run)
            .where(Run.dataset_id == dataset_id, Run.source == Source.SYNTHETIC.value)
        )
        or 0
    )

    def percent(value: float | None) -> str:
        return "—" if value is None else f"{value * 100:.1f}%"

    lines = [
        "# 채점기 신뢰도 보고",
        "",
        f"- 데이터셋: {dataset.name}",
        f"- 채점기: {found.judge_name or '없음'}",
        f"- 과제 {summary.tasks:,} · 실행 {summary.runs:,} · 사람 정답 {summary.judged:,} · 만든 실패 {synthetic:,}",
        "",
        "## 네 수",
        "",
        "| 수 | 값 |",
        "|---|---|",
        f"| 사람과 일치 (과제 성공, {found.compared:,}건) | {percent(found.agreement)} |",
        f"| 순서 바꾸면 뒤집힘 | {percent(found.flip_rate)} |",
        f"| 보정 오차 (ECE) | {'—' if found.calibration_error is None else f'{found.calibration_error:.3f}'} |",
        f"| 사람끼리 일치 | {percent(found.rater_agreement)} |",
        "",
        "## 질문마다",
        "",
        "| 질문 | 판정 | 견줌 | 사람 일치 | 뒤집힘 | 자주 틀린 도구 |",
        "|---|---|---|---|---|---|",
    ]
    for stat in found.questions:
        tool = f"{stat.top_tool} ({stat.top_tool_count})" if stat.top_tool else "—"
        lines.append(
            f"| {QUESTION_NAMES[stat.question]} | {stat.judged:,} | {stat.compared:,} | "
            f"{percent(stat.agreement)} | {percent(stat.flip_rate)} | {tool} |"
        )
    confusion = found.confusion
    lines += [
        "",
        "## 과제 성공 혼동 표",
        "",
        "| 채점기 \\ 사람 | 성공 | 실패 |",
        "|---|---|---|",
        f"| 성공 | {confusion.judge_success_human_success:,} | {confusion.judge_success_human_fail:,} |",
        f"| 실패 | {confusion.judge_fail_human_success:,} | {confusion.judge_fail_human_fail:,} |",
    ]
    if found.band is not None:
        band = found.band
        lines += [
            "",
            "## 사람에게 넘길 범위",
            "",
            (
                f"- 확률 {band.low:.2f} ~ {band.high:.2f}인 판정을 사람에게 넘기면 {percent(band.handoff)}"
                f"({band.count:,}건)를 넘기고, 남은 판정의 오류는 {percent(band.error)}다."
            ),
        ]
    lines += ["", "## 검사", "", "| 검사 | 값 | 등급 |", "|---|---|---|"]
    grades = {"good": "통과", "warn": "주의", "bad": "심각"}
    for check in summary.checks:
        lines.append(f"| {CHECK_NAMES[check.key]} | {check_value(check)} | {grades[check.grade]} |")
    return "\n".join(lines) + "\n"
