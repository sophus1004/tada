"""가져오기 실행. 작업 실행기가 부른다.

원본은 시스템이 줄로 읽어 준다(tada.system.sources). 이 파일은 그 줄을 필드 맞춤대로 과제 · 실행 · 판정
(또는 대조할 학습 데이터 글)으로 넣고, 넣을 때 규칙 표시(rules.measure)를 한 번 잰다.
다시 돌려도 결과가 같다: 시작할 때 이 가져오기가 전에 넣은 줄을 먼저 지운다.

한 줄의 규칙 (실행 기록)
- 메시지 목록은 system.messages가 같은 모양(OpenAI messages, 도구 호출은 tool_calls · tool)으로 읽는다.
- 과제: 과제 번호 칸이 있으면 같은 번호끼리, 없으면 과제 글(과제 칸, 없으면 첫 사용자 말)이 같은 것끼리 한 과제다.
  데이터셋에 이미 있는 과제면 거기에 붙는다(데이터 추가).
- 실행: 실행 번호 칸이 있으면 같은 번호의 줄은 한 실행이고(첫 줄의 메시지), 줄마다 그 평가자의 판정을 둔다.
  데이터셋에 이미 있는 실행 번호면 판정만 붙인다(다른 평가자의 판정 파일을 더할 때).
- 사람 판정: 성공 · 실패 낱말(success · fail · 1 · 0 · 예 · 아니오 …), 틀린 단계는 메시지 번호(1부터), 실패 유형은
  질문 이름이나 그 한국어 이름(모르는 말이면 '그 밖'). 채점기 점수(0~1)는 가져온 점수 판정으로 둔다.
- 비었거나 읽을 수 없는 줄은 건너뛰고 줄 번호와 이유를 남긴다. 문제가 있어도 건너뛰지 않는다(진단이 찾는다).
- 맞춤에 쓰지 않은 열은 실행의 extra에 담는다.
학습 데이터: 글 칸(없으면 메시지 목록의 첫 사용자 말)을 한 줄에 하나씩 넣는다.
"""

import itertools
from dataclasses import dataclass
from typing import Any

import httpx
from sqlalchemy import delete, insert, select
from sqlalchemy.ext.asyncio import AsyncSession

from tada.modules.evaluation import rules
from tada.modules.evaluation.models import (
    RUN_MAX_LENGTH,
    RUN_MAX_MESSAGES,
    Choice,
    Judge,
    Question,
    Reference,
    Run,
    Task,
    Verdict,
)
from tada.modules.evaluation.schemas import FieldMappingCreate
from tada.modules.evaluation.steps import QUESTION_NAMES
from tada.system import imports as imports_service
from tada.system import jobs, sources, tables
from tada.system import messages as messages_service
from tada.system.exceptions import InvalidInputError
from tada.system.models import Import
from tada.system.schemas import CellValue
from tada.system.text import make_text_hash

# 한 번에 넣는 줄 수. 실행은 글이 길어 작게 묶는다. 묶음마다 커밋하고 진행률을 적는다.
BATCH_ROWS = 1_000

# 건너뛰는 이유 (메시지 목록 · 역할 · 도구 정의를 읽을 수 없는 이유는 system.messages가 준다)
SKIP_EMPTY = "빈 실행"
SKIP_TOO_LONG = "너무 긴 실행"
SKIP_TOO_MANY = "메시지가 너무 많음"
SKIP_NO_TASK = "과제 글이 없음"
SKIP_EMPTY_TEXT = "빈 글"

# 사람 판정의 성공 · 실패 낱말 (소문자로 견준다)
SUCCESS_WORDS = {"success", "succeeded", "pass", "passed", "1", "1.0", "true", "yes", "y", "o"}
SUCCESS_WORDS |= {"성공", "예", "맞음", "통과"}
FAIL_WORDS = {"fail", "failed", "failure", "0", "0.0", "false", "no", "n", "x"}
FAIL_WORDS |= {"실패", "아니오", "틀림", "오답"}

# 실패 유형의 다른 이름 (원본이 흔히 쓰는 말 → 질문)
FAILURE_ALIASES: dict[str, Question] = {
    "wrong_tool": Question.RIGHT_TOOL,
    "tool_choice": Question.RIGHT_TOOL,
    "bad_args": Question.ARGS_GROUNDED,
    "wrong_args": Question.ARGS_GROUNDED,
    "hallucinated_args": Question.ARGS_GROUNDED,
    "arguments": Question.ARGS_GROUNDED,
    "no_confirmation": Question.CONFIRM,
    "unconfirmed": Question.CONFIRM,
    "misread": Question.READ_RESULT,
    "misread_result": Question.READ_RESULT,
    "hallucination": Question.ANSWER_GROUNDED,
    "unsupported_answer": Question.ANSWER_GROUNDED,
    "schema": Question.FORMAT,
    "invalid_call": Question.FORMAT,
}


@dataclass(frozen=True)
class ParsedRun:
    """실행으로 넣을 수 있는 한 줄."""

    # 메시지들 · 도구 정의
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None

    # 과제 글 · 과제 번호 · 실행 번호
    task_text: str
    task_key: str | None
    run_key: str | None

    # 사람 판정: success · fail (없으면 None), 틀린 단계(메시지 자리), 실패 유형, 평가자, 까닭
    outcome: str | None
    step: int | None
    failure: str | None
    rater: str | None
    reason: str | None

    # 사용자 채점기 점수 (성공 확률 0~1)
    judge_score: float | None

    # 남는 열들
    extra: dict[str, CellValue]


async def run_import(
    db: AsyncSession,
    *,
    import_id: int,
    job_id: int,
    transport: httpx.AsyncBaseTransport | None = None,
) -> Import:
    """가져오기 하나를 처음부터 끝까지 한다. 원본을 읽을 수 없으면 도메인 예외를 낸다."""
    import_row = await imports_service.get_import(db, import_id=import_id)
    await delete_inserted(db, dataset_id=import_row.dataset_id, import_id=import_id)
    imports_service.start_import(import_row)
    await db.commit()

    mapping = FieldMappingCreate.model_validate(import_row.options["mapping"])
    async with sources.open_source(db, import_row, transport=transport) as source:
        _check_mapping(mapping, source.columns)
        import_row.rows_total = source.total_rows
        done = 0
        tasks: dict[str, int] = {}
        runs: dict[str, int] = {}
        for batch in itertools.batched(source.rows, BATCH_ROWS):
            if mapping.kind == "reference":
                await _insert_references(db, import_row=import_row, batch=batch, mapping=mapping)
            else:
                await _insert_runs(
                    db, import_row=import_row, batch=batch, mapping=mapping, tasks=tasks, runs=runs
                )
            done += len(batch)
            await jobs.set_progress(db, job_id=job_id, done=done, total=source.total_rows)
            await db.commit()

    await imports_service.finish_import(db, import_row, job_id=job_id)
    await db.commit()
    return import_row


async def fail_import(db: AsyncSession, *, import_id: int, job_id: int, message: str) -> None:
    """가져오기와 작업을 실패로 끝낸다. 반쯤 들어간 줄은 지워 데이터셋을 가져오기 전으로 둔다."""
    await db.rollback()
    import_row = await db.get(Import, import_id)
    if import_row is not None:
        await delete_inserted(db, dataset_id=import_row.dataset_id, import_id=import_id)
    await imports_service.fail_import(db, import_id=import_id, job_id=job_id, message=message)


async def delete_inserted(db: AsyncSession, *, dataset_id: int, import_id: int) -> None:
    """이 가져오기가 넣은 판정 · 실행 · 과제 · 학습 데이터 글을 지운다. 커밋은 부른 쪽이 한다."""
    for model in (Verdict, Run, Task, Reference):
        await db.execute(
            delete(model)
            .where(model.dataset_id == dataset_id, model.import_id == import_id)
            .execution_options(synchronize_session=False)
        )


def parse_run(row: sources.SourceRow, *, mapping: FieldMappingCreate) -> ParsedRun | str:
    """원본 한 줄을 실행으로 바꾼다. 넣을 수 없는 줄이면 건너뛰는 이유(문자열)를 돌려준다."""
    values = row.values
    used = mapping.used_columns()
    extra = {name: value for name, value in values.items() if name not in used}
    messages = messages_service.parse_messages(values.get(str(mapping.messages)))
    if isinstance(messages, str):
        return messages
    if not messages:
        return SKIP_EMPTY
    if len(messages) > RUN_MAX_MESSAGES:
        return SKIP_TOO_MANY
    if sum(len(str(m.get("content") or "")) for m in messages) > RUN_MAX_LENGTH:
        return SKIP_TOO_LONG
    tools = messages_service.parse_tools(values.get(mapping.tools)) if mapping.tools else None
    if isinstance(tools, str):
        return tools
    task_text = _text(values, mapping.task) or first_user_text(messages)
    if not task_text:
        return SKIP_NO_TASK
    outcome = parse_outcome(values.get(mapping.outcome)) if mapping.outcome else None
    step = _step(values.get(mapping.failed_step), len(messages)) if mapping.failed_step else None
    failure = parse_failure(values.get(mapping.failure)) if mapping.failure else None
    if outcome == Choice.FAIL.value and failure is None and step is not None:
        failure = Question.OTHER.value
    if outcome != Choice.FAIL.value:
        step, failure = None, None
    return ParsedRun(
        messages=messages,
        tools=tools,
        task_text=task_text,
        task_key=_text(values, mapping.task_key) or None,
        run_key=_text(values, mapping.run_key) or None,
        outcome=outcome,
        step=step,
        failure=failure,
        rater=_text(values, mapping.rater) or None,
        reason=_text(values, mapping.reason) or None,
        judge_score=_score(values.get(mapping.judge_score)) if mapping.judge_score else None,
        extra=extra,
    )


def first_user_text(messages: list[dict[str, Any]]) -> str:
    """첫 사용자 말 (과제 글이 따로 없을 때)."""
    return next(
        (
            str(m.get("content") or "").strip()
            for m in messages
            if m["role"] == messages_service.USER and str(m.get("content") or "").strip()
        ),
        "",
    )


def parse_outcome(value: CellValue) -> str | None:
    """사람 판정 칸 → success · fail. 읽을 수 없으면 None(판정 없음)."""
    if value is None or value == "":
        return None
    word = str(value).strip().lower()
    if word in SUCCESS_WORDS:
        return Choice.SUCCESS.value
    if word in FAIL_WORDS:
        return Choice.FAIL.value
    return None


def parse_failure(value: CellValue) -> str | None:
    """실패 유형 칸 → 질문 이름. 비었으면 None, 모르는 말이면 '그 밖'."""
    if value is None or value == "":
        return None
    word = str(value).strip()
    lowered = word.lower()
    if lowered in Question._value2member_map_ and lowered != Question.OUTCOME.value:
        return lowered
    for question, name in QUESTION_NAMES.items():
        if word == name and question != Question.OUTCOME:
            return question.value
    if lowered in FAILURE_ALIASES:
        return FAILURE_ALIASES[lowered].value
    return Question.OTHER.value


# ---------- 안에서만 쓰는 함수 ----------


def _text(values: dict[str, CellValue], column: str | None) -> str:
    return tables.to_text(values.get(column)).strip() if column else ""


def _step(value: CellValue, size: int) -> int | None:
    """틀린 단계 칸(메시지 번호, 1부터) → 메시지 자리(0부터). 읽을 수 없거나 범위 밖이면 None."""
    try:
        number = int(float(str(value).strip()))
    except (TypeError, ValueError):
        return None
    return number - 1 if 1 <= number <= size else None


def _score(value: CellValue) -> float | None:
    """채점기 점수 칸 → 0~1. 0~100으로 적힌 점수는 100으로 나눈다. 읽을 수 없으면 None."""
    if value is None or value == "":
        return None
    try:
        number = float(str(value).strip())
    except ValueError:
        return None
    if 1.0 < number <= 100.0:
        number /= 100.0
    return number if 0.0 <= number <= 1.0 else None


def _check_mapping(mapping: FieldMappingCreate, columns: list[str]) -> None:
    """필드 맞춤의 열이 원본에 있는지 본다. 없으면 InvalidInputError."""
    for name in sorted(mapping.used_columns()):
        if name not in columns:
            raise InvalidInputError(
                f"'{name}' 열이 원본에 없습니다. 필드 맞추기를 다시 확인하세요."
            )


async def _insert_references(
    db: AsyncSession,
    *,
    import_row: Import,
    batch: tuple[sources.SourceRow, ...],
    mapping: FieldMappingCreate,
) -> None:
    """한 묶음을 대조할 학습 데이터 글로 넣는다. 커밋은 부른 쪽이 한다."""
    rows: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for row in batch:
        text = _text(row.values, mapping.text)
        if not text and mapping.messages:
            parsed = messages_service.parse_messages(row.values.get(mapping.messages))
            text = first_user_text(parsed) if isinstance(parsed, list) else ""
        if not text:
            skipped.append({"line": row.line, "reason": SKIP_EMPTY_TEXT})
            continue
        rows.append(
            {
                "dataset_id": import_row.dataset_id,
                "import_id": import_row.id,
                "text": text,
                "text_hash": make_text_hash(text),
            }
        )
    if rows:
        await db.execute(insert(Reference), rows)
    imports_service.add_batch(import_row, added=len(rows), skipped=skipped)


async def _insert_runs(
    db: AsyncSession,
    *,
    import_row: Import,
    batch: tuple[sources.SourceRow, ...],
    mapping: FieldMappingCreate,
    tasks: dict[str, int],
    runs: dict[str, int],
) -> None:
    """한 묶음을 과제 · 실행 · 판정으로 넣는다. tasks · runs는 묶음을 넘어 쓰는 열쇠 → 번호. 커밋은 부른 쪽이 한다."""
    dataset_id = import_row.dataset_id
    parsed_rows: list[ParsedRun] = []
    skipped: list[dict[str, Any]] = []
    for row in batch:
        parsed = parse_run(row, mapping=mapping)
        if isinstance(parsed, str):
            skipped.append({"line": row.line, "reason": parsed})
        else:
            parsed_rows.append(parsed)

    await _find_tasks(db, dataset_id=dataset_id, rows=parsed_rows, tasks=tasks)
    new_tasks: dict[str, dict[str, Any]] = {}
    for parsed in parsed_rows:
        key = _task_lookup(parsed)
        if key not in tasks and key not in new_tasks:
            new_tasks[key] = {
                "dataset_id": dataset_id,
                "import_id": import_row.id,
                "task_key": parsed.task_key,
                "text": parsed.task_text,
                "text_hash": make_text_hash(parsed.task_text),
            }
    if new_tasks:
        ids = (
            await db.scalars(
                insert(Task).returning(Task.id, sort_by_parameter_order=True),
                list(new_tasks.values()),
            )
        ).all()
        tasks.update(zip(new_tasks, ids, strict=True))

    await _find_runs(db, dataset_id=dataset_id, rows=parsed_rows, runs=runs)
    new_runs: dict[str, dict[str, Any]] = {}
    unnamed: list[tuple[int, dict[str, Any]]] = []
    for index, parsed in enumerate(parsed_rows):
        if parsed.run_key is not None and (parsed.run_key in runs or parsed.run_key in new_runs):
            continue
        values = {
            "dataset_id": dataset_id,
            "task_id": tasks[_task_lookup(parsed)],
            "import_id": import_row.id,
            "run_key": parsed.run_key,
            "messages": parsed.messages,
            "tools": parsed.tools,
            "marks": rules.measure(parsed.messages, parsed.tools),
            "answer_length": rules.answer_length(parsed.messages),
            "extra": parsed.extra,
        }
        if parsed.run_key is None:
            unnamed.append((index, values))
        else:
            new_runs[parsed.run_key] = values
    run_of: dict[int, int] = {}
    to_insert = list(new_runs.values()) + [values for _, values in unnamed]
    if to_insert:
        ids = (
            await db.scalars(insert(Run).returning(Run.id, sort_by_parameter_order=True), to_insert)
        ).all()
        named_ids = ids[: len(new_runs)]
        runs.update(zip(new_runs, named_ids, strict=True))
        for (index, _values), run_id in zip(unnamed, ids[len(new_runs) :], strict=True):
            run_of[index] = run_id

    verdict_rows: list[dict[str, Any]] = []
    for index, parsed in enumerate(parsed_rows):
        run_id = runs[parsed.run_key] if parsed.run_key is not None else run_of[index]
        base = {"dataset_id": dataset_id, "run_id": run_id, "import_id": import_row.id}
        if parsed.outcome is not None:
            verdict_rows.append(
                {
                    **base,
                    "judge": Judge.HUMAN.value,
                    "rater": parsed.rater,
                    "question": Question.OUTCOME.value,
                    "step": parsed.step,
                    "choice": parsed.outcome,
                    "failure": parsed.failure,
                    "reason": parsed.reason,
                }
            )
        if parsed.judge_score is not None:
            verdict_rows.append(
                {
                    **base,
                    "judge": Judge.IMPORT.value,
                    "question": Question.OUTCOME.value,
                    "choice": (
                        Choice.SUCCESS.value if parsed.judge_score >= 0.5 else Choice.FAIL.value
                    ),
                    "probability": parsed.judge_score,
                }
            )
    if verdict_rows:
        await db.execute(insert(Verdict), verdict_rows)
    imports_service.add_batch(import_row, added=len(parsed_rows), skipped=skipped)


def _task_lookup(parsed: ParsedRun) -> str:
    """과제를 찾는 열쇠: 과제 번호가 있으면 'key:번호', 없으면 'text:글 해시'."""
    if parsed.task_key is not None:
        return f"key:{parsed.task_key}"
    return f"text:{make_text_hash(parsed.task_text)}"


async def _find_tasks(
    db: AsyncSession, *, dataset_id: int, rows: list[ParsedRun], tasks: dict[str, int]
) -> None:
    """묶음의 과제 열쇠 가운데 데이터셋에 이미 있는 과제를 찾아 tasks에 넣는다(데이터 추가)."""
    keys = {parsed.task_key for parsed in rows if parsed.task_key is not None}
    keys = {key for key in keys if f"key:{key}" not in tasks}
    if keys:
        for task_id, task_key in await db.execute(
            select(Task.id, Task.task_key)
            .where(Task.dataset_id == dataset_id, Task.task_key.in_(keys))
            .order_by(Task.id)
        ):
            tasks.setdefault(f"key:{task_key}", task_id)
    hashes = {make_text_hash(parsed.task_text) for parsed in rows if parsed.task_key is None}
    hashes = {text_hash for text_hash in hashes if f"text:{text_hash}" not in tasks}
    if hashes:
        for task_id, text_hash in await db.execute(
            select(Task.id, Task.text_hash)
            .where(
                Task.dataset_id == dataset_id,
                Task.text_hash.in_(hashes),
                Task.task_key.is_(None),
            )
            .order_by(Task.id)
        ):
            tasks.setdefault(f"text:{text_hash}", task_id)


async def _find_runs(
    db: AsyncSession, *, dataset_id: int, rows: list[ParsedRun], runs: dict[str, int]
) -> None:
    """묶음의 실행 번호 가운데 데이터셋에 이미 있는 실행을 찾아 runs에 넣는다(판정만 붙인다)."""
    keys = {parsed.run_key for parsed in rows if parsed.run_key is not None}
    keys = {key for key in keys if key not in runs}
    if not keys:
        return
    for run_id, run_key in await db.execute(
        select(Run.id, Run.run_key)
        .where(Run.dataset_id == dataset_id, Run.run_key.in_(keys))
        .order_by(Run.id)
    ):
        runs.setdefault(str(run_key), run_id)
