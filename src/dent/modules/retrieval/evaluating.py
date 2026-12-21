"""검색 평가 데이터: 사람이 모은 질의 · 정답 파일로 로드한 버전을 잰다(모델 모드 · 평가 데이터).

학습 때의 평가 질의(데이터 쪽 분할)와 따로, 실제로 들어올 질의를 모은 파일로 버전을 견준다.
- 파일: csv · tsv · xlsx · jsonl(올린 파일). 질의 칸과 정답 칸을 고른다. 같은 질의의 줄은 하나로 합치고(정답을 모음),
  정답 칸 값이 JSON 목록이면 정답이 여럿이다. 문서 번호면 쉼표 · 세미콜론 · 세로줄 · 빈칸으로 나눈 번호도 정답 여럿이다.
- 정답이 가리키는 것(answer_by): 문서 번호(그 문서 · 같은 글 · 근접 중복 · 나눈 청크) · 원본 문서 번호(doc_key, 청크가 물려받음)
  · 원문 칸 값 · 답 글(학습 글에 그 글이 든 문서). 미리 보기가 앞 정답 몇 개로 종류마다 코퍼스에서 찾은 몫을 세어 가장 큰 것을 권한다.
- 재기(작업 ("retrieval", "eval_run")): 로드한 버전(학습이 끝날 때 저장한 문서 벡터)으로 질의마다 위 100을 찾고,
  정답마다 맞는 문서의 첫 순위를 잰다. 정답 하나 = 정답 묶음 하나이고 학습 평가와 같은 규칙으로 센다(training.score_query).
  지금 코퍼스에 맞는 문서가 없는 정답은 점수에서 빼고 '코퍼스에 없음'으로 센다(모델이 찾을 수 없으므로).
  점수: nDCG@10 · Recall@10 · MRR@10 · 모두 찾음@10(모든 정답을 위 10에서 찾은 질의의 몫) · 1위 · 정답 순위 칸.
"""

import asyncio
import json
import logging
import re
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from sqlalchemy import and_, func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from dent.modules.retrieval import service as retrieval_service
from dent.modules.retrieval import training
from dent.modules.retrieval.models import (
    EVAL_ANSWER_MAX_LENGTH,
    EVAL_MAX_ANSWERS,
    EVAL_MAX_QUERIES,
    EVAL_NAME_MAX_LENGTH,
    QUERY_MAX_LENGTH,
    Document,
    EvalAnswerBy,
    EvalQuery,
    EvalResult,
    EvalRun,
    EvalRunStatus,
    EvalSet,
)
from dent.system import jobs, serving, tables, uploads
from dent.system import training as training_service
from dent.system.exceptions import ConflictError, InvalidInputError, NotFoundError
from dent.system.models import TrainedModel
from dent.system.schemas import PREDICT_MAX_TEXTS, SEARCH_TOP_MAX, CellValue
from dent.system.text import normalize_text

logger = logging.getLogger("dent.retrieval.evaluating")

# 작업 종류
EVAL_RUN_JOB_KIND = "eval_run"

# 미리 보기에 보일 줄 수 · 정답 종류를 견줄 때 코퍼스에서 찾아 볼 앞 정답 수
PREVIEW_ROWS = 5
GUESS_SAMPLE = 200
# 질의마다 찾을 위 문서 수(이보다 아래의 정답은 '위 100 밖') · 모델 서버에 한 번에 보낼 질의 수
SEARCH_TOP = SEARCH_TOP_MAX
SEARCH_BATCH = PREDICT_MAX_TEXTS
# 결과 목록 한 쪽의 최대 줄 수 · 자세히의 문서 글 앞부분 글자 수
MAX_PAGE_SIZE = 200
SNIPPET_LENGTH = 300
# 답 글을 지금 코퍼스에서 찾을 때 한 번에 읽는 문서 수(문서 글을 모두 메모리에 두지 않게)
CORPUS_READ_BATCH = 5_000

# 칸 이름으로 짐작하는 질의 칸 · 정답 칸(소문자로 견줌, 앞의 것부터)
QUERY_COLUMN_NAMES = ("query", "question", "질의", "질문", "q", "text", "queries")
ANSWER_COLUMN_NAMES = (
    "answer",
    "answers",
    "정답",
    "답",
    "doc_id",
    "document_id",
    "docid",
    "corpus-id",
    "corpus_id",
    "pos",
    "positive",
    "positives",
    "context",
    "passage",
)
# 문서 번호 칸에서 번호 여럿을 나누는 글자
NUMBER_SEPARATORS = re.compile(r"[,;|\s]+")

EVAL_SET_NOT_FOUND_MESSAGE = "평가 데이터를 찾을 수 없습니다."
EVAL_RUN_NOT_FOUND_MESSAGE = "잰 기록을 찾을 수 없습니다."
EVAL_RESULT_NOT_FOUND_MESSAGE = "이 질의의 결과를 찾을 수 없습니다."
COLUMN_MISSING_MESSAGE = "'{column}' 칸이 파일에 없습니다."
SAME_COLUMN_MESSAGE = "질의 칸과 정답 칸이 같습니다."
NO_QUERIES_MESSAGE = "질의와 정답이 함께 있는 줄이 없습니다."
TOO_MANY_QUERIES_MESSAGE = f"평가 데이터는 질의 {EVAL_MAX_QUERIES:,}개까지입니다."
NOT_EMBEDDING_MESSAGE = "검색 임베딩 버전만 잴 수 있습니다."
NOT_DONE_MESSAGE = "다 학습한 버전만 잴 수 있습니다."
RUN_BUSY_MESSAGE = "이 평가 데이터를 이 버전으로 재는 중입니다."
UNEXPECTED_MESSAGE = "평가 데이터로 재는 중 뜻밖의 오류가 났습니다. 로그를 확인하세요."
INTERRUPTED_MESSAGE = "평가 데이터로 재기가 여러 번 중간에 끊겨 멈췄습니다. 다시 재 주세요."

# 결과 거르기: 모두 · 1위가 정답 아님 · 위 10에 정답 없음 · 코퍼스에 없는 정답이 있음
RESULT_FILTERS = ("all", "not_first", "miss", "missing")


@dataclass(frozen=True)
class ParsedFile:
    """평가 데이터 파일을 읽은 것."""

    # 열 이름들
    columns: list[str]
    # 고른(짐작한) 질의 칸 · 정답 칸. 짐작하지 못하면 None
    query_column: str | None
    answer_column: str | None
    # 데이터 줄 수 · 질의나 정답이 비어 건너뛴 줄 수
    rows: int
    skipped: int
    # (질의, 정답들) 처음 나온 차례. 같은 질의의 줄은 하나로 합쳤다.
    queries: list[tuple[str, list[str]]]
    # 앞 줄들 [{질의, 정답}] (미리 보기)
    sample: list[dict[str, str]]


@dataclass(frozen=True)
class KindMatch:
    """정답 종류 하나로 앞 정답들을 지금 코퍼스에서 찾아 본 것."""

    # 정답 종류
    answer_by: EvalAnswerBy
    # 찾아 본 정답 수 · 그 가운데 코퍼스에 맞는 문서가 있는 수
    sampled: int
    matched: int


@dataclass(frozen=True)
class EvalPreview:
    """평가 데이터 파일 미리 보기: 칸 · 짐작한 칸 · 수 · 정답 종류마다 찾은 몫 · 권하는 종류."""

    parsed: ParsedFile
    # 정답 종류마다 찾은 몫(종류 차례)
    kinds: list[KindMatch]
    # 권하는 정답 종류(찾은 몫이 가장 큰 것). 정답 칸이 없으면 None
    suggested: EvalAnswerBy | None


@dataclass(frozen=True)
class EvalSetSummary:
    """평가 데이터 한 벌과 잰 기록들(새것부터)."""

    eval_set: EvalSet
    runs: list[tuple[EvalRun, int]]


@dataclass
class _HitFacts:
    """찾은 문서 하나를 정답과 맞춰 보는 데 쓰는 값."""

    # 원본 문서 번호 · 원문 칸 값 · 정규화한 학습 글(답 글 정답일 때만)
    doc_key: str | None
    group_key: str | None
    text: str | None


@dataclass
class _Answer:
    """정답 하나를 코퍼스에 풀어 둔 것."""

    # 정답 묶음 열쇠(같은 열쇠의 정답은 하나로 센다)
    unit: str
    # 맞는 문서 번호(문서 번호 정답일 때). 다른 종류는 비움(찾은 문서의 칸 값으로 맞춘다)
    documents: set[int] = field(default_factory=set)
    # 지금 코퍼스에 맞는 문서가 없음
    missing: bool = False


# ---------- 파일 읽기 ----------


async def preview_file(
    db: AsyncSession,
    *,
    dataset_id: int,
    upload_id: str,
    sheet: str | None,
    query_column: str | None,
    answer_column: str | None,
) -> EvalPreview:
    """올린 파일을 평가 데이터로 읽어 본다: 칸 짐작 · 수 · 정답 종류마다 앞 정답을 코퍼스에서 찾은 몫.

    파일이 없으면 NotFoundError, 읽을 수 없거나 칸이 없으면 InvalidInputError.
    """
    await retrieval_service.get_dataset(db, dataset_id=dataset_id)
    path = await uploads.find_upload(db, upload_id=upload_id)
    parsed = await asyncio.to_thread(_parse_file, path, sheet, query_column, answer_column)
    if parsed.answer_column is None:
        return EvalPreview(parsed=parsed, kinds=[], suggested=None)
    sample = [answer for _query, answers in parsed.queries for answer in answers][:GUESS_SAMPLE]
    if not sample:
        return EvalPreview(parsed=parsed, kinds=[], suggested=None)
    kinds = []
    for answer_by in EvalAnswerBy:
        values = _expand(sample, answer_by=answer_by)
        resolved = await _resolve(db, dataset_id=dataset_id, answer_by=answer_by, answers=values)
        if answer_by == EvalAnswerBy.TEXT:
            await _mark_missing_texts(db, dataset_id=dataset_id, answers=values, resolved=resolved)
        matched = sum(1 for answer in resolved.values() if not answer.missing)
        kinds.append(KindMatch(answer_by=answer_by, sampled=len(values), matched=matched))
    best = max(kinds, key=lambda kind: (kind.matched / kind.sampled) if kind.sampled else 0.0)
    # 어느 종류로도 찾지 못하면 답 글로 둔다(문서 번호 · 칸 값이 아닌 글이 가장 흔하다)
    suggested = best.answer_by if best.matched else EvalAnswerBy.TEXT
    return EvalPreview(parsed=parsed, kinds=kinds, suggested=suggested)


def _parse_file(
    path: Path, sheet: str | None, query_column: str | None, answer_column: str | None
) -> ParsedFile:
    """파일을 표로 읽어 질의 · 정답으로 모은다(스레드에서). 고른 칸이 없으면 InvalidInputError."""
    table = tables.open_table(path, sheet=sheet)
    columns = table.columns
    for chosen in (query_column, answer_column):
        if chosen is not None and chosen not in columns:
            raise InvalidInputError(COLUMN_MISSING_MESSAGE.format(column=chosen))
    query_column = query_column or _guess(columns, QUERY_COLUMN_NAMES, skip=None)
    answer_column = answer_column or _guess(columns, ANSWER_COLUMN_NAMES, skip=query_column)
    if query_column is not None and query_column == answer_column:
        raise InvalidInputError(SAME_COLUMN_MESSAGE)
    gathered: dict[str, list[str]] = {}
    sample: list[dict[str, str]] = []
    rows = skipped = 0
    for _line, values in table.rows:
        rows += 1
        query = tables.to_text(values.get(query_column)) if query_column else ""
        answers = _answers_of(values.get(answer_column)) if answer_column else []
        if len(sample) < PREVIEW_ROWS:
            sample.append(
                {"query": query, "answer": tables.to_text(values.get(answer_column) or "")}
            )
        if not query or not answers or len(query) > QUERY_MAX_LENGTH:
            skipped += 1
            continue
        known = gathered.setdefault(query, [])
        for answer in answers:
            if answer not in known and len(known) < EVAL_MAX_ANSWERS:
                known.append(answer)
        if len(gathered) > EVAL_MAX_QUERIES:
            raise InvalidInputError(TOO_MANY_QUERIES_MESSAGE)
    return ParsedFile(
        columns=columns,
        query_column=query_column,
        answer_column=answer_column,
        rows=rows,
        skipped=skipped,
        queries=list(gathered.items()),
        sample=sample,
    )


def _guess(columns: list[str], names: tuple[str, ...], *, skip: str | None) -> str | None:
    """칸 이름으로 칸을 짐작한다(앞의 이름부터). 없으면 None."""
    lowered = {column.lower(): column for column in columns if column != skip}
    for name in names:
        if name in lowered:
            return lowered[name]
    return None


def _answers_of(value: CellValue) -> list[str]:
    """정답 칸 값 하나를 정답들로: JSON 목록이면 항목마다, 아니면 하나. 너무 긴 정답은 앞만 둔다."""
    text = tables.to_text(value)
    if not text:
        return []
    items: list[Any] = [text]
    if text.startswith("["):
        try:
            loaded = json.loads(text)
        except ValueError:
            loaded = None
        if isinstance(loaded, list):
            items = loaded
    answers = []
    for item in items:
        if isinstance(item, dict):
            # BEIR 모양 {"corpus-id": …} · {"id": …} · {"text": …}
            item = item.get("corpus-id") or item.get("id") or item.get("text")
        answer = tables.to_text(tables.cell_value(item))[:EVAL_ANSWER_MAX_LENGTH]
        if answer:
            answers.append(answer)
    return answers


def _expand(answers: Iterable[str], *, answer_by: EvalAnswerBy) -> list[str]:
    """정답 종류에 맞춰 정답을 편다: 문서 번호면 '12, 45'를 번호 둘로(모두 번호일 때만)."""
    expanded: list[str] = []
    for answer in answers:
        parts = [part for part in NUMBER_SEPARATORS.split(answer) if part]
        is_numbers = (
            answer_by == EvalAnswerBy.DOCUMENT and parts and all(p.isdigit() for p in parts)
        )
        for item in parts if is_numbers else [answer]:
            if item not in expanded:
                expanded.append(item)
    return expanded


# ---------- 평가 데이터 ----------


async def create_eval_set(
    db: AsyncSession,
    *,
    dataset_id: int,
    upload_id: str,
    sheet: str | None,
    query_column: str,
    answer_column: str,
    answer_by: EvalAnswerBy,
) -> EvalSet:
    """올린 파일을 평가 데이터로 넣고 올린 파일은 지운다.

    데이터셋 · 파일이 없으면 NotFoundError, 칸이 없거나 질의가 없거나 너무 많으면 InvalidInputError.
    """
    await retrieval_service.get_dataset(db, dataset_id=dataset_id)
    path = await uploads.find_upload(db, upload_id=upload_id)
    parsed = await asyncio.to_thread(_parse_file, path, sheet, query_column, answer_column)
    queries = [
        (query, _expand(answers, answer_by=answer_by)[:EVAL_MAX_ANSWERS])
        for query, answers in parsed.queries
    ]
    if not queries:
        raise InvalidInputError(NO_QUERIES_MESSAGE)
    file = await uploads.get_file(db, upload_id=upload_id)
    eval_set = EvalSet(
        dataset_id=dataset_id,
        name=file.original_name[:EVAL_NAME_MAX_LENGTH],
        answer_by=answer_by.value,
        columns={"query": query_column, "answer": answer_column, "sheet": sheet},
        query_count=len(queries),
        answer_count=sum(len(answers) for _query, answers in queries),
    )
    db.add(eval_set)
    await db.flush()
    await db.execute(
        pg_insert(EvalQuery),
        [
            {"eval_set_id": eval_set.id, "position": position, "text": query, "answers": answers}
            for position, (query, answers) in enumerate(queries)
        ],
    )
    await db.commit()
    # 원본은 평가 데이터에 옮겨 담았으니 지운다(가져오기와 같음). 못 지워도 하루 뒤 정리가 지운다.
    await uploads.discard_upload(db, upload_id=upload_id)
    return eval_set


async def get_eval_set(db: AsyncSession, *, dataset_id: int, eval_set_id: int) -> EvalSet:
    """데이터셋의 평가 데이터 한 벌. 없으면 NotFoundError."""
    eval_set = await db.get(EvalSet, eval_set_id)
    if eval_set is None or eval_set.dataset_id != dataset_id:
        raise NotFoundError(EVAL_SET_NOT_FOUND_MESSAGE)
    return eval_set


async def list_eval_sets(db: AsyncSession, *, dataset_id: int) -> list[EvalSetSummary]:
    """데이터셋의 평가 데이터(새것부터)와 잰 기록(새것부터, 버전 번호와 함께)."""
    await retrieval_service.get_dataset(db, dataset_id=dataset_id)
    sets = list(
        await db.scalars(
            select(EvalSet)
            .where(EvalSet.dataset_id == dataset_id)
            .order_by(EvalSet.created_at.desc(), EvalSet.id.desc())
        )
    )
    runs: dict[int, list[tuple[EvalRun, int]]] = {}
    if sets:
        for run, number in await db.execute(
            select(EvalRun, TrainedModel.number)
            .join(TrainedModel, TrainedModel.id == EvalRun.trained_model_id)
            .where(EvalRun.eval_set_id.in_([item.id for item in sets]))
            .order_by(EvalRun.created_at.desc(), EvalRun.id.desc())
        ):
            runs.setdefault(run.eval_set_id, []).append((run, int(number)))
    return [EvalSetSummary(eval_set=item, runs=runs.get(item.id, [])) for item in sets]


async def delete_eval_set(db: AsyncSession, *, dataset_id: int, eval_set_id: int) -> None:
    """평가 데이터와 그 잰 기록을 지운다. 재는 중이면 ConflictError, 없으면 NotFoundError."""
    eval_set = await get_eval_set(db, dataset_id=dataset_id, eval_set_id=eval_set_id)
    busy = await db.scalar(
        select(func.count())
        .select_from(EvalRun)
        .where(EvalRun.eval_set_id == eval_set.id, EvalRun.status.in_(_BUSY_STATUSES))
    )
    if busy:
        raise ConflictError(RUN_BUSY_MESSAGE)
    await db.delete(eval_set)
    await db.commit()


# 재는 중으로 보는 상태
_BUSY_STATUSES = (EvalRunStatus.PENDING.value, EvalRunStatus.RUNNING.value)


# ---------- 재기 ----------


async def start_eval_run(
    db: AsyncSession, *, dataset_id: int, eval_set_id: int, number: int
) -> EvalRun:
    """평가 데이터를 로드한 버전 하나로 재는 작업을 넣는다.

    없으면 NotFoundError, 검색 버전이 아니거나 다 학습하지 않았으면 InvalidInputError,
    로드되어 있지 않거나 같은 버전으로 재는 중이면 ConflictError.
    """
    eval_set = await get_eval_set(db, dataset_id=dataset_id, eval_set_id=eval_set_id)
    model = await training_service.get_model(db, dataset_id=dataset_id, number=number)
    if training_service.task_of(model) != training_service.TASK_EMBEDDING:
        raise InvalidInputError(NOT_EMBEDDING_MESSAGE)
    if model.status != "done":
        raise InvalidInputError(NOT_DONE_MESSAGE)
    if model.id not in await serving.loaded_model_ids(db):
        raise ConflictError(serving.NOT_LOADED_MESSAGE)
    busy = await db.scalar(
        select(func.count())
        .select_from(EvalRun)
        .where(
            EvalRun.eval_set_id == eval_set.id,
            EvalRun.trained_model_id == model.id,
            EvalRun.status.in_(_BUSY_STATUSES),
        )
    )
    if busy:
        raise ConflictError(RUN_BUSY_MESSAGE)
    run = EvalRun(eval_set_id=eval_set.id, trained_model_id=model.id)
    db.add(run)
    await db.flush()
    await jobs.enqueue_job(
        db,
        module=retrieval_service.MODULE_NAME,
        kind=EVAL_RUN_JOB_KIND,
        params={"run_id": run.id},
        dataset_id=dataset_id,
    )
    await db.commit()
    return run


async def run_eval(
    db: AsyncSession,
    *,
    run_id: int,
    job_id: int,
    transport: httpx.AsyncBaseTransport | None = None,
) -> None:
    """잰 한 번을 끝까지 한다: 위 100 찾기 → 정답마다 첫 순위 → 점수 · 결과 저장.

    로드되어 있지 않거나 준비 전이면 ConflictError, 모델 서버가 답하지 않으면 ExternalServiceError(부른 쪽이 실패로 적는다).
    transport는 테스트가 모델 서버 대신 가짜를 줄 때만.
    """
    started = time.perf_counter()
    run = await db.get(EvalRun, run_id)
    if run is None:
        raise NotFoundError(EVAL_RUN_NOT_FOUND_MESSAGE)
    eval_set = await db.get(EvalSet, run.eval_set_id)
    model = await db.get(TrainedModel, run.trained_model_id)
    assert eval_set is not None and model is not None
    answer_by = EvalAnswerBy(eval_set.answer_by)
    run.status = EvalRunStatus.RUNNING.value
    queries = list(
        await db.scalars(
            select(EvalQuery)
            .where(EvalQuery.eval_set_id == eval_set.id)
            .order_by(EvalQuery.position, EvalQuery.id)
        )
    )
    await jobs.start_phase(db, job_id=job_id, phase="찾기", total=len(queries))
    await db.commit()

    hits: list[list[tuple[int, float]]] = []
    documents = 0
    queries_cut = 0
    for start in range(0, len(queries), SEARCH_BATCH):
        batch = queries[start : start + SEARCH_BATCH]
        found = await serving.search(
            db,
            dataset_id=model.dataset_id,
            number=model.number,
            texts=[query.text for query in batch],
            top=SEARCH_TOP,
            transport=transport,
        )
        queries_cut += sum(row.cut > 0 for row in found.rows)
        documents = found.documents
        hits.extend(row.hits for row in found.rows)
        await jobs.set_progress(db, job_id=job_id, done=len(hits), total=len(queries))
        await db.commit()

    all_answers = sorted({answer for query in queries for answer in query.answers})
    resolved = await _resolve(
        db, dataset_id=model.dataset_id, answer_by=answer_by, answers=all_answers
    )
    facts = await _hit_facts(
        db, answer_by=answer_by, ids={doc for row in hits for doc, _score in row}
    )
    if answer_by == EvalAnswerBy.TEXT:
        # 위 100에서 찾지 못한 답 글만 지금 코퍼스를 훑어 '코퍼스에 없음'을 가른다(훑기는 비싸다).
        seen = {
            answer
            for query, row in zip(queries, hits, strict=True)
            for answer in query.answers
            if _first_rank(resolved[answer], row, facts, answer_by=answer_by) is not None
        }
        await _mark_missing_texts(
            db,
            dataset_id=model.dataset_id,
            answers=[a for a in all_answers if a not in seen],
            resolved=resolved,
        )

    scores: list[training.QueryScore] = []
    values: list[dict[str, Any]] = []
    missing_answers = all_found = 0
    for query, row in zip(queries, hits, strict=True):
        found_list: list[dict[str, Any]] = []
        ranks: dict[int, int] = {}
        grades: dict[int, int] = {}
        units: dict[int, int] = {}
        unit_ids: dict[str, int] = {}
        for index, answer in enumerate(query.answers):
            item = resolved[answer]
            rank = _first_rank(item, row, facts, answer_by=answer_by)
            found_list.append({"rank": rank, "missing": item.missing})
            if item.missing:
                missing_answers += 1
                continue
            grades[index] = 1
            units[index] = unit_ids.setdefault(item.unit, len(unit_ids))
            if rank is not None:
                ranks[index] = rank
        scored = bool(grades)
        score = training.score_query(ranks, grades, units) if scored else None
        if score is not None:
            scores.append(score)
        unit_rank, _grades = training.answer_units(ranks, grades, units)
        is_all_found = (
            scored
            and len(unit_rank) == len(set(units.values()))
            and all(rank <= training.RANK_AT for rank in unit_rank.values())
        )
        all_found += int(is_all_found)
        values.append(
            {
                "eval_run_id": run.id,
                "eval_query_id": query.id,
                "scored": scored,
                "rank": score.rank if score and score.rank <= SEARCH_TOP else None,
                "ndcg": score.ndcg if score else 0.0,
                "recall": score.recall if score else 0.0,
                "all_found": is_all_found,
                "found": found_list,
                "top": [[doc, value] for doc, value in row[: training.RANK_AT]],
            }
        )
    if values:
        await db.execute(pg_insert(EvalResult), values)
    metrics = training.summarize(scores)
    evaluated = len(scores)
    documents_now = await db.scalar(
        select(func.count())
        .select_from(Document)
        .where(Document.dataset_id == model.dataset_id, retrieval_service.DOCUMENT_ACTIVE)
    )
    metrics.update(
        {
            "queries": len(queries),
            "all_found_at_10": round(all_found / evaluated, 4) if evaluated else 0.0,
            "first": metrics["rank_buckets"]["1"],
            "unscored": len(queries) - evaluated,
            "queries_cut": queries_cut,
            "length_check": (model.metrics or {}).get("length_check"),
            "answers": sum(len(query.answers) for query in queries),
            "missing_answers": missing_answers,
            "documents": documents,
            "documents_now": int(documents_now or 0),
            "seconds": round(time.perf_counter() - started, 1),
        }
    )
    metrics["board"].append({"name": "모두 찾음@10", "value": metrics["all_found_at_10"]})
    run.metrics = metrics
    run.status = EvalRunStatus.DONE.value
    run.finished_at = datetime.now(UTC)
    await jobs.finish_job(
        db,
        job_id=job_id,
        result={"evaluated": evaluated, "ndcg_at_10": metrics["ndcg_at_10"]},
    )
    await db.commit()


async def fail_eval_run(db: AsyncSession, *, run_id: int, message: str) -> None:
    """잰 한 번을 실패로 적는다(이미 끝났으면 그대로). 커밋한다."""
    run = await db.get(EvalRun, run_id)
    if run is None or run.status == EvalRunStatus.DONE:
        return
    run.status = EvalRunStatus.FAILED.value
    run.error = message
    run.finished_at = datetime.now(UTC)
    await db.commit()


def _first_rank(
    answer: _Answer,
    row: list[tuple[int, float]],
    facts: dict[int, _HitFacts],
    *,
    answer_by: EvalAnswerBy,
) -> int | None:
    """정답에 맞는 첫 문서의 순위(1부터). 위 문서에 없으면 None."""
    for rank, (document, _score) in enumerate(row, start=1):
        if _matches(answer, document, facts.get(document), answer_by=answer_by):
            return rank
    return None


def _matches(
    answer: _Answer, document: int, fact: _HitFacts | None, *, answer_by: EvalAnswerBy
) -> bool:
    """찾은 문서가 정답에 맞는지."""
    if answer_by == EvalAnswerBy.DOCUMENT:
        return document in answer.documents
    if fact is None:
        return False
    if answer_by == EvalAnswerBy.DOC_KEY:
        return fact.doc_key == answer.unit
    if answer_by == EvalAnswerBy.ORIGIN:
        return fact.group_key == answer.unit
    return fact.text is not None and answer.unit in fact.text


async def _resolve(
    db: AsyncSession, *, dataset_id: int, answer_by: EvalAnswerBy, answers: list[str]
) -> dict[str, _Answer]:
    """정답마다 정답 묶음 · 맞는 문서 · 지금 코퍼스에 없는지를 푼다.

    답 글은 묶음 열쇠만 정한다(코퍼스를 훑는 것은 비싸서 필요한 것만 _mark_missing_texts가 훑는다).
    """
    if not answers:
        return {}
    if answer_by == EvalAnswerBy.DOCUMENT:
        return await _resolve_documents(db, dataset_id=dataset_id, answers=answers)
    if answer_by == EvalAnswerBy.TEXT:
        return {answer: _Answer(unit=normalize_text(answer)) for answer in answers}
    column = Document.doc_key if answer_by == EvalAnswerBy.DOC_KEY else Document.group_key
    present = set(
        await db.scalars(
            select(column)
            .distinct()
            .where(
                Document.dataset_id == dataset_id,
                retrieval_service.DOCUMENT_ACTIVE,
                column.in_(answers),
            )
        )
    )
    return {answer: _Answer(unit=answer, missing=answer not in present) for answer in answers}


async def _resolve_documents(
    db: AsyncSession, *, dataset_id: int, answers: list[str]
) -> dict[str, _Answer]:
    """문서 번호 정답: 그 문서의 중복 묶음(같은 글 · 근접 중복) · 나눈 청크가 맞는 문서다."""
    numbers = {answer: int(answer) for answer in answers if answer.isdigit()}
    rows = {
        document_id: (source_id, replaced, trashed)
        for document_id, source_id, replaced, trashed in await db.execute(
            select(
                Document.id,
                Document.source_document_id,
                Document.replaced_at.is_not(None),
                Document.trashed_at.is_not(None),
            ).where(Document.dataset_id == dataset_id)
        )
    }
    group_of = await retrieval_service.duplicate_groups(db, dataset_id=dataset_id)
    members: dict[int, set[int]] = {}
    for document_id, root in group_of.items():
        members.setdefault(root, set()).add(document_id)
    children: dict[int, list[int]] = {}
    for document_id, (source_id, _replaced, _trashed) in rows.items():
        if source_id is not None:
            children.setdefault(source_id, []).append(document_id)

    def active_under(document_id: int) -> set[int]:
        # 나누기로 가린 원문이면 지금 코퍼스에 있는 청크들(청크를 다시 나눈 것도)
        found: set[int] = set()
        stack = [document_id]
        seen: set[int] = set()
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            if current in group_of:
                found |= members[group_of[current]]
            stack.extend(children.get(current, []))
        return found

    resolved: dict[str, _Answer] = {}
    for answer in answers:
        number = numbers.get(answer)
        if number is None or number not in rows:
            resolved[answer] = _Answer(unit=f"?{answer}", missing=True)
            continue
        documents = active_under(number)
        root = group_of.get(number, number)
        # 휴지통 · 지운 문서도 그 문서 자체는 맞는 문서로 둔다(버전의 문서 벡터는 학습 때의 코퍼스)
        resolved[answer] = _Answer(
            unit=str(root), documents=documents | {number}, missing=not documents
        )
    return resolved


async def _mark_missing_texts(
    db: AsyncSession, *, dataset_id: int, answers: list[str], resolved: dict[str, _Answer]
) -> None:
    """답 글 정답 가운데 지금 코퍼스의 학습 글 어디에도 없는 것을 '코퍼스에 없음'으로 적는다."""
    left = {resolved[answer].unit for answer in answers}
    if not left:
        return
    present: set[str] = set()
    last_id = 0
    while left - present:
        batch = list(
            await db.execute(
                select(Document.id, retrieval_service.DOCUMENT_INPUT)
                .where(
                    Document.dataset_id == dataset_id,
                    retrieval_service.DOCUMENT_ACTIVE,
                    Document.id > last_id,
                )
                .order_by(Document.id)
                .limit(CORPUS_READ_BATCH)
            )
        )
        if not batch:
            break
        last_id = batch[-1][0]
        # 문서 글을 하나로 이어 한 번에 찾는다(문서마다 견주는 것보다 훨씬 빠르다). 이음 글자는 정답에 없다.
        joined = "\x00".join(normalize_text(text) for _id, text in batch)
        present |= {unit for unit in left - present if unit in joined}
    for answer in answers:
        resolved[answer].missing = resolved[answer].unit not in present


async def _hit_facts(
    db: AsyncSession, *, answer_by: EvalAnswerBy, ids: set[int]
) -> dict[int, _HitFacts]:
    """찾은 문서들의 원본 문서 번호 · 원문 칸 값 · (답 글 정답이면) 정규화한 학습 글."""
    if not ids or answer_by == EvalAnswerBy.DOCUMENT:
        return {}
    with_text = answer_by == EvalAnswerBy.TEXT
    facts: dict[int, _HitFacts] = {}
    for document_id, doc_key, group_key, text in await db.execute(
        select(
            Document.id,
            Document.doc_key,
            Document.group_key,
            retrieval_service.DOCUMENT_INPUT if with_text else Document.doc_key,
        ).where(Document.id.in_(ids))
    ):
        facts[document_id] = _HitFacts(
            doc_key=doc_key, group_key=group_key, text=normalize_text(text) if with_text else None
        )
    return facts


# ---------- 읽기 ----------


async def get_eval_run(db: AsyncSession, *, dataset_id: int, run_id: int) -> tuple[EvalRun, int]:
    """잰 한 번과 버전 번호. 데이터셋의 것이 아니면 NotFoundError."""
    row = (
        await db.execute(
            select(EvalRun, TrainedModel.number)
            .join(TrainedModel, TrainedModel.id == EvalRun.trained_model_id)
            .join(EvalSet, EvalSet.id == EvalRun.eval_set_id)
            .where(EvalRun.id == run_id, EvalSet.dataset_id == dataset_id)
        )
    ).first()
    if row is None:
        raise NotFoundError(EVAL_RUN_NOT_FOUND_MESSAGE)
    return row[0], int(row[1])


async def delete_eval_run(db: AsyncSession, *, dataset_id: int, run_id: int) -> None:
    """잰 기록 하나를 지운다. 재는 중이면 ConflictError, 없으면 NotFoundError."""
    run, _number = await get_eval_run(db, dataset_id=dataset_id, run_id=run_id)
    if run.status in _BUSY_STATUSES:
        raise ConflictError(RUN_BUSY_MESSAGE)
    await db.delete(run)
    await db.commit()


@dataclass(frozen=True)
class ResultRow:
    """결과 목록의 한 줄."""

    result: EvalResult
    text: str
    answers: list[str]


async def list_results(
    db: AsyncSession, *, dataset_id: int, run_id: int, result: str, limit: int, offset: int
) -> tuple[list[ResultRow], int, dict[str, int]]:
    """잰 한 번의 질의 결과(틀린 것 먼저: 첫 정답 순위가 낮은 것부터, 파일 차례), 거른 수, 거르기마다 수."""
    run, _number = await get_eval_run(db, dataset_id=dataset_id, run_id=run_id)
    if result not in RESULT_FILTERS:
        raise InvalidInputError(f"거르기는 {' · '.join(RESULT_FILTERS)} 가운데 하나입니다.")
    is_scored = EvalResult.scored.is_(True)
    conditions = {
        "all": None,
        "not_first": and_(is_scored, func.coalesce(EvalResult.rank, 0) != 1),
        "miss": and_(is_scored, func.coalesce(EvalResult.rank, SEARCH_TOP + 1) > training.RANK_AT),
        # 정답 가운데 하나라도 '코퍼스에 없음'인 질의(JSONB 목록 포함)
        "missing": EvalResult.found.contains([{"missing": True}]),
    }
    counts: dict[str, int] = {}
    for key, condition in conditions.items():
        statement = (
            select(func.count()).select_from(EvalResult).where(EvalResult.eval_run_id == run.id)
        )
        if condition is not None:
            statement = statement.where(condition)
        counts[key] = int(await db.scalar(statement) or 0)
    statement = (
        select(EvalResult, EvalQuery.text, EvalQuery.answers)
        .join(EvalQuery, EvalQuery.id == EvalResult.eval_query_id)
        .where(EvalResult.eval_run_id == run.id)
    )
    if conditions[result] is not None:
        statement = statement.where(conditions[result])
    statement = (
        statement.order_by(
            EvalResult.scored.desc(),
            func.coalesce(EvalResult.rank, SEARCH_TOP + 1).desc(),
            EvalQuery.position,
            EvalQuery.id,
        )
        .limit(min(limit, MAX_PAGE_SIZE))
        .offset(offset)
    )
    rows = [
        ResultRow(result=item, text=text, answers=list(answers))
        for item, text, answers in await db.execute(statement)
    ]
    return rows, counts[result], counts


@dataclass(frozen=True)
class ResultHit:
    """자세히의 위 문서 하나."""

    rank: int
    document_id: int
    score: float
    text: str
    # 이 문서가 맞는 정답 차례들
    answers: list[int]


@dataclass(frozen=True)
class ResultDetail:
    """질의 하나의 결과 자세히: 정답마다 순위 · 위 10(맞는 정답 표시)."""

    row: ResultRow
    hits: list[ResultHit]


async def result_detail(
    db: AsyncSession, *, dataset_id: int, run_id: int, eval_query_id: int
) -> ResultDetail:
    """질의 하나의 결과 자세히. 없으면 NotFoundError."""
    run, _number = await get_eval_run(db, dataset_id=dataset_id, run_id=run_id)
    eval_set = await db.get(EvalSet, run.eval_set_id)
    assert eval_set is not None
    row = (
        await db.execute(
            select(EvalResult, EvalQuery.text, EvalQuery.answers)
            .join(EvalQuery, EvalQuery.id == EvalResult.eval_query_id)
            .where(EvalResult.eval_run_id == run.id, EvalResult.eval_query_id == eval_query_id)
        )
    ).first()
    if row is None:
        raise NotFoundError(EVAL_RESULT_NOT_FOUND_MESSAGE)
    result, text, answers = row
    answer_by = EvalAnswerBy(eval_set.answer_by)
    answers = list(answers)
    resolved = await _resolve(
        db, dataset_id=dataset_id, answer_by=answer_by, answers=sorted(set(answers))
    )
    top = [(int(doc), float(score)) for doc, score in result.top]
    ids = {doc for doc, _score in top}
    facts = await _hit_facts(db, answer_by=answer_by, ids=ids)
    texts = {
        document_id: value
        for document_id, value in await db.execute(
            select(Document.id, retrieval_service.DOCUMENT_INPUT).where(Document.id.in_(ids))
        )
    }
    hits = [
        ResultHit(
            rank=rank,
            document_id=document,
            score=score,
            text=(texts.get(document) or "")[:SNIPPET_LENGTH],
            answers=[
                index
                for index, answer in enumerate(answers)
                if _matches(resolved[answer], document, facts.get(document), answer_by=answer_by)
            ],
        )
        for rank, (document, score) in enumerate(top, start=1)
    ]
    return ResultDetail(row=ResultRow(result=result, text=text, answers=answers), hits=hits)
