"""분석 (작업 ("evaluation", "analysis")): 근접 중복 과제 · 학습 데이터 대조 · 판정 모델 판정을 한 번에 만든다.

1. 임베딩 (연결됐을 때): 과제 글 · 학습 데이터 글. 캐시에 없는 것만 계산한다(모든 모듈이 같은 캐시를 쓴다).
2. 근접 중복 과제: 과제 글 벡터의 이웃 가운데 코사인 ≥ NEAR_DUPLICATE_SIMILARITY인 쌍 (글이 같은 쌍은 해시가 잡는다).
3. 학습 데이터 대조 (학습 데이터가 있을 때): 8-gram(과제가 문항, 학습 글이 학습 데이터) → 걸리지 않은 학습 글은
   임베딩 후보(코사인 ≥ 0.65 위 3)를 LLM에 같은 문제인지 묻는다. LLM이 없거나 실패하면 거의 같은 글(≥ 0.9)만 본다.
4. 판정 모델 판정 (연결됐을 때): 원본 실행마다 단계 질문 · 과제 성공을 선택지 순서를 바꿔 두 번 묻는다(한 요청에 두 순서를
   함께 싣는다). 상한(MAX_DECISION_MODEL_ITEMS)을 넘으면 실행 번호 순으로 앞의 것만 묻고 표본으로 적는다.
연결이 없거나 실패한 부분은 건너뛰고 그 상태를 요약(checks)에 적는다(분석은 끝난다). 멈추라고 하면 멈춘다.
다 만든 분석은 데이터셋마다 하나다(새 분석이 다 되면 앞의 분석과 그 판정 모델 판정 · 쌍 · 대조를 지운다).
"""

import asyncio
import itertools
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import httpx
import numpy as np
from sqlalchemy import delete, func, insert, select
from sqlalchemy.ext.asyncio import AsyncSession

from tada.modules.evaluation import problems
from tada.modules.evaluation import service as evaluation_service
from tada.modules.evaluation.models import (
    ANALYSIS_BUILDING_STATUSES,
    Analysis,
    AnalysisStatus,
    Contamination,
    ContaminationMethod,
    Judge,
    NearDuplicate,
    Question,
    Reference,
    Run,
    Source,
    Task,
    Verdict,
)
from tada.modules.evaluation.steps import (
    choices_of,
    decision_model_question,
    positive_of,
    state_of,
    steps_of,
)
from tada.system import connections, contamination, decision_model, embedding, jobs, neighbors
from tada.system.db import flush_or_conflict
from tada.system.exceptions import ConflictError, ExternalServiceError, InvalidInputError
from tada.system.models import Connection, ConnectionRole
from tada.system.text import normalize_text

ANALYSIS_JOB_KIND = "analysis"

# 작업 단계
PHASE_EMBEDDING = "embedding"
PHASE_CONTAMINATION = "contamination"
PHASE_JUDGING = "judging"
PHASE_SAVING = "saving"

# 근접 중복 과제로 보는 코사인 (검색의 근접 중복 문서와 같다: 말만 조금 다른 같은 과제)
NEAR_DUPLICATE_SIMILARITY = 0.95

# 과제마다 볼 이웃 수
NEAR_NEIGHBORS = 10

# 임베딩할 글의 최대 글자 수
EMBED_TEXT_MAX_CHARS = 4_000

# 분석 한 번에 판정 모델에 묻는 판정의 상한 (질문 하나 = 한 판정, 두 순서는 한 요청). 넘으면 앞의 실행만 표본으로.
MAX_DECISION_MODEL_ITEMS = 3_000

# 판정 모델 진행률을 적는 간격(요청 수)
DECISION_MODEL_PROGRESS_EVERY = 20

# 두 순서 가운데 거꾸로 물은 질문의 이름 뒤에 붙이는 것 (한 요청에 두 순서를 함께 싣는다)
SWAPPED_SUFFIX = "__swapped"

# 판정 모델 상태 (요약의 checks["decision_model"]["status"])
DECISION_MODEL_JUDGED = problems.DECISION_MODEL_JUDGED
DECISION_MODEL_NOT_CONNECTED = "not_connected"
DECISION_MODEL_FAILED = "failed"

NOTHING_TO_ANALYZE_MESSAGE = "분석할 과제가 없습니다."
NOTHING_CONNECTED_MESSAGE = "임베딩 · 판정 모델이 연결되지 않았고 대조할 학습 데이터도 없습니다. 설정 › 시스템 모델에서 먼저 등록해 주세요."
ALREADY_BUILDING_MESSAGE = "분석을 이미 만드는 중입니다."
NOT_BUILDING_MESSAGE = "만드는 중인 분석이 없습니다."


@dataclass(frozen=True)
class AnalysisState:
    """분석 상태: 다 만든 것 · 도는(또는 막 끝난) 것 · 분석 이후 데이터셋이 바뀌었는지."""

    done: Analysis | None
    run: Analysis | None
    outdated: bool


@dataclass(frozen=True)
class DecisionModelItem:
    """판정 모델에 물을 단계 하나: 실행 · 단계(메시지 자리, 과제 성공이면 None) · 질문들."""

    run_id: int
    turn: int | None
    questions: tuple[Question, ...]


# ---------- 시작 · 상태 · 멈추기 (API) ----------


async def start_analysis(db: AsyncSession, *, dataset_id: int) -> AnalysisState:
    """분석 만들기를 대기열에 넣는다.

    데이터셋이 없으면 NotFoundError, 과제가 없거나 할 수 있는 일이 없으면 InvalidInputError,
    이미 만드는 중이면 ConflictError.
    """
    await evaluation_service.get_dataset(db, dataset_id=dataset_id)
    if await _building(db, dataset_id=dataset_id) is not None:
        raise ConflictError(ALREADY_BUILDING_MESSAGE)
    if await problems.count(db, problems.active_tasks(dataset_id)) == 0:
        raise InvalidInputError(NOTHING_TO_ANALYZE_MESSAGE)
    has_connection = any(
        [
            await connections.get_connection(db, role=ConnectionRole.EMBEDDING),
            await connections.get_connection(db, role=ConnectionRole.DECISION_MODEL),
        ]
    )
    has_references = await db.scalar(
        select(Reference.id).where(Reference.dataset_id == dataset_id).limit(1)
    )
    if not has_connection and has_references is None:
        raise InvalidInputError(NOTHING_CONNECTED_MESSAGE)
    await db.execute(
        delete(Analysis).where(
            Analysis.dataset_id == dataset_id,
            Analysis.status.in_((AnalysisStatus.FAILED, AnalysisStatus.CANCELED)),
        )
    )
    analysis = Analysis(dataset_id=dataset_id)
    db.add(analysis)
    # 두 창에서 동시에 눌러도 부분 UNIQUE 인덱스가 둘째를 막는다.
    await flush_or_conflict(db, message=ALREADY_BUILDING_MESSAGE)
    job = await jobs.enqueue_job(
        db,
        module=evaluation_service.MODULE_NAME,
        kind=ANALYSIS_JOB_KIND,
        params={"analysis_id": analysis.id},
        dataset_id=dataset_id,
    )
    analysis.job_id = job.id
    await db.commit()
    return await get_analysis_state(db, dataset_id=dataset_id)


async def get_analysis_state(db: AsyncSession, *, dataset_id: int) -> AnalysisState:
    """다 만든 분석, 그 뒤의 시도, 분석 이후 바뀌었는지. 데이터셋이 없으면 NotFoundError."""
    await evaluation_service.get_dataset(db, dataset_id=dataset_id)
    rows = list(
        await db.scalars(
            select(Analysis)
            .where(Analysis.dataset_id == dataset_id)
            .order_by(Analysis.id.desc())
            .execution_options(populate_existing=True)
        )
    )
    done = next((row for row in rows if row.status == AnalysisStatus.DONE), None)
    latest = rows[0] if rows else None
    run = latest if latest is not None and latest is not done else None
    outdated = False
    if done is not None:
        # 분석은 과제 · 실행 · 학습 데이터 글로만 만든다(사람 판정은 진단이 그때그때 센다).
        # 그래서 판정을 적어 데이터셋 수정 시각이 바뀌어도 오래된 것으로 보지 않고, 넣은 것이 바뀐 때만 본다.
        outdated = await signature(db, dataset_id=dataset_id) != done.checks.get("signature")
    return AnalysisState(done=done, run=run, outdated=outdated)


async def signature(db: AsyncSession, *, dataset_id: int) -> dict[str, int]:
    """분석에 넣는 것의 표시: 평가 과제 · 실행 · 학습 데이터 글의 수와 가장 큰 번호."""
    tasks = problems.active_tasks(dataset_id).subquery()
    runs = problems.active_runs(dataset_id).subquery()
    task_count, last_task = (
        await db.execute(select(func.count(), func.coalesce(func.max(tasks.c.id), 0)))
    ).one()
    run_count, last_run = (
        await db.execute(select(func.count(), func.coalesce(func.max(runs.c.id), 0)))
    ).one()
    reference_count, last_reference = (
        await db.execute(
            select(func.count(), func.coalesce(func.max(Reference.id), 0)).where(
                Reference.dataset_id == dataset_id
            )
        )
    ).one()
    return {
        "tasks": int(task_count),
        "last_task": int(last_task),
        "runs": int(run_count),
        "last_run": int(last_run),
        "references": int(reference_count),
        "last_reference": int(last_reference),
    }


async def cancel_analysis(db: AsyncSession, *, dataset_id: int) -> AnalysisState:
    """만드는 중인 분석을 멈춘다. 없으면 ConflictError."""
    await evaluation_service.get_dataset(db, dataset_id=dataset_id)
    building = await _building(db, dataset_id=dataset_id)
    if building is None:
        raise ConflictError(NOT_BUILDING_MESSAGE)
    is_stopped_now = building.job_id is None or await jobs.request_cancel(
        db, job_id=building.job_id
    )
    if is_stopped_now:
        building.status = AnalysisStatus.CANCELED
        building.finished_at = datetime.now(UTC)
    await db.commit()
    return await get_analysis_state(db, dataset_id=dataset_id)


# ---------- 만들기 (작업 실행기) ----------


async def build_analysis(
    db: AsyncSession,
    *,
    analysis_id: int,
    job_id: int,
    transport: httpx.AsyncBaseTransport | None = None,
    decision_model_transport: httpx.AsyncBaseTransport | None = None,
    llm_transport: httpx.AsyncBaseTransport | None = None,
) -> None:
    """분석 하나를 처음부터 끝까지 만든다. 멈추라고 하면 멈춘 것으로 끝낸다.

    transport · decision_model_transport · llm_transport는 테스트가 가짜 임베딩 · 판정 모델 · LLM을 줄 때만.
    """
    analysis = await _get(db, analysis_id=analysis_id)
    dataset_id = analysis.dataset_id
    dataset = await evaluation_service.get_dataset(db, dataset_id=dataset_id)
    if await _stop_if_canceled(db, analysis=analysis, job_id=job_id):
        return
    tasks = [
        (int(task_id), str(text), str(text_hash))
        for task_id, text, text_hash in await db.execute(
            select(Task.id, Task.text, Task.text_hash)
            .where(Task.id.in_(problems.active_tasks(dataset_id)))
            .order_by(Task.id)
        )
    ]
    if not tasks:
        raise InvalidInputError(NOTHING_TO_ANALYZE_MESSAGE)
    references = [
        (int(ref_id), str(text), str(text_hash))
        for ref_id, text, text_hash in await db.execute(
            select(Reference.id, Reference.text, Reference.text_hash)
            .where(Reference.dataset_id == dataset_id)
            .order_by(Reference.id)
        )
    ]
    analysis.status = AnalysisStatus.RUNNING
    analysis.checks = {}
    analysis.error = None
    analysis.finished_at = None
    analysis.task_count = len(tasks)
    analysis.run_count = await problems.count(db, problems.active_runs(dataset_id))
    analysis.dataset_updated_at = dataset.updated_at
    await db.commit()
    checks: dict[str, Any] = {"signature": await signature(db, dataset_id=dataset_id)}

    # 1. 임베딩
    vectors = await _embed(
        db,
        analysis=analysis,
        job_id=job_id,
        texts=[(text_hash, text) for _, text, text_hash in [*tasks, *references]],
        transport=transport,
        checks=checks,
    )
    if vectors is _CANCELED:
        return
    task_vectors = (
        vectors[[_index(vectors, h) for _, _, h in tasks]] if vectors is not None else None
    )
    reference_vectors = (
        vectors[[_index(vectors, h) for _, _, h in references]]
        if vectors is not None and references
        else None
    )

    # 2. 근접 중복 과제
    near_pairs: list[tuple[int, int, float]] = []
    if task_vectors is not None:
        near_pairs = await asyncio.to_thread(_near_pairs, tasks, task_vectors)
        checks["near"] = {"pairs": len(near_pairs)}

    # 3. 학습 데이터 대조
    found: dict[int, dict[str, Any]] = {}
    if references:
        await jobs.start_phase(db, job_id=job_id, phase=PHASE_CONTAMINATION, total=None)
        await db.commit()
        found, contamination_facts = await _contamination(
            db,
            job_id=job_id,
            tasks=tasks,
            references=references,
            task_vectors=task_vectors,
            reference_vectors=reference_vectors,
            llm_transport=llm_transport,
        )
        checks["contamination"] = {"done": True, **contamination_facts}
    else:
        checks["contamination"] = {"done": False}
    if await _stop_if_canceled(db, analysis=analysis, job_id=job_id):
        return

    # 4. 판정 모델 판정
    judged = await _judge(
        db,
        analysis=analysis,
        job_id=job_id,
        tasks={task_id: text for task_id, text, _ in tasks},
        transport=decision_model_transport,
    )
    if judged is None:
        return
    verdict_rows, decision_model_state = judged
    checks["decision_model"] = decision_model_state

    # 5. 저장
    await jobs.start_phase(db, job_id=job_id, phase=PHASE_SAVING, total=None)
    await _clear(db, analysis_id=analysis_id)
    if near_pairs:
        await db.execute(
            insert(NearDuplicate),
            [
                {"analysis_id": analysis_id, "task_a": a, "task_b": b, "similarity": similarity}
                for a, b, similarity in near_pairs
            ],
        )
    if found:
        await db.execute(
            insert(Contamination),
            [
                {"analysis_id": analysis_id, "task_id": task_id, **row}
                for task_id, row in found.items()
            ],
        )
    for chunk in itertools.batched(verdict_rows, 5_000):
        await db.execute(
            insert(Verdict),
            [{**row, "dataset_id": dataset_id, "analysis_id": analysis_id} for row in chunk],
        )
    analysis.checks = checks
    analysis.status = AnalysisStatus.DONE
    analysis.finished_at = datetime.now(UTC)
    # 다 만든 분석은 데이터셋마다 하나다. 앞의 분석과 실패 · 취소한 시도를 지운다(판정 모델 판정 · 쌍 · 대조도 함께).
    await db.execute(
        delete(Analysis).where(Analysis.dataset_id == dataset_id, Analysis.id != analysis_id)
    )
    await jobs.finish_job(
        db,
        job_id=job_id,
        result={
            "analysis_id": analysis_id,
            "tasks": len(tasks),
            "near_pairs": len(near_pairs),
            "contaminated": len(found),
            "decision_model_items": len(verdict_rows),
        },
    )
    await db.commit()


async def fail_analysis(db: AsyncSession, *, analysis_id: int, job_id: int, message: str) -> None:
    """분석과 작업을 실패로 끝낸다. 반쯤 적은 결과는 지운다. 앞의 분석은 그대로 둔다."""
    await db.rollback()
    analysis = await db.get(Analysis, analysis_id, populate_existing=True)
    if analysis is not None:
        await _clear(db, analysis_id=analysis_id)
        analysis.status = AnalysisStatus.FAILED
        analysis.error = message
        analysis.finished_at = datetime.now(UTC)
    await jobs.fail_job(db, job_id=job_id, message=message)


# ---------- 안에서만 쓰는 함수 ----------


class _Canceled:
    """멈춘 것을 나타내는 값."""


_CANCELED: Any = _Canceled()


async def _embed(
    db: AsyncSession,
    *,
    analysis: Analysis,
    job_id: int,
    texts: list[tuple[str, str]],
    transport: httpx.AsyncBaseTransport | None,
    checks: dict[str, Any],
) -> Any:
    """과제 · 학습 글의 벡터 (해시 순서 행렬 + 해시 → 줄). 임베딩이 없거나 실패하면 None, 멈췄으면 _CANCELED."""
    connection = await connections.get_connection(db, role=ConnectionRole.EMBEDDING)
    if connection is None:
        checks["embedding"] = {"status": "not_connected"}
        return None
    try:
        model = await embedding.ensure_model(db, connection, transport=transport)
        known = dict(texts)
        unique = sorted(known)
        missing = await embedding.find_missing_hashes(db, model_id=model.id, text_hashes=unique)
        await jobs.start_phase(db, job_id=job_id, phase=PHASE_EMBEDDING, total=len(missing))
        await db.commit()
        done = 0
        chunk_size = embedding.EMBEDDING_BATCH_SIZE * embedding.EMBEDDING_MAX_CONCURRENCY
        for chunk in itertools.batched(missing, chunk_size):
            embedded = await embedding.embed_texts(
                connection,
                [normalize_text(known[text_hash])[:EMBED_TEXT_MAX_CHARS] for text_hash in chunk],
                transport=transport,
            )
            await embedding.save_vectors(db, model=model, text_hashes=chunk, vectors=embedded)
            done += len(chunk)
            await jobs.set_progress(db, job_id=job_id, done=done, total=len(missing))
            await db.commit()
            if await _stop_if_canceled(db, analysis=analysis, job_id=job_id):
                return _CANCELED
        matrix = await embedding.load_vectors(db, model=model, text_hashes=unique)
    except ExternalServiceError as error:
        await db.rollback()
        checks["embedding"] = {"status": "failed", "detail": error.message}
        return None
    analysis.model_id = model.id
    checks["embedding"] = {"status": "done", "model": model.name, "embedded": done}
    return _Vectors(matrix=matrix, position={h: i for i, h in enumerate(unique)})


@dataclass(frozen=True)
class _Vectors:
    """해시 순서의 벡터 행렬과 해시 → 줄 번호."""

    matrix: np.ndarray
    position: dict[str, int]

    def __getitem__(self, rows: list[int]) -> np.ndarray:
        return self.matrix[rows]


def _index(vectors: _Vectors, text_hash: str) -> int:
    return vectors.position[text_hash]


def _near_pairs(
    tasks: list[tuple[int, str, str]], vectors: np.ndarray
) -> list[tuple[int, int, float]]:
    """근접 중복 과제 쌍 (작은 번호, 큰 번호, 유사도). 글이 같은 쌍은 해시가 잡으므로 뺀다."""
    found = neighbors.nearest_neighbors(vectors, k=NEAR_NEIGHBORS)
    pairs: dict[tuple[int, int], float] = {}
    for row, (indices, similarities) in enumerate(
        zip(found.indices, found.similarities, strict=True)
    ):
        for column, similarity in zip(indices, similarities, strict=True):
            if similarity < NEAR_DUPLICATE_SIMILARITY:
                continue
            left, right = tasks[row], tasks[int(column)]
            if left[2] == right[2]:
                continue
            key = (min(left[0], right[0]), max(left[0], right[0]))
            pairs[key] = max(pairs.get(key, 0.0), float(similarity))
    return [(a, b, similarity) for (a, b), similarity in sorted(pairs.items())]


async def _contamination(
    db: AsyncSession,
    *,
    job_id: int,
    tasks: list[tuple[int, str, str]],
    references: list[tuple[int, str, str]],
    task_vectors: np.ndarray | None,
    reference_vectors: np.ndarray | None,
    llm_transport: httpx.AsyncBaseTransport | None,
) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
    """학습 데이터와 겹친 과제마다 {reference_id, method, coverage, similarity}와 대조 요약.

    과제가 평가 문항, 학습 글이 학습 데이터다(평가 문항이 학습 데이터에 들어 있는지 본다).
    """
    index = await asyncio.to_thread(
        contamination.EvalIndex, [(task_id, text) for task_id, text, _ in tasks]
    )
    found: dict[int, dict[str, Any]] = {}
    unmatched: list[int] = []
    for position, (reference_id, text, _) in enumerate(references):
        match = index.best_match(text)
        if match is None:
            unmatched.append(position)
            continue
        old = found.get(match.eval_id)
        if old is None or (old.get("coverage") or 0) < match.coverage:
            found[match.eval_id] = {
                "reference_id": reference_id,
                "method": ContaminationMethod.NGRAM.value,
                "coverage": match.coverage,
                "similarity": None,
            }
    facts: dict[str, Any] = {"by": "ngram", "ngram": len(found)}
    if task_vectors is None or reference_vectors is None or not unmatched:
        return found, facts
    candidates = await asyncio.to_thread(
        contamination.semantic_candidates, reference_vectors[unmatched], task_vectors
    )
    candidates = [c for c in candidates if tasks[c.eval][0] not in found]
    facts["candidates"] = len(candidates)
    llm_connection = await connections.get_connection(db, role=ConnectionRole.LLM)
    decided: dict[int, tuple[contamination.Candidate, ContaminationMethod]] = {}
    rest = candidates
    facts["by"] = "embedding"
    if llm_connection is not None and candidates:
        judged = candidates[: contamination.MAX_JUDGE_PAIRS]
        pairs = [(tasks[c.eval][1], references[unmatched[c.train]][1]) for c in judged]

        async def progress(done: int) -> None:
            await jobs.set_progress(db, job_id=job_id, done=done, total=len(pairs))
            await db.commit()

        answers, tokens, error = await contamination.judge_same(
            llm_connection, pairs, transport=llm_transport, on_progress=progress
        )
        facts.update(judged=len(answers), llm_tokens=tokens)
        if error is None:
            facts["by"] = "llm"
        else:
            facts["llm_error"] = error
        for candidate, answer in zip(judged, answers, strict=False):
            task_id = tasks[candidate.eval][0]
            if answer == contamination.SAME_YES and task_id not in decided:
                decided[task_id] = (candidate, ContaminationMethod.PARAPHRASE)
        rest = candidates[len(answers) :]
    for candidate in rest:
        task_id = tasks[candidate.eval][0]
        if candidate.similarity >= contamination.SIMILAR_LIMIT and task_id not in decided:
            decided[task_id] = (candidate, ContaminationMethod.SIMILAR)
    for task_id, (candidate, method) in decided.items():
        found[task_id] = {
            "reference_id": references[unmatched[candidate.train]][0],
            "method": method.value,
            "coverage": None,
            "similarity": candidate.similarity,
        }
    facts["semantic"] = len(decided)
    return found, facts


async def _judge(
    db: AsyncSession,
    *,
    analysis: Analysis,
    job_id: int,
    tasks: dict[int, str],
    transport: httpx.AsyncBaseTransport | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]] | None:
    """원본 실행마다 단계 질문 · 과제 성공을 판정 모델에 두 순서로 묻는다. (판정 줄들, 판정 모델 상태). 멈췄으면 None.

    판정 모델이 없거나 실패하면 판정 없이 그 상태를 돌려준다(분석은 이어 간다).
    """
    connection = await connections.get_connection(db, role=ConnectionRole.DECISION_MODEL)
    if connection is None:
        return [], {"status": DECISION_MODEL_NOT_CONNECTED, "detail": "미연결"}
    runs = (
        await db.execute(
            select(Run.id, Run.task_id, Run.messages)
            .join(Task, Task.id == Run.task_id)
            .where(
                Run.dataset_id == analysis.dataset_id,
                problems.run_is_active(source=Source.ORIGINAL),
            )
            .order_by(Run.id)
        )
    ).all()
    items: list[tuple[DecisionModelItem, int, list[dict[str, Any]]]] = []
    planned = 0
    total_items = 0
    for run_id, task_id, messages in runs:
        run_items = [
            DecisionModelItem(run_id=run_id, turn=step.turn, questions=step.questions)
            for step in steps_of(messages)
        ] + [DecisionModelItem(run_id=run_id, turn=None, questions=(Question.OUTCOME,))]
        size = sum(len(item.questions) for item in run_items)
        total_items += size
        if planned + size > MAX_DECISION_MODEL_ITEMS:
            continue
        planned += size
        items += [(item, task_id, messages) for item in run_items]
    await jobs.add_event(
        db,
        job_id=job_id,
        event_type=jobs.EVENT_CONNECTION,
        role=ConnectionRole.DECISION_MODEL.value,
        base_url=connection.base_url,
        model=connection.model,
    )
    await jobs.start_phase(db, job_id=job_id, phase=PHASE_JUDGING, total=len(items))
    await db.commit()
    rows: list[dict[str, Any]] = []
    model_name: str | None = None
    try:
        for done, (item, task_id, messages) in enumerate(items, start=1):
            decision = await _ask(
                connection,
                item,
                task=tasks.get(task_id, ""),
                messages=messages,
                transport=transport,
            )
            model_name = model_name or decision.model
            rows += _rows_of(item, decision)
            is_checkpoint = done % DECISION_MODEL_PROGRESS_EVERY == 0 or done == len(items)
            if is_checkpoint:
                await jobs.set_progress(db, job_id=job_id, done=done, total=len(items))
                await db.commit()
                if await _stop_if_canceled(db, analysis=analysis, job_id=job_id):
                    return None
    except ExternalServiceError as error:
        return [], {"status": DECISION_MODEL_FAILED, "detail": error.message}
    return rows, {
        "status": DECISION_MODEL_JUDGED,
        "model": model_name or connection.model,
        "items": planned,
        "requests": len(items),
        "sampled": planned < total_items,
        "total_items": total_items,
    }


async def _ask(
    connection: Connection,
    item: DecisionModelItem,
    *,
    task: str,
    messages: list[dict[str, Any]],
    transport: httpx.AsyncBaseTransport | None,
) -> decision_model.DecisionModelResult:
    """단계 하나의 질문들을 두 순서로 한 요청에 묻는다."""
    questions: dict[str, Any] = {}
    for question in item.questions:
        questions[question.value] = decision_model_question(question, swapped=False)
        questions[question.value + SWAPPED_SUFFIX] = decision_model_question(question, swapped=True)
    return await decision_model.decide(
        connection,
        state=state_of(task, messages, item.turn),
        questions=questions,
        transport=transport,
    )


def _rows_of(
    item: DecisionModelItem, decision: decision_model.DecisionModelResult
) -> list[dict[str, Any]]:
    """판정 모델 답을 판정 줄들로: 바르게 물은 답 · 거꾸로 물은 답 · '좋은 답'의 확률."""
    rows = []
    for question in item.questions:
        answer = decision.answers.get(question.value)
        swapped = decision.answers.get(question.value + SWAPPED_SUFFIX)
        if answer is None or answer.choice not in choices_of(question):
            continue
        positive = positive_of(question)
        probability = answer.probabilities.get(positive)
        rows.append(
            {
                "run_id": item.run_id,
                "judge": Judge.DECISION_MODEL.value,
                "rater": decision.model,
                "question": question.value,
                "step": item.turn,
                "choice": answer.choice,
                "flipped": swapped.choice if swapped is not None else None,
                "probability": float(probability) if probability is not None else None,
            }
        )
    return rows


async def _get(db: AsyncSession, *, analysis_id: int) -> Analysis:
    analysis = await db.get(Analysis, analysis_id, populate_existing=True)
    if analysis is None:
        raise InvalidInputError("분석을 찾을 수 없습니다.")
    return analysis


async def _building(db: AsyncSession, *, dataset_id: int) -> Analysis | None:
    return await db.scalar(
        select(Analysis)
        .where(Analysis.dataset_id == dataset_id, Analysis.status.in_(ANALYSIS_BUILDING_STATUSES))
        .limit(1)
    )


async def _clear(db: AsyncSession, *, analysis_id: int) -> None:
    """분석의 결과(쌍 · 대조 · 판정 모델 판정)를 지운다. 커밋은 부른 쪽이 한다."""
    for model in (NearDuplicate, Contamination, Verdict):
        await db.execute(
            delete(model)
            .where(model.analysis_id == analysis_id)
            .execution_options(synchronize_session=False)
        )


async def _stop_if_canceled(db: AsyncSession, *, analysis: Analysis, job_id: int) -> bool:
    """멈추라고 했으면 분석과 작업을 멈춘 것으로 끝내고 True. 계산한 임베딩은 캐시에 남긴다."""
    if not await jobs.is_cancel_requested(db, job_id=job_id):
        return False
    analysis.status = AnalysisStatus.CANCELED
    analysis.finished_at = datetime.now(UTC)
    await jobs.cancel_job(db, job_id=job_id)
    await db.commit()
    return True
