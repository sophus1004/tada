"""검색 지식 초안 준비, 작업 실행과 취소. 기존 문서와 판정은 변경하지 않는다."""

import hashlib
import json
import math
import re
from collections.abc import Iterable
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field, PositiveInt
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from tada.modules.retrieval import knowledge_agent as agent
from tada.modules.retrieval import service
from tada.modules.retrieval.models import (
    Document,
    DocumentRevision,
    KnowledgeItem,
    KnowledgeProof,
    KnowledgeRun,
)
from tada.system import connections, datasets, jobs, llm
from tada.system.db import any_id, get_sessionmaker
from tada.system.exceptions import AppError, ConflictError, InvalidInputError
from tada.system.models import Connection, ConnectionRole, Job, JobStatus

KIND = "knowledge"
CHANGED = "문서나 모델이 바뀌었습니다. 보낼 범위를 다시 확인하세요."
NO_LLM = "먼저 설정에서 사용할 LLM을 연결하세요. 이전 결과는 계속 볼 수 있습니다."
BUSY = "이미 지식을 정리하고 있습니다. 진행 중인 작업을 확인하세요."


class Scope(BaseModel):
    model_config = ConfigDict(extra="forbid")
    limit: int | None = Field(default=5, ge=1, le=10000)
    offset: int = Field(default=0, ge=0)
    document_id: int | None = Field(default=None, ge=1)
    document_ids: list[PositiveInt] | None = Field(default=None, min_length=1, max_length=50)
    max_calls: int = Field(default=30, ge=1, le=1000)


class Start(Scope):
    fingerprint: str = Field(min_length=64, max_length=64)


def _hash(data: object) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


async def connection(db: AsyncSession) -> Connection | None:
    return await connections.get_connection(db, role=ConnectionRole.LLM)


def _model_key(c: Connection | None) -> str:
    if not c:
        return ""
    return _hash([c.id, c.model, c.provider, c.base_url, str(c.chatgpt_profile)])


async def roots(db: AsyncSession, dataset_id: int) -> dict[int, int]:
    """분할의 깊이에 관계없이 각 활성 문서의 실제 부모를 찾는다."""
    rows = (
        await db.execute(
            select(
                Document.id, Document.source_document_id, Document.replaced_at, Document.trashed_at
            ).where(Document.dataset_id == dataset_id)
        )
    ).all()
    parents = {r.id: r.source_document_id for r in rows if r.trashed_at is None}
    result = {}
    for row in rows:
        if row.replaced_at or row.trashed_at:
            continue
        number = row.id
        seen = set()
        while number in parents and parents[number] is not None and number not in seen:
            seen.add(number)
            number = parents[number]
        if number in parents and number not in seen:
            result[row.id] = number
    return result


async def revisions(
    db: AsyncSession, dataset_id: int, ids: Iterable[int]
) -> dict[int, DocumentRevision]:
    statement = (
        select(DocumentRevision)
        .where(
            DocumentRevision.dataset_id == dataset_id, DocumentRevision.document_id == any_id(ids)
        )
        .distinct(DocumentRevision.document_id)
        .order_by(DocumentRevision.document_id, DocumentRevision.id.desc())
    )
    return {r.document_id: r for r in await db.scalars(statement)}


def _ranges(text: str):
    # 원문의 인용 경계만 정한다. 사실의 개수와 의미는 모델이 결정한다.
    for match in re.finditer(r".+?(?:[.!?。！？](?=\s|$)|(?=\n|$))", text):
        for start in range(match.start(), match.end(), 1500):
            part = text[start : min(start + 1500, match.end())]
            if part.strip():
                yield part.strip(), start + len(part) - len(part.lstrip())


async def prepare(
    db: AsyncSession, dataset_id: int, scope: Scope
) -> tuple[dict, list[agent.Unit], Connection | None]:
    await service.get_dataset(db, dataset_id=dataset_id)
    mapping = await roots(db, dataset_id)
    ids = sorted(mapping)
    if scope.document_id is not None or scope.document_ids:
        selected = scope.document_ids or [scope.document_id]
        if (
            (scope.document_ids and scope.document_id)
            or len(set(selected)) != len(selected)
            or not set(selected) <= mapping.keys()
        ):
            raise InvalidInputError("선택한 문서가 이 데이터셋에 없거나 제외되었습니다.")
        ids = selected
    else:
        ids = ids[scope.offset :][: scope.limit]
    revs = await revisions(db, dataset_id, {mapping[i] for i in ids})
    units = []
    skipped = 0
    keys = []
    docs = await db.scalars(
        select(Document)
        .where(
            Document.dataset_id == dataset_id, Document.id == any_id(ids), service.DOCUMENT_ACTIVE
        )
        .order_by(Document.id)
        .execution_options(populate_existing=True)
    )
    for doc in docs:
        revision = revs.get(mapping[doc.id])
        if not revision:
            raise ConflictError(CHANGED)
        keys.append((doc.id, doc.row_version, revision.id, doc.input_hash, doc.attributes))
        base = revision.text.find(doc.text)
        ambiguous = base < 0 or (
            doc.id != revision.document_id and revision.text.find(doc.text, base + 1) >= 0
        )
        for quote, pos in _ranges(doc.text):
            start = base + pos
            if ambiguous:
                start = revision.text.find(quote)
                if start < 0 or revision.text.find(quote, start + 1) >= 0:
                    skipped += 1
                    continue
            units.append(agent.Unit(revision.id, doc.id, doc.title, quote, start, doc.attributes))
    batches = len(agent.windows(units))
    c = await connection(db)
    model_key = _model_key(c)
    options = scope.model_dump()
    plan = {
        "scope": options,
        "documents": len(keys),
        "total": len(mapping),
        "units": len(units),
        "skipped": skipped,
        "sample": [
            {"title": unit.title, "quote": unit.quote[:180], "attributes": unit.attributes}
            for unit in units[:2]
        ],
        "characters": sum(len(u.quote) for u in units),
        "model": c.model if c else None,
        "provider": llm.provider_of(c).value if c else None,
        "host": urlsplit(c.base_url).hostname if c else None,
        "estimated_calls": batches + 2 * math.ceil(len(units) / agent.GROUP_SIZE),
        "max_calls": scope.max_calls,
        "fingerprint": _hash([options, keys, model_key, agent.VERSION]),
        "agent": agent.VERSION,
    }
    return plan, units, c


async def start(db: AsyncSession, dataset_id: int, data: Start) -> int:
    await datasets.get_dataset(
        db, dataset_id=dataset_id, module=service.MODULE_NAME, for_update=True
    )
    active = await db.scalar(
        select(Job.id)
        .where(
            Job.dataset_id == dataset_id,
            Job.kind == KIND,
            Job.status.in_([JobStatus.QUEUED, JobStatus.RUNNING]),
        )
        .limit(1)
    )
    if active:
        raise ConflictError(BUSY)
    scope = Scope(**data.model_dump(exclude={"fingerprint"}))
    plan, units, c = await prepare(db, dataset_id, scope)
    if not c or not c.model:
        raise InvalidInputError(NO_LLM)
    if not units:
        raise InvalidInputError("확인할 원문이 없습니다. 문서 범위를 바꿔 주세요.")
    if plan["fingerprint"] != data.fingerprint:
        raise ConflictError(CHANGED)
    if len(agent.windows(units)) > scope.max_calls:
        raise InvalidInputError(
            "사실 추출만으로 요청 상한을 넘습니다. 문서 범위를 줄이거나 상한을 높이세요."
        )
    del plan["sample"]
    run = KnowledgeRun(dataset_id=dataset_id, plan=plan)
    db.add(run)
    await db.flush()
    job = await jobs.enqueue_job(
        db, module=service.MODULE_NAME, kind=KIND, dataset_id=dataset_id, params={"run_id": run.id}
    )
    run.job_id = job.id
    await db.commit()
    return run.id


class Stopped(Exception):
    pass


async def _execute(db: AsyncSession, job: Job, transport: httpx.AsyncBaseTransport | None):
    run = await db.get(KnowledgeRun, job.params["run_id"])
    if not run or run.dataset_id != job.dataset_id or run.job_id != job.id:
        raise ConflictError(CHANGED)
    if run.completed:
        return
    scope = Scope.model_validate(run.plan["scope"])
    plan, units, c = await prepare(db, run.dataset_id, scope)
    if not c or plan["fingerprint"] != run.plan["fingerprint"]:
        raise ConflictError(CHANGED)
    key = _model_key(c)
    phase_name = ""
    leaf_ids = {u.leaf for u in units}
    revision_ids = {u.revision for u in units}
    # 원문을 다시 읽지 않고도 다음 요청 전에 삭제·교체·나누기와 이관본 변경을 감지한다.
    leaf_query = select(Document.id, Document.row_version).where(
        Document.dataset_id == run.dataset_id,
        Document.id == any_id(leaf_ids),
        service.DOCUMENT_ACTIVE,
    )
    leaf_versions = set(await db.execute(leaf_query))
    root_ids = select(DocumentRevision.document_id).where(
        DocumentRevision.id == any_id(revision_ids)
    )
    revision_query = (
        select(func.max(DocumentRevision.id))
        .where(
            DocumentRevision.dataset_id == run.dataset_id,
            DocumentRevision.document_id.in_(root_ids),
        )
        .group_by(DocumentRevision.document_id)
    )

    async def ask(phase: str, messages: list[llm.ChatMessage]) -> str:
        nonlocal phase_name
        if await jobs.is_cancel_requested(db, job_id=job.id):
            raise Stopped
        if run.calls >= scope.max_calls:
            raise InvalidInputError(
                "설정한 AI 요청 상한에 도달했습니다. 범위를 줄이거나 상한을 조정해 다시 시도하세요."
            )
        if phase_name != phase:
            await jobs.start_phase(db, job_id=job.id, phase=phase, total=None)
            phase_name = phase
        if _model_key(await connection(db)) != key:
            raise ConflictError(CHANGED)
        if (
            set(await db.execute(leaf_query)) != leaf_versions
            or set(await db.scalars(revision_query)) != revision_ids
        ):
            raise ConflictError(CHANGED)
        run.calls += 1
        await jobs.set_progress(db, job_id=job.id, done=run.calls, total=None)
        await db.commit()
        reply = await llm.chat(c, messages=messages, tools=[], max_tokens=4000, transport=transport)
        run.tokens += reply.input_tokens + reply.output_tokens
        await db.commit()
        return reply.content

    facts, topics = await agent.propose(units, ask)
    # 응답을 기다리는 동안에는 잠금을 잡지 않는다. 게시 직전에 최신 상태로 다시 검사한다.
    await datasets.get_dataset(
        db, dataset_id=run.dataset_id, module=service.MODULE_NAME, for_update=True
    )
    current, _, _ = await prepare(db, run.dataset_id, scope)
    if current["fingerprint"] != plan["fingerprint"]:
        raise ConflictError(CHANGED)
    locked = await db.scalar(
        select(Job)
        .where(Job.id == job.id)
        .with_for_update()
        .execution_options(populate_existing=True)
    )
    if not locked or locked.cancel_requested:
        raise Stopped
    for n, proposal in facts.items():
        content = {
            **proposal.fact.model_dump(exclude={"source"}),
            "links": proposal.links,
            "merged": proposal.merged,
        }
        item = KnowledgeItem(
            dataset_id=run.dataset_id, run_id=run.id, number=n, kind="fact", content=content
        )
        db.add(item)
        await db.flush()
        for proof in proposal.proofs:
            db.add(
                KnowledgeProof(
                    dataset_id=run.dataset_id,
                    item_id=item.id,
                    revision_id=proof.revision,
                    leaf_id=proof.leaf,
                    start=proof.start,
                    end=proof.start + len(proof.quote),
                )
            )
    for n, topic in enumerate(topics, max(facts, default=0) + 1):
        db.add(
            KnowledgeItem(
                dataset_id=run.dataset_id,
                run_id=run.id,
                number=n,
                kind="topic",
                content=topic.model_dump(),
            )
        )
    run.completed = True
    await jobs.finish_job(
        db, job_id=job.id, result={"facts": len(facts), "topics": len(topics), "calls": run.calls}
    )
    await db.commit()


async def run_job(job: Job, *, transport: httpx.AsyncBaseTransport | None = None):
    async with get_sessionmaker()() as db:
        try:
            await _execute(db, job, transport)
        except Stopped:
            await db.rollback()
            await jobs.cancel_job(db, job_id=job.id)
            await db.commit()
        except AppError as error:
            await db.rollback()
            await jobs.fail_job(db, job_id=job.id, message=error.message)


async def stop(db: AsyncSession, dataset_id: int, run_id: int) -> dict:
    job = await db.scalar(
        select(Job)
        .join(KnowledgeRun, KnowledgeRun.job_id == Job.id)
        .where(
            Job.dataset_id == dataset_id,
            KnowledgeRun.dataset_id == dataset_id,
            KnowledgeRun.id == run_id,
            Job.kind == KIND,
        )
        .with_for_update()
    )
    if not job or job.status not in (JobStatus.QUEUED, JobStatus.RUNNING):
        raise ConflictError("이미 끝났거나 중단할 수 없는 작업입니다.")
    canceled = await jobs.request_cancel(db, job_id=job.id)
    await db.commit()
    return {"canceled": canceled}
