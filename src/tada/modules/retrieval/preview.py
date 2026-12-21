"""학습 전 검색. 지금 코퍼스에서 원 질문과 사용자가 나눈 질문을 비교한다.

글자 검색은 본문만 본다. 뜻 검색은 뜻 분석과 같은 학습 글 · 모델 · 문서 캐시를 쓰며
즉석 질문은 질의나 임베딩 캐시에 남기지 않는다. 둘 다 실제 문서와 원문 번호를 돌려준다.
"""

import asyncio
import math
import re
import time
from dataclasses import replace
from urllib.parse import urlsplit

import httpx
from sqlalchemy import exists, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from tada.modules.retrieval import (
    knowledge,
    lengths,
    origins,
    question_agent,
    rerank,
    search_index,
    search_order,
    semantic,
    service,
)
from tada.modules.retrieval.models import (
    DEFAULT_DOC_MAX_TOKENS,
    DEFAULT_QUERY_MAX_TOKENS,
    Document,
    Judgment,
    KnowledgeRun,
    Query,
)
from tada.modules.retrieval.schemas import (
    RelatedSourceRead,
    SearchPreviewCreate,
    SearchPreviewHitRead,
    SearchPreviewRead,
    SearchSplitRead,
)
from tada.modules.retrieval.search_index import Match
from tada.system import embedding, llm, serving, training
from tada.system.config import LOOPBACK_HOST
from tada.system.exceptions import ConflictError, ExternalServiceError, InvalidInputError
from tada.system.models import (
    Connection,
    Dataset,
    Embedding,
    EmbeddingModel,
    LoadedModel,
    TrainedModel,
)
from tada.system.text import normalize_text

# 요청 하나로 뒤에서 큰 임베딩 작업을 시작하지 않는다. 문서는 한 번에 병렬로 보낼 수 있는 양까지만.
MAX_UNCACHED = embedding.EMBEDDING_BATCH_SIZE * embedding.EMBEDDING_MAX_CONCURRENCY
# 로드 · 재시도를 포함한 임베딩 대기 시간(초)
PREVIEW_TIMEOUT_S = 60
# 캐시와 검색에 쓰는 halfvec의 절댓값 상한과 0으로 반올림되는 경계
HALF_MAX = 65_504
HALF_ZERO_THRESHOLD = 2**-25
CHANGED_MESSAGE = "검색하는 동안 데이터가 바뀌었습니다. 새로 고침한 뒤 다시 검색하세요."
EXCERPT_LENGTH = 240
LEADING_CONTEXT = 72


def _excerpt(text: str, term: str | None) -> str:
    """긴 본문은 원문 읽기에서만 보낸다. 글자 검색이면 일치한 문구 주변을 남긴다."""
    if len(text) <= EXCERPT_LENGTH:
        return text
    match = re.search(re.escape(term), text, re.IGNORECASE) if term else None
    start = max(0, match.start() - LEADING_CONTEXT) if match else 0
    end = max(start + EXCERPT_LENGTH, match.end() if match else 0)
    return ("…" if start else "") + text[start:end] + ("…" if end < len(text) else "")


async def _trained(db, dataset_id, number, *, verify=False):
    version = await training.get_model(db, dataset_id=dataset_id, number=number)
    loaded = (
        await db.execute(
            select(LoadedModel.id, LoadedModel.port).where(
                LoadedModel.trained_model_id == version.id
            )
        )
    ).one_or_none()
    if not loaded or training.task_of(version) != training.TASK_EMBEDDING:
        raise ConflictError("학습 모델 써 보기에서 이 버전을 먼저 로드하세요.")
    if verify:
        if version.settings.get("corpus_key"):
            rows = await db.execute(
                select(Document.id, service.DOCUMENT_INPUT)
                .where(Document.dataset_id == dataset_id, service.DOCUMENT_ACTIVE)
                .order_by(Document.id)
            )
            same = training.fingerprint(tuple(r) for r in rows) == version.settings["corpus_key"]
        else:
            from tada.modules.retrieval.training_inputs import training_data

            same = (await training_data(db, dataset_id=dataset_id)).data_key == version.data_key
        if not same:
            raise ConflictError(
                "학습 시점과 현재 자료가 달라 근거를 연결할 수 없습니다. 현재 임베딩 모델을 선택하세요."
            )
    return Connection(
        model=f"{version.base_model} #{number}",
        base_url=f"http://{LOOPBACK_HOST}:{loaded.port}/v1/review/{loaded.id}/queries",
    ), version.id


async def options(db: AsyncSession, *, dataset_id: int) -> dict:
    await service.get_dataset(db, dataset_id=dataset_id)
    c = await knowledge.connection(db)
    return {
        "reranker": {
            "name": rerank.MODEL.name,
            "ready": rerank.folder() is not None,
            "window": rerank.WINDOW,
        },
        "runs": await search_index.runs(db, dataset_id),
        "trained": [
            {"number": v.number, "model": v.base_model}
            for v in await db.scalars(
                select(TrainedModel)
                .join(LoadedModel, LoadedModel.trained_model_id == TrainedModel.id)
                .where(TrainedModel.dataset_id == dataset_id)
                .order_by(TrainedModel.number.desc())
            )
            if training.task_of(v) == training.TASK_EMBEDDING
        ],
        "agent": {
            "key": knowledge._model_key(c),
            "model": c.model,
            "host": urlsplit(c.base_url).hostname,
            "provider": llm.provider_of(c).value,
        }
        if c and c.model
        else None,
    }


async def _originals(db, active, text, model, vector, limit, count):
    if model is None:
        found = await db.scalars(
            select(Document.id)
            .where(*active, Document.text.ilike(service.contains_pattern(text), escape=chr(92)))
            .order_by(Document.id)
            .limit(limit)
        )
        return [Match(i, None) for i in found]
    distance = Embedding.vector.cosine_distance(vector).label("distance")
    rows = await db.execute(
        select(Document.id, distance)
        .join(Embedding, Embedding.text_hash == Document.input_hash)
        .where(*active, Embedding.model_id == model.id)
        .order_by(distance, Document.id)
        .limit(limit)
    )
    matches = [Match(doc_id, 1 - dist) for doc_id, dist in rows]
    if len(matches) != min(count, limit):
        raise ConflictError(CHANGED_MESSAGE)
    if any(m.score is None or not math.isfinite(m.score) for m in matches):
        raise ExternalServiceError("임베딩 값이 유효하지 않습니다. 다른 모델을 선택하세요.")
    return matches


def _collect(rankings: list[list[Match]], top: int) -> list[Match]:
    selected: dict[int, Match] = {}
    for i, rows in enumerate(rankings[1:], 1):
        if not rows:
            continue
        best = rows[0]
        item = selected.setdefault(best.document_id, replace(best, evidence=[], parts=[]))
        item.parts.append(i)
        item.evidence.extend(best.evidence)
        if best.score is not None and item.score is not None:
            item.score = max(best.score, item.score)
    for row in rankings[0]:
        selected.setdefault(row.document_id, row)
    return list(selected.values())[:top]


def organize(texts, combined, top, bodies, index, *, subjects=None):
    subjects = subjects or set()
    order = search_order.Order(bodies, index, subjects=subjects)
    rankings = [
        order.rank(text, matches, subject=question_agent.single_subject(text, subjects))
        for text, matches in zip(texts, combined, strict=True)
    ]
    unsplit = order.finish(rankings[0], top)
    ranked = (
        order.finish(_collect(rankings, sum(map(len, rankings))), top)
        if len(texts) > 1
        else unsplit
    )
    return ranked, unsplit


async def _judgments(db, dataset_id, data):
    if not data.query_id:
        return None
    query = await db.scalar(
        select(Query).where(
            Query.id == data.query_id, Query.dataset_id == dataset_id, service.QUERY_ACTIVE
        )
    )
    if not query or query.row_version != data.query_version or query.text.strip() != data.text:
        raise ConflictError("선택한 질문이 변경되었습니다. 질문을 다시 열어 주세요.")
    rows = await db.execute(
        select(Judgment.document_id, Judgment.grade)
        .join(Document, Document.id == Judgment.document_id)
        .where(
            Judgment.dataset_id == dataset_id,
            Judgment.query_id == query.id,
            ~Judgment.conflict,
            Document.dataset_id == dataset_id,
            service.DOCUMENT_ACTIVE,
        )
    )
    return dict(rows.tuples().all())


async def _part_vectors(connection, model, parts, split, transport):
    # 한 질문의 한도 초과나 서버 오류로 원래 검색까지 잃지 않는다.
    async def one(number, part):
        try:
            async with asyncio.timeout(20):
                result = await embedding.embed_texts(
                    connection, [normalize_text(part)], transport=transport
                )
            search_index.checked(result, 1, model.dim)
            if any(abs(x) > HALF_MAX for x in result[0]) or not any(
                abs(x) > HALF_ZERO_THRESHOLD for x in result[0]
            ):
                raise ValueError
            return result[0]
        except (ExternalServiceError, InvalidInputError, TimeoutError, httpx.HTTPError, ValueError):
            split.failed_parts.append(number)
            return None

    values = await asyncio.gather(*(one(i, p) for i, p in enumerate(parts, 1)))
    if split.failed_parts:
        split.failed_parts.sort()
        split.status = "partial" if len(split.failed_parts) < len(parts) else "failed"
    return values


async def _length_warnings(db, dataset_id, active, texts):
    """Remote limits may be unknown. Show configured risks, not a claim of truncation."""
    settings = await service.find_settings(db, dataset_id=dataset_id)
    q_limit = settings.query_max_tokens if settings else DEFAULT_QUERY_MAX_TOKENS
    d_limit = settings.doc_max_tokens if settings else DEFAULT_DOC_MAX_TOKENS
    counter = await lengths.counting(db, dataset_id=dataset_id)
    longest = max(counter.count(t) for t in texts)
    warnings = []
    if longest > q_limit:
        warnings.append(
            f"가장 긴 질문은 약 {longest}토큰으로 설정 기준 {q_limit}토큰을 넘습니다. 질문을 나누거나 서버의 입력 한도를 확인하세요."
        )
    n, maximum = (
        await db.execute(
            select(func.count(), func.max(Document.token_count)).where(
                *active, Document.token_count > d_limit
            )
        )
    ).one()
    if n:
        warnings.append(
            f"문서 {n}개가 설정 기준 {d_limit}토큰을 넘습니다. 가장 긴 문서는 약 {maximum}토큰입니다. 입력 한도를 확인하거나 긴 문서를 나눠 주세요."
        )
    return warnings


async def search(
    db: AsyncSession,
    *,
    dataset_id: int,
    data: SearchPreviewCreate,
    transport: httpx.AsyncBaseTransport | None = None,
) -> SearchPreviewRead:
    """같은 문서와 검토본을 기준으로 원 질문, 분해 및 사실 결합의 영향을 비교한다."""
    started = time.perf_counter()
    dataset = await service.get_dataset(db, dataset_id=dataset_id)
    updated = dataset.updated_at
    active = (Document.dataset_id == dataset_id, service.DOCUMENT_ACTIVE)
    count = await db.scalar(select(func.count(Document.id)).where(*active))
    if not count:
        raise InvalidInputError("검색할 문서가 없습니다. 문서를 추가하거나 휴지통에서 복원하세요.")
    grades = await _judgments(db, dataset_id, data)
    warnings = []
    parts = data.parts
    split = SearchSplitRead(
        method="manual" if parts else "original", status="split" if parts else "original"
    )
    model = None
    index = None
    vectors = [None] * (1 + len(parts))
    endpoint = None
    if data.trained_version:
        connection, model_id = await _trained(db, dataset_id, data.trained_version, verify=True)
        endpoint = search_index.connection_key(connection)
        await db.commit()
        vectors = await embedding.embed_texts(connection, [data.text], transport=transport)
        if len(vectors) != 1 or not vectors[0]:
            raise ExternalServiceError("학습 버전의 임베딩을 확인할 수 없습니다.")
        model = EmbeddingModel(id=-model_id, name=connection.model, dim=len(vectors[0]))
        search_index.checked(vectors, 1, model.dim)
    elif data.mode != "literal":
        # 기존 원문 검색의 일괄 호출을 유지하고 실패 시 질문별로 분리해 복구한다.
        connection = await semantic.embedding_connection(
            db, settings=await service.find_settings(db, dataset_id=dataset_id)
        )
        endpoint = search_index.connection_key(connection)
        initial = [data.text, *parts] if data.mode == "semantic" else [data.text]
        try:
            async with asyncio.timeout(PREVIEW_TIMEOUT_S):
                try:
                    model, vectors = await _vectors(
                        db,
                        dataset_id=dataset_id,
                        texts=initial,
                        connection=connection,
                        transport=transport,
                    )
                except ExternalServiceError:
                    if len(initial) == 1:
                        raise
                    model, vectors = await _vectors(
                        db,
                        dataset_id=dataset_id,
                        texts=[data.text],
                        connection=connection,
                        transport=transport,
                    )
        except TimeoutError:
            raise ExternalServiceError(
                "임베딩 응답이 오래 걸립니다. 서버를 확인하거나 뜻 분석을 먼저 실행하세요."
            ) from None
    if data.mode != "literal":
        if data.mode == "hybrid":
            index = await search_index.load(
                db, dataset_id, data.run_id, data.version, connection, model
            )
            await db.commit()
            if not index or not index.facts:
                warnings.append("현재 근거가 있는 확정 사실이 없어 원문으로 검색했습니다.")
            else:
                try:
                    encoder = (
                        Connection(
                            model=connection.model,
                            base_url=connection.base_url.removesuffix("/queries") + "/documents",
                        )
                        if data.trained_version
                        else connection
                    )
                    await index.prepare(encoder, model, transport)
                    index.info.available = index.matrix is not None
                except (ExternalServiceError, InvalidInputError, TimeoutError, httpx.HTTPError):
                    warnings.append(
                        "사실 색인을 준비하지 못해 원문으로 검색했습니다. 임베딩 연결과 검토본 크기를 확인하세요."
                    )
        subjects = (
            question_agent.subject_names([index.texts[f.statement] for f in index.facts])
            if index and (data.auto_split or data.organize)
            else set()
        )
        if data.auto_split:
            c = await knowledge.connection(db)
            await db.commit()
            split, parts = await question_agent.divide(
                c, data.text, data.agent_key, transport, subjects=subjects
            )
            if split.status == "unavailable":
                warnings.append(
                    "AI 연결이 없거나 변경되어 원래 질문으로 검색했습니다. 새로 고침 후 모델을 확인하세요."
                )
            elif split.status == "failed":
                warnings.append(
                    "AI 분해에 실패해 원래 질문으로 검색했습니다. 직접 나눌 수 있습니다."
                )
            elif split.status == "overflow":
                warnings.append(
                    "요구가 네 가지 이상이어서 원래 질문으로 검색했습니다. 질문을 줄여 다시 시도하세요."
                )
        if parts and len(vectors) == 1:
            vectors.extend(await _part_vectors(connection, model, parts, split, transport))
            if split.failed_parts:
                warnings.append(
                    "일부 질문의 검색에 실패했습니다. 성공한 질문과 원래 질문의 결과를 사용합니다."
                )

    organized = (
        data.mode == "hybrid"
        and data.organize
        and not (index and index.facts and index.matrix is None)
    )
    texts = [data.text, *parts]
    window = max(data.top, rerank.WINDOW) if data.rerank else data.top
    originals = []
    combined = []
    saved = None
    if data.trained_version:
        saved = await serving.search(
            db,
            dataset_id=dataset_id,
            number=data.trained_version,
            texts=[t for i, t in enumerate(texts) if i not in split.failed_parts],
            top=max(data.top, search_index.CANDIDATES),
            transport=transport,
        )
        if saved.documents != count:
            raise ConflictError(CHANGED_MESSAGE)
        if any(row.cut for row in saved.rows):
            lost = sum(row.cut for row in saved.rows)
            warnings.append(
                f"질문 입력 한도 {saved.max_len}토큰을 넘어 총 {lost}토큰이 잘렸습니다. 질문을 짧게 나누거나 더 긴 입력을 지원하는 모델을 사용하세요."
            )
        version_row = await db.get(TrainedModel, model_id)
        check = (version_row.metrics or {}).get("length_check", {}) if version_row else {}
        if check.get("documents_cut") and check.get("estimated"):
            warnings.append(
                "학습 당시 입력 한도를 넘을 것으로 추정된 문서가 있습니다. 학습 계획에서 토큰 수를 확인하세요."
            )
        elif check.get("documents_cut"):
            warnings.append(
                f"학습 당시 문서 {check['documents_cut']}개가 잘렸습니다. 긴 문서를 나눈 뒤 다시 학습하세요."
            )
        if not check:
            limit = (version_row.settings or {}).get("doc_max_len") if version_row else None
            if limit:
                n = await db.scalar(
                    select(func.count())
                    .select_from(Document)
                    .where(*active, Document.token_count > limit)
                )
                warnings.append(
                    f"학습 버전의 문서 한도는 {limit}토큰입니다. 현재 문서 {n}개가 이 길이를 넘는 것으로 추정됩니다."
                )
            else:
                warnings.append(
                    "이 버전에는 문서 길이 검사 기록이 없습니다. 학습 계획에서 입력 길이를 확인하세요."
                )
        saved = iter(saved.rows)
    elif data.mode != "literal":
        warnings.extend(await _length_warnings(db, dataset_id, active, texts))
    for i, text in enumerate(texts):
        if i in split.failed_parts:
            originals.append([])
            combined.append([])
            continue
        evidence = index.candidates(vectors[i], i) if index else []
        limit = (
            max(data.top, search_index.CANDIDATES)
            if evidence or organized
            else window
            if i == 0
            else 1
        )
        if saved is not None:
            rows = [Match(doc, score) for doc, score in next(saved).hits[:limit]]
        else:
            rows = await _originals(db, active, text, model, vectors[i], limit, count)
        originals.append(rows)
        combined.append(search_index.fuse(rows, evidence))
    ranked = _collect(combined, window)
    baseline = originals[0][: data.top]
    unsplit = combined[0][: data.top]
    split_originals = _collect(originals, data.top)
    ids = {m.document_id for group in (ranked, baseline, unsplit, split_originals) for m in group}
    if organized:
        ids.update(m.document_id for group in combined for m in group)
        if index:
            ids.update(
                {p.document_id for n in ids for p in index.conflicts.get(n, [])[: window + 1]}
            )
    rows = await db.execute(
        select(
            Document.id, Document.title, Document.section, Document.text, Document.row_version
        ).where(*active, Document.id.in_(ids))
    )
    documents = {doc.id: doc for doc in rows}
    numbers = await origins.origin_numbers(db, dataset_id=dataset_id, ids=ids) if ids else {}
    if documents.keys() != ids or numbers.keys() != ids:
        raise ConflictError(CHANGED_MESSAGE)
    before = []
    info = None
    relevance = {}
    old_positions = {}
    if organized or data.rerank:
        bodies = {
            i: "\n".join((d.title or "", d.section or "", d.text)) for i, d in documents.items()
        }
    if organized:
        ranked, unsplit = organize(texts, combined, window, bodies, index, subjects=subjects)
        unsplit = unsplit[: data.top]
    if data.rerank:
        # Release the DB connection for model loading and inference. Check the snapshot afterwards.
        await db.commit()
        prior = ranked
        order = search_order.Order(bodies, index, subjects=subjects) if organized else None
        ranked, info, relevance = await rerank.apply(
            prior, texts, bodies, split.failed_parts, order, subjects, warnings
        )
        if info.status == "applied":
            before = prior[: data.top]
            old_positions = {m.document_id: i for i, m in enumerate(prior, 1)}
    ranked = ranked[: data.top]
    if model:
        if data.trained_version:
            current_connection, _ = await _trained(db, dataset_id, data.trained_version)
        else:
            current_connection = await semantic.embedding_connection(
                db, settings=await service.find_settings(db, dataset_id=dataset_id)
            )
        if search_index.connection_key(current_connection) != endpoint:
            raise ConflictError("임베딩 모델이 변경되었습니다. 다시 검색하세요.")
    if index:
        version = await db.scalar(
            select(KnowledgeRun.version).where(
                KnowledgeRun.dataset_id == dataset_id, KnowledgeRun.id == index.info.run_id
            )
        )
        if version != index.info.version:
            raise ConflictError(CHANGED_MESSAGE)
    current = await db.scalar(select(Dataset.updated_at).where(Dataset.id == dataset_id))
    if updated != current:
        raise ConflictError(CHANGED_MESSAGE)

    def sources(ids):
        return [
            RelatedSourceRead(
                document_id=n, row_version=documents[n].row_version, title=documents[n].title
            )
            for n in ids
        ]

    def results(matches: list[Match]) -> list[SearchPreviewHitRead]:
        hits = []
        for rank, match in enumerate(matches, 1):
            doc = documents[match.document_id]
            term = texts[match.parts[0] if match.parts else 0] if model is None else None
            conflicts = index.conflicts.get(doc.id, []) if index else []
            unique = {(p.root_id, p.start, p.end): p for p in conflicts}
            hits.append(
                SearchPreviewHitRead(
                    rank=rank,
                    previous_rank=old_positions.get(doc.id) if matches is ranked else None,
                    rerank_score=relevance.get(doc.id) if matches is ranked else None,
                    document_id=doc.id,
                    origin=numbers[doc.id],
                    title=doc.title,
                    section=doc.section,
                    text=_excerpt(doc.text, term),
                    score=match.score,
                    parts=match.parts,
                    row_version=doc.row_version,
                    original_rank=match.original_rank,
                    fact_rank=match.fact_rank,
                    evidence=match.evidence,
                    period=match.period,
                    paired_with=match.paired_with,
                    related=sources(match.related),
                    editions=sources(match.editions),
                    conflicts=list(unique.values()),
                    judgment=grades.get(doc.id) if grades is not None else None,
                )
            )
        return hits

    return SearchPreviewRead(
        text=data.text,
        mode=data.mode,
        parts=parts,
        model=model.name if model else None,
        documents=count,
        ms=(time.perf_counter() - started) * embedding.MS_PER_S,
        organized=organized,
        hits=results(ranked),
        rerank=info,
        before_rerank=results(before),
        baseline=results(baseline),
        unsplit=results(unsplit),
        split_originals=results(split_originals),
        split=split,
        index=index.info if index else None,
        warnings=warnings,
        positives=sum(v > 0 for v in grades.values()) if grades is not None else None,
        snapshot=knowledge._hash(
            [
                dataset_id,
                str(updated),
                endpoint,
                index.info.fingerprint if index else None,
                index.info.available if index else False,
                search_index.RULE_VERSION,
                [info.status, rerank.MODEL.revision] if info else None,
                organized,
            ]
        ),
    )


async def _vectors(
    db: AsyncSession,
    *,
    dataset_id: int,
    texts: list[str],
    connection: Connection,
    transport: httpx.AsyncBaseTransport | None,
) -> tuple[EmbeddingModel, list[list[float]]]:
    """현재 모델에 없는 문서 학습 글만 계산하고 질문 벡터를 반환한다."""
    model = await embedding.ensure_model(db, connection, transport=transport)
    cached = exists().where(
        Embedding.model_id == model.id, Embedding.text_hash == Document.input_hash
    )
    missing = list(
        await db.scalars(
            select(Document.input_hash)
            .where(Document.dataset_id == dataset_id, service.DOCUMENT_ACTIVE, ~cached)
            .distinct()
            .limit(MAX_UNCACHED + 1)
        )
    )
    if len(missing) > MAX_UNCACHED:
        raise InvalidInputError(
            f"임베딩이 필요한 문서가 {MAX_UNCACHED}개를 넘습니다. "
            "진단에서 뜻 분석을 먼저 실행한 뒤 다시 검색하세요."
        )
    inputs = [normalize_text(text) for text in texts]
    if missing:
        inputs.extend(await semantic.texts_for(db, dataset_id=dataset_id, text_hashes=missing))
    # 외부 응답을 기다리는 동안 DB 연결을 점유하지 않는다.
    await db.commit()
    # 문서의 글을 그대로 질문하거나 나눈 질문이 원 질문과 같아도 한 번만 계산한다.
    unique = list(dict.fromkeys(inputs))
    received = await embedding.embed_texts(connection, unique, transport=transport)
    if len(received) != len(unique):
        raise ExternalServiceError("임베딩 응답 개수가 다릅니다.")
    for vector in received:
        if len(vector) != model.dim:
            raise ExternalServiceError(
                f"임베딩 차원이 다릅니다(등록 {model.dim} · 받은 {len(vector)}). "
                "설정 › 시스템 모델에서 연결 모델을 확인하세요."
            )
        # 캐시의 halfvec로 저장할 수 없거나 영벡터라 코사인 거리를 잴 수 없는 응답.
        valid = all(isinstance(v, int | float) and abs(v) <= HALF_MAX for v in vector)
        if not valid or not any(abs(v) > HALF_ZERO_THRESHOLD for v in vector):
            raise ExternalServiceError(
                "임베딩 값이 유효하지 않습니다. 설정 › 시스템 모델에서 연결 모델을 확인하세요."
            )
    by_text = dict(zip(unique, received, strict=True))
    vectors = [by_text[text] for text in inputs]
    if missing:
        await embedding.save_vectors(
            db, model=model, text_hashes=missing, vectors=vectors[len(texts) :]
        )
        await db.commit()
    return model, vectors[: len(texts)]
