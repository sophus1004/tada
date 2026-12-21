"""검토본의 유효한 사실과 원문 인용을 연결한다. 질문과 검토 본문은 캐시하지 않는다."""

import asyncio
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field

import httpx
import numpy as np
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from dent.modules.retrieval import knowledge, knowledge_review
from dent.modules.retrieval.models import KnowledgeItem, KnowledgeRun
from dent.modules.retrieval.schemas import SearchEvidenceRead, SearchIndexRead, SearchPassageRead
from dent.system import embedding
from dent.system.exceptions import ConflictError, ExternalServiceError, InvalidInputError
from dent.system.models import Connection, EmbeddingModel
from dent.system.text import normalize_text

CANDIDATES = 12
RULE_VERSION = 3
CACHE_BYTES = 64 * 1024**2
# 미리보기 서버 프로세스 내에서만 재사용한다. 원문 연결과 승인 상태는 매번 다시 검사한다.
_cache: OrderedDict[str, np.ndarray] = OrderedDict()


async def runs(db: AsyncSession, dataset_id: int) -> list[dict]:
    rows = await db.execute(
        select(
            KnowledgeRun.id,
            KnowledgeRun.version,
            KnowledgeRun.created_at,
            func.count().filter(KnowledgeItem.state == "approved").label("approved"),
        )
        .join(KnowledgeItem, KnowledgeItem.run_id == KnowledgeRun.id)
        .where(
            KnowledgeRun.dataset_id == dataset_id,
            KnowledgeRun.completed,
            KnowledgeItem.dataset_id == dataset_id,
            KnowledgeItem.kind == "fact",
        )
        .group_by(KnowledgeRun.id)
        .order_by(KnowledgeRun.id.desc())
    )
    return [dict(row) for row in rows.mappings()]


def connection_key(c: Connection) -> str:
    return knowledge._hash([c.base_url, c.model, c.provider])


def checked(vectors: list[list[float]], expected: int, dim: int) -> np.ndarray:
    if len(vectors) != expected or any(len(v) != dim for v in vectors):
        raise ExternalServiceError("임베딩 개수 또는 차원이 등록한 모델과 다릅니다.")
    matrix = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1)
    if not np.isfinite(matrix).all() or not np.isfinite(norms).all() or np.any(norms == 0):
        raise ExternalServiceError("임베딩 값이 유효하지 않습니다.")
    return matrix / norms[:, None]


@dataclass
class Fact:
    number: int
    statement: int
    proofs: list[tuple[int, SearchPassageRead]]


@dataclass
class Index:
    info: SearchIndexRead
    facts: list[Fact]
    conflicts: dict[int, list[SearchPassageRead]]
    texts: list[str]
    matrix: np.ndarray | None = None
    superseded: set[int] = field(default_factory=set)
    counterparts: dict[int, set[int]] = field(default_factory=dict)

    async def prepare(
        self,
        connection: Connection,
        model: EmbeddingModel,
        transport: httpx.AsyncBaseTransport | None,
    ):
        if not self.texts:
            return
        key = self.info.fingerprint
        if key in _cache:
            self.info.cached = True
            self.matrix = _cache[key]
            _cache.move_to_end(key)
            return
        if len(self.texts) * model.dim * 4 > CACHE_BYTES:
            raise InvalidInputError(
                "검토본이 검색 시험의 메모리 한도를 넘습니다. 작은 검토본을 선택하세요."
            )
        async with asyncio.timeout(60):
            vectors = await embedding.embed_texts(connection, self.texts, transport=transport)
        self.matrix = checked(vectors, len(self.texts), model.dim)
        self.matrix.setflags(write=False)
        _cache[key] = self.matrix
        _cache.move_to_end(key)
        while len(_cache) > 128 or sum(m.nbytes for m in _cache.values()) > CACHE_BYTES:
            _cache.popitem(last=False)

    def candidates(self, query: list[float], part: int) -> list[SearchEvidenceRead]:
        if self.matrix is None:
            return []
        scores = self.matrix @ checked([query], 1, self.matrix.shape[1])[0]
        ordered = sorted(self.facts, key=lambda f: (-scores[f.statement], f.number))
        result = []
        documents = set()
        for fact in ordered:
            if len(documents) >= CANDIDATES:
                break
            fact_score = float(scores[fact.statement])
            # 마지막 사실에 딸린 출처는 전부 계산한다. 대표 인용만 순위에 넣고 나머지도 열 수 있게 한다.
            proofs = sorted(
                fact.proofs, key=lambda pair: (-scores[pair[0]], pair[1].document_id, pair[1].start)
            )
            documents.update(p.document_id for _, p in proofs)
            pos, proof = proofs[0]
            passage_score = float(scores[pos])
            result.append(
                SearchEvidenceRead(
                    **proof.model_dump(),
                    part=part,
                    fact_score=fact_score,
                    passage_score=passage_score,
                    score=(fact_score + passage_score) / 2,
                    alternatives=[p for _, p in proofs[1:]],
                )
            )
        return sorted(result, key=lambda e: (-e.score, e.document_id, e.start, e.fact))


async def load(
    db: AsyncSession,
    dataset_id: int,
    run_id: int | None,
    version: int | None,
    connection: Connection,
    model: EmbeddingModel,
) -> Index | None:
    if run_id is None:
        options = await runs(db, dataset_id)
        if not options:
            return None
        chosen = next((r for r in options if r["approved"]), options[0])
        run_id, version = chosen["id"], chosen["version"]
    run = await knowledge_review.get_run(db, dataset_id, run_id)
    if not run.completed or run.version != version:
        raise ConflictError("검토본이 변경되었습니다. 새로 고침한 뒤 다시 검색하세요.")
    items = await knowledge_review._items(db, run)
    proofs = await knowledge_review._proofs(db, run, with_sources=False)
    states = knowledge_review._states(items, proofs)
    passages = defaultdict(list)
    for number, rows in proofs.items():
        for p in rows:
            if p["current"]:
                passages[number].append(
                    SearchPassageRead(
                        root_id=p["document_id"],
                        root_version=p["row_version"],
                        document_id=p["leaf_id"],
                        title=p["title"],
                        quote=p["quote"],
                        start=p["start"],
                        end=p["end"],
                        revision=p["version"],
                        fact=number,
                    )
                )
    facts = []
    positions = {}
    conflicts = defaultdict(list)
    excluded = 0
    counterparts = defaultdict(set)
    older = set()
    current = set()

    def add(text: str) -> int:
        return positions.setdefault(normalize_text(text), len(positions))

    for number, item in items.items():
        if item.kind != "fact":
            continue
        others = knowledge_review._conflicts(item, states)
        if states[number] not in ("rejected", "stale") and others:
            # Show counterpart sources before additional copies of the same side.
            pair = [p for n in [*others, number] for p in passages[n]]
            for proof in passages[number]:
                conflicts[proof.document_id].extend(pair)
                counterparts[proof.document_id].update(
                    p.document_id for p in pair if p.fact != number
                )
        if states[number] != "approved" or others or not passages[number]:
            excluded += 1
            continue
        content = item.content
        revisions = [
            link
            for link in content.get("links", [])
            if link["kind"] == "revision" and states.get(link["number"]) == "approved"
        ]
        target = older if any(link.get("older") for link in revisions) else current
        target.update(p.document_id for p in passages[number])
        text = content["statement"]
        for field_name in ("condition", "effective"):
            extra = content.get(field_name)
            if extra and extra not in text:
                text += " " + extra
        facts.append(Fact(number, add(text), [(add(p.quote), p) for p in passages[number]]))
    texts = list(positions)
    fingerprint = knowledge._hash(
        [
            RULE_VERSION,
            dataset_id,
            run_id,
            version,
            connection_key(connection),
            model.id,
            model.dim,
            texts,
            [
                (
                    f.number,
                    f.statement,
                    [
                        (i, p.document_id, p.root_id, p.revision, p.start, p.end)
                        for i, p in f.proofs
                    ],
                )
                for f in facts
            ],
        ]
    )
    info = SearchIndexRead(
        run_id=run_id,
        version=version,
        facts=len(facts),
        passages=sum(len(f.proofs) for f in facts),
        excluded=excluded,
        fingerprint=fingerprint,
        cached=False,
    )
    return Index(
        info,
        facts,
        dict(conflicts),
        texts,
        superseded=older - current,
        counterparts=dict(counterparts),
    )


@dataclass
class Match:
    document_id: int
    score: float | None
    parts: list[int] = field(default_factory=list)
    evidence: list[SearchEvidenceRead] = field(default_factory=list)
    original_rank: int | None = None
    fact_rank: int | None = None
    paired_with: int | None = None
    period: str = ""
    related: list[int] = field(default_factory=list)
    editions: list[int] = field(default_factory=list)


def fuse(originals: list[Match], evidence: list[SearchEvidenceRead]) -> list[Match]:
    """원문 순위와 사실·인용의 평균 점수 순위를 결합한다. 한 문서는 경로별 한 표만 가진다."""
    if not evidence:
        return originals
    merged = {
        m.document_id: Match(m.document_id, m.score, original_rank=i)
        for i, m in enumerate(originals, 1)
    }
    rank = 0
    for proof in evidence:
        row = merged.setdefault(proof.document_id, Match(proof.document_id, proof.score))
        if not row.evidence:
            rank += 1
            row.fact_rank = rank
        row.evidence.append(proof)

    def key(row: Match):
        value = sum(1 / (1 + r) for r in (row.original_rank, row.fact_rank) if r)
        return (-value, row.original_rank or 10**9, row.document_id)

    ranked = sorted(merged.values(), key=key)
    # 일부 문서만 정리한 검토본 때문에 더 잘 맞는 원문이 밀리지 않도록 한다.
    if originals:
        first = merged[originals[0].document_id]
        if not first.evidence and first.score is not None and first.score > evidence[0].score:
            ranked.remove(first)
            ranked.insert(0, first)
    return ranked
