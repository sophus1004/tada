"""원문 · 같은 글: 코퍼스 문서(청크)를 세 층(원문 → 청크 → 같은 글)으로 본다.

운영 검색은 청크로 찾고(찾는 단위), 본문이 같은 청크는 한 줄로 접고, 원문으로 보여 주거나 앞뒤 청크를 붙인다
(보여 주는 단위). TADA는 이 세 층을 데이터로 정해 코퍼스 내보내기에 싣고, 정답이 어떤 모양으로 흩어져 있는지
(정답 모양)를 센다. 저장한 칸(원문 칸 · 나누기 기록 · 본문 해시)으로 그때그때 센다.

- 원문: 원문 칸(group_key) 값이 같은 문서들. 원문 칸이 없으면 나누기 전 원문 하나(청크면 source_document_id를
  끝까지 따라간 문서). 원문 번호는 원문에 든 문서(가린 원문 포함)의 가장 작은 번호다(다른 묶음과 같은 대표 규칙).
- 차례: 원문 안 자리(0부터). 나누기 전 원문 번호 → 청크 차례 경로 → 번호 순이라 앞뒤 청크가 이웃한다.
- 같은 글: 본문 해시가 같은 코퍼스 문서들, 대표는 가장 작은 번호. 근접 중복은 넣지 않는다
  (숫자 하나만 다른 '5일' · '3일' 같은 글을 하나로 접으면 운영 검색이 틀린 답을 낸다).
- 정답 모양(질의마다): 조각 = 정답 문서의 서로 다른 본문. single(조각 하나 · 한 원문) · one_origin(조각 여럿이
  한 원문 안) · repeated(한 원문으로 덮이지만 같은 글이 여러 원문에 있음) · scattered(어떤 원문 하나도 모든 조각을
  갖지 않음). 같은 글은 판정하지 않은 문서까지 본다(정답 글이 다른 원문에도 있으면 그 원문도 그 조각을 가진다).
"""

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum

from sqlalchemy import (
    CTE,
    ColumnElement,
    Select,
    Subquery,
    Text,
    and_,
    case,
    cast,
    distinct,
    func,
    literal,
    or_,
    select,
)
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from tada.modules.retrieval import service as retrieval_service
from tada.modules.retrieval.models import (
    POSITIVE_MIN_GRADE,
    Document,
    Judgment,
    Query,
    SourceOccurrence,
)
from tada.modules.retrieval.service import DOCUMENT_ACTIVE, QUERY_INCLUDED
from tada.system.db import any_id
from tada.system.exceptions import NotFoundError
from tada.system.models import Import
from tada.system.text import make_text_hash

# 문서 패널에 보이는 같은 원문의 조각 · 같은 글의 수 (원문 칸 원문은 조각이 수백일 수 있다)
LAYER_SHOWN = 50

# 조각이 여럿이라고 보는 가장 작은 수
MANY_PIECES = 2

# 코퍼스 탭의 그림은 고른 원문 · 질의 둘레만 그린다(데이터 전체를 그리면 선이 엉킨다). 그림 크기는 데이터가 아니라
# 고른 것에 묶인다: 같은 글로 이어진 · 정답 조각이 든 다른 원문은 이 수까지, 같은 글 문서는 앞의 이 수까지
# (상용구처럼 수천 문서에 같은 글이 있을 수 있다), 나머지는 '외 n'으로 센다.
GRAPH_ORIGINS_SHOWN = 8
GRAPH_SAME_SHOWN = 40
# 질의 그림에서 원문의 조각을 모두 그리는 가장 큰 조각 수 (넘으면 정답 조각만 그려 차례로 자리를 보인다)
GRAPH_FULL_PARTS = 12
# 원문 그림 아래에 보이는 정답 질의 수
GRAPH_QUERIES_SHOWN = 20
# 원문 목록의 제목이 없을 때 보이는 본문 앞부분 길이
ORIGIN_SNIPPET_LENGTH = 120

ORIGIN_NOT_FOUND_MESSAGE = "원문을 찾을 수 없습니다."


# 정답 모양 목록의 차례 (흩어진 것부터: 운영 검색이 정답을 모아야 하는 질의)
SHAPE_ORDER = ("scattered", "repeated", "one_origin", "single")


class AnswerShape(StrEnum):
    """질의의 정답 모양 (정답이 있는 질의만)."""

    SINGLE = "single"
    ONE_ORIGIN = "one_origin"
    REPEATED = "repeated"
    SCATTERED = "scattered"


# 원문을 정한 방법: 원문 칸 · 나누기 · 문서 하나
ORIGIN_BY_GROUP = "group"
ORIGIN_BY_SPLIT = "split"
ORIGIN_BY_SINGLE = "single"


@dataclass(frozen=True)
class LayerRow:
    """세 층을 셀 때 읽는 문서 한 줄."""

    id: int
    source_document_id: int | None
    chunk_index: int | None
    group_key: str | None
    text_hash: str
    # 코퍼스 문서인지 (휴지통 밖 · 나누기로 대신하지 않음)
    active: bool


@dataclass(frozen=True)
class Layers:
    """코퍼스 문서마다 세 층의 자리."""

    # 코퍼스 문서 → 원문 번호 · 원문 안 차례(0부터)
    origin: dict[int, int]
    order: dict[int, int]
    # 원문 번호 → 코퍼스 조각 수 · 원문을 정한 방법(group · split · single)
    parts: dict[int, int]
    origin_by: dict[int, str]
    # 원문 번호 → 조각들(차례대로)
    members: dict[int, list[int]]
    # 코퍼스 문서 → 같은 글 대표(가장 작은 번호, 혼자면 자기)
    same_body: dict[int, int]
    # 코퍼스 문서 → 나누기 전 원문 번호 (나누지 않았으면 자기)
    roots: dict[int, int]


@dataclass(frozen=True)
class DocumentLayers:
    """문서 패널의 세 층: 원문 번호 · 차례 · 조각 수 · 같은 원문의 다른 조각 · 같은 글(다른 문서)."""

    origin: int
    order: int
    parts: int
    origin_by: str
    siblings: list[Document]
    same_body: list[Document]


@dataclass(frozen=True)
class OriginalPage:
    """나누기 전의 문서와 같은 원문 안에서 고른 조각의 위치."""

    root: Document
    order: int | None
    parts: int
    previous_id: int | None
    next_id: int | None


@dataclass(frozen=True)
class OriginSummary:
    """코퍼스 탭 머리: 원문 · 문서 · 같은 글 · 원문 속성."""

    # 원문 수와 정한 방법별 수
    origins: int
    by_group: int
    by_split: int
    by_single: int
    # 코퍼스 문서 수 · 한 원문의 가장 많은 조각 수
    documents: int
    max_parts: int
    # 같은 글 묶음(본문이 같은 코퍼스 문서 2개 이상) 수 · 묶음에 든 문서 수
    same_groups: int
    same_documents: int
    # 원문 속성 칸 이름(가나다순) · 속성이 있는 원문 수
    attribute_columns: list[str]
    with_attributes: int
    # 정답 모양별 학습에 쓰는 질의 수 (정답이 있는 질의만)
    answer_shapes: dict[str, int]


@dataclass(frozen=True)
class OriginRow:
    """원문 목록의 한 줄."""

    # 원문 번호
    id: int
    # 원문 번호 문서의 제목 · 본문 앞부분 (제목이 없을 때 보인다)
    title: str
    snippet: str
    origin_by: str
    group_key: str | None
    # 코퍼스 조각 수
    parts: int
    # 같은 글이 다른 코퍼스 문서에도 있는 조각 수
    same_body: int
    # 이 원문의 조각을 정답으로 둔 학습에 쓰는 질의 수
    queries: int
    attributes: dict[str, str]


@dataclass(frozen=True)
class AnswerQuery:
    """정답이 있는 질의 한 건과 정답 모양 · 조각 수 · 조각을 가진 원문 수."""

    id: int
    text: str
    # 정답 모양 (휴지통 밖 코퍼스 정답이 없으면 None)
    shape: str | None
    pieces: int
    origins: int


@dataclass(frozen=True)
class GraphOrigin:
    """그림의 원문 한 칸."""

    id: int
    title: str
    snippet: str
    origin_by: str
    group_key: str | None
    parts: int
    attributes: dict[str, str]
    # 고른 원문인지 (원문 그림)
    selected: bool
    # 그리지 않은 조각 수
    hidden: int


@dataclass(frozen=True)
class GraphChunk:
    """그림의 조각(코퍼스 문서) 한 칸."""

    document: Document
    # 원문 번호 · 원문 안 차례(0부터)
    origin: int
    order: int
    # 같은 글 대표 번호
    body: int
    # 질의 그림: positive(판정한 정답) · same(정답과 같은 글, 판정 없음). 그 밖은 None
    mark: str | None
    # 질의 그림: 조각 번호 (정답 본문마다 1부터)
    piece: int | None
    # 이 문서를 정답으로 둔 학습에 쓰는 질의 수
    positives: int


@dataclass(frozen=True)
class GraphBody:
    """그림의 같은 글 한 칸 (본문 하나)."""

    # 같은 글 대표 번호 (가장 작은 번호)
    id: int
    # 이 본문을 가진 코퍼스 문서 수 (그리지 않은 것 포함)
    documents: int
    # 질의 그림: 조각 번호
    piece: int | None


@dataclass(frozen=True)
class OriginGraph:
    """코퍼스 탭의 그림: 고른 원문 · 질의 둘레의 원문 → 조각 → 같은 글."""

    origins: list[GraphOrigin]
    chunks: list[GraphChunk]
    bodies: list[GraphBody]
    # 같은 글인데 그리지 않은 문서 수 (원문 · 문서 상한을 넘은 것)
    hidden_documents: int
    # 원문 그림: 이 원문의 조각을 정답으로 둔 질의 (앞의 GRAPH_QUERIES_SHOWN) · 모두의 수
    queries: list[AnswerQuery]
    query_total: int
    # 질의 그림: 고른 질의
    query: AnswerQuery | None


# 원문 열쇠: ("g", 원문 칸 값) 또는 ("d", 나누기 전 원문 번호)
OriginKey = tuple[str, str | int]


@dataclass
class _Drawn:
    """그릴 원문 하나: 센 세 층 · 원문 번호 · 그릴 조각들(차례대로)."""

    layers: Layers
    number: int
    shown: list[int]
    selected: bool = False


async def load_layers(db: AsyncSession, *, dataset_id: int) -> Layers:
    """데이터셋의 모든 코퍼스 문서의 세 층. 코퍼스 내보내기가 쓴다."""
    return compute_layers(await _layer_rows(db, Document.dataset_id == dataset_id))


def compute_layers(rows: Sequence[LayerRow]) -> Layers:
    """읽은 줄로 세 층을 센다. 가린 원문 · 휴지통 문서도 받아 원문을 따라가는 데 쓰고, 자리는 코퍼스 문서에만 준다."""
    by_id = {row.id: row for row in rows}

    def root_and_path(row: LayerRow) -> tuple[int, tuple[int, ...]]:
        # 나누기 전 원문까지 거슬러 올라가며 청크 차례를 모은다(청크를 다시 나눈 것도). 고리가 있어도 멈춘다.
        path: list[int] = []
        current = row
        seen = {row.id}
        while current.source_document_id in by_id and current.source_document_id not in seen:
            path.append(current.chunk_index or 0)
            current = by_id[current.source_document_id]
            seen.add(current.id)
        return current.id, tuple(reversed(path))

    roots = {row.id: root_and_path(row) for row in rows}
    group_number: dict[str, int] = {}
    for row in rows:
        if row.group_key is not None:
            root = roots[row.id][0]
            group_number[row.group_key] = min(group_number.get(row.group_key, root), root)

    members: dict[int, list[LayerRow]] = defaultdict(list)
    origin_by: dict[int, str] = {}
    for row in rows:
        if not row.active:
            continue
        root, path = roots[row.id]
        if row.group_key is not None:
            number = group_number[row.group_key]
            origin_by[number] = ORIGIN_BY_GROUP
        else:
            number = root
            origin_by.setdefault(number, ORIGIN_BY_SPLIT if path else ORIGIN_BY_SINGLE)
        members[number].append(row)

    origin: dict[int, int] = {}
    order: dict[int, int] = {}
    ordered: dict[int, list[int]] = {}
    for number, found in members.items():
        found.sort(key=lambda row: (*roots[row.id], row.id))
        ordered[number] = [row.id for row in found]
        for index, row in enumerate(found):
            origin[row.id] = number
            order[row.id] = index

    smallest: dict[str, int] = {}
    for row in rows:
        if row.active:
            smallest[row.text_hash] = min(smallest.get(row.text_hash, row.id), row.id)
    same_body = {row.id: smallest[row.text_hash] for row in rows if row.active}
    return Layers(
        origin=origin,
        order=order,
        parts={number: len(found) for number, found in ordered.items()},
        origin_by=origin_by,
        members=ordered,
        same_body=same_body,
        roots={row.id: roots[row.id][0] for row in rows if row.active},
    )


async def import_positions(
    db: AsyncSession, dataset_id: int, ids: set[int]
) -> dict[int, list[tuple[SourceOccurrence, str]]]:
    """문서로 합쳐지기 전의 파일과 행을 원문별로 찾는다."""
    sources = defaultdict(list)
    for source, name in await db.execute(
        select(SourceOccurrence, Import.source_name)
        .join(Import, SourceOccurrence.import_id == Import.id)
        .where(
            SourceOccurrence.dataset_id == dataset_id,
            Import.dataset_id == dataset_id,
            SourceOccurrence.document_id == any_id(ids),
        )
        .order_by(SourceOccurrence.id)
    ):
        sources[source.document_id].append((source, name))
    return sources


def describe_positions(positions: list[tuple[SourceOccurrence, str]], text: str) -> list[dict]:
    """현재 본문 또는 인용한 버전이 가져온 본문과 같은지 명시한다."""
    text_hash = make_text_hash(text)
    return [
        {
            "import_id": src.import_id,
            "name": name,
            "line": src.line,
            "field": src.field,
            "title": src.info["title"],
            "group": src.info["group"],
            "key": src.info["key"],
            "split": src.info["split"],
            "attributes": src.info["attributes"],
            "matches": src.info["hash"] == text_hash,
        }
        for src, name in positions
    ]


async def original_page(db: AsyncSession, *, document: Document) -> OriginalPage:
    """본문은 실제 부모를 따라가고, 앞뒤 이동은 원문 칸을 포함한 전체 차례를 따른다."""
    root_id = await _root_of(db, document=document)
    root = await db.get(Document, root_id)
    if root is None or root.dataset_id != document.dataset_id:
        raise NotFoundError(ORIGIN_NOT_FOUND_MESSAGE)
    key = await _origin_key(db, document=root)
    layers, _rows = await _layers_of(db, dataset_id=root.dataset_id, key=key)
    # 열쇠 하나에 든 코퍼스 문서만 있다. 가린 원문에서 열면 첫 조각부터 볼 수 있다.
    members = next(iter(layers.members.values()), [])
    order = layers.order.get(document.id)
    start = order + 1 if order is not None else 0
    return OriginalPage(
        root=root,
        order=order,
        parts=len(members),
        previous_id=members[order - 1] if order is not None and order > 0 else None,
        next_id=members[start] if start < len(members) else None,
    )


async def document_layers(db: AsyncSession, *, document: Document) -> DocumentLayers | None:
    """문서 패널의 세 층. 코퍼스 문서가 아니면(휴지통 · 나누기로 대신함) None."""
    if document.trashed_at is not None or document.replaced_at is not None:
        return None
    key = await _origin_key(db, document=document)
    layers, _rows = await _layers_of(db, dataset_id=document.dataset_id, key=key)
    number = layers.origin.get(document.id)
    if number is None:
        return None
    sibling_ids = [doc for doc in layers.members[number] if doc != document.id][:LAYER_SHOWN]
    siblings = await _documents_in_order(db, sibling_ids)
    same = list(
        (
            await db.scalars(
                select(Document)
                .where(
                    Document.dataset_id == document.dataset_id,
                    Document.text_hash == document.text_hash,
                    Document.id != document.id,
                    DOCUMENT_ACTIVE,
                )
                .order_by(Document.id)
                .limit(LAYER_SHOWN)
            )
        ).all()
    )
    return DocumentLayers(
        origin=number,
        order=layers.order[document.id],
        parts=layers.parts[number],
        origin_by=layers.origin_by[number],
        siblings=siblings,
        same_body=same,
    )


def answer_shapes(dataset_id: int) -> Select[tuple[int, str, int, int]]:
    """질의 번호 · 정답 모양(AnswerShape 값) · 조각 수 · 조각을 가진 원문 수. 휴지통 밖 코퍼스 정답이 있는 질의만 나온다
    (질의 상태는 부른 쪽이 거른다).

    한 문장으로 센다: 나누기 전 원문을 재귀로 찾고 → 코퍼스 문서마다 원문 열쇠(원문 칸 'g:값', 없으면 'd:원문 번호') →
    질의마다 조각(정답 본문) → 조각마다 그 글을 가진 원문들 → 조각 수 · 한 조각이 든 원문 수의 최대 · 한 원문이 덮는 조각 수의 최대.
    """
    chain = _chain(dataset_id)
    origin_key = func.coalesce(
        literal("g:", Text).concat(Document.group_key),
        literal("d:", Text).concat(cast(chain.c.root, Text)),
    )
    corpus = (
        select(
            Document.id.label("id"),
            Document.text_hash.label("text_hash"),
            origin_key.label("origin"),
        )
        .join(chain, chain.c.id == Document.id)
        .where(Document.dataset_id == dataset_id, DOCUMENT_ACTIVE)
        .cte("corpus")
    )
    pieces = (
        select(Judgment.query_id.label("query_id"), corpus.c.text_hash)
        .join(corpus, corpus.c.id == Judgment.document_id)
        .where(Judgment.dataset_id == dataset_id, Judgment.grade >= POSITIVE_MIN_GRADE)
        .distinct()
        .cte("pieces")
    )
    piece_origins = (
        select(pieces.c.query_id, pieces.c.text_hash, corpus.c.origin)
        .join(corpus, corpus.c.text_hash == pieces.c.text_hash)
        .distinct()
        .cte("piece_origins")
    )
    per_piece = (
        select(
            piece_origins.c.query_id,
            func.count(distinct(piece_origins.c.origin)).label("origins"),
        )
        .group_by(piece_origins.c.query_id, piece_origins.c.text_hash)
        .subquery()
    )
    per_origin = (
        select(piece_origins.c.query_id, func.count().label("covered"))
        .group_by(piece_origins.c.query_id, piece_origins.c.origin)
        .subquery()
    )
    spread = (
        select(
            per_piece.c.query_id,
            func.count().label("pieces"),
            func.max(per_piece.c.origins).label("spread"),
        )
        .group_by(per_piece.c.query_id)
        .subquery()
    )
    cover = (
        select(per_origin.c.query_id, func.max(per_origin.c.covered).label("covered"))
        .group_by(per_origin.c.query_id)
        .subquery()
    )
    shape = case(
        (
            and_(spread.c.pieces >= MANY_PIECES, cover.c.covered < spread.c.pieces),
            AnswerShape.SCATTERED.value,
        ),
        (spread.c.spread >= MANY_PIECES, AnswerShape.REPEATED.value),
        (spread.c.pieces >= MANY_PIECES, AnswerShape.ONE_ORIGIN.value),
        else_=AnswerShape.SINGLE.value,
    )
    reach = (
        select(
            piece_origins.c.query_id,
            func.count(distinct(piece_origins.c.origin)).label("origins"),
        )
        .group_by(piece_origins.c.query_id)
        .subquery()
    )
    return (
        select(
            spread.c.query_id.label("query_id"),
            shape.label("shape"),
            spread.c.pieces.label("pieces"),
            reach.c.origins.label("origins"),
        )
        .join(cover, cover.c.query_id == spread.c.query_id)
        .join(reach, reach.c.query_id == spread.c.query_id)
    )


# ---------- 코퍼스 탭 ----------


async def origin_numbers(
    db: AsyncSession, *, dataset_id: int, ids: Iterable[int]
) -> dict[int, int]:
    """검색된 코퍼스 문서들의 원문 번호를 한 번에 읽는다."""
    corpus = _corpus(dataset_id)
    rows = await db.execute(select(corpus.c.id, corpus.c.origin).where(corpus.c.id.in_(ids)))
    return {row.id: row.origin for row in rows}


async def origin_summary(db: AsyncSession, *, dataset_id: int) -> OriginSummary:
    """코퍼스 탭 머리의 수 (원문 · 문서 · 같은 글 · 원문 속성 · 정답 모양). 데이터셋이 없으면 NotFoundError."""
    await retrieval_service.get_dataset(db, dataset_id=dataset_id)
    corpus = _corpus(dataset_id)
    groups = _origin_groups(corpus)
    origin_by = _origin_by(groups)
    has_attributes = cast(Document.attributes, Text) != "{}"
    origin_row = (
        await db.execute(
            select(
                func.count(),
                func.count().filter(origin_by == ORIGIN_BY_GROUP),
                func.count().filter(origin_by == ORIGIN_BY_SPLIT),
                func.count().filter(origin_by == ORIGIN_BY_SINGLE),
                func.coalesce(func.max(groups.c.parts), 0),
                func.count().filter(has_attributes),
            )
            .select_from(groups)
            .join(Document, Document.id == groups.c.number)
        )
    ).one()
    is_shared = corpus.c.same >= MANY_PIECES
    corpus_row = (
        await db.execute(
            select(
                func.count(),
                func.count(distinct(corpus.c.text_hash)).filter(is_shared),
                func.count().filter(is_shared),
            ).select_from(corpus)
        )
    ).one()
    keys = func.jsonb_object_keys(Document.attributes).label("key")
    columns = list(
        await db.scalars(
            select(keys)
            .where(Document.dataset_id == dataset_id, DOCUMENT_ACTIVE)
            .distinct()
            .order_by(keys)
        )
    )
    shapes = answer_shapes(dataset_id).subquery()
    shape_counts = {
        row.shape: int(row.count)
        for row in await db.execute(
            select(shapes.c.shape, func.count().label("count"))
            .join(Query, Query.id == shapes.c.query_id)
            .where(QUERY_INCLUDED)
            .group_by(shapes.c.shape)
        )
    }
    return OriginSummary(
        origins=int(origin_row[0]),
        by_group=int(origin_row[1]),
        by_split=int(origin_row[2]),
        by_single=int(origin_row[3]),
        documents=int(corpus_row[0]),
        max_parts=int(origin_row[4]),
        same_groups=int(corpus_row[1]),
        same_documents=int(corpus_row[2]),
        attribute_columns=columns,
        with_attributes=int(origin_row[5]),
        answer_shapes=shape_counts,
    )


async def list_origins(
    db: AsyncSession,
    *,
    dataset_id: int,
    q: str | None = None,
    by: str | None = None,
    sort: str = "parts",
    limit: int,
    offset: int,
) -> tuple[list[OriginRow], int]:
    """원문 한 쪽과 조건에 맞는 전체 수. 검색은 제목 · 원문 칸 · 원문 속성. 데이터셋이 없으면 NotFoundError."""
    await retrieval_service.get_dataset(db, dataset_id=dataset_id)
    corpus = _corpus(dataset_id)
    groups = _origin_groups(corpus)
    origin_by = _origin_by(groups)
    counts = _query_counts(corpus)
    queries = func.coalesce(counts.c.queries, 0)
    conditions = []
    if q:
        pattern = retrieval_service.contains_pattern(q)
        conditions.append(
            or_(
                Document.title.ilike(pattern, escape="\\"),
                groups.c.group_key.ilike(pattern, escape="\\"),
                cast(Document.attributes, Text).ilike(pattern, escape="\\"),
            )
        )
    if by is not None:
        conditions.append(origin_by == by)
    found = (
        select(
            groups.c.number,
            groups.c.parts,
            groups.c.same_body,
            groups.c.group_key,
            origin_by.label("origin_by"),
            queries.label("queries"),
            Document.title,
            func.left(Document.text, ORIGIN_SNIPPET_LENGTH * 2).label("head"),
            Document.attributes,
        )
        .join(Document, Document.id == groups.c.number)
        .outerjoin(counts, counts.c.number == groups.c.number)
        .where(*conditions)
    )
    total = int(await db.scalar(select(func.count()).select_from(found.subquery())) or 0)
    # 같은 값이면 원문 번호로 한 번 더 정렬한다(쪽을 넘겨도 줄이 겹치거나 빠지지 않게).
    order = {
        "parts": (groups.c.parts.desc(), groups.c.number),
        "queries": (queries.desc(), groups.c.number),
        "number": (groups.c.number,),
    }[sort]
    rows = await db.execute(found.order_by(*order).limit(limit).offset(offset))
    return [
        OriginRow(
            id=row.number,
            title=row.title,
            snippet=_snippet(row.head),
            origin_by=row.origin_by,
            group_key=row.group_key,
            parts=int(row.parts),
            same_body=int(row.same_body),
            queries=int(row.queries),
            attributes=dict(row.attributes or {}),
        )
        for row in rows
    ], total


async def list_answer_queries(
    db: AsyncSession,
    *,
    dataset_id: int,
    shape: str | None = None,
    q: str | None = None,
    limit: int,
    offset: int,
) -> tuple[list[AnswerQuery], int, dict[str, int]]:
    """정답이 있는 학습에 쓰는 질의 한 쪽 · 전체 수 · 모양별 수(검색어만 걸러 셈). 흩어진 것부터.

    데이터셋이 없으면 NotFoundError.
    """
    await retrieval_service.get_dataset(db, dataset_id=dataset_id)
    shapes = answer_shapes(dataset_id).subquery()
    conditions = [Query.dataset_id == dataset_id, QUERY_INCLUDED]
    if q:
        conditions.append(Query.text.ilike(retrieval_service.contains_pattern(q), escape="\\"))
    base = (
        select(Query.id, Query.text, shapes.c.shape, shapes.c.pieces, shapes.c.origins)
        .join(shapes, shapes.c.query_id == Query.id)
        .where(*conditions)
    )
    counted = base.subquery()
    counts = {
        row.shape: int(row.count)
        for row in await db.execute(
            select(counted.c.shape, func.count().label("count")).group_by(counted.c.shape)
        )
    }
    found = base.where(shapes.c.shape == shape) if shape is not None else base
    total = sum(counts.values()) if shape is None else counts.get(shape, 0)
    rank = case(
        *((shapes.c.shape == name, index) for index, name in enumerate(SHAPE_ORDER)),
        else_=len(SHAPE_ORDER),
    )
    rows = await db.execute(
        found.order_by(rank, shapes.c.origins.desc(), shapes.c.pieces.desc(), Query.id)
        .limit(limit)
        .offset(offset)
    )
    return (
        [
            AnswerQuery(
                id=row.id,
                text=row.text,
                shape=row.shape,
                pieces=int(row.pieces),
                origins=int(row.origins),
            )
            for row in rows
        ],
        total,
        counts,
    )


async def origin_graph(db: AsyncSession, *, dataset_id: int, number: int) -> OriginGraph:
    """고른 원문의 그림: 조각(차례대로, 앞의 LAYER_SHOWN) · 같은 글로 이어진 다른 원문의 그 조각 · 정답 질의.

    데이터셋이나 원문이 없으면 NotFoundError.
    """
    await retrieval_service.get_dataset(db, dataset_id=dataset_id)
    head = await db.get(Document, number)
    if head is None or head.dataset_id != dataset_id:
        raise NotFoundError(ORIGIN_NOT_FOUND_MESSAGE)
    key = await _origin_key(db, document=head)
    layers, rows = await _layers_of(db, dataset_id=dataset_id, key=key)
    if number not in layers.members:
        raise NotFoundError(ORIGIN_NOT_FOUND_MESSAGE)
    shown = layers.members[number][:LAYER_SHOWN]
    hash_of = {row.id: row.text_hash for row in rows}
    hashes = {hash_of[doc] for doc in shown}
    outside = and_(
        Document.dataset_id == dataset_id,
        DOCUMENT_ACTIVE,
        Document.text_hash.in_(hashes),
        Document.id.not_in(_origin_ids(dataset_id, key)),
    )
    others = list(
        (
            await db.scalars(
                select(Document).where(outside).order_by(Document.id).limit(GRAPH_SAME_SHOWN)
            )
        ).all()
    )
    other_total = int(await db.scalar(select(func.count()).where(outside)) or 0)
    found = await _place(db, dataset_id=dataset_id, documents=others, known={key: layers})
    drawn = [_Drawn(layers=layers, number=number, shown=shown, selected=True)]
    drawn += [
        _Drawn(layers=other_layers, number=other_number, shown=ids)
        for other_layers, other_number, ids in found
    ]
    placed = sum(len(ids) for _layers, _number, ids in found)
    queries, query_total = await _origin_queries(db, dataset_id=dataset_id, key=key)
    return await _finish_graph(
        db,
        dataset_id=dataset_id,
        drawn=drawn,
        positive_ids=set(),
        pieces={},
        hidden_documents=other_total - placed,
        queries=queries,
        query_total=query_total,
        query=None,
    )


async def query_graph(db: AsyncSession, *, query: Query) -> OriginGraph:
    """고른 질의의 그림: 정답 조각과 그 같은 글이 든 원문들(조각이 적으면 모든 조각, 많으면 정답 조각만)."""
    dataset_id = query.dataset_id
    positives = list(
        (
            await db.scalars(
                select(Document)
                .join(Judgment, Judgment.document_id == Document.id)
                .where(
                    Judgment.query_id == query.id,
                    Judgment.grade >= POSITIVE_MIN_GRADE,
                    DOCUMENT_ACTIVE,
                )
                .order_by(Document.id)
            )
        ).all()
    )
    pieces: dict[str, int] = {}
    for document in positives:
        pieces.setdefault(document.text_hash, len(pieces) + 1)
    info = await _answer_query(db, query=query)
    if not pieces:
        return OriginGraph(
            origins=[],
            chunks=[],
            bodies=[],
            hidden_documents=0,
            queries=[],
            query_total=0,
            query=info,
        )
    positive_ids = {document.id for document in positives}
    holders = and_(
        Document.dataset_id == dataset_id, DOCUMENT_ACTIVE, Document.text_hash.in_(pieces)
    )
    judged_first = case((Document.id.in_(positive_ids), 0), else_=1)
    holding = list(
        (
            await db.scalars(
                select(Document)
                .where(holders)
                .order_by(judged_first, Document.id)
                .limit(GRAPH_SAME_SHOWN)
            )
        ).all()
    )
    holder_total = int(await db.scalar(select(func.count()).where(holders)) or 0)
    found = await _place(db, dataset_id=dataset_id, documents=holding, known={})
    drawn: list[_Drawn] = []
    for layers, number, ids in found:
        members = layers.members[number]
        shown = members if len(members) <= GRAPH_FULL_PARTS else ids
        drawn.append(_Drawn(layers=layers, number=number, shown=shown))
    placed = sum(len(ids) for _layers, _number, ids in found)
    return await _finish_graph(
        db,
        dataset_id=dataset_id,
        drawn=drawn,
        positive_ids=positive_ids,
        pieces=pieces,
        hidden_documents=holder_total - placed,
        queries=[],
        query_total=0,
        query=info,
    )


# ---------- 안에서만 쓰는 함수 ----------


def _chain(dataset_id: int) -> CTE:
    """문서마다 나누기 전 원문 번호(root)를 재귀로 찾는다."""
    chain = (
        select(Document.id.label("id"), Document.id.label("root"))
        .where(Document.dataset_id == dataset_id, Document.source_document_id.is_(None))
        .cte("chain", recursive=True)
    )
    child = aliased(Document)
    return chain.union_all(
        select(child.id, chain.c.root).where(child.source_document_id == chain.c.id)
    )


def _corpus(dataset_id: int) -> CTE:
    """코퍼스 문서마다 원문 번호(origin) · 원문 칸 · 나누기 전 원문 · 본문 해시 · 같은 본문의 코퍼스 문서 수(same).

    원문 칸 원문의 번호는 그 칸 값을 가진 모든 문서(가린 원문 포함)의 나누기 전 원문 번호 가운데 가장 작은 것이다
    (compute_layers와 같은 규칙).
    """
    chain = _chain(dataset_id)
    number = case(
        (
            Document.group_key.is_not(None),
            func.min(chain.c.root).over(partition_by=Document.group_key),
        ),
        else_=chain.c.root,
    )
    documents = (
        select(
            Document.id.label("id"),
            Document.group_key.label("group_key"),
            Document.text_hash.label("text_hash"),
            chain.c.root.label("root"),
            number.label("origin"),
            DOCUMENT_ACTIVE.label("active"),
        )
        .join(chain, chain.c.id == Document.id)
        .where(Document.dataset_id == dataset_id)
        .cte("documents")
    )
    return (
        select(
            documents.c.id,
            documents.c.group_key,
            documents.c.text_hash,
            documents.c.root,
            documents.c.origin,
            func.count().over(partition_by=documents.c.text_hash).label("same"),
        )
        .where(documents.c.active)
        .cte("corpus")
    )


def _origin_groups(corpus: CTE) -> Subquery:
    """원문마다 번호 · 조각 수 · 같은 글이 다른 문서에도 있는 조각 수 · 원문 칸 · 나눈 조각이 있는지."""
    return (
        select(
            corpus.c.origin.label("number"),
            func.count().label("parts"),
            func.count().filter(corpus.c.same >= MANY_PIECES).label("same_body"),
            func.max(corpus.c.group_key).label("group_key"),
            func.bool_or(corpus.c.id != corpus.c.root).label("split"),
        )
        .group_by(corpus.c.origin)
        .subquery("origin_groups")
    )


def _origin_by(groups: Subquery) -> ColumnElement[str]:
    """원문을 정한 방법 (group · split · single)."""
    return case(
        (groups.c.group_key.is_not(None), ORIGIN_BY_GROUP),
        (groups.c.split, ORIGIN_BY_SPLIT),
        else_=ORIGIN_BY_SINGLE,
    )


def _query_counts(corpus: CTE) -> Subquery:
    """원문마다 그 조각을 정답으로 둔 학습에 쓰는 질의 수."""
    return (
        select(
            corpus.c.origin.label("number"),
            func.count(distinct(Judgment.query_id)).label("queries"),
        )
        .join(Judgment, Judgment.document_id == corpus.c.id)
        .join(Query, Query.id == Judgment.query_id)
        .where(Judgment.grade >= POSITIVE_MIN_GRADE, QUERY_INCLUDED)
        .group_by(corpus.c.origin)
        .subquery("query_counts")
    )


def _snippet(text: str | None) -> str:
    return " ".join((text or "").split())[:ORIGIN_SNIPPET_LENGTH]


async def _origin_key(db: AsyncSession, *, document: Document) -> OriginKey:
    """문서가 든 원문의 열쇠: 원문 칸 값, 없으면 나누기 전 원문 번호."""
    if document.group_key is not None:
        return ("g", document.group_key)
    return ("d", await _root_of(db, document=document))


def _origin_ids(dataset_id: int, key: OriginKey) -> Select[tuple[int]]:
    """원문 열쇠에 든 문서 번호들(가린 원문 · 휴지통 포함): 원문 칸 값이 같은 문서, 아니면 나누기 전 원문의 나무."""
    kind, value = key
    if kind == "g":
        return select(Document.id).where(
            Document.dataset_id == dataset_id, Document.group_key == value
        )
    tree = select(Document.id).where(Document.id == value).cte("tree", recursive=True)
    child = aliased(Document)
    tree = tree.union_all(select(child.id).where(child.source_document_id == tree.c.id))
    return select(tree.c.id)


async def _layers_of(
    db: AsyncSession, *, dataset_id: int, key: OriginKey
) -> tuple[Layers, list[LayerRow]]:
    """원문 열쇠에 든 문서들만 읽어 센 세 층과 읽은 줄."""
    rows = await _layer_rows(db, Document.id.in_(_origin_ids(dataset_id, key)))
    return compute_layers(rows), rows


async def _place(
    db: AsyncSession,
    *,
    dataset_id: int,
    documents: Sequence[Document],
    known: dict[OriginKey, Layers],
) -> list[tuple[Layers, int, list[int]]]:
    """문서들을 원문마다 모은다: (세 층 · 원문 번호 · 그 원문의 문서들(차례대로)), 처음 나온 원문 차례.

    known의 원문(고른 원문)에 든 문서는 빼고, 새 원문은 GRAPH_ORIGINS_SHOWN까지만 센다(넘으면 그리지 않음).
    """
    cache = dict(known)
    found: dict[int, tuple[Layers, list[int]]] = {}
    for document in documents:
        key = await _origin_key(db, document=document)
        if key in known:
            continue
        if key not in cache:
            if len(cache) - len(known) >= GRAPH_ORIGINS_SHOWN:
                continue
            cache[key] = (await _layers_of(db, dataset_id=dataset_id, key=key))[0]
        layers = cache[key]
        number = layers.origin.get(document.id)
        if number is None:
            continue
        found.setdefault(number, (layers, []))[1].append(document.id)
    return [
        (layers, number, sorted(ids, key=lambda doc: layers.order[doc]))
        for number, (layers, ids) in found.items()
    ]


async def _origin_queries(
    db: AsyncSession, *, dataset_id: int, key: OriginKey
) -> tuple[list[AnswerQuery], int]:
    """원문의 조각을 정답으로 둔 학습에 쓰는 질의 (앞의 GRAPH_QUERIES_SHOWN, 번호 순)와 모두의 수."""
    shapes = answer_shapes(dataset_id).subquery()
    found = (
        select(Query.id, Query.text, shapes.c.shape, shapes.c.pieces, shapes.c.origins)
        .join(Judgment, Judgment.query_id == Query.id)
        .join(Document, Document.id == Judgment.document_id)
        .outerjoin(shapes, shapes.c.query_id == Query.id)
        .where(
            Judgment.document_id.in_(_origin_ids(dataset_id, key)),
            Judgment.grade >= POSITIVE_MIN_GRADE,
            DOCUMENT_ACTIVE,
            QUERY_INCLUDED,
        )
        .distinct()
    )
    total = int(await db.scalar(select(func.count()).select_from(found.subquery())) or 0)
    rows = await db.execute(found.order_by(Query.id).limit(GRAPH_QUERIES_SHOWN))
    return [
        AnswerQuery(
            id=row.id,
            text=row.text,
            shape=row.shape,
            pieces=int(row.pieces or 0),
            origins=int(row.origins or 0),
        )
        for row in rows
    ], total


async def _answer_query(db: AsyncSession, *, query: Query) -> AnswerQuery:
    shapes = answer_shapes(query.dataset_id).subquery()
    row = (
        await db.execute(
            select(shapes.c.shape, shapes.c.pieces, shapes.c.origins).where(
                shapes.c.query_id == query.id
            )
        )
    ).first()
    return AnswerQuery(
        id=query.id,
        text=query.text,
        shape=row.shape if row else None,
        pieces=int(row.pieces) if row else 0,
        origins=int(row.origins) if row else 0,
    )


async def _finish_graph(
    db: AsyncSession,
    *,
    dataset_id: int,
    drawn: list[_Drawn],
    positive_ids: set[int],
    pieces: dict[str, int],
    hidden_documents: int,
    queries: list[AnswerQuery],
    query_total: int,
    query: AnswerQuery | None,
) -> OriginGraph:
    """그릴 원문 · 조각을 받아 문서 · 같은 글 대표 · 정답 질의 수 · 원문 제목을 붙인다."""
    ids = [doc for item in drawn for doc in item.shown]
    documents = {
        document.id: document
        for document in (await db.scalars(select(Document).where(Document.id.in_(ids)))).all()
    }
    hashes = {document.text_hash for document in documents.values()}
    bodies = {
        row.text_hash: (int(row.first), int(row.count))
        for row in await db.execute(
            select(
                Document.text_hash,
                func.min(Document.id).label("first"),
                func.count().label("count"),
            )
            .where(
                Document.dataset_id == dataset_id,
                DOCUMENT_ACTIVE,
                Document.text_hash.in_(hashes),
            )
            .group_by(Document.text_hash)
        )
    }
    positives = {
        row.document_id: int(row.count)
        for row in await db.execute(
            select(Judgment.document_id, func.count(distinct(Judgment.query_id)).label("count"))
            .join(Query, Query.id == Judgment.query_id)
            .where(
                Judgment.document_id.in_(ids),
                Judgment.grade >= POSITIVE_MIN_GRADE,
                QUERY_INCLUDED,
            )
            .group_by(Judgment.document_id)
        )
    }
    heads = {
        document.id: document
        for document in (
            await db.scalars(
                select(Document).where(Document.id.in_([item.number for item in drawn]))
            )
        ).all()
    }
    origins: list[GraphOrigin] = []
    chunks: list[GraphChunk] = []
    seen_bodies: dict[int, GraphBody] = {}
    for item in drawn:
        head = heads.get(item.number)
        origins.append(
            GraphOrigin(
                id=item.number,
                title=head.title if head else "",
                snippet=_snippet(head.text if head else ""),
                origin_by=item.layers.origin_by[item.number],
                group_key=head.group_key if head else None,
                parts=item.layers.parts[item.number],
                attributes=dict(head.attributes) if head else {},
                selected=item.selected,
                hidden=item.layers.parts[item.number] - len(item.shown),
            )
        )
        for doc in item.shown:
            document = documents.get(doc)
            if document is None:
                continue
            body, count = bodies.get(document.text_hash, (document.id, 1))
            piece = pieces.get(document.text_hash)
            if doc in positive_ids:
                mark: str | None = "positive"
            elif piece is not None:
                mark = "same"
            else:
                mark = None
            chunks.append(
                GraphChunk(
                    document=document,
                    origin=item.number,
                    order=item.layers.order[doc],
                    body=body,
                    mark=mark,
                    piece=piece,
                    positives=positives.get(doc, 0),
                )
            )
            seen_bodies.setdefault(body, GraphBody(id=body, documents=count, piece=piece))
    return OriginGraph(
        origins=origins,
        chunks=chunks,
        bodies=list(seen_bodies.values()),
        hidden_documents=max(hidden_documents, 0),
        queries=queries,
        query_total=query_total,
        query=query,
    )


async def _layer_rows(db: AsyncSession, *conditions: object) -> list[LayerRow]:
    return [
        LayerRow(
            id=row.id,
            source_document_id=row.source_document_id,
            chunk_index=row.chunk_index,
            group_key=row.group_key,
            text_hash=row.text_hash,
            active=bool(row.active),
        )
        for row in await db.execute(
            select(
                Document.id,
                Document.source_document_id,
                Document.chunk_index,
                Document.group_key,
                Document.text_hash,
                DOCUMENT_ACTIVE.label("active"),
            ).where(*conditions)  # type: ignore[arg-type]
        )
    ]


async def _root_of(db: AsyncSession, *, document: Document) -> int:
    """나누기 전 원문 번호 (source_document_id를 끝까지 따라간다)."""
    current, parent = document.id, document.source_document_id
    seen = {current}
    while parent is not None and parent not in seen:
        found = (
            await db.execute(select(Document.source_document_id).where(Document.id == parent))
        ).first()
        if found is None:
            break
        seen.add(parent)
        current, parent = parent, found[0]
    return current


async def _documents_in_order(db: AsyncSession, ids: Iterable[int]) -> list[Document]:
    wanted = list(ids)
    found = {
        document.id: document
        for document in (await db.scalars(select(Document).where(Document.id.in_(wanted)))).all()
    }
    return [found[doc] for doc in wanted if doc in found]
