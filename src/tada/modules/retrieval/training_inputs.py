"""검색 학습과 모델 평가에 공통으로 쓰는 입력, 분할, 데이터 지문."""

from dataclasses import dataclass

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from tada.modules.retrieval import fact_queries, splitting
from tada.modules.retrieval import service as retrieval_service
from tada.modules.retrieval.models import POSITIVE_MIN_GRADE, Document, Judgment, Query, QuerySource
from tada.system import splits
from tada.system import training as training_service
from tada.system.db import any_id
from tada.system.models import TrainingRole

# 검증 질의: 학습 질의를 묶음 열쇠의 해시로 이만큼으로 나눠 한 몫(약 10%). 학습 질의가 적으면 떼지 않는다.
DEV_FOLDS = 10
MIN_DEV_TRAIN = 50


@dataclass(frozen=True)
class QueryRow:
    """학습 · 검증 · 평가에 쓰는 질의 하나."""

    query_id: int
    text: str
    # 정답 문서 번호 → 등급(1~3)
    grades: dict[int, int]
    # 오답으로 쓸 문서 번호(정답의 중복 묶음은 뺌)
    negatives: tuple[int, ...]
    # 무작위 오답으로도 쓰지 않을 문서 번호(정답과 그 중복 묶음)
    skip: tuple[int, ...]
    # AI가 만든 질의인지
    synthetic: bool
    # 정답 문서 번호 → 정답 묶음(중복 묶음의 대표 번호). 한 묶음은 정답 하나로 센다(score_query)
    units: dict[int, int]


@dataclass(frozen=True)
class TrainingData:
    """한 번의 학습에 넘길 데이터."""

    # 문서 (번호, 학습 글), 번호 순
    documents: list[tuple[int, str]]
    index_of: dict[int, int]
    leak_groups: int
    train: list[QueryRow]
    dev: list[QueryRow]
    eval: list[QueryRow]
    # 평가 묶음에 들어 학습에서 뺀 AI가 만든 질의 수
    dropped: int
    # 학습 · 평가 데이터 지문(질의 · 판정 · 분할 · 문서 글)
    data_key: str
    corpus_key: str
    fact_queries: int = 0


async def split_counts(
    db: AsyncSession, *, dataset_ids: set[int]
) -> dict[int, dict[int | None, int]]:
    """분할마다 정답이 있는 학습에 쓰는 질의 수 (정답은 휴지통 밖 · 나누기로 대신하지 않은 문서)."""
    counts: dict[int, dict[int | None, int]] = {dataset_id: {} for dataset_id in dataset_ids}
    if not dataset_ids:
        return counts
    has_positive = (
        select(Judgment.document_id)
        .join(Document, Document.id == Judgment.document_id)
        .where(
            Judgment.query_id == Query.id,
            Judgment.grade >= POSITIVE_MIN_GRADE,
            retrieval_service.DOCUMENT_ACTIVE,
        )
        .exists()
    )
    rows = await db.execute(
        select(Query.dataset_id, Query.split_id, func.count())
        .where(
            Query.dataset_id == any_id(dataset_ids), retrieval_service.QUERY_INCLUDED, has_positive
        )
        .group_by(Query.dataset_id, Query.split_id)
    )
    for dataset_id, split_id, count in rows:
        counts[dataset_id][split_id] = int(count)
    return counts


async def training_roles(
    db: AsyncSession, *, dataset_id: int, chosen: list[str] | None = None
) -> splits.TrainingRoles:
    """이번 학습에서 분할마다 쓰는 자리(학습 · 검증 · 평가 · 안 씀). chosen('분할 번호:자리')이 없으면 분할 이름으로 짐작한다.

    모르는 분할이면 NotFoundError, 한 분할을 두 번 적으면 InvalidInputError.
    """
    return await splits.training_roles(
        db, dataset_id=dataset_id, chosen=chosen, dev_as=TrainingRole.DEV
    )


async def training_data(
    db: AsyncSession, *, dataset_id: int, roles: splits.TrainingRoles | None = None
) -> TrainingData:
    """학습에 쓰는 질의(분할마다 이번 학습의 자리대로, roles가 없으면 분할 이름으로 짐작) · 판정 · 문서를 모은다.
    정답이 없는 질의는 뺀다."""
    group_of = await retrieval_service.duplicate_groups(db, dataset_id=dataset_id)
    loaded = await splitting.query_groups(db, dataset_id=dataset_id, group_of=group_of)
    split = await splitting.training_split(db, dataset_id=dataset_id, roles=roles, loaded=loaded)
    wanted = set(split.train) | set(split.dev) | set(split.eval)
    texts: dict[int, tuple[str, bool]] = {}
    if wanted:
        for query_id, text, source in await db.execute(
            select(Query.id, Query.text, Query.source).where(
                Query.dataset_id == dataset_id, retrieval_service.QUERY_INCLUDED
            )
        ):
            if query_id in wanted:
                texts[query_id] = (text, source == QuerySource.SYNTHETIC.value)
    documents: list[tuple[int, str]] = []
    index_of: dict[int, int] = {}
    for document_id, text in await db.execute(
        select(Document.id, retrieval_service.DOCUMENT_INPUT)
        .where(Document.dataset_id == dataset_id, retrieval_service.DOCUMENT_ACTIVE)
        .order_by(Document.id)
    ):
        index_of[document_id] = len(documents)
        documents.append((document_id, text))
    members: dict[int, set[int]] = {}
    for document_id, root in group_of.items():
        members.setdefault(root, set()).add(document_id)
    grades: dict[int, dict[int, int]] = {}
    negatives: dict[int, list[int]] = {}
    conflicts = set()
    for query_id, document_id, grade, conflict in await db.execute(
        select(Judgment.query_id, Judgment.document_id, Judgment.grade, Judgment.conflict)
        .where(Judgment.dataset_id == dataset_id)
        .order_by(Judgment.query_id, Judgment.document_id)
    ):
        if query_id not in texts or document_id not in index_of:
            continue
        if conflict:
            conflicts.add(query_id)
        if grade >= POSITIVE_MIN_GRADE:
            grades.setdefault(query_id, {})[document_id] = int(grade)
        else:
            negatives.setdefault(query_id, []).append(document_id)

    omitted, avoid, generated = await fact_queries.training_guard(
        db, dataset_id, split, grades, conflicts, loaded
    )
    for qid in omitted:
        grades.pop(qid, None)

    def row_of(query_id: int, *, with_group: bool) -> QueryRow:
        positives = grades.get(query_id, {})
        skip: set[int] = set(positives) | avoid.get(query_id, set())
        for document_id in list(skip):
            skip |= members.get(group_of.get(document_id, document_id), set())
        # 검증 · 평가는 정답의 중복 묶음(같은 글 · 근접 중복)도 정답으로 센다(내보내는 BEIR 평가 파일의 기본과 같음):
        # 판정하지 않은 같은 글이 정답보다 위에 오면 놓침으로 세지 않게. 학습은 판정한 정답만 쓴다(묶음은 오답에서 뺄 뿐).
        expanded = dict(positives)
        if with_group:
            for document_id, grade in positives.items():
                for member in members.get(group_of.get(document_id, document_id), set()):
                    expanded[member] = max(expanded.get(member, 0), grade)
        text, synthetic = texts[query_id]
        return QueryRow(
            query_id=query_id,
            text=text,
            grades=expanded,
            negatives=tuple(d for d in negatives.get(query_id, []) if d not in skip),
            skip=tuple(sorted(skip)),
            synthetic=synthetic,
            units={document_id: group_of.get(document_id, document_id) for document_id in expanded},
        )

    train_rows = [row_of(qid, with_group=False) for qid in split.train if grades.get(qid)]
    eval_rows = [row_of(qid, with_group=True) for qid in split.eval if grades.get(qid)]
    # 검증용 분할이 있으면 그 질의로 에폭을 고르고, 없으면 학습 질의에서 묶음째 떼어 쓴다.
    dev_rows = [row_of(qid, with_group=True) for qid in split.dev if grades.get(qid)]
    if not dev_rows and len(train_rows) >= MIN_DEV_TRAIN:
        keys = {}
        for group in loaded.groups:
            key = loaded.key(group)
            keys.update(dict.fromkeys((member.id for member in group), key))
        dev_ids = {
            row.query_id
            for row in train_rows
            if splits.fold_of(keys.get(row.query_id, str(row.query_id)), DEV_FOLDS) == 0
        }
        dev_rows = [
            row_of(row.query_id, with_group=True) for row in train_rows if row.query_id in dev_ids
        ]
        train_rows = [row for row in train_rows if row.query_id not in dev_ids]

    # 준비 카드에서는 정답이 없거나 제외된 질문은 빼고 자동 검증까지 배정한 실제 용도로 센다.
    leaks = splitting.overlapping_groups(
        loaded,
        {
            row.query_id: role
            for role, batch in (
                (TrainingRole.TRAIN, train_rows),
                (TrainingRole.DEV, dev_rows),
                (TrainingRole.EVAL, eval_rows),
            )
            for row in batch
        },
    )
    corpus_key = training_service.fingerprint(documents)

    def parts():
        yield ("documents", corpus_key)
        for role, rows in (("train", train_rows), ("dev", dev_rows), ("eval", eval_rows)):
            for row in rows:
                yield (role, row.query_id, row.text, row.grades, row.negatives, row.skip, row.units)

    return TrainingData(
        documents=documents,
        fact_queries=sum(q.query_id in generated for q in train_rows),
        corpus_key=corpus_key,
        index_of=index_of,
        leak_groups=len(leaks),
        train=train_rows,
        dev=dev_rows,
        eval=eval_rows,
        dropped=len(split.dropped) + len(omitted & wanted),
        data_key=training_service.fingerprint(parts()),
    )
