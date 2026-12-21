"""검색 데이터의 분할(질의마다): 질의 묶음 잇기 · 새 질의의 분할 정하기 · 나누기 · 옮기기 · 누수 · 학습에 쓸 쪽 고르기.

분할은 이름 있는 나눔이고 질의마다 split_id로 가리킨다(비면 분할 없음). 문서는 나누지 않는다(문서 풀은 하나).
어느 분할로 학습 · 검증 · 평가할지는 학습할 때 고른다(학습의 자리).

묶음은 함께 다녀야 하는 질의다(link_queries): 같은 글 · 가장 최근 뜻 분석의 근접 중복 질의 · 정답 문서의 원문이 같은 질의
(문서의 중복 묶음 대표 · 청크면 나누기 전 원문) · 같은 청크에서 만든 질의. 누수(한 묶음이 분할 둘 이상에 걸침)는 이 묶음으로 잰다:
평가 질의의 정답 문서(또는 같은 원문)가 학습에 들면 평가 점수가 부푼다. 내보내는 파일의 묶음 칸(group)도 같은 잇기를 쓴다.
나누기의 단위는 질의 · 묶음(같은 글 · 근접 중복) · 정답 문서(link_queries, 기본) · 원문(정답 문서의 원문까지 이음)이다.

원본 질의가 있는 데이터셋에서 AI가 만든 질의(synthetic)는 규칙의 train 분할에 넣고, 학습할 때 평가 자리에 들어 있으면 평가에 쓰지 않는다
(만든 글로 평가하지 않게). 원본 질의가 하나도 없는 데이터셋(문서만 모양)은 AI가 만든 질의도 함께 나눈다(평가할 질의가 영영 비지 않게).
LLM이 고쳐 쓴 원본 질의(helper)는 원래 분할 그대로다.
"""

from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from dent.modules.retrieval import origins
from dent.modules.retrieval import service as retrieval_service
from dent.modules.retrieval.models import (
    POSITIVE_MIN_GRADE,
    Document,
    ItemKind,
    Judgment,
    NearDuplicate,
    Query,
    QuerySource,
)
from dent.modules.retrieval.service import QUERY_ACTIVE, QUERY_INCLUDED
from dent.system import datasets as datasets_service
from dent.system import splits
from dent.system.exceptions import InvalidInputError
from dent.system.groups import Groups
from dent.system.models import SplitLogKind, TrainingRole
from dent.system.schemas import (
    SplitCreate,
    SplitPreviewRead,
    SplitRead,
    SplitRequestCreate,
    SplitsRead,
    SplitUnitRead,
    SplitUpdate,
)

# AI가 만든 질의
IS_SYNTHETIC = Query.source == QuerySource.SYNTHETIC.value

# 나누기 단위: 질의 하나씩 · 묶음(같은 글 · 근접 중복) · 정답 문서(같은 정답 · 같은 청크, 기본) · 원문(정답 문서의 원문까지)
UNIT_QUERY = "query"
UNIT_GROUP = "group"
UNIT_ANSWER = "answer"
UNIT_ORIGIN = "origin"
UNIT_NAMES = {UNIT_QUERY: "질의", UNIT_GROUP: "묶음", UNIT_ANSWER: "정답 문서", UNIT_ORIGIN: "원문"}
UNITS = [
    SplitUnitRead(key=UNIT_QUERY, name="질의", hint="하나씩"),
    SplitUnitRead(key=UNIT_GROUP, name="묶음", hint="같은 글 · 근접 중복"),
    SplitUnitRead(key=UNIT_ANSWER, name="정답 문서", hint="같은 정답 · 같은 청크"),
    SplitUnitRead(key=UNIT_ORIGIN, name="원문", hint="정답 문서의 원문까지"),
]

# 검색이 받는 나누기 방법: 비율 · 개수 (라벨이 없어 라벨별 나누기는 없다)
METHODS = [splits.METHOD_RANDOM]

# 나눠 보기 표의 줄과 출처 이름
BREAKDOWN_TITLE = "출처"
SOURCE_WORDS = {
    QuerySource.ORIGINAL.value: "원본",
    QuerySource.SYNTHETIC.value: "AI가 만듦",
    QuerySource.HUMAN.value: "사람",
    QuerySource.HELPER.value: "AI가 고침",
}


# 한 번에 바꾸는 질의 수 (IN 목록이 너무 길지 않게)
UPDATE_BATCH = 10_000


@dataclass(frozen=True)
class Member:
    """묶음 안의 질의 하나."""

    # 질의 번호 · 글 해시 · 지금 분할
    id: int
    text_hash: str
    split_id: int | None

    # AI가 만든 질의인지
    synthetic: bool


@dataclass(frozen=True)
class QueryGroups:
    """데이터셋의 질의 묶음(휴지통 밖, 정답 문서 단위)."""

    # 원본(AI가 만들지 않은) 질의가 하나라도 있는지. 있으면 AI가 만든 질의는 묶음의 쪽을 정하지 않고 평가에 쓰지 않는다.
    has_originals: bool

    # 묶음마다 질의들
    groups: list[list[Member]]

    def deciders(self, members: list[Member]) -> list[Member]:
        """쪽을 정하는 질의: 원본이 있는 데이터셋은 AI가 만든 질의를 뺀다, 없으면 모두."""
        return [member for member in members if not (self.has_originals and member.synthetic)]

    def key(self, members: list[Member]) -> str:
        """묶음 열쇠: 쪽을 정하는 질의 가운데 가장 작은 글 해시(없으면 모든 질의 가운데)."""
        deciders = self.deciders(members) or members
        return min(member.text_hash for member in deciders)


@dataclass(frozen=True)
class TrainingSplit:
    """학습에 쓰는 질의(휴지통 밖 · 학습에서 빼지 않음)를 이번 학습의 자리로 나눈 것."""

    # 학습 질의 번호 (평가 묶음에 든 AI가 만든 질의는 뺀다)
    train: list[int]

    # 검증 질의 번호 (검증 자리의 분할, 없으면 학습이 학습 질의에서 뗀다)
    dev: list[int]

    # 평가 질의 번호
    eval: list[int]

    # 평가에 쓰지 않은 AI가 만든 질의 번호 (평가 자리에 든 것 · 평가 묶음에 든 학습 질의)
    dropped: list[int]


# ---------- 묶음 ----------


async def link_queries(
    db: AsyncSession,
    *,
    dataset_id: int,
    positives: Mapping[int, Iterable[int]],
    text_hashes: Mapping[int, str] | None = None,
    group_of: Mapping[int, int] | None = None,
) -> Groups[int]:
    """질의들을 묶음으로 잇는다. positives는 질의 → 정답 문서들(같은 청크에서 만든 질의는 그 청크도 함께 준다).

    정답 문서의 중복 묶음 대표나 나누기 전 원문이 같으면, 가장 최근 뜻 분석의 근접 중복 질의면, text_hashes를 주면 글이 같으면
    한 묶음이다(이어진 것도). group_of(문서 → 중복 묶음 대표)를 주지 않으면 여기서 센다. 대표는 묶음의 가장 작은 질의 번호다.
    """
    documents = {query_id: list(docs) for query_id, docs in positives.items()}
    grouped = Groups[int](documents)
    if group_of is None:
        group_of = await retrieval_service.duplicate_groups(db, dataset_id=dataset_id)
    origin_of = dict(
        (
            await db.execute(
                select(Document.id, Document.source_document_id).where(
                    Document.dataset_id == dataset_id, Document.source_document_id.is_not(None)
                )
            )
        )
        .tuples()
        .all()
    )
    # 원문(문서 번호)마다 처음 본 질의: 뒤에 같은 원문을 가진 질의를 그 질의에 잇는다.
    first_of: dict[int, int] = {}
    _link_text(grouped, documents, text_hashes)
    for query_id in sorted(documents):
        for doc in documents[query_id]:
            # 조각을 다시 나눠도 최상위 원문을 공유하는 서로 다른 가지가 분할을 넘지 않게 한다.
            found = {doc}
            while doc in origin_of and origin_of[doc] not in found:
                doc = origin_of[doc]
                found.add(doc)
            found.update(group_of.get(d, d) for d in tuple(found))
            for origin in found:
                grouped.union(first_of.setdefault(origin, query_id), query_id)
    await _link_near(db, dataset_id=dataset_id, grouped=grouped)
    return grouped


def _link_text(
    grouped: Groups[int], documents: Mapping[int, object], text_hashes: Mapping[int, str] | None
) -> None:
    """글이 같은 질의를 잇는다."""
    if text_hashes is None:
        return
    same_text: dict[str, int] = {}
    for query_id in sorted(documents):
        grouped.union(same_text.setdefault(text_hashes[query_id], query_id), query_id)


async def _link_near(db: AsyncSession, *, dataset_id: int, grouped: Groups[int]) -> None:
    """가장 최근 뜻 분석의 근접 중복 질의를 잇는다."""
    analysis = await retrieval_service.latest_done_analysis(db, dataset_id=dataset_id)
    if analysis is None:
        return
    for item_a, item_b in await db.execute(
        select(NearDuplicate.item_a, NearDuplicate.item_b).where(
            NearDuplicate.analysis_id == analysis.id,
            NearDuplicate.kind == ItemKind.QUERY.value,
        )
    ):
        if item_a in grouped and item_b in grouped:
            grouped.union(item_a, item_b)


async def _members(db: AsyncSession, *, dataset_id: int) -> dict[int, Member]:
    """휴지통 밖 질의들."""
    members: dict[int, Member] = {}
    for query_id, text_hash, split_id, synthetic in await db.execute(
        select(Query.id, Query.text_hash, Query.split_id, IS_SYNTHETIC).where(
            Query.dataset_id == dataset_id, QUERY_ACTIVE
        )
    ):
        members[query_id] = Member(
            id=query_id, text_hash=text_hash, split_id=split_id, synthetic=bool(synthetic)
        )
    return members


async def _positives(
    db: AsyncSession, *, dataset_id: int, members: Mapping[int, Member]
) -> dict[int, list[int]]:
    """질의 → 정답 문서들 (만든 질의는 그 청크도 함께)."""
    positives: dict[int, list[int]] = {query_id: [] for query_id in members}
    for query_id, document_id in await db.execute(
        select(Judgment.query_id, Judgment.document_id)
        .join(Query, Query.id == Judgment.query_id)
        .where(
            Judgment.dataset_id == dataset_id,
            Judgment.grade >= POSITIVE_MIN_GRADE,
            QUERY_ACTIVE,
        )
    ):
        positives[query_id].append(document_id)
    for query_id, document_id in await db.execute(
        select(Query.id, Query.source_document_id).where(
            Query.dataset_id == dataset_id, QUERY_ACTIVE, Query.source_document_id.is_not(None)
        )
    ):
        positives[query_id].append(document_id)
    return positives


async def query_groups(
    db: AsyncSession, *, dataset_id: int, group_of: Mapping[int, int] | None = None
) -> QueryGroups:
    """휴지통 밖 질의의 묶음 (정답 문서 단위, 누수를 재는 묶음)."""
    members = await _members(db, dataset_id=dataset_id)
    positives = await _positives(db, dataset_id=dataset_id, members=members)
    grouped = await link_queries(
        db,
        dataset_id=dataset_id,
        positives=positives,
        group_of=group_of,
        text_hashes={query_id: member.text_hash for query_id, member in members.items()},
    )
    by_root: dict[int, list[Member]] = defaultdict(list)
    for query_id, root in grouped.representatives().items():
        by_root[root].append(members[query_id])
    has_originals = any(not member.synthetic for member in members.values())
    return QueryGroups(has_originals=has_originals, groups=list(by_root.values()))


async def load_items(db: AsyncSession, *, dataset_id: int) -> tuple[list[splits.SplitItem], bool]:
    """휴지통 밖 질의를 분할 계산의 항목으로 (단위 넷 · 출처). (항목들, 원본 질의가 있는지)."""
    members = await _members(db, dataset_id=dataset_id)
    positives = await _positives(db, dataset_id=dataset_id, members=members)
    text_hashes = {query_id: member.text_hash for query_id, member in members.items()}
    group_of = await retrieval_service.duplicate_groups(db, dataset_id=dataset_id)
    answer = await link_queries(
        db,
        dataset_id=dataset_id,
        positives=positives,
        text_hashes=text_hashes,
        group_of=group_of,
    )
    same = Groups[int](members)
    _link_text(same, members, text_hashes)
    await _link_near(db, dataset_id=dataset_id, grouped=same)
    layers = await origins.load_layers(db, dataset_id=dataset_id)
    by_origin = Groups[int](members)
    for query_id, root in answer.representatives().items():
        by_origin.union(root, query_id)
    first_of: dict[int, int] = {}
    for query_id in sorted(positives):
        for doc in positives[query_id]:
            origin = layers.origin.get(doc)
            if origin is not None:
                by_origin.union(first_of.setdefault(origin, query_id), query_id)
    answer_root = answer.representatives()
    same_root = same.representatives()
    origin_root = by_origin.representatives()
    sources: dict[int, str] = dict(
        (
            await db.execute(
                select(Query.id, Query.source).where(Query.dataset_id == dataset_id, QUERY_ACTIVE)
            )
        )
        .tuples()
        .all()
    )
    items = [
        splits.SplitItem(
            id=query_id,
            split_id=member.split_id,
            synthetic=member.synthetic,
            units={
                UNIT_QUERY: str(query_id),
                UNIT_GROUP: str(same_root[query_id]),
                UNIT_ANSWER: str(answer_root[query_id]),
                UNIT_ORIGIN: str(origin_root[query_id]),
            },
            leak_key=str(answer_root[query_id]),
            label=SOURCE_WORDS.get(sources.get(query_id, ""), sources.get(query_id)),
        )
        for query_id, member in sorted(members.items())
    ]
    has_originals = any(not member.synthetic for member in members.values())
    return items, has_originals


async def eval_share(db: AsyncSession, *, dataset_id: int) -> int:
    """데이터셋의 규칙 test 비율(%) (규칙으로 새 질의의 분할을 정할 때). 아직 설정이 없으면 기본값."""
    settings = await retrieval_service.find_settings(db, dataset_id=dataset_id)
    return int(settings.eval_share) if settings is not None else splits.DEFAULT_EVAL_SHARE


# ---------- 읽기 ----------


async def summary(db: AsyncSession, *, dataset_id: int) -> SplitsRead:
    """분할 탭: 분할 카드 · 출처 × 분할 · 누수 · 기록 · 나누기에서 고를 것. 데이터셋이 없으면 NotFoundError."""
    await retrieval_service.get_dataset(db, dataset_id=dataset_id)
    items, _ = await load_items(db, dataset_id=dataset_id)
    return await splits.splits_read(
        db,
        dataset_id=dataset_id,
        items=items,
        title=BREAKDOWN_TITLE,
        units=UNITS,
        default_unit=UNIT_ANSWER,
        methods=METHODS,
        eval_share=await eval_share(db, dataset_id=dataset_id),
    )


def overlapping_groups(
    loaded: QueryGroups, side_of: Mapping[int, int | TrainingRole | None]
) -> list[list[int]]:
    """원본 분할 또는 실제 사용한 질의의 용도 사이에 겹치는 묶음."""
    return [
        [m.id for m in members]
        for members in loaded.groups
        if len({side_of.get(m.id) for m in members} - {None, TrainingRole.NONE}) > 1
    ]


async def leaks(
    db: AsyncSession,
    *,
    dataset_id: int,
    roles: Mapping[int | None, TrainingRole] | None = None,
    loaded: QueryGroups | None = None,
) -> list[list[int]]:
    """분할 탭과 같이 원본에서는 합성 질의도 포함하고 학습 시 제외한 질의는 세지 않는다."""
    if loaded is None:
        loaded = await query_groups(db, dataset_id=dataset_id)
    if roles is None:
        return overlapping_groups(
            loaded, {m.id: m.split_id for group in loaded.groups for m in group}
        )
    split = await training_split(db, dataset_id=dataset_id, roles=roles, loaded=loaded)
    return overlapping_groups(
        loaded,
        {
            **dict.fromkeys(split.train, TrainingRole.TRAIN),
            **dict.fromkeys(split.dev, TrainingRole.DEV),
            **dict.fromkeys(split.eval, TrainingRole.EVAL),
        },
    )


async def training_split(
    db: AsyncSession,
    *,
    dataset_id: int,
    roles: Mapping[int | None, TrainingRole] | None = None,
    loaded: QueryGroups | None = None,
) -> TrainingSplit:
    """학습에 쓰는 질의(휴지통 밖 · 학습에서 빼지 않음)를 이번 학습의 자리로(roles, 없으면 분할 이름으로 짐작).

    원본 질의가 있으면 AI가 만든 질의로 평가하지 않는다: 평가 자리에 든 AI가 만든 질의와 평가 묶음의 AI가 만든 학습 질의는 뺀다.
    """
    if loaded is None:
        loaded = await query_groups(db, dataset_id=dataset_id)
    role_of = (
        roles
        if roles is not None
        else await splits.training_roles(
            db, dataset_id=dataset_id, chosen=None, dev_as=TrainingRole.DEV
        )
    )
    included = set(
        await db.scalars(select(Query.id).where(Query.dataset_id == dataset_id, QUERY_INCLUDED))
    )

    def role(member: Member) -> TrainingRole:
        return role_of.get(member.split_id, TrainingRole.NONE)

    train: list[int] = []
    dev: list[int] = []
    evaluation: list[int] = []
    dropped: list[int] = []
    for members in loaded.groups:
        original_roles = {
            role(m)
            for m in members
            if m.id in included and not m.synthetic and role(m) != TrainingRole.NONE
        }
        # 원본이 없는 묶음에서도 합성 검증 질문과 같은 정답을 학습에 쓰지 않는다.
        if not original_roles and any(
            m.id in included and role(m) == TrainingRole.DEV for m in members
        ):
            original_roles.add(TrainingRole.DEV)
        for member in members:
            if member.id not in included:
                continue
            used = role(member)
            if used == TrainingRole.NONE:
                continue
            if (
                member.synthetic
                and loaded.has_originals
                and (used == TrainingRole.EVAL or original_roles - {used})
            ):
                dropped.append(member.id)
            elif used == TrainingRole.EVAL:
                evaluation.append(member.id)
            elif used == TrainingRole.DEV:
                dev.append(member.id)
            elif used == TrainingRole.TRAIN:
                train.append(member.id)
    return TrainingSplit(
        train=sorted(train), dev=sorted(dev), eval=sorted(evaluation), dropped=sorted(dropped)
    )


async def synthetic_count(db: AsyncSession, *, dataset_id: int) -> int:
    """휴지통 밖 AI가 만든 질의 수."""
    return int(
        await db.scalar(
            select(func.count()).where(Query.dataset_id == dataset_id, QUERY_ACTIVE, IS_SYNTHETIC)
        )
        or 0
    )


# ---------- 새 질의 ----------


async def place_new(
    db: AsyncSession,
    *,
    dataset_id: int,
    query_ids: Collection[int],
    follow_ids: Collection[int] = (),
) -> int:
    """새 질의의 분할을 정한다. 바꾼 수. 커밋은 부른 쪽이 한다.

    query_ids(원본 분할이 없는 질의): 같은 묶음에 먼저 든 질의의 많은 분할, 없으면 규칙(묶음 열쇠의 해시 비율)의 train · test.
    follow_ids(원본 분할이 있는 질의): 같은 묶음에 먼저 든 질의가 있으면 그 분할을 따른다(누수 막음), 없으면 그대로.
    원본 질의가 있는 데이터셋이면 새로 넣는 AI가 만든 질의는 규칙의 train 분할에 둔다.
    가져오기 · 질의 만들기가 질의를 넣은 뒤 부른다. 규칙의 분할이 없으면 만든다.
    """
    new = set(query_ids)
    follow = set(follow_ids)
    fresh_ids = new | follow
    loaded = await query_groups(db, dataset_id=dataset_id)
    share = await eval_share(db, dataset_id=dataset_id)
    by_name: dict[str, int] = {}

    async def rule_split(name: str) -> int:
        if name not in by_name:
            split = await splits.ensure_split(db, dataset_id=dataset_id, name=name, note="규칙")
            by_name[name] = split.id
        return by_name[name]

    changes: dict[int, int] = {}
    for members in loaded.groups:
        deciders = [member for member in loaded.deciders(members) if member.split_id is not None]
        # 원본 분할이 없는 질의는 이 가져오기에서 원본 분할로 든 질의도 따르고, 원본 분할로 든 질의는 전에 있던 질의만 따른다.
        placed = _majority(member for member in deciders if member.id not in new)
        before = _majority(member for member in deciders if member.id not in fresh_ids)
        for member in members:
            if loaded.has_originals and member.synthetic and member.id in fresh_ids:
                wanted: int | None = await rule_split(splits.RULE_TRAIN_NAME)
            elif member.id in new:
                wanted = placed or await rule_split(splits.rule_name(loaded.key(members), share))
            elif member.id in follow and before is not None:
                wanted = before
            else:
                continue
            if wanted is not None and member.split_id != wanted:
                changes[member.id] = wanted
    by_target: dict[int, list[int]] = defaultdict(list)
    for query_id, target in changes.items():
        by_target[target].append(query_id)
    for target, ids in by_target.items():
        await _updater(db)(ids, target)
    return len(changes)


def _majority(members: Iterable[Member]) -> int | None:
    """질의들의 가장 많은 분할 (같으면 작은 번호). 없으면 None."""
    counts = Counter(member.split_id for member in members if member.split_id is not None)
    if not counts:
        return None
    return min(counts.items(), key=lambda item: (-item[1], item[0]))[0]


async def train_split_id(db: AsyncSession, *, dataset_id: int) -> int:
    """AI가 만든 질의를 둘 분할 번호: 규칙의 train 분할(없으면 만든다). 커밋은 부른 쪽이 한다."""
    split = await splits.ensure_split(
        db, dataset_id=dataset_id, name=splits.RULE_TRAIN_NAME, note="규칙"
    )
    return split.id


# ---------- 나누기 · 옮기기 ----------


async def preview(
    db: AsyncSession, *, dataset_id: int, request: SplitRequestCreate
) -> SplitPreviewRead:
    """나누기 미리 보기(바꾸지 않음). 데이터셋이 없으면 NotFoundError, 입력이 틀리면 InvalidInputError · ConflictError."""
    await retrieval_service.get_dataset(db, dataset_id=dataset_id)
    items, has_originals = await load_items(db, dataset_id=dataset_id)
    plan = splits.make_plan(
        await splits.list_splits(db, dataset_id=dataset_id),
        items,
        request,
        methods=METHODS,
        synthetic_free=not has_originals,
        unit_names=UNIT_NAMES,
    )
    return splits.preview_read(plan, items, title=BREAKDOWN_TITLE)


async def apply(db: AsyncSession, *, dataset_id: int, request: SplitRequestCreate) -> int:
    """나누기를 적용한다(새 분할 만들기 · 옮기기 · 기록). 옮긴 질의 수. 커밋한다. 오류는 preview와 같다."""
    await retrieval_service.get_dataset(db, dataset_id=dataset_id)
    items, has_originals = await load_items(db, dataset_id=dataset_id)
    plan = splits.make_plan(
        await splits.list_splits(db, dataset_id=dataset_id),
        items,
        request,
        methods=METHODS,
        synthetic_free=not has_originals,
        unit_names=UNIT_NAMES,
    )
    return await splits.apply_plan(db, dataset_id=dataset_id, plan=plan, update=_updater(db))


async def _repair_plan(
    db: AsyncSession, *, dataset_id: int, protect_eval: bool
) -> tuple[list[splits.SplitItem], splits.Plan]:
    """같은 정답을 가진 질문의 이동을 계산한다. 미리보기와 적용이 공유한다."""
    await retrieval_service.get_dataset(db, dataset_id=dataset_id)
    items, has_originals = await load_items(db, dataset_id=dataset_id)
    share = await eval_share(db, dataset_id=dataset_id)
    id_of = {split.name: split.id for split in await splits.list_splits(db, dataset_id=dataset_id)}
    roles = splits.guess_roles(id_of)
    loaded = await query_groups(db, dataset_id=dataset_id)
    key_of = {
        str(min(member.id for member in members)): loaded.key(members) for members in loaded.groups
    }
    changes = splits.fix_changes(
        items,
        synthetic_free=not has_originals,
        protected=frozenset(
            sid for name, sid in id_of.items() if protect_eval and roles[name] == TrainingRole.EVAL
        ),
        rule=lambda leak_key: id_of.get(splits.rule_name(key_of.get(leak_key, leak_key), share)),
    )
    columns = [
        splits.PlanColumn(splits.column_key(sid), name, sid, False) for name, sid in id_of.items()
    ]
    if any(item.split_id is None for item in items):
        columns.append(splits.PlanColumn(splits.column_key(None), "분할 없음", None, False))
    before = {item.id: splits.column_key(item.split_id) for item in items}
    after = {**before, **{qid: splits.column_key(dst) for qid, (_, dst) in changes.items()}}
    leaks = splits.leaked(items, splits.split_sides(before))
    return items, splits.Plan(
        columns=columns,
        before=before,
        after=after,
        units=len(leaks),
        leaks_before=len(leaks),
        leaks_after=len(splits.leaked(items, splits.split_sides(after))),
        detail="기존 평가 우선" if protect_eval else "다수 분할 우선",
    )


async def preview_fix(db: AsyncSession, *, dataset_id: int, protect_eval: bool) -> SplitPreviewRead:
    items, plan = await _repair_plan(db, dataset_id=dataset_id, protect_eval=protect_eval)
    return splits.preview_read(plan, items, title=BREAKDOWN_TITLE)


async def fix_leaks(db: AsyncSession, *, dataset_id: int, protect_eval: bool = False) -> int:
    items, plan = await _repair_plan(db, dataset_id=dataset_id, protect_eval=protect_eval)
    destinations = {column.key: column.split_id for column in plan.columns}
    changes = {
        item.id: (item.split_id, destinations[plan.after[item.id]])
        for item in items
        if plan.before[item.id] != plan.after[item.id]
    }
    return await splits.record_moves(
        db,
        dataset_id=dataset_id,
        kind=SplitLogKind.FIX,
        changes=changes,
        summary={"title": "누수 맞추기", "detail": f"{plan.detail} · 질의 {len(changes):,}"},
        update=_updater(db),
    )


async def move(db: AsyncSession, *, dataset_id: int, query_ids: list[int], split_id: int) -> int:
    """질의들을 그 묶음째 한 분할로 옮긴다(묶음이 여러 분할에 걸치지 않게). 옮긴 질의 수. 커밋한다.

    분할이 없으면 NotFoundError.
    """
    target = await splits.get_split(db, dataset_id=dataset_id, split_id=split_id)
    items, _ = await load_items(db, dataset_id=dataset_id)
    picked = set(query_ids)
    keys = {item.leak_key for item in items if item.id in picked}
    changes = {
        item.id: (item.split_id, split_id)
        for item in items
        if item.leak_key in keys and item.split_id != split_id
    }
    return await splits.record_moves(
        db,
        dataset_id=dataset_id,
        kind=SplitLogKind.MOVE,
        changes=changes,
        summary={"title": "옮기기", "detail": f"{target.name} · 질의 {len(changes):,}"},
        update=_updater(db),
    )


async def undo(db: AsyncSession, *, dataset_id: int, log_id: int) -> int:
    """가장 최근의 옮긴 일을 되돌린다. 되돌린 질의 수. 커밋한다. 없으면 NotFoundError, 최근 일이 아니면 ConflictError."""
    await retrieval_service.get_dataset(db, dataset_id=dataset_id)

    async def restore(ids: list[int], before: int | None, after: int | None) -> int:
        total = 0
        for chunk in _chunks(ids):
            current = Query.split_id.is_(None) if after is None else Query.split_id == after
            result = await db.execute(
                update(Query)
                .where(Query.id.in_(chunk), current)
                .values(split_id=before, updated_at=func.now())
                .execution_options(synchronize_session=False)
            )
            total += result.rowcount or 0
        return total

    async def used() -> set[int]:
        return set(
            await db.scalars(
                select(Query.split_id)
                .where(Query.dataset_id == dataset_id, Query.split_id.is_not(None))
                .distinct()
            )
        )

    return await splits.undo_log(
        db, dataset_id=dataset_id, log_id=log_id, restore=restore, used=used
    )


# ---------- 분할 줄 ----------


async def create_split(db: AsyncSession, *, dataset_id: int, data: SplitCreate) -> SplitRead:
    """빈 분할을 만든다. 데이터셋이 없으면 NotFoundError, 이름이 겹치면 ConflictError. 커밋한다."""
    await retrieval_service.get_dataset(db, dataset_id=dataset_id)
    split = await splits.add_split(db, dataset_id=dataset_id, name=data.name, note="새 분할")
    await db.commit()
    return SplitRead(
        id=split.id,
        name=split.name,
        position=split.position,
        note=split.note,
        count=0,
        share=0.0,
    )


async def update_split(
    db: AsyncSession, *, dataset_id: int, split_id: int, data: SplitUpdate
) -> None:
    """분할 이름을 바꾼다. 없으면 NotFoundError, 이름이 겹치면 ConflictError. 커밋한다."""
    await retrieval_service.get_dataset(db, dataset_id=dataset_id)
    await splits.rename_split(db, dataset_id=dataset_id, split_id=split_id, name=data.name)


async def delete_split(
    db: AsyncSession, *, dataset_id: int, split_id: int, merge_into: int | None
) -> int:
    """분할을 지운다: merge_into를 주면 그 분할에 합치고, 아니면 그 질의를 분할 없음으로. 옮긴 질의 수. 커밋한다.

    분할이 없으면 NotFoundError, 같은 분할에 합치면 InvalidInputError.
    """
    await retrieval_service.get_dataset(db, dataset_id=dataset_id)
    split = await splits.get_split(db, dataset_id=dataset_id, split_id=split_id)
    count = int(await db.scalar(select(func.count()).where(Query.split_id == split_id)) or 0)
    if merge_into is not None:
        if merge_into == split_id:
            raise InvalidInputError(splits.MERGE_SELF_MESSAGE)
        target = await splits.get_split(db, dataset_id=dataset_id, split_id=merge_into)
        await db.execute(
            update(Query)
            .where(Query.split_id == split_id)
            .values(split_id=merge_into, updated_at=func.now())
            .execution_options(synchronize_session=False)
        )
        kind, detail = SplitLogKind.MERGE, f"{split.name} → {target.name} · 질의 {count:,}"
    else:
        kind, detail = SplitLogKind.DELETE, f"{split.name} · 질의 {count:,} → 분할 없음"
    await splits.remove_split(db, dataset_id=dataset_id, split_id=split_id)
    await splits.add_log(
        db,
        dataset_id=dataset_id,
        kind=kind,
        summary={"title": "합치기" if merge_into else "지우기", "detail": detail, "moved": count},
    )
    await datasets_service.touch_dataset(db, dataset_id=dataset_id)
    await db.commit()
    return count


async def log_import(db: AsyncSession, *, dataset_id: int, import_id: int, title: str) -> None:
    """가져오기가 넣은 질의의 분할마다 수를 기록에 남긴다(되돌리지 않음). 커밋은 부른 쪽이 한다."""
    rows = await db.execute(
        select(Query.split_id, func.count())
        .where(Query.dataset_id == dataset_id, Query.import_id == import_id)
        .group_by(Query.split_id)
    )
    names = {split.id: split.name for split in await splits.list_splits(db, dataset_id=dataset_id)}
    counts = [
        {
            "name": names.get(split_id, "분할 없음") if split_id else "분할 없음",
            "before": 0,
            "after": count,
        }
        for split_id, count in rows
    ]
    if counts:
        detail = " · ".join(f"{row['name']} {row['after']:,}" for row in counts)
        await splits.add_log(
            db,
            dataset_id=dataset_id,
            kind=SplitLogKind.IMPORT,
            summary={"title": title, "detail": detail, "counts": counts, "moved": 0},
        )


# ---------- 안에서만 쓰는 함수 ----------


def _updater(db: AsyncSession) -> splits.Update:
    """질의들의 분할을 바꾸는 함수."""

    async def apply_update(query_ids: list[int], split_id: int | None) -> None:
        for chunk in _chunks(query_ids):
            await db.execute(
                update(Query)
                .where(Query.id.in_(chunk))
                .values(split_id=split_id, updated_at=func.now())
                .execution_options(synchronize_session=False)
            )

    return apply_update


def _chunks(ids: list[int]) -> list[list[int]]:
    """번호들을 UPDATE_BATCH씩 나눈다."""
    return [ids[start : start + UPDATE_BATCH] for start in range(0, len(ids), UPDATE_BATCH)]
