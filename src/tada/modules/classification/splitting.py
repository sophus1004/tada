"""분류 데이터의 분할: 문장을 읽어 분할 계산(system/splits)에 넘기고, 문장의 분할을 바꾼다.

분할은 이름 있는 나눔이고 문장마다 split_id로 가리킨다(비면 분할 없음). 어느 분할로 학습 · 평가할지는 학습할 때 고른다.
묶음은 같은 글(해시)과 가장 최근 뜻 분석의 근접 중복 쌍(이어진 것까지)이다. 묶음 열쇠는 묶음 안 가장 작은 글 해시이고
누수(한 묶음이 분할 둘 이상에 걸침)도 이 묶음으로 잰다: 근접 중복이 학습과 평가 양쪽에 들면 평가 점수가 부푼다.
나누기의 단위는 묶음(기본) · 문장, 방법은 비율 · 개수(라벨별로 또는 라벨 상관없이)다.
새로 만든 문장(에이전트)은 규칙의 train 분할에 둔다. 새 문장의 분할은 같은 묶음에 먼저 든 문장의 분할,
없으면 규칙(묶음 열쇠의 해시 비율이 test 비율 미만이면 test, 아니면 train)이다.
"""

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from tada.modules.classification import service as classification_service
from tada.modules.classification.models import Label, Map, MapStatus, NearDuplicate, Record
from tada.system import datasets as datasets_service
from tada.system import splits
from tada.system.exceptions import InvalidInputError
from tada.system.groups import Groups
from tada.system.models import SplitLogKind, TrainingRole
from tada.system.schemas import (
    SplitCreate,
    SplitPreviewRead,
    SplitRead,
    SplitRequestCreate,
    SplitsRead,
    SplitUnitRead,
    SplitUpdate,
)

# 나누기 단위: 묶음(같은 글 · 근접 중복, 기본) · 문장 하나씩
UNIT_GROUP = "group"
UNIT_RECORD = "record"
UNIT_NAMES = {UNIT_GROUP: "묶음", UNIT_RECORD: "문장"}
UNITS = [
    SplitUnitRead(key=UNIT_GROUP, name="묶음", hint="같은 글 · 근접 중복"),
    SplitUnitRead(key=UNIT_RECORD, name="문장", hint="하나씩"),
]

# 분류가 받는 나누기 방법: 비율 · 개수(라벨 상관없이 random, 라벨별 label_share · label_count)
METHODS = [
    splits.METHOD_RANDOM,
    splits.METHOD_LABEL_SHARE,
    splits.METHOD_LABEL_COUNT,
]

# 나눠 보기 표의 줄
BREAKDOWN_TITLE = "라벨"


# 한 번에 바꾸는 문장 수 (IN 목록이 너무 길지 않게)
UPDATE_BATCH = 10_000


# ---------- 묶음 · 문장 읽기 ----------


async def hash_keys(db: AsyncSession, *, dataset_id: int) -> dict[str, str]:
    """근접 중복으로 묶인 글 해시마다 묶음 열쇠(묶음 안 가장 작은 해시). 여기 없는 해시의 열쇠는 자기 해시다."""
    latest_map = (
        select(Map.id)
        .where(Map.dataset_id == dataset_id, Map.status == MapStatus.DONE)
        .order_by(Map.id.desc())
        .limit(1)
        .scalar_subquery()
    )
    pairs = (
        await db.execute(
            select(NearDuplicate.text_hash_a, NearDuplicate.text_hash_b).where(
                NearDuplicate.map_id == latest_map
            )
        )
    ).all()
    groups = Groups[str]()
    for text_hash_a, text_hash_b in pairs:
        groups.union(text_hash_a, text_hash_b)
    # Groups의 대표는 묶음에서 가장 작은 항목이다.
    return groups.representatives()


async def load_items(db: AsyncSession, *, dataset_id: int) -> list[splits.SplitItem]:
    """휴지통 밖 문장을 분할 계산의 항목으로 (라벨 이름 · 묶음 열쇠)."""
    keys = await hash_keys(db, dataset_id=dataset_id)
    rows = await db.execute(
        select(
            Record.id,
            Record.text_hash,
            Record.split_id,
            classification_service.IS_SYNTHETIC,
            Label.name,
        )
        .outerjoin(Label, Label.id == Record.label_id)
        .where(Record.dataset_id == dataset_id, classification_service.IS_ACTIVE)
        .order_by(Record.id)
    )
    items: list[splits.SplitItem] = []
    for record_id, text_hash, split_id, synthetic, label in rows:
        key = keys.get(text_hash, text_hash)
        items.append(
            splits.SplitItem(
                id=record_id,
                split_id=split_id,
                synthetic=bool(synthetic),
                units={UNIT_GROUP: key, UNIT_RECORD: str(record_id)},
                leak_key=key,
                label=label,
            )
        )
    return items


async def eval_share(db: AsyncSession, *, dataset_id: int) -> int:
    """데이터셋의 평가셋 몫(%) (규칙으로 새 문장의 쪽을 정할 때)."""
    settings = await classification_service.get_settings(db, dataset_id=dataset_id)
    return int(settings.eval_share or splits.DEFAULT_EVAL_SHARE)


# ---------- 새 문장 ----------


async def splits_for_new(
    db: AsyncSession,
    *,
    dataset_id: int,
    text_hashes: Iterable[str],
    exclude_import_id: int | None = None,
    rule: bool = True,
) -> dict[str, int]:
    """새로 넣을 글 해시마다 분할 번호: 같은 묶음에 먼저 든 문장이 있으면 그 문장들의 많은 분할, 없으면 규칙.

    exclude_import_id를 주면 그 가져오기가 넣은 문장은 '먼저 든 문장'으로 세지 않는다(원본 분할을 그대로 두려고).
    rule이 거짓이면 먼저 든 문장이 있는 해시만 돌려준다. 규칙의 분할이 없으면 만든다. 커밋은 부른 쪽이 한다.
    """
    wanted = set(text_hashes)
    if not wanted:
        return {}
    keys = await hash_keys(db, dataset_id=dataset_id)
    share = await eval_share(db, dataset_id=dataset_id)
    members: dict[str, set[str]] = defaultdict(set)
    for text_hash, key in keys.items():
        members[key].add(text_hash)
    group_hashes = {
        member for text_hash in wanted for member in members.get(keys.get(text_hash, text_hash), ())
    } | wanted
    conditions = [
        Record.dataset_id == dataset_id,
        classification_service.IS_ACTIVE,
        Record.text_hash.in_(group_hashes),
        Record.split_id.is_not(None),
    ]
    if exclude_import_id is not None:
        conditions.append(Record.import_id.is_distinct_from(exclude_import_id))
    existing: dict[str, Counter[int]] = defaultdict(Counter)
    for text_hash, split_id, count in await db.execute(
        select(Record.text_hash, Record.split_id, func.count())
        .where(*conditions)
        .group_by(Record.text_hash, Record.split_id)
    ):
        existing[keys.get(text_hash, text_hash)][split_id] += count
    by_name: dict[str, int] = {}
    result: dict[str, int] = {}
    for text_hash in wanted:
        key = keys.get(text_hash, text_hash)
        counts = existing.get(key)
        if counts:
            result[text_hash] = min(counts.items(), key=lambda item: (-item[1], item[0]))[0]
            continue
        if not rule:
            continue
        name = splits.rule_name(key, share)
        if name not in by_name:
            split = await splits.ensure_split(db, dataset_id=dataset_id, name=name, note="규칙")
            by_name[name] = split.id
        result[text_hash] = by_name[name]
    return result


async def train_split_id(db: AsyncSession, *, dataset_id: int) -> int:
    """새로 만든 문장을 둘 분할 번호: 규칙의 train 분할(없으면 만든다). 커밋은 부른 쪽이 한다."""
    split = await splits.ensure_split(
        db, dataset_id=dataset_id, name=splits.RULE_TRAIN_NAME, note="규칙"
    )
    return split.id


# ---------- 읽기 ----------


async def summary(db: AsyncSession, *, dataset_id: int) -> SplitsRead:
    """분할 탭: 분할 카드 · 라벨 × 분할 · 누수 · 기록 · 나누기에서 고를 것. 데이터셋이 없으면 NotFoundError."""
    await classification_service.get_dataset(db, dataset_id=dataset_id)
    return await splits.splits_read(
        db,
        dataset_id=dataset_id,
        items=await load_items(db, dataset_id=dataset_id),
        title=BREAKDOWN_TITLE,
        units=UNITS,
        default_unit=UNIT_GROUP,
        methods=METHODS,
        eval_share=await eval_share(db, dataset_id=dataset_id),
    )


async def leaks(
    db: AsyncSession, *, dataset_id: int, roles: Mapping[int | None, TrainingRole] | None = None
) -> list[list[int]]:
    """분할 둘 이상에 걸친 묶음마다 그 문장 번호들 (휴지통 밖, 분할 없는 문장은 세지 않음).

    roles를 주면 분할 대신 이번 학습의 자리(분할마다 학습 · 평가 · 안 씀)로 센다(학습 준비 카드의 누수).
    """
    items = await load_items(db, dataset_id=dataset_id)
    if roles is not None:
        return splits.leaked(items, splits.role_sides(items, roles))
    keys = {item.id: splits.column_key(item.split_id) for item in items}
    return splits.leaked(items, splits.split_sides(keys))


# ---------- 나누기 ----------


async def preview(
    db: AsyncSession, *, dataset_id: int, request: SplitRequestCreate
) -> SplitPreviewRead:
    """나누기 미리 보기(바꾸지 않음). 데이터셋이 없으면 NotFoundError, 입력이 틀리면 InvalidInputError · ConflictError."""
    await classification_service.get_dataset(db, dataset_id=dataset_id)
    items = await load_items(db, dataset_id=dataset_id)
    plan = splits.make_plan(
        await splits.list_splits(db, dataset_id=dataset_id),
        items,
        request,
        methods=METHODS,
        synthetic_free=False,
        unit_names=UNIT_NAMES,
    )
    return splits.preview_read(plan, items, title=BREAKDOWN_TITLE)


async def apply(db: AsyncSession, *, dataset_id: int, request: SplitRequestCreate) -> int:
    """나누기를 적용한다(새 분할 만들기 · 옮기기 · 기록). 옮긴 문장 수. 커밋한다. 오류는 preview와 같다."""
    await classification_service.get_dataset(db, dataset_id=dataset_id)
    items = await load_items(db, dataset_id=dataset_id)
    plan = splits.make_plan(
        await splits.list_splits(db, dataset_id=dataset_id),
        items,
        request,
        methods=METHODS,
        synthetic_free=False,
        unit_names=UNIT_NAMES,
    )
    return await splits.apply_plan(db, dataset_id=dataset_id, plan=plan, update=_updater(db))


async def fix_leaks(db: AsyncSession, *, dataset_id: int) -> int:
    """걸친 묶음을 한 분할로 맞춘다(쪽을 정하는 문장이 가장 많은 분할, 같으면 규칙). 옮긴 문장 수. 커밋한다.

    데이터셋이 없으면 NotFoundError.
    """
    await classification_service.get_dataset(db, dataset_id=dataset_id)
    items = await load_items(db, dataset_id=dataset_id)
    share = await eval_share(db, dataset_id=dataset_id)
    id_of = await _split_ids(db, dataset_id=dataset_id)
    changes = splits.fix_changes(
        items,
        synthetic_free=False,
        rule=lambda key: id_of.get(splits.rule_name(key, share)),
    )
    return await splits.record_moves(
        db,
        dataset_id=dataset_id,
        kind=SplitLogKind.FIX,
        changes=changes,
        summary={"title": "누수 맞추기", "detail": f"문장 {len(changes):,}"},
        update=_updater(db),
    )


async def move(db: AsyncSession, *, dataset_id: int, record_ids: list[int], split_id: int) -> int:
    """문장들을 그 묶음째 한 분할로 옮긴다(묶음이 여러 분할에 걸치지 않게). 옮긴 문장 수. 커밋한다.

    분할이 없으면 NotFoundError.
    """
    target = await splits.get_split(db, dataset_id=dataset_id, split_id=split_id)
    items = await load_items(db, dataset_id=dataset_id)
    picked = set(record_ids)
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
        summary={"title": "옮기기", "detail": f"{target.name} · 문장 {len(changes):,}"},
        update=_updater(db),
    )


async def undo(db: AsyncSession, *, dataset_id: int, log_id: int) -> int:
    """가장 최근의 옮긴 일을 되돌린다. 되돌린 문장 수. 커밋한다. 없으면 NotFoundError, 최근 일이 아니면 ConflictError."""
    await classification_service.get_dataset(db, dataset_id=dataset_id)

    async def restore(record_ids: list[int], before: int | None, after: int | None) -> int:
        total = 0
        for chunk in _chunks(record_ids):
            current = Record.split_id.is_(None) if after is None else Record.split_id == after
            result = await db.execute(
                update(Record)
                .where(Record.id.in_(chunk), current)
                .values(split_id=before, updated_at=func.now())
                .execution_options(synchronize_session=False)
            )
            total += result.rowcount or 0
        return total

    async def used() -> set[int]:
        return set(
            await db.scalars(
                select(Record.split_id)
                .where(Record.dataset_id == dataset_id, Record.split_id.is_not(None))
                .distinct()
            )
        )

    return await splits.undo_log(
        db, dataset_id=dataset_id, log_id=log_id, restore=restore, used=used
    )


# ---------- 분할 줄 ----------


async def create_split(db: AsyncSession, *, dataset_id: int, data: SplitCreate) -> SplitRead:
    """빈 분할을 만든다. 데이터셋이 없으면 NotFoundError, 이름이 겹치면 ConflictError. 커밋한다."""
    await classification_service.get_dataset(db, dataset_id=dataset_id)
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
    await classification_service.get_dataset(db, dataset_id=dataset_id)
    await splits.rename_split(db, dataset_id=dataset_id, split_id=split_id, name=data.name)


async def delete_split(
    db: AsyncSession, *, dataset_id: int, split_id: int, merge_into: int | None
) -> int:
    """분할을 지운다: merge_into를 주면 그 분할에 합치고, 아니면 그 문장을 분할 없음으로. 옮긴 문장 수. 커밋한다.

    분할이 없으면 NotFoundError, 같은 분할에 합치면 InvalidInputError.
    """
    await classification_service.get_dataset(db, dataset_id=dataset_id)
    split = await splits.get_split(db, dataset_id=dataset_id, split_id=split_id)
    count = int(await db.scalar(select(func.count()).where(Record.split_id == split_id)) or 0)
    if merge_into is not None:
        if merge_into == split_id:
            raise InvalidInputError(splits.MERGE_SELF_MESSAGE)
        target = await splits.get_split(db, dataset_id=dataset_id, split_id=merge_into)
        await db.execute(
            update(Record)
            .where(Record.split_id == split_id)
            .values(split_id=merge_into, updated_at=func.now())
            .execution_options(synchronize_session=False)
        )
        kind, detail = SplitLogKind.MERGE, f"{split.name} → {target.name} · 문장 {count:,}"
    else:
        kind, detail = SplitLogKind.DELETE, f"{split.name} · 문장 {count:,} → 분할 없음"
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
    """가져오기가 넣은 문장의 분할마다 수를 기록에 남긴다(되돌리지 않음). 커밋은 부른 쪽이 한다."""
    rows = await db.execute(
        select(Record.split_id, func.count())
        .where(Record.dataset_id == dataset_id, Record.import_id == import_id)
        .group_by(Record.split_id)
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


async def _split_ids(db: AsyncSession, *, dataset_id: int) -> dict[str, int]:
    """분할 이름마다 번호 (누수 맞추기에서 규칙의 train · test 분할을 찾는다)."""
    return {split.name: split.id for split in await splits.list_splits(db, dataset_id=dataset_id)}


def _updater(db: AsyncSession) -> splits.Update:
    """문장들의 분할을 바꾸는 함수 (묶음마다 한 문장)."""

    async def apply_update(record_ids: list[int], split_id: int | None) -> None:
        for chunk in _chunks(record_ids):
            await db.execute(
                update(Record)
                .where(Record.id.in_(chunk))
                .values(split_id=split_id, updated_at=func.now())
                .execution_options(synchronize_session=False)
            )

    return apply_update


def _chunks(ids: list[int]) -> list[list[int]]:
    """번호들을 UPDATE_BATCH씩 나눈다."""
    return [ids[start : start + UPDATE_BATCH] for start in range(0, len(ids), UPDATE_BATCH)]
