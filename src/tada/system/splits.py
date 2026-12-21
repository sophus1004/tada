"""분할의 바탕 (모든 모듈이 같이 쓴다): 분할 표(이름) · 기록 · 규칙으로 분할 정하기 · 나누기 계산 · 학습의 자리.

분할은 데이터셋마다 이름이 있는 나눔이다(train · validation · test …, 원본 그대로 또는 새 이름). 분할에는 용도를 두지 않는다:
어느 분할로 학습 · 검증 · 평가할지는 학습할 때 고른다(학습의 자리, 처음은 분할 이름으로 짐작).
항목(문장 · 질의)이 어느 분할인지는 모듈 테이블의 split_id가 가진다(비면 '분할 없음').
여기는 모듈 테이블을 모른다. 항목을 읽고 옮기는 일은 모듈이 하고, 여기는 분할 줄 · 기록 줄과 계산만 한다.

- 규칙으로 분할 정하기: 묶음 열쇠(묶음 안 가장 작은 글 해시)의 해시 비율이 test 비율 미만이면 test, 아니면 train. 같은 열쇠는 늘 같은 분할이라
  같은 글 · 근접 중복이 두 분할에 나뉘어 들지 않는다. 글로 정하므로 다시 가져와도 같다.
- 폴드: 학습 쪽 열쇠를 K-Fold 교차 검증의 폴드로 나눈다(규칙의 test 비율을 가른 자리와 겹치지 않는 자리로).
- 학습의 자리: 분할 이름(train · validation · test …)으로 처음 자리를 짐작한다. test가 없으면 validation을 평가로 둔다(허깅페이스에 흔함).
- 나누기(assign): 단위(함께 움직이는 덩어리)를 랜덤 시드로 섞어 비율 · 개수만큼 채운다. 라벨 상관없이(random) · 라벨별 비율 · 라벨별 개수.
- 누수: 한 묶음이 분할 둘 이상에 걸침(학습 준비 카드에서는 이번 학습의 자리 둘 이상).
"""

import hashlib
import random
from collections import Counter, defaultdict
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from tada.system import datasets as datasets_service
from tada.system.db import flush_or_conflict
from tada.system.exceptions import ConflictError, InvalidInputError, NotFoundError
from tada.system.models import (
    MAX_SPLITS,
    SPLIT_NAME_MAX_LENGTH,
    Split,
    SplitLog,
    SplitLogKind,
    TrainingRole,
)
from tada.system.schemas import (
    SplitBreakdownRead,
    SplitBreakdownRowRead,
    SplitLogRead,
    SplitPlanCreate,
    SplitPreviewColumnRead,
    SplitPreviewRead,
    SplitRead,
    SplitRequestCreate,
    SplitsRead,
    SplitUnitRead,
    TrainingSplitRead,
)

# 규칙의 test 비율(%)의 기본값 (규칙으로 새 항목의 분할을 정할 때 쓴다, 나머지는 train)
DEFAULT_EVAL_SHARE = 15

# 규칙이 넣는 두 분할의 이름 (해시 비율 안이면 test, 아니면 train)
RULE_TRAIN_NAME = "train"
RULE_TEST_NAME = "test"

# 나누기 해시에 섞는 고정 시드. 바꾸면 모든 데이터셋의 규칙 분할이 바뀌므로 그대로 둔다.
SPLIT_SEED = "dent-split-42"

# 해시 비율을 셀 때 쓰는 앞자리 수 (16진수 12자리 = 48비트, 고르게 나뉜다)
SPLIT_HASH_DIGITS = 12


# 라벨마다 나눌 때 학습 쪽에 남길 최소 문장 수 (적은 라벨이 학습에서 사라지지 않게)
MIN_REST_PER_LABEL = 5

# 기록 목록에 보이는 수
LOG_LIMIT = 20


# 분할 이름 → 학습 준비 카드의 처음 자리 (소문자 · 앞뒤 공백을 뗀 뒤 견준다). 여기 없는 이름은 '안 씀'(사람이 고른다).
ROLE_OF_NAME: dict[str, TrainingRole] = {
    **dict.fromkeys(("train", "training", "학습"), TrainingRole.TRAIN),
    **dict.fromkeys(("validation", "valid", "val", "dev", "검증"), TrainingRole.DEV),
    **dict.fromkeys(("test", "testing", "eval", "evaluation", "평가", "시험"), TrainingRole.EVAL),
}

# 되돌릴 수 있는 일 (항목을 옮긴 것만)
UNDOABLE_KINDS = frozenset({SplitLogKind.SPLIT, SplitLogKind.FIX, SplitLogKind.MOVE})

# 나누기 방법
METHOD_RANDOM = "random"
METHOD_LABEL_SHARE = "label_share"
METHOD_LABEL_COUNT = "label_count"
LABEL_METHODS = frozenset({METHOD_LABEL_SHARE, METHOD_LABEL_COUNT})

# 단위가 나머지로 가는 자리(분할에서 떼기면 원래 분할, 아니면 나머지를 받는 분할)
REST = -1

NAME_TAKEN_MESSAGE = "같은 이름의 분할이 이미 있습니다."
TOO_MANY_MESSAGE = f"분할은 데이터셋마다 {MAX_SPLITS}개까지입니다."
SPLIT_MISSING_MESSAGE = "분할이 없습니다."
LOG_MISSING_MESSAGE = "분할 기록이 없습니다."
NOT_UNDOABLE_MESSAGE = "가장 최근에 나누거나 옮긴 일만 되돌립니다."
MERGE_SELF_MESSAGE = "같은 분할에는 합치지 않습니다."
OUTPUT_MESSAGE = "받을 분할은 있는 분할이나 새 이름으로 정합니다."
DUPLICATE_OUTPUT_MESSAGE = "같은 분할을 두 번 고르지 않습니다."
SAME_AS_SOURCE_MESSAGE = "뗄 분할과 받을 분할이 같습니다."
FROM_AMOUNT_MESSAGE = "분할에서 뗄 때는 받을 분할마다 비율이나 개수를 정합니다."
REST_MESSAGE = "나머지를 받는 분할은 하나만 둡니다."
METHOD_MESSAGE = "이 데이터에서는 그 방법으로 나누지 않습니다."
LABEL_COUNT_MESSAGE = "라벨별 개수로 나눌 때는 받을 분할마다 개수를 정합니다."
LABEL_SHARE_MESSAGE = "라벨별 비율로 나눌 때는 받을 분할마다 비율(%)을 정합니다."
UNIT_MESSAGE = "모르는 단위입니다."
NOTHING_MESSAGE = "나눌 항목이 없습니다."
ROLE_TWICE_MESSAGE = "한 분할을 두 자리에 둘 수 없습니다."
NO_DEV_ROLE_MESSAGE = "이 학습은 검증 자리를 쓰지 않습니다(검증은 학습 쪽 교차 검증이 합니다)."

# 분할 없음의 열쇠 (미리 보기 · 나눠 보기 표)
NONE_KEY = "none"

# 학습의 자리 글에서 분할 없는 항목을 가리키는 번호 (분할 번호는 1부터라 겹치지 않는다)
UNASSIGNED_ID = 0
UNASSIGNED_NAME = "분할 없음"

# 분할 번호(분할 없는 항목은 None)마다 이번 학습의 자리(학습 · 검증 · 평가 · 안 씀)
TrainingRoles = dict[int | None, TrainingRole]

# 기록 요약에 보이는 나누기 대상 · 방법 이름 (비율 · 개수는 받을 분할마다 값으로 보이므로 라벨별인지만 적는다)
TARGET_WORDS = {"all": "모두 다시", "from": "에서 떼기", "unassigned": "분할 없는 것"}
METHOD_WORDS = {
    METHOD_RANDOM: "",
    METHOD_LABEL_SHARE: "라벨별",
    METHOD_LABEL_COUNT: "라벨별",
}

# 항목을 옮기는 쪽 함수(모듈): (항목 번호들, 받을 분할) → 없음
Update = Callable[[list[int], int | None], Awaitable[None]]

# 되돌리는 쪽 함수(모듈): (항목 번호들, 전 분할, 뒤 분할) → 되돌린 수 (지금 뒤 분할에 있는 것만)
Restore = Callable[[list[int], int | None, int | None], Awaitable[int]]


@dataclass(frozen=True)
class Unit:
    """나누기의 단위 하나(함께 움직이는 항목들)."""

    # 단위 열쇠 (섞기 전 정렬 · 같은 결과를 내려고)
    key: str

    # 항목 수 (비율 · 수를 채울 때 센다)
    size: int

    # 라벨별로 나눌 때 단위의 라벨(항목들의 많은 쪽). 없으면 None
    label: str | None = None


@dataclass(frozen=True)
class Amount:
    """나눌 분할 하나가 받을 양: 비율(%) 또는 수. 둘 다 없으면 나머지를 받는다."""

    # 비율 (%) · 개수 (라벨별 개수면 라벨마다)
    share: float | None = None
    count: int | None = None

    @property
    def is_rest(self) -> bool:
        """나머지를 받는 자리인지."""
        return self.share is None and self.count is None


# ---------- 규칙 ----------


def split_value(key: str) -> int:
    """열쇠(글 해시)를 0 이상의 큰 정수로. 같은 열쇠는 늘 같은 값이다."""
    digest = hashlib.sha256(f"{SPLIT_SEED}:{key}".encode()).hexdigest()
    return int(digest[:SPLIT_HASH_DIGITS], 16)


def is_test_key(key: str, share: int = DEFAULT_EVAL_SHARE) -> bool:
    """규칙으로 test 분할에 드는 열쇠인지 (share는 test 비율 %)."""
    return split_value(key) % 100 < share


def rule_name(key: str, share: int = DEFAULT_EVAL_SHARE) -> str:
    """규칙으로 정한 열쇠의 분할 이름: test · train."""
    return RULE_TEST_NAME if is_test_key(key, share) else RULE_TRAIN_NAME


def fold_of(key: str, folds: int) -> int:
    """학습 쪽 열쇠의 폴드 번호 (0 ~ folds-1). 규칙의 test 비율을 가른 자리와 겹치지 않는 자리로 나눈다."""
    return (split_value(key) // 100) % folds


def guess_role(name: str) -> TrainingRole:
    """분할 이름으로 짐작한 학습 자리. 모르는 이름은 '안 씀'."""
    return ROLE_OF_NAME.get(name.strip().lower(), TrainingRole.NONE)


def guess_roles(names: Iterable[str]) -> dict[str, TrainingRole]:
    """분할 이름들로 짐작한 학습 자리. 평가가 없고 검증이 있으면 검증을 평가로 둔다(test가 없는 허깅페이스 데이터)."""
    guessed = {name: guess_role(name) for name in names}
    if TrainingRole.EVAL not in guessed.values():
        guessed = {
            name: TrainingRole.EVAL if role == TrainingRole.DEV else role
            for name, role in guessed.items()
        }
    return guessed


# ---------- 분할 줄 ----------


async def list_splits(db: AsyncSession, *, dataset_id: int) -> list[Split]:
    """데이터셋의 분할들 (보이는 차례 → 번호)."""
    return list(
        await db.scalars(
            select(Split).where(Split.dataset_id == dataset_id).order_by(Split.position, Split.id)
        )
    )


async def get_split(db: AsyncSession, *, dataset_id: int, split_id: int) -> Split:
    """데이터셋의 분할 하나. 없으면 NotFoundError."""
    found = await db.scalar(
        select(Split).where(Split.id == split_id, Split.dataset_id == dataset_id)
    )
    if found is None:
        raise NotFoundError(SPLIT_MISSING_MESSAGE)
    return found


# ---------- 학습에 쓸 분할 (학습 준비 카드) ----------


def parse_roles(texts: Sequence[str]) -> TrainingRoles:
    """'분할 번호:자리' 글들 → 자리 (DB를 보지 않음, 한 분할을 두 번 적으면 InvalidInputError)."""
    roles: TrainingRoles = {}
    for text in texts:
        number, role = text.split(":", 1)
        key = None if int(number) == UNASSIGNED_ID else int(number)
        if key in roles:
            raise InvalidInputError(ROLE_TWICE_MESSAGE)
        roles[key] = TrainingRole(role)
    return roles


def role_texts(roles: Mapping[int | None, TrainingRole]) -> list[str]:
    """자리 → '분할 번호:자리' 글들 (작업에 실어 버전마다 같은 분할로 학습한다)."""
    return [f"{UNASSIGNED_ID if key is None else key}:{role.value}" for key, role in roles.items()]


async def training_roles(
    db: AsyncSession, *, dataset_id: int, chosen: Sequence[str] | None, dev_as: TrainingRole
) -> TrainingRoles:
    """이번 학습에서 분할마다 쓰는 자리. chosen('분할 번호:자리' 글들)이 없으면 분할 이름으로 짐작한다
    (train → 학습 · validation → 검증 · test → 평가, 그 밖의 이름 · 분할 없는 항목은 안 씀).

    dev_as는 짐작한 검증의 자리(분류는 교차 검증이 에폭을 고르므로 학습 쪽에 합쳐 TRAIN, 검색은 DEV).
    적지 않은 분할은 안 씀이다. 모르는 분할 번호면 NotFoundError, 한 분할을 두 번 적거나
    dev_as가 DEV가 아닌데 검증 자리를 적으면 InvalidInputError.
    """
    found = await list_splits(db, dataset_id=dataset_id)
    if chosen is None:
        guessed = guess_roles(split.name for split in found)
        roles: TrainingRoles = {
            split.id: dev_as if guessed[split.name] == TrainingRole.DEV else guessed[split.name]
            for split in found
        }
        roles[None] = TrainingRole.NONE
        return roles
    roles = parse_roles(chosen)
    known = {split.id for split in found}
    if any(key is not None and key not in known for key in roles):
        raise NotFoundError(SPLIT_MISSING_MESSAGE)
    if dev_as != TrainingRole.DEV and TrainingRole.DEV in roles.values():
        raise InvalidInputError(NO_DEV_ROLE_MESSAGE)
    for split in found:
        roles.setdefault(split.id, TrainingRole.NONE)
    roles.setdefault(None, TrainingRole.NONE)
    return roles


async def training_split_reads(
    db: AsyncSession,
    *,
    dataset_id: int,
    roles: Mapping[int | None, TrainingRole],
    counts: Mapping[int | None, int],
) -> list[TrainingSplitRead]:
    """학습 준비 카드의 분할 줄들 (분할 차례, 분할 없는 항목은 있을 때만 맨 아래)."""
    rows = [
        TrainingSplitRead(
            id=split.id,
            name=split.name,
            count=counts.get(split.id, 0),
            role=roles.get(split.id, TrainingRole.NONE),
        )
        for split in await list_splits(db, dataset_id=dataset_id)
    ]
    if counts.get(None, 0):
        rows.append(
            TrainingSplitRead(
                id=None,
                name=UNASSIGNED_NAME,
                count=counts[None],
                role=roles.get(None, TrainingRole.NONE),
            )
        )
    return rows


async def role_names(
    db: AsyncSession, *, dataset_id: int, roles: Mapping[int | None, TrainingRole]
) -> dict[str, list[str]]:
    """자리마다 분할 이름들 (버전 기록에 남겨 어느 분할로 학습 · 평가했는지 보인다, 안 씀은 뺀다)."""
    names = {split.id: split.name for split in await list_splits(db, dataset_id=dataset_id)}
    names[None] = UNASSIGNED_NAME
    result: dict[str, list[str]] = {}
    for key, role in roles.items():
        if role != TrainingRole.NONE and key in names:
            result.setdefault(role.value, []).append(names[key])
    return result


async def add_split(db: AsyncSession, *, dataset_id: int, name: str, note: str = "") -> Split:
    """분할을 만든다(맨 뒤 차례). 이름이 겹치면 ConflictError, 너무 많으면 InvalidInputError. 커밋은 부른 쪽이 한다."""
    count = await db.scalar(select(func.count()).where(Split.dataset_id == dataset_id))
    if int(count or 0) >= MAX_SPLITS:
        raise InvalidInputError(TOO_MANY_MESSAGE)
    taken = await db.scalar(
        select(Split.id).where(Split.dataset_id == dataset_id, Split.name == name)
    )
    if taken is not None:
        raise ConflictError(NAME_TAKEN_MESSAGE)
    last = await db.scalar(select(func.max(Split.position)).where(Split.dataset_id == dataset_id))
    split = Split(dataset_id=dataset_id, name=name, position=int(last or 0) + 1, note=note)
    db.add(split)
    await flush_or_conflict(db, message=NAME_TAKEN_MESSAGE)
    return split


async def ensure_split(db: AsyncSession, *, dataset_id: int, name: str, note: str = "") -> Split:
    """이름이 같은 분할, 없으면 새로 만든 분할. 커밋은 부른 쪽이 한다(규칙의 train · test도 이것으로 찾거나 만든다)."""
    found = await db.scalar(select(Split).where(Split.dataset_id == dataset_id, Split.name == name))
    if found is not None:
        return found
    return await add_split(db, dataset_id=dataset_id, name=name, note=note)


async def rename_split(db: AsyncSession, *, dataset_id: int, split_id: int, name: str) -> Split:
    """분할 이름을 바꾼다. 없으면 NotFoundError, 겹치면 ConflictError. 커밋한다."""
    split = await get_split(db, dataset_id=dataset_id, split_id=split_id)
    if split.name == name:
        return split
    taken = await db.scalar(
        select(Split.id).where(Split.dataset_id == dataset_id, Split.name == name)
    )
    if taken is not None:
        raise ConflictError(NAME_TAKEN_MESSAGE)
    split.name = name
    await flush_or_conflict(db, message=NAME_TAKEN_MESSAGE)
    await db.commit()
    return split


async def remove_split(db: AsyncSession, *, dataset_id: int, split_id: int) -> Split:
    """분할 줄을 지운다(그 항목은 외래 키로 '분할 없음'이 된다). 없으면 NotFoundError. 커밋은 부른 쪽이 한다."""
    split = await get_split(db, dataset_id=dataset_id, split_id=split_id)
    await db.delete(split)
    await db.flush()
    return split


# ---------- 기록 ----------


def group_moves(changes: Mapping[int, tuple[int | None, int | None]]) -> list[list[Any]]:
    """항목 번호 → (전 분할, 뒤 분할)을 기록 모양으로: [[전, 뒤, [번호 …]], …] (번호 차례)."""
    grouped: dict[tuple[int | None, int | None], list[int]] = defaultdict(list)
    for item_id, pair in sorted(changes.items()):
        if pair[0] != pair[1]:
            grouped[pair].append(item_id)
    return [[before, after, ids] for (before, after), ids in grouped.items()]


async def add_log(
    db: AsyncSession,
    *,
    dataset_id: int,
    kind: SplitLogKind,
    summary: dict[str, Any],
    moves: list[list[Any]] | None = None,
    created: Sequence[int] = (),
) -> SplitLog:
    """분할을 바꾼 일을 적는다. 커밋은 부른 쪽이 한다."""
    log = SplitLog(
        dataset_id=dataset_id,
        kind=kind.value,
        summary=summary,
        moves=moves or [],
        created_splits=list(created),
    )
    db.add(log)
    await db.flush()
    return log


async def list_logs(db: AsyncSession, *, dataset_id: int) -> list[SplitLog]:
    """가장 최근 기록들 (새것 먼저)."""
    return list(
        await db.scalars(
            select(SplitLog)
            .where(SplitLog.dataset_id == dataset_id)
            .order_by(SplitLog.id.desc())
            .limit(LOG_LIMIT)
        )
    )


async def undoable_log_id(db: AsyncSession, *, dataset_id: int) -> int | None:
    """되돌릴 수 있는 기록 번호: 되돌리지 않은 기록 가운데 가장 최근이 옮긴 일이면 그 번호."""
    latest = await db.scalar(
        select(SplitLog)
        .where(SplitLog.dataset_id == dataset_id, SplitLog.undone_at.is_(None))
        .order_by(SplitLog.id.desc())
        .limit(1)
    )
    if latest is None or SplitLogKind(latest.kind) not in UNDOABLE_KINDS:
        return None
    return latest.id


async def log_to_undo(db: AsyncSession, *, dataset_id: int, log_id: int) -> SplitLog:
    """되돌릴 기록. 없으면 NotFoundError, 가장 최근의 옮긴 일이 아니면 ConflictError."""
    log = await db.scalar(
        select(SplitLog).where(SplitLog.id == log_id, SplitLog.dataset_id == dataset_id)
    )
    if log is None:
        raise NotFoundError(LOG_MISSING_MESSAGE)
    if await undoable_log_id(db, dataset_id=dataset_id) != log.id:
        raise ConflictError(NOT_UNDOABLE_MESSAGE)
    return log


async def drop_if_empty(db: AsyncSession, *, split_ids: Iterable[int], used: set[int]) -> int:
    """비게 된 분할을 지운다(되돌리기가 이 일로 만든 분할을 거둘 때). used는 항목이 남은 분할 번호. 지운 수."""
    removed = 0
    for split_id in split_ids:
        if split_id in used:
            continue
        split = await db.get(Split, split_id)
        if split is not None:
            await db.delete(split)
            removed += 1
    await db.flush()
    return removed


# ---------- 나누기 계산 ----------


def assign(
    units: Sequence[Unit],
    *,
    amounts: Sequence[Amount],
    method: str,
    seed: int,
) -> dict[str, int]:
    """단위 열쇠 → 받을 자리(amounts의 차례, 나머지는 REST).

    단위를 열쇠 차례로 줄 세운 뒤 랜덤 시드로 섞어 앞 자리부터 비율 · 개수를 채운다(한 단위만큼 넘칠 수 있다).
    라벨별이면 라벨마다 따로 채우고 그 라벨의 나머지에 MIN_REST_PER_LABEL을 남긴다.
    """
    order = sorted(units, key=lambda unit: unit.key)
    random.Random(seed).shuffle(order)
    pools: dict[str | None, list[Unit]] = defaultdict(list)
    for unit in order:
        pools[unit.label if method in LABEL_METHODS else None].append(unit)
    result: dict[str, int] = {}
    for pool in pools.values():
        result.update(_fill(pool, amounts=amounts, per_label=method in LABEL_METHODS))
    return result


def _fill(pool: list[Unit], *, amounts: Sequence[Amount], per_label: bool) -> dict[str, int]:
    """한 줄의 단위를 앞 자리부터 채운다."""
    total = sum(unit.size for unit in pool)
    targets = [_target(amount, total) for amount in amounts]
    if per_label:
        room = max(0, total - MIN_REST_PER_LABEL)
        wanted = sum(targets)
        if wanted > room:
            # 나머지에 남길 수를 지키려 줄인다(라벨이 작으면 아무것도 떼지 않는다).
            targets = [target * room // wanted if wanted else 0 for target in targets]
    filled = [0] * len(amounts)
    result: dict[str, int] = {}
    for unit in pool:
        place = next(
            (
                index
                for index, amount in enumerate(amounts)
                if not amount.is_rest and filled[index] < targets[index]
            ),
            REST,
        )
        if place != REST:
            filled[place] += unit.size
        result[unit.key] = place
    return result


def _target(amount: Amount, total: int) -> int:
    """한 자리가 받을 항목 수."""
    if amount.count is not None:
        return amount.count
    if amount.share is not None:
        return round(total * amount.share / 100)
    return 0


def majority(values: Iterable[str | None]) -> str | None:
    """가장 많은 값(같으면 작은 값). 비면 None."""
    counts = Counter(value for value in values if value is not None)
    if not counts:
        return None
    return min(counts.items(), key=lambda item: (-item[1], item[0]))[0]


# ---------- 항목으로 하는 일 (모듈이 항목을 읽어 넘긴다) ----------


@dataclass(frozen=True)
class SplitItem:
    """분할 계산에 쓰는 항목 하나(휴지통 밖)."""

    # 항목 번호 · 지금 분할 (비면 분할 없음)
    id: int
    split_id: int | None

    # AI가 만든 항목인지 (나누기는 기본으로 그대로 둔다)
    synthetic: bool

    # 단위마다 이 항목의 단위 열쇠 (같은 열쇠 = 함께 움직임)
    units: Mapping[str, str]

    # 누수를 재는 묶음 열쇠 (모듈의 기본 묶음)
    leak_key: str

    # 나눠 보기 표의 줄 · 라벨별 나누기의 라벨 (분류 라벨 · 검색 출처)
    label: str | None = None


@dataclass(frozen=True)
class PlanColumn:
    """미리 보기의 분할 하나: 있는 분할 · 새로 만들 분할 · 분할 없음."""

    # 열쇠('s<번호>' · 'n<차례>' · 'none') · 이름
    key: str
    name: str

    # 있는 분할의 번호 (새 분할 · 분할 없음은 None)
    split_id: int | None

    # 새로 만드는지
    is_new: bool


@dataclass
class Plan:
    """나누기 계산 결과(적용 전)."""

    # 분할마다 (있는 분할 → 새 분할 → 분할 없음 차례)
    columns: list[PlanColumn]

    # 항목 번호 → 전 · 후 분할 열쇠
    before: dict[int, str]
    after: dict[int, str]

    # 나눈 단위 수
    units: int

    # 누수 묶음 수: 지금 · 나누기 뒤 · 단위를 바꾸면
    leaks_before: int
    leaks_after: int
    unit_leaks: dict[str, int] = field(default_factory=dict)

    # 기록 요약 글 (예: 'train에서 떼기 · validation 10% · 라벨별 · 묶음')
    detail: str = ""


def column_key(split_id: int | None) -> str:
    """분할 번호의 열쇠."""
    return f"s{split_id}" if split_id is not None else NONE_KEY


def leaked(items: Iterable[SplitItem], side_of: Mapping[int, str | None]) -> list[list[int]]:
    """쪽 둘 이상에 걸친 묶음마다 항목 번호들. side_of는 항목 번호 → 쪽(None은 세지 않음).

    분할 탭은 분할 열쇠(분할 없는 항목은 None), 학습 준비 카드는 이번 학습의 자리(안 씀은 None)를 준다.
    """
    groups: dict[str, list[int]] = defaultdict(list)
    for item in items:
        groups[item.leak_key].append(item.id)
    result: list[list[int]] = []
    for members in groups.values():
        used = {side_of.get(member) for member in members} - {None}
        if len(used) > 1:
            result.append(members)
    return result


def split_sides(keys: Mapping[int, str]) -> dict[int, str | None]:
    """항목 번호 → 분할 열쇠를 누수의 쪽으로 (분할 없는 항목은 세지 않음)."""
    return {item_id: None if key == NONE_KEY else key for item_id, key in keys.items()}


def role_sides(
    items: Iterable[SplitItem], roles: Mapping[int | None, TrainingRole]
) -> dict[int, str | None]:
    """항목 번호 → 이번 학습의 자리를 누수의 쪽으로 (안 씀은 세지 않음)."""
    sides: dict[int, str | None] = {}
    for item in items:
        role = roles.get(item.split_id, TrainingRole.NONE)
        sides[item.id] = None if role == TrainingRole.NONE else role.value
    return sides


def make_plan(
    splits: Sequence[Split],
    items: Sequence[SplitItem],
    request: SplitRequestCreate,
    *,
    methods: Sequence[str],
    synthetic_free: bool,
    unit_names: Mapping[str, str],
) -> Plan:
    """나누기를 계산한다(DB를 바꾸지 않음). 입력이 틀리면 InvalidInputError · NotFoundError · ConflictError.

    methods는 이 모듈이 받는 방법(분류 random · label_share · label_count, 검색 random),
    synthetic_free는 AI가 만든 항목도 함께 나누는지(검색에서 원본 질의가 없는 데이터셋).
    unit_names는 고를 수 있는 단위 → 이름.
    """
    by_id = {split.id: split for split in splits}
    if request.unit not in unit_names:
        raise InvalidInputError(UNIT_MESSAGE)
    if request.method not in methods:
        raise InvalidInputError(METHOD_MESSAGE)
    outputs, amounts = _outputs(splits, request)
    rest_key = _rest_key(by_id, request, outputs, amounts)
    _check_method(request, amounts)
    if request.target == "from":
        scope = [item for item in items if item.split_id == request.source_split_id]
    elif request.target == "unassigned":
        scope = [item for item in items if item.split_id is None]
    else:
        scope = list(items)
    if not scope:
        raise InvalidInputError(NOTHING_MESSAGE)
    free = synthetic_free or request.synthetic == "split"
    movable = [item for item in scope if free or not item.synthetic]
    fixed = [] if free else [item for item in scope if item.synthetic]

    def place(unit: str) -> tuple[dict[int, str], int]:
        members: dict[str, list[SplitItem]] = defaultdict(list)
        for item in movable:
            members[item.units[unit]].append(item)
        units = [
            Unit(
                key=key,
                size=len(group),
                label=majority(item.label for item in group),
            )
            for key, group in members.items()
        ]
        placed = assign(units, amounts=amounts, method=request.method, seed=request.seed)
        result: dict[int, str] = {}
        for key, group in members.items():
            index = placed[key]
            target = rest_key if index == REST else outputs[index].key
            for item in group:
                result[item.id] = target
        # AI가 만든 항목은 그대로 둔다(만든 글이 원본과 다른 분할로 새지 않게, 고르면 함께 나눔).
        for item in fixed:
            result[item.id] = column_key(item.split_id)
        return result, len(units)

    before = {item.id: column_key(item.split_id) for item in items}
    chosen, unit_count = place(request.unit)
    after = {**before, **chosen}
    unit_leaks = {}
    for unit in unit_names:
        placed, _ = place(unit) if unit != request.unit else (chosen, unit_count)
        unit_leaks[unit] = len(leaked(items, split_sides({**before, **placed})))
    columns = [
        PlanColumn(key=column_key(split.id), name=split.name, split_id=split.id, is_new=False)
        for split in splits
    ]
    columns += [column for column in outputs if column.is_new]
    columns.append(PlanColumn(key=NONE_KEY, name=UNASSIGNED_NAME, split_id=None, is_new=False))
    return Plan(
        columns=columns,
        before=before,
        after=after,
        units=unit_count,
        leaks_before=len(leaked(items, split_sides(before))),
        leaks_after=unit_leaks[request.unit],
        unit_leaks=unit_leaks,
        detail=_detail(by_id, request, outputs, unit_names),
    )


def _outputs(
    splits: Sequence[Split], request: SplitRequestCreate
) -> tuple[list[PlanColumn], list[Amount]]:
    """받을 분할들과 비율 · 수."""
    by_id = {split.id: split for split in splits}
    taken = {split.name for split in splits}
    outputs: list[PlanColumn] = []
    amounts: list[Amount] = []
    for index, output in enumerate(request.outputs):
        if output.split_id is not None:
            split = by_id.get(output.split_id)
            if split is None:
                raise NotFoundError(SPLIT_MISSING_MESSAGE)
            if request.target == "from" and split.id == request.source_split_id:
                raise InvalidInputError(SAME_AS_SOURCE_MESSAGE)
            column = PlanColumn(
                key=column_key(split.id), name=split.name, split_id=split.id, is_new=False
            )
        else:
            if output.name is None:
                raise InvalidInputError(OUTPUT_MESSAGE)
            if output.name in taken:
                raise ConflictError(NAME_TAKEN_MESSAGE)
            taken.add(output.name)
            column = PlanColumn(key=f"n{index}", name=output.name, split_id=None, is_new=True)
        if any(existing.key == column.key for existing in outputs):
            raise InvalidInputError(DUPLICATE_OUTPUT_MESSAGE)
        outputs.append(column)
        amounts.append(Amount(share=output.share, count=output.count))
    if len(splits) + sum(1 for column in outputs if column.is_new) > MAX_SPLITS:
        raise InvalidInputError(TOO_MANY_MESSAGE)
    return outputs, amounts


def _rest_key(
    by_id: Mapping[int, Split],
    request: SplitRequestCreate,
    outputs: list[PlanColumn],
    amounts: list[Amount],
) -> str:
    """나머지를 받는 분할의 열쇠. 분할에서 떼기는 원래 분할, 아니면 비율 · 수가 없는 분할(없으면 마지막 분할)."""
    if request.target == "from":
        if request.source_split_id not in by_id:
            raise NotFoundError(SPLIT_MISSING_MESSAGE)
        if any(amount.is_rest for amount in amounts):
            raise InvalidInputError(FROM_AMOUNT_MESSAGE)
        return column_key(request.source_split_id)
    rests = [index for index, amount in enumerate(amounts) if amount.is_rest]
    if len(rests) > 1:
        raise InvalidInputError(REST_MESSAGE)
    index = rests[0] if rests else len(amounts) - 1
    amounts[index] = Amount()
    return outputs[index].key


def _check_method(request: SplitRequestCreate, amounts: list[Amount]) -> None:
    """방법과 비율 · 개수가 맞는지."""
    given = [amount for amount in amounts if not amount.is_rest]
    if request.method == METHOD_LABEL_COUNT and any(amount.count is None for amount in given):
        raise InvalidInputError(LABEL_COUNT_MESSAGE)
    if request.method == METHOD_LABEL_SHARE and any(amount.share is None for amount in given):
        raise InvalidInputError(LABEL_SHARE_MESSAGE)


def _detail(
    by_id: Mapping[int, Split],
    request: SplitRequestCreate,
    outputs: list[PlanColumn],
    unit_names: Mapping[str, str],
) -> str:
    """기록 요약 글: 대상 · 받을 분할과 비율 · 수 · 방법 · 단위."""
    if request.target == "from":
        source = by_id[request.source_split_id or 0]
        target = f"{source.name}{TARGET_WORDS['from']}"
    else:
        target = TARGET_WORDS[request.target]
    parts = []
    for column, output in zip(outputs, request.outputs, strict=True):
        if output.share is not None:
            parts.append(f"{column.name} {output.share:g}%")
        elif output.count is not None:
            parts.append(f"{column.name} {output.count:,}개")
        else:
            parts.append(f"{column.name} 나머지")
    words = [target, *parts, METHOD_WORDS[request.method], unit_names[request.unit]]
    return " · ".join(word for word in words if word)


def plan_counts(plan: Plan) -> tuple[Counter[str], Counter[str]]:
    """분할 열쇠마다 전 · 후 항목 수."""
    return Counter(plan.before.values()), Counter(plan.after.values())


def preview_read(plan: Plan, items: Sequence[SplitItem], *, title: str) -> SplitPreviewRead:
    """미리 보기 응답."""
    before, after = plan_counts(plan)
    rows: dict[str, tuple[Counter[str], Counter[str]]] = defaultdict(lambda: (Counter(), Counter()))
    for item in items:
        name = item.label or "—"
        rows[name][0][plan.before[item.id]] += 1
        rows[name][1][plan.after[item.id]] += 1
    return SplitPreviewRead(
        columns=[
            SplitPreviewColumnRead(
                key=column.key,
                name=column.name,
                is_new=column.is_new,
                before=before.get(column.key, 0),
                after=after.get(column.key, 0),
            )
            for column in plan.columns
        ],
        moved=sum(1 for item_id, key in plan.after.items() if plan.before[item_id] != key),
        units=plan.units,
        leaks_before=plan.leaks_before,
        leaks_after=plan.leaks_after,
        unit_leaks=plan.unit_leaks,
        breakdown=SplitBreakdownRead(
            title=title,
            rows=[
                SplitBreakdownRowRead(name=name, counts=dict(counts), after=dict(later))
                for name, (counts, later) in sorted(
                    rows.items(), key=lambda row: -sum(row[1][0].values())
                )
            ],
        ),
    )


async def apply_plan(
    db: AsyncSession,
    *,
    dataset_id: int,
    plan: Plan,
    update: Update,
) -> int:
    """계산한 나누기를 적용한다: 새 분할을 만들고 항목을 옮기고 기록을 남긴다. 옮긴 수. 커밋한다."""
    id_of: dict[str, int | None] = {
        column.key: column.split_id for column in plan.columns if not column.is_new
    }
    created: list[int] = []
    for column in plan.columns:
        if column.is_new:
            split = await add_split(
                db, dataset_id=dataset_id, name=column.name, note=f"나누기 · {plan.detail}"
            )
            id_of[column.key] = split.id
            created.append(split.id)
    changes = {
        item_id: (id_of[plan.before[item_id]], id_of[key])
        for item_id, key in plan.after.items()
        if plan.before[item_id] != key
    }
    before, after = plan_counts(plan)
    summary = {
        "title": "나누기",
        "detail": plan.detail,
        "counts": [
            {
                "name": column.name,
                "before": before.get(column.key, 0),
                "after": after.get(column.key, 0),
            }
            for column in plan.columns
            if before.get(column.key, 0) or after.get(column.key, 0)
        ],
        "moved": len(changes),
    }
    return await record_moves(
        db,
        dataset_id=dataset_id,
        kind=SplitLogKind.SPLIT,
        changes=changes,
        summary=summary,
        update=update,
        created=created,
    )


async def record_moves(
    db: AsyncSession,
    *,
    dataset_id: int,
    kind: SplitLogKind,
    changes: Mapping[int, tuple[int | None, int | None]],
    summary: dict[str, Any],
    update: Update,
    created: Sequence[int] = (),
) -> int:
    """항목을 옮기고(받을 분할마다 한 번) 기록을 남긴다. 옮긴 것이 있으면 데이터셋 수정 시각을 적는다. 옮긴 수. 커밋한다."""
    moves = group_moves(changes)
    by_target: dict[int | None, list[int]] = defaultdict(list)
    for _before, after, ids in moves:
        by_target[after].extend(ids)
    for target, ids in by_target.items():
        await update(ids, target)
    moved = sum(len(ids) for _, _, ids in moves)
    if moved or created:
        await add_log(
            db,
            dataset_id=dataset_id,
            kind=kind,
            summary={**summary, "moved": moved},
            moves=moves,
            created=created,
        )
        await datasets_service.touch_dataset(db, dataset_id=dataset_id)
    await db.commit()
    return moved


async def undo_log(
    db: AsyncSession,
    *,
    dataset_id: int,
    log_id: int,
    restore: Restore,
    used: Callable[[], Awaitable[set[int]]],
) -> int:
    """가장 최근의 옮긴 일을 되돌린다(지금 그 뒤 분할에 있는 항목만). 그 일로 만들어 비게 된 분할은 지운다. 되돌린 수. 커밋한다.

    기록이 없으면 NotFoundError, 가장 최근의 옮긴 일이 아니면 ConflictError.
    """
    log = await log_to_undo(db, dataset_id=dataset_id, log_id=log_id)
    restored = 0
    for before, after, ids in log.moves:
        restored += await restore(list(ids), before, after)
    if log.created_splits:
        await drop_if_empty(db, split_ids=log.created_splits, used=await used())
    log.undone_at = func.now()
    await datasets_service.touch_dataset(db, dataset_id=dataset_id)
    await db.commit()
    return restored


def fix_changes(
    items: Sequence[SplitItem],
    *,
    synthetic_free: bool,
    rule: Callable[[str], int | None],
    protected: frozenset[int] = frozenset(),
) -> dict[int, tuple[int | None, int | None]]:
    """누수 묶음을 한 분할로 모으는 옮김: 쪽을 정하는 항목(AI가 만든 것은 빼고)이 가장 많은 분할, 같으면 규칙의 분할.

    분할 없는 항목은 그대로 둔다.
    """
    sides = split_sides({item.id: column_key(item.split_id) for item in items})
    leaking = {member for members in leaked(items, sides) for member in members}
    groups: dict[str, list[SplitItem]] = defaultdict(list)
    for item in items:
        if item.id in leaking:
            groups[item.leak_key].append(item)
    changes: dict[int, tuple[int | None, int | None]] = {}
    for leak_key, members in groups.items():
        used = [item for item in members if item.split_id is not None]
        deciders = [item for item in used if synthetic_free or not item.synthetic] or used
        counts = Counter(item.split_id for item in deciders)
        # 평가 질문이 속한 묶음은 평가용 분할에 둔다.
        pinned = Counter(item.split_id for item in used if item.split_id in protected)
        if pinned:
            counts = pinned
        best = max(counts.values())
        tied = sorted(split_id for split_id, count in counts.items() if count == best)
        ruled = rule(leak_key)
        target = ruled if ruled in tied else tied[0]
        for item in used:
            if item.split_id != target:
                changes[item.id] = (item.split_id, target)
    return changes


async def splits_read(
    db: AsyncSession,
    *,
    dataset_id: int,
    items: Sequence[SplitItem],
    title: str,
    units: Sequence[SplitUnitRead],
    default_unit: str,
    methods: Sequence[str],
    eval_share: int,
) -> SplitsRead:
    """분할 요약 응답 (분할 카드 · 나눠 보기 표 · 누수 · 기록 · 고를 것)."""
    splits = await list_splits(db, dataset_id=dataset_id)
    counts = Counter(column_key(item.split_id) for item in items)
    total = len(items)
    leaks = leaked(items, split_sides({item.id: column_key(item.split_id) for item in items}))
    rows: dict[str, Counter[str]] = defaultdict(Counter)
    for item in items:
        rows[item.label or "—"][column_key(item.split_id)] += 1
    undoable = await undoable_log_id(db, dataset_id=dataset_id)
    logs = await list_logs(db, dataset_id=dataset_id)
    leak_items = sum(len(members) for members in leaks)
    return SplitsRead(
        total=total,
        unassigned=counts.get(NONE_KEY, 0),
        splits=[
            SplitRead(
                id=split.id,
                name=split.name,
                position=split.position,
                note=split.note,
                count=counts.get(column_key(split.id), 0),
                share=round(counts.get(column_key(split.id), 0) / total * 100, 1) if total else 0.0,
            )
            for split in splits
        ],
        leak_groups=len(leaks),
        leak_items=leak_items,
        grade="warn" if leak_items else "good",
        breakdown=SplitBreakdownRead(
            title=title,
            rows=[
                SplitBreakdownRowRead(name=name, counts=dict(row))
                for name, row in sorted(rows.items(), key=lambda row: -sum(row[1].values()))
            ],
        ),
        logs=[
            SplitLogRead(
                id=log.id,
                kind=log.kind,
                summary=log.summary,
                moved=int(log.summary.get("moved", 0)),
                undoable=log.id == undoable,
                undone_at=log.undone_at,
                created_at=log.created_at,
            )
            for log in logs
        ],
        units=list(units),
        default_unit=default_unit,
        methods=list(methods),
        synthetic=sum(1 for item in items if item.synthetic),
        eval_share=eval_share,
    )


# ---------- 가져오기의 분할 계획 ----------


class PlanResolver:
    """가져오기 · 데이터 추가의 분할 계획을 줄마다 분할 번호로 바꾼다(이름 → 분할은 한 번만 찾고 기억).

    source: 원본 값(분할 칸 · 허깅페이스 분할 이름)마다 계획의 이름, 없으면 값 그대로의 이름으로 분할을 찾거나 만든다.
    값이 없는 줄은 None(모듈이 같은 묶음 · 규칙으로 정한다). existing · new: 모든 줄을 한 분할로. rule: 모두 None.
    """

    def __init__(
        self, plan: SplitPlanCreate | None, *, dataset_id: int, note_of: Callable[[str], str]
    ):
        self.plan = plan or SplitPlanCreate()
        self.dataset_id = dataset_id
        self.note_of = note_of
        self._ids: dict[str | None, int | None] = {}
        self._mapped = {item.value: item for item in self.plan.values}

    @property
    def follow_groups(self) -> bool:
        """이미 있는 항목과 같은 묶음이면 그 분할을 따르는지."""
        return self.plan.follow_groups

    async def split_for(self, db: AsyncSession, value: str | None) -> int | None:
        """한 줄의 분할 번호. None이면 모듈이 정한다. 계획의 분할이 없으면 NotFoundError. 커밋은 부른 쪽이 한다."""
        mode = self.plan.mode
        if mode == "rule" or (mode == "source" and value is None):
            return None
        cache_key = value if mode == "source" else None
        if cache_key in self._ids:
            return self._ids[cache_key]
        if mode == "existing":
            split = await get_split(
                db, dataset_id=self.dataset_id, split_id=self.plan.split_id or 0
            )
        elif mode == "new":
            split = await ensure_split(
                db,
                dataset_id=self.dataset_id,
                name=self.plan.name or RULE_TRAIN_NAME,
                note="새 분할",
            )
        else:
            assert value is not None
            mapped = self._mapped.get(value)
            name = mapped.name if mapped else value[:SPLIT_NAME_MAX_LENGTH]
            split = await ensure_split(
                db, dataset_id=self.dataset_id, name=name, note=self.note_of(value)
            )
        self._ids[cache_key] = split.id
        return split.id
