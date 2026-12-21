"""모델 목록: 이 PC에 있는 모델을 한 곳에 모은다 — 학습한 모델 · 학습 베이스 모델 · 받은 토크나이저.

목록의 한 줄은 모델 하나다. 학습한 모델은 데이터셋 하나가 한 줄이고(버전 줄), 버전 · 파일은 자세히에서 본다.
시스템 모델(임베딩 · 판정 모델)은 목록에 넣지 않는다: 받기 · 로드 · 지우기 모두 설정 › 시스템 모델에서 한다.
정리는 파일만 지우고 기록은 남긴다. 데이터셋마다 정한 남길 버전 수 안의 버전(점수 높은 순) · 로드된 버전은 지우지 않고, 학습이 도는 데이터셋은 건드리지 않는다.
고르는 것: 남길 버전 수를 넘은 버전의 체크포인트, 학습이 남긴 폴더(기록이 없거나 체크포인트를 지운 버전 · 지운 데이터셋), 오래 멈춘 받다 만 파일(.part).

하나씩 지우기는 사람이 고른 하나만 지운다: 버전의 체크포인트 · 받아 둔 시스템 모델(설정에서) · 베이스 모델 · 토크나이저.
파일을 지워도 버전은 그래프에 남는다. 버전 하나의 기록(점수 · 예측)은 그래프 화면에서만, 자식 버전이 없는 끝 버전만 지운다.
모델(데이터셋의 모든 버전)은 모델 화면에서 파일만 또는 기록까지 한꺼번에 지운다.
남길 체크포인트 수는 데이터셋마다 정하고(학습 준비 · 모델 화면), 나중에 줄이면 수 밖의 체크포인트를 바로 지운다.

그래프: 버전마다 부모는 하나(이어 학습한 버전)이거나 없다(바탕 모델에서 처음부터). 바탕 모델이 나무의 뿌리(베이스 모델)다.
로드된 버전 · 시스템 모델은 언로드한 뒤에만 지운다. 학습이 돌면 그 버전 줄은 건드리지 않는다.
"""

import asyncio
import contextlib
import shutil
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import delete, exists, select
from sqlalchemy.ext.asyncio import AsyncSession

from tada.system import base_models, embedded_models, serving, tokenizers
from tada.system import datasets as datasets_service
from tada.system import training as training_service
from tada.system.config import Settings
from tada.system.db import any_id
from tada.system.exceptions import ConflictError, NotFoundError
from tada.system.models import (
    Dataset,
    HelperRun,
    HelperRunKind,
    HelperRunStatus,
    Job,
    JobStatus,
    ModelEval,
    ModelEvalStatus,
    TrainedModel,
    TrainingStatus,
)

# 받다 만 파일(.part)을 멈춘 것으로 볼 시간(초). 받는 중인 파일은 계속 바뀌므로 그보다 오래 그대로면 멈춘 것이다.
PART_STALE_S = 3600

# 멈춘 시간을 시간 단위로 보인다
SECONDS_PER_HOUR = 3600

# 도는 학습: 이 데이터셋의 체크포인트 · 폴더는 정리하지 않는다(학습 프로세스가 쓰는 중)
ACTIVE_STATUSES = (TrainingStatus.QUEUED, TrainingStatus.RUNNING)

# 데이터셋에 기다리거나 도는 작업이 있으면 그 데이터셋의 폴더도 건드리지 않는다
# (버전 기록이 생기기 전인 메모리 확인 · 설정 찾기도 작업 폴더를 쓴다)
ACTIVE_JOB_STATUSES = (JobStatus.QUEUED, JobStatus.RUNNING)

# 줄의 출처
SOURCE_TRAINED = "trained"
SOURCE_BASE = "base"
SOURCE_TOKENIZER = "tokenizer"

# 베이스 모델 · 토크나이저의 상태: 받아 둠(storage)
STATE_READY = "ready"

BASE_USE = "학습 베이스"
TOKENIZER_USE = "길이 세기"

TRAINING_BUSY_MESSAGE = "학습이 도는 동안은 이 데이터셋의 버전을 지우거나 바꿀 수 없습니다."
LOADED_VERSION_MESSAGE = "로드된 버전입니다. 언로드한 뒤 지울 수 있습니다."
BUILTIN_NOT_FOUND_MESSAGE = "내장 모델을 찾을 수 없습니다."
BUILTIN_RUNNING_MESSAGE = "로드된 모델입니다. 설정 › 시스템 모델에서 언로드한 뒤 지울 수 있습니다."
BASE_TRAINING_MESSAGE = "학습이 도는 동안은 베이스 모델을 지울 수 없습니다."
TOKENIZER_NOT_FOUND_MESSAGE = "토크나이저를 찾을 수 없습니다."
HAS_CHILDREN_MESSAGE = (
    "이어 학습한 자식 버전이 있는 버전은 지울 수 없습니다. 자식 버전을 먼저 지우세요."
)
NO_MODELS_MESSAGE = "이 데이터셋에는 학습한 버전이 없습니다."
LOADED_MODEL_MESSAGE = "로드된 버전이 있습니다. 언로드한 뒤 지울 수 있습니다."
OUTSIDE_CHILDREN_MESSAGE = "다른 데이터셋에서 이 모델의 버전을 이어 학습한 버전이 있어 기록을 지울 수 없습니다. 그 버전을 먼저 지우세요."

# 그래프 뿌리(베이스 모델)의 출처: 기본 베이스 모델 · 그 밖(허깅페이스에서 받은 모델)
ROOT_DEFAULT = "default"
ROOT_OTHER = "other"


@dataclass
class ModelUse:
    """모델을 쓰는 곳 하나."""

    # 모듈 이름(예: classification). 모든 모듈이 같이 쓰는 연결이면 None
    module: str | None

    # 쓰는 일: 학습한 버전 · 학습 베이스 · 길이 세기 …
    role: str


@dataclass
class ModelEntry:
    """목록의 한 줄: 모델 하나."""

    # 줄 열쇠: trained:<데이터셋> · base:<저장소> · tokenizer:<폴더>
    key: str

    # 출처: trained(학습한 모델) · base(학습 베이스 모델) · tokenizer
    # 시스템 모델(설정 › 시스템 모델)은 목록에 넣지 않는다: 받기 · 로드 · 지우기를 설정에서 한다
    source: str

    # 보일 이름: 데이터셋 이름 · 허깅페이스 저장소
    name: str

    # 학습한 모델의 모듈과 데이터셋. 아니면 None
    module: str | None
    dataset_id: int | None

    # 쓰는 곳
    uses: list[ModelUse]

    # 이 PC에서 차지하는 크기(바이트)
    size_bytes: int

    # 마지막으로 바뀐 때(학습이 끝난 때 · 파일을 받은 때). 모르면 None
    last_at: datetime | None

    # 학습한 모델: 버전 수 · 가장 좋은 버전 · 그 점수 · 학습이 도는지
    versions: int = 0
    best_number: int | None = None
    best_score: float | None = None
    running: bool = False

    # 베이스 모델 · 토크나이저: 상태 · 저장소 · 커밋 · 폴더 · 파일 수 · 크기
    state: str = ""
    repo: str | None = None
    revision: str | None = None
    folder: str | None = None
    file_count: int = 0
    total_bytes: int = 0


@dataclass
class ModelCatalog:
    """모델 목록과 합계."""

    # 줄들: 학습한 모델(최근 학습 순) → 베이스 모델 → 토크나이저
    entries: list[ModelEntry]

    # 모두 더한 크기 · storage 디스크의 여유 · 정리하면 비울 수 있는 크기(바이트)
    total_bytes: int
    free_bytes: int
    cleanable_bytes: int


@dataclass
class TrainedVersion:
    """학습한 모델의 버전 하나(자세히)."""

    model: TrainedModel

    # 파일 크기(바이트). 파일을 지웠으면 0
    size_bytes: int

    # 데이터셋에서 점수가 가장 좋은 버전인지
    is_best: bool


@dataclass
class TrainedLine:
    """데이터셋 하나의 버전 줄(자세히)."""

    dataset: Dataset

    # 버전들, 새것부터
    versions: list[TrainedVersion]

    # 체크포인트를 남길 버전 수(이 데이터셋에 정한 수, 없으면 지난번 값)
    keep_files: int


@dataclass
class KeepPlan:
    """남길 체크포인트 수를 count로 두면 남는 것 · 지우는 것."""

    dataset_id: int

    # 볼 수 · 지금 이 데이터셋에 정해 둔 수
    count: int
    saved: int

    # 체크포인트가 남는 버전(남기는 차례: 점수 높은 버전부터) · 수 밖이지만 로드되어 남기는 버전
    keep: list[TrainedVersion]
    held: list[TrainedVersion]

    # 체크포인트를 지우는 버전(새것부터)
    remove: list[TrainedVersion]

    # 학습이 기다리거나 도는 중이라 지금은 지우지 않고 학습이 끝날 때 지우는지
    deferred: bool


@dataclass
class KeepResult:
    """남길 체크포인트 수를 바꾼 결과."""

    count: int

    # 체크포인트를 지운 버전 번호 · 비운 바이트(학습 중이면 비어 있다)
    removed: list[int]
    freed_bytes: int

    # 학습이 끝날 때 지우는지
    deferred: bool


@dataclass
class GraphVersion:
    """그래프의 버전 하나."""

    model: TrainedModel

    # 데이터셋 이름
    dataset_name: str

    # 파일 크기(바이트). 파일을 지웠으면 0
    size_bytes: int

    # 데이터셋에서 점수가 가장 좋은 버전인지
    is_best: bool


@dataclass
class GraphRoot:
    """베이스 모델(나무) 하나: 버전들의 바탕 모델."""

    # 바탕 모델 이름(예: beomi/kcbert-large)
    name: str

    # 출처: default(기본 베이스 모델) · other
    source: str


@dataclass
class ModelGraph:
    """버전 그래프."""

    # 베이스 모델들, 가장 먼저 쓴 것부터
    roots: list[GraphRoot]

    # 버전들, 만든 차례대로
    versions: list[GraphVersion]

    # 학습이 기다리거나 도는 데이터셋(그 버전들은 바꾸거나 지우지 않는다)
    busy_dataset_ids: list[int]


@dataclass
class CleanupItem:
    """정리할 수 있는 것 하나."""

    # 열쇠: version:<모델 번호> · folder:<storage 안 경로> · part:<storage 안 경로>
    key: str

    # 보일 이름과 까닭
    name: str
    why: str

    # 비울 크기(바이트)
    size_bytes: int

    # 지울 자리. 버전이면 그 모델 기록도 함께 고친다
    path: Path
    model_id: int | None = None


@dataclass
class CleanupGroup:
    """까닭이 같은 정리 묶음."""

    # 묶음 열쇠: versions · folders · parts
    key: str
    title: str
    items: list[CleanupItem] = field(default_factory=list)


@dataclass
class CleanupPlan:
    """정리할 수 있는 것과 지우지 않는 것."""

    groups: list[CleanupGroup]

    # 지우지 않는 것: (이름, 까닭)
    protected: list[tuple[str, str]]

    @property
    def items(self) -> list[CleanupItem]:
        """묶음을 펼친 모든 것."""
        return [item for group in self.groups for item in group.items]


@dataclass
class CleanupResult:
    """정리한 결과."""

    # 지운 것 수 · 비운 크기(바이트) · 고른 것 가운데 이미 정리할 것이 아니어서 건너뛴 수
    removed: int
    freed_bytes: int
    skipped: int


async def list_catalog(db: AsyncSession, *, settings: Settings) -> ModelCatalog:
    """이 PC의 모델 목록과 합계."""
    entries = [
        *await _trained_entries(db, settings=settings),
        *_base_entries(settings),
        *_tokenizer_entries(settings),
    ]
    plan = await cleanup_plan(db, settings=settings)
    return ModelCatalog(
        entries=entries,
        total_bytes=sum(entry.size_bytes for entry in entries),
        free_bytes=_free_bytes(settings.storage_path),
        cleanable_bytes=sum(item.size_bytes for item in plan.items),
    )


async def trained_line(db: AsyncSession, *, settings: Settings, dataset_id: int) -> TrainedLine:
    """데이터셋 하나의 버전 줄. 데이터셋이 없으면 NotFoundError."""
    dataset = await datasets_service.get_dataset(db, dataset_id=dataset_id)
    models = list(
        await db.scalars(
            select(TrainedModel)
            .where(TrainedModel.dataset_id == dataset_id)
            .order_by(TrainedModel.number.desc(), TrainedModel.id.desc())
            # 같은 세션에서 바꾼 뒤에 읽어도 지금 값이 보이게
            .execution_options(populate_existing=True)
        )
    )
    best = _best_number(models)
    versions = [
        TrainedVersion(
            model=model,
            size_bytes=_model_bytes(settings, model),
            is_best=best is not None and model.number == best,
        )
        for model in models
    ]
    keep_files = await training_service.get_keep_files(db, dataset_id=dataset_id)
    return TrainedLine(dataset=dataset, versions=versions, keep_files=keep_files)


EVALUATING = (ModelEvalStatus.QUEUED.value, ModelEvalStatus.RUNNING.value)
EVALUATING_MESSAGE = "평가가 대기 중이거나 진행 중입니다. 평가가 끝나면 지울 수 있습니다."


async def _evaluating_ids(db: AsyncSession) -> set[int]:
    return set(
        await db.scalars(
            select(ModelEval.model_id).where(
                ModelEval.status.in_(EVALUATING), ModelEval.model_id.is_not(None)
            )
        )
    )


async def prune_checkpoints(db: AsyncSession, *, settings: Settings, dataset_id: int) -> None:
    """학습 종료 시 보관 수를 다시 읽고, 로드 중이거나 평가할 버전은 제외한다."""
    await datasets_service.get_dataset(db, dataset_id=dataset_id, for_update=True)
    count = await training_service.get_keep_files(db, dataset_id=dataset_id)
    models = await training_service.list_models(db, dataset_id=dataset_id)
    keep = {model.id for model in training_service.files_to_keep(models, count=count)}
    keep |= await serving.loaded_model_ids(db)
    keep |= await _evaluating_ids(db)
    for model in models:
        if model.id in keep or model.folder is None or model.status in ACTIVE_STATUSES:
            continue
        folder = training_service.model_folder(settings, dataset_id=dataset_id, number=model.number)
        # 정리 실패가 학습 성패를 바꾸지 않게 한다. 실제 남은 파일은 나중에 다시 정리할 수 있다.
        await asyncio.to_thread(shutil.rmtree, folder, ignore_errors=True)
        if not folder.exists():
            model.folder = None
    await db.commit()


async def keep_plan(
    db: AsyncSession, *, settings: Settings, dataset_id: int, count: int | None = None
) -> KeepPlan:
    """남길 체크포인트 수를 count(없으면 지금 정한 수)로 두면 남는 버전 · 지우는 버전.

    데이터셋이 없으면 NotFoundError, 수가 범위 밖이면 InvalidInputError.
    """
    await datasets_service.get_dataset(db, dataset_id=dataset_id)
    saved = await training_service.get_keep_files(db, dataset_id=dataset_id)
    count = saved if count is None else count
    training_service.check_keep_files(count)
    models = list(
        await db.scalars(
            select(TrainedModel)
            .where(TrainedModel.dataset_id == dataset_id)
            .order_by(TrainedModel.number.desc(), TrainedModel.id.desc())
        )
    )
    best = _best_number(models)

    def version(model: TrainedModel) -> TrainedVersion:
        return TrainedVersion(
            model=model, size_bytes=_model_bytes(settings, model), is_best=model.number == best
        )

    kept = training_service.files_to_keep(models, count=count)
    kept_ids = {model.id for model in kept}
    loaded = await serving.loaded_model_ids(db) | await _evaluating_ids(db)
    # 수 밖의 체크포인트: 로드된 버전은 모델 서버가 쓰는 중이라 남기고(학습이 끝날 때 · 정리 화면과 같다) 나머지는 지운다
    beyond = [model for model in models if model.folder is not None and model.id not in kept_ids]
    return KeepPlan(
        dataset_id=dataset_id,
        count=count,
        saved=saved,
        keep=[version(model) for model in kept],
        held=[version(model) for model in beyond if model.id in loaded],
        remove=[version(model) for model in beyond if model.id not in loaded],
        deferred=await training_active(db, dataset_id=dataset_id),
    )


async def set_keep_files(
    db: AsyncSession, *, settings: Settings, dataset_id: int, count: int
) -> KeepResult:
    """데이터셋의 남길 체크포인트 수를 바꾸고 수 밖의 체크포인트를 바로 지운다(기록 · 점수 · 예측은 남는다). 커밋한다.

    학습이 기다리거나 도는 중이면 수만 바꾸고 학습이 끝날 때 지운다(학습이 앞 버전과 견주는 동안 버전을 건드리지 않게).
    데이터셋이 없으면 NotFoundError, 수가 범위 밖이면 InvalidInputError.
    """
    await datasets_service.get_dataset(db, dataset_id=dataset_id, for_update=True)
    plan = await keep_plan(db, settings=settings, dataset_id=dataset_id, count=count)
    await training_service.remember_keep_files(db, count=count, dataset_id=dataset_id)
    removed: list[int] = []
    freed = 0
    if not plan.deferred:
        for item in plan.remove:
            freed += _remove_version_folder(settings, item.model)
            item.model.folder = None
            removed.append(item.model.number)
    await db.commit()
    return KeepResult(count=count, removed=removed, freed_bytes=freed, deferred=plan.deferred)


async def cleanup_plan(db: AsyncSession, *, settings: Settings) -> CleanupPlan:
    """정리할 수 있는 것(까닭별 묶음)과 지우지 않는 것."""
    rows = list(
        await db.execute(
            select(TrainedModel, Dataset.name, Dataset.kept_model_files)
            .join(Dataset, Dataset.id == TrainedModel.dataset_id)
            .order_by(TrainedModel.dataset_id, TrainedModel.number.desc())
        )
    )
    # 데이터셋마다 정한 남길 수, 정한 적 없으면 지난번 값
    default_count = await training_service.get_keep_files(db)
    by_dataset: dict[int, list[TrainedModel]] = {}
    names: dict[int, str] = {}
    keep_counts: dict[int, int] = {}
    for model, name, own in rows:
        by_dataset.setdefault(model.dataset_id, []).append(model)
        names[model.dataset_id] = name
        keep_counts[model.dataset_id] = (
            own if training_service.is_keep_files(own) else default_count
        )
    busy = {
        dataset_id
        for dataset_id, models in by_dataset.items()
        if any(model.status in ACTIVE_STATUSES for model in models)
    } | await _datasets_with_active_jobs(db)

    versions = CleanupGroup(key="versions", title="남길 수를 넘은 버전")
    protected: list[tuple[str, str]] = []
    loaded = await serving.loaded_model_ids(db)
    evaluating = await _evaluating_ids(db)
    for dataset_id, models in by_dataset.items():
        # 데이터셋에 정한 남길 버전 수만큼(점수 높은 버전부터)은 학습이 끝날 때처럼 남긴다
        keep_count = keep_counts[dataset_id]
        kept = training_service.files_to_keep(models, count=keep_count)
        rank = {model.id: index + 1 for index, model in enumerate(kept)}
        for model in models:
            label = f"{names[dataset_id]} #{model.number}"
            if model.folder is None:
                continue
            if model.id in loaded:
                protected.append((label, "로드됨"))
                continue
            if model.id in evaluating:
                protected.append((label, "평가 중"))
                continue
            if model.id in rank:
                protected.append((label, f"남길 버전 {rank[model.id]}/{keep_count}"))
                continue
            if dataset_id in busy:
                protected.append((label, "학습 중"))
                continue
            why = f"남길 버전 {keep_count}개 밖"
            versions.items.append(
                CleanupItem(
                    key=f"version:{model.id}",
                    name=label,
                    why=why,
                    size_bytes=_model_bytes(settings, model),
                    path=training_service.model_folder(
                        settings, dataset_id=dataset_id, number=model.number
                    ),
                    model_id=model.id,
                )
            )

    folders = CleanupGroup(key="folders", title="학습이 남긴 폴더")
    folders.items = await _leftover_folders(db, settings=settings, by_dataset=by_dataset, busy=busy)
    parts = CleanupGroup(key="parts", title="받다 멈춘 파일")
    parts.items = _stale_parts(settings)

    groups = [group for group in (versions, folders, parts) if group.items]
    return CleanupPlan(groups=groups, protected=protected)


async def clean(db: AsyncSession, *, settings: Settings, keys: list[str]) -> CleanupResult:
    """고른 것을 지운다. 그사이 정리할 것이 아니게 된 열쇠(남길 수 안에 듦 · 로드됨 · 학습이 시작됨)는 건너뛴다. 커밋한다."""
    wanted = set(keys)
    # 버전 정리와 평가 등록은 같은 데이터셋 잠금을 같은 순서로 얻는다.
    version_ids = [
        int(key[8:])
        for key in wanted
        if key.startswith("version:")
        and key[8:].isdecimal()
        and len(key[8:]) <= 19
        and int(key[8:]) < 2**63
    ]
    if version_ids:
        affected = select(TrainedModel.dataset_id).where(TrainedModel.id == any_id(version_ids))
        await db.execute(
            select(Dataset.id)
            .where(Dataset.id.in_(affected))
            .order_by(Dataset.id)
            .with_for_update()
        )
    plan = await cleanup_plan(db, settings=settings)
    chosen = [item for item in plan.items if item.key in wanted]
    freed = 0
    removed = 0
    for item in chosen:
        if item.path.is_dir():
            shutil.rmtree(item.path, ignore_errors=True)
        elif item.path.exists():
            item.path.unlink(missing_ok=True)
        if item.path.exists():
            continue
        removed += 1
        freed += item.size_bytes
        if item.model_id is not None:
            model = await db.get(TrainedModel, item.model_id)
            if model is not None:
                model.folder = None
    await db.commit()
    return CleanupResult(removed=removed, freed_bytes=freed, skipped=len(wanted) - removed)


# ---------- 하나씩 바꾸기 · 지우기 ----------


async def delete_version_files(
    db: AsyncSession, *, settings: Settings, dataset_id: int, number: int
) -> int:
    """버전의 모델 파일만 지운다(기록 · 점수 · 예측은 남아 버전은 그래프에 그대로 있다). 비운 바이트.

    데이터셋 · 버전이 없으면 NotFoundError, 학습 중이거나 로드된 버전이면 ConflictError. 이미 지웠으면 0.
    """
    model = await _removable_version(db, dataset_id=dataset_id, number=number)
    freed = _remove_version_folder(settings, model)
    model.folder = None
    await db.commit()
    return freed


async def delete_model_files(db: AsyncSession, *, settings: Settings, dataset_id: int) -> int:
    """데이터셋의 모든 버전의 모델 파일을 지운다(가장 좋은 버전도). 기록 · 점수 · 예측은 남는다. 비운 바이트.

    데이터셋 · 버전이 없으면 NotFoundError, 학습 중이거나 로드된 버전이 있으면 ConflictError.
    """
    models = await _removable_model(db, dataset_id=dataset_id)
    freed = _remove_dataset_folder(settings, dataset_id=dataset_id)
    for model in models:
        model.folder = None
    await db.commit()
    return freed


async def delete_model(db: AsyncSession, *, settings: Settings, dataset_id: int) -> int:
    """데이터셋의 모든 버전을 기록까지 지운다(점수 · 예측 · 파일, 버전 번호는 다시 쓰지 않는다). 비운 바이트.

    데이터셋 · 버전이 없으면 NotFoundError, 학습 중 · 로드된 버전 · 다른 데이터셋에서 이어 학습한 버전이 있으면 ConflictError.
    """
    models = await _removable_model(db, dataset_id=dataset_id)
    ids = [model.id for model in models]
    # 같은 데이터셋 안의 자식 버전은 함께 지우므로 다른 데이터셋의 자식만 막는다(남으면 부모가 비어 처음부터처럼 보인다)
    has_outside_children = await db.scalar(
        select(
            exists().where(TrainedModel.parent_id.in_(ids), TrainedModel.dataset_id != dataset_id)
        )
    )
    if has_outside_children:
        raise ConflictError(OUTSIDE_CHILDREN_MESSAGE)
    freed = _remove_dataset_folder(settings, dataset_id=dataset_id)
    # 모듈의 예측 표는 버전을 CASCADE로 참조한다. 시스템은 버전 줄만 지운다.
    await db.execute(delete(TrainedModel).where(TrainedModel.dataset_id == dataset_id))
    await db.commit()
    return freed


async def read_graph(db: AsyncSession, *, settings: Settings) -> ModelGraph:
    """모든 데이터셋의 버전과 베이스 모델(그래프 화면)."""
    rows = list(
        await db.execute(
            select(TrainedModel, Dataset.name)
            .join(Dataset, Dataset.id == TrainedModel.dataset_id)
            .order_by(TrainedModel.created_at, TrainedModel.id)
        )
    )
    by_dataset: dict[int, list[TrainedModel]] = {}
    for model, _name in rows:
        by_dataset.setdefault(model.dataset_id, []).append(model)
    best = {dataset_id: _best_number(models) for dataset_id, models in by_dataset.items()}
    versions = [
        GraphVersion(
            model=model,
            dataset_name=name,
            size_bytes=_model_bytes(settings, model),
            is_best=model.number == best[model.dataset_id],
        )
        for model, name in rows
    ]
    roots: list[GraphRoot] = []
    for version in versions:
        name = version.model.base_model
        if all(root.name != name for root in roots):
            source = ROOT_DEFAULT if name == training_service.BASE_MODEL_NAME else ROOT_OTHER
            roots.append(GraphRoot(name=name, source=source))
    busy = await _datasets_with_training_runs(db) | {
        model.dataset_id for model, _name in rows if model.status in ACTIVE_STATUSES
    }
    return ModelGraph(roots=roots, versions=versions, busy_dataset_ids=sorted(busy))


async def delete_version(
    db: AsyncSession, *, settings: Settings, dataset_id: int, number: int
) -> int:
    """버전 기록까지 지운다(점수 · 예측 · 파일, 번호는 다시 쓰지 않는다). 그래프 화면에서만 쓴다. 비운 바이트.

    데이터셋 · 버전이 없으면 NotFoundError, 학습 중 · 로드된 버전 · 이어 학습한 자식 버전이 있으면 ConflictError.
    """
    model = await _removable_version(db, dataset_id=dataset_id, number=number)
    has_children = await db.scalar(select(exists().where(TrainedModel.parent_id == model.id)))
    if has_children:
        raise ConflictError(HAS_CHILDREN_MESSAGE)
    freed = _remove_version_folder(settings, model)
    # 모듈의 예측 표는 버전을 CASCADE로 참조한다. 시스템은 버전 줄만 지운다.
    await db.execute(delete(TrainedModel).where(TrainedModel.id == model.id))
    await db.commit()
    return freed


async def delete_builtin(db: AsyncSession, *, settings: Settings, key: str) -> int:
    """storage에 받아 둔 시스템 모델 파일을 지운다(이 PC의 다른 폴더는 건드리지 않는다). 비운 바이트.

    없는 모델이면 NotFoundError, 로드되어 있으면 ConflictError. 학습 베이스 모델과 파일을 같이 쓰지 않아 학습과 상관없다.
    """
    model = embedded_models.CATALOG.get(key)
    if model is None:
        raise NotFoundError(BUILTIN_NOT_FOUND_MESSAGE)
    if embedded_models.is_running(model):
        raise ConflictError(BUILTIN_RUNNING_MESSAGE)
    return embedded_models.remove_downloaded(settings, model)


async def delete_base(db: AsyncSession, *, settings: Settings, name: str) -> int:
    """받은 학습 베이스 모델의 파일을 지운다. 비운 바이트.

    받지 않은 모델이면 NotFoundError, 학습이 도는 중이면 ConflictError(학습 프로세스가 그 파일을 읽는다).
    """
    if await training_active(db):
        raise ConflictError(BASE_TRAINING_MESSAGE)
    if await db.scalar(
        select(
            exists().where(
                ModelEval.status.in_(EVALUATING),
                ModelEval.model_id.is_(None),
                ModelEval.base_model == name,
            )
        )
    ):
        raise ConflictError(EVALUATING_MESSAGE)
    return base_models.remove(settings, name)


def delete_tokenizer(settings: Settings, *, name: str) -> int:
    """받은 토크나이저(storage/models/tokenizers/<소유자--이름>)를 지운다. 비운 바이트. 없으면 NotFoundError.

    받는 중인 파일(.part)은 받는 작업이 옮겨 넣으므로 건드리지 않는다. 지운 뒤 새로 세는 글은 글자 수로 어림한다.
    """
    root = settings.embedded_models_path / tokenizers.TOKENIZERS_DIR_NAME
    folder = root / name
    # 주소의 이름이 폴더 밖(.. 같은 것)을 가리키지 않게
    is_child = name not in {"", ".", ".."} and Path(name).name == name
    if not is_child or not folder.is_dir():
        raise NotFoundError(TOKENIZER_NOT_FOUND_MESSAGE)
    freed = 0
    for path in folder.rglob("*"):
        if path.is_file() and not path.name.endswith(embedded_models.PART_SUFFIX):
            freed += path.stat().st_size
            path.unlink(missing_ok=True)
    # 받는 중인 파일이 남아 있으면 폴더는 그대로 둔다
    with contextlib.suppress(OSError):
        folder.rmdir()
    tokenizers.load.cache_clear()
    return freed


async def _version(db: AsyncSession, *, dataset_id: int, number: int) -> TrainedModel:
    """바꿀 수 있는 버전. 데이터셋 · 버전이 없으면 NotFoundError, 학습이 돌면 ConflictError."""
    await datasets_service.get_dataset(db, dataset_id=dataset_id)
    model = await training_service.get_model(db, dataset_id=dataset_id, number=number)
    if await training_active(db, dataset_id=dataset_id):
        raise ConflictError(TRAINING_BUSY_MESSAGE)
    return model


async def _removable_version(db: AsyncSession, *, dataset_id: int, number: int) -> TrainedModel:
    """지울 수 있는 버전. _version에 더해 로드된 버전이면 ConflictError."""
    await datasets_service.get_dataset(db, dataset_id=dataset_id, for_update=True)
    model = await _version(db, dataset_id=dataset_id, number=number)
    if model.id in await _evaluating_ids(db):
        raise ConflictError(EVALUATING_MESSAGE)
    if model.id in await serving.loaded_model_ids(db):
        raise ConflictError(LOADED_VERSION_MESSAGE)
    return model


async def _removable_model(db: AsyncSession, *, dataset_id: int) -> list[TrainedModel]:
    """모두 지울 수 있는 데이터셋의 버전들. 데이터셋 · 버전이 없으면 NotFoundError, 학습 중 · 로드된 버전이 있으면 ConflictError."""
    await datasets_service.get_dataset(db, dataset_id=dataset_id, for_update=True)
    models = list(
        await db.scalars(select(TrainedModel).where(TrainedModel.dataset_id == dataset_id))
    )
    if not models:
        raise NotFoundError(NO_MODELS_MESSAGE)
    if await training_active(db, dataset_id=dataset_id):
        raise ConflictError(TRAINING_BUSY_MESSAGE)
    if {model.id for model in models} & await _evaluating_ids(db):
        raise ConflictError(EVALUATING_MESSAGE)
    loaded = await serving.loaded_model_ids(db)
    if any(model.id in loaded for model in models):
        raise ConflictError(LOADED_MODEL_MESSAGE)
    return models


def _remove_dataset_folder(settings: Settings, *, dataset_id: int) -> int:
    """데이터셋의 모델 폴더(모든 버전 · 학습이 남긴 폴더)를 지운다. 비운 바이트."""
    folder = settings.embedded_models_path / training_service.TRAINED_DIR_NAME / str(dataset_id)
    freed = embedded_models.folder_bytes(folder)
    training_service.remove_dataset_models(settings, dataset_id=dataset_id)
    if folder.exists():
        raise ConflictError("모델 폴더를 지우지 못했습니다. 파일 권한을 확인하세요.")
    return freed


def _remove_version_folder(settings: Settings, model: TrainedModel) -> int:
    """버전 폴더(모델 파일 · 학습 설정)를 지운다. 비운 바이트."""
    folder = training_service.model_folder(
        settings, dataset_id=model.dataset_id, number=model.number
    )
    freed = embedded_models.folder_bytes(folder)
    shutil.rmtree(folder, ignore_errors=True)
    if folder.exists():
        raise ConflictError("모델 폴더를 지우지 못했습니다. 파일 권한을 확인하세요.")
    return freed


async def training_active(db: AsyncSession, *, dataset_id: int | None = None) -> bool:
    """학습이 기다리거나 도는지: 학습 에이전트 실행 · 대기하거나 학습 중인 버전. 데이터셋을 주지 않으면 어느 데이터셋이든.

    버전 기록이 생기기 전(메모리 확인 · 설정 찾기)에도 실행은 돈다. 학습은 앞 버전의 점수 · 예측과 견주므로 그동안 버전을 건드리지 않는다.
    """
    run_where = [
        HelperRun.kind == HelperRunKind.TRAINING,
        HelperRun.status == HelperRunStatus.RUNNING,
    ]
    model_where = [TrainedModel.status.in_(ACTIVE_STATUSES)]
    if dataset_id is not None:
        run_where.append(HelperRun.dataset_id == dataset_id)
        model_where.append(TrainedModel.dataset_id == dataset_id)
    running = await db.scalar(select(exists().where(*run_where)))
    training = await db.scalar(select(exists().where(*model_where)))
    return bool(running or training)


# ---------- 줄 만들기 ----------


async def _trained_entries(db: AsyncSession, *, settings: Settings) -> list[ModelEntry]:
    rows = list(
        await db.execute(
            select(TrainedModel, Dataset.name)
            .join(Dataset, Dataset.id == TrainedModel.dataset_id)
            .order_by(TrainedModel.dataset_id, TrainedModel.number.desc())
        )
    )
    grouped: dict[int, tuple[str, list[TrainedModel]]] = {}
    for model, name in rows:
        grouped.setdefault(model.dataset_id, (name, []))[1].append(model)
    training_runs = await _datasets_with_training_runs(db)
    entries = []
    for dataset_id, (name, models) in grouped.items():
        best = training_service.best_of(models)
        finished = [model.finished_at or model.created_at for model in models]
        module = models[0].module
        uses = [ModelUse(module=module, role="학습한 버전")]
        entries.append(
            ModelEntry(
                key=f"{SOURCE_TRAINED}:{dataset_id}",
                source=SOURCE_TRAINED,
                name=name,
                module=module,
                dataset_id=dataset_id,
                uses=uses,
                size_bytes=sum(_model_bytes(settings, model) for model in models),
                last_at=max(finished) if finished else None,
                versions=len(models),
                best_number=best.number if best is not None else None,
                best_score=best.score if best is not None else None,
                running=dataset_id in training_runs
                or any(model.status in ACTIVE_STATUSES for model in models),
            )
        )
    # 최근에 학습한 데이터셋부터(같으면 데이터셋 번호 순)
    entries.sort(
        key=lambda entry: (
            -(entry.last_at.timestamp() if entry.last_at else 0),
            entry.dataset_id or 0,
        )
    )
    return entries


def _base_entries(settings: Settings) -> list[ModelEntry]:
    entries = []
    for model in base_models.downloaded_base_models(settings):
        assert model.folder is not None
        files = [
            path
            for path in model.folder.rglob("*")
            if path.is_file() and path.name != base_models.MANIFEST_NAME
        ]
        size = embedded_models.folder_bytes(model.folder)
        manifest = model.folder / base_models.MANIFEST_NAME
        entries.append(
            ModelEntry(
                key=f"{SOURCE_BASE}:{model.name}",
                source=SOURCE_BASE,
                name=model.name,
                module=None,
                dataset_id=None,
                uses=[ModelUse(module=None, role=BASE_USE)],
                size_bytes=size,
                last_at=datetime.fromtimestamp(manifest.stat().st_mtime, tz=UTC),
                state=STATE_READY,
                repo=model.name,
                revision=model.revision,
                folder=str(model.folder),
                file_count=len(files),
                total_bytes=size,
            )
        )
    return entries


def _tokenizer_entries(settings: Settings) -> list[ModelEntry]:
    root = settings.embedded_models_path / tokenizers.TOKENIZERS_DIR_NAME
    if not root.is_dir():
        return []
    entries = []
    for folder in sorted(item for item in root.iterdir() if item.is_dir()):
        files = [path for path in folder.rglob("*") if path.is_file()]
        if not files:
            continue
        stamp = max(path.stat().st_mtime for path in files)
        entries.append(
            ModelEntry(
                key=f"{SOURCE_TOKENIZER}:{folder.name}",
                source=SOURCE_TOKENIZER,
                name=folder.name.replace("--", "/"),
                module=None,
                dataset_id=None,
                uses=[ModelUse(module=None, role=TOKENIZER_USE)],
                size_bytes=sum(path.stat().st_size for path in files),
                last_at=datetime.fromtimestamp(stamp).astimezone(),
                state=STATE_READY,
                folder=str(folder),
                file_count=len(files),
            )
        )
    return entries


# ---------- 정리 후보 ----------


async def _leftover_folders(
    db: AsyncSession,
    *,
    settings: Settings,
    by_dataset: dict[int, list[TrainedModel]],
    busy: set[int],
) -> list[CleanupItem]:
    """학습한 모델 폴더 가운데 기록이 가리키지 않는 것: 지운 데이터셋 · 기록이 없거나 체크포인트를 지운 버전 · 버전 밖의 폴더."""
    root = settings.embedded_models_path / training_service.TRAINED_DIR_NAME
    if not root.is_dir():
        return []
    folder_ids = [
        int(item.name) for item in root.iterdir() if item.is_dir() and item.name.isdigit()
    ]
    alive = (
        set(await db.scalars(select(Dataset.id).where(Dataset.id.in_(folder_ids))))
        if folder_ids
        else set()
    )
    items = []
    for dataset_dir in sorted(item for item in root.iterdir() if item.is_dir()):
        if not dataset_dir.name.isdigit():
            continue
        dataset_id = int(dataset_dir.name)
        if dataset_id not in alive:
            items.append(
                _folder_item(settings, dataset_dir, f"데이터셋 {dataset_id}", "지운 데이터셋")
            )
            continue
        if dataset_id in busy:
            continue
        kept = {
            model.number for model in by_dataset.get(dataset_id, []) if model.folder is not None
        }
        for child in sorted(item for item in dataset_dir.iterdir() if item.is_dir()):
            is_kept_version = child.name.isdigit() and int(child.name) in kept
            if is_kept_version:
                continue
            why = "체크포인트를 지운 버전" if child.name.isdigit() else "학습 중간 폴더"
            items.append(
                _folder_item(settings, child, f"데이터셋 {dataset_id} · {child.name}", why)
            )
    return items


def _folder_item(settings: Settings, path: Path, name: str, why: str) -> CleanupItem:
    relative = path.relative_to(settings.storage_path)
    return CleanupItem(
        key=f"folder:{relative.as_posix()}",
        name=name,
        why=why,
        size_bytes=embedded_models.folder_bytes(path),
        path=path,
    )


def _stale_parts(settings: Settings) -> list[CleanupItem]:
    root = settings.embedded_models_path
    if not root.is_dir():
        return []
    now = time.time()
    items = []
    for path in sorted(root.rglob(f"*{embedded_models.PART_SUFFIX}")):
        if not path.is_file():
            continue
        stat = path.stat()
        idle = now - stat.st_mtime
        if idle < PART_STALE_S:
            continue
        relative = path.relative_to(settings.storage_path)
        items.append(
            CleanupItem(
                key=f"part:{relative.as_posix()}",
                name=relative.as_posix(),
                why=f"멈춘 지 {int(idle // SECONDS_PER_HOUR)}시간",
                size_bytes=stat.st_size,
                path=path,
            )
        )
    return items


# ---------- 작은 도움 ----------


async def _datasets_with_training_runs(db: AsyncSession) -> set[int]:
    """학습 에이전트가 도는 데이터셋 번호(버전 기록이 생기기 전인 메모리 확인 · 설정 찾기도)."""
    rows = await db.scalars(
        select(HelperRun.dataset_id).where(
            HelperRun.kind == HelperRunKind.TRAINING, HelperRun.status == HelperRunStatus.RUNNING
        )
    )
    return {int(dataset_id) for dataset_id in rows}


async def _datasets_with_active_jobs(db: AsyncSession) -> set[int]:
    """기다리거나 도는 작업이 있는 데이터셋 번호."""
    rows = await db.scalars(
        select(Job.dataset_id)
        .where(Job.status.in_(ACTIVE_JOB_STATUSES), Job.dataset_id.is_not(None))
        .distinct()
    )
    return {int(dataset_id) for dataset_id in rows}


def _best_number(models: list[TrainedModel]) -> int | None:
    """가장 좋은 버전 번호(training.best_of). 없으면 None."""
    best = training_service.best_of(models)
    return best.number if best is not None else None


def _model_bytes(settings: Settings, model: TrainedModel) -> int:
    if model.folder is None:
        return 0
    return embedded_models.folder_bytes(settings.storage_path / model.folder)


def _free_bytes(path: Path) -> int:
    try:
        return shutil.disk_usage(path).free
    except OSError:
        return 0
