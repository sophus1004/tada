"""평가 모듈의 업무 규칙: 데이터셋 요약 · 지우기 · 설정, 가져오기 시작.

데이터셋 목록(system_datasets)과 가져오기 기록(system_imports)은 시스템 층의 것이다. 평가 모듈은 그 데이터셋에
과제 · 실행 · 판정을 둔다. 같은 모듈 안에서 진단은 overview.py, 수를 세는 조건은 problems.py, 실행 · 검토 결정은
runs.py, 가져오기 실행은 importing.py, 분석은 analysis.py, 채점기 검증은 validation.py가 맡는다.
"""

from dataclasses import dataclass

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from tada.modules.evaluation import problems
from tada.modules.evaluation.models import (
    ANALYSIS_BUILDING_STATUSES,
    DEFAULT_HANDOFF_HIGH,
    DEFAULT_HANDOFF_LOW,
    Analysis,
    DatasetSettings,
    Reference,
    Run,
    Source,
    Task,
)
from tada.modules.evaluation.schemas import ImportCreate, SettingsUpdate
from tada.system import datasets as datasets_service
from tada.system import imports as imports_service
from tada.system import sources
from tada.system.db import flush_or_conflict
from tada.system.exceptions import ConflictError, InvalidInputError
from tada.system.models import IMPORTING_STATUSES, Dataset, Import

# 이 모듈의 이름. 데이터셋 목록의 module, 작업 대기열의 module, API 주소, 테이블 앞머리가 모두 이 이름이다.
MODULE_NAME = "evaluation"

ANALYZING_MESSAGE = "분석을 만드는 중입니다. 끝나거나 멈춘 뒤 지워 주세요."


@dataclass(frozen=True)
class DatasetSummary:
    """데이터셋 한 건과 그 개수 요약. 목록의 한 줄이 된다."""

    # 데이터셋 (시스템의 데이터셋 목록 한 줄)
    dataset: Dataset

    # 평가에 쓰는 과제 수 · 원본 실행 수 · 사람 정답이 있는 실행 수
    task_count: int
    run_count: int
    judged_count: int

    # 문제(규칙 표시 · 판정 전)가 남은 실행 수 · 평가에서 뺀 과제 수
    problem_count: int
    trash_count: int

    # 가져오기가 대기 중이거나 실행 중인지
    importing: bool


# ---------- 데이터셋 ----------


async def list_datasets(db: AsyncSession) -> list[DatasetSummary]:
    """평가 데이터셋 목록을 개수 요약과 함께 돌려준다. 최근에 바뀐 것부터(같으면 번호가 큰 것부터)."""
    datasets = await datasets_service.list_datasets(db, module=MODULE_NAME)
    return [await _summarize(db, dataset) for dataset in datasets]


async def get_dataset(db: AsyncSession, *, dataset_id: int) -> Dataset:
    """평가 데이터셋 하나. 없거나 다른 모듈의 데이터셋이면 NotFoundError."""
    return await datasets_service.get_dataset(db, dataset_id=dataset_id, module=MODULE_NAME)


async def get_dataset_summary(db: AsyncSession, *, dataset_id: int) -> DatasetSummary:
    """데이터셋 하나의 개수 요약. 없으면 NotFoundError."""
    dataset = await get_dataset(db, dataset_id=dataset_id)
    return await _summarize(db, dataset)


async def delete_dataset(db: AsyncSession, *, dataset_id: int) -> None:
    """데이터셋과 그 안의 과제 · 실행 · 판정 · 기록을 모두 지운다.

    없으면 NotFoundError, 분석을 만드는 중이면 ConflictError, 가져오는 중이면 ConflictError(시스템이 막는다).
    """
    await get_dataset(db, dataset_id=dataset_id)
    is_analyzing = await db.scalar(
        select(Analysis.id).where(
            Analysis.dataset_id == dataset_id, Analysis.status.in_(ANALYSIS_BUILDING_STATUSES)
        )
    )
    if is_analyzing:
        raise ConflictError(ANALYZING_MESSAGE)
    # 과제 · 실행 · 판정 · 기록은 데이터셋을 참조하는 외래 키(CASCADE)로 함께 지워진다.
    await datasets_service.delete_dataset(db, dataset_id=dataset_id, module=MODULE_NAME)
    await db.commit()


async def counts(db: AsyncSession, *, dataset_id: int) -> dict[str, int]:
    """대조할 학습 데이터 수 · 만든 실패 수 (데이터셋 머리)."""
    references = await db.scalar(
        select(func.count()).select_from(Reference).where(Reference.dataset_id == dataset_id)
    )
    synthetic = await db.scalar(
        select(func.count())
        .select_from(Run)
        .where(Run.dataset_id == dataset_id, Run.source == Source.SYNTHETIC.value)
    )
    return {"references": int(references or 0), "synthetic": int(synthetic or 0)}


# ---------- 가져오기 시작 ----------


async def create_import(db: AsyncSession, *, data: ImportCreate) -> Import:
    """가져오기를 대기열에 넣는다. 새 데이터셋이면 함께 만들고, 기록과 작업을 한 번에 저장한다.

    데이터셋이 없으면 NotFoundError, 새 이름이 겹치면 ConflictError,
    입력이 모자라면 InvalidInputError, 올린 파일이 없으면 NotFoundError.
    """
    has_dataset_id = data.dataset_id is not None
    has_new_name = data.new_dataset_name is not None
    if has_dataset_id == has_new_name:
        raise InvalidInputError("기존 데이터셋 번호와 새 데이터셋 이름 가운데 하나만 주세요.")
    source_name, options = await sources.describe_source(db, data=data)
    options |= {"mapping": data.mapping.model_dump(mode="json")}
    if data.dataset_id is not None:
        dataset = await get_dataset(db, dataset_id=data.dataset_id)
    else:
        dataset = await datasets_service.create_dataset(
            db, module=MODULE_NAME, name=str(data.new_dataset_name)
        )
    import_row = await imports_service.create_import(
        db,
        module=MODULE_NAME,
        dataset_id=dataset.id,
        source=data.source,
        source_name=source_name,
        options=options,
    )
    await db.commit()
    return await imports_service.get_import(db, import_id=import_row.id)


# ---------- 데이터셋 설정 ----------


async def find_settings(db: AsyncSession, *, dataset_id: int) -> DatasetSettings:
    """데이터셋 설정. 저장한 적이 없으면 기본값(세션에 넣지 않은 새 줄)."""
    found = await db.get(DatasetSettings, dataset_id)
    if found is not None:
        return found
    return DatasetSettings(
        dataset_id=dataset_id,
        handoff_low=DEFAULT_HANDOFF_LOW,
        handoff_high=DEFAULT_HANDOFF_HIGH,
    )


async def update_settings(
    db: AsyncSession, *, dataset_id: int, data: SettingsUpdate
) -> DatasetSettings:
    """데이터셋 설정을 고친다(사람에게 넘길 범위). 데이터를 바꾸지 않아 데이터셋 수정 시각은 그대로다.

    데이터셋이 없으면 NotFoundError.
    """
    await get_dataset(db, dataset_id=dataset_id)
    settings = await db.get(DatasetSettings, dataset_id)
    if settings is None:
        settings = DatasetSettings(dataset_id=dataset_id)
        db.add(settings)
    settings.handoff_low = data.handoff_low
    settings.handoff_high = data.handoff_high
    await flush_or_conflict(db, message="설정을 저장하지 못했습니다. 다시 해 주세요.")
    await db.commit()
    return settings


# ---------- 안에서만 쓰는 함수 ----------


async def _summarize(db: AsyncSession, dataset: Dataset) -> DatasetSummary:
    """데이터셋 하나의 과제 · 실행 · 정답 · 문제 · 뺀 과제 수와 가져오는 중인지."""
    dataset_id = dataset.id
    task_count = await problems.count(db, problems.active_tasks(dataset_id))
    trash_count = await problems.count(
        db,
        select(Task.id).where(
            Task.dataset_id == dataset_id,
            Task.trashed_at.is_not(None),
            Task.source == Source.ORIGINAL.value,
        ),
    )
    run_count = await problems.count(db, problems.active_runs(dataset_id))
    judged = await problems.count(db, problems.judged_runs(dataset_id))
    problem_count = await problems.count(db, problems.problem_runs(dataset_id))
    importing = await db.scalar(
        select(Import.id)
        .where(Import.dataset_id == dataset_id, Import.status.in_(IMPORTING_STATUSES))
        .limit(1)
    )
    return DatasetSummary(
        dataset=dataset,
        task_count=task_count,
        run_count=run_count,
        judged_count=judged,
        problem_count=problem_count,
        trash_count=trash_count,
        importing=importing is not None,
    )
