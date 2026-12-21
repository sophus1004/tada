"""평가 모듈 API (/api/v1/evaluation). 요청을 받아 service에 넘기고, 결과를 응답 모양으로 바꿔 돌려준다.

파일 올리기 · 허깅페이스 미리 보기 · 데이터셋 목록 · 가져오기 기록 · 작업 · 내려받기는 시스템 API가 맡는다.
도메인 예외는 잡지 않는다. api/error_handlers.py가 상태 코드로 바꾼다.
"""

from typing import Annotated

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from tada.modules.evaluation import analysis as analysis_service
from tada.modules.evaluation import examples as examples_service
from tada.modules.evaluation import exporting as exporting_service
from tada.modules.evaluation import helper as helper_agent
from tada.modules.evaluation import mapping as mapping_service
from tada.modules.evaluation import overview as overview_service
from tada.modules.evaluation import runs as runs_service
from tada.modules.evaluation import service as evaluation_service
from tada.modules.evaluation import validation as validation_service
from tada.modules.evaluation.rules import CheckKey
from tada.modules.evaluation.schemas import (
    AnalysisRead,
    AnalysisStateRead,
    ChangedRead,
    ChangeRead,
    DatasetRead,
    DatasetSummaryRead,
    ExportCreate,
    ExportPreviewRead,
    FieldMappingRead,
    HelperPermission,
    HelperStateRead,
    HelperUndo,
    HelperUndoRead,
    ImportCreate,
    MappingSuggestCreate,
    OverviewRead,
    ProblemFilter,
    ReviewQueueRead,
    RunDecisionRead,
    RunPageRead,
    RunRead,
    RunSourceFilter,
    RunStatusFilter,
    SettingsRead,
    SettingsUpdate,
    TaskBulkUpdate,
    TaskDecisionCreate,
    TaskDecisionRead,
    TaskRead,
    ValidationRead,
    VerdictCreate,
)
from tada.system import helper as helper_service
from tada.system.db import get_db
from tada.system.schemas import (
    ExampleRead,
    ExportRead,
    HelperFixCreate,
    HelperLeftItemRead,
    HelperLeftRead,
    HelperRunRead,
    ImportRead,
)

router = APIRouter(prefix=f"/{evaluation_service.MODULE_NAME}", tags=["평가"])

# 실행 목록 한 쪽의 기본 크기
DEFAULT_PAGE_SIZE = 50

# 검색어의 최대 길이
SEARCH_MAX_LENGTH = 200

Db = Annotated[AsyncSession, Depends(get_db)]


# ---------- 데이터셋 ----------


@router.get("/datasets")
async def list_datasets(db: Db) -> list[DatasetSummaryRead]:
    """평가 데이터셋 목록과 개수 · 채점기 지표. 최근에 바뀐 것부터."""
    summaries = await evaluation_service.list_datasets(db)
    return [await _dataset_summary_read(db, summary) for summary in summaries]


@router.get("/datasets/{dataset_id}")
async def get_dataset(dataset_id: int, db: Db) -> DatasetRead:
    """평가 데이터셋 하나."""
    summary = await evaluation_service.get_dataset_summary(db, dataset_id=dataset_id)
    settings = await evaluation_service.find_settings(db, dataset_id=dataset_id)
    counts = await evaluation_service.counts(db, dataset_id=dataset_id)
    return DatasetRead(
        **(await _dataset_summary_read(db, summary)).model_dump(),
        settings=SettingsRead.model_validate(settings),
        reference_count=counts["references"],
        synthetic_count=counts["synthetic"],
    )


@router.patch("/datasets/{dataset_id}/settings")
async def update_settings(dataset_id: int, data: SettingsUpdate, db: Db) -> SettingsRead:
    """데이터셋 설정 고치기(사람에게 넘길 확률 범위)."""
    settings = await evaluation_service.update_settings(db, dataset_id=dataset_id, data=data)
    return SettingsRead.model_validate(settings)


@router.delete("/datasets/{dataset_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_dataset(dataset_id: int, db: Db) -> None:
    """데이터셋 지우기(과제 · 실행 · 판정 · 기록까지). 가져오는 중 · 분석 중이면 409."""
    await evaluation_service.delete_dataset(db, dataset_id=dataset_id)


# ---------- 가져오기 ----------


@router.post("/mapping/suggest")
async def suggest_mapping(data: MappingSuggestCreate) -> FieldMappingRead:
    """필드 맞춤 짐작: 원본의 열 이름으로 실행 기록인지 학습 데이터인지와 칸을 고른다."""
    return mapping_service.suggest_mapping(data.columns)


@router.get("/examples")
async def list_examples(db: Db) -> list[ExampleRead]:
    """내장 예시 데이터 목록 (심은 문제 · 이미 넣었으면 그 데이터셋 번호)."""
    return await examples_service.list_examples(db)


@router.post("/examples/{key}", status_code=status.HTTP_201_CREATED)
async def install_example(key: str, db: Db) -> ImportRead:
    """내장 예시를 새 데이터셋으로 가져오기 시작. 없는 예시면 404, 이미 넣었으면 409."""
    import_row = await examples_service.install_example(db, key=key)
    return ImportRead.model_validate(import_row)


@router.post("/imports", status_code=status.HTTP_201_CREATED)
async def create_import(data: ImportCreate, db: Db) -> ImportRead:
    """가져오기 시작. 새 데이터셋이면 함께 만든다. 진행률은 /api/v1/jobs/{job_id}로 본다."""
    import_row = await evaluation_service.create_import(db, data=data)
    return ImportRead.model_validate(import_row)


# ---------- 진단 · 분석 · 검증 ----------


@router.get("/datasets/{dataset_id}/overview")
async def get_overview(dataset_id: int, db: Db) -> OverviewRead:
    """데이터셋 진단: 검사마다 수 · 비율 · 등급과 흐름의 지금 단계."""
    return await overview_service.get_overview(db, dataset_id=dataset_id)


@router.get("/datasets/{dataset_id}/analysis")
async def get_analysis(dataset_id: int, db: Db) -> AnalysisStateRead:
    """분석 상태: 다 만든 것 · 도는 것 · 분석 이후 바뀌었는지."""
    return _analysis_state_read(
        await analysis_service.get_analysis_state(db, dataset_id=dataset_id)
    )


@router.post("/datasets/{dataset_id}/analysis")
async def start_analysis(dataset_id: int, db: Db) -> AnalysisStateRead:
    """분석 만들기. 과제가 없거나 할 수 있는 일이 없으면 422, 이미 만드는 중이면 409."""
    return _analysis_state_read(await analysis_service.start_analysis(db, dataset_id=dataset_id))


@router.post("/datasets/{dataset_id}/analysis/cancel")
async def cancel_analysis(dataset_id: int, db: Db) -> AnalysisStateRead:
    """만드는 중인 분석 멈추기. 없으면 409."""
    return _analysis_state_read(await analysis_service.cancel_analysis(db, dataset_id=dataset_id))


@router.get("/datasets/{dataset_id}/validation")
async def get_validation(dataset_id: int, db: Db) -> ValidationRead:
    """채점기 검증: 사람과 일치 · 순서 뒤집힘 · 보정 · 사람끼리 일치 · 질문마다 · 혼동 표 · 넘기기 곡선."""
    return await validation_service.get_validation(db, dataset_id=dataset_id)


# ---------- 실행 · 과제 · 검토 ----------


@router.get("/datasets/{dataset_id}/runs")
async def list_runs(
    dataset_id: int,
    db: Db,
    run_status: Annotated[RunStatusFilter, Query(alias="status")] = "active",
    problem: ProblemFilter | None = None,
    source: RunSourceFilter = "original",
    q: Annotated[str | None, Query(max_length=SEARCH_MAX_LENGTH)] = None,
    limit: Annotated[int, Query(ge=1, le=runs_service.MAX_PAGE_SIZE)] = DEFAULT_PAGE_SIZE,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> RunPageRead:
    """실행 목록. 상태 · 문제(검사 이름 · any · none) · 출처 · 검색어(과제 글)로 거른다."""
    items, total = await runs_service.list_runs(
        db,
        dataset_id=dataset_id,
        status=run_status,
        problem=problem,
        source=source,
        q=q,
        limit=limit,
        offset=offset,
    )
    return RunPageRead(items=items, total=total, limit=limit, offset=offset)


@router.get("/runs/{run_id}")
async def get_run(run_id: int, db: Db) -> RunRead:
    """실행 한 건 (메시지 · 판정들 · 지금 정답 · 채점기 제안 · 남은 문제)."""
    return await runs_service.get_run(db, run_id=run_id)


@router.get("/tasks/{task_id}")
async def get_task(task_id: int, db: Db) -> TaskRead:
    """과제 한 건 (글 · 실행들 · 겹친 학습 글 · 같은 과제 짝 · 남은 문제)."""
    return await runs_service.get_task(db, task_id=task_id)


@router.get("/datasets/{dataset_id}/review")
async def get_review_queue(dataset_id: int, check: CheckKey, db: Db) -> ReviewQueueRead:
    """검토 큐: 한 검사의 문제가 남은 번호들(과제 검사면 과제 번호, 번호 순)과 전체 수."""
    unit, ids, total = await runs_service.review_queue(db, dataset_id=dataset_id, check=check)
    return ReviewQueueRead(check=check, unit=unit, ids=ids, total=total)  # type: ignore[arg-type]


@router.post("/runs/{run_id}/verdict")
async def decide_run(run_id: int, data: VerdictCreate, db: Db) -> RunDecisionRead:
    """사람 판정 하나(성공 · 실패와 틀린 단계 · 실패 유형). 만든 실패이거나 단계가 범위 밖이면 422."""
    run, change = await runs_service.decide_run(db, run_id=run_id, data=data)
    return RunDecisionRead(run=run, change=runs_service.change_read(change))


@router.post("/tasks/{task_id}/decide")
async def decide_task(task_id: int, data: TaskDecisionCreate, db: Db) -> TaskDecisionRead:
    """과제 결정 하나(평가에서 빼기 · 같은 과제 합치기 · 그대로 두기). 합칠 짝이 없으면 409."""
    task, change = await runs_service.decide_task(db, task_id=task_id, data=data)
    return TaskDecisionRead(task=task, change=runs_service.change_read(change))


@router.get("/datasets/{dataset_id}/changes")
async def list_changes(
    dataset_id: int,
    db: Db,
    limit: Annotated[int, Query(ge=1, le=runs_service.MAX_PAGE_SIZE)] = (
        runs_service.CHANGE_PAGE_SIZE
    ),
) -> list[ChangeRead]:
    """되돌리지 않은 결정 기록, 최근 것부터."""
    changes = await runs_service.list_changes(db, dataset_id=dataset_id, limit=limit)
    return [runs_service.change_read(change) for change in changes]


@router.post("/changes/{change_id}/undo")
async def undo_change(change_id: int, db: Db) -> ChangeRead:
    """결정 하나 되돌리기. 이미 되돌렸거나 그 뒤에 바뀌었으면 409."""
    return runs_service.change_read(await runs_service.undo_change(db, change_id=change_id))


@router.post("/datasets/{dataset_id}/tasks/bulk")
async def bulk_update_tasks(dataset_id: int, data: TaskBulkUpdate, db: Db) -> ChangedRead:
    """여러 과제를 평가에서 빼거나 되살린다."""
    return ChangedRead(
        changed=await runs_service.bulk_update_tasks(db, dataset_id=dataset_id, data=data)
    )


@router.delete("/datasets/{dataset_id}/trash")
async def empty_trash(dataset_id: int, db: Db) -> ChangedRead:
    """휴지통 비우기: 평가에서 뺀 과제(와 실행 · 판정)를 영구히 지운다. changed는 지운 과제 수."""
    return ChangedRead(changed=await runs_service.empty_trash(db, dataset_id=dataset_id))


# ---------- LLM 에이전트 ----------


@router.get("/datasets/{dataset_id}/helper")
async def get_helper(dataset_id: int, db: Db) -> HelperStateRead:
    """데이터셋의 가장 최근 에이전트 실행과 되돌린 카드 번호들. 데이터셋이 없으면 404."""
    await evaluation_service.get_dataset(db, dataset_id=dataset_id)
    run = await helper_service.latest_run(
        db, module=evaluation_service.MODULE_NAME, dataset_id=dataset_id
    )
    if run is None:
        return HelperStateRead(run=None, undone_events=[])
    undone = await helper_agent.undone_event_ids(db, run_id=run.id)
    return HelperStateRead(run=HelperRunRead.model_validate(run), undone_events=undone)


@router.post("/datasets/{dataset_id}/helper", status_code=status.HTTP_201_CREATED)
async def start_helper(dataset_id: int, db: Db) -> HelperRunRead:
    """에이전트 시작. 분석이 없거나 오래됐으면 먼저 다시 만든다. LLM이 없으면 422, 도는 중이면 409."""
    run = await helper_agent.start_helper(db, dataset_id=dataset_id)
    return HelperRunRead.model_validate(run)


@router.post("/helper/{run_id}/undo")
async def undo_helper(run_id: int, db: Db, data: HelperUndo | None = None) -> HelperUndoRead:
    """에이전트가 바꾼 것을 되돌린다(event_id가 있으면 그 카드만). 도는 중이면 409."""
    result = await helper_agent.undo_helper(
        db, run_id=run_id, event_id=data.event_id if data is not None else None
    )
    return HelperUndoRead(reverted=result.reverted, skipped=result.skipped)


@router.post("/helper/{run_id}/permission")
async def answer_helper_permission(run_id: int, data: HelperPermission, db: Db) -> HelperRunRead:
    """허락에 답한다 (실패 만들기). 기다리는 중이 아니면 409."""
    run = await helper_agent.answer_permission(db, run_id=run_id, approve=data.approve)
    return HelperRunRead.model_validate(run)


@router.get("/datasets/{dataset_id}/helper/left")
async def list_helper_left(dataset_id: int, db: Db) -> HelperLeftRead:
    """에이전트가 끝난 뒤 남은 것 (지금 진단으로 센다). 실행이 없으면 빈 목록. 데이터셋이 없으면 404."""
    items = await helper_agent.left_items(db, dataset_id=dataset_id)
    return HelperLeftRead(items=[HelperLeftItemRead(**vars(item)) for item in items])


@router.post("/datasets/{dataset_id}/helper/fix", status_code=status.HTTP_201_CREATED)
async def fix_helper(dataset_id: int, data: HelperFixCreate, db: Db) -> HelperRunRead:
    """AI로 고치기 (고른 남은 것 · 더할 수). LLM이 없거나 고칠 수 없는 것을 고르면 422, 도는 중이면 409."""
    run = await helper_agent.start_fix(db, dataset_id=dataset_id, keys=data.keys, adds=data.adds)
    return HelperRunRead.model_validate(run)


# ---------- 내보내기 ----------


@router.post("/datasets/{dataset_id}/exports/preview")
async def preview_export(dataset_id: int, data: ExportCreate, db: Db) -> ExportPreviewRead:
    """내보내기 미리 보기: 첫 줄 · 파일마다 줄 수 · 남은 심각 · 주의 · 막힘."""
    return await exporting_service.preview(db, dataset_id=dataset_id, data=data)


@router.post("/datasets/{dataset_id}/exports", status_code=status.HTTP_201_CREATED)
async def create_export(dataset_id: int, data: ExportCreate, db: Db) -> list[ExportRead]:
    """내보내기 시작(고른 모양마다 하나). 시험지에 심각이 남으면 409, 넣을 줄이 없으면 422."""
    exports = await exporting_service.create_exports(db, dataset_id=dataset_id, data=data)
    return [ExportRead.model_validate(export) for export in exports]


# ---------- 응답 모양으로 바꾸기 ----------


def _analysis_state_read(state: analysis_service.AnalysisState) -> AnalysisStateRead:
    return AnalysisStateRead(
        done=AnalysisRead.model_validate(state.done) if state.done else None,
        run=AnalysisRead.model_validate(state.run) if state.run else None,
        outdated=state.outdated,
    )


async def _dataset_summary_read(
    db: AsyncSession, summary: evaluation_service.DatasetSummary
) -> DatasetSummaryRead:
    """데이터셋과 개수 요약을 목록 한 줄로 바꾼다 (채점기 지표는 진단의 값)."""
    dataset = summary.dataset
    found = await overview_service.get_overview(db, dataset_id=dataset.id)
    rates = {check.key: check.rate for check in found.checks}
    return DatasetSummaryRead(
        id=dataset.id,
        name=dataset.name,
        description=dataset.description,
        task_count=summary.task_count,
        run_count=summary.run_count,
        judged_count=summary.judged_count,
        problem_count=summary.problem_count,
        trash_count=summary.trash_count,
        agreement=rates.get(CheckKey.AGREEMENT),
        order_flip=rates.get(CheckKey.ORDER_FLIP),
        importing=summary.importing,
        created_at=dataset.created_at,
        updated_at=dataset.updated_at,
    )
