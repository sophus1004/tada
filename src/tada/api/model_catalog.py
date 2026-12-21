"""모델 목록 API (/api/v1/models): 이 PC의 모델(학습한 모델 · 내장 모델 · 토크나이저)을 한 곳에서 보고 파일을 정리한다.

정리는 파일만 지우고 기록은 남긴다. 남길 수 안의 버전 · 로드된 버전 · 학습 중인 데이터셋은 지우지 않는다.
하나씩: 남길 체크포인트 수 바꾸기 · 체크포인트 지우기 · 받아 둔 내장 모델 지우기 · 토크나이저 지우기.
그래프: 모든 버전과 베이스 모델. 버전 기록 지우기는 그래프 화면만 쓴다(끝 버전만, 파일을 지워도 버전은 그래프에 남는다).
로드: 버전을 메모리에 로드하고 언로드하고(관리 프로세스가 버전마다 모델 서버를 띄움), 로드한 버전으로 예측한다. TADA와 스튜디오가 함께 쓴다.
내장 모델: 설정 › 시스템 모델의 줄. 받기(작업) · 받기 멈추기 · 로드 · 언로드.
"""

from typing import Annotated, Any

import httpx
from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from tada.system import devices, embedded_serving, serving
from tada.system import model_catalog as catalog_service
from tada.system import status as status_service
from tada.system import training as training_service
from tada.system.config import get_settings
from tada.system.db import get_db
from tada.system.schemas import (
    BoardValueRead,
    CleanupCreate,
    CleanupGroupRead,
    CleanupItemRead,
    CleanupPlanRead,
    CleanupResultRead,
    DeviceRead,
    EmbeddedDownloadRead,
    EmbeddedRowRead,
    GraphRead,
    GraphRootRead,
    GraphVersionRead,
    KeepPlanRead,
    KeepResultRead,
    KeepUpdate,
    KeepVersionRead,
    LoadCreate,
    LoadedListRead,
    LoadedRead,
    LossCurveRead,
    ModelCatalogRead,
    ModelEntryRead,
    ModelRemovedRead,
    ModelSettingsRead,
    ModelSettingsUpdate,
    ModelUseRead,
    PredictCreate,
    PredictLabelRead,
    PredictRead,
    PredictRowRead,
    ProtectedModelRead,
    ServerSpecRead,
    TrainedLineRead,
    TrainedVersionRead,
    UnloadedRead,
)

router = APIRouter(prefix="/models", tags=["모델"])


def get_http_transport() -> httpx.AsyncBaseTransport | None:
    """로드한 버전의 모델 서버에 붙을 때 쓸 전송 계층. 평소에는 None(실제 네트워크)이고 테스트가 가짜로 바꾼다."""
    return None


Db = Annotated[AsyncSession, Depends(get_db)]
Transport = Annotated[httpx.AsyncBaseTransport | None, Depends(get_http_transport)]


@router.get("")
async def get_catalog(db: Db) -> ModelCatalogRead:
    """모델 목록 · 모두 더한 크기 · 디스크 여유 · 정리하면 비울 크기."""
    catalog = await catalog_service.list_catalog(db, settings=get_settings())
    return ModelCatalogRead(
        entries=[_entry_read(entry) for entry in catalog.entries],
        total_bytes=catalog.total_bytes,
        free_bytes=catalog.free_bytes,
        cleanable_bytes=catalog.cleanable_bytes,
    )


@router.get("/settings")
async def get_model_settings(db: Db) -> ModelSettingsRead:
    """학습한 모델 파일의 설정: 지난번에 정한 남길 체크포인트 수(아직 정하지 않은 데이터셋이 쓴다)."""
    return _settings_read(await training_service.get_keep_files(db))


@router.put("/settings")
async def update_model_settings(data: ModelSettingsUpdate, db: Db) -> ModelSettingsRead:
    """아직 정하지 않은 데이터셋이 쓸 남길 체크포인트 수를 바꾼다. 범위 밖이면 422."""
    return _settings_read(await training_service.set_keep_files(db, count=data.keep_files))


def _settings_read(count: int) -> ModelSettingsRead:
    low, high = training_service.KEEP_FILES_RANGE
    return ModelSettingsRead(keep_files=count, min_keep_files=low, max_keep_files=high)


@router.get("/trained/{dataset_id}")
async def get_trained_line(dataset_id: int, db: Db) -> TrainedLineRead:
    """데이터셋 하나의 버전 줄(새것부터). 데이터셋이 없으면 404."""
    line = await catalog_service.trained_line(db, settings=get_settings(), dataset_id=dataset_id)
    return _line_read(line)


@router.get("/trained/{dataset_id}/keep")
async def get_keep_plan(
    dataset_id: int,
    db: Db,
    count: Annotated[
        int | None,
        Query(ge=training_service.KEEP_FILES_RANGE[0], le=training_service.KEEP_FILES_RANGE[1]),
    ] = None,
) -> KeepPlanRead:
    """남길 체크포인트 수를 count(없으면 지금 정한 수)로 두면 남는 버전 · 지우는 버전. 데이터셋이 없으면 404."""
    plan = await catalog_service.keep_plan(
        db, settings=get_settings(), dataset_id=dataset_id, count=count
    )
    return KeepPlanRead(
        dataset_id=plan.dataset_id,
        count=plan.count,
        saved=plan.saved,
        keep_files_range=list(training_service.KEEP_FILES_RANGE),
        keep=[_keep_version_read(item) for item in plan.keep],
        held=[_keep_version_read(item) for item in plan.held],
        remove=[_keep_version_read(item) for item in plan.remove],
        freed_bytes=sum(item.size_bytes for item in plan.remove),
        deferred=plan.deferred,
    )


@router.put("/trained/{dataset_id}/keep")
async def update_keep_files(dataset_id: int, data: KeepUpdate, db: Db) -> KeepResultRead:
    """남길 체크포인트 수를 바꾸고 수 밖의 체크포인트를 지운다(학습 중이면 끝날 때). 없으면 404, 범위 밖이면 422."""
    result = await catalog_service.set_keep_files(
        db, settings=get_settings(), dataset_id=dataset_id, count=data.keep_files
    )
    return KeepResultRead(
        count=result.count,
        removed=result.removed,
        freed_bytes=result.freed_bytes,
        deferred=result.deferred,
    )


@router.get("/graph")
async def get_graph(db: Db) -> GraphRead:
    """버전 그래프: 베이스 모델 · 버전(부모 · 데이터셋 · 점수) · 학습 중인 데이터셋."""
    graph = await catalog_service.read_graph(db, settings=get_settings())
    return GraphRead(
        roots=[GraphRootRead(name=root.name, source=root.source) for root in graph.roots],
        versions=[_graph_version_read(version) for version in graph.versions],
        busy_dataset_ids=graph.busy_dataset_ids,
    )


# 아래 두 길은 /trained/{dataset_id}/{number}보다 먼저 둔다('files'를 버전 번호로 읽지 않게)
@router.delete("/trained/{dataset_id}/files")
async def delete_model_files(dataset_id: int, db: Db) -> ModelRemovedRead:
    """데이터셋의 모든 버전의 체크포인트를 지운다(기록 · 점수는 남는다). 없으면 404, 학습 중 · 로드된 버전이 있으면 409."""
    freed = await catalog_service.delete_model_files(
        db, settings=get_settings(), dataset_id=dataset_id
    )
    return ModelRemovedRead(freed_bytes=freed)


@router.delete("/trained/{dataset_id}")
async def delete_model(dataset_id: int, db: Db) -> ModelRemovedRead:
    """데이터셋의 모든 버전을 기록까지 지운다. 없으면 404, 학습 중 · 로드된 버전 · 다른 데이터셋의 자식 버전이 있으면 409."""
    freed = await catalog_service.delete_model(db, settings=get_settings(), dataset_id=dataset_id)
    return ModelRemovedRead(freed_bytes=freed)


@router.delete("/trained/{dataset_id}/{number}/files")
async def delete_version_files(dataset_id: int, number: int, db: Db) -> ModelRemovedRead:
    """버전의 모델 파일만 지운다(기록 · 점수는 남는다). 없으면 404, 학습 중이거나 로드된 버전이면 409."""
    freed = await catalog_service.delete_version_files(
        db, settings=get_settings(), dataset_id=dataset_id, number=number
    )
    return ModelRemovedRead(freed_bytes=freed)


@router.delete("/trained/{dataset_id}/{number}")
async def delete_version(dataset_id: int, number: int, db: Db) -> ModelRemovedRead:
    """버전 기록까지 지운다(그래프 화면). 없으면 404, 학습 중 · 로드된 버전 · 자식 버전이 있으면 409."""
    freed = await catalog_service.delete_version(
        db, settings=get_settings(), dataset_id=dataset_id, number=number
    )
    return ModelRemovedRead(freed_bytes=freed)


@router.get("/devices")
def list_devices() -> list[DeviceRead]:
    """이 PC의 장치(버전을 로드할 곳): GPU 다음에 CPU."""
    return [
        DeviceRead(
            key=device.key,
            label=device.label,
            name=device.name,
            is_gpu=device.is_gpu,
            total_bytes=device.total_bytes,
            free_bytes=device.free_bytes,
        )
        for device in devices.list_devices()
    ]


@router.get("/loaded")
async def list_loaded(db: Db, transport: Transport) -> LoadedListRead:
    """로드한 버전과 지금 단계(띄우는 중 · 불러오는 중 · 로드됨 · 실패 · 멈춤), 로드한 순서대로."""
    versions = await serving.list_loaded(db, settings=get_settings(), transport=transport)
    return LoadedListRead(
        items=[_loaded_read(version) for version in versions], max_loaded=serving.MAX_LOADED
    )


@router.get("/loaded/servers")
async def list_servers(db: Db, transport: Transport) -> list[ServerSpecRead]:
    """관리 프로세스가 띄울 버전 서버들(원하는 상태). 파일을 그사이 지운 버전은 뺀다."""
    settings = get_settings()
    versions = await serving.list_loaded(db, settings=settings, transport=transport)
    return [
        ServerSpecRead(
            loaded_id=spec.loaded_id,
            port=spec.port,
            device=spec.device,
            folder=str(spec.folder),
            max_len=spec.max_len,
            name=spec.name,
        )
        for spec in serving.server_specs(settings, versions)
    ]


@router.post("/trained/{dataset_id}/{number}/load", status_code=status.HTTP_202_ACCEPTED)
async def load_version(
    dataset_id: int, number: int, data: LoadCreate, db: Db, transport: Transport
) -> LoadedRead:
    """버전을 로드한다(관리 프로세스가 몇 초 안에 모델 서버를 띄운다). 없으면 404, 파일 · 라벨이 없거나 없는 장치면 422,
    다른 장치에 로드되어 있거나 너무 많거나 학습 중 GPU면 409."""
    settings = get_settings()
    training_active = await catalog_service.training_active(db)
    loaded = await serving.load(
        db,
        settings=settings,
        dataset_id=dataset_id,
        number=number,
        device=data.device,
        training_active=training_active,
    )
    versions = await serving.list_loaded(db, settings=settings, transport=transport)
    return _loaded_read(next(version for version in versions if version.loaded.id == loaded.id))


@router.delete("/trained/{dataset_id}/{number}/load")
async def unload_version(dataset_id: int, number: int, db: Db) -> UnloadedRead:
    """버전을 언로드한다(관리 프로세스가 서버를 종료한다). 없으면 404. 이미 언로드되어 있으면 unloaded = false."""
    unloaded = await serving.unload(db, dataset_id=dataset_id, number=number)
    return UnloadedRead(unloaded=unloaded)


@router.post("/trained/{dataset_id}/{number}/predict")
async def predict(
    dataset_id: int, number: int, data: PredictCreate, db: Db, transport: Transport
) -> PredictRead:
    """로드한 버전으로 예측한다(토큰 · 잘림 · 라벨마다 logit · 확률). 없으면 404, 로드되어 있지 않거나 준비 전이면 409,
    모델 서버가 답하지 않으면 502."""
    result = await serving.predict(
        db,
        settings=get_settings(),
        dataset_id=dataset_id,
        number=number,
        texts=data.texts,
        transport=transport,
    )
    return PredictRead(
        rows=[
            PredictRowRead(
                text=row.text,
                tokens=row.tokens,
                cut=row.cut,
                labels=[
                    PredictLabelRead(name=name, logit=logit, prob=prob)
                    for name, logit, prob in row.labels
                ],
            )
            for row in result.rows
        ],
        ms=result.ms,
        max_len=result.max_len,
    )


@router.get("/builtin")
async def list_embedded(db: Db, transport: Transport) -> list[EmbeddedRowRead]:
    """내장 모델 모두와 지금 상태(설정 › 시스템 모델의 줄). 역할 차례."""
    rows = await embedded_serving.list_rows(db, settings=get_settings(), transport=transport)
    return [_embedded_read(row) for row in rows]


@router.post("/builtin/{key}/download", status_code=status.HTTP_202_ACCEPTED)
async def download_embedded(key: str, db: Db) -> EmbeddedDownloadRead:
    """받기 작업을 넣는다(모델 패키지 · 파일). 없으면 404, 이미 받았거나 받는 중이면 409."""
    job = await embedded_serving.start_download(db, settings=get_settings(), key=key)
    return EmbeddedDownloadRead(key=key, job_id=job.id)


@router.delete("/builtin/{key}/download", status_code=status.HTTP_204_NO_CONTENT)
async def stop_embedded_download(key: str, db: Db) -> None:
    """받기를 멈춘다. 없으면 404, 받는 중이 아니면 409."""
    await embedded_serving.stop_download(db, key=key)


@router.post("/builtin/{key}/load", status_code=status.HTTP_204_NO_CONTENT)
def load_embedded(key: str, data: LoadCreate) -> None:
    """모델을 장치에 로드한다(같은 역할의 다른 모델은 언로드된다). 없으면 404, 받지 않았거나 없는 장치면 422, 다른 장치에 로드되어 있으면 409."""
    choice = embedded_serving.load(get_settings(), key=key, device=data.device)
    status_service.forget_connection_status(choice.role)


@router.delete("/builtin/{key}/load", status_code=status.HTTP_204_NO_CONTENT)
def unload_embedded(key: str) -> None:
    """모델을 언로드한다. 없으면 404, 로드되어 있지 않으면 409."""
    role = embedded_serving.unload(get_settings(), key=key)
    status_service.forget_connection_status(role)


@router.delete("/builtin/{key}")
async def delete_builtin(key: str, db: Db) -> ModelRemovedRead:
    """받아 둔 시스템 모델 파일을 지운다. 없으면 404, 로드되어 있으면 409."""
    freed = await catalog_service.delete_builtin(db, settings=get_settings(), key=key)
    return ModelRemovedRead(freed_bytes=freed)


@router.delete("/base/{name:path}")
async def delete_base(name: str, db: Db) -> ModelRemovedRead:
    """받은 학습 베이스 모델의 파일을 지운다. 받지 않았으면 404, 학습이 도는 중이면 409."""
    freed = await catalog_service.delete_base(db, settings=get_settings(), name=name)
    return ModelRemovedRead(freed_bytes=freed)


@router.delete("/tokenizers/{name}")
async def delete_tokenizer(name: str) -> ModelRemovedRead:
    """받은 토크나이저를 지운다. 없으면 404."""
    freed = catalog_service.delete_tokenizer(get_settings(), name=name)
    return ModelRemovedRead(freed_bytes=freed)


@router.get("/cleanup")
async def get_cleanup(db: Db) -> CleanupPlanRead:
    """정리할 수 있는 것(까닭별 묶음)과 지우지 않는 것."""
    plan = await catalog_service.cleanup_plan(db, settings=get_settings())
    return CleanupPlanRead(
        groups=[
            CleanupGroupRead(
                key=group.key,
                title=group.title,
                items=[
                    CleanupItemRead(
                        key=item.key, name=item.name, why=item.why, size_bytes=item.size_bytes
                    )
                    for item in group.items
                ],
            )
            for group in plan.groups
        ],
        protected=[ProtectedModelRead(name=name, why=why) for name, why in plan.protected],
        total_bytes=sum(item.size_bytes for item in plan.items),
    )


@router.post("/cleanup")
async def run_cleanup(data: CleanupCreate, db: Db) -> CleanupResultRead:
    """고른 것의 파일을 지운다(기록은 남는다). 열쇠가 비었으면 422."""
    result = await catalog_service.clean(db, settings=get_settings(), keys=data.keys)
    return CleanupResultRead(
        removed=result.removed, freed_bytes=result.freed_bytes, skipped=result.skipped
    )


def _embedded_read(row: embedded_serving.EmbeddedRow) -> EmbeddedRowRead:
    return EmbeddedRowRead(
        key=row.model.key,
        name=row.model.label,
        role=row.model.role,
        total_bytes=row.model.total_bytes,
        license_tag=row.model.license_tag,
        license_note=row.model.license_note,
        state=row.state,
        detail=row.detail,
        device=row.device,
        phase=row.phase,
        done_bytes=row.done_bytes,
        needs_packages=row.needs_packages,
    )


def _loaded_read(version: serving.LoadedVersion) -> LoadedRead:
    model = version.model
    return LoadedRead(
        model_id=model.id,
        dataset_id=model.dataset_id,
        dataset_name=version.dataset_name,
        number=model.number,
        module=model.module,
        base_model=model.base_model,
        score=model.score,
        device=version.loaded.device,
        port=version.loaded.port,
        created_at=version.loaded.created_at,
        phase=version.phase.value,
        phase_text=serving.PHASE_WORDS[version.phase],
        detail=version.detail,
        memory_bytes=version.memory_bytes,
        load_seconds=version.load_seconds,
    )


def _entry_read(entry: catalog_service.ModelEntry) -> ModelEntryRead:
    return ModelEntryRead(
        key=entry.key,
        source=entry.source,
        name=entry.name,
        module=entry.module,
        dataset_id=entry.dataset_id,
        uses=[ModelUseRead(module=use.module, role=use.role) for use in entry.uses],
        size_bytes=entry.size_bytes,
        last_at=entry.last_at,
        versions=entry.versions,
        best_score=entry.best_score,
        best_number=entry.best_number,
        running=entry.running,
        state=entry.state,
        repo=entry.repo,
        revision=entry.revision,
        folder=entry.folder,
        file_count=entry.file_count,
        total_bytes=entry.total_bytes,
    )


def _line_read(line: catalog_service.TrainedLine) -> TrainedLineRead:
    return TrainedLineRead(
        dataset_id=line.dataset.id,
        dataset_name=line.dataset.name,
        module=line.dataset.module,
        versions=[_version_read(version) for version in line.versions],
        keep_files=line.keep_files,
        keep_files_range=list(training_service.KEEP_FILES_RANGE),
    )


def _keep_version_read(item: catalog_service.TrainedVersion) -> KeepVersionRead:
    return KeepVersionRead(
        number=item.model.number,
        score=item.model.score,
        is_best=item.is_best,
        size_bytes=item.size_bytes,
    )


def _graph_version_read(version: catalog_service.GraphVersion) -> GraphVersionRead:
    model = version.model
    base = _version_read(
        catalog_service.TrainedVersion(
            model=model, size_bytes=version.size_bytes, is_best=version.is_best
        )
    )
    return GraphVersionRead(
        **base.model_dump(),
        id=model.id,
        parent_id=model.parent_id,
        dataset_id=model.dataset_id,
        dataset_name=version.dataset_name,
        module=model.module,
    )


def _version_read(version: catalog_service.TrainedVersion) -> TrainedVersionRead:
    model = version.model
    metrics = model.metrics or {}
    seconds = metrics.get("seconds")
    peak_bytes = metrics.get("peak_bytes")
    return TrainedVersionRead(
        number=model.number,
        status=model.status,
        base_model=model.base_model,
        device=model.device,
        score=model.score,
        is_best=version.is_best,
        kept=model.kept,
        train_count=model.train_count,
        eval_count=model.eval_count,
        settings=model.settings or {},
        seconds=float(seconds) if isinstance(seconds, (int, float)) else None,
        peak_bytes=int(peak_bytes) if isinstance(peak_bytes, (int, float)) else None,
        board=_board_read(metrics.get("board")),
        curve=_curve_read(metrics.get("curve"), metrics.get("best_epochs")),
        data_key=model.data_key,
        size_bytes=version.size_bytes,
        has_files=model.folder is not None,
        run_id=model.run_id,
        created_at=model.created_at,
        finished_at=model.finished_at,
    )


def _board_read(board: Any) -> list[BoardValueRead]:
    """metrics.board에서 이름 · 값이 맞는 칸만(모양이 다른 칸은 건너뛴다)."""
    if not isinstance(board, list):
        return []
    return [
        BoardValueRead(name=item["name"], value=float(item["value"]))
        for item in board
        if isinstance(item, dict)
        and isinstance(item.get("name"), str)
        and isinstance(item.get("value"), (int, float))
    ]


def _curve_read(curve: Any, best_epochs: Any) -> LossCurveRead | None:
    """metrics.curve(첫 폴드의 에폭마다 학습 · 검증 손실)와 그 폴드가 멈춘 에폭. 모양이 다르면 None."""
    if not isinstance(curve, dict):
        return None

    def losses(key: str) -> list[float]:
        values = curve.get(key)
        if not isinstance(values, list):
            return []
        return [float(value) for value in values if isinstance(value, (int, float))]

    valid = losses("valid")
    if not valid:
        return None
    first = best_epochs[0] if isinstance(best_epochs, list) and best_epochs else None
    return LossCurveRead(
        train=losses("train"),
        valid=valid,
        best_epoch=int(first) if isinstance(first, (int, float)) else None,
    )
