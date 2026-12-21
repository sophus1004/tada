"""내장 모델 받기 · 로드 · 언로드와 지금 상태: 설정 › 시스템 모델의 줄이 쓴다.

- 받기: 모델 패키지 설치와 파일 받기를 작업("system", "model_download") 하나로 한다(수 GB라 요청 하나로 끝나지 않는다).
  패키지와 파일이 모두 있어야 받음이다. 받다 멈추면 다 받은 파일은 남고, 다시 받으면 이어 받는다.
- 로드: 원하는 상태만 storage/models/choices.json에 적는다. 관리 프로세스가 몇 초마다 읽어 모델 서버를 띄우고 종료한다.
  역할마다 모델 서버 포트가 하나라 내장 모델도 하나만 로드한다. 같은 역할의 다른 모델을 로드하면 바꾼다.
  학습한 버전과 달리 다음 실행에도 같은 장치에 다시 로드한다(시스템이 늘 쓰는 모델이라 실행마다 로드하지 않게).
- 지금 상태: 받는 작업 → 모델 서버의 /health → 관리 프로세스의 상태 파일 순서로 읽는다.
"""

import asyncio
import threading
from dataclasses import dataclass, field
from enum import StrEnum

import httpx
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from tada.system import devices, embedded_models, jobs, serving
from tada.system.config import Settings, get_settings
from tada.system.db import get_sessionmaker
from tada.system.embedded_models import (
    CATALOG,
    MODEL_LOG_FILES,
    MODELS_OF_ROLE,
    DownloadStopped,
    EmbeddedModel,
    ModelChoice,
    ServerPhase,
    ServerState,
)
from tada.system.exceptions import (
    AppError,
    ConflictError,
    InvalidInputError,
    NotFoundError,
)
from tada.system.models import ConnectionRole, Job, JobStatus
from tada.system.serving import LoadPhase

# 받기 작업의 종류(시스템 작업, 데이터셋 없음)와 단계
DOWNLOAD_JOB_KIND = "model_download"
PHASE_PACKAGES = "packages"
PHASE_DOWNLOADING = "downloading"

# 받는 동안 진행을 적고 멈추라는 표시를 보는 간격(초)
PROGRESS_INTERVAL_S = 2.0

NOT_FOUND_MESSAGE = "내장 모델을 찾을 수 없습니다."
ALREADY_MESSAGE = "이미 받은 모델입니다."
DOWNLOADING_MESSAGE = "이 모델을 받는 중입니다."
NOT_DOWNLOADING_MESSAGE = "받는 중인 모델이 아닙니다."
NOT_READY_MESSAGE = "먼저 모델을 받으세요."
NOT_LOADED_MESSAGE = "로드되어 있지 않은 모델입니다."


class FilesState(StrEnum):
    """로드 전의 상태. 로드한 뒤의 상태는 serving.LoadPhase다."""

    # 패키지나 파일이 없다
    NONE = "none"

    # 받는 중
    DOWNLOADING = "downloading"

    # 받음 · 로드할 수 있다
    READY = "ready"


@dataclass(frozen=True)
class EmbeddedRow:
    """내장 모델 하나와 지금 상태."""

    # 모델
    model: EmbeddedModel

    # 상태: none · downloading · ready, 로드했으면 starting · loading · ok · failed · stopped · no_supervisor
    state: str

    # 까닭 (실패 까닭 · 로그 파일). 없으면 ''
    detail: str = ""

    # 로드한 장치 글자(mps · cuda:0 · cpu). 로드하지 않았으면 None
    device: str | None = None

    # 받는 중: 단계(packages · downloading) · 받은 바이트. 받는 중이 아니면 None · 0
    phase: str | None = None
    done_bytes: int = 0

    # 파일은 있는데 패키지가 없는지 (받기가 패키지만 설치한다)
    needs_packages: bool = False


@dataclass
class DownloadProgress:
    """받는 스레드가 쓰고 작업 함수가 읽는 값."""

    # 지금 단계 · 받은 바이트
    phase: str | None = None
    done_bytes: int = 0

    # 멈추라는 표시
    stop: threading.Event = field(default_factory=threading.Event)

    def is_stopped(self) -> bool:
        """멈추라고 했는지."""
        return self.stop.is_set()

    def advance(self, done_bytes: int) -> None:
        """받은 바이트를 적는다. 멈추라고 했으면 DownloadStopped(받던 파일을 지우고 끝낸다)."""
        if self.is_stopped():
            raise DownloadStopped
        self.done_bytes = done_bytes


def get_model(key: str) -> EmbeddedModel:
    """내장 모델 하나. 없으면 NotFoundError."""
    model = CATALOG.get(key)
    if model is None:
        raise NotFoundError(NOT_FOUND_MESSAGE)
    return model


# ---------- 지금 상태 ----------


async def list_rows(
    db: AsyncSession, *, settings: Settings, transport: httpx.AsyncBaseTransport | None = None
) -> list[EmbeddedRow]:
    """내장 모델 모두와 지금 상태. 역할 차례, 역할 안에서는 기본 자리부터."""
    active = await _active_downloads(db)
    chosen = embedded_models.load_choices(settings)
    running = serving.read_embedded_state(settings)
    roles = list(chosen)
    servers = await asyncio.gather(
        *(embedded_models.read_server(settings, role, transport=transport) for role in roles)
    )
    health = dict(zip(roles, servers, strict=True))
    rows: list[EmbeddedRow] = []
    for role, keys in MODELS_OF_ROLE.items():
        choice = chosen.get(role)
        for key in keys:
            model = CATALOG[key]
            is_chosen = choice is not None and choice.model.key == key
            if is_chosen:
                rows.append(_loaded_row(choice, server=health[role], running=running))
            else:
                rows.append(_idle_row(settings, model, job=active.get(key)))
    return rows


def _idle_row(settings: Settings, model: EmbeddedModel, *, job: Job | None) -> EmbeddedRow:
    """로드하지 않은 모델의 줄: 받는 중 · 받음 · 받지 않음."""
    if job is not None:
        phase = (job.result or {}).get("phase")
        return EmbeddedRow(
            model=model,
            state=FilesState.DOWNLOADING,
            phase=str(phase) if phase else None,
            done_bytes=job.progress_done,
        )
    has_files = embedded_models.has_files(settings, model)
    has_packages = not embedded_models.missing_packages([model])
    if has_files and has_packages:
        return EmbeddedRow(model=model, state=FilesState.READY)
    return EmbeddedRow(model=model, state=FilesState.NONE, needs_packages=has_files)


def _loaded_row(
    choice: ModelChoice, *, server: ServerState | None, running: dict[str, bool] | None
) -> EmbeddedRow:
    """로드해 둔 모델의 줄. 다른 모델의 서버가 아직 포트를 쥐고 있으면(바꾸는 중) 띄우는 중이다."""
    phase, detail = _load_phase(choice, server=server, running=running)
    return EmbeddedRow(model=choice.model, state=phase, detail=detail, device=choice.device)


def _load_phase(
    choice: ModelChoice, *, server: ServerState | None, running: dict[str, bool] | None
) -> tuple[LoadPhase, str]:
    """모델 서버의 답과 관리 프로세스의 상태로 단계와 까닭을 정한다."""
    is_other_program = (
        server is not None and server.phase is ServerPhase.FAILED and server.model is None
    )
    if is_other_program:
        return LoadPhase.FAILED, server.detail
    if server is not None and server.model == choice.model.key:
        if server.phase is ServerPhase.READY:
            return LoadPhase.READY, ""
        if server.phase is ServerPhase.FAILED:
            return LoadPhase.FAILED, server.detail
        return LoadPhase.LOADING, ""
    if running is None:
        return LoadPhase.NO_SUPERVISOR, ""
    if running.get(choice.role.value) is False:
        return LoadPhase.STOPPED, f"storage/logs/{MODEL_LOG_FILES[choice.role]}"
    return LoadPhase.STARTING, ""


async def _active_downloads(db: AsyncSession) -> dict[str, Job]:
    """기다리거나 도는 받기 작업: 모델 열쇠 → 작업."""
    rows = await db.scalars(
        select(Job).where(
            Job.module == jobs.SYSTEM_MODULE,
            Job.kind == DOWNLOAD_JOB_KIND,
            Job.status.in_([JobStatus.QUEUED, JobStatus.RUNNING]),
        )
    )
    return {str(job.params["key"]): job for job in rows}


# ---------- 로드 · 언로드 ----------


def load(settings: Settings, *, key: str, device: str) -> ModelChoice:
    """모델을 로드한다(원하는 상태를 적음). 같은 역할의 다른 모델이 로드되어 있으면 바꾼다.

    없는 모델이면 NotFoundError, 없는 장치 · 받지 않은 모델이면 InvalidInputError,
    같은 모델이 다른 장치에 로드되어 있으면 ConflictError.
    """
    model = get_model(key)
    if not any(item.key == device for item in devices.list_devices()):
        raise InvalidInputError(serving.UNKNOWN_DEVICE_MESSAGE.format(device=device))
    is_ready = embedded_models.has_files(settings, model) and not (
        embedded_models.missing_packages([model])
    )
    if not is_ready:
        raise InvalidInputError(NOT_READY_MESSAGE)
    current = embedded_models.load_choices(settings).get(model.role)
    is_same_model = current is not None and current.model.key == key
    if is_same_model and current.device == device:
        return current
    if is_same_model:
        raise ConflictError(serving.OTHER_DEVICE_MESSAGE.format(device=current.device))
    choice = ModelChoice(role=model.role, device=device, key=key)
    embedded_models.save_choice(settings, model.role, choice)
    return choice


def unload(settings: Settings, *, key: str) -> ConnectionRole:
    """모델을 언로드한다(관리 프로세스가 서버를 종료한다). 역할을 돌려준다.

    없는 모델이면 NotFoundError, 로드되어 있지 않으면 ConflictError.
    """
    model = get_model(key)
    if not embedded_models.is_running(model):
        raise ConflictError(NOT_LOADED_MESSAGE)
    embedded_models.save_choice(settings, model.role, None)
    return model.role


# ---------- 받기 ----------


async def start_download(db: AsyncSession, *, settings: Settings, key: str) -> Job:
    """받기 작업을 넣는다. 없는 모델이면 NotFoundError, 이미 받았거나 받는 중이면 ConflictError. 커밋한다."""
    model = get_model(key)
    has_all = embedded_models.has_files(settings, model) and not (
        embedded_models.missing_packages([model])
    )
    if has_all:
        raise ConflictError(ALREADY_MESSAGE)
    if key in await _active_downloads(db):
        raise ConflictError(DOWNLOADING_MESSAGE)
    job = await jobs.enqueue_job(
        db,
        module=jobs.SYSTEM_MODULE,
        kind=DOWNLOAD_JOB_KIND,
        params={"key": key},
        dedupe_key=f"{jobs.SYSTEM_MODULE}:{DOWNLOAD_JOB_KIND}:{key}",
    )
    await db.commit()
    return job


async def stop_download(db: AsyncSession, *, key: str) -> None:
    """받기를 멈추라고 한다. 없는 모델이면 NotFoundError, 받는 중이 아니면 ConflictError. 커밋한다."""
    get_model(key)
    job = (await _active_downloads(db)).get(key)
    if job is None:
        raise ConflictError(NOT_DOWNLOADING_MESSAGE)
    await jobs.request_cancel(db, job_id=job.id)
    await db.commit()


async def cancel_leftover_downloads(db: AsyncSession, *, settings: Settings) -> int:
    """지난 실행에서 끝나지 않은 받기 작업을 멈춤으로 끝내고 받다 만 파일(.part)을 지운다. 멈춘 수. 커밋한다.

    API 서버가 뜰 때(작업 실행기보다 먼저) 부른다. 다시 실행했다고 말없이 이어 받지 않는다. 다 받은 파일은 남는다.
    """
    canceled = await jobs.cancel_unfinished(db, module=jobs.SYSTEM_MODULE, kind=DOWNLOAD_JOB_KIND)
    await db.commit()
    for job in canceled:
        key = str(job.params.get("key", ""))
        folder = settings.embedded_models_path / key
        if key in CATALOG and folder.is_dir():
            for part in folder.rglob(f"*{embedded_models.PART_SUFFIX}"):
                part.unlink(missing_ok=True)
    return len(canceled)


def _prepare(
    settings: Settings,
    model: EmbeddedModel,
    progress: DownloadProgress,
    *,
    transport: httpx.BaseTransport | None,
) -> None:
    """빠진 패키지를 설치하고 빠진 파일을 받는다(스레드에서 돈다)."""
    if embedded_models.missing_packages([model]):
        progress.phase = PHASE_PACKAGES
        embedded_models.install_packages(should_stop=progress.is_stopped)
    folder = settings.embedded_models_path / model.key
    if embedded_models.files_ready(settings, folder, model) is None:
        progress.phase = PHASE_DOWNLOADING
        embedded_models.download_files(
            settings, folder, model, on_progress=progress.advance, transport=transport
        )


async def run_download_job(job: Job, *, transport: httpx.BaseTransport | None = None) -> None:
    """받기 작업 하나. 안 되면 까닭으로 작업을 실패로, 멈추라고 했으면 멈춤으로 끝낸다. 다시 돌려도 빠진 것만 받는다."""
    settings = get_settings()
    model = CATALOG[str(job.params["key"])]
    progress = DownloadProgress()
    task = asyncio.create_task(
        asyncio.to_thread(_prepare, settings, model, progress, transport=transport)
    )
    shown_phase: str | None = None
    while not task.done():
        await asyncio.wait({task}, timeout=PROGRESS_INTERVAL_S)
        async with get_sessionmaker()() as session:
            if progress.phase != shown_phase and progress.phase is not None:
                shown_phase = progress.phase
                total = model.total_bytes if shown_phase == PHASE_DOWNLOADING else None
                await jobs.start_phase(session, job_id=job.id, phase=shown_phase, total=total)
            elif shown_phase == PHASE_DOWNLOADING:
                await jobs.set_progress(
                    session, job_id=job.id, done=progress.done_bytes, total=model.total_bytes
                )
            await session.commit()
            # 종료할 때도 멈춘다: 다음 실행에 말없이 이어 받지 않는다(다시 받으려면 [받기]).
            if jobs.is_stopping() or await jobs.is_cancel_requested(session, job_id=job.id):
                progress.stop.set()
    async with get_sessionmaker()() as session:
        try:
            await task
        except DownloadStopped:
            await jobs.cancel_job(session, job_id=job.id)
            await session.commit()
            return
        except AppError as error:
            await jobs.fail_job(session, job_id=job.id, message=str(error))
            return
        await jobs.finish_job(
            session, job_id=job.id, result={"key": model.key, "bytes": model.total_bytes}
        )
        await session.commit()
