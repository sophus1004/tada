"""내장 모델 받기 · 로드 테스트: 줄의 상태(받지 않음 · 받는 중 · 받음 · 로드한 뒤 단계), 로드 · 바꾸기 · 언로드, 받기 작업(패키지 · 파일 · 멈춤 · 실패)."""

import dataclasses
import hashlib
import threading
from pathlib import Path

import httpx
import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from tada.system import embedded_models, embedded_serving, jobs, serving
from tada.system.config import Settings
from tada.system.db import get_sessionmaker
from tada.system.devices import Device
from tada.system.embedded_models import (
    CATALOG,
    MODELS_OF_ROLE,
    EmbeddedModel,
    ModelChoice,
    ModelFile,
    ServerPhase,
    ServerState,
)
from tada.system.exceptions import ConflictError, InvalidInputError, NotFoundError
from tada.system.models import ConnectionRole, Job, JobStatus
from tada.system.serving import LoadPhase

CONTENT = b"model weights"
DEVICES = [Device("mps", "Apple GPU", "Apple M4"), Device("cpu", "CPU", "10코어")]


def _small_model() -> EmbeddedModel:
    """파일 하나짜리 가짜 임베딩 모델."""
    digest = hashlib.sha256(CONTENT).hexdigest()
    return EmbeddedModel(
        key="small",
        role=ConnectionRole.EMBEDDING,
        repo="test/small",
        revision="abc123",
        served_name="test/small",
        packages=(),
        files=(ModelFile("w.bin", "w.bin", len(CONTENT), digest),),
    )


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Settings:
    """빈 storage · 가짜 장치 · 패키지가 있는 PC."""
    fresh = Settings(_env_file=None, storage_dir=tmp_path, port=8100)
    monkeypatch.setattr(embedded_serving, "get_settings", lambda: fresh)
    monkeypatch.setattr(embedded_models, "get_settings", lambda: fresh)
    monkeypatch.setattr(embedded_serving.devices, "list_devices", lambda: DEVICES)
    monkeypatch.setattr(embedded_models, "missing_packages", lambda _models: [])
    return fresh


def _have_files(settings: Settings, model: EmbeddedModel) -> None:
    """모델 파일을 storage/models에 둔다(제 크기만 맞춘다)."""
    folder = settings.embedded_models_path / model.key
    for item in model.files:
        path = folder / item.path
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            handle.truncate(item.size)


def _state_of(rows: list[embedded_serving.EmbeddedRow], key: str) -> str:
    return next(row.state for row in rows if row.model.key == key)


async def test_list_rows_shows_every_model_as_not_downloaded_at_first(db_session, settings):
    # 실행
    rows = await embedded_serving.list_rows(db_session, settings=settings)

    # 확인: 역할 차례로 기본 모델 하나씩(임베딩 bge-m3 · 판정 모델 d1-2B)
    assert [row.model.key for row in rows] == ["bge-m3", "d1-2b"]
    assert {row.state for row in rows} == {"none"}


async def test_list_rows_marks_model_with_files_as_ready(db_session, settings):
    # 준비
    _have_files(settings, CATALOG["bge-m3"])

    # 실행
    rows = await embedded_serving.list_rows(db_session, settings=settings)

    # 확인
    assert _state_of(rows, "bge-m3") == "ready"
    assert _state_of(rows, "d1-2b") == "none"


async def test_list_rows_asks_for_download_when_only_packages_are_missing(
    db_session, settings, monkeypatch: pytest.MonkeyPatch
):
    # 준비: 파일은 있는데 uv sync로 패키지가 빠졌다
    _have_files(settings, CATALOG["bge-m3"])
    monkeypatch.setattr(embedded_models, "missing_packages", lambda _models: ["torch"])

    # 실행
    rows = await embedded_serving.list_rows(db_session, settings=settings)

    # 확인
    assert rows[0].state == "none"
    assert rows[0].needs_packages


async def test_list_rows_shows_download_job_progress(db_session, settings):
    # 준비
    job = await embedded_serving.start_download(db_session, settings=settings, key="d1-2b")
    await jobs.start_phase(db_session, job_id=job.id, phase="downloading", total=100)
    await jobs.set_progress(db_session, job_id=job.id, done=42, total=100)
    await db_session.commit()
    db_session.expire_all()

    # 실행
    rows = await embedded_serving.list_rows(db_session, settings=settings)

    # 확인
    row = next(row for row in rows if row.model.key == "d1-2b")
    assert (row.state, row.phase, row.done_bytes) == ("downloading", "downloading", 42)


@pytest.mark.parametrize(
    ("server", "running", "phase", "detail"),
    [
        (None, None, LoadPhase.NO_SUPERVISOR, ""),
        (None, {}, LoadPhase.STARTING, ""),
        (None, {"embedding": True}, LoadPhase.STARTING, ""),
        (None, {"embedding": False}, LoadPhase.STOPPED, "storage/logs/model-embedding.log"),
        (
            ServerState(phase=ServerPhase.LOADING, model="bge-m3"),
            {"embedding": True},
            LoadPhase.LOADING,
            "",
        ),
        (
            ServerState(phase=ServerPhase.READY, model="bge-m3"),
            {"embedding": True},
            LoadPhase.READY,
            "",
        ),
        (
            ServerState(phase=ServerPhase.FAILED, model="bge-m3", detail="메모리가 모자람"),
            {"embedding": True},
            LoadPhase.FAILED,
            "메모리가 모자람",
        ),
        (
            ServerState(phase=ServerPhase.FAILED, detail="다른 프로그램"),
            {"embedding": True},
            LoadPhase.FAILED,
            "다른 프로그램",
        ),
        # 바꾸는 동안 앞 모델의 서버가 아직 포트를 쥐고 있다
        (
            ServerState(phase=ServerPhase.READY, model="other"),
            {"embedding": True},
            LoadPhase.STARTING,
            "",
        ),
    ],
)
def test_load_phase_reads_server_and_supervisor(
    server: ServerState | None, running: dict | None, phase: LoadPhase, detail: str
):
    # 준비
    choice = ModelChoice(ConnectionRole.EMBEDDING, device="cpu")

    # 실행 · 확인
    assert embedded_serving._load_phase(choice, server=server, running=running) == (phase, detail)


def test_load_writes_wanted_state(settings):
    # 준비
    _have_files(settings, CATALOG["bge-m3"])

    # 실행
    choice = embedded_serving.load(settings, key="bge-m3", device="mps")

    # 확인
    assert embedded_models.load_choices(settings) == {ConnectionRole.EMBEDDING: choice}


def test_load_replaces_other_model_of_same_role(settings, monkeypatch: pytest.MonkeyPatch):
    # 준비: 같은 역할의 다른 모델(가짜)이 로드되어 있다
    other = dataclasses.replace(CATALOG["d1-2b"], key="other")
    monkeypatch.setitem(CATALOG, "other", other)
    monkeypatch.setitem(MODELS_OF_ROLE, ConnectionRole.DECISION_MODEL, ("d1-2b", "other"))
    _have_files(settings, other)
    _have_files(settings, CATALOG["d1-2b"])
    embedded_serving.load(settings, key="other", device="mps")

    # 실행
    embedded_serving.load(settings, key="d1-2b", device="cpu")

    # 확인
    chosen = embedded_models.load_choices(settings)[ConnectionRole.DECISION_MODEL]
    assert (chosen.model.key, chosen.device) == ("d1-2b", "cpu")


def test_load_raises_conflict_when_on_other_device(settings):
    # 준비
    _have_files(settings, CATALOG["bge-m3"])
    embedded_serving.load(settings, key="bge-m3", device="mps")

    # 실행 · 확인
    with pytest.raises(ConflictError):
        embedded_serving.load(settings, key="bge-m3", device="cpu")


def test_load_raises_invalid_input_before_download(settings):
    # 실행 · 확인
    with pytest.raises(InvalidInputError):
        embedded_serving.load(settings, key="bge-m3", device="mps")


def test_load_raises_invalid_input_for_unknown_device(settings):
    # 준비
    _have_files(settings, CATALOG["bge-m3"])

    # 실행 · 확인
    with pytest.raises(InvalidInputError):
        embedded_serving.load(settings, key="bge-m3", device="cuda:7")


def test_load_raises_not_found_for_unknown_model(settings):
    # 실행 · 확인
    with pytest.raises(NotFoundError):
        embedded_serving.load(settings, key="없음", device="mps")


def test_unload_clears_wanted_state(settings):
    # 준비
    _have_files(settings, CATALOG["bge-m3"])
    embedded_serving.load(settings, key="bge-m3", device="mps")

    # 실행
    role = embedded_serving.unload(settings, key="bge-m3")

    # 확인
    assert role is ConnectionRole.EMBEDDING
    assert embedded_models.load_choices(settings) == {}


def test_unload_raises_conflict_when_not_loaded(settings):
    # 실행 · 확인
    with pytest.raises(ConflictError):
        embedded_serving.unload(settings, key="bge-m3")


async def test_start_download_raises_conflict_when_already_downloaded(db_session, settings):
    # 준비
    _have_files(settings, CATALOG["bge-m3"])

    # 실행 · 확인
    with pytest.raises(ConflictError):
        await embedded_serving.start_download(db_session, settings=settings, key="bge-m3")


async def test_start_download_raises_conflict_when_downloading(db_session, settings):
    # 준비
    await embedded_serving.start_download(db_session, settings=settings, key="bge-m3")

    # 실행 · 확인
    with pytest.raises(ConflictError):
        await embedded_serving.start_download(db_session, settings=settings, key="bge-m3")


async def test_stop_download_cancels_waiting_job(db_session, settings):
    # 준비
    job = await embedded_serving.start_download(db_session, settings=settings, key="bge-m3")

    # 실행
    await embedded_serving.stop_download(db_session, key="bge-m3")

    # 확인
    assert (await _status_of(job)).status == JobStatus.CANCELED


async def test_stop_download_raises_conflict_when_nothing_downloads(db_session, settings):
    # 실행 · 확인
    with pytest.raises(ConflictError):
        await embedded_serving.stop_download(db_session, key="bge-m3")


def _hub(content: bytes = CONTENT) -> httpx.MockTransport:
    return httpx.MockTransport(lambda _request: httpx.Response(200, content=content))


async def _download_job(db: AsyncSession, monkeypatch: pytest.MonkeyPatch, settings) -> Job:
    """가짜 모델을 목록에 넣고 받기 작업을 넣는다."""
    monkeypatch.setitem(CATALOG, "small", _small_model())
    return await embedded_serving.start_download(db, settings=settings, key="small")


async def _status_of(job: Job) -> Job:
    async with get_sessionmaker()() as session:
        return await jobs.get_job(session, job_id=job.id)


async def test_run_download_job_downloads_files_and_finishes(
    db_session, settings, monkeypatch: pytest.MonkeyPatch
):
    # 준비
    job = await _download_job(db_session, monkeypatch, settings)

    # 실행
    await embedded_serving.run_download_job(job, transport=_hub())

    # 확인
    done = await _status_of(job)
    assert done.status == JobStatus.DONE
    assert (settings.embedded_models_path / "small" / "w.bin").read_bytes() == CONTENT
    assert embedded_models.has_files(settings, CATALOG["small"])


async def test_run_download_job_installs_missing_packages_first(
    db_session, settings, monkeypatch: pytest.MonkeyPatch
):
    # 준비: 패키지가 없다가 설치하면 생긴다
    job = await _download_job(db_session, monkeypatch, settings)
    installed: list[bool] = []
    monkeypatch.setattr(
        embedded_models, "missing_packages", lambda _models: [] if installed else ["torch"]
    )
    monkeypatch.setattr(
        embedded_models, "install_packages", lambda *, should_stop: installed.append(True)
    )

    # 실행
    await embedded_serving.run_download_job(job, transport=_hub())

    # 확인
    assert installed == [True]
    assert (await _status_of(job)).status == JobStatus.DONE


async def test_run_download_job_fails_with_reason_when_hash_differs(
    db_session, settings, monkeypatch: pytest.MonkeyPatch
):
    # 준비
    job = await _download_job(db_session, monkeypatch, settings)

    # 실행
    await embedded_serving.run_download_job(job, transport=_hub(b"other bytes..."))

    # 확인
    failed = await _status_of(job)
    assert failed.status == JobStatus.FAILED
    assert failed.error == "파일이 다릅니다(sha256) · w.bin"


async def test_run_download_job_stops_when_asked(
    db_session, settings, monkeypatch: pytest.MonkeyPatch
):
    # 준비: 받는 도중 사람이 멈추라고 한다
    job = await _download_job(db_session, monkeypatch, settings)
    monkeypatch.setattr(embedded_serving, "PROGRESS_INTERVAL_S", 0.01)
    started = threading.Event()

    def wait_for_stop(
        _settings: Settings,
        _model: EmbeddedModel,
        progress: embedded_serving.DownloadProgress,
        *,
        transport: httpx.BaseTransport | None,
    ) -> None:
        started.set()
        progress.stop.wait(timeout=5)
        progress.advance(1)

    monkeypatch.setattr(embedded_serving, "_prepare", wait_for_stop)
    async with get_sessionmaker()() as session:
        await jobs.claim_next_job(session, worker=1)
        await jobs.request_cancel(session, job_id=job.id)
        await session.commit()

    # 실행
    await embedded_serving.run_download_job(job)

    # 확인
    assert started.is_set()
    assert (await _status_of(job)).status == JobStatus.CANCELED


async def test_run_download_job_stops_when_dent_is_stopping(
    db_session, settings, monkeypatch: pytest.MonkeyPatch
):
    # 준비: 받는 도중 작업 실행기가 종료 신호를 받는다(사람은 멈추라고 하지 않았다)
    job = await _download_job(db_session, monkeypatch, settings)
    monkeypatch.setattr(embedded_serving, "PROGRESS_INTERVAL_S", 0.01)
    stopping = threading.Event()
    monkeypatch.setattr(jobs, "_stopping", stopping)

    def wait_for_stop(
        _settings: Settings,
        _model: EmbeddedModel,
        progress: embedded_serving.DownloadProgress,
        *,
        transport: httpx.BaseTransport | None,
    ) -> None:
        stopping.set()
        progress.stop.wait(timeout=5)
        progress.advance(1)

    monkeypatch.setattr(embedded_serving, "_prepare", wait_for_stop)

    # 실행
    await embedded_serving.run_download_job(job)

    # 확인: 멈춤으로 끝나 다음 실행에 이어 받지 않는다
    assert (await _status_of(job)).status == JobStatus.CANCELED


async def test_cancel_leftover_downloads_stops_jobs_from_last_run_and_removes_parts(
    db_session, settings, monkeypatch: pytest.MonkeyPatch
):
    # 준비: 지난 실행에서 받다 만 작업 하나와 .part, 다 받은 파일 하나
    job = await _download_job(db_session, monkeypatch, settings)
    folder = settings.embedded_models_path / "small"
    folder.mkdir(parents=True)
    (folder / "w.bin.part").write_bytes(b"half")
    (folder / "done.bin").write_bytes(b"kept")

    # 실행
    count = await embedded_serving.cancel_leftover_downloads(db_session, settings=settings)

    # 확인: 받다 만 것만 지우고, 다시 [받기]를 누를 수 있다
    assert count == 1
    assert (await _status_of(job)).status == JobStatus.CANCELED
    assert not (folder / "w.bin.part").exists()
    assert (folder / "done.bin").exists()
    assert await embedded_serving.start_download(db_session, settings=settings, key="small")


def test_run_download_job_is_registered_in_worker():
    # 준비
    from tada import worker

    # 확인
    handler = worker.HANDLERS[(jobs.SYSTEM_MODULE, embedded_serving.DOWNLOAD_JOB_KIND)]
    assert handler is embedded_serving.run_download_job


def test_embedded_state_file_is_separate_from_trained_servers(tmp_path: Path):
    # 준비
    settings = Settings(_env_file=None, storage_dir=tmp_path)

    # 실행
    serving.write_embedded_state(settings, roles={"embedding": True})
    serving.write_server_state(settings, servers={3: False})

    # 확인
    assert serving.read_embedded_state(settings) == {"embedding": True}
    assert serving.read_server_state(settings) == {3: False}
    serving.remove_server_state(settings)
    assert serving.read_embedded_state(settings) is None
