"""학습한 모델 버전을 메모리에 로드하고 언로드하고, 로드한 버전으로 예측한다(TADA 화면과 스튜디오가 함께 쓴다).

원하는 상태는 system_loaded_models에 적고, 관리 프로세스(supervisor)가 몇 초마다 읽어 버전마다 모델 서버
(python -m tada.model_server trained)를 띄우거나 종료한다. 화면은 상태만 적고 프로세스를 직접 띄우지 않는다.
지금 단계는 그 버전의 모델 서버 /health(불러오는 중 · 로드됨 · 실패)와, 관리 프로세스가 적는 상태 파일
(storage/run/trained-servers.json: 서버가 도는지 · 멈췄는지)로 안다. 내장 모델의 서버도 같은 모양의 파일을 둔다
(embedded-servers.json, 로드는 system/embedded_serving.py).
같은 버전은 한 번만 로드하고, 버전 기록이나 데이터셋을 지우면 그 줄도 지워져 서버가 종료된다.
"""

import asyncio
import json
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import httpx
import psutil
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from tada.system import devices
from tada.system import training as training_service
from tada.system.config import LOOPBACK_HOST, Settings
from tada.system.exceptions import ConflictError, ExternalServiceError, InvalidInputError
from tada.system.models import Dataset, LoadedModel, TrainedModel, TrainingStatus
from tada.system.schemas import PREDICT_MAX_TEXTS, SEARCH_TOP_DEFAULT, SEARCH_TOP_MAX

# 로드한 버전의 모델 서버 포트: 화면 포트 + 이 값부터(내장 모델 서버는 + 1 · + 2를 쓴다)
PORT_OFFSET = 10

# 함께 로드할 수 있는 버전 수. 버전 하나가 GPU 메모리 1 GB 남짓이고 포트를 이만큼 잡아 둔다.
MAX_LOADED = 8

# 모델 서버에 단계를 묻는 시간 한도(초). 목록을 읽을 때마다 묻으므로 짧게 둔다.
HEALTH_TIMEOUT_S = 1.0

# 예측 요청의 시간 한도(초)
PREDICT_TIMEOUT_S = 30.0

# 관리 프로세스가 로드한 버전의 서버마다 상태를 적는 파일 (storage/run 안, 작업 실행기 상태 파일과 같은 자리)
STATE_FILE_NAME = "trained-servers.json"
EMBEDDED_STATE_FILE_NAME = "embedded-servers.json"
RUN_DIR_NAME = "run"

# 같은 관리 프로세스인지 가를 때 만든 시각이 달라도 되는 차이(초)
CREATE_TIME_TOLERANCE_S = 1.0

NOT_DONE_MESSAGE = "다 학습한 버전만 로드할 수 있습니다."
NO_FILES_MESSAGE = "파일이 없는 버전은 로드할 수 없습니다(정리 · 파일 지우기로 지움)."
NO_LABELS_MESSAGE = "라벨 이름이 없는 버전은 로드할 수 없습니다."
NO_VECTORS_MESSAGE = "문서 벡터가 없는 버전은 로드할 수 없습니다(학습을 끝까지 하지 못함)."
NOT_EMBEDDING_MESSAGE = "검색 임베딩 버전만 찾을 수 있습니다."
NOT_CLASSIFIER_MESSAGE = "문장 분류 버전만 예측할 수 있습니다."
UNKNOWN_DEVICE_MESSAGE = "이 PC에 없는 장치입니다 · {device}"
OTHER_DEVICE_MESSAGE = "이미 {device}에 로드되어 있습니다 · 언로드한 뒤 다시 로드하세요."
TOO_MANY_MESSAGE = f"버전은 {MAX_LOADED}개까지 로드합니다 · 다른 버전을 언로드한 뒤 로드하세요."
TRAINING_ON_GPU_MESSAGE = (
    "학습이 도는 동안에는 GPU에 로드하지 않습니다 · 끝난 뒤 로드하거나 cpu로 로드하세요."
)
NOT_LOADED_MESSAGE = "로드되어 있지 않은 버전입니다 · 먼저 로드하세요."
NOT_READY_MESSAGE = "버전이 아직 준비되지 않았습니다 · {phase}"
SERVER_FAILED_MESSAGE = "버전의 모델 서버에 묻지 못했습니다 · {detail}"
TOO_MANY_TEXTS_MESSAGE = f"한 번에 {PREDICT_MAX_TEXTS}문장까지 예측합니다."
TOP_RANGE_MESSAGE = f"위 문서 수는 1~{SEARCH_TOP_MAX}입니다."


class LoadPhase(StrEnum):
    """로드한 버전의 지금 단계."""

    # 관리 프로세스가 서버를 띄우는 중(아직 /health가 답하지 않음)
    STARTING = "starting"

    # 모델을 장치에 로드 중
    LOADING = "loading"

    # 로드됨 · 예측할 수 있음
    READY = "ok"

    # 로드하지 못함(까닭은 detail)
    FAILED = "failed"

    # 서버가 멈춤(로그 파일에 까닭)
    STOPPED = "stopped"

    # 관리 프로세스가 없어 서버를 띄우지 못함(uv run tada로 실행하지 않은 API 서버)
    NO_SUPERVISOR = "no_supervisor"


# 단계마다 화면 글
PHASE_WORDS = {
    LoadPhase.STARTING: "띄우는 중",
    LoadPhase.LOADING: "불러오는 중",
    LoadPhase.READY: "로드됨",
    LoadPhase.FAILED: "실패",
    LoadPhase.STOPPED: "멈춤",
    LoadPhase.NO_SUPERVISOR: "관리 프로세스 없음",
}


@dataclass(frozen=True)
class LoadedVersion:
    """로드한 버전 하나와 지금 단계."""

    # 로드한 줄 · 버전 기록 · 데이터셋 이름
    loaded: LoadedModel
    model: TrainedModel
    dataset_name: str

    # 지금 단계 · 까닭이나 값(실패 까닭 · 장치 글) · 장치 메모리(바이트, 모르면 None) · 불러온 초
    phase: LoadPhase
    detail: str
    memory_bytes: int | None
    load_seconds: float | None


@dataclass(frozen=True)
class ServerSpec:
    """관리 프로세스가 띄울 서버 하나(원하는 상태)."""

    # 로드한 번호 · 포트 · 장치 · 모델 폴더(절대 경로) · 최대 토큰 길이 · 로그 · 화면에 보일 이름
    loaded_id: int
    port: int
    device: str
    folder: Path
    max_len: int
    name: str


@dataclass(frozen=True)
class Prediction:
    """문장 하나의 예측."""

    # 넣은 문장 · 토큰(특수 토큰 포함, 잘린 뒤) · 잘린 토큰 수
    text: str
    tokens: list[str]
    cut: int

    # 라벨마다 (이름, logit, 확률), 확률이 높은 것부터
    labels: list[tuple[str, float, float]]


@dataclass(frozen=True)
class PredictResult:
    """예측 한 번의 결과."""

    # 문장마다 예측 · 모델 서버의 계산 시간(밀리초) · 최대 토큰 길이
    rows: list[Prediction]
    ms: float
    max_len: int


@dataclass(frozen=True)
class SearchRow:
    """질의 하나로 찾은 문서들(검색 임베딩 버전)."""

    # 넣은 질의 · 토큰 수(특수 토큰 포함, 잘린 뒤) · 잘린 토큰 수
    text: str
    tokens: int
    cut: int

    # 위 문서마다 (문서 번호, 점수), 점수가 높은 것부터
    hits: list[tuple[int, float]]


@dataclass(frozen=True)
class SearchResult:
    """찾기 한 번의 결과."""

    # 질의마다 찾은 문서 · 모델 서버의 계산 시간(밀리초) · 질의 최대 토큰 길이 · 찾은 문서 풀의 크기(학습 때 문서 수)
    rows: list[SearchRow]
    ms: float
    max_len: int
    documents: int


# ---------- 상태 파일 (관리 프로세스가 쓴다) ----------


def state_file(settings: Settings, name: str = STATE_FILE_NAME) -> Path:
    """관리 프로세스가 서버마다 상태를 적는 파일."""
    return settings.storage_path / RUN_DIR_NAME / name


def _write_state(path: Path, servers: dict[str, bool]) -> None:
    """서버마다 도는지(True) · 멈췄는지(False)를 적은 프로세스와 함께 적는다. 반쯤 쓴 파일을 읽지 않게 옮겨 넣는다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    me = psutil.Process()
    data = {"pid": me.pid, "created": me.create_time(), "servers": servers}
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(json.dumps(data), encoding="utf-8")
    temporary.replace(path)


def _read_state(path: Path) -> dict[str, bool] | None:
    """적어 둔 서버마다 상태. 파일이 없거나 적은 관리 프로세스가 끝났으면 None."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        process = psutil.Process(int(data["pid"]))
        if abs(process.create_time() - float(data["created"])) >= CREATE_TIME_TOLERANCE_S:
            return None
        return {str(key): bool(alive) for key, alive in data["servers"].items()}
    except (OSError, ValueError, TypeError, KeyError, psutil.Error):
        return None


def write_server_state(settings: Settings, *, servers: dict[int, bool]) -> None:
    """관리 프로세스가 로드한 번호마다 서버가 도는지 · 멈췄는지를 적는다."""
    _write_state(state_file(settings), {str(key): value for key, value in sorted(servers.items())})


def read_server_state(settings: Settings) -> dict[int, bool] | None:
    """로드한 번호마다 서버 상태. 파일이 없거나 적은 관리 프로세스가 끝났으면 None."""
    servers = _read_state(state_file(settings))
    return None if servers is None else {int(key): alive for key, alive in servers.items()}


def write_embedded_state(settings: Settings, *, roles: dict[str, bool]) -> None:
    """관리 프로세스가 내장 모델의 역할마다 서버가 도는지 · 멈췄는지를 적는다."""
    _write_state(state_file(settings, EMBEDDED_STATE_FILE_NAME), roles)


def read_embedded_state(settings: Settings) -> dict[str, bool] | None:
    """내장 모델의 역할마다 서버 상태. 파일이 없거나 적은 관리 프로세스가 끝났으면 None."""
    return _read_state(state_file(settings, EMBEDDED_STATE_FILE_NAME))


def remove_server_state(settings: Settings) -> None:
    """상태 파일을 지운다(관리 프로세스가 종료할 때)."""
    state_file(settings).unlink(missing_ok=True)
    state_file(settings, EMBEDDED_STATE_FILE_NAME).unlink(missing_ok=True)


# ---------- 로드 · 언로드 ----------


def model_path(settings: Settings, model: TrainedModel) -> Path | None:
    """버전의 모델 파일 폴더(절대 경로). 파일을 지웠거나 없으면 None."""
    if model.folder is None:
        return None
    folder = settings.storage_path / model.folder
    return folder if (folder / "config.json").is_file() else None


async def load(
    db: AsyncSession,
    *,
    settings: Settings,
    dataset_id: int,
    number: int,
    device: str,
    training_active: bool,
) -> LoadedModel:
    """버전을 로드한다(원하는 상태를 적음). 같은 장치에 이미 로드되어 있으면 그 줄. 커밋한다.

    데이터셋 · 버전이 없으면 NotFoundError. 다 학습하지 않았거나 파일 · 라벨 이름이 없거나 없는 장치면 InvalidInputError.
    다른 장치에 로드되어 있거나, 너무 많이 로드했거나, 학습이 도는데 GPU에 로드하려 하면 ConflictError.
    training_active는 부른 쪽이 잰다(학습이 기다리거나 도는지).
    """
    model = await training_service.get_model(db, dataset_id=dataset_id, number=number)
    if model.status != TrainingStatus.DONE:
        raise InvalidInputError(NOT_DONE_MESSAGE)
    folder = model_path(settings, model)
    if folder is None:
        raise InvalidInputError(NO_FILES_MESSAGE)
    if training_service.task_of(model) == training_service.TASK_EMBEDDING:
        if not (folder / training_service.VECTORS_FILE).is_file():
            raise InvalidInputError(NO_VECTORS_MESSAGE)
    elif not model.settings.get("label_names"):
        raise InvalidInputError(NO_LABELS_MESSAGE)
    found = next((item for item in devices.list_devices() if item.key == device), None)
    if found is None:
        raise InvalidInputError(UNKNOWN_DEVICE_MESSAGE.format(device=device))
    existing = await db.scalar(select(LoadedModel).where(LoadedModel.trained_model_id == model.id))
    if existing is not None:
        if existing.device != device:
            raise ConflictError(OTHER_DEVICE_MESSAGE.format(device=existing.device))
        return existing
    if training_active and found.is_gpu:
        raise ConflictError(TRAINING_ON_GPU_MESSAGE)
    taken = set(await db.scalars(select(LoadedModel.port)))
    if len(taken) >= MAX_LOADED:
        raise ConflictError(TOO_MANY_MESSAGE)
    port = next(
        settings.port + PORT_OFFSET + slot
        for slot in range(MAX_LOADED)
        if settings.port + PORT_OFFSET + slot not in taken
    )
    loaded = LoadedModel(trained_model_id=model.id, device=device, port=port)
    db.add(loaded)
    await db.commit()
    return loaded


async def unload(db: AsyncSession, *, dataset_id: int, number: int) -> bool:
    """버전을 언로드한다(관리 프로세스가 서버를 종료한다). 로드되어 있지 않았으면 False. 커밋한다. 버전이 없으면 NotFoundError."""
    model = await training_service.get_model(db, dataset_id=dataset_id, number=number)
    loaded = await db.scalar(select(LoadedModel).where(LoadedModel.trained_model_id == model.id))
    if loaded is None:
        return False
    await db.delete(loaded)
    await db.commit()
    return True


async def unload_all(db: AsyncSession) -> int:
    """로드한 버전을 모두 언로드한다(TADA를 실행할 때: 종료하면 언로드한 것으로 보고 다음 실행에 다시 로드하지 않는다). 언로드한 수. 커밋한다."""
    rows = list(await db.scalars(select(LoadedModel)))
    for row in rows:
        await db.delete(row)
    await db.commit()
    return len(rows)


async def loaded_model_ids(db: AsyncSession) -> set[int]:
    """로드된 버전 기록 번호들(정리 · 지우기가 건너뛴다)."""
    return set(await db.scalars(select(LoadedModel.trained_model_id)))


async def count_loaded(db: AsyncSession) -> int:
    """로드한 버전 수."""
    return int(await db.scalar(select(func.count()).select_from(LoadedModel)) or 0)


# ---------- 지금 단계 ----------


async def list_loaded(
    db: AsyncSession, *, settings: Settings, transport: httpx.AsyncBaseTransport | None = None
) -> list[LoadedVersion]:
    """로드한 버전과 지금 단계(모델 서버에 함께 묻는다). 로드한 순서대로."""
    rows = list(
        await db.execute(
            select(LoadedModel, TrainedModel, Dataset.name)
            .join(TrainedModel, TrainedModel.id == LoadedModel.trained_model_id)
            .join(Dataset, Dataset.id == TrainedModel.dataset_id)
            .order_by(LoadedModel.id)
        )
    )
    if not rows:
        return []
    servers = read_server_state(settings)
    async with httpx.AsyncClient(timeout=HEALTH_TIMEOUT_S, transport=transport) as client:
        healths = await asyncio.gather(*(_health(client, loaded.port) for loaded, _m, _n in rows))
    return [
        _with_phase(loaded, model, name, health=health, servers=servers)
        for (loaded, model, name), health in zip(rows, healths, strict=True)
    ]


def server_specs(settings: Settings, versions: list[LoadedVersion]) -> list[ServerSpec]:
    """관리 프로세스가 띄울 서버들. 파일을 그사이 지운 버전은 뺀다."""
    specs = []
    for version in versions:
        folder = model_path(settings, version.model)
        if folder is None:
            continue
        specs.append(
            ServerSpec(
                loaded_id=version.loaded.id,
                port=version.loaded.port,
                device=version.loaded.device,
                folder=folder,
                max_len=int(version.model.settings.get("max_len") or 0),
                name=f"{version.dataset_name} #{version.model.number}",
            )
        )
    return specs


async def _health(client: httpx.AsyncClient, port: int) -> dict[str, Any] | None:
    """그 포트의 모델 서버 /health. 답하지 않으면 None."""
    try:
        response = await client.get(f"http://{LOOPBACK_HOST}:{port}/health")
        response.raise_for_status()
        return response.json()
    except (httpx.HTTPError, ValueError):
        return None


def _with_phase(
    loaded: LoadedModel,
    model: TrainedModel,
    name: str,
    *,
    health: dict[str, Any] | None,
    servers: dict[int, bool] | None,
) -> LoadedVersion:
    """모델 서버의 답과 관리 프로세스의 상태로 단계를 정한다."""
    memory: int | None = None
    load_s: float | None = None
    detail = ""
    if health is not None:
        status = str(health.get("status") or "")
        detail = str(health.get("detail") or health.get("device") or "")
        memory = health.get("memory_bytes")
        load_s = health.get("load_s")
        phase = {
            "ok": LoadPhase.READY,
            "failed": LoadPhase.FAILED,
        }.get(status, LoadPhase.LOADING)
        if phase is LoadPhase.READY:
            detail = str(health.get("device") or "")
    elif servers is None:
        phase = LoadPhase.NO_SUPERVISOR
    elif servers.get(loaded.id) is False:
        phase = LoadPhase.STOPPED
        detail = f"storage/logs/{log_name(loaded.id)}"
    else:
        phase = LoadPhase.STARTING
    return LoadedVersion(
        loaded=loaded,
        model=model,
        dataset_name=name,
        phase=phase,
        detail=detail,
        memory_bytes=int(memory) if isinstance(memory, int | float) else None,
        load_seconds=float(load_s) if isinstance(load_s, int | float) else None,
    )


def log_name(loaded_id: int) -> str:
    """로드한 버전 서버의 로그 파일 이름(storage/logs 안)."""
    return f"model-trained-{loaded_id}.log"


# ---------- 예측 ----------


async def _ask_server(
    db: AsyncSession,
    *,
    model: TrainedModel,
    path: str,
    body: dict[str, Any],
    transport: httpx.AsyncBaseTransport | None,
) -> dict[str, Any]:
    """로드한 버전의 모델 서버에 묻는다. 로드되어 있지 않거나 준비 전이면 ConflictError, 답하지 않으면 ExternalServiceError."""
    loaded = await db.scalar(select(LoadedModel).where(LoadedModel.trained_model_id == model.id))
    if loaded is None:
        raise ConflictError(NOT_LOADED_MESSAGE)
    url = f"http://{LOOPBACK_HOST}:{loaded.port}"
    async with httpx.AsyncClient(timeout=PREDICT_TIMEOUT_S, transport=transport) as client:
        health = await _health(client, loaded.port)
        if health is None or health.get("status") != LoadPhase.READY:
            phase = PHASE_WORDS[LoadPhase.LOADING if health else LoadPhase.STARTING]
            raise ConflictError(NOT_READY_MESSAGE.format(phase=phase))
        try:
            response = await client.post(f"{url}{path}", json=body)
            response.raise_for_status()
            return response.json()
        except (httpx.HTTPError, ValueError) as error:
            raise ExternalServiceError(SERVER_FAILED_MESSAGE.format(detail=error)) from None


async def predict(
    db: AsyncSession,
    *,
    settings: Settings,
    dataset_id: int,
    number: int,
    texts: list[str],
    transport: httpx.AsyncBaseTransport | None = None,
) -> PredictResult:
    """로드한 버전으로 문장들을 예측한다(학습과 같은 토크나이저 · 최대 길이 · 라벨 차례).

    버전이 없으면 NotFoundError, 문장이 너무 많거나 분류 버전이 아니면 InvalidInputError,
    로드되어 있지 않거나 준비 전이면 ConflictError, 모델 서버가 답하지 않으면 ExternalServiceError.
    """
    if len(texts) > PREDICT_MAX_TEXTS:
        raise InvalidInputError(TOO_MANY_TEXTS_MESSAGE)
    model = await training_service.get_model(db, dataset_id=dataset_id, number=number)
    if training_service.task_of(model) != training_service.TASK_CLASSIFICATION:
        raise InvalidInputError(NOT_CLASSIFIER_MESSAGE)
    names = [str(name) for name in model.settings.get("label_names") or []]
    body = await _ask_server(
        db, model=model, path="/v1/classify", body={"texts": texts}, transport=transport
    )
    rows = []
    for text, row in zip(texts, body["rows"], strict=True):
        labels = [
            (names[i] if i < len(names) else str(i), float(logit), float(prob))
            for i, (logit, prob) in enumerate(zip(row["logits"], row["probs"], strict=True))
        ]
        labels.sort(key=lambda item: -item[2])
        rows.append(
            Prediction(text=text, tokens=list(row["tokens"]), cut=int(row["cut"]), labels=labels)
        )
    max_len = int(model.settings.get("max_len") or body.get("max_len") or 0)
    return PredictResult(rows=rows, ms=float(body.get("ms") or 0), max_len=max_len)


async def search(
    db: AsyncSession,
    *,
    dataset_id: int,
    number: int,
    texts: list[str],
    top: int = SEARCH_TOP_DEFAULT,
    transport: httpx.AsyncBaseTransport | None = None,
) -> SearchResult:
    """로드한 검색 임베딩 버전으로 질의마다 문서를 찾는다(학습이 끝날 때 저장한 문서 벡터에서, 점수가 높은 것부터).

    버전이 없으면 NotFoundError, 질의가 너무 많거나 위 문서 수가 범위 밖이거나 검색 버전이 아니면 InvalidInputError,
    로드되어 있지 않거나 준비 전이면 ConflictError, 모델 서버가 답하지 않으면 ExternalServiceError.
    """
    if len(texts) > PREDICT_MAX_TEXTS:
        raise InvalidInputError(TOO_MANY_TEXTS_MESSAGE)
    if not 1 <= top <= SEARCH_TOP_MAX:
        raise InvalidInputError(TOP_RANGE_MESSAGE)
    model = await training_service.get_model(db, dataset_id=dataset_id, number=number)
    if training_service.task_of(model) != training_service.TASK_EMBEDDING:
        raise InvalidInputError(NOT_EMBEDDING_MESSAGE)
    body = await _ask_server(
        db, model=model, path="/v1/search", body={"texts": texts, "top": top}, transport=transport
    )
    rows = [
        SearchRow(
            text=text,
            tokens=int(row["tokens"]),
            cut=int(row["cut"]),
            hits=[(int(document), float(score)) for document, score in row["hits"]],
        )
        for text, row in zip(texts, body["rows"], strict=True)
    ]
    return SearchResult(
        rows=rows,
        ms=float(body.get("ms") or 0),
        max_len=int(body.get("max_len") or 0),
        documents=int(body.get("documents") or 0),
    )
