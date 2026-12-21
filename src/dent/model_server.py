"""모델 서버: python -m dent.model_server embedding|decision_model · python -m dent.model_server trained --port … --folder …

관리 프로세스가 로드해 둔 내장 모델(system/embedded_models.py, storage/models/choices.json)마다 하나씩 띄운다. 127.0.0.1의 PORT+1(임베딩) ·
PORT+2(판정 모델)에서 연다. 실행하자마자 /health로 단계를 알리고, 뒤에서 파일 확인 → 장치 확인 → 불러오기 → 준비됨으로 간다.
준비되기 전의 다른 요청에는 503을 준다. 실패해도 끝나지 않고 /health에 까닭을 둔다(홈의 모델 칸에 보인다).

- 파일: 받기 작업이 받아 둔 것을 쓴다. 확인한 기록이 없으면 sha256으로 같은 모델인지 확인한다(처음 한 번).
- 장치: 고른 장치(cuda:N · mps · cpu)가 없으면 말없이 바꾸지 않고 실패로 둔다(예: GPU 2번 없음).

- 임베딩(bge-m3): OpenAI 호환 POST /v1/embeddings · GET /v1/models. dense 1,024차원(첫 토큰, 길이 1로 정규화).
- 판정 모델(d1-2B): HTTP 서버가 없는 모델이라 model.system_one을 같은 모양의 POST /v1/systemone으로 감싼다.
  모델 코드는 받은 폴더의 .py를 실행한다(커밋 · sha256을 맞춘 파일만).
- 학습한 버전(trained): DENT가 학습한 분류 버전 하나를 로드해 POST /v1/classify(토큰 · 잘림 · logit · 확률)로 예측한다.
  관리 프로세스가 로드한 버전(system_loaded_models)마다 하나씩 띄우고 종료한다(system/serving.py). 포트 · 폴더 · 장치는 인자로 받는다.

torch · torchvision · transformers는 쓸 때만 설치하는 패키지라 불러오기 단계에서만 import한다.
모델은 모델 폴더에서만 읽고(허깅페이스 캐시를 쓰지 않는다) 인터넷에 나가지 않는다.
"""

import argparse
import asyncio
import json
import logging
import math
import os
import sys
import threading
import time
from collections.abc import Awaitable, Callable, Iterator, MutableMapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import uvicorn
from fastapi import FastAPI, HTTPException, Request, status
from pydantic import BaseModel, Field

from dent.system import devices, embedded_models, search_inference
from dent.system.config import LOOPBACK_HOST, Settings, get_settings
from dent.system.embedded_models import APP_NAME, EmbeddedModel, Layout, ModelChoice, ServerPhase
from dent.system.exceptions import ExternalServiceError, StartupError
from dent.system.logging import report_startup_error, setup_logging
from dent.system.models import ConnectionRole
from dent.system.ranking import top_indices
from dent.system.schemas import PREDICT_MAX_TEXTS, SEARCH_TOP_DEFAULT, SEARCH_TOP_MAX

logger = logging.getLogger("dent.model_server")

# ASGI 앱의 모양 (uvicorn · FastAPI가 부르는 함수)
Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
AsgiApp = Callable[[Scope, Receive, Send], Awaitable[None]]

# 역할마다 로그 줄 앞의 이름과 로그 파일 이름
LABELS = {ConnectionRole.EMBEDDING: "임베딩 모델", ConnectionRole.DECISION_MODEL: "판정 모델"}
PROCESS_NAMES = {
    ConnectionRole.EMBEDDING: "model-embedding",
    ConnectionRole.DECISION_MODEL: "model-decision-model",
}

# 준비되기 전 요청에 주는 답
NOT_READY_DETAIL = "모델을 준비하는 중입니다."

# 불러오기가 예상 밖의 까닭으로 실패했을 때 /health에 두는 까닭 (자세한 것은 로그 파일에)
LOAD_FAILED_DETAIL = "모델을 불러오지 못했습니다. storage/logs의 로그를 확인하세요."

# 되밀 때 · 기다리다 떠난 요청의 까닭
BUSY_DETAIL = "모델 서버가 바쁩니다. 잠시 뒤에 다시 보내 주세요."
GONE_DETAIL = "요청한 쪽이 기다리다 떠났습니다."

# 장치 문제로 로드하지 못했을 때의 까닭
NO_APPLE_GPU_MESSAGE = "Apple GPU를 쓸 수 없습니다"
NO_GPU_MESSAGE = "GPU를 쓸 수 없습니다 · 설치된 PyTorch가 GPU판이 아니거나 드라이버가 없습니다"
MISSING_GPU_MESSAGE = "GPU {index}번이 없습니다 · 이 PC의 GPU {count}개"
UNKNOWN_DEVICE_MESSAGE = "모르는 장치입니다 · {device}"
OUT_OF_MEMORY_MESSAGE = "메모리가 모자라 {device}에 로드하지 못했습니다"

# 학습한 버전 역할의 이름(/health의 role · 명령 인자)
TRAINED_ROLE = "trained"

# 학습한 버전: 한 요청에 받을 문장 수 상한(API와 같은 값)
CLASSIFY_MAX_INPUTS = PREDICT_MAX_TEXTS

# 검색 임베딩 버전: 질의마다 돌려줄 위 문서 수(기본 · 상한, API와 같은 값)
SEARCH_DEFAULT_TOP = SEARCH_TOP_DEFAULT
SEARCH_MAX_TOP = SEARCH_TOP_MAX

# 검색 임베딩 버전 폴더의 파일: 모양 · 문서 벡터 · 문서 번호 (학습 프로세스 dent.trainer가 남긴다)
TASK_EMBEDDING = "embedding"
VERSION_FILE = "dent-version.json"
VECTORS_FILE = "vectors.npy"
VECTOR_IDS_FILE = "vectors.json"

# 불러오기 함수: (모델 폴더, 폴더 모양, 장치) → (모델의 앱, /health에 더 실을 값)
Loader = Callable[[Path, Layout, str], tuple[AsgiApp, dict[str, Any]]]

# 남은 시간을 싣기 시작하는 시간(초). 처음 몇 초는 속도가 흔들려 싣지 않는다.
ETA_MIN_ELAPSED_S = 3.0

# 받은 폴더의 모델 코드(.py)를 transformers가 옮겨 불러오는 폴더 (storage/models 안)
MODULES_FOLDER = ".modules"

# 종료할 때 받은 요청을 마치기까지 기다리는 최대 시간(초)
GRACEFUL_SHUTDOWN_S = 5

# ---------- 임베딩 (bge-m3) ----------

# 한 요청에 받을 문장 수 상한. DENT는 128개씩 보낸다.
EMBEDDING_MAX_INPUTS = 512
# bge-m3가 읽을 수 있는 최대 토큰 수. 더 긴 문장은 잘라서 계산한다.
EMBEDDING_MAX_TOKENS = 8192
# GPU에 한 번에 넣는 크기. 가장 긴 문장 길이 × 문장 수가 이 값을 넘지 않게 묶어 메모리를 일정하게 둔다.
EMBEDDING_BATCH_TOKEN_BUDGET = 8192
# 한 번에 넣는 문장 수 상한. Apple M4에서 평균 64토큰 문장으로 16개 묶음이 가장 빨랐다(32개보다 조금 빠름).
EMBEDDING_MAX_BATCH_SIZE = 16
# 불러온 뒤 한 번 계산해 GPU 커널을 미리 준비하는 문장
WARMUP_TEXT = "준비"

# 되밀기: 기다리는 요청이 이만큼 많거나, 늘 걸리는 시간으로 어림한 기다림이 이보다 길면 받지 않고
# 503 + Retry-After로 나중에 다시 오라고 한다. 기다린 시간도 클라이언트의 요청 시간 한도(30초)에 들어가므로
# 그 절반 아래에서 끊는다. 작업 실행기 여럿이 이 서버를 함께 쓸 때 시간 초과로 실패하지 않게.
MAX_PENDING_REQUESTS = 16
MAX_QUEUE_WAIT_S = 15.0

# Retry-After의 범위(초)
MIN_RETRY_AFTER_S = 1
MAX_RETRY_AFTER_S = 30

# 요청 하나의 계산 시간 어림: 처음 값(초)과, 새로 잰 값에 주는 무게(최근 값을 더 믿는 이동 평균)
INITIAL_ENCODE_S = 1.0
ENCODE_TIME_WEIGHT = 0.3


@dataclass(frozen=True)
class TrainedServed:
    """로드한 학습한 버전(/health의 모델 칸). 받을 파일이 없어 크기는 0이다."""

    # 화면에 보일 이름 (데이터셋 #버전)
    key: str

    # 역할 · 받을 바이트
    role: str = TRAINED_ROLE
    total_bytes: int = 0


class ModelState:
    """모델 서버의 지금 단계와 진행. 준비 스레드가 쓰고 /health가 읽는다(잠금으로 둘을 가른다)."""

    def __init__(self, model: EmbeddedModel | TrainedServed) -> None:
        self._lock = threading.Lock()

        # 이 서버의 모델
        self.model = model

        # 단계. 처음에는 파일이 있는지 보는 동안이라 불러오는 중으로 둔다.
        self.phase = ServerPhase.LOADING

        # 까닭이나 값 (실패 까닭 …). 없으면 ''
        self.detail = ""

        # 파일 확인: 잰 바이트 · 시작한 시각(time.monotonic)
        self.done_bytes = 0
        self.verify_started_at: float | None = None

        # 쓰는 장치 (예: 'cuda:1 · RTX 4090', 'mps', 'cpu'). 불러오기 전에는 None
        self.device: str | None = None

        # 준비된 뒤 /health에 더 싣는 값 (임베딩: dim, 판정 모델: loaded)
        self.ready_facts: dict[str, Any] = {}

    def verifying(self) -> None:
        """파일을 sha256으로 확인하기 시작한다. 진행을 0부터 잰다."""
        with self._lock:
            self.phase = ServerPhase.VERIFYING
            self.done_bytes = 0
            self.verify_started_at = time.monotonic()

    def progress(self, done_bytes: int) -> None:
        """잰 바이트(모든 파일 합)를 적는다."""
        with self._lock:
            self.done_bytes = done_bytes

    def loading(self, device: str) -> None:
        """모델을 불러오기 시작한다."""
        with self._lock:
            self.phase = ServerPhase.LOADING
            self.device = device

    def ready(self, facts: dict[str, Any]) -> None:
        """준비됐다. facts는 /health에 더 싣는다."""
        with self._lock:
            self.phase = ServerPhase.READY
            self.ready_facts = facts

    def failed(self, detail: str) -> None:
        """실패했다. 까닭은 /health에 둔다(서버는 끝나지 않는다)."""
        with self._lock:
            self.phase = ServerPhase.FAILED
            self.detail = detail

    def health(self) -> dict[str, Any]:
        """/health의 답: 앱 · 모델 · 단계 · 진행 · 장치 · 프로세스 번호."""
        with self._lock:
            body: dict[str, Any] = {
                "app": APP_NAME,
                "model": self.model.key,
                "role": getattr(self.model.role, "value", self.model.role),
                "status": self.phase.value,
                "detail": self.detail,
                "done_bytes": self.done_bytes,
                "total_bytes": self.model.total_bytes,
                "eta_s": self._eta_s(),
                "device": self.device,
                "pid": os.getpid(),
            }
            if self.phase is ServerPhase.READY:
                body |= self.ready_facts
            return body

    def _eta_s(self) -> int | None:
        """확인하는 중이면 지금까지의 속도로 어림한 남은 초. 아직 모르면 None."""
        if self.phase is not ServerPhase.VERIFYING or self.verify_started_at is None:
            return None
        elapsed = time.monotonic() - self.verify_started_at
        is_too_early = elapsed < ETA_MIN_ELAPSED_S or self.done_bytes <= 0
        if is_too_early:
            return None
        speed = self.done_bytes / elapsed
        return round((self.model.total_bytes - self.done_bytes) / speed)


class ModelApp:
    """준비되기 전에는 /health만 답하고(나머지는 503), 준비되면 모델의 앱으로 넘기는 ASGI 앱.

    준비(prepare)는 실행할 때 스레드 하나에서 돈다: 파일을 받고 모델을 불러와 모델의 앱을 돌려준다.
    """

    def __init__(self, state: ModelState, prepare: Callable[[ModelState], AsgiApp]) -> None:
        # 단계와 진행
        self.state = state

        # 준비 함수: 모델의 앱을 돌려준다. 실패하면 ExternalServiceError(까닭) 또는 다른 예외
        self._prepare = prepare

        # 준비된 모델의 앱. 준비 전에는 None
        self._inner: AsgiApp | None = None

        # 준비 스레드 (테스트가 끝나기를 기다린다)
        self.thread: threading.Thread | None = None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            await self._lifespan(receive, send)
            return
        if scope["type"] != "http":
            return
        if scope["path"] == "/health":
            await _send_json(send, status.HTTP_200_OK, self.state.health())
            return
        inner = self._inner
        if inner is None:
            body = {"detail": NOT_READY_DETAIL}
            await _send_json(send, status.HTTP_503_SERVICE_UNAVAILABLE, body)
            return
        await inner(scope, receive, send)

    def start(self) -> None:
        """준비 스레드를 띄운다. 서버를 종료할 때 기다리지 않게 daemon으로 둔다(받던 .part는 다음에 다시 받는다)."""
        self.thread = threading.Thread(target=self._run, name="prepare", daemon=True)
        self.thread.start()

    def _run(self) -> None:
        """준비를 돌리고, 실패하면 까닭을 /health에 둔다."""
        try:
            self._inner = self._prepare(self.state)
        except ExternalServiceError as error:
            logger.error("%s", error.message)
            self.state.failed(error.message)
        except Exception:
            logger.exception("모델을 불러오지 못했습니다.")
            self.state.failed(LOAD_FAILED_DETAIL)

    async def _lifespan(self, receive: Receive, send: Send) -> None:
        """실행할 때 준비 스레드를 띄우고, 종료할 때 바로 끝낸다."""
        while True:
            message = await receive()
            if message["type"] == "lifespan.startup":
                self.start()
                await send({"type": "lifespan.startup.complete"})
            elif message["type"] == "lifespan.shutdown":
                await send({"type": "lifespan.shutdown.complete"})
                return


def prepare_model(
    state: ModelState,
    *,
    settings: Settings,
    choice: ModelChoice,
    loader: Loader,
    resolve_device: Callable[[str], tuple[str, str]],
) -> AsgiApp:
    """파일을 확인하고, 고른 장치를 확인해 모델을 불러온 뒤 모델의 앱을 돌려준다.

    패키지가 없거나, 파일이 없거나 다르거나, 장치가 없으면 ExternalServiceError(까닭).
    """
    model = state.model
    missing = embedded_models.missing_packages([model])
    if missing:
        raise ExternalServiceError(embedded_models.packages_missing_message(missing))
    folder = embedded_models.model_folder(settings, choice)
    layout = embedded_models.files_ready(settings, folder, model)
    if layout is None:
        logger.info("모델 파일을 확인합니다(sha256): %s", folder)
        state.verifying()
        layout = embedded_models.verify_files(settings, folder, model, on_progress=state.progress)
    device, label = resolve_device(choice.device)
    state.loading(label)
    started = time.perf_counter()
    app, facts = loader(folder, layout, device)
    logger.info("모델 준비: %s · %s · %.1f초", model.key, label, time.perf_counter() - started)
    state.ready(facts)
    return app


def resolve_torch_device(requested: str) -> tuple[str, str]:
    """고른 장치가 있는지 보고 (PyTorch 장치 글자, 보이는 이름)을 돌려준다. 없으면 ExternalServiceError.

    예: 'cuda:1' → ('cuda:1', 'cuda:1 · RTX 4090'), 'mps' → ('mps', 'mps'), 'cpu' → ('cpu', 'cpu').
    """
    import torch

    if requested == "cpu":
        return "cpu", "cpu"
    if requested == "mps":
        if not torch.backends.mps.is_available():
            raise ExternalServiceError(NO_APPLE_GPU_MESSAGE)
        return "mps", "mps"
    if requested == "cuda" or requested.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise ExternalServiceError(NO_GPU_MESSAGE)
        index = int(requested.split(":", 1)[1]) if ":" in requested else 0
        count = torch.cuda.device_count()
        if index >= count:
            raise ExternalServiceError(MISSING_GPU_MESSAGE.format(index=index, count=count))
        name = devices.short_name(torch.cuda.get_device_name(index))
        return f"cuda:{index}", f"cuda:{index} · {name}"
    raise ExternalServiceError(UNKNOWN_DEVICE_MESSAGE.format(device=requested))


def _is_out_of_memory(error: BaseException) -> bool:
    """장치 메모리가 모자라 난 오류인지 (PyTorch는 CUDA · MPS 모두 글에 'out of memory'를 담는다)."""
    return "out of memory" in str(error).lower()


# ---------- 임베딩 (bge-m3) ----------


class EmbeddingRequest(BaseModel):
    """OpenAI 호환 임베딩 요청."""

    # 모델 이름. 비우면 이 서버의 모델로 본다.
    model: str | None = None

    # 문장 하나 또는 문장 목록
    input: str | list[str] = Field(min_length=1)

    # 벡터 형식. 숫자 목록(float)만 지원한다.
    encoding_format: Literal["float"] = "float"


class Encoder:
    """bge-m3 모델과 토크나이저. GPU 계산은 한 번에 하나씩만 한다."""

    def __init__(self, folder: Path, device: str) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer
        from transformers.utils import logging as transformers_logging

        # 불러오기 진행 막대가 로그에 섞이지 않게 한다.
        transformers_logging.disable_progress_bar()

        self._torch = torch

        # 쓰는 장치
        self.device = device

        self.tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        # GPU는 반 정밀도로 빠르게, CPU는 반 정밀도가 느려 그대로 둔다.
        dtype = torch.float32 if device == "cpu" else torch.float16
        model = AutoModel.from_pretrained(folder, dtype=dtype, local_files_only=True)
        self.model = model.to(device).eval()

        # 벡터 차원
        self.dim: int = self.model.config.hidden_size
        self.encode([WARMUP_TEXT])

    def encode(self, texts: list[str]) -> tuple[list[list[float]], int]:
        """문장마다 정규화한 벡터와 전체 토큰 수를 돌려준다. 입력 순서를 지킨다."""
        torch = self._torch
        ids = self.tokenizer(texts, truncation=True, max_length=EMBEDDING_MAX_TOKENS)["input_ids"]
        vectors: list[list[float]] = [[] for _ in texts]
        # 길이가 비슷한 문장끼리 묶어 패딩을 줄인다.
        order = sorted(range(len(texts)), key=lambda i: len(ids[i]))
        with torch.inference_mode():
            for batch in _batches(order, lengths=[len(x) for x in ids]):
                padded = self.tokenizer.pad(
                    {"input_ids": [ids[i] for i in batch]}, return_tensors="pt"
                )
                output = self.model(
                    input_ids=padded["input_ids"].to(self.device),
                    attention_mask=padded["attention_mask"].to(self.device),
                )
                # bge-m3 dense 벡터는 첫 토큰(CLS)의 값을 길이 1로 정규화한 것이다.
                first = output.last_hidden_state[:, 0].float()
                normalized = torch.nn.functional.normalize(first, dim=-1)
                for i, vector in zip(batch, normalized.cpu().tolist(), strict=True):
                    vectors[i] = vector
        # 길이가 제각각인 묶음이 남긴 GPU 메모리를 돌려줘 메모리가 늘지 않게 한다.
        if self.device == "mps":
            torch.mps.empty_cache()
        return vectors, sum(len(x) for x in ids)


def _batches(order: list[int], *, lengths: list[int]) -> Iterator[list[int]]:
    """짧은 문장부터 차례로, 문장 수와 (가장 긴 길이 × 문장 수) 상한 안에서 묶는다."""
    batch: list[int] = []
    for i in order:
        # 짧은 순으로 정렬돼 있어서 지금 문장이 이 묶음에서 가장 길다.
        is_over_budget = lengths[i] * (len(batch) + 1) > EMBEDDING_BATCH_TOKEN_BUDGET
        if batch and (len(batch) == EMBEDDING_MAX_BATCH_SIZE or is_over_budget):
            yield batch
            batch = []
        batch.append(i)
    if batch:
        yield batch


class Backlog:
    """받은 요청의 줄: 기다리거나 계산 중인 수와 요청 하나의 계산 시간 어림. 되밀지 정한다."""

    def __init__(self) -> None:
        # 받았고 아직 끝나지 않은 요청 수
        self.pending = 0

        # 요청 하나의 계산 시간 어림(초)
        self.encode_s = INITIAL_ENCODE_S

    def retry_after(self) -> int | None:
        """지금 받으면 너무 오래 기다리게 되면 다시 올 때까지의 초, 받아도 되면 None."""
        expected_wait = self.pending * self.encode_s
        is_full = self.pending >= MAX_PENDING_REQUESTS or expected_wait > MAX_QUEUE_WAIT_S
        if not is_full:
            return None
        return math.ceil(min(max(expected_wait, MIN_RETRY_AFTER_S), MAX_RETRY_AFTER_S))

    def measured(self, seconds: float) -> None:
        """요청 하나를 계산한 시간을 어림에 더한다."""
        self.encode_s += ENCODE_TIME_WEIGHT * (seconds - self.encode_s)


def embedding_app(
    encode: Callable[[list[str]], tuple[list[list[float]], int]], *, name: str
) -> FastAPI:
    """OpenAI 호환 임베딩 앱: POST /v1/embeddings · GET /v1/models. encode는 한 스레드에서 돈다.

    여러 작업이 함께 보내면 차례로 계산한다(먼저 온 것부터). 기다리는 요청이 너무 많으면 503 + Retry-After로
    되밀고, 기다리다 클라이언트가 떠난 요청은 계산하지 않는다.
    """
    app = FastAPI(title=name)
    # GPU(MPS)는 여러 스레드가 동시에 쓰면 안전하지 않아서 계산 스레드를 하나만 둔다.
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="encode")
    # 계산 차례: 먼저 온 요청부터 하나씩. 차례가 오면 클라이언트가 아직 기다리는지 본다.
    turn = asyncio.Lock()
    backlog = Backlog()

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        """OpenAI 호환 모델 목록."""
        return {"object": "list", "data": [{"id": name, "object": "model", "owned_by": "dent"}]}

    @app.post("/v1/embeddings")
    async def create_embeddings(request: EmbeddingRequest, http: Request) -> dict[str, Any]:
        """문장마다 벡터를 돌려준다. 모델 이름이 다르면 404, 문장이 너무 많으면 422, 바쁘면 503."""
        if request.model and request.model != name:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"모델 '{request.model}'이 없습니다.")
        texts = [request.input] if isinstance(request.input, str) else request.input
        if len(texts) > EMBEDDING_MAX_INPUTS:
            message = f"한 요청에 {EMBEDDING_MAX_INPUTS}개까지 보낼 수 있습니다."
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, message)
        retry_after = backlog.retry_after()
        if retry_after is not None:
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                BUSY_DETAIL,
                headers={"Retry-After": str(retry_after)},
            )
        backlog.pending += 1
        try:
            async with turn:
                if await http.is_disconnected():
                    raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, GONE_DETAIL)
                started = time.monotonic()
                loop = asyncio.get_running_loop()
                vectors, tokens = await loop.run_in_executor(executor, encode, texts)
                backlog.measured(time.monotonic() - started)
        finally:
            backlog.pending -= 1
        return {
            "object": "list",
            "data": [
                {"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(vectors)
            ],
            "model": name,
            "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
        }

    return app


def load_embedding(folder: Path, _layout: Layout, device: str) -> tuple[AsgiApp, dict[str, Any]]:
    """bge-m3를 불러와 임베딩 앱과 /health에 실을 값(dim)을 돌려준다. 메모리가 모자라면 ExternalServiceError.

    bge-m3는 두 폴더 모양의 파일 자리가 같아 모양을 보지 않는다.
    """
    try:
        encoder = Encoder(folder, device)
    except Exception as error:
        if _is_out_of_memory(error):
            raise ExternalServiceError(OUT_OF_MEMORY_MESSAGE.format(device=device)) from None
        raise
    name = embedded_models.CATALOG["bge-m3"].served_name or "bge-m3"
    return embedding_app(encoder.encode, name=name), {"dim": encoder.dim}


# ---------- 판정 모델 (d1) ----------

# d1을 불러온 뒤 한 번 물어 커널을 미리 준비하는 판정
D1_WARMUP_STATE = {"text": "hello"}
D1_WARMUP_QUESTIONS = {
    "warmup": {
        "type": "choice",
        "instructions": "Is the text a greeting?",
        "criteria": {"yes": "A greeting.", "no": "Not a greeting."},
    }
}


class DecideRequest(BaseModel):
    """판정 요청 (/v1/systemone): 상태 하나와 이름 붙인 질문들. TypeSafe Jev 같은 판정 모델 서버와 같은 모양이다."""

    # 모델 이름(비우면 이 서버의 모델). 다른 이름이면 404
    model: str | None = None

    # 판정할 상태 (글 · JSON)
    state: Any

    # 이름 → 질문({type, instructions, criteria})
    questions: dict[str, Any] = Field(min_length=1)


def decision_app(decide: Callable[[Any, dict[str, Any]], dict[str, Any]], *, name: str) -> FastAPI:
    """판정 모델 앱: POST /v1/systemone. decide는 한 스레드에서 차례로 돈다(임베딩 앱과 같은 되밀기)."""
    app = FastAPI(title=name)
    # GPU(MPS)는 여러 스레드가 동시에 쓰면 안전하지 않아서 계산 스레드를 하나만 둔다.
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="decide")
    turn = asyncio.Lock()
    backlog = Backlog()

    @app.post("/v1/systemone")
    async def systemone(request: DecideRequest, http: Request) -> dict[str, Any]:
        """질문마다 답 · 확률을 돌려준다. 모델 이름이 다르면 404, 질문 모양이 틀리면 422, 바쁘면 503."""
        if request.model and request.model != name:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"모델 '{request.model}'이 없습니다.")
        retry_after = backlog.retry_after()
        if retry_after is not None:
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                BUSY_DETAIL,
                headers={"Retry-After": str(retry_after)},
            )
        backlog.pending += 1
        try:
            async with turn:
                if await http.is_disconnected():
                    raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, GONE_DETAIL)
                started = time.monotonic()
                loop = asyncio.get_running_loop()
                try:
                    found = await loop.run_in_executor(
                        executor, decide, request.state, request.questions
                    )
                except ValueError as error:
                    # d1은 질문 모양이 틀리면 까닭을 담은 ValueError를 낸다.
                    raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(error)) from None
                backlog.measured(time.monotonic() - started)
        finally:
            backlog.pending -= 1
        return {"model": name, "answers": found["answers"], "usage": found.get("usage", {})}

    return app


def load_d1(folder: Path, _layout: Layout, device: str) -> tuple[AsgiApp, dict[str, Any]]:
    """d1(LiquidAI) 판정 모델을 불러와 /v1/systemone 앱과 /health에 실을 값(loaded)을 돌려준다.

    모델 코드는 받은 폴더의 .py를 실행한다(커밋 · sha256을 맞춘 파일만). 메모리가 모자라면 ExternalServiceError.
    """
    import torch
    from transformers import AutoModel
    from transformers.utils import logging as transformers_logging

    transformers_logging.disable_progress_bar()
    model_key = "d1-2b"
    name = embedded_models.CATALOG[model_key].label
    # CPU는 반 정밀도 계산이 느려 그대로 풀어 쓴다(d1 안내와 같다).
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    try:
        model = AutoModel.from_pretrained(
            folder, trust_remote_code=True, dtype=dtype, local_files_only=True
        )
        model = model.to(device).eval()
        model.system_one(D1_WARMUP_STATE, D1_WARMUP_QUESTIONS)
    except Exception as error:
        if _is_out_of_memory(error):
            raise ExternalServiceError(OUT_OF_MEMORY_MESSAGE.format(device=device)) from None
        raise

    def decide(state: Any, questions: dict[str, Any]) -> dict[str, Any]:
        with torch.inference_mode():
            return model.system_one(state, questions)

    return decision_app(decide, name=name), {"loaded": [name]}


# ---------- 학습한 버전 (분류) ----------


class ClassifyRequest(BaseModel):
    """학습한 버전의 예측 요청."""

    # 문장들(한 번에 CLASSIFY_MAX_INPUTS까지)
    texts: list[str] = Field(min_length=1, max_length=CLASSIFY_MAX_INPUTS)


class Classifier:
    """학습한 분류 버전과 그 토크나이저(학습할 때 저장한 그대로). 계산은 한 번에 하나씩만 한다."""

    def __init__(self, folder: Path, device: str, max_len: int) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        from transformers.utils import logging as transformers_logging

        transformers_logging.disable_progress_bar()
        self._torch = torch

        # 쓰는 장치 · 학습 때의 최대 토큰 길이(더 긴 문장은 학습처럼 자른다)
        self.device = device
        self.max_len = max_len

        self.tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        # 버전은 반 정밀도로 저장했다. CPU는 반 정밀도 계산이 느려 그대로 풀어 쓴다.
        dtype = torch.float32 if device == "cpu" else torch.float16
        model = AutoModelForSequenceClassification.from_pretrained(
            folder, dtype=dtype, local_files_only=True
        )
        self.model = model.to(device).eval()
        self.classify([WARMUP_TEXT])

    def memory_bytes(self) -> int | None:
        """장치가 쓰는 메모리(바이트). CPU면 None."""
        torch = self._torch
        if self.device == "mps":
            return int(torch.mps.driver_allocated_memory())
        if self.device.startswith("cuda"):
            return int(torch.cuda.memory_allocated(self.device))
        return None

    def classify(self, texts: list[str]) -> dict[str, Any]:
        """문장마다 토큰(잘린 뒤) · 잘린 토큰 수 · logit · 확률과 계산 시간(밀리초)."""
        torch = self._torch
        started = time.perf_counter()
        full = self.tokenizer(texts)["input_ids"]
        encoded = self.tokenizer(
            texts, truncation=True, max_length=self.max_len, padding=True, return_tensors="pt"
        )
        with torch.inference_mode():
            logits = self.model(
                **{key: value.to(self.device) for key, value in encoded.items()}
            ).logits
            logits = logits.float()
            probs = torch.softmax(logits, dim=-1)
        rows = []
        for i, ids in enumerate(full):
            kept = [
                token
                for token, mask in zip(
                    encoded["input_ids"][i].tolist(),
                    encoded["attention_mask"][i].tolist(),
                    strict=True,
                )
                if mask
            ]
            rows.append(
                {
                    "tokens": self.tokenizer.convert_ids_to_tokens(kept),
                    "cut": max(0, len(ids) - len(kept)),
                    "logits": [round(value, 4) for value in logits[i].cpu().tolist()],
                    "probs": [round(value, 6) for value in probs[i].cpu().tolist()],
                }
            )
        return {
            "rows": rows,
            "ms": round((time.perf_counter() - started) * 1000, 2),
            "max_len": self.max_len,
        }


def classify_app(classify: Callable[[list[str]], dict[str, Any]], *, name: str) -> FastAPI:
    """학습한 버전의 앱: POST /v1/classify. 계산은 한 스레드에서 먼저 온 요청부터 하나씩 한다."""
    app = FastAPI(title=name)
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="classify")
    turn = asyncio.Lock()

    @app.post("/v1/classify")
    async def run_classify(request: ClassifyRequest) -> dict[str, Any]:
        """문장마다 토큰 · 잘림 · logit · 확률."""
        async with turn:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(executor, classify, request.texts)

    return app


# ---------- 학습한 버전 (검색 임베딩) ----------


class SearchRequest(BaseModel):
    """검색 임베딩 버전의 검색 요청."""

    # 질의들(한 번에 CLASSIFY_MAX_INPUTS까지)
    texts: list[str] = Field(min_length=1, max_length=CLASSIFY_MAX_INPUTS)

    # 질의마다 돌려줄 위 문서 수
    top: int = Field(default=SEARCH_DEFAULT_TOP, ge=1, le=SEARCH_MAX_TOP)


def version_kind(folder: Path) -> dict[str, Any]:
    """버전 폴더의 모양 파일(dent-version.json). 없으면 문장 분류 버전({})."""
    path = folder / VERSION_FILE
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


class Embedder:
    """학습한 검색 임베딩 버전과 학습이 끝날 때 저장한 문서 벡터. 계산은 한 번에 하나씩만 한다."""

    def __init__(self, folder: Path, device: str, kind: dict[str, Any]) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer
        from transformers.utils import logging as transformers_logging

        transformers_logging.disable_progress_bar()
        self._torch = torch

        # 쓰는 장치 · 풀링(cls · mean) · 질의 최대 토큰 길이(학습과 같게 자른다)
        self.device = device
        self.pooling = str(kind.get("pooling") or "cls")
        self.max_len = int(kind.get("query_max_len") or EMBEDDING_MAX_TOKENS)
        self.doc_len = int(kind.get("doc_max_len") or EMBEDDING_MAX_TOKENS)

        self.tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        # 버전은 반 정밀도로 저장했다. CPU는 반 정밀도 계산이 느려 그대로 풀어 쓴다.
        dtype = torch.float32 if device == "cpu" else torch.float16
        self.model = AutoModel.from_pretrained(folder, dtype=dtype, local_files_only=True)
        self.model = self.model.to(device).eval()
        self.vectors = search_inference.load_vectors(folder / VECTORS_FILE, device)
        self.ids = [int(value) for value in json.loads((folder / VECTOR_IDS_FILE).read_text())]
        self.search([WARMUP_TEXT], 1)

    def memory_bytes(self) -> int | None:
        """장치가 쓰는 메모리(바이트). CPU면 None."""
        torch = self._torch
        if self.device == "mps":
            return int(torch.mps.driver_allocated_memory())
        if self.device.startswith("cuda"):
            return int(torch.cuda.memory_allocated(self.device))
        return None

    def _top_hits(self, scores: Any, top: int) -> list[list[float | int]]:
        """GPU에서는 상위 후보만 전송하고, 경계가 동점일 때만 그 줄을 모두 확인한다."""
        count = min(top, len(scores))
        if self.device != "cpu" and 0 < count < len(scores):
            values, indices = self._torch.topk(scores, count + 1)
            values = values.cpu().tolist()
            if values[count - 1] > values[count]:
                pairs = sorted(
                    zip(indices[:count].cpu().tolist(), values[:count], strict=True),
                    key=lambda pair: (-pair[1], pair[0]),
                )
                return [[self.ids[index], round(score, 4)] for index, score in pairs]
        full = scores.cpu().numpy()
        return [[self.ids[i], round(float(full[i]), 4)] for i in top_indices(full, count)]

    def encode_review(self, texts: list[str], query: bool) -> list[list[float]]:
        """학습 버전의 토크나이저·풀링과 질문/문서별 최대 길이를 유지한다."""
        vectors = []
        limit = self.max_len if query else self.doc_len
        with self._torch.inference_mode():
            for start in range(0, len(texts), 8):
                inputs = self.tokenizer(
                    texts[start : start + 8],
                    padding=True,
                    truncation=True,
                    max_length=limit,
                    return_tensors="pt",
                )
                values = search_inference.encode(
                    self.model,
                    inputs["input_ids"].to(self.device),
                    inputs["attention_mask"].to(self.device),
                    self.pooling,
                )
                vectors.extend(values.cpu().tolist())
        return vectors

    def search(self, texts: list[str], top: int) -> dict[str, Any]:
        """질의마다 토큰 수 · 잘린 토큰 수 · 위 top개 (문서 번호, 점수)와 계산 시간(밀리초)."""
        started = time.perf_counter()
        full = self.tokenizer(texts)["input_ids"]
        encoded = self.tokenizer(texts, truncation=True, max_length=self.max_len)["input_ids"]
        rows = []
        for ids, tokens in zip(full, encoded, strict=True):
            scores = search_inference.query_scores(self.model, tokens, self.pooling, self.vectors)
            rows.append(
                {
                    "tokens": len(tokens),
                    "cut": max(0, len(ids) - len(tokens)),
                    "hits": self._top_hits(scores, top),
                }
            )
        return {
            "rows": rows,
            "ms": round((time.perf_counter() - started) * 1000, 2),
            "max_len": self.max_len,
            "documents": len(self.ids),
        }


def search_app(
    search: Callable[[list[str], int], dict[str, Any]],
    *,
    name: str,
    encode: Callable[[list[str], bool], list[list[float]]] | None = None,
    loaded_id: int | None = None,
) -> FastAPI:
    """검색 임베딩 버전의 앱: POST /v1/search. 계산은 한 스레드에서 먼저 온 요청부터 하나씩 한다."""
    app = FastAPI(title=name)
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="search")
    turn = asyncio.Lock()

    if encode is not None and loaded_id is not None:

        @app.post("/v1/review/{version}/{kind}/embeddings")
        async def encode_review(
            version: int, kind: Literal["queries", "documents"], request: EmbeddingRequest
        ) -> dict:
            if version != loaded_id:
                raise HTTPException(status_code=409, detail="로드한 버전이 바뀌었습니다.")
            texts = [request.input] if isinstance(request.input, str) else request.input
            async with turn:
                values = await asyncio.get_running_loop().run_in_executor(
                    executor, encode, texts, kind == "queries"
                )
            return {"data": [{"index": i, "embedding": v} for i, v in enumerate(values)]}

    @app.post("/v1/search")
    async def run_search(request: SearchRequest) -> dict[str, Any]:
        """질의마다 토큰 · 잘림 · 위 문서(번호 · 점수)."""
        async with turn:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(executor, search, request.texts, request.top)

    return app


def prepare_trained(
    state: ModelState,
    *,
    loaded_id: int | None = None,
    folder: Path,
    device: str,
    max_len: int,
    resolve_device: Callable[[str], tuple[str, str]],
    load: Callable[[Path, str, int], Classifier] = Classifier,
    load_embedder: Callable[[Path, str, dict[str, Any]], Embedder] = Embedder,
) -> AsgiApp:
    """학습한 버전을 고른 장치에 로드해 앱을 돌려준다(폴더의 모양 파일로 분류 · 검색 임베딩을 가른다).

    패키지가 없거나 장치가 없거나 메모리가 모자라면 ExternalServiceError.
    """
    # 학습한 버전도 bge-m3와 같은 패키지(torch · transformers)로 돈다.
    missing = embedded_models.missing_packages([embedded_models.CATALOG["bge-m3"]])
    if missing:
        raise ExternalServiceError(embedded_models.packages_missing_message(missing))
    resolved, label = resolve_device(device)
    state.loading(label)
    started = time.perf_counter()
    kind = version_kind(folder)
    is_embedding = kind.get("task") == TASK_EMBEDDING
    try:
        served = (
            load_embedder(folder, resolved, kind)
            if is_embedding
            else load(folder, resolved, max_len)
        )
    except Exception as error:
        if _is_out_of_memory(error):
            raise ExternalServiceError(OUT_OF_MEMORY_MESSAGE.format(device=resolved)) from None
        raise
    seconds = round(time.perf_counter() - started, 2)
    logger.info("버전 준비: %s · %s · %.1f초", state.model.key, label, seconds)
    state.ready({"memory_bytes": served.memory_bytes(), "load_s": seconds})
    if is_embedding:
        return search_app(
            served.search,
            name=state.model.key,
            encode=served.encode_review if loaded_id else None,
            loaded_id=loaded_id,
        )
    return classify_app(served.classify, name=state.model.key)


LOADERS: dict[str, Loader] = {
    "bge-m3": load_embedding,
    "d1-2b": load_d1,
}


async def _send_json(send: Send, status_code: int, body: dict[str, Any]) -> None:
    """JSON 답 하나를 보낸다."""
    payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
    headers = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(payload)).encode()),
    ]
    await send({"type": "http.response.start", "status": status_code, "headers": headers})
    await send({"type": "http.response.body", "body": payload})


def main(argv: list[str] | None = None) -> int:
    """역할의 모델 서버를 실행한다. 설정이 틀렸거나 그 역할에 로드해 둔 내장 모델이 없으면 1."""
    parser = argparse.ArgumentParser(
        prog="python -m dent.model_server", description="DENT 모델 서버"
    )
    parser.add_argument(
        "role",
        choices=[*(role.value for role in embedded_models.MODELS_OF_ROLE), TRAINED_ROLE],
        help="모델의 역할",
    )
    # 학습한 버전(trained)만 쓰는 인자: 관리 프로세스가 로드한 버전(system/serving.ServerSpec)으로 채운다.
    parser.add_argument("--loaded-id", type=int, help="로드한 번호(로그 파일 이름)")
    parser.add_argument("--port", type=int, help="열 포트")
    parser.add_argument("--device", help="로드할 장치: cuda:0 · mps · cpu")
    parser.add_argument("--folder", type=Path, help="버전의 모델 파일 폴더")
    parser.add_argument("--max-len", type=int, default=0, help="학습 때의 최대 토큰 길이")
    parser.add_argument("--name", default="", help="화면에 보일 이름(데이터셋 #버전)")
    args = parser.parse_args(argv)
    if args.role == TRAINED_ROLE:
        return _run_trained(args)
    role = ConnectionRole(args.role)
    label = LABELS[role]

    try:
        settings = get_settings()
        setup_logging(settings, process=PROCESS_NAMES[role], label=label)
        choice = embedded_models.chosen_choice(role)
        if choice is None:
            raise StartupError("로드해 둔 내장 모델이 없습니다. 설정 › 시스템 모델에서 로드하세요.")
    except StartupError as error:
        report_startup_error(error, label=label)
        return 1

    _offline()
    state = ModelState(choice.model)

    def prepare(current: ModelState) -> AsgiApp:
        return prepare_model(
            current,
            settings=settings,
            choice=choice,
            loader=LOADERS[choice.model.key],
            resolve_device=resolve_torch_device,
        )

    port = embedded_models.model_port(settings, role)
    logger.info(
        "%s 서버를 실행합니다: http://%s:%d · %s · %s",
        label,
        LOOPBACK_HOST,
        port,
        choice.model.key,
        choice.device,
    )
    _serve(ModelApp(state, prepare), port)
    return 0


def _run_trained(args: argparse.Namespace) -> int:
    """학습한 버전 하나의 서버를 실행한다. 인자가 모자라면 1."""
    label = f"버전 {args.name}".strip()
    try:
        if None in (args.loaded_id, args.port, args.device, args.folder):
            raise StartupError("trained는 --loaded-id · --port · --device · --folder가 필요합니다.")
        settings = get_settings()
        setup_logging(settings, process=f"model-trained-{args.loaded_id}", label=label)
    except StartupError as error:
        report_startup_error(error, label=label)
        return 1
    _offline()
    state = ModelState(TrainedServed(key=args.name or str(args.folder)))

    def prepare(current: ModelState) -> AsgiApp:
        return prepare_trained(
            current,
            loaded_id=args.loaded_id,
            folder=args.folder,
            device=args.device,
            max_len=args.max_len,
            resolve_device=resolve_torch_device,
        )

    logger.info(
        "%s 서버를 실행합니다: http://%s:%d · %s", label, LOOPBACK_HOST, args.port, args.device
    )
    _serve(ModelApp(state, prepare), args.port)
    return 0


def _offline() -> None:
    """라이브러리 경고도 로그로 남기고, 허깅페이스 라이브러리가 캐시에 쓰거나 인터넷에 묻지 않게 한다.

    모델 코드를 받은 폴더에서 실행하는 모델(d1)은 transformers가 그 코드를 모듈 폴더에 옮겨 불러오므로,
    그 폴더도 집 폴더의 허깅페이스 캐시가 아니라 storage/models 안에 둔다.
    """
    logging.captureWarnings(True)
    os.environ["HF_HUB_OFFLINE"] = "1"
    modules = get_settings().embedded_models_path / MODULES_FOLDER
    os.environ.setdefault("HF_MODULES_CACHE", str(modules))


def _serve(app: ModelApp, port: int) -> None:
    """이 PC 안에서만 모델 서버를 연다."""
    uvicorn.run(
        app,
        host=LOOPBACK_HOST,
        port=port,
        log_config=None,
        log_level="warning",
        access_log=False,
        timeout_graceful_shutdown=GRACEFUL_SHUTDOWN_S,
    )


if __name__ == "__main__":
    sys.exit(main())
