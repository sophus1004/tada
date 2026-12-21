"""내장 모델 서버 테스트: 준비 전 /health · 503, 준비 뒤 넘기기, 실패 까닭, 파일 받기 · 이 PC 폴더 확인 → 장치 확인 →
불러오기 순서, 없는 장치는 실패, 임베딩 앱.

torch 없이 돈다: 모델을 불러오는 함수(loader)와 장치 확인을 가짜로 넘긴다(장치 확인 자체는 torch가 있을 때만 잰다).
"""

import asyncio
import hashlib
import threading
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI, status

from tada import model_server
from tada.model_server import ModelApp, ModelState
from tada.system import embedded_models
from tada.system.config import Settings
from tada.system.embedded_models import EmbeddedModel, Layout, ModelChoice, ModelFile, ServerPhase
from tada.system.exceptions import ExternalServiceError
from tada.system.models import ConnectionRole

CONTENT = b"weights"

MODEL = EmbeddedModel(
    key="small",
    role=ConnectionRole.EMBEDDING,
    repo="test/small",
    revision="abc123",
    served_name="test/small",
    packages=(),
    files=(ModelFile("w.bin", "w.bin", len(CONTENT), hashlib.sha256(CONTENT).hexdigest()),),
)


def _inner_app() -> FastAPI:
    """준비된 뒤 넘겨받을 가짜 모델 앱."""
    app = FastAPI()

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        return {"data": [{"id": "test/small"}]}

    return app


async def _get(app: Any, path: str) -> httpx.Response:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://model.test") as client:
        return await client.get(path)


def _run_prepare(app: ModelApp) -> None:
    """준비 스레드를 띄우고 끝날 때까지 기다린다."""
    app.start()
    assert app.thread is not None
    app.thread.join(timeout=5)


async def test_model_app_answers_health_and_503_before_ready():
    # 준비
    app = ModelApp(ModelState(MODEL), prepare=lambda _state: _inner_app())

    # 실행
    health = await _get(app, "/health")
    other = await _get(app, "/v1/models")

    # 확인
    assert health.status_code == status.HTTP_200_OK
    assert health.json()["app"] == "dent-model"
    assert health.json()["status"] == "loading"
    assert other.status_code == status.HTTP_503_SERVICE_UNAVAILABLE


async def test_model_app_passes_requests_to_model_when_ready():
    # 준비
    def prepare(state: ModelState) -> Any:
        state.loading("cpu")
        state.ready({"dim": 8})
        return _inner_app()

    app = ModelApp(ModelState(MODEL), prepare=prepare)
    _run_prepare(app)

    # 실행
    health = await _get(app, "/health")
    models = await _get(app, "/v1/models")

    # 확인
    assert health.json()["status"] == "ok"
    assert (health.json()["dim"], health.json()["device"]) == (8, "cpu")
    assert models.json() == {"data": [{"id": "test/small"}]}


async def test_model_app_keeps_failure_reason_in_health():
    # 준비
    def prepare(_state: ModelState) -> Any:
        raise ExternalServiceError("모델 파일을 받지 못했습니다 · w.bin · 연결 거부")

    app = ModelApp(ModelState(MODEL), prepare=prepare)
    _run_prepare(app)

    # 실행
    health = await _get(app, "/health")

    # 확인: 서버는 끝나지 않고 까닭을 둔다
    assert health.json()["status"] == "failed"
    assert health.json()["detail"] == "모델 파일을 받지 못했습니다 · w.bin · 연결 거부"


async def test_model_app_hides_unexpected_error_behind_log_hint():
    # 준비
    def prepare(_state: ModelState) -> Any:
        raise RuntimeError("/Users/someone/secret/path")

    app = ModelApp(ModelState(MODEL), prepare=prepare)
    _run_prepare(app)

    # 실행
    health = await _get(app, "/health")

    # 확인
    assert health.json()["detail"] == model_server.LOAD_FAILED_DETAIL


def _fake_loader(calls: list[tuple[Path, Layout, str]], state: ModelState, phases: list[Any]):
    """불러오기 가짜: 받은 값과 그때의 단계를 적고 가짜 앱을 준다."""

    def load(folder: Path, layout: Layout, device: str) -> tuple[Any, dict[str, Any]]:
        phases.append(state.phase)
        calls.append((folder, layout, device))
        return _inner_app(), {"dim": 8}

    return load


def _cpu(requested: str) -> tuple[str, str]:
    """장치 확인 가짜: 고른 대로 쓴다."""
    return requested, requested


def test_prepare_model_fails_when_files_are_missing(tmp_path: Path):
    # 준비: 받지 않은 모델 (모델 서버는 파일을 받지 않는다)
    settings = Settings(_env_file=None, storage_dir=tmp_path)
    state = ModelState(MODEL)
    phases: list[Any] = []
    calls: list[tuple[Path, Layout, str]] = []
    choice = ModelChoice(ConnectionRole.EMBEDDING, device="cpu")

    # 실행
    with pytest.raises(ExternalServiceError) as caught:
        model_server.prepare_model(
            state,
            settings=settings,
            choice=choice,
            loader=_fake_loader(calls, state, phases),
            resolve_device=_cpu,
        )

    # 확인
    assert caught.value.message == "모델 파일이 없거나 크기가 다릅니다 · w.bin"
    assert calls == []


def test_prepare_model_verifies_folder_of_this_pc_once(tmp_path: Path):
    # 준비: 이 PC의 폴더(같은 파일)
    settings = Settings(_env_file=None, storage_dir=tmp_path / "storage")
    mine = tmp_path / "mine"
    mine.mkdir()
    (mine / "w.bin").write_bytes(CONTENT)
    choice = ModelChoice(ConnectionRole.EMBEDDING, device="cpu", folder=str(mine))
    first_phases: list[Any] = []
    second_phases: list[Any] = []
    calls: list[tuple[Path, Layout, str]] = []

    # 실행: 두 번 실행한다
    first = ModelState(MODEL)
    model_server.prepare_model(
        first,
        settings=settings,
        choice=choice,
        loader=_fake_loader(calls, first, first_phases),
        resolve_device=_cpu,
    )
    second = ModelState(MODEL)
    model_server.prepare_model(
        second,
        settings=settings,
        choice=choice,
        loader=_fake_loader(calls, second, second_phases),
        resolve_device=_cpu,
    )

    # 확인: 처음에는 sha256을 재고(확인하는 중), 다음에는 기록을 보고 바로 불러온다. 폴더는 그 자리 그대로.
    assert first.done_bytes == len(CONTENT)
    assert calls == [(mine, Layout.FILES, "cpu"), (mine, Layout.FILES, "cpu")]
    assert second.done_bytes == 0
    assert [path.name for path in mine.iterdir()] == ["w.bin"]


def test_prepare_model_fails_when_folder_has_other_files(tmp_path: Path):
    # 준비: 크기는 같은데 내용이 다른 파일
    mine = tmp_path / "mine"
    mine.mkdir()
    (mine / "w.bin").write_bytes(b"X" * len(CONTENT))
    choice = ModelChoice(ConnectionRole.EMBEDDING, device="cpu", folder=str(mine))

    # 실행
    with pytest.raises(ExternalServiceError) as caught:
        model_server.prepare_model(
            ModelState(MODEL),
            settings=Settings(_env_file=None, storage_dir=tmp_path / "storage"),
            choice=choice,
            loader=_fake_loader([], ModelState(MODEL), []),
            resolve_device=_cpu,
        )

    # 확인
    assert caught.value.message.startswith("파일이 다릅니다(sha256)")


def test_prepare_model_fails_when_device_is_missing(tmp_path: Path):
    # 준비: GPU가 하나뿐인데 2번을 골랐다
    mine = tmp_path / "mine"
    mine.mkdir()
    (mine / "w.bin").write_bytes(CONTENT)
    choice = ModelChoice(ConnectionRole.EMBEDDING, device="cuda:2", folder=str(mine))

    def one_gpu(requested: str) -> tuple[str, str]:
        raise ExternalServiceError(model_server.MISSING_GPU_MESSAGE.format(index=2, count=1))

    state = ModelState(MODEL)

    # 실행
    with pytest.raises(ExternalServiceError) as caught:
        model_server.prepare_model(
            state,
            settings=Settings(_env_file=None, storage_dir=tmp_path / "storage"),
            choice=choice,
            loader=_fake_loader([], state, []),
            resolve_device=one_gpu,
        )

    # 확인: 말없이 다른 장치로 로드하지 않는다
    assert caught.value.message == "GPU 2번이 없습니다 · 이 PC의 GPU 1개"
    assert state.phase is not ServerPhase.READY


def test_prepare_model_fails_when_packages_are_missing(tmp_path: Path):
    # 준비
    model = EmbeddedModel(
        key="small",
        role=ConnectionRole.EMBEDDING,
        repo="test/small",
        revision="abc123",
        served_name=None,
        packages=("dent_no_such_package",),
        files=MODEL.files,
    )
    state = ModelState(model)

    # 실행
    with pytest.raises(ExternalServiceError) as caught:
        model_server.prepare_model(
            state,
            settings=Settings(_env_file=None, storage_dir=tmp_path),
            choice=ModelChoice(ConnectionRole.EMBEDDING, device="cpu"),
            loader=_fake_loader([], state, []),
            resolve_device=_cpu,
        )

    # 확인
    assert "dent_no_such_package" in caught.value.message


def test_resolve_torch_device_accepts_cpu_and_refuses_missing_gpu():
    # 준비
    pytest.importorskip("torch")

    # 실행 · 확인: CPU는 늘 된다, 모르는 장치 · 없는 GPU는 실패로 알린다
    assert model_server.resolve_torch_device("cpu") == ("cpu", "cpu")
    with pytest.raises(ExternalServiceError):
        model_server.resolve_torch_device("cuda:9")
    with pytest.raises(ExternalServiceError) as caught:
        model_server.resolve_torch_device("tpu")
    assert caught.value.message == "모르는 장치입니다 · tpu"


def test_model_state_has_no_eta_right_after_verify_starts():
    # 준비
    state = ModelState(MODEL)
    state.verifying()
    state.progress(3)

    # 확인: 처음 몇 초는 속도가 흔들려 남은 시간을 싣지 않는다
    assert state.health()["eta_s"] is None
    assert state.health()["done_bytes"] == 3


async def test_decision_app_wraps_system_one_in_the_shared_shape():
    # 준비: d1의 system_one처럼 질문마다 답 · 확률을 준다
    asked: list[tuple[Any, dict[str, Any]]] = []

    def decide(state: Any, questions: dict[str, Any]) -> dict[str, Any]:
        asked.append((state, questions))
        answer = {
            "type": "choice",
            "choice": "yes",
            "confidence": 0.9,
            "probabilities": {"yes": 0.9, "no": 0.1},
        }
        return {
            "answers": {name: answer for name in questions},
            "usage": {"input_tokens": 7, "output_tokens": 0},
        }

    app = model_server.decision_app(decide, name="d1-2B")
    transport = httpx.ASGITransport(app=app)
    question = {
        "type": "choice",
        "instructions": "환불 요청인가?",
        "criteria": {"yes": "예", "no": "아니오"},
    }

    # 실행
    async with httpx.AsyncClient(transport=transport, base_url="http://model.test") as client:
        response = await client.post(
            "/v1/systemone",
            json={"state": {"text": "환불해 주세요"}, "questions": {"refund": question}},
        )
        wrong = await client.post(
            "/v1/systemone", json={"model": "laya", "state": "x", "questions": {"q": question}}
        )

    # 확인: TypeSafe Jev 같은 판정 모델 서버와 같은 모양으로 돌려준다
    assert response.status_code == status.HTTP_200_OK
    assert response.json() == {
        "model": "d1-2B",
        "answers": {
            "refund": {
                "type": "choice",
                "choice": "yes",
                "confidence": 0.9,
                "probabilities": {"yes": 0.9, "no": 0.1},
            }
        },
        "usage": {"input_tokens": 7, "output_tokens": 0},
    }
    assert asked == [({"text": "환불해 주세요"}, {"refund": question})]
    assert wrong.status_code == status.HTTP_404_NOT_FOUND


async def test_decision_app_returns_422_with_reason_when_question_is_wrong():
    # 준비: d1은 질문 모양이 틀리면 까닭을 담은 ValueError를 낸다
    def decide(_state: Any, _questions: dict[str, Any]) -> dict[str, Any]:
        raise ValueError('"type" is one of noul, choice, score')

    app = model_server.decision_app(decide, name="d1-2B")
    transport = httpx.ASGITransport(app=app)

    # 실행
    async with httpx.AsyncClient(transport=transport, base_url="http://model.test") as client:
        response = await client.post(
            "/v1/systemone", json={"state": "x", "questions": {"q": {"type": "nope"}}}
        )

    # 확인
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert response.json() == {"detail": '"type" is one of noul, choice, score'}


def test_every_catalog_model_has_a_loader():
    # 확인: 고를 수 있는 내장 모델마다 불러오는 함수가 있다
    assert set(model_server.LOADERS) == set(embedded_models.CATALOG)


async def test_embedding_app_returns_vector_per_text_in_order():
    # 준비
    def encode(texts: list[str]) -> tuple[list[list[float]], int]:
        return [[float(len(text))] for text in texts], 5

    app = model_server.embedding_app(encode, name="BAAI/bge-m3")
    transport = httpx.ASGITransport(app=app)

    # 실행
    async with httpx.AsyncClient(transport=transport, base_url="http://model.test") as client:
        response = await client.post(
            "/v1/embeddings", json={"model": "BAAI/bge-m3", "input": ["가", "가나다"]}
        )
        wrong = await client.post("/v1/embeddings", json={"model": "other", "input": "가"})
        many = await client.post("/v1/embeddings", json={"input": ["가"] * 513})

    # 확인
    body = response.json()
    assert [item["embedding"] for item in body["data"]] == [[1.0], [3.0]]
    assert body["usage"] == {"prompt_tokens": 5, "total_tokens": 5}
    assert wrong.status_code == status.HTTP_404_NOT_FOUND
    assert many.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT


def test_batches_keep_sentence_count_and_token_budget():
    # 준비: 짧은 순으로 정렬된 번호와 길이
    lengths = [10] * 20 + [4000, 5000]
    order = list(range(len(lengths)))

    # 실행
    batches = list(model_server._batches(order, lengths=lengths))

    # 확인: 16개 상한, 긴 문장은 (길이 × 수) 상한으로 따로
    assert [len(batch) for batch in batches] == [16, 4, 1, 1]


def test_backlog_pushes_back_when_too_many_wait_or_wait_is_long():
    # 준비
    backlog = model_server.Backlog()

    # 실행 · 확인: 몇 개 기다리는 동안은 받는다
    backlog.pending = 3
    assert backlog.retry_after() is None

    # 늘 오래 걸리면 기다리는 수가 적어도 되민다(Retry-After는 어림한 기다림)
    for _ in range(20):
        backlog.measured(8.0)
    assert backlog.retry_after() == 24

    # 기다리는 수가 상한이면 되민다
    backlog.encode_s = 0.01
    backlog.pending = model_server.MAX_PENDING_REQUESTS
    assert backlog.retry_after() == model_server.MIN_RETRY_AFTER_S


async def test_embedding_app_pushes_back_with_retry_after_when_backlog_is_full(monkeypatch):
    # 준비: 한 번에 하나만 받게 하고, 계산은 풀어 줄 때까지 붙잡는다
    monkeypatch.setattr(model_server, "MAX_PENDING_REQUESTS", 1)
    release = threading.Event()

    def encode(texts: list[str]) -> tuple[list[list[float]], int]:
        release.wait(timeout=5)
        return [[1.0] for _ in texts], 1

    app = model_server.embedding_app(encode, name="BAAI/bge-m3")
    transport = httpx.ASGITransport(app=app)

    # 실행
    async with httpx.AsyncClient(transport=transport, base_url="http://model.test") as client:
        first = asyncio.create_task(client.post("/v1/embeddings", json={"input": ["가"]}))
        await asyncio.sleep(0.2)
        second = await client.post("/v1/embeddings", json={"input": ["나"]})
        release.set()
        done = await first

    # 확인
    assert done.status_code == status.HTTP_200_OK
    assert second.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
    assert second.headers["Retry-After"] == "1"


# ---------- 학습한 버전 ----------


class _FakeClassifier:
    """가짜 분류 버전: 문장마다 같은 logit · 확률을 낸다(torch 없이)."""

    def __init__(self, folder: Path, device: str, max_len: int) -> None:
        self.folder, self.device, self.max_len = folder, device, max_len

    def memory_bytes(self) -> int | None:
        return 1_000

    def classify(self, texts: list[str]) -> dict[str, Any]:
        rows = [
            {
                "tokens": ["[CLS]", text, "[SEP]"],
                "cut": 0,
                "logits": [1.0, 0.0],
                "probs": [0.73, 0.27],
            }
            for text in texts
        ]
        return {"rows": rows, "ms": 3.0, "max_len": self.max_len}


def test_prepare_trained_loads_on_the_device_and_answers_classify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # 준비
    monkeypatch.setattr(embedded_models, "missing_packages", lambda _models: [])
    state = ModelState(model_server.TrainedServed(key="고객 문의 #11"))

    def prepare(current: ModelState) -> Any:
        return model_server.prepare_trained(
            current,
            folder=tmp_path,
            device="cpu",
            max_len=24,
            resolve_device=_cpu,
            load=_FakeClassifier,
        )

    app = ModelApp(state, prepare=prepare)
    _run_prepare(app)

    # 실행
    async def run() -> tuple[httpx.Response, httpx.Response]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://model.test") as client:
            health = await client.get("/health")
            answer = await client.post("/v1/classify", json={"texts": ["환불"]})
            return health, answer

    health, answer = asyncio.run(run())

    # 확인: /health에 역할 · 메모리 · 불러온 초, 예측은 문장마다 토큰 · logit · 확률
    assert (health.json()["status"], health.json()["role"]) == ("ok", "trained")
    assert health.json()["memory_bytes"] == 1_000
    assert answer.json()["rows"][0]["tokens"] == ["[CLS]", "환불", "[SEP]"]
    assert answer.json()["max_len"] == 24


def test_prepare_trained_fails_when_packages_are_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # 준비
    monkeypatch.setattr(embedded_models, "missing_packages", lambda _models: ["torch"])
    state = ModelState(model_server.TrainedServed(key="고객 문의 #11"))

    # 실행 · 확인
    with pytest.raises(ExternalServiceError, match="torch"):
        model_server.prepare_trained(
            state,
            folder=tmp_path,
            device="cpu",
            max_len=24,
            resolve_device=_cpu,
            load=_FakeClassifier,
        )


class _FakeEmbedder:
    """가짜 검색 임베딩 버전: 질의마다 같은 위 문서들을 낸다(torch 없이)."""

    def __init__(self, folder: Path, device: str, kind: dict[str, Any]) -> None:
        self.folder, self.device, self.kind = folder, device, kind

    def memory_bytes(self) -> int | None:
        return 2_000

    def search(self, texts: list[str], top: int) -> dict[str, Any]:
        hits = [[101, 0.91], [102, 0.55], [103, 0.40]][:top]
        rows = [{"tokens": 5, "cut": 0, "hits": hits} for _ in texts]
        return {"rows": rows, "ms": 4.0, "max_len": 32, "documents": 3}


def test_prepare_trained_serves_search_for_an_embedding_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # 준비: 폴더의 모양 파일이 검색 임베딩이라고 말한다
    monkeypatch.setattr(embedded_models, "missing_packages", lambda _models: [])
    (tmp_path / model_server.VERSION_FILE).write_text(
        '{"task": "embedding", "pooling": "cls", "query_max_len": 32}', encoding="utf-8"
    )
    state = ModelState(model_server.TrainedServed(key="질의와 오답 #1"))

    def prepare(current: ModelState) -> Any:
        return model_server.prepare_trained(
            current,
            folder=tmp_path,
            device="cpu",
            max_len=32,
            resolve_device=_cpu,
            load=_FakeClassifier,
            load_embedder=_FakeEmbedder,
        )

    app = ModelApp(state, prepare=prepare)
    _run_prepare(app)

    # 실행
    async def run() -> tuple[httpx.Response, httpx.Response, httpx.Response]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://model.test") as client:
            health = await client.get("/health")
            answer = await client.post("/v1/search", json={"texts": ["덕수궁"], "top": 2})
            too_many = await client.post("/v1/search", json={"texts": ["가"], "top": 1000})
            return health, answer, too_many

    health, answer, too_many = asyncio.run(run())

    # 확인: 분류 대신 검색 앱 · 위 top개 · 범위 밖은 422
    assert health.json()["memory_bytes"] == 2_000
    assert answer.json()["rows"][0]["hits"] == [[101, 0.91], [102, 0.55]]
    assert answer.json()["documents"] == 3
    assert too_many.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT


def test_version_kind_is_empty_for_a_classification_folder(tmp_path: Path):
    # 실행 · 확인: 모양 파일이 없으면 분류 버전
    assert model_server.version_kind(tmp_path) == {}
