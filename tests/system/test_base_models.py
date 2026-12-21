"""학습 베이스 모델 테스트: 목록(기본 kcbert-large + 받은 모델), 저장소 살피기(버전 · 모양 · 받을 파일, 인코더만),
받기(커밋 고정 · 해시 확인 · dent.json), 받기 작업(기본은 고정한 커밋 · 패키지 먼저 · 종료하면 멈춤 · 다음 실행에
이어 받지 않음), 시스템 모델과 따로 된 폴더, API(목록 · 살피기 · 받기 409), vocab.txt 토크나이저로 세기.

허깅페이스는 httpx.MockTransport로 바꿔 잰다(인터넷 없이).
"""

import hashlib
import json
import shutil
import threading

import httpx
import pytest
from fastapi import status

from tada.system import base_models, embedded_models, jobs, tokenizers, training
from tada.system.config import get_settings
from tada.system.exceptions import (
    ConflictError,
    ExternalServiceError,
    InvalidInputError,
    NotFoundError,
)
from tada.system.models import Job, JobStatus

NAME = "owner/tiny-bert"
REVISION = "a" * 40
WEIGHTS = b"weights" * 100
VOCAB = "[PAD]\n[UNK]\n[CLS]\n[SEP]\n안녕\n##하세요\n세계\n"
CONFIG = {
    "model_type": "bert",
    "num_hidden_layers": 2,
    "hidden_size": 64,
    "max_position_embeddings": 300,
}
TOKENIZER_CONFIG = {"do_lower_case": False}


def _blob(content: bytes) -> str:
    return hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()


def _files(config: dict | None = None, weights: bytes = WEIGHTS) -> dict[str, bytes]:
    return {
        "config.json": json.dumps(config or CONFIG).encode(),
        "model.safetensors": weights,
        "vocab.txt": VOCAB.encode(),
        "tokenizer_config.json": json.dumps(TOKENIZER_CONFIG).encode(),
        "README.md": b"# tiny",
    }


def _hub(
    files: dict[str, bytes],
    *,
    sha_of_weights: bytes | None = None,
    name: str = NAME,
    asked: str = "main",
    revision: str = REVISION,
) -> httpx.MockTransport:
    """가짜 허깅페이스: 저장소 정보(?blobs=true, asked 커밋)와 파일. 가중치는 LFS(sha256), 나머지는 git blob."""

    def sibling(path: str, content: bytes) -> dict:
        if path.endswith(".safetensors"):
            digest = hashlib.sha256(sha_of_weights if sha_of_weights is not None else content)
            return {
                "rfilename": path,
                "size": len(content),
                "lfs": {"sha256": digest.hexdigest(), "size": len(content)},
            }
        return {"rfilename": path, "size": len(content), "blobId": _blob(content)}

    def reply(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == f"/api/models/{name}/revision/{asked}":
            return httpx.Response(
                200, json={"sha": revision, "siblings": [sibling(p, c) for p, c in files.items()]}
            )
        prefix = f"/{name}/resolve/{revision}/"
        if path.startswith(prefix) and path[len(prefix) :] in files:
            return httpx.Response(200, content=files[path[len(prefix) :]])
        return httpx.Response(404)

    return httpx.MockTransport(reply)


@pytest.fixture(autouse=True)
def _clean_base_folder(monkeypatch):
    # 받기 작업이 패키지를 설치하지 않게 있는 것으로 둔다(설치를 보는 테스트는 다시 바꾼다)
    monkeypatch.setattr(training, "missing_packages", list)
    yield
    shutil.rmtree(
        get_settings().embedded_models_path / base_models.BASE_DIR_NAME, ignore_errors=True
    )


async def test_inspect_repo_returns_revision_shape_and_files_to_download():
    # 실행
    plan = await base_models.inspect_repo(NAME, transport=_hub(_files()))

    # 확인: 설정 · 가중치 · 토크나이저만(README는 받지 않는다), BERT는 위치 임베딩 그대로가 한도
    assert plan.revision == REVISION
    assert (plan.model_type, plan.layers, plan.hidden, plan.max_tokens) == ("bert", 2, 64, 300)
    assert [item.path for item in plan.files] == [
        "config.json",
        "model.safetensors",
        "vocab.txt",
        "tokenizer_config.json",
    ]


async def test_inspect_repo_rejects_a_decoder_and_reports_a_missing_repo():
    # 준비
    decoder = _files(config={**CONFIG, "model_type": "llama"})

    # 실행 · 확인
    with pytest.raises(InvalidInputError, match="인코더 모델"):
        await base_models.inspect_repo(NAME, transport=_hub(decoder))
    with pytest.raises(NotFoundError):
        await base_models.inspect_repo("owner/missing", transport=_hub(_files()))


async def test_download_writes_files_and_manifest_then_lists_the_model():
    # 준비
    transport = _hub(_files())
    plan = await base_models.inspect_repo(NAME, transport=transport)
    seen: list[int] = []

    async def progress(done: int) -> None:
        seen.append(done)

    # 실행
    model = await base_models.download(
        get_settings(), plan, on_progress=progress, transport=transport
    )

    # 확인: 기본 베이스 모델이 먼저, 받은 모델은 커밋 · 모양과 함께 목록에 있다
    assert (model.name, model.revision, model.max_tokens, model.weight_bytes) == (
        NAME,
        REVISION,
        300,
        len(WEIGHTS),
    )
    assert (model.folder / "vocab.txt").read_text(encoding="utf-8") == VOCAB
    assert seen[-1] == plan.total_bytes
    names = [item.name for item in base_models.list_base_models(get_settings())]
    assert names == [training.BASE_MODEL_NAME, NAME]


async def test_download_rejects_a_file_whose_hash_differs():
    # 준비: 저장소 정보의 sha256과 다른 가중치
    transport = _hub(_files(), sha_of_weights=b"other")
    plan = await base_models.inspect_repo(NAME, transport=transport)

    async def progress(_done: int) -> None:
        return None

    # 실행 · 확인: 받은 것으로 치지 않고 .part도 남기지 않는다
    with pytest.raises(ExternalServiceError, match="model.safetensors"):
        await base_models.download(get_settings(), plan, on_progress=progress, transport=transport)
    folder = base_models.base_folder(get_settings(), NAME)
    assert not (folder / base_models.MANIFEST_NAME).exists()
    assert list(folder.glob("*.part")) == []
    assert [item.name for item in base_models.list_base_models(get_settings())] == [
        training.BASE_MODEL_NAME
    ]


async def test_download_job_finishes_with_the_name_and_bytes(db_session):
    # 준비
    job = await base_models.start_download(db_session, settings=get_settings(), name=NAME)

    # 실행
    await base_models.run_download_job(job, transport=_hub(_files()))

    # 확인
    finished = await jobs.get_job(db_session, job_id=job.id)
    await db_session.refresh(finished)
    assert finished.status == JobStatus.DONE
    assert finished.result["name"] == NAME
    assert (finished.module, finished.dataset_id) == (jobs.SYSTEM_MODULE, None)


async def test_download_job_fails_with_the_reason_when_the_repo_is_missing(db_session):
    # 준비
    job = await base_models.start_download(
        db_session, settings=get_settings(), name="owner/missing"
    )

    # 실행
    await base_models.run_download_job(job, transport=_hub(_files()))

    # 확인
    failed = await db_session.get(Job, job.id)
    await db_session.refresh(failed)
    assert failed.status == JobStatus.FAILED
    assert failed.error == base_models.HUB_NOT_FOUND_MESSAGE


async def test_base_models_api_lists_default_and_returns_409_when_downloading_twice(
    client, db_session
):
    # 실행
    listed = await client.get("/api/v1/base-models")
    first = await client.post("/api/v1/base-models", json={"name": NAME})
    second = await client.post("/api/v1/base-models", json={"name": NAME})

    # 확인
    assert listed.status_code == status.HTTP_200_OK
    assert listed.json()[0]["name"] == training.BASE_MODEL_NAME
    assert listed.json()[0]["source"] == "default"
    assert listed.json()[0]["ready"] is False
    assert first.status_code == status.HTTP_202_ACCEPTED
    assert second.status_code == status.HTTP_409_CONFLICT
    assert second.json() == {"detail": base_models.DOWNLOADING_MESSAGE}


# ---------- 기본 kcbert-large · 패키지 · 종료 ----------

DEFAULT = training.BASE_MODEL_NAME
PINNED = training.BASE_MODEL_REVISION
# 기본 kcbert-large의 config.json(고정한 커밋에서 필요한 칸만)
DEFAULT_CONFIG = {
    "model_type": "bert",
    "num_hidden_layers": 24,
    "hidden_size": 1024,
    "max_position_embeddings": 300,
}


def _default_hub() -> httpx.MockTransport:
    """기본 kcbert-large의 가짜 저장소: 고정한 커밋을 물을 때만 답한다."""
    return _hub(_files(config=DEFAULT_CONFIG), name=DEFAULT, asked=PINNED, revision=PINNED)


async def _progress(_done: int) -> None:
    return None


def test_list_base_models_shows_default_before_it_is_downloaded():
    # 실행
    first = base_models.list_base_models(get_settings())[0]

    # 확인: 받지 않았어도 맨 앞, 커밋은 고정한 커밋
    assert (first.name, first.source, first.ready, first.revision) == (
        DEFAULT,
        base_models.SOURCE_DEFAULT,
        False,
        PINNED,
    )


def test_list_base_models_puts_the_module_default_first():
    # 실행: 검색 학습은 bge-m3를 기본으로 고른다
    models = base_models.list_base_models(get_settings(), default=base_models.BGE_M3)

    # 확인: 받지 않았어도 맨 앞 · 고정한 커밋 · 모양은 XLM-R large(8192토큰), kcbert는 받지 않았으면 없음
    first = models[0]
    assert (first.name, first.source, first.ready) == (
        "BAAI/bge-m3",
        base_models.SOURCE_DEFAULT,
        False,
    )
    assert (first.model_type, first.max_tokens) == ("xlm-roberta", 8192)
    assert base_models.revision_of("BAAI/bge-m3") == base_models.BGE_M3.revision
    assert DEFAULT not in [model.name for model in models]


async def test_default_download_uses_the_pinned_revision_and_its_own_folder(db_session):
    # 준비
    settings = get_settings()
    job = await base_models.start_download(db_session, settings=settings, name=DEFAULT)

    # 실행
    await base_models.run_download_job(job, transport=_default_hub())

    # 확인: 베이스 모델 폴더(storage/models/base/소유자--이름)에 받는다
    model = base_models.get_base_model(settings, None)
    assert (model.ready, model.revision, model.source) == (True, PINNED, base_models.SOURCE_DEFAULT)
    assert model.folder == settings.embedded_models_path / "base" / "beomi--kcbert-large"


async def test_download_job_installs_missing_training_packages_first(db_session, monkeypatch):
    # 준비: 학습 패키지가 없다
    installed: list[bool] = []
    monkeypatch.setattr(training, "missing_packages", lambda: [] if installed else ["torch"])
    monkeypatch.setattr(
        embedded_models, "install_packages", lambda *, should_stop: installed.append(True)
    )
    job = await base_models.start_download(db_session, settings=get_settings(), name=NAME)

    # 실행
    await base_models.run_download_job(job, transport=_hub(_files()))

    # 확인
    finished = await db_session.get(Job, job.id)
    await db_session.refresh(finished)
    assert installed == [True]
    assert finished.status == JobStatus.DONE


async def test_download_job_stops_when_dent_is_stopping_and_keeps_no_part(db_session, monkeypatch):
    # 준비: 작업 실행기가 종료 신호를 받았다
    stopping = threading.Event()
    stopping.set()
    monkeypatch.setattr(jobs, "_stopping", stopping)
    job = await base_models.start_download(db_session, settings=get_settings(), name=NAME)

    # 실행
    await base_models.run_download_job(job, transport=_hub(_files()))

    # 확인: 멈춤으로 끝나고 받은 것으로 치지 않는다
    stopped = await db_session.get(Job, job.id)
    await db_session.refresh(stopped)
    folder = base_models.base_folder(get_settings(), NAME)
    assert stopped.status == JobStatus.CANCELED
    assert not (folder / base_models.MANIFEST_NAME).exists()
    assert list(folder.rglob("*.part")) == []


async def test_cancel_leftover_downloads_stops_unfinished_jobs_and_removes_parts(db_session):
    # 준비: 지난 실행에서 받다 만 작업과 .part
    settings = get_settings()
    job = await base_models.start_download(db_session, settings=settings, name=NAME)
    folder = base_models.base_folder(settings, NAME)
    folder.mkdir(parents=True)
    (folder / "model.safetensors.abc.part").write_bytes(b"half")

    # 실행
    count = await base_models.cancel_leftover_downloads(db_session, settings=settings)

    # 확인: 다음 실행에 이어 받지 않는다
    left = await db_session.get(Job, job.id)
    await db_session.refresh(left)
    assert count == 1
    assert left.status == JobStatus.CANCELED
    assert list(folder.rglob("*.part")) == []


async def test_start_download_installs_packages_only_when_files_exist(db_session, monkeypatch):
    # 준비: 파일은 받아 두었다
    settings = get_settings()
    transport = _hub(_files())
    plan = await base_models.inspect_repo(NAME, transport=transport)
    await base_models.download(settings, plan, on_progress=_progress, transport=transport)

    # 실행: 패키지도 있으면 409, 패키지가 없으면 받기(패키지 설치)를 넣는다
    with pytest.raises(ConflictError):
        await base_models.start_download(db_session, settings=settings, name=NAME)
    monkeypatch.setattr(training, "missing_packages", lambda: ["torch"])
    job = await base_models.start_download(db_session, settings=settings, name=NAME)

    # 확인
    assert job.status == JobStatus.QUEUED


def test_count_folder_texts_uses_vocab_txt_when_there_is_no_tokenizer_json(tmp_path):
    # 준비: BERT WordPiece 낱말 목록과 대소문자를 지키는 설정
    (tmp_path / "vocab.txt").write_text(VOCAB, encoding="utf-8")
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(TOKENIZER_CONFIG), encoding="utf-8")

    # 실행
    counts = tokenizers.count_folder_texts(tmp_path, ["안녕하세요 세계"])

    # 확인: [CLS] 안녕 ##하세요 세계 [SEP]
    assert counts == [5]
    assert tokenizers.count_folder_texts(tmp_path / "missing", ["안녕"]) is None
