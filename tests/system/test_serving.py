"""버전 로드 · 언로드 · 예측(system/serving.py): 원하는 상태 적기 · 막기 · 지금 단계 · 라벨 이름 붙이기."""

import httpx
import pytest

from tada.system import devices, model_catalog, serving, training
from tada.system.config import get_settings
from tada.system.devices import Device
from tada.system.exceptions import ConflictError, InvalidInputError
from tada.system.models import TrainedModel
from tests.system.helpers import (
    make_loadable_line,
    search_server_transport,
    trained_server_transport,
)

# 이 PC의 장치(시험)
FAKE_DEVICES = [
    Device(key="mps", label="Apple GPU", name="Apple M4"),
    Device(key="cpu", label="CPU", name="10코어"),
]


@pytest.fixture(autouse=True)
def fake_devices(monkeypatch):
    monkeypatch.setattr(devices, "list_devices", lambda: FAKE_DEVICES)


def _down() -> httpx.MockTransport:
    """답하지 않는 모델 서버(아직 띄우는 중이거나 멈춤)."""

    def reply(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("연결 거부", request=request)

    return httpx.MockTransport(reply)


async def test_load_writes_the_wanted_state_and_returns_the_same_row_for_the_same_device(
    db_session,
):
    # 준비
    settings = get_settings()
    dataset = await make_loadable_line(db_session)

    # 실행
    first = await serving.load(
        db_session,
        settings=settings,
        dataset_id=dataset.id,
        number=1,
        device="mps",
        training_active=False,
    )
    again = await serving.load(
        db_session,
        settings=settings,
        dataset_id=dataset.id,
        number=1,
        device="mps",
        training_active=False,
    )

    # 확인: 같은 버전은 한 번만, 포트는 화면 포트 + 10부터
    assert first.id == again.id
    assert first.port == settings.port + serving.PORT_OFFSET
    assert await serving.count_loaded(db_session) == 1
    training.remove_dataset_models(settings, dataset_id=dataset.id)


async def test_load_raises_invalid_input_without_files_labels_or_a_known_device(db_session):
    # 준비
    settings = get_settings()
    dataset = await make_loadable_line(db_session)
    other = await make_loadable_line(db_session, "라벨 없음", labels=None)

    # 실행 · 확인
    with pytest.raises(InvalidInputError, match="파일이 없는"):
        await serving.load(
            db_session,
            settings=settings,
            dataset_id=dataset.id,
            number=2,
            device="cpu",
            training_active=False,
        )
    with pytest.raises(InvalidInputError, match="라벨 이름"):
        await serving.load(
            db_session,
            settings=settings,
            dataset_id=other.id,
            number=1,
            device="cpu",
            training_active=False,
        )
    with pytest.raises(InvalidInputError, match="없는 장치"):
        await serving.load(
            db_session,
            settings=settings,
            dataset_id=dataset.id,
            number=1,
            device="cuda:3",
            training_active=False,
        )
    training.remove_dataset_models(settings, dataset_id=dataset.id)
    training.remove_dataset_models(settings, dataset_id=other.id)


async def test_load_raises_conflict_for_another_device_too_many_or_a_gpu_while_training(
    db_session, monkeypatch
):
    # 준비
    settings = get_settings()
    dataset = await make_loadable_line(db_session)
    other = await make_loadable_line(db_session, "백과 문장")
    await serving.load(
        db_session,
        settings=settings,
        dataset_id=dataset.id,
        number=1,
        device="mps",
        training_active=False,
    )

    # 실행 · 확인: 다른 장치 · 학습 중 GPU는 막고, 학습 중이어도 CPU는 로드한다
    with pytest.raises(ConflictError, match="이미 mps"):
        await serving.load(
            db_session,
            settings=settings,
            dataset_id=dataset.id,
            number=1,
            device="cpu",
            training_active=False,
        )
    with pytest.raises(ConflictError, match="학습이 도는 동안"):
        await serving.load(
            db_session,
            settings=settings,
            dataset_id=other.id,
            number=1,
            device="mps",
            training_active=True,
        )
    on_cpu = await serving.load(
        db_session,
        settings=settings,
        dataset_id=other.id,
        number=1,
        device="cpu",
        training_active=True,
    )
    assert on_cpu.device == "cpu"
    monkeypatch.setattr(serving, "MAX_LOADED", 2)
    third = await make_loadable_line(db_session, "뉴스 주제")
    with pytest.raises(ConflictError, match="까지 로드합니다"):
        await serving.load(
            db_session,
            settings=settings,
            dataset_id=third.id,
            number=1,
            device="cpu",
            training_active=False,
        )
    for made in (dataset, other, third):
        training.remove_dataset_models(settings, dataset_id=made.id)


async def test_list_loaded_reads_the_phase_from_the_server_or_the_supervisor_state(db_session):
    # 준비
    settings = get_settings()
    dataset = await make_loadable_line(db_session)
    loaded = await serving.load(
        db_session,
        settings=settings,
        dataset_id=dataset.id,
        number=1,
        device="mps",
        training_active=False,
    )

    # 실행: 서버가 답함 → 관리 프로세스 없음 → 띄우는 중 → 멈춤
    ready = await serving.list_loaded(
        db_session, settings=settings, transport=trained_server_transport()
    )
    serving.remove_server_state(settings)
    no_supervisor = await serving.list_loaded(db_session, settings=settings, transport=_down())
    serving.write_server_state(settings, servers={loaded.id: True})
    starting = await serving.list_loaded(db_session, settings=settings, transport=_down())
    serving.write_server_state(settings, servers={loaded.id: False})
    stopped = await serving.list_loaded(db_session, settings=settings, transport=_down())

    # 확인
    assert ready[0].phase is serving.LoadPhase.READY
    assert (ready[0].memory_bytes, ready[0].load_seconds, ready[0].detail) == (
        1_080_000_000,
        0.8,
        "mps",
    )
    assert no_supervisor[0].phase is serving.LoadPhase.NO_SUPERVISOR
    assert starting[0].phase is serving.LoadPhase.STARTING
    assert stopped[0].phase is serving.LoadPhase.STOPPED
    assert serving.log_name(loaded.id) in stopped[0].detail
    specs = serving.server_specs(settings, ready)
    assert (specs[0].port, specs[0].max_len, specs[0].name) == (loaded.port, 24, "고객 문의 #1")
    serving.remove_server_state(settings)
    training.remove_dataset_models(settings, dataset_id=dataset.id)


async def test_predict_names_labels_in_model_order_and_sorts_by_probability(db_session):
    # 준비
    settings = get_settings()
    dataset = await make_loadable_line(db_session)
    await serving.load(
        db_session,
        settings=settings,
        dataset_id=dataset.id,
        number=1,
        device="mps",
        training_active=False,
    )

    # 실행
    result = await serving.predict(
        db_session,
        settings=settings,
        dataset_id=dataset.id,
        number=1,
        texts=["환불해 주세요", "언제 와요"],
        transport=trained_server_transport(),
    )

    # 확인: 칸 차례의 이름을 붙이고 확률이 높은 것부터
    assert [row.labels[0][0] for row in result.rows] == ["환불", "환불"]
    assert result.rows[0].labels == [("환불", 3.2, 0.95), ("인사", 0.1, 0.04), ("배송", -1.0, 0.01)]
    assert (result.ms, result.max_len, result.rows[0].tokens) == (
        14.5,
        24,
        ["[CLS]", "환불", "[SEP]"],
    )
    training.remove_dataset_models(settings, dataset_id=dataset.id)


async def test_predict_raises_conflict_when_not_loaded_or_not_ready(db_session):
    # 준비
    settings = get_settings()
    dataset = await make_loadable_line(db_session)

    # 실행 · 확인
    with pytest.raises(ConflictError, match="로드되어 있지 않은"):
        await serving.predict(
            db_session,
            settings=settings,
            dataset_id=dataset.id,
            number=1,
            texts=["a"],
            transport=trained_server_transport(),
        )
    await serving.load(
        db_session,
        settings=settings,
        dataset_id=dataset.id,
        number=1,
        device="mps",
        training_active=False,
    )
    with pytest.raises(ConflictError, match="준비되지 않았습니다"):
        await serving.predict(
            db_session,
            settings=settings,
            dataset_id=dataset.id,
            number=1,
            texts=["a"],
            transport=trained_server_transport(status="loading"),
        )
    training.remove_dataset_models(settings, dataset_id=dataset.id)


async def test_loaded_versions_are_kept_out_of_cleanup_and_file_deletion(db_session):
    # 준비: 가장 좋은 버전이 아닌 #1을 로드한다
    settings = get_settings()
    dataset = await make_loadable_line(db_session)
    db_session.add(
        TrainedModel(
            dataset_id=dataset.id,
            module="classification",
            number=3,
            status="done",
            base_model="BAAI/bge-m3",
            device="cpu",
            score=0.99,
        )
    )
    await db_session.commit()
    await serving.load(
        db_session,
        settings=settings,
        dataset_id=dataset.id,
        number=1,
        device="cpu",
        training_active=False,
    )

    # 실행
    plan = await model_catalog.cleanup_plan(db_session, settings=settings)

    # 확인: 정리에서 빠지고 파일을 지우려 하면 409, 언로드하면 지울 수 있다
    assert ("고객 문의 #1", "로드됨") in plan.protected
    with pytest.raises(ConflictError, match="로드된 버전"):
        await model_catalog.delete_version_files(
            db_session, settings=settings, dataset_id=dataset.id, number=1
        )
    assert await serving.unload(db_session, dataset_id=dataset.id, number=1)
    assert not await serving.unload(db_session, dataset_id=dataset.id, number=1)
    await model_catalog.delete_version_files(
        db_session, settings=settings, dataset_id=dataset.id, number=1
    )
    training.remove_dataset_models(settings, dataset_id=dataset.id)


async def test_unload_all_forgets_every_loaded_version(db_session):
    # 준비: 지난 실행에 로드한 버전 둘
    settings = get_settings()
    first = await make_loadable_line(db_session)
    second = await make_loadable_line(db_session, "백과 문장")
    for made in (first, second):
        await serving.load(
            db_session,
            settings=settings,
            dataset_id=made.id,
            number=1,
            device="cpu",
            training_active=False,
        )

    # 실행
    count = await serving.unload_all(db_session)

    # 확인
    assert count == 2
    assert await serving.count_loaded(db_session) == 0
    for made in (first, second):
        training.remove_dataset_models(settings, dataset_id=made.id)


async def _embedding_line(db_session, *, vectors: bool = True):
    """검색 임베딩 버전 #1(파일 · config.json · 문서 벡터)이 있는 데이터셋."""
    dataset = await make_loadable_line(db_session, "질의와 오답", labels=None)
    model = await training.get_model(db_session, dataset_id=dataset.id, number=1)
    model.settings = {"task": training.TASK_EMBEDDING, "max_len": 32}
    await db_session.commit()
    if vectors:
        folder = get_settings().storage_path / str(model.folder)
        (folder / training.VECTORS_FILE).write_bytes(b"0")
    return dataset


async def test_load_needs_document_vectors_for_an_embedding_version(db_session):
    # 준비
    settings = get_settings()
    without = await _embedding_line(db_session, vectors=False)

    # 실행 · 확인: 라벨 이름 대신 문서 벡터를 본다
    with pytest.raises(InvalidInputError, match="문서 벡터"):
        await serving.load(
            db_session,
            settings=settings,
            dataset_id=without.id,
            number=1,
            device="cpu",
            training_active=False,
        )
    training.remove_dataset_models(settings, dataset_id=without.id)


async def test_search_returns_hits_and_predict_refuses_an_embedding_version(db_session):
    # 준비
    settings = get_settings()
    dataset = await _embedding_line(db_session)
    await serving.load(
        db_session,
        settings=settings,
        dataset_id=dataset.id,
        number=1,
        device="cpu",
        training_active=False,
    )

    # 실행
    result = await serving.search(
        db_session,
        dataset_id=dataset.id,
        number=1,
        texts=["덕수궁의 원래 이름"],
        top=2,
        transport=search_server_transport(),
    )

    # 확인: 위 2개(번호 · 점수) · 문서 풀 크기, 분류 예측은 422 · 위 문서 수 범위 밖도 422
    assert result.rows[0].hits == [(1, 0.9), (2, 0.5)]
    assert (result.rows[0].tokens, result.documents, result.max_len) == (7, 3, 32)
    with pytest.raises(InvalidInputError, match="문장 분류"):
        await serving.predict(
            db_session,
            settings=settings,
            dataset_id=dataset.id,
            number=1,
            texts=["가"],
            transport=search_server_transport(),
        )
    with pytest.raises(InvalidInputError, match="위 문서 수"):
        await serving.search(db_session, dataset_id=dataset.id, number=1, texts=["가"], top=0)
    training.remove_dataset_models(settings, dataset_id=dataset.id)
