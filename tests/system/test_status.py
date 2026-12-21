"""외부 연결 상태 테스트: 같은 연결은 1분 동안 다시 부르지 않고, 바뀐 연결은 바로 확인한다.
내장 모델은 모델 서버의 단계(확인하는 중 · 불러오는 중 · 종료됨)를 먼저 보이고 기억하지 않는다."""

import dataclasses

from tada.system import connections as connections_service
from tada.system import serving
from tada.system import status as status_service
from tada.system.config import get_settings
from tada.system.connections import new_connection
from tada.system.embedded_models import CATALOG, MODELS_OF_ROLE
from tada.system.models import ConnectionRole, LlmProvider
from tests.system.helpers import (
    DECISION_MODEL_URL,
    LLM_KEY,
    LLM_URL,
    decision_model_transport,
    llm_transport,
    model_server_transport,
    refused_transport,
)

# 확인하는 중인 모델: 전체 2GB 가운데 0.5GB
GB = 1024**3


async def test_connection_status_reuses_recent_result_for_same_connection(db_session):
    # 준비
    transport = decision_model_transport()
    connection = await connections_service.save_connection(
        db_session, role=ConnectionRole.DECISION_MODEL, base_url=DECISION_MODEL_URL, model=None
    )

    # 실행
    first = await status_service.connection_status(db_session, connection, transport=transport)
    second = await status_service.connection_status(db_session, connection, transport=transport)

    # 확인
    assert first is second
    assert len(transport.requests) == 2  # /health와 판정 한 번씩, 한 번만 확인했다


async def test_connection_status_checks_again_when_connection_changes(db_session):
    # 준비
    transport = decision_model_transport()
    connection = await connections_service.save_connection(
        db_session, role=ConnectionRole.DECISION_MODEL, base_url=DECISION_MODEL_URL, model=None
    )
    await status_service.connection_status(db_session, connection, transport=transport)

    # 실행
    changed = await connections_service.save_connection(
        db_session, role=ConnectionRole.DECISION_MODEL, base_url=DECISION_MODEL_URL, model="english"
    )
    await status_service.connection_status(db_session, changed, transport=transport)

    # 확인
    assert len(transport.requests) == 4


async def test_connection_status_checks_again_when_recheck_is_asked(db_session):
    # 준비
    transport = decision_model_transport()
    connection = await connections_service.save_connection(
        db_session, role=ConnectionRole.DECISION_MODEL, base_url=DECISION_MODEL_URL, model=None
    )
    await status_service.connection_status(db_session, connection, transport=transport)

    # 실행
    await status_service.connection_status(
        db_session, connection, recheck=True, transport=transport
    )

    # 확인
    assert len(transport.requests) == 4


async def test_check_connection_checks_llm_with_model_list(db_session):
    # 준비
    connection = new_connection(
        role=ConnectionRole.LLM,
        base_url=LLM_URL,
        model="test-chat",
        provider=LlmProvider.OPENAI,
        api_key=LLM_KEY,
    )

    # 실행
    result = await status_service.check_connection(
        db_session, connection, transport=llm_transport()
    )

    # 확인
    assert result.ok
    assert result.detail.startswith("test-chat · ")


async def test_readiness_shows_verify_progress_of_embedded_model(
    db_session, choose_embedded_models
):
    # 준비
    choose_embedded_models(embedding="bge-m3")
    transport = model_server_transport(
        phase="verifying", done_bytes=GB // 2, total_bytes=2 * GB, device=""
    )

    # 실행
    readiness = await status_service.collect_readiness(get_settings(), transport=transport)

    # 확인
    embedding = readiness.models[0]
    assert readiness.info["embedding"].detail == "확인하는 중 · 25% · 0.5 / 2.0GB"
    assert not readiness.info["embedding"].ok
    assert (embedding.role, embedding.embedded, embedding.state) == (
        "embedding",
        "bge-m3",
        "verifying",
    )
    assert (embedding.done_bytes, embedding.total_bytes, embedding.eta_s) == (GB // 2, 2 * GB, 120)
    assert embedding.model == "BAAI/bge-m3"


async def test_readiness_waits_while_old_model_server_still_answers(
    db_session, choose_embedded_models, monkeypatch
):
    # 준비: d1-2B에서 같은 역할의 다른 모델(가짜)로 바꿨는데 앞 서버가 아직 답한다
    settings = get_settings()
    monkeypatch.setitem(CATALOG, "other", dataclasses.replace(CATALOG["d1-2b"], key="other"))
    monkeypatch.setitem(MODELS_OF_ROLE, ConnectionRole.DECISION_MODEL, ("d1-2b", "other"))
    choose_embedded_models(decision_model="other")
    serving.write_embedded_state(settings, roles={"decision_model": True})
    transport = model_server_transport(model="d1-2b")

    # 실행
    readiness = await status_service.collect_readiness(settings, transport=transport)
    serving.remove_server_state(settings)

    # 확인: 앞 모델의 답을 새 모델의 것으로 기억하지 않는다
    assert readiness.info["decision_model"].detail == "불러오는 중 · 띄우는 중"
    assert readiness.models[1].state == "loading"


async def test_readiness_shows_starting_until_supervisor_spawns_model_server(
    db_session, choose_embedded_models
):
    # 준비: 올렸지만 서버가 아직 답하지 않는다
    settings = get_settings()
    choose_embedded_models(embedding="bge-m3")
    serving.write_embedded_state(settings, roles={})

    # 실행
    readiness = await status_service.collect_readiness(settings, transport=refused_transport())
    serving.remove_server_state(settings)

    # 확인
    assert readiness.info["embedding"].detail == "불러오는 중 · 띄우는 중"


async def test_readiness_shows_failure_when_model_server_stopped(
    db_session, choose_embedded_models
):
    # 준비: 관리 프로세스가 서버가 멈췄다고 적었다
    settings = get_settings()
    choose_embedded_models(embedding="bge-m3")
    serving.write_embedded_state(settings, roles={"embedding": False})

    # 실행
    readiness = await status_service.collect_readiness(settings, transport=refused_transport())
    serving.remove_server_state(settings)

    # 확인
    assert readiness.info["embedding"].detail == "실패 · 모델 서버 종료됨"


async def test_readiness_checks_embedded_model_like_server_when_ready(
    db_session, choose_embedded_models
):
    # 준비
    choose_embedded_models(decision_model="d1-2b")
    transport = model_server_transport(model="d1-2b")

    # 실행
    readiness = await status_service.collect_readiness(get_settings(), transport=transport)

    # 확인: 준비되면 판정 하나로 확인한다
    decision_model = readiness.models[1]
    assert readiness.info["decision_model"].ok
    assert readiness.info["decision_model"].detail.startswith("연결됨 · mps")
    assert (decision_model.embedded, decision_model.state, decision_model.device) == (
        "d1-2B",
        "ok",
        "mps",
    )


async def test_readiness_shows_embedded_model_server_off(db_session, choose_embedded_models):
    # 준비
    choose_embedded_models(embedding="bge-m3")

    # 실행
    readiness = await status_service.collect_readiness(
        get_settings(), transport=refused_transport()
    )

    # 확인
    assert readiness.info["embedding"].detail == "실패 · 모델 서버 종료됨"
    assert readiness.models[0].state == "failed"


async def test_connection_status_does_not_remember_while_embedded_model_prepares(
    db_session, choose_embedded_models
):
    # 준비: 불러오는 중에 한 번 물었다
    choose_embedded_models(embedding="bge-m3")
    connection = await connections_service.get_connection(db_session, role=ConnectionRole.EMBEDDING)
    assert connection is not None
    await status_service.connection_status(
        db_session, connection, transport=model_server_transport(phase="loading")
    )

    # 실행: 준비된 뒤 다시 묻는다
    result = await status_service.connection_status(
        db_session, connection, transport=model_server_transport()
    )

    # 확인: 1분을 기다리지 않고 바로 연결됨이다
    assert result.ok
    assert result.facts["device"] == "mps"


async def test_readiness_lists_three_models_off_when_nothing_is_connected(db_session):
    # 실행
    readiness = await status_service.collect_readiness(
        get_settings(), transport=refused_transport()
    )

    # 확인
    assert [(model.role, model.state, model.embedded) for model in readiness.models] == [
        ("embedding", "off", None),
        ("decision_model", "off", None),
        ("llm", "off", None),
    ]
    assert [model.count for model in readiness.models] == [0, 0, 0]
