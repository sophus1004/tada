"""시스템 모델 저장 테스트: 주소 검사, 역할마다 여러 개 등록 · 고치기 · 지우기, 기본 고르기, 내장 모델과 등록한 모델."""

import pytest

from tada.system import connections as connections_service
from tada.system.exceptions import InvalidInputError, NotFoundError
from tada.system.models import ConnectionRole, LlmProvider


def test_normalize_base_url_strips_trailing_slash():
    # 실행
    url = connections_service.normalize_base_url("  http://127.0.0.1:8010/  ")

    # 확인
    assert url == "http://127.0.0.1:8010"


@pytest.mark.parametrize("value", ["127.0.0.1:8010", "ftp://server", "http://", "file:///tmp"])
def test_normalize_base_url_rejects_non_web_address(value):
    # 실행
    with pytest.raises(InvalidInputError) as caught:
        connections_service.normalize_base_url(value)

    # 확인
    assert "http:// 또는 https://" in caught.value.message


def test_new_connection_requires_model_for_embedding():
    # 실행
    with pytest.raises(InvalidInputError) as caught:
        connections_service.new_connection(
            role=ConnectionRole.EMBEDDING, base_url="http://127.0.0.1:12434/v1", model="  "
        )

    # 확인
    assert "모델 이름" in caught.value.message


def test_new_connection_keeps_empty_decision_model_name_as_auto():
    # 실행
    connection = connections_service.new_connection(
        role=ConnectionRole.DECISION_MODEL, base_url="http://127.0.0.1:8010", model=""
    )

    # 확인
    assert connection.model is None


DECISION_MODEL_URL = "http://127.0.0.1:8010"
EMBEDDING_URL = "http://127.0.0.1:8020/v1"


async def _register(db_session, role: ConnectionRole, base_url: str, model: str | None, **kwargs):
    return await connections_service.create_connection(
        db_session, role=role, base_url=base_url, model=model, **kwargs
    )


async def test_get_connection_returns_none_when_not_registered(db_session):
    # 실행
    connection = await connections_service.get_connection(
        db_session, role=ConnectionRole.DECISION_MODEL
    )

    # 확인
    assert connection is None


async def test_create_connection_names_row_by_model_or_role(db_session):
    # 실행
    named = await _register(
        db_session, ConnectionRole.DECISION_MODEL, DECISION_MODEL_URL, None, name="  사내  "
    )
    by_role = await _register(db_session, ConnectionRole.DECISION_MODEL, DECISION_MODEL_URL, None)
    by_model = await _register(db_session, ConnectionRole.EMBEDDING, EMBEDDING_URL, "bge-m3")

    # 확인
    assert (named.name, by_role.name, by_model.name) == ("사내", "판정 모델", "bge-m3")


async def test_get_connection_returns_first_registered_until_default_is_chosen(db_session):
    # 준비
    first = await _register(db_session, ConnectionRole.DECISION_MODEL, DECISION_MODEL_URL, None)
    second = await _register(
        db_session, ConnectionRole.DECISION_MODEL, "http://127.0.0.1:8011", "english"
    )

    # 실행
    before = await connections_service.get_connection(
        db_session, role=ConnectionRole.DECISION_MODEL
    )
    await connections_service.set_default(
        db_session, role=ConnectionRole.DECISION_MODEL, connection_id=second.id
    )
    after = await connections_service.get_connection(db_session, role=ConnectionRole.DECISION_MODEL)

    # 확인
    assert before is not None and before.id == first.id
    assert after is not None and after.id == second.id


async def test_get_connection_uses_picked_row_and_falls_back_to_default(db_session):
    # 준비
    default = await _register(
        db_session, ConnectionRole.LLM, "http://llm.test/v1", "a", provider=LlmProvider.OPENAI
    )
    picked = await _register(
        db_session, ConnectionRole.LLM, "http://llm.test/v1", "b", provider=LlmProvider.OPENAI
    )
    embedding_row = await _register(db_session, ConnectionRole.EMBEDDING, EMBEDDING_URL, "m")

    # 실행
    found = await connections_service.get_connection(
        db_session, role=ConnectionRole.LLM, connection_id=picked.id
    )
    other_role = await connections_service.get_connection(
        db_session, role=ConnectionRole.LLM, connection_id=embedding_row.id
    )
    missing = await connections_service.get_connection(
        db_session, role=ConnectionRole.LLM, connection_id=999
    )

    # 확인: 다른 역할 · 없어진 번호는 그 역할의 기본으로 돌아간다
    assert found is not None and found.id == picked.id
    assert other_role is not None and other_role.id == default.id
    assert missing is not None and missing.id == default.id


async def test_update_connection_changes_row_and_keeps_key_when_blank(db_session):
    # 준비
    saved = await _register(
        db_session,
        ConnectionRole.LLM,
        "http://llm.test/v1",
        "a",
        provider=LlmProvider.OPENAI,
        api_key="sk-1",
    )

    # 실행
    updated = await connections_service.update_connection(
        db_session,
        connection_id=saved.id,
        base_url="http://llm.test/v1/",
        model="b",
        provider=LlmProvider.OPENAI,
        api_key="",
        name="새 이름",
    )

    # 확인
    assert (updated.name, updated.model, updated.api_key) == ("새 이름", "b", "sk-1")


async def test_update_connection_fails_when_missing(db_session):
    # 실행
    with pytest.raises(NotFoundError):
        await connections_service.update_connection(
            db_session, connection_id=999, base_url=DECISION_MODEL_URL, model=None
        )


async def test_delete_connection_clears_chosen_default(db_session):
    # 준비
    first = await _register(db_session, ConnectionRole.DECISION_MODEL, DECISION_MODEL_URL, None)
    second = await _register(db_session, ConnectionRole.DECISION_MODEL, DECISION_MODEL_URL, None)
    await connections_service.set_default(
        db_session, role=ConnectionRole.DECISION_MODEL, connection_id=second.id
    )

    # 실행
    await connections_service.delete_connection(db_session, connection_id=second.id)

    # 확인
    defaults = await connections_service.default_keys(db_session)
    assert defaults[ConnectionRole.DECISION_MODEL] == first.id


async def test_delete_connection_fails_when_missing(db_session):
    # 실행
    with pytest.raises(NotFoundError):
        await connections_service.delete_connection(db_session, connection_id=999)


async def test_set_default_fails_for_other_role(db_session):
    # 준비
    embedding_row = await _register(db_session, ConnectionRole.EMBEDDING, EMBEDDING_URL, "m")

    # 실행
    with pytest.raises(InvalidInputError) as caught:
        await connections_service.set_default(
            db_session, role=ConnectionRole.LLM, connection_id=embedding_row.id
        )

    # 확인
    assert caught.value.message == connections_service.ROLE_MISMATCH_MESSAGE


async def test_set_default_fails_for_embedded_when_nothing_runs(db_session):
    # 실행
    with pytest.raises(InvalidInputError):
        await connections_service.set_default(
            db_session, role=ConnectionRole.EMBEDDING, connection_id=None
        )


async def test_save_connection_updates_default_row_instead_of_adding(db_session):
    # 준비
    await connections_service.save_connection(
        db_session, role=ConnectionRole.DECISION_MODEL, base_url=DECISION_MODEL_URL, model=None
    )

    # 실행
    saved = await connections_service.save_connection(
        db_session,
        role=ConnectionRole.DECISION_MODEL,
        base_url="https://decision-model.example",
        model="english",
    )

    # 확인
    rows = await connections_service.list_connections(db_session)
    assert (saved.base_url, saved.model) == ("https://decision-model.example", "english")
    assert [(row.role, row.base_url) for row in rows] == [
        ("decision_model", "https://decision-model.example")
    ]


async def test_get_connection_returns_embedded_server_before_choice(
    db_session, choose_embedded_models
):
    # 준비: 외부 임베딩 서버를 등록해 둔 뒤 실행할 때 내장 모델을 골랐다
    await _register(db_session, ConnectionRole.EMBEDDING, EMBEDDING_URL, "m")
    choose_embedded_models(embedding="bge-m3")

    # 실행
    connection = await connections_service.get_connection(db_session, role=ConnectionRole.EMBEDDING)

    # 확인
    assert connection is not None
    assert connection.id is None
    assert (connection.base_url, connection.model) == ("http://127.0.0.1:8001/v1", "BAAI/bge-m3")


async def test_get_connection_returns_chosen_row_while_embedded_runs(
    db_session, choose_embedded_models
):
    # 준비
    registered = await _register(db_session, ConnectionRole.EMBEDDING, EMBEDDING_URL, "m")
    choose_embedded_models(embedding="bge-m3")
    await connections_service.set_default(
        db_session, role=ConnectionRole.EMBEDDING, connection_id=registered.id
    )

    # 실행
    connection = await connections_service.get_connection(db_session, role=ConnectionRole.EMBEDDING)

    # 확인
    assert connection is not None and connection.id == registered.id


async def test_get_connection_returns_registered_row_when_embedded_choice_stops(
    db_session, choose_embedded_models
):
    # 준비: 내장 모델을 기본으로 골랐는데 다음 실행에는 로드하지 않았다
    registered = await _register(db_session, ConnectionRole.EMBEDDING, EMBEDDING_URL, "m")
    choose_embedded_models(embedding="bge-m3")
    await connections_service.set_default(
        db_session, role=ConnectionRole.EMBEDDING, connection_id=None
    )
    choose_embedded_models(embedding="")

    # 실행
    connection = await connections_service.get_connection(db_session, role=ConnectionRole.EMBEDDING)

    # 확인
    assert connection is not None and connection.id == registered.id


async def test_list_connections_puts_embedded_servers_before_registered_rows(
    db_session, choose_embedded_models
):
    # 준비
    await _register(db_session, ConnectionRole.DECISION_MODEL, DECISION_MODEL_URL, None)
    choose_embedded_models(embedding="bge-m3", decision_model="d1-2b")

    # 실행
    rows = await connections_service.list_connections(db_session)

    # 확인
    assert [(row.role, row.id is None, row.base_url) for row in rows] == [
        ("embedding", True, "http://127.0.0.1:8001/v1"),
        ("decision_model", True, "http://127.0.0.1:8002"),
        ("decision_model", False, DECISION_MODEL_URL),
    ]
