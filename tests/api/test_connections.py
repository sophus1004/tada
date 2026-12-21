"""시스템 모델 API 테스트: 역할마다 여러 개 등록 · 고치기 · 지우기 · 기본 고르기, 확인만 하기, /readyz가 다시 실행하지 않고 바뀌는지,
LLM의 공급자 · API 키(응답에 싣지 않기, 비우면 그 줄의 키 쓰기), 로드해 둔 내장 모델(번호 없음 · 기본)."""

from collections.abc import Iterator

import httpx
import pytest
from fastapi import status

from tada.api import connections as connections_api
from tada.api import health as health_api
from tada.main import app
from tada.system import embedding
from tests.system.helpers import (
    DECISION_MODEL_URL,
    EMBEDDING_MODEL,
    EMBEDDING_URL,
    LLM_KEY,
    LLM_URL,
    decision_model_transport,
    embedding_transport,
    llm_transport,
    refused_transport,
)

API = "/api/v1/connections"


def _fake_servers(request: httpx.Request) -> httpx.Response:
    """주소의 서버 이름으로 가짜 임베딩 · 판정 모델 · LLM 서버에 나눠 보낸다. 모르는 서버는 연결 거부."""
    if request.url.host == "embedding.test":
        return embedding_transport(dim=8).handle_request(request)
    if request.url.host == "decision_model.test":
        return decision_model_transport().handle_request(request)
    if request.url.host == "llm.test":
        return llm_transport().handle_request(request)
    return refused_transport().handle_request(request)


@pytest.fixture(autouse=True)
def fake_servers() -> Iterator[None]:
    """API와 /readyz가 실제 네트워크 대신 가짜 서버를 부르게 한다."""
    transport = httpx.MockTransport(_fake_servers)
    app.dependency_overrides[connections_api.get_http_transport] = lambda: transport
    app.dependency_overrides[health_api.get_http_transport] = lambda: transport
    yield
    app.dependency_overrides.clear()


LLM = {"role": "llm", "base_url": LLM_URL, "provider": "openai", "model": "test-chat"}
EMBEDDING = {"role": "embedding", "base_url": EMBEDDING_URL, "model": EMBEDDING_MODEL}
DECISION_MODEL = {"role": "decision_model", "base_url": DECISION_MODEL_URL}


async def _register(client, data: dict) -> dict:
    response = await client.post(API, json=data)
    assert response.status_code == status.HTTP_201_CREATED, response.text
    return response.json()


async def test_list_connections_is_empty_when_nothing_is_registered(client, db_session):
    # 실행
    response = await client.get(API)

    # 확인
    assert response.status_code == status.HTTP_200_OK
    assert response.json() == []


async def test_check_connection_tests_without_saving(client, db_session):
    # 실행
    response = await client.post(f"{API}/check", json=EMBEDDING)

    # 확인
    body = response.json()
    assert response.status_code == status.HTTP_200_OK
    assert body["ok"] is True
    assert body["facts"]["dim"] == 8
    assert (await client.get(API)).json() == []


async def test_check_connection_reports_refused_connection(client, db_session):
    # 실행
    response = await client.post(
        f"{API}/check", json={**DECISION_MODEL, "base_url": "http://127.0.0.1:8099"}
    )

    # 확인
    assert response.status_code == status.HTTP_200_OK
    assert response.json() == {"ok": False, "detail": "연결 거부", "facts": {}}


async def test_create_connection_registers_checks_and_lists_as_default(client, db_session):
    # 실행
    body = await _register(client, {**DECISION_MODEL, "base_url": f"{DECISION_MODEL_URL}/"})

    # 확인: 처음 등록한 모델이 그 역할의 기본이고, 이름을 비우면 역할 이름이다
    assert (body["role"], body["name"], body["base_url"], body["model"]) == (
        "decision_model",
        "판정 모델",
        DECISION_MODEL_URL,
        None,
    )
    assert body["is_default"] is True
    assert body["check"]["ok"] is True
    assert body["check"]["facts"]["device"] == "mps"
    listed = (await client.get(API)).json()
    assert [(row["id"], row["is_default"]) for row in listed] == [(body["id"], True)]


async def test_create_connection_keeps_first_as_default_and_star_moves_it(client, db_session):
    # 준비: LLM을 둘 등록했다
    first = await _register(client, {**LLM, "name": "작은 모델", "api_key": LLM_KEY})
    second = await _register(
        client, {**LLM, "name": "큰 모델", "model": "test-chat-mini", "api_key": LLM_KEY}
    )

    # 실행
    starred = await client.put(f"{API}/defaults/llm", json={"connection_id": second["id"]})
    listed = (await client.get(API)).json()
    readyz = (await client.get("/readyz")).json()

    # 확인: 기본이 둘째로 옮겨 가고 /readyz도 그 모델을 보인다
    assert second["is_default"] is False
    assert starred.status_code == status.HTTP_204_NO_CONTENT
    assert [(row["name"], row["is_default"]) for row in listed] == [
        ("작은 모델", False),
        ("큰 모델", True),
    ]
    llm_row = next(row for row in readyz["models"] if row["role"] == "llm")
    assert (llm_row["name"], llm_row["model"], llm_row["count"]) == ("큰 모델", "test-chat-mini", 2)
    assert first["id"] != second["id"]


async def test_set_default_returns_422_for_other_role_and_404_for_missing(client, db_session):
    # 준비
    embedding_row = await _register(client, EMBEDDING)

    # 실행
    wrong_role = await client.put(
        f"{API}/defaults/llm", json={"connection_id": embedding_row["id"]}
    )
    missing = await client.put(f"{API}/defaults/llm", json={"connection_id": 999})
    no_embedded = await client.put(f"{API}/defaults/llm", json={"connection_id": None})

    # 확인
    assert wrong_role.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert wrong_role.json() == {"detail": "그 모델은 이 역할의 모델이 아닙니다."}
    assert missing.status_code == status.HTTP_404_NOT_FOUND
    assert no_embedded.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT


async def test_create_connection_returns_422_when_address_is_not_http(client, db_session):
    # 실행
    response = await client.post(API, json={**DECISION_MODEL, "base_url": "127.0.0.1:8010"})

    # 확인
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert "http:// 또는 https://" in response.json()["detail"]


async def test_create_connection_returns_422_when_embedding_model_is_missing(client, db_session):
    # 실행
    response = await client.post(API, json={"role": "embedding", "base_url": EMBEDDING_URL})

    # 확인
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert "모델 이름" in response.json()["detail"]


async def test_create_connection_returns_422_for_unknown_role(client, db_session):
    # 실행
    response = await client.post(API, json={**DECISION_MODEL, "role": "target"})

    # 확인
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT


async def test_create_llm_connection_checks_and_hides_key(client, db_session):
    # 실행
    body = await _register(client, {**LLM, "api_key": LLM_KEY})

    # 확인
    assert (body["provider"], body["model"], body["api_key_hint"]) == (
        "openai",
        "test-chat",
        "sk-t…cdef",
    )
    assert body["check"]["ok"] is True
    assert body["check"]["facts"]["models"] == ["test-chat", "test-chat-mini"]
    assert LLM_KEY not in str(body)
    assert LLM_KEY not in (await client.get(API)).text


async def test_update_llm_connection_keeps_saved_key_when_key_is_left_blank(client, db_session):
    # 준비
    saved = await _register(client, {**LLM, "api_key": LLM_KEY})

    # 실행
    response = await client.put(
        f"{API}/{saved['id']}", json={**LLM, "model": "test-chat-mini", "api_key": ""}
    )

    # 확인
    body = response.json()
    assert response.status_code == status.HTTP_200_OK
    assert body["api_key_hint"] == "sk-t…cdef"
    assert body["check"]["ok"] is True
    assert body["check"]["detail"].startswith("test-chat-mini · ")


async def test_update_llm_connection_drops_saved_key_when_server_changes(client, db_session):
    # 준비
    saved = await _register(client, {**LLM, "api_key": LLM_KEY})

    # 실행: 다른 서버로 바꾸면서 키를 비운다(앞 서버의 키를 새 서버에 보내지 않는다).
    response = await client.put(
        f"{API}/{saved['id']}", json={**LLM, "base_url": "http://other.test/v1"}
    )

    # 확인
    body = response.json()
    assert body["api_key_hint"] is None
    assert body["check"] == {"ok": False, "detail": "API 키 필요", "facts": {}}


async def test_update_connection_returns_404_when_missing(client, db_session):
    # 실행
    response = await client.put(f"{API}/999", json=DECISION_MODEL)

    # 확인
    assert response.status_code == status.HTTP_404_NOT_FOUND
    assert response.json() == {"detail": "등록한 모델이 없습니다."}


async def test_check_llm_connection_uses_that_rows_key_and_lists_models(client, db_session):
    # 준비
    saved = await _register(client, {**LLM, "api_key": LLM_KEY})

    # 실행: 모델을 비우고 그 줄로 확인하면 저장된 키로 모델 목록을 받는다.
    response = await client.post(
        f"{API}/check", json={**LLM, "model": "", "connection_id": saved["id"]}
    )
    without_row = await client.post(f"{API}/check", json={**LLM, "model": ""})

    # 확인
    body = response.json()
    assert body["ok"] is True
    assert body["detail"].startswith("모델 2개 · ")
    assert body["facts"]["models"] == ["test-chat", "test-chat-mini"]
    assert without_row.json() == {"ok": False, "detail": "API 키 필요", "facts": {}}


async def test_check_llm_connection_reports_rejected_key(client, db_session):
    # 실행
    response = await client.post(f"{API}/check", json={**LLM, "api_key": "sk-wrong-key-000000"})

    # 확인
    assert response.json() == {"ok": False, "detail": "API 키 거부", "facts": {}}


async def test_create_llm_connection_returns_422_without_provider_or_model(client, db_session):
    # 실행
    no_provider = await client.post(
        API, json={"role": "llm", "base_url": LLM_URL, "model": "test-chat"}
    )
    no_model = await client.post(API, json={**LLM, "model": "", "api_key": LLM_KEY})

    # 확인
    assert no_provider.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert no_provider.json() == {"detail": "LLM 공급자를 골라 주세요."}
    assert no_model.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert "모델 이름" in no_model.json()["detail"]


async def test_create_connection_ignores_provider_for_other_roles(client, db_session):
    # 실행
    body = await _register(client, {**DECISION_MODEL, "provider": "openai"})

    # 확인
    assert body["provider"] is None


async def test_create_embedding_connection_reports_dimension_mismatch(client, db_session):
    # 준비
    await embedding.register_model(db_session, name=EMBEDDING_MODEL, dim=1024)

    # 실행
    body = await _register(client, EMBEDDING)

    # 확인
    assert body["check"]["ok"] is False
    assert body["check"]["detail"] == "차원 불일치 · 등록 1024 · 지금 8"


async def test_readyz_changes_right_after_registering_and_deleting(client, db_session):
    # 준비
    before = (await client.get("/readyz")).json()["info"]

    # 실행
    await _register(client, EMBEDDING)
    decision_model = await _register(client, DECISION_MODEL)
    await _register(client, {**LLM, "api_key": LLM_KEY})
    saved = (await client.get("/readyz")).json()["info"]
    await client.delete(f"{API}/{decision_model['id']}")
    deleted = (await client.get("/readyz")).json()["info"]

    # 확인
    assert (before["embedding"]["detail"], before["decision_model"]["detail"]) == (
        "미연결",
        "미연결",
    )
    assert saved["embedding"]["ok"] is True
    assert saved["embedding"]["detail"].startswith("연결됨 · 8차원 · ")
    assert saved["decision_model"]["detail"].startswith("연결됨 · mps · english,multilingual · ")
    assert saved["llm"]["detail"].startswith("연결됨 · test-chat · ")
    assert deleted["decision_model"] == {"ok": False, "detail": "미연결"}
    assert deleted["embedding"]["ok"] is True


async def test_readyz_reports_failed_registered_connection(client, db_session):
    # 준비
    await _register(client, {**DECISION_MODEL, "base_url": "http://127.0.0.1:8099"})

    # 실행
    response = await client.get("/readyz")

    # 확인
    assert response.json()["info"]["decision_model"] == {"ok": False, "detail": "실패 · 연결 거부"}


async def test_delete_connection_returns_404_when_missing(client, db_session):
    # 실행
    response = await client.delete(f"{API}/999")

    # 확인
    assert response.status_code == status.HTTP_404_NOT_FOUND
    assert response.json() == {"detail": "등록한 모델이 없습니다."}


async def test_delete_default_connection_makes_next_registered_the_default(client, db_session):
    # 준비: 둘을 등록하고 둘째를 기본으로 골랐다
    first = await _register(client, {**DECISION_MODEL, "name": "가"})
    second = await _register(client, {**DECISION_MODEL, "name": "나"})
    await client.put(f"{API}/defaults/decision_model", json={"connection_id": second["id"]})

    # 실행
    response = await client.delete(f"{API}/{second['id']}")

    # 확인: 기본으로 고른 줄이 없어지면 가장 먼저 등록한 줄이 기본이다
    assert response.status_code == status.HTTP_204_NO_CONTENT
    listed = (await client.get(API)).json()
    assert [(row["id"], row["is_default"]) for row in listed] == [(first["id"], True)]


async def test_list_connections_shows_embedded_model_as_default_without_id(
    client, db_session, choose_embedded_models
):
    # 준비: 임베딩을 하나 등록해 두었고, bge-m3를 로드해 두었다
    registered = await _register(client, EMBEDDING)
    choose_embedded_models(embedding="bge-m3")

    # 실행
    response = await client.get(API)

    # 확인: 내장 모델은 번호 없이 맨 앞에 서고, 고르기 전에는 내장 모델이 기본이다
    rows = response.json()
    assert [(row["id"], row["embedded"], row["is_default"]) for row in rows] == [
        (None, "bge-m3", True),
        (registered["id"], None, False),
    ]
    assert rows[0]["base_url"] == "http://127.0.0.1:8001/v1"


async def test_registered_model_can_be_default_while_embedded_model_runs(
    client, db_session, choose_embedded_models
):
    # 준비
    choose_embedded_models(embedding="bge-m3")
    registered = await _register(client, EMBEDDING)

    # 실행: 등록한 모델을 기본으로 고른 뒤 다시 내장 모델로 돌린다
    await client.put(f"{API}/defaults/embedding", json={"connection_id": registered["id"]})
    picked = (await client.get(API)).json()
    back = await client.put(f"{API}/defaults/embedding", json={"connection_id": None})
    after = (await client.get(API)).json()

    # 확인
    assert [row["is_default"] for row in picked] == [False, True]
    assert back.status_code == status.HTTP_204_NO_CONTENT
    assert [row["is_default"] for row in after] == [True, False]
