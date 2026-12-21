"""외부 모델과 유료 요청 없이 실제 콜백, 모의 발급자 서명, 스트림과 작업 실행기 간 갱신을 검증한다."""

import asyncio
import base64
import hashlib
import json
import os
import time
from urllib.parse import parse_qs, urlparse
from uuid import UUID

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

from dent.api import connections as connections_api
from dent.main import app
from dent.system import chatgpt_auth as auth
from dent.system import connections, llm
from dent.system.config import get_settings
from dent.system.exceptions import ExternalServiceError, InvalidInputError
from dent.system.models import ConnectionRole, LlmProvider

ROOT = "/api/v1/chatgpt"
REG = "oaiapp_mock"
USER = "example"
MODEL = "example-1"


@pytest.fixture
def local(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "directory", lambda: tmp_path)
    return tmp_path


class Issuer:
    def __init__(self):
        self.key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        self.params = {}
        self.claims = {}
        self.scope = auth.SCOPES
        self.refresh_count = 0
        self.calls = []
        self.limited = False
        self.delete = False
        self.transport = httpx.MockTransport(self.handle)

    def handle(self, r):
        if r.url.path == "/.well-known/jwks.json":
            key = jwt.algorithms.RSAAlgorithm.to_jwk(self.key.public_key(), as_dict=True)
            return httpx.Response(200, json={"keys": [dict(key, kid="one", alg="RS256")]})
        if r.url.path.endswith("/token"):
            form = parse_qs(r.content.decode())
            assert form["client_id"] == [REG] and form["resource"] == [auth.RESOURCE]
            if form["grant_type"] == ["refresh_token"]:
                self.refresh_count += 1
                assert form["refresh_token"] == ["renew"] and "scope" not in form
                return httpx.Response(
                    200,
                    json={
                        "token_type": "Bearer",
                        "expires_in": 3600,
                        "access_token": "new",
                        "refresh_token": "rotated",
                    },
                )
            challenge = (
                base64.urlsafe_b64encode(hashlib.sha256(form["code_verifier"][0].encode()).digest())
                .decode()
                .rstrip("=")
            )
            assert (
                self.params["code_challenge"] == [challenge]
                and form["redirect_uri"] == self.params["redirect_uri"]
            )
            claims = {
                "iss": auth.ISSUER,
                "aud": REG,
                "sub": USER,
                "nonce": self.params["nonce"][0],
                "iat": int(time.time()),
                "exp": int(time.time()) + 1000,
                "email": "test@example.org",
                **self.claims,
            }
            identity = jwt.encode(claims, self.key, algorithm="RS256", headers={"kid": "one"})
            return httpx.Response(
                200,
                json={
                    "access_token": "test-access",
                    "refresh_token": "renew",
                    "scope": self.scope,
                    "id_token": identity,
                    "expires_in": 3600,
                    "token_type": "Bearer",
                },
            )
        if r.url.path.endswith("/revoke"):
            self.delete = True
            return httpx.Response(200)
        assert r.url.host == "api.openai.com"
        assert r.headers["authorization"] in ("Bearer test-access", "Bearer new")
        if r.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {"slug": MODEL, "display_name": "Example 1", "visibility": "list"},
                        {"slug": "not-listed", "visibility": "hidden"},
                    ]
                },
            )
        assert r.url.path == "/v1/responses"
        body = json.loads(r.content)
        self.calls.append(body)
        if self.limited:
            return httpx.Response(
                429, json={"error": {"code": "subscription_sharing_usage_limit_exceeded"}}
            )
        output = [{"type": "message", "content": [{"type": "output_text", "text": "완료"}]}]
        if body.get("tools") and body["input"][-1].get("type") != "function_call_output":
            output = [
                {
                    "type": "function_call",
                    "name": "review",
                    "namespace": "dent",
                    "call_id": "c1",
                    "arguments": '{"item":3}',
                }
            ]
        event = {
            "type": "response.completed",
            "response": {"output": output, "usage": {"input_tokens": 20, "output_tokens": 7}},
        }
        return httpx.Response(
            200, text="event: response.completed\ndata: " + json.dumps(event) + "\n\n"
        )


@pytest.fixture
def server(local):
    issuer = Issuer()
    app.dependency_overrides[connections_api.get_http_transport] = lambda: issuer.transport
    yield issuer
    app.dependency_overrides.pop(connections_api.get_http_transport, None)


@pytest.fixture
async def browser(server):
    origin = f"http://127.0.0.1:{get_settings().port}"
    async with httpx.AsyncClient(
        base_url=origin, transport=httpx.ASGITransport(app=app), headers={"Origin": origin}
    ) as client:
        yield client


async def authorize(browser, server, profile=None):
    res = await browser.post(ROOT + "/login", json={"profile": profile})
    assert res.status_code == 200
    url = urlparse(res.json()["url"])
    assert url.hostname == "auth.openai.com"
    params = server.params = parse_qs(url.query)
    assert params["client_id"] == ([REG] if profile else [auth.REGISTER])
    assert ("agent_name_hint" in params) == (not profile)
    return {
        "state": params["state"][0],
        "code": "mock-code",
        **({} if profile else {"client_id": REG}),
    }


async def login(browser, server):
    params = await authorize(browser, server)
    res = await browser.get("/auth/callback", params=params)
    assert "chatgpt=connected" in res.headers["location"]
    assert "invalid" in (await browser.get("/auth/callback", params=params)).headers["location"]
    data = await browser.get(ROOT + "/profiles")
    assert (
        "test-access" not in data.text and "renew" not in data.text and "id_token" not in data.text
    )
    return data.json()[0]["id"]


async def test_login_select_chat_and_logout(browser, server, db_session, local):
    profile = await login(browser, server)
    if os.name != "nt":
        assert (local / f"{profile}.json").stat().st_mode & 0o077 == 0
    assert (await browser.get(f"{ROOT}/{profile}/models")).json() == {MODEL: "Example 1"}
    assert (
        await browser.post(f"{ROOT}/{profile}/connect", json={"model": "not-listed"})
    ).status_code == 422
    response = await browser.post(
        f"{ROOT}/{profile}/connect", json={"model": MODEL, "make_default": True}
    )
    assert response.status_code == 200
    conn = await connections.get_connection(db_session, role=ConnectionRole.LLM)
    assert conn.provider == "chatgpt" and conn.api_key is None
    assert (await browser.get("/api/v1/connections")).json()[0]["check"]["ok"]
    assert not server.calls
    msgs = [llm.ChatMessage("system", "지시"), llm.ChatMessage("user", "시작")]
    tools = [llm.ToolSpec("review", "검토", {"type": "object"})]
    reply = await llm.chat(
        conn, messages=msgs, tools=tools, max_tokens=1024, transport=server.transport
    )
    assert reply.tool_calls[0].arguments == {"item": 3} and reply.output_tokens == 7
    msgs += [
        llm.ChatMessage("assistant", "", tuple(reply.tool_calls)),
        llm.ChatMessage("tool", "응답", tool_call_id="c1"),
    ]
    reply = await llm.chat(
        conn, messages=msgs, tools=tools, max_tokens=1024, transport=server.transport
    )
    assert reply.content == "완료"
    body = server.calls[-1]
    assert (
        set(body) == {"store", "stream", "model", "tools", "input"}
        and body["store"] is False
        and body["stream"] is True
    )
    assert body["input"][0]["role"] == "developer" and body["tools"][0]["type"] == "namespace"
    assert body["input"][-2]["namespace"] == "dent" and body["input"][-1]["call_id"] == "c1"
    assert (await browser.post(f"{ROOT}/{profile}/logout", json={})).json()["revoked"]
    assert server.delete and not auth.read(UUID(profile)).access
    with pytest.raises(ExternalServiceError, match="로그인"):
        await llm.complete(conn, messages=msgs, max_tokens=4, transport=server.transport)
    params = await authorize(browser, server, profile)
    server.claims = {"sub": "other"}
    assert "failed" in (await browser.get("/auth/callback", params=params)).headers["location"]
    assert not auth.read(UUID(profile)).access


@pytest.mark.parametrize(
    "claims", [{"nonce": "wrong"}, {"iss": "wrong"}, {"exp": 1}, {"aud": "wrong"}]
)
async def test_callback_security(browser, server, claims):
    params = await authorize(browser, server)
    assert (
        "invalid"
        in (await browser.get("/auth/callback", params={**params, "state": "bad"})).headers[
            "location"
        ]
    )
    server.claims = claims
    assert "failed" in (await browser.get("/auth/callback", params=params)).headers["location"]
    assert (await browser.get(ROOT + "/profiles")).json() == []


async def test_refused_scope_and_endpoint_isolation(browser, server):
    server.scope = "openid email"
    profile = await login(browser, server)
    assert not (await browser.get(ROOT + "/profiles")).json()[0]["granted"]
    assert (await browser.post(f"{ROOT}/{profile}/connect", json={"model": MODEL})).is_error
    assert (
        await browser.post(ROOT + "/login", json={}, headers={"Origin": "https://other.test"})
    ).is_error
    assert (
        await browser.post(
            "/api/v1/connections",
            json={
                "role": "llm",
                "provider": "chatgpt",
                "base_url": "https://other.test",
                "model": MODEL,
            },
        )
    ).is_error


async def test_refresh_limit_and_resume(browser, server, db_session):
    profile = await login(browser, server)
    await browser.post(f"{ROOT}/{profile}/connect", json={"model": MODEL})
    session = auth.read(UUID(profile))
    session.expires = 0
    auth.save(session)
    conn = await connections.get_connection(db_session, role=ConnectionRole.LLM)

    async def ask():
        return await llm.complete(
            conn,
            messages=[llm.ChatMessage("user", "시험")],
            max_tokens=50,
            transport=server.transport,
        )

    assert await asyncio.gather(ask(), ask()) == ["완료", "완료"]
    assert server.refresh_count == 1 and auth.read(UUID(profile)).refresh == "rotated"
    server.limited = True
    for _ in range(2):
        with pytest.raises(ExternalServiceError, match="사용 한도"):
            await ask()
    assert len(server.calls) == 3
    assert not (await browser.get("/api/v1/connections")).json()[0]["check"]["ok"]
    await browser.post(f"{ROOT}/{profile}/resume", json={})
    server.limited = False
    assert await ask() == "완료"


async def test_existing_default_is_preserved_and_no_paid_fallback(browser, server, db_session):
    role = ConnectionRole.LLM
    api = await connections.create_connection(
        db_session,
        role=role,
        provider=LlmProvider.OPENAI,
        base_url="https://api.openai.com/v1",
        model="old",
        api_key="keep-me",
    )
    profile = await login(browser, server)
    url = f"{ROOT}/{profile}/connect"
    cid = (await browser.post(url, json={"model": MODEL})).json()["id"]
    assert (await connections.get_connection(db_session, role=role)).id == api.id
    changed = await browser.post(url, json={"model": MODEL, "make_default": True})
    assert changed.json()["id"] == cid
    with pytest.raises(InvalidInputError):
        await connections.update_connection(
            db_session,
            connection_id=cid,
            provider=LlmProvider.OPENAI,
            model="old",
            base_url="https://other.test",
            api_key="test",
        )
    await browser.post(f"{ROOT}/{profile}/logout", json={})
    with pytest.raises(InvalidInputError):
        await connections.delete_connection(db_session, connection_id=cid)
    assert (await connections.get_connection(db_session, role=role)).id == cid
    await connections.set_default(db_session, role=role, connection_id=api.id)
    await connections.delete_connection(db_session, connection_id=cid)
    assert (await connections.get_connection(db_session, role=role)).api_key == "keep-me"


async def test_401_refresh_once_then_partial_stream_is_not_a_tool_call(browser, server, db_session):
    profile = await login(browser, server)
    await browser.post(f"{ROOT}/{profile}/connect", json={"model": MODEL})
    conn = await connections.get_connection(db_session, role=ConnectionRole.LLM)
    attempts = []

    def handle(request):
        if request.url.path != "/v1/responses":
            return server.handle(request)
        attempts.append(request.headers["authorization"])
        if len(attempts) == 1:
            return httpx.Response(401)
        return httpx.Response(
            200,
            text='data: {"type":"response.output_text.delta","delta":"partial"}\n\ndata: [DONE]\n\n',
        )

    with pytest.raises(ExternalServiceError, match="완료되지"):
        await llm.chat(
            conn,
            messages=[llm.ChatMessage("user", "시작")],
            tools=[llm.ToolSpec("review", "검토", {"type": "object"})],
            max_tokens=100,
            transport=httpx.MockTransport(handle),
        )
    assert attempts == ["Bearer test-access", "Bearer new"] and server.refresh_count == 1


@pytest.mark.parametrize("error", ["invalid_grant", {"code": "refresh_token_reused"}])
async def test_expired_refresh_keeps_registration_but_not_tokens(browser, server, error):
    profile = UUID(await login(browser, server))
    session = auth.read(profile)
    session.expires = 0
    auth.save(session)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(503))
    ) as client:
        with pytest.raises(ExternalServiceError):
            await auth.access_token(client, profile)
    assert auth.read(profile).refresh == "renew"
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(400, json={"error": error}))
    ) as client:
        with pytest.raises(ExternalServiceError):
            await auth.access_token(client, profile)
    cleared = auth.read(profile)
    assert not cleared.access and not cleared.refresh and not cleared.identity
    assert cleared.client_id == REG and cleared.subject == USER
