"""ChatGPT 구독용 OAuth 공개 클라이언트. 인증정보는 DB나 웹 화면에 전달하지 않는다."""

import asyncio
import base64
import hashlib
import os
import secrets
import tempfile
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlencode
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

import httpx
import jwt
from filelock import FileLock, Timeout
from pydantic import BaseModel, Field

from dent.system.config import get_settings
from dent.system.exceptions import ExternalServiceError

ISSUER = "https://auth.openai.com"
RESOURCE = "https://api.openai.com/v1"
REGISTER = "dynamic_agent_client"
GRANT = "chatgpt.tokens.use.direct"
SCOPES = f"openid profile email offline_access resource.invoke {GRANT}"
TOKEN_URL = f"{ISSUER}/api/accounts/oauth/token"
RELOGIN = "ChatGPT에 다시 로그인해 주세요. 설정 → 시스템 모델에서 연결할 수 있습니다."
NO_GRANT = "ChatGPT 구독 사용 권한이 없습니다. 설정에서 사용 권한을 승인해 주세요."
LIMIT = "ChatGPT 사용 한도에 도달해 요청을 중지했습니다. 설정 → 시스템 모델에서 사용량을 확인한 뒤 재개하세요."
AUTH_FAILURE = "ChatGPT 로그인 정보 확인에 실패했습니다. 다시 로그인해 주세요."
NETWORK = "ChatGPT 인증 서버에 연결할 수 없습니다. 잠시 후 다시 시도하세요."
INVALID_REFRESH = frozenset(
    {
        "invalid_grant",
        "invalid_refresh_token",
        "token_expired",
        "refresh_token_expired",
        "refresh_token_invalidated",
        "refresh_token_reused",
    }
)


class Session(BaseModel):
    """파일 전용. 외부에 반환하지 않는다."""

    client_id: str
    subject: str
    email: str
    scopes: list[str]
    expires: float = 0
    access: str = Field(default="", repr=False)
    refresh: str = Field(default="", repr=False)
    identity: str = Field(default="", repr=False)
    paused: bool = False
    welcomed: bool = False

    @property
    def profile(self) -> UUID:
        return uuid5(NAMESPACE_URL, ISSUER + "/" + self.client_id)

    def clear(self) -> None:
        self.access = self.refresh = self.identity = ""
        self.expires = 0
        self.paused = False

    def require(self) -> None:
        if not self.access:
            raise ExternalServiceError(RELOGIN)
        if GRANT not in self.scopes:
            raise ExternalServiceError(NO_GRANT)
        if self.paused:
            raise ExternalServiceError(LIMIT)


def directory() -> Path:
    root = get_settings().storage_path / "chatgpt"
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    return root


def _write(path: Path, value: str) -> None:
    # mkstemp는 소유자 전용 파일을 만든다. 갱신 중 다른 프로세스가 반쪽 파일을 읽지 않게 한다.
    fd, tmp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            out.write(value)
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def _host_id() -> str:
    root = directory()
    with FileLock(root / "host.lock", timeout=2):
        path = root / "host"
        if not path.exists():
            _write(path, uuid4().urn)
        return UUID(path.read_text().strip()).urn


def _path(profile: UUID) -> Path:
    return directory() / f"{profile}.json"


def read(profile: UUID | None) -> Session:
    try:
        if profile is not None:
            data = Session.model_validate_json(_path(profile).read_bytes())
            if data.profile == profile:
                return data
    except (ValueError, OSError):
        pass
    raise ExternalServiceError(RELOGIN)


def save(session: Session) -> None:
    try:
        _write(_path(session.profile), session.model_dump_json())
    except OSError:
        raise ExternalServiceError(
            "ChatGPT 인증 정보를 저장할 수 없습니다. 저장 폴더를 확인하세요."
        ) from None


@asynccontextmanager
async def locked(profile: UUID):
    # API와 여러 워커가 같은 일회용 갱신 토큰을 쓰지 않도록, 매번 잠근 뒤 다시 읽는다.
    lock = FileLock(directory() / f"{profile}.lock")
    start = time.monotonic()
    while True:
        try:
            lock.acquire(blocking=False)
            break
        except Timeout:
            if time.monotonic() - start > 40:
                raise ExternalServiceError(
                    "다른 작업이 ChatGPT 연결을 갱신 중입니다. 잠시 후 다시 시도하세요."
                ) from None
            await asyncio.sleep(0.1)
    try:
        yield
    finally:
        lock.release()


@dataclass(frozen=True, repr=False)
class Login:
    redirect: str
    verifier: str
    nonce: str
    state: str
    expires: float
    previous: UUID | None
    client_id: str


def start(profile: UUID | None) -> tuple[Login, str]:
    prev = read(profile) if profile else None
    attempt = Login(
        redirect=f"http://127.0.0.1:{get_settings().port}/auth/callback",
        verifier=secrets.token_urlsafe(64),
        nonce=secrets.token_urlsafe(32),
        state=secrets.token_urlsafe(32),
        expires=time.monotonic() + 600,
        previous=profile,
        client_id=prev.client_id if prev else REGISTER,
    )
    challenge = (
        base64.urlsafe_b64encode(hashlib.sha256(attempt.verifier.encode()).digest())
        .decode()
        .rstrip("=")
    )
    params = {
        "client_id": attempt.client_id,
        "ext_agent_host_id": _host_id(),
        "response_type": "code",
        "scope": SCOPES,
        "resource": RESOURCE,
        "redirect_uri": attempt.redirect,
        "state": attempt.state,
        "nonce": attempt.nonce,
        "code_challenge_method": "S256",
        "code_challenge": challenge,
    }
    if not prev:
        params["agent_name_hint"] = "DENT"
    elif GRANT not in prev.scopes:
        params["prompt"] = "consent"
    return attempt, f"{ISSUER}/api/accounts/authorize?{urlencode(params)}"


async def _verify(client: httpx.AsyncClient, token: str, client_id: str, nonce: str | None) -> dict:
    try:
        key_id = jwt.get_unverified_header(token)["kid"]
        response = await client.get(f"{ISSUER}/.well-known/jwks.json")
        response.raise_for_status()
        key = jwt.PyJWKSet.from_dict(response.json())[key_id]
        claims = jwt.decode(
            token,
            key.key,
            algorithms=["RS256"],
            audience=client_id,
            issuer=ISSUER,
            options={"require": ["sub", "iat", "exp", "aud", "iss"]},
        )
        if nonce and claims.get("nonce") != nonce:
            raise ValueError()
        if claims.get("azp", client_id) != client_id or not claims["sub"]:
            raise ValueError()
        return claims
    except (jwt.PyJWTError, ValueError, KeyError, TypeError, AttributeError):
        raise ExternalServiceError(AUTH_FAILURE) from None


async def _tokens(
    client: httpx.AsyncClient,
    data: dict[str, str],
    *,
    previous: Session | None = None,
    nonce: str | None = None,
) -> Session:
    response = await client.post(TOKEN_URL, data={**data, "resource": RESOURCE})
    if response.status_code >= 500 or response.status_code == 429:
        raise ExternalServiceError(NETWORK)
    if not response.is_success:
        if previous and data["grant_type"] == "refresh_token":
            body = response.json()
            error = body.get("error") if isinstance(body, dict) else None
            code = error.get("code") if isinstance(error, dict) else error
            if isinstance(code, str) and code in INVALID_REFRESH:
                previous.clear()
                save(previous)
        raise ExternalServiceError(RELOGIN)
    body = response.json()
    refresh = data["grant_type"] == "refresh_token"
    if not isinstance(body, dict) or str(body.get("token_type", "")).lower() != "bearer":
        raise ExternalServiceError(AUTH_FAILURE)
    if body.get("id_token"):
        claims = await _verify(client, body["id_token"], data["client_id"], nonce)
        if previous and claims["sub"] != previous.subject:
            raise ExternalServiceError("기존 연결과 다른 계정입니다. 새 계정으로 추가해 주세요.")
        subject = claims["sub"]
        email = claims.get("email") or (previous.email if previous else "ChatGPT")
    elif refresh and previous:
        subject, email = previous.subject, previous.email
    else:
        raise ExternalServiceError(AUTH_FAILURE)
    grant = body.get("scope")
    old = previous if refresh else None
    result = Session(
        client_id=data["client_id"],
        subject=subject,
        email=email,
        scopes=grant.split() if isinstance(grant, str) else (old.scopes if old else []),
        access=body.get("access_token", ""),
        refresh=body.get("refresh_token") or (old.refresh if old else ""),
        identity=body.get("id_token") or (old.identity if old else ""),
        expires=time.time() + int(body.get("expires_in", 0)),
        welcomed=previous.welcomed if previous else False,
        paused=previous.paused if previous else False,
    )
    if not result.access or result.expires <= time.time():
        raise ExternalServiceError(RELOGIN)
    return result


async def finish(
    client: httpx.AsyncClient, attempt: Login, code: str, issued: str | None
) -> Session:
    client_id = issued or attempt.client_id
    if (
        not code
        or not client_id
        or client_id == REGISTER
        or (attempt.previous and client_id != attempt.client_id)
    ):
        raise ExternalServiceError(AUTH_FAILURE)
    profile = uuid5(NAMESPACE_URL, ISSUER + "/" + client_id)
    async with locked(profile):
        prev = read(profile) if attempt.previous or _path(profile).exists() else None
        try:
            session = await _tokens(
                client,
                {
                    "client_id": client_id,
                    "code": code,
                    "grant_type": "authorization_code",
                    "redirect_uri": attempt.redirect,
                    "code_verifier": attempt.verifier,
                },
                previous=prev,
                nonce=attempt.nonce,
            )
        except httpx.HTTPError:
            raise ExternalServiceError(NETWORK) from None
        except (KeyError, TypeError, ValueError):
            raise ExternalServiceError(AUTH_FAILURE) from None
        save(session)
        return session


async def access_token(
    client: httpx.AsyncClient, profile: UUID, *, rejected: str | None = None
) -> str:
    session = read(profile)
    session.require()
    if session.access != rejected and session.expires > time.time() + 60:
        return session.access
    async with locked(profile):
        session = read(profile)
        session.require()
        if session.access == rejected or session.expires <= time.time() + 60:
            if not session.refresh:
                raise ExternalServiceError(RELOGIN)
            try:
                session = await _tokens(
                    client,
                    {
                        "client_id": session.client_id,
                        "grant_type": "refresh_token",
                        "refresh_token": session.refresh,
                    },
                    previous=session,
                )
            except httpx.HTTPError:
                raise ExternalServiceError(NETWORK) from None
            except (KeyError, TypeError, ValueError):
                raise ExternalServiceError(AUTH_FAILURE) from None
            save(session)
            session.require()
        return session.access


async def sign_out(client: httpx.AsyncClient, profile: UUID) -> bool:
    async with locked(profile):
        session = read(profile)
        revoked = False
        if session.refresh:
            for delay in (0, 0.5):
                try:
                    await asyncio.sleep(delay)
                    result = await client.post(
                        f"{ISSUER}/api/accounts/oauth/revoke",
                        data={
                            "client_id": session.client_id,
                            "token_type_hint": "refresh_token",
                            "token": session.refresh,
                        },
                    )
                    revoked = result.status_code == 200
                    if result.status_code < 500:
                        break
                except httpx.HTTPError:
                    pass
        session.clear()
        save(session)
        return revoked
