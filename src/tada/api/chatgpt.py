"""로컬 ChatGPT 로그인, 계정별 모델 선택과 연결 종료. 인증정보는 브라우저에 내보내지 않는다."""

import secrets
import time
from uuid import UUID

import httpx
from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import RedirectResponse
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert

from tada.api.connections import Db, Transport
from tada.system import chatgpt_auth as auth
from tada.system import chatgpt_plan, status
from tada.system.config import get_settings
from tada.system.exceptions import ExternalServiceError, InvalidInputError
from tada.system.models import Connection, ConnectionRole, LlmProvider

COOKIE = "dent_chatgpt_login"
_pending: dict[str, auth.Login] = {}


def _local(request: Request) -> None:
    # 로그인과 계정 변경은 서버를 실행한 PC에서 사용한다. Vite 프록시도 같은 호스트를 사용한다.
    hosts = {f"127.0.0.1:{get_settings().port}", "127.0.0.1:5173"}
    host = request.headers.get("host")
    origin = request.headers.get("origin")
    if (
        host not in hosts
        or (origin and origin != f"http://{host}")
        or (
            request.method != "GET"
            and request.headers.get("content-type", "").split(";")[0] != "application/json"
        )
    ):
        raise InvalidInputError("ChatGPT 연결은 서버 PC의 127.0.0.1 주소에서 사용해 주세요.")


router = APIRouter(prefix="/chatgpt", tags=["ChatGPT 구독"], dependencies=[Depends(_local)])
callback_router = APIRouter()


class SignIn(BaseModel):
    profile: UUID | None = None


class Selection(BaseModel):
    model: str
    make_default: bool = False


@router.post("/login")
async def login(data: SignIn, response: Response) -> dict[str, str]:
    for key in list(_pending):
        if _pending[key].expires <= time.monotonic():
            del _pending[key]
    if len(_pending) >= 64:
        raise InvalidInputError("진행 중인 로그인 요청이 많습니다. 잠시 후 다시 시도하세요.")
    attempt, url = auth.start(data.profile)
    key = secrets.token_urlsafe(32)
    _pending[key] = attempt
    response.set_cookie(
        COOKIE, key, max_age=600, path="/auth/callback", httponly=True, samesite="lax"
    )
    response.headers["Cache-Control"] = "no-store"
    return {"url": url}


def _redirect(outcome: str, profile: UUID | None = None) -> RedirectResponse:
    url = f"/#/settings/models?chatgpt={outcome}"
    if profile:
        url += f"&profile={profile}"
    return RedirectResponse(
        url,
        status_code=303,
        headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"},
    )


@callback_router.get("/auth/callback", include_in_schema=False)
async def callback(request: Request, transport: Transport) -> RedirectResponse:
    key = request.cookies.get(COOKIE, "")
    attempt = _pending.get(key)
    query = request.query_params
    if (
        not attempt
        or attempt.expires <= time.monotonic()
        or str(request.url).split("?", 1)[0] != attempt.redirect
        or not secrets.compare_digest(query.get("state", "").encode(), attempt.state.encode())
    ):
        return _redirect("invalid")
    del _pending[key]
    if "error" in query:
        result = _redirect("denied" if query["error"] == "access_denied" else "failed")
    else:
        try:
            async with httpx.AsyncClient(transport=transport, timeout=20) as client:
                session = await auth.finish(
                    client, attempt, query.get("code", ""), query.get("client_id")
                )
            result = _redirect("connected", session.profile)
            status.forget_connection_status(ConnectionRole.LLM)
        except ExternalServiceError:
            result = _redirect("failed")
    result.delete_cookie(COOKIE, path="/auth/callback")
    return result


@router.get("/profiles")
async def profiles(db: Db, response: Response) -> list[dict]:
    response.headers["Cache-Control"] = "no-store"
    rows = await db.scalars(select(Connection).where(Connection.provider == LlmProvider.CHATGPT))
    saved = {r.chatgpt_profile: r for r in rows}
    ids = set(saved)
    for path in auth.directory().glob("*.json"):
        try:
            ids.add(UUID(path.stem))
        except ValueError:
            continue
    items = []
    for profile in sorted(ids):
        row = saved.get(profile)
        try:
            session = auth.read(profile)
        except ExternalServiceError:
            if not row:
                continue
            session = None
        items.append(
            {
                "id": profile,
                "email": session.email if session else "인증 파일 없음",
                "active": bool(session and session.access),
                "granted": bool(session and auth.GRANT in session.scopes),
                "paused": bool(session and session.paused),
                "welcome": bool(
                    session
                    and session.access
                    and auth.GRANT in session.scopes
                    and not session.welcomed
                ),
                "connection_id": row.id if row else None,
                "model": row.model if row else None,
                "can_login": session is not None,
            }
        )
    return items


@router.post("/{profile}/welcome")
async def welcome(profile: UUID) -> None:
    async with auth.locked(profile):
        session = auth.read(profile)
        session.welcomed = True
        auth.save(session)


@router.get("/{profile}/models")
async def models(profile: UUID, transport: Transport) -> dict[str, str]:
    async with httpx.AsyncClient(transport=transport, timeout=20) as client:
        return await chatgpt_plan.catalog(client, profile)


@router.post("/{profile}/connect")
async def connect(profile: UUID, selection: Selection, db: Db, transport: Transport) -> dict:
    choices = await models(profile, transport)
    if selection.model not in choices:
        raise InvalidInputError("현재 ChatGPT 계정에서 사용할 수 있는 모델을 선택하세요.")
    async with auth.locked(profile):
        auth.read(profile).require()
        name = f"ChatGPT · {choices[selection.model]}"
        query = insert(Connection).values(
            role=ConnectionRole.LLM,
            provider=LlmProvider.CHATGPT,
            chatgpt_profile=profile,
            base_url=auth.RESOURCE,
            api_key=None,
            name=name,
            model=selection.model,
        )
        query = query.on_conflict_do_update(
            index_elements=[Connection.chatgpt_profile],
            set_={"name": name, "model": selection.model, "updated_at": func.now()},
        ).returning(Connection.id)
        connection_id = await db.scalar(query)
        if selection.make_default:
            from tada.system import connections

            await connections.set_default(db, role=ConnectionRole.LLM, connection_id=connection_id)
        else:
            await db.commit()
    status.forget_connection_status(ConnectionRole.LLM)
    return {"id": connection_id}


@router.post("/{profile}/resume")
async def resume(profile: UUID) -> None:
    async with auth.locked(profile):
        session = auth.read(profile)
        session.paused = False
        auth.save(session)
    status.forget_connection_status(ConnectionRole.LLM)


@router.post("/{profile}/logout")
async def logout(profile: UUID, transport: Transport) -> dict[str, bool]:
    async with httpx.AsyncClient(transport=transport, timeout=10) as client:
        revoked = await auth.sign_out(client, profile)
    for key, attempt in list(_pending.items()):
        if attempt.previous == profile:
            del _pending[key]
    status.forget_connection_status(ConnectionRole.LLM)
    return {"revoked": revoked}
