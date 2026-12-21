"""시스템 모델 API (/api/v1/connections). 설정 › 시스템 모델이 쓴다.

역할은 셋이다: embedding(임베딩 서버) · decision_model(판정 모델 서버) · llm(LLM, 공급자 · API 키 포함).
역할마다 여러 개를 등록하고 하나를 기본으로 둔다. 로드해 둔 내장 모델은 번호 없이(id null) 목록에 들고,
받기 · 로드 · 언로드는 /api/v1/models/builtin이 한다.
등록 · 고치면 바로 확인해 결과를 돌려주고, 상태(/readyz)도 다시 실행하지 않고 바로 새 연결로 바뀐다.
API 키는 응답에 싣지 않는다(api_key_hint로 앞뒤 몇 글자만).
"""

from dataclasses import asdict
from typing import Annotated

import httpx
from fastapi import APIRouter, Depends, status
from sqlalchemy.ext.asyncio import AsyncSession

from tada.system import connections as connections_service
from tada.system import embedded_models, llm
from tada.system import status as status_service
from tada.system.connections import ConnectionCheck
from tada.system.db import get_db
from tada.system.models import Connection, ConnectionRole
from tada.system.schemas import (
    ConnectionCheckCreate,
    ConnectionCheckRead,
    ConnectionCreate,
    ConnectionRead,
    ConnectionUpdate,
    DefaultUpdate,
)

router = APIRouter(prefix="/connections", tags=["시스템 모델"])


def get_http_transport() -> httpx.AsyncBaseTransport | None:
    """외부 서버에 붙을 때 쓸 전송 계층. 평소에는 None(실제 네트워크)이고 테스트가 가짜로 바꾼다."""
    return None


Db = Annotated[AsyncSession, Depends(get_db)]
Transport = Annotated[httpx.AsyncBaseTransport | None, Depends(get_http_transport)]


@router.get("")
async def list_connections(db: Db, transport: Transport) -> list[ConnectionRead]:
    """등록한 모델 모두(로드해 둔 내장 모델 포함)와 마지막 확인 결과 · 기본인지. 역할 차례."""
    statuses = await status_service.list_connection_statuses(db, transport=transport)
    return [_connection_read(item.connection, item.check, item.is_default) for item in statuses]


@router.post("", status_code=status.HTTP_201_CREATED)
async def create_connection(data: ConnectionCreate, db: Db, transport: Transport) -> ConnectionRead:
    """모델을 등록하고 바로 확인한다(확인이 실패해도 등록은 된다). 값이 틀리면 422."""
    connection = await connections_service.create_connection(
        db,
        role=data.role,
        name=data.name,
        base_url=data.base_url,
        model=data.model,
        provider=data.provider,
        api_key=data.api_key,
    )
    return await _checked_read(db, connection, transport=transport)


@router.post("/check")
async def check_connection(
    data: ConnectionCheckCreate, db: Db, transport: Transport
) -> ConnectionCheckRead:
    """저장하지 않고 연결만 확인한다. 키를 비웠으면 고치는 중인 줄의 키를 쓴다. 값이 틀리면 422, 줄이 없으면 404."""
    connection = await connections_service.connection_to_check(
        db,
        role=data.role,
        base_url=data.base_url,
        model=data.model,
        provider=data.provider,
        api_key=data.api_key,
        connection_id=data.connection_id,
    )
    result = await status_service.check_connection(db, connection, transport=transport)
    return ConnectionCheckRead.model_validate(asdict(result))


@router.put("/defaults/{role}", status_code=status.HTTP_204_NO_CONTENT)
async def set_default(role: ConnectionRole, data: DefaultUpdate, db: Db) -> None:
    """역할의 기본을 고른다(null은 로드해 둔 내장 모델). 줄이 없으면 404, 다른 역할 · 내장 모델 없음은 422."""
    await connections_service.set_default(db, role=role, connection_id=data.connection_id)


@router.put("/{connection_id}")
async def update_connection(
    connection_id: int, data: ConnectionUpdate, db: Db, transport: Transport
) -> ConnectionRead:
    """등록한 모델을 고치고 바로 확인한다. 없으면 404, 값이 틀리면 422."""
    connection = await connections_service.update_connection(
        db,
        connection_id=connection_id,
        name=data.name,
        base_url=data.base_url,
        model=data.model,
        provider=data.provider,
        api_key=data.api_key,
    )
    status_service.forget_connection_status(ConnectionRole(connection.role))
    return await _checked_read(db, connection, transport=transport)


@router.delete("/{connection_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_connection(connection_id: int, db: Db) -> None:
    """등록한 모델을 지운다. 없으면 404. 기본이었으면 다음 규칙(내장 모델 · 가장 먼저 등록한 줄)이 기본이 된다."""
    await connections_service.delete_connection(db, connection_id=connection_id)
    status_service.forget_connection_status()


async def _checked_read(
    db: AsyncSession, connection: Connection, *, transport: httpx.AsyncBaseTransport | None
) -> ConnectionRead:
    result = await status_service.connection_status(
        db, connection, recheck=True, transport=transport
    )
    defaults = await connections_service.default_keys(db)
    is_default = defaults[ConnectionRole(connection.role)] == connection.id
    return _connection_read(connection, result, is_default)


def _connection_read(
    connection: Connection, check: ConnectionCheck, is_default: bool
) -> ConnectionRead:
    """연결과 확인 결과를 응답 모양으로."""
    embedded = (
        embedded_models.chosen_model(ConnectionRole(connection.role))
        if connection.id is None
        else None
    )
    return ConnectionRead(
        id=connection.id,
        role=ConnectionRole(connection.role),
        name=connection.name,
        embedded=None if embedded is None else embedded.label,
        is_default=is_default,
        base_url=connection.base_url,
        model=connection.model,
        provider=connection.provider,
        api_key_hint=llm.api_key_hint(connection.api_key),
        updated_at=connection.updated_at,
        check=ConnectionCheckRead.model_validate(asdict(check)),
    )
