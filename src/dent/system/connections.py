"""시스템 모델(임베딩 · 판정 모델 · LLM)의 연결. 설정 › 시스템 모델이 등록하고, 모든 곳이 여기서 읽는다.

연결 값은 system_connections 한 곳에만 둔다(.env에 두지 않는다). 역할마다 여러 개를 등록하고, 쓰는 곳이 따로 고르지 않으면
역할의 기본을 쓴다. 기본은 system_settings의 default_models(역할 → 등록 번호 · 'embedded')이고, 고른 적이 없거나
고른 것이 없어졌으면 로드해 둔 내장 모델, 그것도 없으면 가장 먼저 등록한 줄이다.
저장하면 다시 실행하지 않아도 다음 확인부터 새 값을 쓴다: API 서버는 /readyz를 만들 때, 작업 실행기는 몇 초마다 읽는다.
연결을 확인한 결과(ConnectionCheck)의 모양과, 확인이 실패한 까닭을 낱말로 바꾸는 일도 여기에 둔다.
확인 자체는 서버 종류마다 embedding.py · decision_model.py · llm.py가 하고, 기억(1분)은 status.py가 한다.

LLM은 공급자(provider)와 API 키(api_key)도 적는다. 키를 비워 두고 저장 · 확인하면 그 줄에 저장된 키를 그대로 쓴다
(모델만 바꿀 때 키를 다시 넣지 않게). 다만 공급자나 주소가 바뀌면 저장된 키를 쓰지 않는다(다른 서버로 키가 가지 않게).

로드해 둔 내장 모델은 테이블에 적지 않고, 읽는 곳(get_connection · list_connections)이 그 서버로 가는 연결(번호 없음)을
더해 준다. 받기 · 로드 · 언로드는 system/embedded_serving.py가 한다.
"""

from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

import httpx
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from dent.system import embedded_models
from dent.system.config import get_settings
from dent.system.exceptions import InvalidInputError, NotFoundError
from dent.system.models import Connection, ConnectionRole, LlmProvider, Setting

# 서버 주소로 받는 방식
WEB_SCHEMES = ("http", "https")

INVALID_URL_MESSAGE = "주소는 http:// 또는 https://로 시작해야 합니다. 예: http://127.0.0.1:8010"
EMBEDDING_MODEL_REQUIRED_MESSAGE = "임베딩은 모델 이름이 필요합니다. 예: bge-m3"
LLM_PROVIDER_REQUIRED_MESSAGE = "LLM 공급자를 골라 주세요."
LLM_MODEL_REQUIRED_MESSAGE = "LLM은 모델 이름이 필요합니다. [연결 확인]으로 목록을 받아 고르세요."
CONNECTION_NOT_FOUND_MESSAGE = "등록한 모델이 없습니다."
ROLE_MISMATCH_MESSAGE = "그 모델은 이 역할의 모델이 아닙니다."
EMBEDDED_NOT_RUNNING_MESSAGE = "로드된 내장 모델이 없습니다. 먼저 내장 모델을 로드하세요."

# 역할의 기본을 적는 시스템 설정 열쇠와, 내장 모델을 기본으로 고른 표시
DEFAULTS_KEY = "default_models"
EMBEDDED_DEFAULT = "embedded"

# 확인 결과의 값 하나. 차원·걸린 시간(수), 장치(글자), 불러 둔 모델 목록 …
FactValue = str | int | float | list[str] | None

# 이름을 비웠을 때 쓰는 역할 이름(모델 이름도 비었을 때)
ROLE_NAMES = {
    ConnectionRole.EMBEDDING: "임베딩",
    ConnectionRole.DECISION_MODEL: "판정 모델",
    ConnectionRole.LLM: "LLM",
}

# 연결을 보이는 차례: 역할을 적은 차례 그대로(이름 순서로 두면 판정 모델이 임베딩 앞에 온다)
ROLE_ORDER = list(ConnectionRole)


@dataclass(frozen=True)
class ConnectionCheck:
    """외부 서버 하나를 확인한 결과."""

    # 쓸 수 있는지
    ok: bool

    # 짧은 낱말 줄. 되면 사실(예: '1024차원 · 42ms'), 안 되면 까닭(예: '연결 거부').
    # 화면은 앞에 '연결됨' · '실패'를 붙여 그대로 보인다.
    detail: str

    # 확인하며 알아낸 값. 임베딩: dim · latency_ms, 판정 모델: device · loaded · latency_ms · model
    facts: dict[str, FactValue] = field(default_factory=dict)


def new_connection(
    *,
    role: ConnectionRole,
    base_url: str,
    model: str | None,
    provider: LlmProvider | None = None,
    api_key: str | None = None,
    name: str | None = None,
) -> Connection:
    """저장하지 않은 연결 하나를 만든다(값을 검사하고 다듬는다).

    주소가 틀리거나, 임베딩에 모델이 없거나, LLM에 공급자가 없으면 InvalidInputError.
    LLM이 아니면 공급자는 버린다. 이름을 비우면 모델 이름(없으면 역할 이름)으로 채운다.
    """
    cleaned_model = (model or "").strip() or None
    is_embedding = role is ConnectionRole.EMBEDDING
    if is_embedding and cleaned_model is None:
        raise InvalidInputError(EMBEDDING_MODEL_REQUIRED_MESSAGE)
    is_chat = role is ConnectionRole.LLM
    if is_chat and provider is None:
        raise InvalidInputError(LLM_PROVIDER_REQUIRED_MESSAGE)
    if provider is LlmProvider.CHATGPT:
        raise InvalidInputError("ChatGPT 구독은 시스템 모델에서 로그인한 뒤 연결해 주세요.")
    cleaned_name = (name or "").strip() or cleaned_model or ROLE_NAMES[role]
    return Connection(
        role=role.value,
        name=cleaned_name,
        base_url=normalize_base_url(base_url),
        model=cleaned_model,
        provider=provider.value if is_chat and provider is not None else None,
        api_key=(api_key or "").strip() or None,
    )


def normalize_base_url(value: str) -> str:
    """주소를 검사하고 끝의 /를 뗀다. http·https가 아니거나 서버 이름이 없으면 InvalidInputError."""
    cleaned = value.strip().rstrip("/")
    parsed = urlsplit(cleaned)
    is_web_address = parsed.scheme in WEB_SCHEMES and bool(parsed.hostname)
    if not is_web_address:
        raise InvalidInputError(INVALID_URL_MESSAGE)
    return cleaned


# ---------- 읽기 ----------


async def get_connection(
    db: AsyncSession, *, role: ConnectionRole, connection_id: int | None = None
) -> Connection | None:
    """쓸 연결 하나. 번호를 주면 그 줄(없어졌거나 다른 역할이면 기본), 아니면 역할의 기본. 없으면 None(미연결)."""
    if connection_id is not None:
        picked = await _saved(db, connection_id)
        if picked is not None and picked.role == role.value:
            return picked
    return await _default_connection(db, role=role)


async def list_connections(db: AsyncSession) -> list[Connection]:
    """등록한 연결 모두와 로드해 둔 내장 모델(번호 없음). 역할 차례, 역할 안에서는 내장 모델 · 등록한 차례."""
    settings = get_settings()
    found: list[Connection] = []
    for role in ROLE_ORDER:
        embedded = embedded_models.embedded_connection(settings, role)
        if embedded is not None:
            found.append(embedded)
        found.extend(await saved_connections(db, role=role))
    return found


async def saved_connections(db: AsyncSession, *, role: ConnectionRole) -> list[Connection]:
    """역할의 등록한 연결(내장 모델 빼고), 등록한 차례."""
    rows = await db.scalars(
        select(Connection)
        .where(Connection.role == role.value)
        .order_by(Connection.id)
        # 다른 곳(화면 · 작업 실행기)에서 바꿨을 수 있으므로 세션이 기억한 값 대신 DB 값을 읽는다.
        .execution_options(populate_existing=True)
    )
    return list(rows)


async def get_saved_connection(db: AsyncSession, *, connection_id: int) -> Connection:
    """등록한 연결 하나. 없으면 NotFoundError."""
    connection = await _saved(db, connection_id)
    if connection is None:
        raise NotFoundError(CONNECTION_NOT_FOUND_MESSAGE)
    return connection


async def default_keys(db: AsyncSession) -> dict[ConnectionRole, int | str | None]:
    """역할마다 지금 쓰는 기본: 등록 번호 · 'embedded'(내장 모델) · None(미연결)."""
    found: dict[ConnectionRole, int | str | None] = {}
    for role in ROLE_ORDER:
        connection = await _default_connection(db, role=role)
        if connection is None:
            found[role] = None
        else:
            found[role] = connection.id if connection.id is not None else EMBEDDED_DEFAULT
    return found


async def find_saved_connection(db: AsyncSession, *, connection_id: int) -> Connection | None:
    """등록한 연결 하나. 없으면 None."""
    return await _saved(db, connection_id)


async def _saved(db: AsyncSession, connection_id: int) -> Connection | None:
    return await db.get(Connection, connection_id, populate_existing=True)


async def _default_connection(db: AsyncSession, *, role: ConnectionRole) -> Connection | None:
    """역할의 기본: 고른 것(등록 번호 · 내장) → 내장 모델 → 가장 먼저 등록한 줄."""
    embedded = embedded_models.embedded_connection(get_settings(), role)
    chosen = (await _stored_defaults(db)).get(role.value)
    if chosen == EMBEDDED_DEFAULT and embedded is not None:
        return embedded
    if isinstance(chosen, int):
        picked = await _saved(db, chosen)
        if picked is not None and picked.role == role.value:
            return picked
    if embedded is not None:
        return embedded
    saved = await saved_connections(db, role=role)
    return saved[0] if saved else None


async def _stored_defaults(db: AsyncSession) -> dict[str, Any]:
    value = await db.scalar(select(Setting.value).where(Setting.key == DEFAULTS_KEY))
    return value if isinstance(value, dict) else {}


# ---------- 쓰기 ----------


async def connection_to_check(
    db: AsyncSession,
    *,
    role: ConnectionRole,
    base_url: str,
    model: str | None,
    provider: LlmProvider | None = None,
    api_key: str | None = None,
    connection_id: int | None = None,
) -> Connection:
    """화면의 입력으로 확인할 연결(저장하지 않는다). 키를 비웠으면 그 줄(connection_id)에 저장된 키를 쓴다
    (같은 공급자 · 주소일 때만). 줄이 없으면 NotFoundError, 다른 역할이면 InvalidInputError."""
    connection = new_connection(
        role=role, base_url=base_url, model=model, provider=provider, api_key=api_key
    )
    if connection_id is not None:
        saved = await get_saved_connection(db, connection_id=connection_id)
        _require_role(saved, role)
        connection.api_key = _key_to_use(connection, saved)
    return connection


async def create_connection(
    db: AsyncSession,
    *,
    role: ConnectionRole,
    base_url: str,
    model: str | None,
    provider: LlmProvider | None = None,
    api_key: str | None = None,
    name: str | None = None,
) -> Connection:
    """연결을 하나 등록한다. 값이 틀리면 InvalidInputError(LLM은 모델 이름도 있어야 한다)."""
    connection = new_connection(
        role=role, base_url=base_url, model=model, provider=provider, api_key=api_key, name=name
    )
    _require_chat_model(connection)
    db.add(connection)
    await db.commit()
    return await get_saved_connection(db, connection_id=connection.id)


async def update_connection(
    db: AsyncSession,
    *,
    connection_id: int,
    base_url: str,
    model: str | None,
    provider: LlmProvider | None = None,
    api_key: str | None = None,
    name: str | None = None,
) -> Connection:
    """등록한 연결을 고친다. 없으면 NotFoundError, 값이 틀리면 InvalidInputError.
    키를 비웠으면 저장된 키를 그대로 둔다(같은 공급자 · 주소일 때만)."""
    saved = await get_saved_connection(db, connection_id=connection_id)
    if saved.provider == LlmProvider.CHATGPT:
        raise InvalidInputError("ChatGPT 모델은 구독 설정에서 바꿔 주세요.")
    checked = new_connection(
        role=ConnectionRole(saved.role),
        base_url=base_url,
        model=model,
        provider=provider,
        api_key=api_key,
        name=name,
    )
    _require_chat_model(checked)
    saved.api_key = _key_to_use(checked, saved)
    saved.name = checked.name
    saved.base_url = checked.base_url
    saved.model = checked.model
    saved.provider = checked.provider
    await db.commit()
    return await get_saved_connection(db, connection_id=connection_id)


async def delete_connection(db: AsyncSession, *, connection_id: int) -> None:
    """등록한 연결을 지운다. 없으면 NotFoundError. 기본으로 골라 둔 줄이면 기본 고르기도 지운다(다음 규칙으로 정해짐)."""
    saved = await get_saved_connection(db, connection_id=connection_id)
    defaults = await _stored_defaults(db)
    if saved.provider == LlmProvider.CHATGPT:
        rows = await saved_connections(db, role=ConnectionRole.LLM)
        if len(rows) > 1 and (await default_keys(db))[ConnectionRole.LLM] == saved.id:
            raise InvalidInputError(
                "기본 연결을 먼저 직접 선택하세요. 다른 LLM으로 자동 전환하지 않습니다."
            )
    if defaults.get(saved.role) == saved.id:
        defaults.pop(saved.role)
        await _store_defaults(db, defaults)
    await db.delete(saved)
    await db.commit()


async def set_default(db: AsyncSession, *, role: ConnectionRole, connection_id: int | None) -> None:
    """역할의 기본을 고른다. connection_id가 None이면 로드해 둔 내장 모델.
    내장 모델이 없으면 InvalidInputError, 줄이 없으면 NotFoundError, 다른 역할이면 InvalidInputError."""
    if connection_id is None:
        if embedded_models.chosen_model(role) is None:
            raise InvalidInputError(EMBEDDED_NOT_RUNNING_MESSAGE)
        value: int | str = EMBEDDED_DEFAULT
    else:
        saved = await get_saved_connection(db, connection_id=connection_id)
        _require_role(saved, role)
        value = saved.id
    defaults = await _stored_defaults(db)
    defaults[role.value] = value
    await _store_defaults(db, defaults)
    await db.commit()


async def save_connection(
    db: AsyncSession,
    *,
    role: ConnectionRole,
    base_url: str,
    model: str | None,
    provider: LlmProvider | None = None,
    api_key: str | None = None,
    name: str | None = None,
) -> Connection:
    """역할의 기본 연결을 저장한다: 기본이 등록한 줄이면 그 줄을 고치고, 아니면 새로 등록해 기본으로 둔다.

    한 역할에 모델 하나만 두고 쓰는 곳(시험 · 처음 설정)을 위한 지름길이다. 값이 틀리면 InvalidInputError.
    """
    current = await _default_connection(db, role=role)
    if current is not None and current.id is not None:
        return await update_connection(
            db,
            connection_id=current.id,
            base_url=base_url,
            model=model,
            provider=provider,
            api_key=api_key,
            name=name,
        )
    created = await create_connection(
        db, role=role, base_url=base_url, model=model, provider=provider, api_key=api_key, name=name
    )
    await set_default(db, role=role, connection_id=created.id)
    return await get_saved_connection(db, connection_id=created.id)


async def _store_defaults(db: AsyncSession, defaults: dict[str, Any]) -> None:
    # 두 창에서 동시에 골라도 부딪치지 않게 '넣거나 바꾸기'를 한 문장으로 보낸다. 커밋은 부른 쪽이 한다.
    await db.execute(
        insert(Setting)
        .values(key=DEFAULTS_KEY, value=defaults)
        .on_conflict_do_update(index_elements=[Setting.key], set_={"value": defaults})
    )


def _require_role(connection: Connection, role: ConnectionRole) -> None:
    if connection.role != role.value:
        raise InvalidInputError(ROLE_MISMATCH_MESSAGE)


def _require_chat_model(connection: Connection) -> None:
    is_chat_without_model = connection.role == ConnectionRole.LLM.value and connection.model is None
    if is_chat_without_model:
        raise InvalidInputError(LLM_MODEL_REQUIRED_MESSAGE)


def _key_to_use(connection: Connection, saved: Connection) -> str | None:
    """새로 준 키가 있으면 그것, 없으면 그 줄에 저장된 키. 공급자나 주소가 바뀌었으면 None."""
    if connection.api_key:
        return connection.api_key
    is_same_server = saved.provider == connection.provider and saved.base_url == connection.base_url
    return saved.api_key if is_same_server else None


def describe_failure(error: Exception) -> str:
    """외부 서버 요청이 실패한 까닭을 짧은 낱말로. 예: '연결 거부', '시간 초과', 'HTTP 401'."""
    if isinstance(error, httpx.ConnectError):
        return "연결 거부"
    if isinstance(error, httpx.TimeoutException):
        return "시간 초과"
    if isinstance(error, httpx.HTTPStatusError):
        return f"HTTP {error.response.status_code}"
    if isinstance(error, httpx.HTTPError):
        return "연결 실패"
    # JSON이 아니거나 필요한 칸이 없다(KeyError · TypeError · ValueError …)
    return "응답 모양 다름"
