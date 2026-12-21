"""스튜디오 업무 규칙: 워크플로우 목록 · 하나 읽기 · 새로 만들기 · 고치기 요청 · 물음에 답하기.

요청 한 번마다 버전을 하나 만들고 작업 ("studio", "build")를 넣는다(LLM이 짜는 일은 builder가 작업 실행기에서 한다).
LLM 연결이 없으면 만들 수 없다(422). 짜는 중인 버전이 있으면 새 요청을 받지 않는다(409).
"""

from dataclasses import dataclass

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from tada.studio.models import Flow, FlowRequestKind, FlowVersion, FlowVersionStatus
from tada.system import connections, jobs
from tada.system.exceptions import ConflictError, InvalidInputError, NotFoundError
from tada.system.models import ConnectionRole

# 작업의 모듈 이름 · 종류(스튜디오는 모듈이 아니지만 작업 대기열은 같은 열쇠로 처리 함수를 찾는다)
STUDIO_MODULE = "studio"
BUILD_JOB_KIND = "build"

# 처음 이름(LLM이 짓기 전)
NEW_FLOW_NAME = "새 워크플로우"

# 목록 상한
MAX_FLOWS = 500

NOT_FOUND_MESSAGE = "워크플로우를 찾을 수 없습니다."
NO_LLM_MESSAGE = "LLM 연결이 없습니다. TADA의 설정 › 시스템 모델에서 LLM을 등록하세요."
BUSY_MESSAGE = "LLM이 짜는 중입니다. 끝난 뒤에 다시 요청하세요."
NOT_ASKING_MESSAGE = "묻고 있는 것이 없습니다. 고치기 요청을 쓰세요."
NOTHING_TO_CHANGE_MESSAGE = "아직 짠 워크플로우가 없습니다. 새로 요청하세요."


@dataclass(frozen=True)
class FlowLine:
    """목록의 한 줄."""

    # 워크플로우 · 가장 새 버전 · 버전 수
    flow: Flow
    latest: FlowVersion
    versions: int


async def list_flows(db: AsyncSession) -> list[FlowLine]:
    """워크플로우들(바뀐 것부터)과 가장 새 버전."""
    counts = (
        select(
            FlowVersion.flow_id,
            func.max(FlowVersion.number).label("last"),
            func.count().label("total"),
        )
        .group_by(FlowVersion.flow_id)
        .subquery()
    )
    rows = await db.execute(
        select(Flow, FlowVersion, counts.c.total)
        .join(counts, counts.c.flow_id == Flow.id)
        .join(FlowVersion, (FlowVersion.flow_id == Flow.id) & (FlowVersion.number == counts.c.last))
        .order_by(Flow.updated_at.desc(), Flow.id.desc())
        .limit(MAX_FLOWS)
    )
    return [FlowLine(flow=flow, latest=latest, versions=int(total)) for flow, latest, total in rows]


async def get_flow(db: AsyncSession, *, flow_id: int) -> tuple[Flow, list[FlowVersion]]:
    """워크플로우와 버전들(새것부터). 없으면 NotFoundError."""
    # 방금 넣거나 바꾼 줄은 DB가 채운 시각을 아직 모르므로 늘 새로 읽는다(비동기 세션은 미뤄 읽지 못한다)
    flow = await db.get(Flow, flow_id, populate_existing=True)
    if flow is None:
        raise NotFoundError(NOT_FOUND_MESSAGE)
    versions = list(
        await db.scalars(
            select(FlowVersion)
            .where(FlowVersion.flow_id == flow_id)
            .order_by(FlowVersion.number.desc())
            .execution_options(populate_existing=True)
        )
    )
    return flow, versions


async def create_flow(db: AsyncSession, *, request: str) -> Flow:
    """새 워크플로우와 첫 버전을 만들고 짜기를 맡긴다. LLM 연결이 없으면 InvalidInputError. 커밋한다."""
    await _require_llm(db)
    flow = Flow(name=NEW_FLOW_NAME)
    db.add(flow)
    await db.flush()
    await _add_version(db, flow=flow, number=1, kind=FlowRequestKind.CREATE, request=request)
    await db.commit()
    return flow


async def request_change(db: AsyncSession, *, flow_id: int, text: str) -> Flow:
    """고치기 요청: 새 버전을 만들고 짜기를 맡긴다. 없으면 NotFoundError, LLM이 없으면 InvalidInputError,
    짜는 중이면 · 짠 워크플로우가 없으면 ConflictError. 커밋한다."""
    flow, versions = await _ready_flow(db, flow_id=flow_id)
    if not any(
        version.status in (FlowVersionStatus.READY, FlowVersionStatus.ASKING)
        for version in versions
    ):
        raise ConflictError(NOTHING_TO_CHANGE_MESSAGE)
    await _add_version(
        db, flow=flow, number=versions[0].number + 1, kind=FlowRequestKind.CHANGE, request=text
    )
    await db.commit()
    return flow


async def answer(db: AsyncSession, *, flow_id: int, text: str) -> Flow:
    """물음에 답하기: 새 버전을 만들고 짜기를 맡긴다. 묻고 있지 않으면 ConflictError(나머지는 고치기와 같다). 커밋한다."""
    flow, versions = await _ready_flow(db, flow_id=flow_id)
    if versions[0].status != FlowVersionStatus.ASKING:
        raise ConflictError(NOT_ASKING_MESSAGE)
    await _add_version(
        db, flow=flow, number=versions[0].number + 1, kind=FlowRequestKind.ANSWER, request=text
    )
    await db.commit()
    return flow


async def _ready_flow(db: AsyncSession, *, flow_id: int) -> tuple[Flow, list[FlowVersion]]:
    """새 요청을 받을 워크플로우: 있고 · LLM이 연결돼 있고 · 짜는 중인 버전이 없다."""
    flow, versions = await get_flow(db, flow_id=flow_id)
    await _require_llm(db)
    if versions and versions[0].status == FlowVersionStatus.BUILDING:
        raise ConflictError(BUSY_MESSAGE)
    return flow, versions


async def _require_llm(db: AsyncSession) -> None:
    if await connections.get_connection(db, role=ConnectionRole.LLM) is None:
        raise InvalidInputError(NO_LLM_MESSAGE)


async def _add_version(
    db: AsyncSession, *, flow: Flow, number: int, kind: FlowRequestKind, request: str
) -> FlowVersion:
    """버전을 만들고 짜기 작업을 넣는다(데이터셋 없는 작업이라 다른 작업과 차례를 다투지 않는다). 커밋은 부른 쪽이 한다."""
    version = FlowVersion(flow_id=flow.id, number=number, kind=kind.value, request=request)
    db.add(version)
    await db.flush()
    job = await jobs.enqueue_job(
        db, module=STUDIO_MODULE, kind=BUILD_JOB_KIND, params={"version_id": version.id}
    )
    version.job_id = job.id
    flow.updated_at = func.now()
    return version
