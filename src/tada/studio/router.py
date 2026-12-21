"""스튜디오 API (/api/v1/studio): 버전 후보 · 워크플로우 목록 · 하나 읽기 · 새로 요청 · 고치기 요청 · 물음에 답하기.

받고, 넘기고, 돌려주기만 한다. 업무 규칙은 service, LLM이 짜는 일은 작업 실행기(builder)가 한다.
"""

from typing import Annotated

from fastapi import APIRouter, Depends, status
from sqlalchemy.ext.asyncio import AsyncSession

from tada.studio import builder
from tada.studio import service as studio_service
from tada.studio.models import Flow, FlowVersion
from tada.studio.schemas import (
    CandidateRead,
    FlowCreate,
    FlowDetailRead,
    FlowRead,
    FlowRequestCreate,
    FlowVersionRead,
)
from tada.system.db import get_db

router = APIRouter(prefix="/studio", tags=["스튜디오"])

Db = Annotated[AsyncSession, Depends(get_db)]


@router.get("/candidates")
async def list_candidates(db: Db) -> list[CandidateRead]:
    """LLM이 고르는 버전 후보(점수가 높은 것부터, 계획을 물을 때와 같은 목록)."""
    candidates = await builder.list_candidates(db)
    return [
        CandidateRead(
            id=item.id,
            dataset_id=item.dataset_id,
            number=item.number,
            name=item.name,
            base_model=item.base_model,
            score=item.score,
            labels=item.labels,
            loaded=item.loaded,
        )
        for item in candidates
    ]


@router.get("/flows")
async def list_flows(db: Db) -> list[FlowRead]:
    """워크플로우들(바뀐 것부터)."""
    lines = await studio_service.list_flows(db)
    return [
        FlowRead(
            id=line.flow.id,
            name=line.flow.name,
            status=line.latest.status,
            versions=line.versions,
            model_name=(line.latest.spec.get("model") or {}).get("name"),
            updated_at=line.flow.updated_at,
        )
        for line in lines
    ]


@router.post("/flows", status_code=status.HTTP_201_CREATED)
async def create_flow(data: FlowCreate, db: Db) -> FlowDetailRead:
    """새 워크플로우 요청(LLM이 짜기 시작). LLM 연결이 없으면 422."""
    flow = await studio_service.create_flow(db, request=data.request)
    return await _detail(db, flow.id)


@router.get("/flows/{flow_id}")
async def get_flow(flow_id: int, db: Db) -> FlowDetailRead:
    """워크플로우 하나와 버전들(새것부터). 없으면 404."""
    return await _detail(db, flow_id)


@router.post("/flows/{flow_id}/change", status_code=status.HTTP_201_CREATED)
async def request_change(flow_id: int, data: FlowRequestCreate, db: Db) -> FlowDetailRead:
    """고치기 요청. 없으면 404, LLM이 없으면 422, 짜는 중이거나 짠 것이 없으면 409."""
    await studio_service.request_change(db, flow_id=flow_id, text=data.text)
    return await _detail(db, flow_id)


@router.post("/flows/{flow_id}/answer", status_code=status.HTTP_201_CREATED)
async def answer(flow_id: int, data: FlowRequestCreate, db: Db) -> FlowDetailRead:
    """물음에 답하기. 없으면 404, LLM이 없으면 422, 짜는 중이거나 묻고 있지 않으면 409."""
    await studio_service.answer(db, flow_id=flow_id, text=data.text)
    return await _detail(db, flow_id)


async def _detail(db: AsyncSession, flow_id: int) -> FlowDetailRead:
    flow, versions = await studio_service.get_flow(db, flow_id=flow_id)
    return _detail_read(flow, versions)


def _detail_read(flow: Flow, versions: list[FlowVersion]) -> FlowDetailRead:
    return FlowDetailRead(
        id=flow.id,
        name=flow.name,
        created_at=flow.created_at,
        updated_at=flow.updated_at,
        versions=[FlowVersionRead.model_validate(version) for version in versions],
    )
