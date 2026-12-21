"""학습 베이스 모델 API (/api/v1/base-models): 버전을 학습할 때 처음 가중치를 가져오는 모델의 목록 · 살피기 · 받기.

기본 kcbert-large와 허깅페이스에서 받은 인코더 모델. 받기는 수 GB라 작업 실행기의 작업으로 넣고, 화면은 작업 진행률을 묻는다.
"""

from typing import Annotated

from fastapi import APIRouter, Depends, status
from sqlalchemy.ext.asyncio import AsyncSession

from tada.system import base_models as base_service
from tada.system.config import get_settings
from tada.system.db import get_db
from tada.system.schemas import (
    BaseDownloadRead,
    BaseModelCreate,
    BaseModelRead,
    RepoFileRead,
    RepoPlanRead,
)

router = APIRouter(prefix="/base-models", tags=["베이스 모델"])

Db = Annotated[AsyncSession, Depends(get_db)]


@router.get("")
async def list_base_models() -> list[BaseModelRead]:
    """베이스 모델들: 기본 베이스 모델이 먼저, 받은 모델은 이름 순."""
    return [_read(model) for model in base_service.list_base_models(get_settings())]


@router.post("/inspect")
async def inspect_base_model(data: BaseModelCreate) -> RepoPlanRead:
    """받기 전에 저장소를 살핀다(커밋 · 모양 · 받을 파일). 없으면 404, 인코더가 아니거나 파일이 모자라면 422."""
    plan = await base_service.inspect_repo(data.name)
    return RepoPlanRead(
        name=plan.name,
        revision=plan.revision,
        model_type=plan.model_type,
        layers=plan.layers,
        hidden=plan.hidden,
        max_tokens=plan.max_tokens,
        files=[RepoFileRead(path=item.path, size=item.size) for item in plan.files],
        total_bytes=plan.total_bytes,
    )


@router.post("", status_code=status.HTTP_202_ACCEPTED)
async def download_base_model(data: BaseModelCreate, db: Db) -> BaseDownloadRead:
    """받기 작업을 넣는다. 이미 받았거나 받는 중이면 409."""
    job = await base_service.start_download(db, settings=get_settings(), name=data.name)
    return BaseDownloadRead(name=data.name, job_id=job.id)


def _read(model: base_service.BaseModel) -> BaseModelRead:
    return BaseModelRead(
        name=model.name,
        source=model.source,
        ready=model.ready,
        revision=model.revision,
        weight_bytes=model.weight_bytes,
        model_type=model.model_type,
        layers=model.layers,
        hidden=model.hidden,
        max_tokens=model.max_tokens,
    )
