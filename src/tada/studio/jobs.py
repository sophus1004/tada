"""스튜디오가 작업 실행기에 맡기는 일: 워크플로우 짜기(("studio", "build"), 버전 하나).

처리 함수는 자기 세션을 열고, 실패하면 버전과 작업을 같은 한국어 문장으로 실패로 둔다.
"""

from datetime import UTC, datetime

import httpx
from sqlalchemy.ext.asyncio import AsyncSession

from tada.studio import service as studio_service
from tada.studio.builder import Builder
from tada.studio.models import Flow, FlowVersion, FlowVersionStatus
from tada.system import jobs
from tada.system.db import get_sessionmaker
from tada.system.exceptions import AppError
from tada.system.models import Job

INTERRUPTED_MESSAGE = "짜기가 여러 번 끊겨 멈췄습니다. 다시 요청하세요."


async def run_build_job(
    job: Job,
    *,
    llm_transport: httpx.AsyncBaseTransport | None = None,
    model_transport: httpx.AsyncBaseTransport | None = None,
) -> None:
    """버전 하나를 짠다. 실패하면 버전과 작업을 같은 문장으로 실패로 끝낸다."""
    version_id = int(job.params["version_id"])
    async with get_sessionmaker()() as db:
        version = await db.get(FlowVersion, version_id)
        if version is None:
            await jobs.finish_job(db, job_id=job.id, result={"skipped": True})
            await db.commit()
            return
        builder = Builder(
            db, version=version, llm_transport=llm_transport, model_transport=model_transport
        )
        try:
            await builder.run()
        except AppError as error:
            await db.rollback()
            await _fail(db, version_id=version_id, job=job, message=str(error))
            return
        await jobs.finish_job(
            db, job_id=job.id, result={"version": version.number, "status": version.status}
        )
        await _touch_flow(db, flow_id=version.flow_id)
        await db.commit()


async def fail_build_job(job: Job) -> None:
    """너무 여러 번 끊긴 짜기: 버전을 실패로 둔다."""
    async with get_sessionmaker()() as db:
        version = await db.get(FlowVersion, int(job.params["version_id"]))
        if version is not None and version.status == FlowVersionStatus.BUILDING:
            version.status = FlowVersionStatus.FAILED.value
            version.error = INTERRUPTED_MESSAGE
            version.finished_at = datetime.now(UTC)
            await db.commit()


async def _fail(db: AsyncSession, *, version_id: int, job: Job, message: str) -> None:
    """버전과 작업을 같은 문장으로 실패로 둔다."""
    version = await db.get(FlowVersion, version_id)
    if version is not None:
        version.status = FlowVersionStatus.FAILED.value
        version.error = message
        version.finished_at = datetime.now(UTC)
        await _touch_flow(db, flow_id=version.flow_id)
    await jobs.fail_job(db, job_id=job.id, message=message)
    await db.commit()


async def _touch_flow(db: AsyncSession, *, flow_id: int) -> None:
    """워크플로우의 바뀐 시각을 지금으로(목록이 바뀐 것부터 보인다)."""
    flow = await db.get(Flow, flow_id)
    if flow is not None:
        flow.updated_at = datetime.now(UTC)


HANDLERS = {(studio_service.STUDIO_MODULE, studio_service.BUILD_JOB_KIND): run_build_job}
FAILURE_HANDLERS = {(studio_service.STUDIO_MODULE, studio_service.BUILD_JOB_KIND): fail_build_job}
