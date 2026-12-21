"""API 서버 조립: 앱을 만들고 상태 확인, 시스템·모듈 API, 예외 처리기, 화면을 붙인다.

모든 곳을 import해도 되는 조립 파일이다. 실행은 tada.server가 한다.
"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from sqlalchemy.exc import SQLAlchemyError

from tada.api import chatgpt, health
from tada.api.error_handlers import register_error_handlers
from tada.api.router import api_router
from tada.api.web import mount_web
from tada.system import base_models, embedded_serving, serving
from tada.system.config import APP_VERSION, get_settings
from tada.system.db import dispose_engine, get_sessionmaker, init_engine

logger = logging.getLogger("tada.main")


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """서버가 요청을 받기 전에 DB 엔진을 만들고, 종료할 때 연결을 모두 닫는다.

    지난 실행에 로드한 버전은 언로드한다(종료하면 언로드한 것으로 본다. 다음 실행에 수 GB를 말없이 다시 로드하지 않게).
    지난 실행에서 끝나지 않은 모델 받기도 멈춤으로 끝낸다(작업 실행기가 뜨기 전에, 말없이 이어 받지 않게).
    """
    init_engine()
    settings = get_settings()
    try:
        async with get_sessionmaker()() as db:
            count = await serving.unload_all(db)
            downloads = await embedded_serving.cancel_leftover_downloads(db, settings=settings)
            downloads += await base_models.cancel_leftover_downloads(db, settings=settings)
        if count:
            logger.info("지난 실행에 로드한 버전 %d개를 언로드했습니다.", count)
        if downloads:
            logger.info("지난 실행에서 끝나지 않은 모델 받기 %d건을 멈췄습니다.", downloads)
    except (SQLAlchemyError, OSError):
        # DB가 아직 준비되지 않았으면 그대로 둔다(/readyz가 DB 상태를 알린다).
        logger.warning("지난 실행에 로드한 버전 · 받기를 정리하지 못했습니다(DB 연결).")
    yield
    await dispose_engine()


app = FastAPI(
    title="TADA",
    version=APP_VERSION,
    lifespan=lifespan,
    docs_url="/api/docs",
    redoc_url=None,
    openapi_url="/api/openapi.json",
)
register_error_handlers(app)
app.include_router(health.router)
app.include_router(chatgpt.callback_router)
# 시스템 API(/api/v1/uploads, /api/v1/jobs …)와 모듈 API(/api/v1/classification …)는 api_router가 모은다.
app.include_router(api_router)
mount_web(app)
