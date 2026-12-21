"""API를 /api/v1 아래로 모은다. 시스템 API를 먼저, 모듈 API를 그 뒤에 붙인다.

모듈을 더하면 그 모듈의 라우터를 여기에 한 줄 더한다(모듈을 붙이는 세 곳 가운데 하나).
스튜디오(TADA와 따로 된 워크플로우 페이지)의 API도 여기서 붙인다.
"""

from fastapi import APIRouter

from tada.api import (
    base_models,
    chatgpt,
    connections,
    datasets,
    exports,
    helper,
    huggingface,
    imports,
    jobs,
    model_catalog,
    uploads,
    workers,
)
from tada.modules.classification import router as classification
from tada.modules.evaluation import router as evaluation
from tada.modules.generation import router as generation
from tada.modules.retrieval import router as retrieval
from tada.studio import router as studio

api_router = APIRouter(prefix="/api/v1")

# 시스템: 올린 파일, 허깅페이스 미리 보기, 데이터셋 목록, 가져오기 기록, 작업 진행률, 작업 실행기,
# 외부 모델 연결, 에이전트, 내보낸 파일, 모델 목록, 학습 베이스 모델
api_router.include_router(uploads.router)
api_router.include_router(huggingface.router)
api_router.include_router(datasets.router)
api_router.include_router(imports.router)
api_router.include_router(jobs.router)
api_router.include_router(workers.router)
api_router.include_router(connections.router)
api_router.include_router(chatgpt.router)
api_router.include_router(helper.router)
api_router.include_router(exports.router)
api_router.include_router(model_catalog.router)
api_router.include_router(base_models.router)

# 모듈: 분류 (/api/v1/classification) · 검색 (/api/v1/retrieval) · 생성 (/api/v1/generation) · 평가 (/api/v1/evaluation)
api_router.include_router(classification.router)
api_router.include_router(retrieval.router)
api_router.include_router(generation.router)
api_router.include_router(evaluation.router)

# 스튜디오: 워크플로우(LLM이 요청을 읽고 짬)
api_router.include_router(studio.router)
