"""스튜디오 API의 입출력 모양(/api/v1/studio)."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from tada.studio.models import REQUEST_MAX_LENGTH


class FlowCreate(BaseModel):
    """새 워크플로우 요청."""

    model_config = ConfigDict(str_strip_whitespace=True)

    # 하고 싶은 일(말로)
    request: str = Field(min_length=1, max_length=REQUEST_MAX_LENGTH)


class FlowRequestCreate(BaseModel):
    """고치기 요청 · 물음에 답하기."""

    model_config = ConfigDict(str_strip_whitespace=True)

    # 말로 쓴 요청이나 답
    text: str = Field(min_length=1, max_length=REQUEST_MAX_LENGTH)


class CandidateRead(BaseModel):
    """LLM에 보이는 버전 후보 하나(파일 · 라벨 이름이 있는 다 학습한 버전)."""

    # 버전 기록 번호 · 데이터셋 · 버전 번호 · 화면 이름 · 베이스 모델 · 점수
    id: int
    dataset_id: int
    number: int
    name: str
    base_model: str
    score: float | None

    # 라벨 이름 · 로드됐는지
    labels: list[str]
    loaded: bool


class FlowVersionRead(BaseModel):
    """워크플로우의 버전 하나."""

    model_config = ConfigDict(from_attributes=True)

    # 버전 번호(v1, v2 …) · 요청 종류(create · change · answer) · 요청 · 상태(building · asking · ready · failed)
    number: int
    kind: str
    request: str
    status: str

    # 워크플로우 · 만드는 단계 · 보고 · 실패 까닭 · 쓴 LLM 토큰
    spec: dict[str, Any]
    steps: list[dict[str, Any]]
    report: dict[str, Any]
    error: str | None
    tokens: int

    # 만든 시각 · 다 짠 시각
    created_at: datetime
    finished_at: datetime | None


class FlowRead(BaseModel):
    """워크플로우 목록의 한 줄."""

    # 번호 · 이름 · 가장 새 버전의 상태 · 버전 수 · 쓰는 버전(분류 버전 이름, 아직 짜지 않았으면 None) · 바뀐 시각
    id: int
    name: str
    status: str
    versions: int
    model_name: str | None
    updated_at: datetime


class FlowDetailRead(BaseModel):
    """워크플로우 하나와 버전들(새것부터)."""

    id: int
    name: str
    created_at: datetime
    updated_at: datetime
    versions: list[FlowVersionRead]
