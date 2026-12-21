"""스튜디오 테이블: 워크플로우와 그 버전(요청 한 번에 LLM이 만든 워크플로우 하나).

워크플로우는 사람이 손으로 짜지 않는다. 요청(만들기 · 고치기 · 물음에 답하기) 한 번마다 버전이 하나 생기고,
작업 실행기가 LLM과 규칙으로 그 버전의 워크플로우(spec) · 만드는 단계(steps) · 보고(report)를 채운다.
스튜디오 테이블 앞머리는 studio_다. 시스템 테이블(작업 · 학습한 버전)을 참조해도 되고, 모듈 테이블은 모른다.
"""

from datetime import datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Identity,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from tada.system.db import Base, check_in
from tada.system.models import EMPTY_JSON_ARRAY, EMPTY_JSON_OBJECT, STATUS_MAX_LENGTH

# 워크플로우 이름의 최대 길이
FLOW_NAME_MAX_LENGTH = 200

# 요청 한 번의 최대 글자 수(만들기 · 고치기 · 답하기)
REQUEST_MAX_LENGTH = 4_000


class FlowVersionStatus(StrEnum):
    """버전 하나의 상태."""

    # LLM이 짜는 중(작업이 기다리거나 돈다)
    BUILDING = "building"

    # LLM이 지어낼 수 없는 값을 사람에게 묻는 중(웹훅 주소 · 팀 표 확인)
    ASKING = "asking"

    # 다 짰다(보고가 있다). 배포할 수 있는 버전
    READY = "ready"

    # 짜지 못했다(까닭은 error)
    FAILED = "failed"


class FlowRequestKind(StrEnum):
    """버전을 만든 요청의 종류."""

    # 새 워크플로우 요청
    CREATE = "create"

    # 고치기 요청(앞 버전을 바탕으로)
    CHANGE = "change"

    # 물음에 답하기(앞 버전을 바탕으로)
    ANSWER = "answer"


class Flow(Base):
    """워크플로우 하나. 내용은 버전(FlowVersion)에 있고, 가장 새 버전이 지금 모습이다."""

    __tablename__ = "studio_flows"

    # 워크플로우 번호
    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)

    # 이름(LLM이 요청을 읽고 짓는다. 처음에는 '새 워크플로우')
    name: Mapped[str] = mapped_column(String(FLOW_NAME_MAX_LENGTH))

    # 만든 시각 · 바뀐 시각(버전이 생기거나 끝날 때)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class FlowVersion(Base):
    """워크플로우의 버전 하나: 요청 한 번과 LLM이 그 요청으로 만든 워크플로우 · 단계 · 보고."""

    __tablename__ = "studio_flow_versions"
    __table_args__ = (
        UniqueConstraint("flow_id", "number"),
        CheckConstraint(check_in("status", FlowVersionStatus), name="status"),
        CheckConstraint(check_in("kind", FlowRequestKind), name="kind"),
    )

    # 버전 번호(모든 워크플로우에서 하나)
    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)

    # 워크플로우. 워크플로우를 지우면 버전도 지운다. 워크플로우마다 버전을 읽는다.
    flow_id: Mapped[int] = mapped_column(
        ForeignKey("studio_flows.id", ondelete="CASCADE"), index=True
    )

    # 워크플로우 안의 버전 번호(v1, v2 …)
    number: Mapped[int] = mapped_column(Integer)

    # 요청의 종류 · 사람이 쓴 요청(말로)
    kind: Mapped[str] = mapped_column(String(STATUS_MAX_LENGTH))
    request: Mapped[str] = mapped_column(Text)

    # 상태
    status: Mapped[str] = mapped_column(
        String(STATUS_MAX_LENGTH), server_default=FlowVersionStatus.BUILDING.value
    )

    # 워크플로우(정해진 단계 종류의 목록과 쓸 버전, studio/spec.py의 모양)
    spec: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default=EMPTY_JSON_OBJECT)

    # 만드는 단계: [{key, title, status, facts, say: [{q, a}]}] (화면이 1초마다 읽는다)
    steps: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, server_default=EMPTY_JSON_ARRAY)

    # 보고: 문턱 표 · 시험 · 규칙 검사 · 물을 것 · LLM 두 줄 · 비용
    report: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default=EMPTY_JSON_OBJECT)

    # 실패 까닭(사용자에게 보여 줄 한국어 문장)
    error: Mapped[str | None] = mapped_column(Text)

    # 쓴 LLM 토큰(입력 + 출력)
    tokens: Mapped[int] = mapped_column(Integer, server_default="0")

    # 이 버전을 만든 작업. 작업 기록이 지워지면 비운다.
    job_id: Mapped[int | None] = mapped_column(ForeignKey("system_jobs.id", ondelete="SET NULL"))

    # 만든 시각 · 다 짠 시각
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
