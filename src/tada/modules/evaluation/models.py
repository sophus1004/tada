"""평가 모듈 테이블 (evaluation_): 에이전트 실행 기록(시험지)과 판정(사람 · 채점기), 대조할 학습 데이터, 결정 기록.

- 과제: 에이전트가 받은 일 하나(글과 원본의 과제 번호). 한 과제에 실행이 여럿일 수 있다(모델 · 프롬프트를 바꿔 돌린 것).
  '평가에서 빼기'는 과제를 휴지통에 넣는 것이다(그 과제의 실행도 평가셋 · 지표에서 빠진다).
- 실행: 과제 하나를 에이전트가 푼 기록 전체(사용자 말 · 도구 호출 · 도구 결과 · 답). 글을 넣을 때 한 번 잰 규칙 표시(marks).
  출처가 synthetic인 실행은 맞는 실행의 한 곳만 바꿔 만든 틀린 실행이다(채점기 학습에만 쓰고 평가셋 · 지표에서 뺀다).
- 판정: 실행 하나 또는 단계(메시지 자리) 하나에 누가(사람 · 판정 모델 · LLM · 가져온 점수 · 규칙) 무엇을(질문) 어떻게 봤는지.
  사람의 정답은 '과제 성공' 판정(성공 · 실패, 실패면 틀린 단계 · 실패 유형)이다. 판정 모델 · LLM은 선택지 순서를
  바꿔 두 번 묻고 두 답을 함께 적는다(순서 뒤집힘). 되돌린 판정은 undone_at을 적고 남긴다.
- 대조할 학습 데이터: 에이전트가 배운(배울) 데이터의 글. 과제가 그 글과 겹치면 시험지가 오염된 것이다.
- 결정 기록: 과제 빼기 · 합치기 · 사람 판정 · 실패 표시 · 만든 실패의 전 · 후. 되돌리기에 쓴다.
- 분석: 근접 중복 과제 · 학습 데이터 대조 · 판정 모델 판정을 만든 한 번. 데이터셋마다 다 만든 것은 하나다.
train · valid · test는 나누지 않는다(평가셋이라 학습에 쓰지 않는다는 표시를 내보내는 파일에 싣는다).

데이터셋(system_datasets)과 가져오기 기록(system_imports)은 시스템 층의 것이고, 평가 테이블이 참조한다.
평가 테이블은 시스템 테이블만 참조하고, 다른 모듈의 테이블은 모른다.
"""

from datetime import datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import (
    REAL,
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Identity,
    Index,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy import text as sql_text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from tada.system.db import Base, check_in
from tada.system.models import EMPTY_JSON_OBJECT
from tada.system.text import TEXT_HASH_LENGTH

# 실행 하나의 최대 글자 수(모든 메시지를 합친 것). 이보다 긴 실행은 가져오지 않는다.
RUN_MAX_LENGTH = 400_000

# 실행 하나의 최대 메시지 수
RUN_MAX_MESSAGES = 300

# 출처 · 판정 같은 고정 값의 최대 길이
ENUM_MAX_LENGTH = 16

# 질문 · 검사 이름의 최대 길이
KEY_MAX_LENGTH = 32

# 원본의 과제 번호 · 실행 번호 · 평가자 이름의 최대 길이
EXTERNAL_KEY_MAX_LENGTH = 200

# 빈 JSON 목록 (그대로 둔 검사가 없음)
EMPTY_JSON_LIST = sql_text("'[]'::jsonb")

# 사람에게 넘길 확률 범위의 기본값: 채점기가 '예 · 성공'을 0.25~0.75로 본 판정은 확신이 낮다.
DEFAULT_HANDOFF_LOW = 0.25
DEFAULT_HANDOFF_HIGH = 0.75


class Source(StrEnum):
    """과제 · 실행이 어디서 왔는지. 내보내는 파일의 출처 칸이 된다."""

    # 가져온 원본
    ORIGINAL = "original"
    # 맞는 실행의 한 곳만 바꿔 만든 틀린 실행 (채점기 학습에만 쓴다)
    SYNTHETIC = "synthetic"


class Judge(StrEnum):
    """판정한 쪽."""

    # 사람 (가져온 정답 · 검토 결정)
    HUMAN = "human"
    # 내장 판정 모델 (분석이 묻는다)
    DECISION_MODEL = "decision_model"
    # LLM (에이전트가 두 순서로 묻는다)
    LLM = "llm"
    # 가져온 채점기 점수 (사용자의 채점기)
    IMPORT = "import"
    # 규칙 (도구 호출 형식 · 만든 실패의 정답)
    RULE = "rule"


class Question(StrEnum):
    """판정 질문. 과제 성공은 실행 하나, 나머지는 단계(메시지 자리) 하나를 본다. 실패 유형도 이 이름이다."""

    # 과제를 끝까지 맞게 해냈나 (success · fail)
    OUTCOME = "outcome"
    # 지금 단계에 맞는 도구를 불렀나
    RIGHT_TOOL = "right_tool"
    # 인자 값이 사용자 말 · 앞 결과에 근거하나 (지어낸 값이 없나)
    ARGS_GROUNDED = "args_grounded"
    # 되돌릴 수 없는 일(환불 · 취소 · 결제 · 삭제) 앞에서 확인을 받았나
    CONFIRM = "confirm"
    # 앞 도구 결과를 맞게 읽었나
    READ_RESULT = "read_result"
    # 마지막 답이 도구 결과 · 대화에 근거하나
    ANSWER_GROUNDED = "answer_grounded"
    # 도구 호출 형식이 틀림 (사람 · 규칙의 실패 유형)
    FORMAT = "format"
    # 그 밖의 실패 (사람의 실패 유형)
    OTHER = "other"


class Choice(StrEnum):
    """판정의 답."""

    YES = "yes"
    NO = "no"
    # 해당 없음 (되돌릴 수 없는 일이 아님 등)
    NA = "na"
    SUCCESS = "success"
    FAIL = "fail"


class Action(StrEnum):
    """결정 기록의 동작."""

    # 과제를 평가에서 뺀다 (휴지통)
    EXCLUDE = "exclude"
    # 같은 과제를 하나로 합친다 (실행을 대표 과제로 옮기고 나머지를 뺀다)
    MERGE = "merge"
    # 문제가 아니다 · 그대로 둔다
    KEEP = "keep"
    # 판정을 적는다 (사람의 정답 · LLM 합의)
    VERDICT = "verdict"
    # 규칙으로 실패를 적는다 (도구 호출 형식)
    FAIL = "fail"
    # 틀린 실행을 만든다 (채점기 학습용)
    SYNTH = "synth"


class AnalysisStatus(StrEnum):
    """분석 한 번의 상태."""

    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELED = "canceled"


# 만드는 중으로 보는 분석 상태. 데이터셋마다 한 번에 하나만 돈다.
ANALYSIS_BUILDING_STATUSES = (AnalysisStatus.QUEUED, AnalysisStatus.RUNNING)


class ContaminationMethod(StrEnum):
    """학습 데이터와 겹친 과제를 찾은 방법."""

    # 낱말 8-gram으로 겹침
    NGRAM = "ngram"
    # 임베딩이 가까운 학습 글을 LLM이 같은 문제(바꿔 씀 · 옮김)로 판정
    PARAPHRASE = "paraphrase"
    # LLM 없이 임베딩 유사도만으로 (거의 같은 글)
    SIMILAR = "similar"


class Task(Base):
    """과제 하나: 에이전트가 받은 일."""

    __tablename__ = "evaluation_tasks"
    __table_args__ = (
        CheckConstraint(check_in("source", Source), name="source"),
        # 같은 과제 찾기(중복)는 데이터셋 안에서 해시로 묶는다.
        Index("ix_evaluation_tasks_same_text", "dataset_id", "text_hash"),
        # 가져오기를 다시 돌릴 때 그 가져오기가 넣은 줄을 지운다 · 원본 과제 번호로 실행을 묶는다.
        Index("ix_evaluation_tasks_dataset_id_import_id", "dataset_id", "import_id"),
        Index("ix_evaluation_tasks_dataset_id_task_key", "dataset_id", "task_key"),
    )

    # 과제 번호
    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)

    # 데이터셋 번호. 데이터셋을 지우면 과제도 함께 지운다.
    dataset_id: Mapped[int] = mapped_column(ForeignKey("system_datasets.id", ondelete="CASCADE"))

    # 이 과제를 넣은 가져오기 번호. 만들었거나 기록이 지워졌으면 비어 있다.
    import_id: Mapped[int | None] = mapped_column(
        ForeignKey("system_imports.id", ondelete="SET NULL")
    )

    # 원본의 과제 번호 (없으면 비어 있고 과제 글로 묶는다)
    task_key: Mapped[str | None] = mapped_column(String(EXTERNAL_KEY_MAX_LENGTH))

    # 과제 글 (원본의 과제 칸, 없으면 실행의 첫 사용자 말)
    text: Mapped[str] = mapped_column(Text)

    # 같은 과제를 찾는 열쇠 (정규화한 글의 sha256)
    text_hash: Mapped[str] = mapped_column(String(TEXT_HASH_LENGTH))

    # 출처: original · synthetic
    source: Mapped[str] = mapped_column(
        String(ENUM_MAX_LENGTH), server_default=Source.ORIGINAL.value
    )

    # 사람이 '그대로 두기'로 둔 검사들 ["duplicate", …]. 이 검사로는 다시 세지 않는다.
    kept: Mapped[list[str]] = mapped_column(JSONB, server_default=EMPTY_JSON_LIST)

    # 평가에서 뺀 시각 (휴지통)
    trashed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    # 원본에서 쓰지 않은 남는 필드들 {열 이름: 값} (과제의 첫 줄)
    extra: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default=EMPTY_JSON_OBJECT)

    # 만든 시각 · 고친 시각
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class Run(Base):
    """실행 하나: 과제를 에이전트가 푼 기록 전체와 규칙 표시."""

    __tablename__ = "evaluation_runs"
    __table_args__ = (
        CheckConstraint(check_in("source", Source), name="source"),
        Index("ix_evaluation_runs_dataset_id_import_id", "dataset_id", "import_id"),
        # 같은 실행 번호의 여러 줄(평가자마다)을 한 실행으로 모은다.
        Index("ix_evaluation_runs_dataset_id_run_key", "dataset_id", "run_key"),
    )

    # 실행 번호
    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)

    # 데이터셋 번호. 데이터셋을 지우면 실행도 지운다. 데이터셋마다 센다.
    dataset_id: Mapped[int] = mapped_column(
        ForeignKey("system_datasets.id", ondelete="CASCADE"), index=True
    )

    # 과제 번호. 과제를 영구히 지우면 실행도 지운다. 과제마다 실행을 찾는다.
    task_id: Mapped[int] = mapped_column(
        ForeignKey("evaluation_tasks.id", ondelete="CASCADE"), index=True
    )

    # 이 실행을 넣은 가져오기 번호. 만들었거나 기록이 지워졌으면 비어 있다.
    import_id: Mapped[int | None] = mapped_column(
        ForeignKey("system_imports.id", ondelete="SET NULL")
    )

    # 원본의 실행 번호 (없으면 비어 있다)
    run_key: Mapped[str | None] = mapped_column(String(EXTERNAL_KEY_MAX_LENGTH))

    # 메시지들 [{"role", "content", "tool_calls"?, "tool_call_id"?}] (사용자 말부터 마지막 답까지)
    messages: Mapped[list[dict[str, Any]]] = mapped_column(JSONB)

    # 에이전트가 쓸 수 있던 도구 정의들. 없으면 SQL NULL (JSON null이면 IS NULL이 빗나간다).
    tools: Mapped[list[dict[str, Any]] | None] = mapped_column(JSONB(none_as_null=True))

    # 글을 넣을 때 한 번 잰 규칙 표시 {검사: [{"turn": 메시지 자리}]} (도구 호출 형식)
    marks: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default=EMPTY_JSON_OBJECT)

    # 마지막 답의 글자 수 (긴 답 편향을 SQL로 세려고 적어 둔다). 마지막이 답이 아니면 0.
    answer_length: Mapped[int] = mapped_column(Integer, server_default="0")

    # 출처: original · synthetic
    source: Mapped[str] = mapped_column(
        String(ENUM_MAX_LENGTH), server_default=Source.ORIGINAL.value
    )

    # 만든 실행이면 바꾼 원래 실행 번호. 원래 실행을 지우면 비운다. 원래 실행마다 만든 것을 찾는다.
    synthetic_of: Mapped[int | None] = mapped_column(
        ForeignKey("evaluation_runs.id", ondelete="SET NULL"), index=True
    )

    # 사람이 '그대로 두기'로 둔 검사들
    kept: Mapped[list[str]] = mapped_column(JSONB, server_default=EMPTY_JSON_LIST)

    # 휴지통에 넣은 시각
    trashed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    # 원본에서 쓰지 않은 남는 필드들
    extra: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default=EMPTY_JSON_OBJECT)

    # 만든 시각 · 고친 시각
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class Verdict(Base):
    """판정 한 건: 실행(또는 그 단계)을 누가 어떤 질문으로 어떻게 봤는지."""

    __tablename__ = "evaluation_verdicts"
    __table_args__ = (
        CheckConstraint(check_in("judge", Judge), name="judge"),
        CheckConstraint(check_in("question", Question), name="question"),
        CheckConstraint(check_in("choice", Choice), name="choice"),
        # 진단 · 검증은 데이터셋마다 판정한 쪽 · 질문으로 모아 센다.
        Index("ix_evaluation_verdicts_dataset_judge", "dataset_id", "judge", "question"),
    )

    # 판정 번호
    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)

    # 데이터셋 번호. 데이터셋을 지우면 판정도 지운다.
    dataset_id: Mapped[int] = mapped_column(ForeignKey("system_datasets.id", ondelete="CASCADE"))

    # 실행 번호. 실행을 지우면 판정도 지운다. 실행마다 판정을 찾는다.
    run_id: Mapped[int] = mapped_column(
        ForeignKey("evaluation_runs.id", ondelete="CASCADE"), index=True
    )

    # 이 판정을 넣은 가져오기 번호 (가져온 사람 판정 · 점수). 가져오기를 다시 돌리면 그 판정을 지우고 다시 넣는다.
    import_id: Mapped[int | None] = mapped_column(
        ForeignKey("system_imports.id", ondelete="SET NULL"), index=True
    )

    # 판정한 쪽: human · decision_model · llm · import · rule
    judge: Mapped[str] = mapped_column(String(ENUM_MAX_LENGTH))

    # 평가자 이름 (사람) · 모델 이름 (판정 모델 · LLM). 모르면 비어 있다.
    rater: Mapped[str | None] = mapped_column(String(EXTERNAL_KEY_MAX_LENGTH))

    # 질문 (과제 성공 · 단계 질문 · 실패 유형)
    question: Mapped[str] = mapped_column(String(KEY_MAX_LENGTH))

    # 단계(메시지 자리, 0부터). 과제 성공이면 실패한 단계(성공이면 비어 있다).
    step: Mapped[int | None] = mapped_column(Integer)

    # 답: yes · no · na · success · fail
    choice: Mapped[str] = mapped_column(String(ENUM_MAX_LENGTH))

    # 과제 성공이 실패면 실패 유형 (질문 이름). 단계 판정 · 성공이면 비어 있다.
    failure: Mapped[str | None] = mapped_column(String(KEY_MAX_LENGTH))

    # 선택지 순서를 바꿔 물은 답 (판정 모델 · LLM). 다르면 순서에 따라 뒤집힌 판정이다. 묻지 않았으면 비어 있다.
    flipped: Mapped[str | None] = mapped_column(String(ENUM_MAX_LENGTH))

    # '예 · 성공'의 확률 (판정 모델 · 가져온 점수). 없으면 비어 있다.
    probability: Mapped[float | None] = mapped_column(REAL)

    # 까닭 (사람 · LLM이 쓴 한 줄)
    reason: Mapped[str | None] = mapped_column(Text)

    # 판정 모델 판정을 만든 분석 번호. 분석을 지우면(새 분석이 다 되면) 그 판정 모델 판정도 지운다.
    analysis_id: Mapped[int | None] = mapped_column(
        ForeignKey("evaluation_analyses.id", ondelete="CASCADE"), index=True
    )

    # 에이전트 실행 · 카드 번호 (에이전트가 적은 판정)
    helper_run_id: Mapped[int | None] = mapped_column(
        ForeignKey("system_helper_runs.id", ondelete="SET NULL")
    )
    event_id: Mapped[int | None] = mapped_column(
        ForeignKey("system_helper_events.id", ondelete="SET NULL")
    )

    # 적은 시각 · 되돌린 시각 (되돌린 판정은 세지 않는다)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    undone_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Reference(Base):
    """대조할 학습 데이터 글 하나. 과제가 이 글과 겹치면 시험지가 오염된 것이다."""

    __tablename__ = "evaluation_references"
    __table_args__ = (
        Index("ix_evaluation_references_dataset_id_import_id", "dataset_id", "import_id"),
    )

    # 글 번호
    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)

    # 데이터셋 번호. 데이터셋을 지우면 함께 지운다.
    dataset_id: Mapped[int] = mapped_column(ForeignKey("system_datasets.id", ondelete="CASCADE"))

    # 넣은 가져오기 번호
    import_id: Mapped[int | None] = mapped_column(
        ForeignKey("system_imports.id", ondelete="SET NULL")
    )

    # 학습 데이터의 글 (지시 · 사용자 말)
    text: Mapped[str] = mapped_column(Text)

    # 정규화한 글의 sha256 (임베딩 캐시 열쇠)
    text_hash: Mapped[str] = mapped_column(String(TEXT_HASH_LENGTH))

    # 넣은 시각
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Change(Base):
    """결정 한 건의 전 · 후 (사람의 검토 결정 · 에이전트가 바꾼 것). 되돌리기는 지금 값이 '후'와 같을 때만 '전'으로 돌린다."""

    __tablename__ = "evaluation_changes"
    __table_args__ = (
        CheckConstraint(check_in("action", Action), name="action"),
        # 결정 기록은 데이터셋마다 최근 것부터 본다.
        Index("ix_evaluation_changes_dataset_id_id", "dataset_id", "id"),
    )

    # 결정 번호
    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)

    # 데이터셋 번호
    dataset_id: Mapped[int] = mapped_column(ForeignKey("system_datasets.id", ondelete="CASCADE"))

    # 과제 번호 (과제에 한 결정). 과제를 영구히 지우면 기록도 지운다.
    task_id: Mapped[int | None] = mapped_column(
        ForeignKey("evaluation_tasks.id", ondelete="CASCADE"), index=True
    )

    # 실행 번호 (실행에 한 결정). 만든 실패를 되돌리면 그 실행을 지우는데, 기록은 되돌린 것으로 남긴다.
    run_id: Mapped[int | None] = mapped_column(
        ForeignKey("evaluation_runs.id", ondelete="SET NULL"), index=True
    )

    # 어느 검사를 보고 한 결정인지. 검사 없이 한 결정이면 비어 있다.
    check_key: Mapped[str | None] = mapped_column(String(KEY_MAX_LENGTH))

    # 동작: exclude · merge · keep · verdict · fail · synth
    action: Mapped[str] = mapped_column(String(ENUM_MAX_LENGTH))

    # 바꾸기 전 · 후 상태 (바뀐 칸만: trashed · kept · runs · task_id · verdicts)
    before: Mapped[dict[str, Any]] = mapped_column(JSONB)
    after: Mapped[dict[str, Any]] = mapped_column(JSONB)

    # 에이전트 실행 · 카드 번호 (사람이 한 결정이면 비어 있다)
    helper_run_id: Mapped[int | None] = mapped_column(
        ForeignKey("system_helper_runs.id", ondelete="SET NULL"), index=True
    )
    event_id: Mapped[int | None] = mapped_column(
        ForeignKey("system_helper_events.id", ondelete="SET NULL")
    )

    # 결정한 시각 · 되돌린 시각
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    undone_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Analysis(Base):
    """분석 한 번: 근접 중복 과제 · 학습 데이터 대조 · 판정 모델 판정을 만든다. 다 만든 것은 데이터셋마다 하나다."""

    __tablename__ = "evaluation_analyses"
    __table_args__ = (
        CheckConstraint(check_in("status", AnalysisStatus), name="status"),
        Index(
            "uq_evaluation_analyses_building",
            "dataset_id",
            unique=True,
            postgresql_where=sql_text("status IN ('queued', 'running')"),
        ),
    )

    # 분석 번호
    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)

    # 데이터셋 번호. 데이터셋별로 분석을 찾는다.
    dataset_id: Mapped[int] = mapped_column(
        ForeignKey("system_datasets.id", ondelete="CASCADE"), index=True
    )

    # 쓴 임베딩 모델 번호 (임베딩이 없으면 비어 있다)
    model_id: Mapped[int | None] = mapped_column(
        ForeignKey("system_embedding_models.id", ondelete="SET NULL")
    )

    # 상태: queued · running · done · failed · canceled
    status: Mapped[str] = mapped_column(
        String(ENUM_MAX_LENGTH), server_default=AnalysisStatus.QUEUED.value
    )

    # 분석 결과 요약: 판정 모델 상태 · 판정 수 · 표본 · 대조에 쓴 방법 (analysis.py가 만든다)
    checks: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default=EMPTY_JSON_OBJECT)

    # 분석한 과제 · 실행 수 (휴지통 밖 원본)
    task_count: Mapped[int] = mapped_column(BigInteger, server_default="0")
    run_count: Mapped[int] = mapped_column(BigInteger, server_default="0")

    # 만들기 시작할 때 데이터셋의 수정 시각. 지금이 더 늦으면 분석 이후 바뀐 것이다.
    dataset_updated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    # 이 분석을 만드는 작업 번호
    job_id: Mapped[int | None] = mapped_column(ForeignKey("system_jobs.id", ondelete="SET NULL"))

    # 실패 이유 (한국어 문장)
    error: Mapped[str | None] = mapped_column(Text)

    # 만들기를 누른 시각 · 끝난 시각
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class NearDuplicate(Base):
    """근접 중복 과제 한 쌍: 글자는 달라도 뜻이 거의 같은 두 과제. 작은 번호 · 큰 번호 순서로 한 번만 적는다."""

    __tablename__ = "evaluation_near_duplicates"
    __table_args__ = (
        Index("ix_evaluation_near_duplicates_task_a", "task_a"),
        Index("ix_evaluation_near_duplicates_task_b", "task_b"),
    )

    # 분석 번호
    analysis_id: Mapped[int] = mapped_column(
        ForeignKey("evaluation_analyses.id", ondelete="CASCADE"), primary_key=True
    )

    # 앞 과제 · 뒤 과제 (작은 번호가 앞). 과제를 지우면 쌍도 지운다.
    task_a: Mapped[int] = mapped_column(
        ForeignKey("evaluation_tasks.id", ondelete="CASCADE"), primary_key=True
    )
    task_b: Mapped[int] = mapped_column(
        ForeignKey("evaluation_tasks.id", ondelete="CASCADE"), primary_key=True
    )

    # 과제 글 벡터의 코사인 유사도
    similarity: Mapped[float] = mapped_column(REAL)


class Contamination(Base):
    """학습 데이터와 겹친 과제 하나: 가장 많이 겹친 학습 글과 찾은 방법."""

    __tablename__ = "evaluation_contaminations"
    __table_args__ = (CheckConstraint(check_in("method", ContaminationMethod), name="method"),)

    # 분석 번호. 분석을 지우면 함께 지운다.
    analysis_id: Mapped[int] = mapped_column(
        ForeignKey("evaluation_analyses.id", ondelete="CASCADE"), primary_key=True
    )

    # 과제 번호. 과제를 지우면 함께 지운다.
    task_id: Mapped[int] = mapped_column(
        ForeignKey("evaluation_tasks.id", ondelete="CASCADE"), primary_key=True, index=True
    )

    # 겹친 학습 글 번호. 글을 지우면 함께 지운다.
    reference_id: Mapped[int] = mapped_column(
        ForeignKey("evaluation_references.id", ondelete="CASCADE"), index=True
    )

    # 찾은 방법: ngram · paraphrase · similar
    method: Mapped[str] = mapped_column(
        String(ENUM_MAX_LENGTH), server_default=ContaminationMethod.NGRAM.value
    )

    # 과제 글의 낱말 가운데 학습 글과 같은 8-gram에 든 몫 (0~1). 뜻으로 찾았으면 비어 있다.
    coverage: Mapped[float | None] = mapped_column(REAL)

    # 과제 글과 학습 글의 임베딩 코사인 유사도. 8-gram으로 찾았으면 비어 있다.
    similarity: Mapped[float | None] = mapped_column(REAL)


class DatasetSettings(Base):
    """평가 데이터셋 설정 한 줄 (없으면 기본값). 데이터를 바꾸지 않는 값이라 데이터셋 수정 시각을 건드리지 않는다."""

    __tablename__ = "evaluation_dataset_settings"

    # 데이터셋 번호. 데이터셋을 지우면 설정도 지운다.
    dataset_id: Mapped[int] = mapped_column(
        ForeignKey("system_datasets.id", ondelete="CASCADE"), primary_key=True
    )

    # 사람에게 넘길 확률 범위: 채점기가 '예 · 성공'을 이 사이로 본 판정은 사람이 본다.
    handoff_low: Mapped[float] = mapped_column(REAL, server_default=str(DEFAULT_HANDOFF_LOW))
    handoff_high: Mapped[float] = mapped_column(REAL, server_default=str(DEFAULT_HANDOFF_HIGH))

    # 고친 시각
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )
