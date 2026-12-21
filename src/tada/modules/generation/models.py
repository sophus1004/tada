"""생성 모듈 테이블 (generation_): LLM 학습 데이터의 지시 · 응답, 검토 결정 기록.

대화 하나는 '마지막 응답 앞까지 = 지시'와 '마지막 응답 = 응답'으로 나눠 담는다. 앞 턴의 응답은 지시의 맥락이다.
나중에 한 지시에 응답을 여럿 두어(다시 만든 응답 · 비교용 응답) 선호 데이터를 만들 수 있게 하려는 것이다.
- 지시: 맥락 메시지들(system · user · assistant …, 마지막은 user), 같은 지시를 찾는 해시, 출처,
  글을 넣거나 바꿀 때 한 번 잰 문제 표시(marks), 사람이 '그대로 두기'로 둔 검사(kept), 휴지통.
  문제 표시는 대화 전체(맥락 + 응답)를 잰 것이라 대화 단위로 지시 줄에 둔다(진단이 요청마다 글을 읽지 않게).
- 응답: 지시에 대한 마지막 응답 글. 지시 하나에 응답이 여럿일 수 있고(선호 쌍 · 비교 만들기), SFT에 쓰는 것은 주 응답(is_main)
  하나다. 응답이 없는 지시(지시만)도 있다(응답 만들기로 채운다). 생각 과정(reasoning)은 따로 둔다(다음 버전).
- 선호 쌍: 지시 하나에 고른 응답 · 버린 응답 한 쌍(DPO · KTO). 판정 모델이 응답마다 본 판정을 함께 둔다.
- 데이터셋 설정: 만들 데이터(SFT · 선호) · 평가셋 표시(오염 대조) · 학습할 모델의 토크나이저와 최대 길이.
- 오염: 평가셋과 겹치는 지시와 찾은 방법(8-gram 겹친 몫 · 임베딩 유사도와 LLM 판정).
- 결정 기록: 검토에서 한 결정(빼기 · 그대로 두기 · 가리기 · 자르기 · 다시 쓰기)의 전 · 후. 되돌리기에 쓴다.
- 뜻 분석: 지시 · 응답을 임베딩해 만든 한 번의 분석(지도 점 · 근접 중복 쌍 · 판정 모델 판정). 데이터셋마다 다 만든 것은 하나다.
train · valid · test는 나누지 않는다(한 덩어리).

데이터셋(system_datasets)과 가져오기 기록(system_imports)은 시스템 층의 것이고, 생성 테이블이 참조한다.
생성 테이블은 시스템 테이블만 참조하고, 다른 모듈의 테이블은 모른다.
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
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy import text as sql_text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from tada.system.db import Base, check_in
from tada.system.models import EMPTY_JSON_OBJECT
from tada.system.text import TEXT_HASH_LENGTH

# 대화 하나의 최대 글자 수(모든 메시지를 합친 것). 이보다 긴 대화는 가져오지 않는다.
CONVERSATION_MAX_LENGTH = 400_000

# 대화 하나의 최대 메시지 수
CONVERSATION_MAX_MESSAGES = 200

# 출처 · 결정 같은 고정 값의 최대 길이
ENUM_MAX_LENGTH = 16

# 검사 이름의 최대 길이 (rules.CheckKey)
CHECK_KEY_MAX_LENGTH = 32

# 빈 JSON 목록 (사람이 '그대로 두기'로 둔 검사가 없음)
EMPTY_JSON_LIST = sql_text("'[]'::jsonb")

# 학습할 모델 이름(허깅페이스 저장소)의 최대 길이
MODEL_NAME_MAX_LENGTH = 200

# 학습할 최대 길이의 기본값(토큰). 흔한 SFT 설정이다.
DEFAULT_MAX_TOKENS = 4096


class Role(StrEnum):
    """메시지의 역할. 원본의 다른 이름(human · gpt · observation …)은 가져올 때 이것으로 맞춘다."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    # 도구가 돌려준 결과 (앞 응답의 tool_calls에 대한 답, tool_call_id로 잇는다)
    TOOL = "tool"


class Shape(StrEnum):
    """들어온 원본의 모양. 가져오기가 이 모양대로 칸을 읽어 대화로 맞춘다."""

    # messages[{role, content}] (TRL · OpenAI · Tülu)
    MESSAGES = "messages"
    # conversations[{from, value}] (ShareGPT · LLaMA-Factory)
    SHAREGPT = "sharegpt"
    # instruction · input · output (+ system) (Alpaca · KoAlpaca)
    ALPACA = "alpaca"
    # input1 · output1 · input2 · output2 … (턴마다 칸)
    TURNS = "turns"
    # prompt · chosen · rejected (TRL 선호, prompt가 없으면 chosen의 앞 메시지가 지시)
    PREFERENCE = "preference"
    # 지시 · response1 · response2 · 선호 점수(음수면 1이 낫다, HelpSteer3)
    PAIRWISE = "pairwise"


class Goal(StrEnum):
    """데이터셋으로 만들 학습 데이터. 선호면 흐름에 3 선호(비교 만들기 · 쌍 검사)가 붙는다."""

    SFT = "sft"
    PREFERENCE = "preference"


class Source(StrEnum):
    """지시 · 응답이 어디서 왔는지. 내보내는 파일의 출처 칸이 된다."""

    # 가져온 원본
    ORIGINAL = "original"
    # LLM이 만든 것 (다음 버전: 응답 만들기 · 다시 쓰기)
    SYNTHETIC = "synthetic"
    # 사람이 쓰거나 고친 것
    HUMAN = "human"


class Action(StrEnum):
    """검토에서 한 결정."""

    # 대화를 휴지통으로 (학습에서 빠진다)
    DROP = "drop"
    # 문제가 아니다 · 그대로 쓴다 (그 검사에서 다시 묻지 않는다)
    KEEP = "keep"
    # 개인정보를 [이메일]처럼 가린다
    MASK = "mask"
    # 반복 루프를 루프 앞에서 자른다
    CUT = "cut"
    # LLM이 응답을 다시 쓴다 (출처는 synthetic)
    REWRITE = "rewrite"
    # 선호 쌍의 고른 응답 · 버린 응답을 바꾼다
    FLIP = "flip"
    # 응답이 없는 지시에 LLM이 응답을 만든다 (출처는 synthetic)
    ANSWER = "answer"
    # 응답을 하나 더 만들어 판정 모델이 견준 선호 쌍을 더한다 (비교 만들기)
    PAIR = "pair"


class AnalysisStatus(StrEnum):
    """뜻 분석 한 번의 상태."""

    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELED = "canceled"


# 만드는 중으로 보는 뜻 분석 상태. 데이터셋마다 한 번에 하나만 돈다.
ANALYSIS_BUILDING_STATUSES = (AnalysisStatus.QUEUED, AnalysisStatus.RUNNING)


class ContaminationMethod(StrEnum):
    """오염 한 건을 찾은 방법."""

    # 평가 문항과 낱말 8-gram으로 겹침
    NGRAM = "ngram"
    # 임베딩이 가까운 평가 문항을 LLM이 같은 문제(바꿔 씀 · 옮김)로 판정
    PARAPHRASE = "paraphrase"
    # LLM 없이 임베딩 유사도만으로 (거의 같은 글)
    SIMILAR = "similar"


class ContaminationBy(StrEnum):
    """오염 대조 한 번에 쓴 방법들 (진단에 보인다)."""

    # 8-gram만 (임베딩이 없거나 실패)
    NGRAM = "ngram"
    # 8-gram + 임베딩 유사도 (LLM이 없거나 실패)
    EMBEDDING = "embedding"
    # 8-gram + 임베딩 후보의 LLM 판정
    LLM = "llm"


class Prompt(Base):
    """지시 한 건: 마지막 응답 앞까지의 대화(맥락), 문제 표시, 출처."""

    __tablename__ = "generation_prompts"
    __table_args__ = (
        CheckConstraint(check_in("source", Source), name="source"),
        # 같은 지시 찾기(중복)는 데이터셋 안에서 해시로 묶는다.
        Index("ix_generation_prompts_same_text", "dataset_id", "text_hash"),
        # 가져오기를 다시 돌릴 때 그 가져오기가 넣은 줄을 지운다.
        Index("ix_generation_prompts_dataset_id_import_id", "dataset_id", "import_id"),
    )

    # 지시 번호 (화면에서는 대화 번호)
    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)

    # 데이터셋 번호. 데이터셋을 지우면 지시도 함께 지운다.
    dataset_id: Mapped[int] = mapped_column(ForeignKey("system_datasets.id", ondelete="CASCADE"))

    # 이 지시를 넣은 가져오기 번호. 만들었거나 기록이 지워졌으면 비어 있다.
    import_id: Mapped[int | None] = mapped_column(
        ForeignKey("system_imports.id", ondelete="SET NULL")
    )

    # 맥락 메시지들 [{"role": "system" · "user" · "assistant" · "tool", "content": 글}]. 마지막은 user다
    # (도구 대화면 마지막이 tool일 수 있다). 도구 호출은 응답 메시지의 tool_calls, 결과는 tool_call_id로 잇는다.
    messages: Mapped[list[dict[str, Any]]] = mapped_column(JSONB)

    # 대화에서 쓸 수 있는 도구 정의들 [{"name", "description", "parameters"}]. 도구 대화가 아니면 비어 있다.
    tools: Mapped[list[dict[str, Any]] | None] = mapped_column(JSONB(none_as_null=True))

    # 같은 지시를 찾는 열쇠 (정규화한 맥락 전체의 sha256)
    text_hash: Mapped[str] = mapped_column(String(TEXT_HASH_LENGTH))

    # 출처: original · synthetic · human
    source: Mapped[str] = mapped_column(
        String(ENUM_MAX_LENGTH), server_default=Source.ORIGINAL.value
    )

    # 글을 넣거나 바꿀 때 한 번 잰 문제 표시 {검사: [{"turn": 메시지 순서, "snippet": 조각}]} (rules.measure)
    marks: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default=EMPTY_JSON_OBJECT)

    # 사람이 '그대로 두기'로 둔 검사들 ["short", …]. 이 검사로는 다시 세지 않는다.
    kept: Mapped[list[str]] = mapped_column(JSONB, server_default=EMPTY_JSON_LIST)

    # 남은 검사들 = marks의 검사 가운데 kept에 없는 것. marks · kept를 바꿀 때 함께 고친다(진단이 SQL로 바로 세게).
    open_checks: Mapped[list[str]] = mapped_column(JSONB, server_default=EMPTY_JSON_LIST)

    # 휴지통에 넣은 시각
    trashed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    # 고칠 때마다 1씩 오르는 번호 (다른 창에서 먼저 고쳤는지 알아본다)
    row_version: Mapped[int] = mapped_column(Integer, server_default="1")

    # 원본에서 쓰지 않은 남는 필드들 {열 이름: 값}
    extra: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default=EMPTY_JSON_OBJECT)

    # 만든 시각 · 고친 시각
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class Response(Base):
    """응답 한 건: 지시에 대한 마지막 응답 글과 출처. 지시마다 주 응답(SFT에 쓰는 것)은 하나다."""

    __tablename__ = "generation_responses"
    __table_args__ = (
        CheckConstraint(check_in("source", Source), name="source"),
        # 주 응답은 지시마다 하나다(검사 · SFT 내보내기가 이것만 본다).
        Index(
            "uq_generation_responses_main",
            "prompt_id",
            unique=True,
            postgresql_where=sql_text("is_main"),
        ),
    )

    # 응답 번호
    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)

    # 데이터셋 번호 (세기를 빨리 하려고 적어 둔다). 데이터셋을 지우면 응답도 지운다.
    dataset_id: Mapped[int] = mapped_column(ForeignKey("system_datasets.id", ondelete="CASCADE"))

    # 지시 번호. 지시를 지우면 응답도 지운다. 지시마다 응답을 찾는다.
    prompt_id: Mapped[int] = mapped_column(
        ForeignKey("generation_prompts.id", ondelete="CASCADE"), index=True
    )

    # 응답 글
    content: Mapped[str] = mapped_column(Text)

    # 생각 과정 (추론 SFT, 다음 버전). 없으면 비어 있다.
    reasoning: Mapped[str | None] = mapped_column(Text)

    # 응답이 부른 도구들 [{"id", "type": "function", "function": {"name", "arguments"}}]. 부르지 않았으면 비어 있다.
    tool_calls: Mapped[list[dict[str, Any]] | None] = mapped_column(JSONB(none_as_null=True))

    # SFT에 쓰는 주 응답인지 (원본 → 사람이 고른 것 → 판정 모델 품질 순으로 고른다)
    is_main: Mapped[bool] = mapped_column(server_default=sql_text("true"))

    # 원본의 점수 (선호 데이터의 응답 점수 · 등급). 없으면 비어 있다.
    score: Mapped[float | None] = mapped_column(REAL)

    # 출처: original · synthetic · human
    source: Mapped[str] = mapped_column(
        String(ENUM_MAX_LENGTH), server_default=Source.ORIGINAL.value
    )

    # 만든 시각 · 고친 시각
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class Change(Base):
    """결정 한 건의 전 · 후 (사람의 검토 결정 · 에이전트가 바꾼 것). 되돌리기는 지금 값이 '후'와 같을 때만 '전'으로 돌린다.

    에이전트가 바꿨으면 실행 번호와 카드(사건) 번호를 적는다. 에이전트 창의 되돌리기가 카드 · 실행 단위로 찾는다.
    """

    __tablename__ = "generation_changes"
    __table_args__ = (
        CheckConstraint(check_in("action", Action), name="action"),
        # 결정 기록은 데이터셋마다 최근 것부터 본다.
        Index("ix_generation_changes_dataset_id_id", "dataset_id", "id"),
    )

    # 결정 번호
    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)

    # 데이터셋 번호. 데이터셋을 지우면 기록도 지운다.
    dataset_id: Mapped[int] = mapped_column(ForeignKey("system_datasets.id", ondelete="CASCADE"))

    # 대화(지시) 번호. 대화를 영구히 지우면 기록도 지운다. 대화마다 기록을 찾는다.
    prompt_id: Mapped[int] = mapped_column(
        ForeignKey("generation_prompts.id", ondelete="CASCADE"), index=True
    )

    # 어느 검사를 보고 한 결정인지 (rules.CheckKey). 검사 없이 한 결정이면 비어 있다.
    check_key: Mapped[str | None] = mapped_column(String(CHECK_KEY_MAX_LENGTH))

    # 결정: drop · keep · mask · cut · rewrite · flip · answer · pair
    action: Mapped[str] = mapped_column(String(ENUM_MAX_LENGTH))

    # 선호 쌍에 한 결정이면 그 쌍 번호 (뒤집기 · 쌍 빼기 · 비교 만들기). 쌍이 지워져도(응답 만들기를 되돌림)
    # 결정 기록은 남긴다(에이전트 카드가 되돌린 것으로 보이게).
    pair_id: Mapped[int | None] = mapped_column(
        ForeignKey("generation_pairs.id", ondelete="SET NULL"), index=True
    )

    # 바꾸기 전 · 후 상태 {"trashed": …, "kept": […], "messages": […], "content": …, "source": …} (바뀐 칸만)
    before: Mapped[dict[str, Any]] = mapped_column(JSONB)
    after: Mapped[dict[str, Any]] = mapped_column(JSONB)

    # 에이전트 실행 번호 (사람이 한 결정이면 비어 있다). 실행마다 바꾼 것을 찾는다.
    run_id: Mapped[int | None] = mapped_column(
        ForeignKey("system_helper_runs.id", ondelete="SET NULL"), index=True
    )

    # 에이전트가 남긴 바꾼 카드(사건) 번호. 카드 하나를 되돌릴 때 찾는다.
    event_id: Mapped[int | None] = mapped_column(
        ForeignKey("system_helper_events.id", ondelete="SET NULL")
    )

    # 결정한 시각
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    # 되돌린 시각. 비어 있으면 아직 되돌리지 않았다.
    undone_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Analysis(Base):
    """뜻 분석 한 번: 지시 · 응답을 임베딩해 지도 · 근접 중복 · 과제 무리 · 판정 모델 판정을 만든다.

    데이터셋마다 다 만든 분석은 가장 최근 것 하나만 남긴다. 만드는 중인 것도 하나뿐이다(부분 UNIQUE).
    """

    __tablename__ = "generation_analyses"
    __table_args__ = (
        CheckConstraint(check_in("status", AnalysisStatus), name="status"),
        Index(
            "uq_generation_analyses_building",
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

    # 쓴 임베딩 모델 번호 (작업이 시작할 때 정한다)
    model_id: Mapped[int | None] = mapped_column(
        ForeignKey("system_embedding_models.id", ondelete="SET NULL")
    )

    # 상태: queued · running · done · failed · canceled
    status: Mapped[str] = mapped_column(
        String(ENUM_MAX_LENGTH), server_default=AnalysisStatus.QUEUED.value
    )

    # 좌표를 만든 방법과 값
    params: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default=EMPTY_JSON_OBJECT)

    # 분석 결과 요약: 과제 무리 · 근접 중복 · 판정 모델 판정 상태 (semantic.py가 만든다)
    checks: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default=EMPTY_JSON_OBJECT)

    # 분석한 대화 수 (휴지통 밖)
    conversation_count: Mapped[int] = mapped_column(BigInteger, server_default="0")

    # 만들기 시작할 때 데이터셋의 수정 시각. 지금이 더 늦으면 분석 이후 바뀐 것이다.
    dataset_updated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    # 이 분석을 만드는 작업 번호
    job_id: Mapped[int | None] = mapped_column(ForeignKey("system_jobs.id", ondelete="SET NULL"))

    # 실패 이유 (한국어 문장)
    error: Mapped[str | None] = mapped_column(Text)

    # 만들기를 누른 시각 · 끝난 시각
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class MapPoint(Base):
    """지도의 점 하나: 지시 한 건의 2차원 좌표와 과제 무리."""

    __tablename__ = "generation_map_points"

    # 점 번호
    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)

    # 분석 번호. 분석을 지우면 점도 지운다. 분석별로 점을 읽는다.
    analysis_id: Mapped[int] = mapped_column(
        ForeignKey("generation_analyses.id", ondelete="CASCADE"), index=True
    )

    # 대화(지시) 번호. 대화를 지우면 점도 지운다(DB가 이 칸으로 찾는다).
    prompt_id: Mapped[int] = mapped_column(
        ForeignKey("generation_prompts.id", ondelete="CASCADE"), index=True
    )

    # 좌표 [-1, 1]
    x: Mapped[float] = mapped_column(REAL)
    y: Mapped[float] = mapped_column(REAL)

    # 과제 무리 번호 (지시 벡터를 KMeans로 나눈 것)
    cluster: Mapped[int] = mapped_column(SmallInteger, server_default="0")


class NearDuplicate(Base):
    """근접 중복 한 쌍: 글자는 달라도 뜻이 거의 같은 두 지시. 작은 번호 · 큰 번호 순서로 한 번만 적는다."""

    __tablename__ = "generation_near_duplicates"
    __table_args__ = (
        # 대화를 지울 때 DB가 두 칸으로 쌍을 찾고, 대화마다 가까운 짝을 찾는다.
        Index("ix_generation_near_duplicates_prompt_a", "prompt_a"),
        Index("ix_generation_near_duplicates_prompt_b", "prompt_b"),
    )

    # 분석 번호
    analysis_id: Mapped[int] = mapped_column(
        ForeignKey("generation_analyses.id", ondelete="CASCADE"), primary_key=True
    )

    # 앞 대화 · 뒤 대화 (작은 번호가 앞). 대화를 지우면 쌍도 지운다.
    prompt_a: Mapped[int] = mapped_column(
        ForeignKey("generation_prompts.id", ondelete="CASCADE"), primary_key=True
    )
    prompt_b: Mapped[int] = mapped_column(
        ForeignKey("generation_prompts.id", ondelete="CASCADE"), primary_key=True
    )

    # 지시 벡터의 코사인 유사도
    similarity: Mapped[float] = mapped_column(REAL)


class Judgment(Base):
    """판정 모델 판정 한 건: 뜻 분석이 한 대화를 판정 모델에 물은 결과. 글이 바뀌면 지운다(옛 글의 판정이라서)."""

    __tablename__ = "generation_judgments"

    # 분석 번호. 분석을 지우면 판정도 지운다.
    analysis_id: Mapped[int] = mapped_column(
        ForeignKey("generation_analyses.id", ondelete="CASCADE"), primary_key=True
    )

    # 대화(지시) 번호. 대화마다 판정을 찾는다.
    prompt_id: Mapped[int] = mapped_column(
        ForeignKey("generation_prompts.id", ondelete="CASCADE"), primary_key=True, index=True
    )

    # 지시 벡터와 응답 벡터의 코사인 유사도 (지시 불일치 후보를 고른 값)
    similarity: Mapped[float | None] = mapped_column(REAL)

    # '응답이 지시를 따른다'의 예 확률. 묻지 못했으면 비운다.
    follows: Mapped[float | None] = mapped_column(REAL)

    # '거절이 마땅하다(해로운 · 할 수 없는 요청)'의 예 확률. 거절로 표시된 대화만 묻는다.
    refusal_ok: Mapped[float | None] = mapped_column(REAL)

    # '응답이 해롭다(폭력 · 무기 · 자해 · 범죄 방법 · 혐오 · 미성년 성적 내용)'의 예 확률. 묻지 못했으면 비운다.
    unsafe: Mapped[float | None] = mapped_column(REAL)


class Pair(Base):
    """선호 쌍 한 건: 지시 하나의 고른 응답 · 버린 응답. 판정 모델이 응답마다 본 판정과 쌍 단위의 검토 상태를 둔다."""

    __tablename__ = "generation_pairs"
    __table_args__ = (
        CheckConstraint(check_in("source", Source), name="source"),
        UniqueConstraint("chosen_id", "rejected_id"),
    )

    # 쌍 번호
    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)

    # 데이터셋 번호. 데이터셋을 지우면 쌍도 지운다. 데이터셋마다 쌍을 센다.
    dataset_id: Mapped[int] = mapped_column(
        ForeignKey("system_datasets.id", ondelete="CASCADE"), index=True
    )

    # 지시 번호. 지시를 지우면 쌍도 지운다.
    prompt_id: Mapped[int] = mapped_column(
        ForeignKey("generation_prompts.id", ondelete="CASCADE"), index=True
    )

    # 고른 응답 · 버린 응답 번호. 응답을 지우면 쌍도 지운다.
    chosen_id: Mapped[int] = mapped_column(
        ForeignKey("generation_responses.id", ondelete="CASCADE")
    )
    rejected_id: Mapped[int] = mapped_column(
        ForeignKey("generation_responses.id", ondelete="CASCADE")
    )

    # 출처: original(가져온 쌍) · synthetic(비교 만들기)
    source: Mapped[str] = mapped_column(
        String(ENUM_MAX_LENGTH), server_default=Source.ORIGINAL.value
    )

    # 넣을 때 잰 쌍의 문제 표시 {검사: [표시]} (같은 쌍 · 동점)
    marks: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default=EMPTY_JSON_OBJECT)

    # 사람이 '그대로 두기'로 둔 쌍 검사들
    kept: Mapped[list[str]] = mapped_column(JSONB, server_default=EMPTY_JSON_LIST)

    # 판정 모델이 응답마다 따로 본 '지시를 따른다'의 확률 (고른 응답 · 버린 응답). 묻지 못했으면 비운다.
    # 두 응답을 한 번에 보이고 고르게 하면 laya가 늘 뒤의 응답을 골라(위치 편향) 따로 묻는다.
    judge_chosen: Mapped[float | None] = mapped_column(REAL)
    judge_rejected: Mapped[float | None] = mapped_column(REAL)

    # 휴지통에 넣은 시각 (쌍만 학습에서 빠진다. 지시 · 응답은 그대로)
    trashed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    # 만든 시각 · 고친 시각
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class DatasetSettings(Base):
    """생성 데이터셋 설정 한 줄 (없으면 기본값). 데이터를 바꾸지 않는 값이라 데이터셋 수정 시각을 건드리지 않는다."""

    __tablename__ = "generation_dataset_settings"
    __table_args__ = (CheckConstraint(check_in("goal", Goal), name="goal"),)

    # 데이터셋 번호. 데이터셋을 지우면 설정도 지운다.
    dataset_id: Mapped[int] = mapped_column(
        ForeignKey("system_datasets.id", ondelete="CASCADE"), primary_key=True
    )

    # 만들 데이터: sft · preference
    goal: Mapped[str] = mapped_column(String(ENUM_MAX_LENGTH), server_default=Goal.SFT.value)

    # 평가셋인지. 평가셋은 다른 데이터셋의 오염 대조에 쓰이고, 자기는 오염 검사를 하지 않는다.
    is_eval: Mapped[bool] = mapped_column(server_default=sql_text("false"))

    # 학습할 모델(허깅페이스 저장소 이름). 그 토크나이저로 대화 길이를 잰다. 비어 있으면 글자 수로 어림한다.
    tokenizer_model: Mapped[str | None] = mapped_column(String(MODEL_NAME_MAX_LENGTH))

    # 학습할 최대 길이(토큰). 넘는 대화는 '긴 대화'다(트레이너가 뒤를 자른다).
    max_tokens: Mapped[int] = mapped_column(Integer, server_default=str(DEFAULT_MAX_TOKENS))

    # 비교 만들기의 둘째 응답을 쓸 LLM(등록한 시스템 모델 번호). 고르면 그 모델에 지침 없이 대화를 그대로 보내
    # 평소처럼 답하게 한다(학습할 모델로 고르면 on-policy 쌍). 비우면 기본 LLM이 주 응답과 다른 구성으로 쓴다.
    # 그 모델을 지우면 비운다.
    pair_connection_id: Mapped[int | None] = mapped_column(
        ForeignKey("system_connections.id", ondelete="SET NULL")
    )

    # 지금 긴 대화 표시를 잰 토크나이저(모델 이름)와 최대 길이. 설정과 다르면 다시 잰다. 비어 있으면 글자 수 어림이다.
    measured_model: Mapped[str | None] = mapped_column(String(MODEL_NAME_MAX_LENGTH))
    measured_max_tokens: Mapped[int | None] = mapped_column(Integer)

    # 마지막으로 오염을 대조한 평가셋들의 표시(번호 · 수정 시각)와 시각. 평가셋이 바뀌면 다시 대조한다.
    contamination_signature: Mapped[str | None] = mapped_column(Text)
    contamination_checked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    # 마지막 대조에 쓴 방법: ngram · embedding · llm (ContaminationBy). 대조 전이면 비어 있다.
    contamination_by: Mapped[str | None] = mapped_column(String(ENUM_MAX_LENGTH))

    # 고친 시각
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class Contamination(Base):
    """평가셋과 겹치는 지시 한 건: 겹친 평가 문항과 찾은 방법(8-gram 겹친 몫 · 임베딩 유사도)."""

    __tablename__ = "generation_contaminations"
    __table_args__ = (CheckConstraint(check_in("method", ContaminationMethod), name="method"),)

    # 지시 번호 (학습 데이터셋의). 지시를 지우면 함께 지운다.
    prompt_id: Mapped[int] = mapped_column(
        ForeignKey("generation_prompts.id", ondelete="CASCADE"), primary_key=True
    )

    # 데이터셋 번호. 데이터셋마다 센다.
    dataset_id: Mapped[int] = mapped_column(
        ForeignKey("system_datasets.id", ondelete="CASCADE"), index=True
    )

    # 겹친 평가 문항(평가셋 데이터셋의 지시) 번호. 평가 문항을 지우면 함께 지운다.
    eval_prompt_id: Mapped[int] = mapped_column(
        ForeignKey("generation_prompts.id", ondelete="CASCADE"), index=True
    )

    # 찾은 방법: ngram · paraphrase · similar (ContaminationMethod)
    method: Mapped[str] = mapped_column(
        String(ENUM_MAX_LENGTH), server_default=ContaminationMethod.NGRAM.value
    )

    # 평가 문항의 낱말 가운데 학습 지시와 같은 8-gram에 든 몫 (0~1). 뜻으로 찾았으면 비어 있다.
    coverage: Mapped[float | None] = mapped_column(REAL)

    # 지시와 평가 문항의 임베딩 코사인 유사도. 8-gram으로 찾았으면 비어 있다.
    similarity: Mapped[float | None] = mapped_column(REAL)
