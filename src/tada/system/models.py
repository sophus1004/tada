"""시스템 층 테이블 (system_). 모듈 종류와 상관없이 모든 모듈이 쓰는 바탕이다.

- system_jobs: 작업 대기열
- system_embedding_models: 쓰는 임베딩 모델
- system_embeddings: 문장 임베딩 캐시. (모델, 문장 해시)마다 한 줄이고 모든 데이터셋 · 모듈이 같이 쓴다
- system_files: 올린 파일 목록
- system_datasets: 데이터셋 목록 (모든 모듈)
- system_imports: 가져오기 기록 (모든 모듈)
- system_connections: 외부 모델 서버 연결 (임베딩 · 판정 모델 · LLM, 역할마다 여럿). 화면의 설정 › 시스템 모델에서 등록한다
- system_helper_runs: LLM 에이전트 실행 한 번 (단계 · 쓴 토큰 · 바꾼 수 · 허락을 묻는 계획)
- system_helper_events: 에이전트 실행의 사건 기록 (에이전트의 말 · 도구 카드 · 결과). 화면이 이어 읽는다
- system_exports: 내보낸 파일 (모듈이 모양을 정해 쓰고, 시스템이 보관 · 내려받기 · 정리를 한다)
- system_flags: 설치한 DB에서 한 번만 하는 일을 했다는 표시
- system_settings: 실행 중에 화면에서 바꾸는 시스템 설정 (예: 작업 실행기 수)
- system_trained_models: 이 PC에서 학습한 모델 버전 (데이터셋마다 #1, #2 …). 무엇을 재는지는 모듈이 정한다
- system_splits: 데이터셋의 분할 (이름 있는 나눔, 학습 · 평가에 쓸 자리는 학습할 때 고른다). 항목마다 어느 분할인지는 모듈 테이블이 가진다
- system_split_logs: 분할을 바꾼 기록 (가져오기 · 나누기 · 누수 맞추기 · 옮기기 …, 되돌릴 수 있는 것은 옮긴 항목을 함께 적음)
- system_model_evals: 모델 평가 한 번 (버전 하나(또는 베이스 모델) · 로드할 곳 하나 · 대상 여럿 = 작업 하나)
- system_model_eval_scores: 모델 평가의 대상마다 점수 (항목마다 결과는 모듈 테이블)

모듈 테이블은 이 테이블을 참조해도 되지만, 시스템 테이블은 모듈 테이블을 모른다.
상태 같은 고정된 값은 text + CHECK 제약으로 저장한다.
"""

from datetime import datetime
from enum import StrEnum
from typing import Any
from uuid import UUID

from pgvector.sqlalchemy import HALFVEC
from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Identity,
    Index,
    Integer,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from tada.system.db import Base, check_in
from tada.system.text import TEXT_HASH_LENGTH

# 모듈 이름(classification 등)과 작업 종류(import 등)의 최대 길이
MODULE_NAME_MAX_LENGTH = 32
JOB_KIND_MAX_LENGTH = 32

# 상태·가져온 곳 값의 최대 길이
STATUS_MAX_LENGTH = 16

# 임베딩 모델 이름의 최대 길이
MODEL_NAME_MAX_LENGTH = 200

# 외부 서버 API 키의 최대 길이 (OpenAI 프로젝트 키가 160자 안팎이라 넉넉히)
API_KEY_MAX_LENGTH = 1_000

# 등록한 시스템 모델 이름의 최대 길이
CONNECTION_NAME_MAX_LENGTH = 100

# 데이터셋 이름의 최대 길이
DATASET_NAME_MAX_LENGTH = 200

# 가져온 곳 이름(파일 이름, "저장소 · 구성")의 최대 길이
SOURCE_NAME_MAX_LENGTH = 500

# 올린 파일 번호의 길이. uuid4를 16진수로 쓰면 32자다.
UPLOAD_ID_LENGTH = 32

# sha256을 16진수로 쓴 길이
SHA256_HEX_LENGTH = 64

# 학습 · 평가 데이터 지문의 길이(sha256 16진수 앞자리). 64비트라 한 데이터셋의 버전끼리 겹칠 일이 없다.
DATA_KEY_LENGTH = 16

# 작업 실행기 수의 범위(번호는 1부터 MAX_WORKERS까지). 화면에서 고르는 실행기 수의 범위와 같다.
MIN_WORKERS = 1
MAX_WORKERS = 8

# 대기 중에 같은 일이 겹쳐 들어가지 않게 하는 작업 열쇠의 최대 길이 (예: generation:contamination:12)
DEDUPE_KEY_MAX_LENGTH = 100

# JSONB 칼럼의 DB 기본값
EMPTY_JSON_OBJECT = text("'{}'::jsonb")
EMPTY_JSON_ARRAY = text("'[]'::jsonb")


class JobStatus(StrEnum):
    """작업 상태."""

    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELED = "canceled"


class ImportSource(StrEnum):
    """가져온 곳."""

    FILE = "file"
    HUGGINGFACE = "huggingface"


class ImportStatus(StrEnum):
    """가져오기 상태."""

    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


# 가져오는 중으로 보는 가져오기 상태. 이 데이터셋은 지우지 않는다.
IMPORTING_STATUSES = (ImportStatus.QUEUED, ImportStatus.RUNNING)


class ConnectionRole(StrEnum):
    """시스템 모델(TADA가 일할 때 부르는 외부 모델 서버)의 역할. 역할마다 여러 개를 등록하고 하나를 기본으로 쓴다."""

    EMBEDDING = "embedding"
    DECISION_MODEL = "decision_model"
    LLM = "llm"


class HelperRunStatus(StrEnum):
    """에이전트 실행 한 번의 상태."""

    # 작업이 기다리거나 도는 중
    RUNNING = "running"
    # 고칠 것을 다 고치고 새 문장 만들기 허락을 기다림
    ASKING = "asking"
    DONE = "done"
    # 사람이 멈춤
    STOPPED = "stopped"
    FAILED = "failed"


class HelperRunKind(StrEnum):
    """에이전트 실행의 종류. 데이터 모드와 학습 모드의 에이전트가 따로 보인다."""

    # 데이터 에이전트: 진단을 읽고 데이터를 고친다
    DATA = "data"
    # 학습 에이전트: 학습하고, 모델이 틀린 것을 데이터 에이전트의 일로 넘겨 고친 뒤 다시 학습한다
    TRAINING = "training"


class TrainingStatus(StrEnum):
    """학습한 모델 버전 하나의 상태."""

    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    # 사람이 멈춤 (반쯤 학습한 것은 남기지 않는다)
    STOPPED = "stopped"


class HelperEventKind(StrEnum):
    """에이전트 사건의 종류. 화면이 종류마다 다른 카드로 그린다."""

    # 에이전트의 말 (스스로 묻는 말은 payload.ask)
    SAY = "say"
    # 판정 모델 판정 표
    DECISION_MODEL = "decision_model"
    # LLM이 직접 본 문장과 판단
    LLM = "llm"
    # 데이터를 바꿈 (되돌리기 단위)
    CHANGE = "change"
    # 검사 값이 바뀜 (16 → 0)
    RESULT = "result"
    # 사람에게 넘김 (보류)
    HOLD = "hold"
    # 새 문장 만들기 허락을 물음
    PERMISSION = "permission"
    # 에이전트 밖의 알림 (연결 없음 · 상한 · 멈춤 · 실패)
    NOTICE = "notice"
    # 실행 한 번(또는 AI로 고치기 한 번)의 보고: 종합 전 → 후 · 고친 검사 · 바꿈 · 비용
    REPORT = "report"


class ModelEvalStatus(StrEnum):
    """모델 평가 한 번의 상태."""

    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    # 사람이 멈춤 (끝난 대상의 점수는 남긴다)
    STOPPED = "stopped"


class ModelEvalScoreStatus(StrEnum):
    """모델 평가의 대상 하나의 상태."""

    DONE = "done"
    # 잴 항목이 없거나(질의 · 문장 0) 대상을 읽지 못함 (까닭을 적는다)
    SKIPPED = "skipped"


class ExportStatus(StrEnum):
    """내보내기 한 번의 상태."""

    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


# 내보낸 파일 이름 · 형식 이름의 최대 길이
EXPORT_FILE_NAME_MAX_LENGTH = 300
EXPORT_FORMAT_MAX_LENGTH = 32


class LlmProvider(StrEnum):
    """LLM 공급자. 부르는 방식(헤더 · 주소)이 공급자마다 다르다."""

    CHATGPT = "chatgpt"
    OPENAI = "openai"
    VLLM = "vllm"
    ANTHROPIC = "anthropic"
    GOOGLE = "google"
    XAI = "xai"


class Job(Base):
    """작업 대기열의 한 줄. API 서버가 넣고 작업 실행기가 꺼내 처리한다."""

    # 이 모델이 저장되는 테이블 이름. 시스템 층 테이블은 system_으로 시작한다.
    __tablename__ = "system_jobs"
    __table_args__ = (
        CheckConstraint(check_in("status", JobStatus), name="status"),
        # 다음 작업을 빨리 꺼내려고 대기 중인 줄만 담는 부분 인덱스를 건다.
        Index("ix_system_jobs_queued", "id", postgresql_where=text("status = 'queued'")),
        # 데이터셋마다 가장 앞선 대기 작업을 빨리 찾으려고(같은 데이터셋은 넣은 순서대로 하나씩 꺼낸다).
        Index(
            "ix_system_jobs_queued_dataset",
            "dataset_id",
            "id",
            postgresql_where=text("status = 'queued'"),
        ),
        # 데이터셋마다 도는 작업은 하나다. 작업 실행기 여럿이 동시에 꺼낼 때의 마지막 방어선.
        Index(
            "uq_system_jobs_running_dataset",
            "dataset_id",
            unique=True,
            postgresql_where=text("status = 'running'"),
        ),
        # 대기 중인 작업 가운데 같은 열쇠는 하나다(넣을 때 겹치면 있던 것을 쓴다).
        Index(
            "uq_system_jobs_queued_dedupe",
            "dedupe_key",
            unique=True,
            postgresql_where=text("status = 'queued'"),
        ),
    )

    # 작업 번호
    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)

    # 작업을 넣은 모듈 (예: classification). 시스템이 넣은 작업은 system.
    # 모듈 테이블을 참조하지 않으려고 외래 키가 아닌 이름으로 둔다.
    module: Mapped[str] = mapped_column(String(MODULE_NAME_MAX_LENGTH))

    # 작업 종류 (예: import). 작업 실행기는 (module, kind)로 처리 함수를 고른다.
    kind: Mapped[str] = mapped_column(String(JOB_KIND_MAX_LENGTH))

    # 작업이 다루는 데이터셋. 없으면(정리 작업 등) 비운다. 데이터셋을 지워도 작업 기록은 남기고 번호만 비운다.
    # 작업 기록 화면이 데이터셋별로 거른다.
    dataset_id: Mapped[int | None] = mapped_column(
        ForeignKey("system_datasets.id", ondelete="SET NULL"), index=True
    )

    # 넣을 때의 데이터셋 이름. 데이터셋을 지운 뒤에도 작업 기록에 이름이 보이게 적어 둔다.
    dataset_name: Mapped[str | None] = mapped_column(String(DATASET_NAME_MAX_LENGTH))

    # 상태. JobStatus 값 가운데 하나.
    status: Mapped[str] = mapped_column(
        String(STATUS_MAX_LENGTH), server_default=JobStatus.QUEUED.value
    )

    # 작업에 넘길 값
    params: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default=EMPTY_JSON_OBJECT)

    # 처리한 양. 화면의 진행률이 된다.
    progress_done: Mapped[int] = mapped_column(BigInteger, server_default="0")

    # 전체 양. 모르면 비운다.
    progress_total: Mapped[int | None] = mapped_column(BigInteger)

    # 결과 요약
    result: Mapped[dict[str, Any] | None] = mapped_column(JSONB)

    # 실패 이유. 사용자에게 보여줄 한국어 문장이다.
    error: Mapped[str | None] = mapped_column(Text)

    # 끊겨서 다시 시작한 횟수. 너무 많으면 실패로 둔다.
    attempts: Mapped[int] = mapped_column(Integer, server_default="0")

    # 사용자가 멈추라고 했는지. 작업 실행기가 묶음마다 확인한다.
    cancel_requested: Mapped[bool] = mapped_column(Boolean, server_default=text("false"))

    # 작업 실행기가 이 작업을 처리하며 살아 있다고 알린 마지막 시각
    heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    # 이 작업을 꺼낸 작업 실행기 번호(1부터). 꺼내기 전에는 비운다.
    # 실행기가 죽었는지는 그 번호의 권고 잠금이 풀렸는지로 안다(끊긴 작업 되살리기).
    worker: Mapped[int | None] = mapped_column(SmallInteger)

    # 대기 중에 같은 일이 겹쳐 들어가지 않게 하는 열쇠 (예: generation:contamination:12). 없으면 비운다.
    dedupe_key: Mapped[str | None] = mapped_column(String(DEDUPE_KEY_MAX_LENGTH))

    # 일어난 일을 시각 순으로 쌓는다: 시작 · 단계 · 다시 보내기 · 쓴 연결. result와 달리 덮어쓰지 않는다.
    # 한 줄은 {"type": ..., "at": ISO 시각, ...}. 작업 기록 화면의 단계 · 다시 보내기가 이것을 읽는다.
    events: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, server_default=EMPTY_JSON_ARRAY)

    # 넣은 시각. 저장할 때 DB가 현재 시각을 넣는다.
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    # 시작한 시각
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    # 끝난 시각
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class EmbeddingModel(Base):
    """쓰는 임베딩 모델. 같은 이름인데 차원이 바뀌면 저장한 임베딩과 섞이지 않게 막는다."""

    __tablename__ = "system_embedding_models"

    # 모델 번호
    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)

    # 모델 이름. 외부 서버에 보내는 이름 그대로이고, 겹치지 않는다.
    name: Mapped[str] = mapped_column(String(MODEL_NAME_MAX_LENGTH), unique=True)

    # 벡터 차원. 처음 연결을 확인할 때 돌려받은 벡터 길이로 적는다.
    dim: Mapped[int] = mapped_column(Integer)

    # 등록한 시각
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Embedding(Base):
    """문장 하나의 임베딩 벡터. (모델, 문장 해시)마다 한 번만 계산해 모든 데이터셋 · 모듈이 같이 쓴다.

    벡터는 반 정밀도(halfvec, 한 칸 2바이트)로 둔다. 저장 공간이 float4의 절반이고, 지도 · 근접 중복에는
    이 정밀도로 충분하다. 모델마다 차원이 달라서 차원을 정하지 않은 halfvec 칸을 쓴다(차원은 모델 줄에 있다).
    가까운 벡터 찾기 인덱스(ANN)는 아직 없다.
    """

    __tablename__ = "system_embeddings"

    # 모델 번호. 모델 줄이 지워지면 그 모델의 벡터도 쓸 데가 없으므로 함께 지운다.
    # (모델, 문장 해시)가 번호라서 모델별로 해시를 찾는 인덱스가 저절로 생긴다.
    model_id: Mapped[int] = mapped_column(
        ForeignKey("system_embedding_models.id", ondelete="CASCADE"), primary_key=True
    )

    # 문장 해시(text.make_text_hash). 같은 문장이면 데이터셋 · 모듈이 달라도 같은 값이다.
    text_hash: Mapped[str] = mapped_column(String(TEXT_HASH_LENGTH), primary_key=True)

    # 임베딩 벡터 (반 정밀도). 길이는 모델의 dim과 같다.
    vector: Mapped[Any] = mapped_column(HALFVEC())

    # 계산한 시각
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class File(Base):
    """올린 파일 한 건. 파일은 storage 아래에 두고, 여기에는 어디에 무엇을 두었는지 적는다.

    원본 파일은 가져오기가 끝나면 지운다. 이 기록(이름·크기·해시)은 어디서 가져왔는지 알려고 남긴다.
    """

    __tablename__ = "system_files"

    # 올린 파일 번호(upload_id). uuid4 16진수 32자이고, 저장 폴더 이름으로도 쓴다.
    id: Mapped[str] = mapped_column(String(UPLOAD_ID_LENGTH), primary_key=True)

    # 사용자가 올린 원래 파일 이름
    original_name: Mapped[str] = mapped_column(Text)

    # storage 폴더 기준의 저장 경로 (예: uploads/2026/09/{upload_id}/data.csv)
    stored_path: Mapped[str] = mapped_column(Text)

    # 파일 크기(바이트)
    size_bytes: Mapped[int] = mapped_column(BigInteger)

    # 파일 내용의 sha256. 같은 파일을 다시 올렸는지 이 값으로 찾으므로 인덱스를 건다.
    sha256: Mapped[str] = mapped_column(String(SHA256_HEX_LENGTH), index=True)

    # 올린 시각
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    # 원본 파일을 지운 시각. 아직 있으면 비운다.
    # 가져오기가 끝나거나(성공·실패), 가져오지 않은 채 오래되면 지운다.
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Dataset(Base):
    """데이터셋 하나. 어느 모듈의 것인지 적고, 그 안의 데이터는 모듈 테이블이 가진다."""

    __tablename__ = "system_datasets"
    # 이름은 모듈 안에서 겹치지 않는다. (module, name) 인덱스로 모듈별 목록도 찾는다.
    __table_args__ = (UniqueConstraint("module", "name"),)

    # 데이터셋 번호
    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)

    # 이 데이터셋을 가진 모듈 (예: classification)
    module: Mapped[str] = mapped_column(String(MODULE_NAME_MAX_LENGTH))

    # 이름
    name: Mapped[str] = mapped_column(String(DATASET_NAME_MAX_LENGTH))

    # 설명. 없으면 빈 문자열.
    description: Mapped[str] = mapped_column(Text, server_default="")

    # 만든 시각
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    # 마지막으로 바뀐 시각. 이름뿐 아니라 모듈의 데이터가 바뀌어도 service가 새로 적는다.
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    # 마지막으로 매긴 학습한 모델 버전 번호. 버전 기록을 지워도 그 번호를 다시 쓰지 않게 따로 둔다.
    last_model_number: Mapped[int] = mapped_column(Integer, server_default="0")

    # 학습한 모델의 체크포인트를 남길 버전 수(학습 준비 · 모델 화면에서 정함). 비면 지난번에 정한 값(system_settings)
    kept_model_files: Mapped[int | None] = mapped_column(Integer)

    # 모델 평가 표에 더한 데이터셋 밖 대상 열쇠들(차례대로, 예: 'data:7:split:31'). 데이터셋 안 대상(분할)은 늘 보인다
    model_eval_columns: Mapped[list[str]] = mapped_column(JSONB, server_default=EMPTY_JSON_ARRAY)


class Import(Base):
    """가져오기 한 번의 기록. 어디서 무엇을 어떻게 가져왔고, 몇 줄을 넣고 몇 줄을 건너뛰었는지."""

    __tablename__ = "system_imports"
    __table_args__ = (
        CheckConstraint(check_in("source", ImportSource), name="source"),
        CheckConstraint(check_in("status", ImportStatus), name="status"),
    )

    # 가져오기 번호
    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)

    # 가져온 데이터셋 번호. 데이터셋을 지우면 기록도 지운다. 데이터셋별 가져오기 목록을 자주 본다.
    dataset_id: Mapped[int] = mapped_column(
        ForeignKey("system_datasets.id", ondelete="CASCADE"), index=True
    )

    # 가져온 곳: file · huggingface
    source: Mapped[str] = mapped_column(String(STATUS_MAX_LENGTH))

    # 화면에 보여 줄 가져온 곳 이름. 파일 이름이나 "저장소 · 구성"
    source_name: Mapped[str] = mapped_column(String(SOURCE_NAME_MAX_LENGTH))

    # 가져오기 설정: 올린 파일 번호·시트나 저장소·구성·분할, 그리고 모듈의 필드 맞춤
    options: Mapped[dict[str, Any]] = mapped_column(JSONB)

    # 상태: queued · running · done · failed
    status: Mapped[str] = mapped_column(
        String(STATUS_MAX_LENGTH), server_default=ImportStatus.QUEUED.value
    )

    # 이 가져오기를 처리하는 작업 번호. 오래된 작업 기록이 지워지면 비운다.
    job_id: Mapped[int | None] = mapped_column(ForeignKey("system_jobs.id", ondelete="SET NULL"))

    # 원본의 전체 줄 수. 읽기 전에는 모른다.
    rows_total: Mapped[int | None] = mapped_column(BigInteger)

    # 넣은 줄 수
    rows_added: Mapped[int] = mapped_column(BigInteger, server_default="0")

    # 건너뛴 줄 수
    rows_skipped: Mapped[int] = mapped_column(BigInteger, server_default="0")

    # 건너뛴 줄과 이유 [{line, reason}]. 너무 많아지지 않게 앞의 몇 줄만 남긴다.
    skipped_lines: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB, server_default=EMPTY_JSON_ARRAY
    )

    # 모듈만의 결과 (예: 분류의 new_labels)
    result: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default=EMPTY_JSON_OBJECT)

    # 실패 이유. 사용자에게 보여줄 한국어 문장이다.
    error: Mapped[str | None] = mapped_column(Text)

    # 만든 시각
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    # 끝난 시각
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Connection(Base):
    """등록한 시스템 모델 하나(외부 모델 서버 연결). 설정 › 시스템 모델에서 등록하고, 다시 실행하지 않아도 바로 쓴다.

    연결 값은 이 테이블에만 둔다(.env에 두지 않는다). 역할마다 여러 줄을 두고, 쓰는 곳이 따로 고르지 않으면
    역할의 기본(system_settings의 default_models, 없으면 로드해 둔 내장 모델 · 가장 먼저 등록한 줄)을 쓴다.
    로드해 둔 내장 모델은 이 테이블에 적지 않는다(storage/models/choices.json에 있다).
    """

    __tablename__ = "system_connections"
    __table_args__ = (
        CheckConstraint(check_in("role", ConnectionRole), name="role"),
        CheckConstraint(check_in("provider", LlmProvider), name="provider"),
    )

    # 번호
    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)

    # 역할: embedding · decision_model · llm. 역할마다 목록을 읽는 일이 잦다.
    role: Mapped[str] = mapped_column(Text, index=True)

    # 화면에 보일 이름(예: '사내 GPU · bge-m3'). 비우면 모델 이름으로 채운다.
    name: Mapped[str] = mapped_column(Text)

    # 서버 주소. http:// 또는 https://로 시작하고 끝에 /가 없다. 예: http://127.0.0.1:8010
    base_url: Mapped[str] = mapped_column(Text)

    # 모델 이름. 비어 있으면 서버가 고른다(판정 모델은 자동 고르기).
    model: Mapped[str | None] = mapped_column(Text)

    # LLM 공급자 (chatgpt · openai · vllm · anthropic · google · xai). LLM이 아니면 null
    provider: Mapped[str | None] = mapped_column(Text)

    # ChatGPT 로그인 등록의 로컬 식별자. 토큰은 이 테이블에 저장하지 않는다.
    chatgpt_profile: Mapped[UUID | None] = mapped_column(unique=True)

    # 서버 API 키. 없으면 null. 이 PC의 DB에만 두고, API 응답과 로그에는 앞뒤 몇 글자만 보인다.
    api_key: Mapped[str | None] = mapped_column(Text)

    # 마지막으로 저장한 시각
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class HelperRun(Base):
    """LLM 에이전트 실행 한 번: 진단을 읽고 단계마다 규칙 · 판정 모델 · LLM으로 데이터를 고친다.

    무엇을 어떻게 고치는지는 모듈이 정하고(단계 · 도구), 이 줄에는 모든 모듈이 같이 쓰는 진행 · 사용량만 둔다.
    바꾼 데이터의 전 · 후(되돌리기)는 모듈이 자기 표에 적는다.
    """

    __tablename__ = "system_helper_runs"
    __table_args__ = (
        CheckConstraint(check_in("status", HelperRunStatus), name="status"),
        CheckConstraint(check_in("kind", HelperRunKind), name="kind"),
        # 데이터셋마다 도는 에이전트는 하나뿐이다. 두 창에서 동시에 눌러도 둘이 돌지 않게 DB가 막는다.
        Index(
            "uq_system_helper_runs_running",
            "dataset_id",
            unique=True,
            postgresql_where=text("status = 'running'"),
        ),
    )

    # 실행 번호
    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)

    # 모듈 이름. 예: classification
    module: Mapped[str] = mapped_column(String(MODULE_NAME_MAX_LENGTH))

    # 데이터셋 번호. 데이터셋을 지우면 실행 기록도 지운다. 데이터셋별로 마지막 실행을 찾는다.
    dataset_id: Mapped[int] = mapped_column(
        ForeignKey("system_datasets.id", ondelete="CASCADE"), index=True
    )

    # 이 실행을 처리하는 작업 번호. 오래된 작업 기록이 지워지면 비운다.
    job_id: Mapped[int | None] = mapped_column(ForeignKey("system_jobs.id", ondelete="SET NULL"))

    # 상태: running · asking · done · stopped · failed
    status: Mapped[str] = mapped_column(
        String(STATUS_MAX_LENGTH), server_default=HelperRunStatus.RUNNING.value
    )

    # 종류: data(데이터 에이전트) · training(학습 에이전트). 모드마다 자기 종류의 마지막 실행을 보인다.
    kind: Mapped[str] = mapped_column(
        String(STATUS_MAX_LENGTH), server_default=HelperRunKind.DATA.value
    )

    # 단계 목록과 단계마다 상태 · 사실 (화면의 단계 줄). [{key, no, title, status, facts, delta, plan}]
    steps: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, server_default=EMPTY_JSON_ARRAY)

    # 지금 단계 번호 (0 = 계획)
    step_now: Mapped[int] = mapped_column(Integer, server_default="0")

    # 쓴 LLM 모델 이름 (시작할 때의 연결)
    model: Mapped[str | None] = mapped_column(Text)

    # 쓴 LLM 토큰 (입력 + 출력), 판정 모델에 물은 수, 바꾼 문장 수, 사람에게 넘긴 수
    llm_tokens: Mapped[int] = mapped_column(BigInteger, server_default="0")
    decision_model_calls: Mapped[int] = mapped_column(BigInteger, server_default="0")
    changed: Mapped[int] = mapped_column(BigInteger, server_default="0")
    held: Mapped[int] = mapped_column(BigInteger, server_default="0")

    # 사람이 [멈추기]를 눌렀는지. 에이전트가 도구를 부르기 전마다 본다.
    stop_requested: Mapped[bool] = mapped_column(Boolean, server_default="false")

    # 허락을 묻는 새 문장 만들기 계획 (asking일 때). 예: {"targets": {"경제": 8}, "reason": …}
    permission: Mapped[dict[str, Any] | None] = mapped_column(JSONB)

    # 실패 · 멈춤 이유. 사용자에게 보여줄 한국어 문장이다.
    error: Mapped[str | None] = mapped_column(Text)

    # 시작한 시각 · 끝난 시각
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class HelperEvent(Base):
    """에이전트 실행의 사건 하나. 쌓기만 하고 고치지 않는다(되돌린 표시는 모듈의 변경 기록에 둔다)."""

    __tablename__ = "system_helper_events"
    __table_args__ = (CheckConstraint(check_in("kind", HelperEventKind), name="kind"),)

    # 사건 번호. 화면은 마지막으로 읽은 번호 다음부터 이어 읽는다.
    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)

    # 실행 번호. 실행을 지우면 사건도 지운다. 실행별로 번호 순서로 읽는다.
    run_id: Mapped[int] = mapped_column(
        ForeignKey("system_helper_runs.id", ondelete="CASCADE"), index=True
    )

    # 단계 번호 (0 = 계획)
    step: Mapped[int] = mapped_column(Integer)

    # 종류: say · decision_model · llm · change · result · hold · permission · notice
    kind: Mapped[str] = mapped_column(String(STATUS_MAX_LENGTH))

    # 종류마다 다른 내용 (화면이 그대로 그린다). 예: say {"text", "ask"}, change {"action", "count", "tool"}
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default=EMPTY_JSON_OBJECT)

    # 적은 시각
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Export(Base):
    """내보내기 한 번: 모듈이 정한 모양으로 만든 파일 하나(여럿이면 zip).

    파일은 storage/exports/{번호}/{파일 이름}에 두고, 보관 기간(exports.EXPORT_RETENTION)이 지나면 정리 작업이 지운다.
    기록은 남기고 파일을 지운 시각을 적는다.
    """

    __tablename__ = "system_exports"
    __table_args__ = (CheckConstraint(check_in("status", ExportStatus), name="status"),)

    # 내보내기 번호
    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)

    # 만든 모듈 (예: retrieval)
    module: Mapped[str] = mapped_column(String(MODULE_NAME_MAX_LENGTH))

    # 데이터셋 번호. 데이터셋을 지우면 기록도 지운다. 데이터셋별 내보내기 목록을 본다.
    dataset_id: Mapped[int] = mapped_column(
        ForeignKey("system_datasets.id", ondelete="CASCADE"), index=True
    )

    # 모듈이 정한 형식 이름 (예: train_jsonl · beir)
    format: Mapped[str] = mapped_column(String(EXPORT_FORMAT_MAX_LENGTH))

    # 모듈이 받은 선택 (넣을 출처 · 오답 수 · 교사 점수 …)
    options: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default=EMPTY_JSON_OBJECT)

    # 상태: queued · running · done · failed
    status: Mapped[str] = mapped_column(
        String(STATUS_MAX_LENGTH), server_default=ExportStatus.QUEUED.value
    )

    # 내려받을 때의 파일 이름
    file_name: Mapped[str] = mapped_column(String(EXPORT_FILE_NAME_MAX_LENGTH))

    # 파일 크기(바이트). 만들기 전에는 null.
    size_bytes: Mapped[int | None] = mapped_column(BigInteger)

    # 모듈만의 결과 (예: 질의 · 판정 수)
    result: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default=EMPTY_JSON_OBJECT)

    # 이 내보내기를 만드는 작업 번호. 오래된 작업 기록이 지워지면 비운다.
    job_id: Mapped[int | None] = mapped_column(ForeignKey("system_jobs.id", ondelete="SET NULL"))

    # 실패 이유. 사용자에게 보여줄 한국어 문장이다.
    error: Mapped[str | None] = mapped_column(Text)

    # 만든 시각 · 끝난 시각 · 파일을 지운 시각
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Flag(Base):
    """설치한 DB에서 한 번만 하는 일을 했다는 표시. 줄이 있으면 다시 하지 않는다.

    예: 처음 실행할 때 내장 예시 넣기. 작업 기록은 90일 뒤 지우므로 '한 번만'을 지키려고 따로 둔다.
    """

    __tablename__ = "system_flags"

    # 표시 이름 (예: first_run_examples:classification). 일마다 하나라서 이것이 번호다.
    key: Mapped[str] = mapped_column(Text, primary_key=True)

    # 한 시각
    done_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Setting(Base):
    """실행 중에 화면에서 바꾸는 시스템 설정 한 칸(열쇠 → 값). 줄이 없으면 그 설정의 기본값을 쓴다.

    예: workers(작업 실행기 수). 실행하기 전에 있어야 하는 값(DB 주소 · 포트 등)은 .env에 둔다.
    """

    __tablename__ = "system_settings"

    # 설정 이름 (예: workers). 설정마다 하나라서 이것이 번호다.
    key: Mapped[str] = mapped_column(Text, primary_key=True)

    # 값 (JSON). 모양은 설정마다 정한다(예: workers는 정수).
    value: Mapped[Any] = mapped_column(JSONB)

    # 바꾼 시각
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class TrainedModel(Base):
    """이 PC에서 학습한 모델 버전 하나 (데이터셋마다 #1, #2 …).

    학습 에이전트가 회차마다 하나씩 만든다. 무엇을 쟀는지(지표 · 라벨별 · 틀린 것)는 모듈이 metrics에 적고,
    문장마다 예측은 모듈이 자기 표에 둔다. 모델 파일은 storage/models/trained/<데이터셋>/<번호>에 둔다.
    """

    __tablename__ = "system_trained_models"
    __table_args__ = (
        UniqueConstraint("dataset_id", "number"),
        CheckConstraint(check_in("status", TrainingStatus), name="status"),
    )

    # 모델 번호 (모든 데이터셋에서 하나)
    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)

    # 데이터셋 번호. 데이터셋을 지우면 모델 기록도 지운다. 데이터셋별로 모델 목록을 읽는다.
    dataset_id: Mapped[int] = mapped_column(
        ForeignKey("system_datasets.id", ondelete="CASCADE"), index=True
    )

    # 모듈 이름. 예: classification
    module: Mapped[str] = mapped_column(String(MODULE_NAME_MAX_LENGTH))

    # 데이터셋 안의 버전 번호 (#1, #2 …). 화면은 이 번호로 부른다.
    number: Mapped[int] = mapped_column(Integer)

    # 이 모델을 만든 학습 에이전트 실행. 실행 기록이 지워지면 비운다.
    run_id: Mapped[int | None] = mapped_column(
        ForeignKey("system_helper_runs.id", ondelete="SET NULL")
    )

    # 상태: queued · running · done · failed · stopped
    status: Mapped[str] = mapped_column(
        String(STATUS_MAX_LENGTH), server_default=TrainingStatus.QUEUED.value
    )

    # 바탕 모델 이름 (예: beomi/kcbert-large). 그래프에서 베이스 모델(나무의 뿌리)이 된다.
    base_model: Mapped[str] = mapped_column(Text)

    # 가중치를 이어받은 버전(이어 학습). 처음부터 학습했으면 None. 부모 버전 기록이 지워지면 비운다.
    # 그래프 화면은 이 칸으로 버전을 잇는다(부모는 하나뿐이라 갈라지기만 한다).
    parent_id: Mapped[int | None] = mapped_column(
        ForeignKey("system_trained_models.id", ondelete="SET NULL"), index=True
    )

    # 학습한 장치 (PyTorch 장치 글자): cuda:0 · mps · cpu
    device: Mapped[str] = mapped_column(String(STATUS_MAX_LENGTH))

    # 학습 에이전트가 정한 설정 (에폭 · 배치 · 학습률 · 최대 길이 · 폴드 수 · 시드 …)
    settings: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default=EMPTY_JSON_OBJECT)

    # 잰 것 (모듈이 정한다). 예: 분류는 F1 · 정확도 · 라벨별 · 헷갈린 쌍 · 손실 곡선 · 틀린 것 수.
    # 모델 화면이 읽는 칸: board(리더보드 지표 [{name, value}], 보일 차례) · seconds(걸린 초) · peak_bytes(최대 메모리) ·
    # curve(첫 폴드의 에폭마다 손실 {train, valid}) · best_epochs(폴드마다 멈춘 에폭)
    metrics: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default=EMPTY_JSON_OBJECT)

    # 학습에 쓴 줄 수 · 잠근 평가셋 줄 수
    train_count: Mapped[int] = mapped_column(Integer, server_default="0")
    eval_count: Mapped[int] = mapped_column(Integer, server_default="0")

    # 학습 · 평가 데이터 지문(모듈이 training.data_key로 적는다). 같으면 같은 데이터로 학습한 버전이라
    # 리더보드는 지문이 같은 버전끼리만 순위를 매긴다. 지문을 적기 전에 실패한 버전이면 None.
    data_key: Mapped[str | None] = mapped_column(String(DATA_KEY_LENGTH))

    # 평가셋 점수 (모듈이 정한 주 지표, 예: 분류는 매크로 F1). 모델끼리 견주는 값이다.
    score: Mapped[float | None] = mapped_column(Float)

    # 학습 에이전트의 결정: 유지(True) · 데이터 되돌림(False, 앞 회차의 고치기를 되돌렸다) · 아직(None)
    kept: Mapped[bool | None] = mapped_column(Boolean)

    # 이 모델 뒤에 데이터 에이전트가 고친 것 (되돌릴 때 쓰는 사건 번호 · 동작마다 수)
    fixes: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default=EMPTY_JSON_OBJECT)

    # 모델 파일 폴더 (storage 안의 상대 경로). 학습이 끝나기 전이면 None
    folder: Mapped[str | None] = mapped_column(Text)

    # 실패 까닭. 사용자에게 보여줄 한국어 문장이다.
    error: Mapped[str | None] = mapped_column(Text)

    # 만든 시각 · 학습을 시작한 시각 · 끝난 시각
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class LoadedModel(Base):
    """메모리에 로드한 학습한 모델 버전 하나(원하는 상태).

    관리 프로세스가 몇 초마다 이 표를 읽어 버전마다 모델 서버를 띄우고, 줄이 없어지면(언로드 · 버전이나 데이터셋을 지움)
    그 서버를 종료한다. 같은 버전은 한 번만 로드해 TADA와 스튜디오가 함께 쓴다.
    """

    __tablename__ = "system_loaded_models"

    # 로드한 번호
    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)

    # 로드한 버전. 버전 기록을 지우면 이 줄도 지워져 관리 프로세스가 서버를 종료한다. 같은 버전은 한 번만 로드한다.
    trained_model_id: Mapped[int] = mapped_column(
        ForeignKey("system_trained_models.id", ondelete="CASCADE"), unique=True
    )

    # 로드한 장치 (PyTorch 장치 글자): cuda:0 · mps · cpu
    device: Mapped[str] = mapped_column(String(STATUS_MAX_LENGTH))

    # 그 버전의 모델 서버 포트(이 PC 안에서만 연다). 로드한 버전끼리 겹치지 않는다.
    port: Mapped[int] = mapped_column(Integer, unique=True)

    # 로드한 시각
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


# 데이터셋 하나의 분할 수 상한 (화면 카드 · 표가 감당하는 만큼)
MAX_SPLITS = 16

# 분할 이름의 최대 길이 (허깅페이스 분할 이름 · 원본 분할 칸 값)
SPLIT_NAME_MAX_LENGTH = 64

# 분할 출처 글('원본 칸 split' · '허깅페이스 validation' · '나누기 · train에서 10%')의 최대 길이
SPLIT_NOTE_MAX_LENGTH = 200


class TrainingRole(StrEnum):
    """학습 한 번에서 분할이 쓰이는 자리. 분할은 나눔일 뿐이고 자리는 학습 준비 카드에서 고른다."""

    # 학습: 학습에 넣는다
    TRAIN = "train"
    # 검증: 학습 중 에폭을 고르는 데 쓰고 학습에는 넣지 않는다(검색)
    DEV = "dev"
    # 평가: 학습한 버전의 점수를 잰다(학습에 넣지 않는다)
    EVAL = "eval"
    # 안 씀: 이번 학습에서 뺀다
    NONE = "none"


class SplitLogKind(StrEnum):
    """분할을 바꾼 일의 종류."""

    # 가져오기 · 데이터 추가가 항목을 분할에 넣음 (되돌리지 않는다)
    IMPORT = "import"
    # 나누기 (대상 · 단위 · 방법 · 몫)
    SPLIT = "split"
    # 누수 맞추기 (한 묶음이 여러 분할에 걸친 것을 한 분할로)
    FIX = "fix"
    # 사람이 항목을 묶음째 다른 분할로 옮김
    MOVE = "move"
    # 분할 하나를 다른 분할에 합침 (되돌리지 않는다)
    MERGE = "merge"
    # 분할을 지워 그 항목을 '분할 없음'으로 (되돌리지 않는다)
    DELETE = "delete"


class Split(Base):
    """데이터셋의 분할 하나(이름 있는 나눔). 항목(문장 · 질의)은 모듈 테이블의 split_id로 이 줄을 가리킨다(지우면 '분할 없음').
    어느 분할로 학습 · 평가할지는 분할에 두지 않고 학습할 때 고른다(TrainingRole)."""

    __tablename__ = "system_splits"
    # 이름은 데이터셋 안에서 겹치지 않는다.
    __table_args__ = (UniqueConstraint("dataset_id", "name"),)

    # 분할 번호
    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)

    # 데이터셋. 지우면 분할도 함께 지운다. 데이터셋마다 분할을 찾는 일이 잦다.
    dataset_id: Mapped[int] = mapped_column(
        ForeignKey("system_datasets.id", ondelete="CASCADE"), index=True
    )

    # 이름 (원본 분할 이름 그대로: train · validation · test …)
    name: Mapped[str] = mapped_column(String(SPLIT_NAME_MAX_LENGTH))

    # 보이는 차례 (만든 차례, 작을수록 앞)
    position: Mapped[int] = mapped_column(Integer, server_default="0")

    # 출처 글 (어떻게 생겼나: '원본 칸 split' · '허깅페이스 validation' · '나누기 · train에서 10%' · '새 분할')
    note: Mapped[str] = mapped_column(String(SPLIT_NOTE_MAX_LENGTH), server_default="")

    # 만든 시각
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class SplitLog(Base):
    """분할을 바꾼 일 한 번. 되돌릴 수 있는 일은 옮긴 항목을 (전 분할, 뒤 분할, 항목 번호들)로 적는다."""

    __tablename__ = "system_split_logs"
    __table_args__ = (CheckConstraint(check_in("kind", SplitLogKind), name="kind"),)

    # 기록 번호
    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)

    # 데이터셋. 지우면 기록도 함께 지운다.
    dataset_id: Mapped[int] = mapped_column(
        ForeignKey("system_datasets.id", ondelete="CASCADE"), index=True
    )

    # 일의 종류 (SplitLogKind)
    kind: Mapped[str] = mapped_column(String(STATUS_MAX_LENGTH))

    # 보이는 요약 (분할마다 전 → 후 수 · 고른 값 글 · 옮긴 수)
    summary: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default=text("'{}'::jsonb"))

    # 옮긴 항목: [[전 분할 번호 | null, 뒤 분할 번호 | null, [항목 번호 …]], …]. 되돌리지 않는 일은 비운다.
    moves: Mapped[list[Any]] = mapped_column(JSONB, server_default=text("'[]'::jsonb"))

    # 이 일로 새로 만든 분할 번호들 (되돌린 뒤 비면 지운다)
    created_splits: Mapped[list[int]] = mapped_column(JSONB, server_default=text("'[]'::jsonb"))

    # 되돌린 시각. 비면 되돌리지 않음
    undone_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    # 한 시각
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


# 모델 평가 대상 열쇠 · 이름의 최대 길이
MODEL_EVAL_TARGET_MAX_LENGTH = 200


class ModelEval(Base):
    """모델 평가 한 번: 버전 하나(또는 베이스 모델) · 로드할 곳 하나 · 대상 여럿 = 작업 하나.

    작업이 고른 장치에 모델을 로드해 대상마다 재고 끝나면(성공 · 실패 · 멈춤 모두) 언로드한다.
    """

    __tablename__ = "system_model_evals"
    __table_args__ = (CheckConstraint(check_in("status", ModelEvalStatus), name="status"),)

    # 평가 번호
    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)

    # 버전의 데이터셋(모델 모드의 평가 표가 이 데이터셋에 보인다). 지우면 평가도 지운다.
    dataset_id: Mapped[int] = mapped_column(
        ForeignKey("system_datasets.id", ondelete="CASCADE"), index=True
    )

    # 모듈 이름
    module: Mapped[str] = mapped_column(String(MODULE_NAME_MAX_LENGTH))

    # 잰 버전. 베이스 모델을 학습 없이 잰 평가면 None. 버전 기록을 지우면 평가도 지운다.
    model_id: Mapped[int | None] = mapped_column(
        ForeignKey("system_trained_models.id", ondelete="CASCADE"), index=True
    )

    # 베이스 모델 이름 (버전이면 그 버전의 베이스 모델)
    base_model: Mapped[str] = mapped_column(Text)

    # 로드할 곳 (PyTorch 장치 글자)
    device: Mapped[str] = mapped_column(String(STATUS_MAX_LENGTH))

    # 잴 대상 열쇠들 (차례대로)
    targets: Mapped[list[str]] = mapped_column(JSONB, server_default=EMPTY_JSON_ARRAY)

    # 지금 재는 대상 열쇠 (표의 칸이 진행을 보인다). 아직 · 끝났으면 None
    current: Mapped[str | None] = mapped_column(String(MODEL_EVAL_TARGET_MAX_LENGTH))

    # 상태 · 실패 까닭
    status: Mapped[str] = mapped_column(String(STATUS_MAX_LENGTH))
    error: Mapped[str | None] = mapped_column(Text)

    # 작업 번호 (진행 · 멈추기). 작업 기록이 지워지면 비운다
    job_id: Mapped[int | None] = mapped_column(ForeignKey("system_jobs.id", ondelete="SET NULL"))

    # 만든 시각 · 시작한 시각 · 끝난 시각
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class ModelEvalScore(Base):
    """모델 평가의 대상 하나의 점수. 항목(질의 · 문장)마다 결과는 모듈 테이블이 이 줄을 가리킨다."""

    __tablename__ = "system_model_eval_scores"
    __table_args__ = (
        UniqueConstraint("eval_id", "target"),
        CheckConstraint(check_in("status", ModelEvalScoreStatus), name="status"),
    )

    # 점수 번호
    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)

    # 평가. 지우면 점수도 지운다. 평가마다 점수를 읽는 일이 잦다.
    eval_id: Mapped[int] = mapped_column(
        ForeignKey("system_model_evals.id", ondelete="CASCADE"), index=True
    )

    # 대상 열쇠 (예: 'split:12' · 'data:7:split:31') · 잴 때의 이름 (대상을 지워도 남는다)
    target: Mapped[str] = mapped_column(String(MODEL_EVAL_TARGET_MAX_LENGTH))
    target_name: Mapped[str] = mapped_column(Text)

    # 상태 · 건너뛴 까닭
    status: Mapped[str] = mapped_column(String(STATUS_MAX_LENGTH))
    error: Mapped[str | None] = mapped_column(Text)

    # 지표 (모듈이 정한 열쇠 → 값, 예: ndcg_at_10 · accuracy) · 사실 (잰 항목 수 · 뺀 수 · 문서 수 · 정답 순위 칸 …)
    metrics: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default=EMPTY_JSON_OBJECT)
    facts: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default=EMPTY_JSON_OBJECT)

    # 잰 시각
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
