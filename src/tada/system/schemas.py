"""시스템 API의 입출력 모양 (Pydantic): 올린 파일, 허깅페이스 미리 보기, 데이터셋 목록, 가져오기 기록, 작업,
외부 모델 연결, 에이전트 실행, 내보낸 파일.

입력은 <Name>Create·<Name>Update, 출력은 <Name>Read로 이름 짓는다. JSON 이름은 snake_case다.
입력 문자열은 앞뒤 공백을 지운 뒤 길이를 검사한다(공백만 있는 값도 걸리게).
모듈은 이 모양을 가져다 쓰거나 이어 받아도 된다(예: 분류의 가져오기 입력은 SourceCreate를 이어 받는다).
"""

from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from tada.system.connections import FactValue
from tada.system.models import (
    API_KEY_MAX_LENGTH,
    CONNECTION_NAME_MAX_LENGTH,
    DATASET_NAME_MAX_LENGTH,
    MAX_SPLITS,
    MAX_WORKERS,
    MIN_WORKERS,
    MODEL_NAME_MAX_LENGTH,
    SPLIT_NAME_MAX_LENGTH,
    STATUS_MAX_LENGTH,
    ConnectionRole,
    ExportStatus,
    HelperEventKind,
    HelperRunKind,
    HelperRunStatus,
    ImportSource,
    ImportStatus,
    LlmProvider,
    TrainingRole,
)

# 설명 입력의 최대 글자 수. 기준을 몇 문단 적을 수 있을 만큼.
DESCRIPTION_MAX_LENGTH = 5_000

# 허깅페이스 저장소 이름("소유자/이름")과 구성·분할 이름의 최대 길이
HF_NAME_MAX_LENGTH = 200

# 서버 주소의 최대 길이. 긴 경로가 붙은 주소도 들어가게.
BASE_URL_MAX_LENGTH = 500

# 원본 칸 값. 파일과 허깅페이스의 값을 JSON에 담을 수 있는 모양으로 바꾼 것이다.
CellValue = str | int | float | None


# ---------- 데이터셋 ----------


class DatasetRead(BaseModel):
    """데이터셋 한 건 (모든 모듈)."""

    model_config = ConfigDict(from_attributes=True)

    # 데이터셋 번호
    id: int

    # 이 데이터셋을 가진 모듈 (예: classification)
    module: str

    # 이름
    name: str

    # 설명
    description: str

    # 만든 시각
    created_at: datetime

    # 마지막으로 바뀐 시각
    updated_at: datetime


class DatasetUpdate(BaseModel):
    """데이터셋 고치기 입력. 준 값만 바꾼다."""

    model_config = ConfigDict(str_strip_whitespace=True)

    # 새 이름. 같은 모듈의 다른 데이터셋과 겹치지 않아야 한다.
    name: str | None = Field(default=None, min_length=1, max_length=DATASET_NAME_MAX_LENGTH)

    # 새 설명
    description: str | None = Field(default=None, max_length=DESCRIPTION_MAX_LENGTH)


# ---------- 올린 파일 · 허깅페이스 미리 보기 ----------


class FilePreviewRead(BaseModel):
    """올린 파일의 미리 보기."""

    # 올린 파일 번호 (uuid4 16진수 32자)
    upload_id: str

    # 저장한 파일 이름
    file_name: str

    # 형식: csv(.tsv 포함) · xlsx · jsonl(.json 포함)
    format: Literal["csv", "xlsx", "jsonl"]

    # 파일 크기(바이트)
    size_bytes: int

    # 글자 인코딩. csv만 있다.
    encoding: Literal["utf-8", "cp949"] | None

    # 칸 구분자. csv만 있다.
    delimiter: Literal[",", "\t", ";"] | None

    # 엑셀 시트 이름들. csv면 빈 목록.
    sheets: list[str]

    # 미리 보는 시트. csv면 null.
    sheet: str | None

    # 열 이름들 (첫 줄)
    columns: list[str]

    # 앞쪽 몇 줄 {열 이름: 값}
    rows: list[dict[str, CellValue]]

    # rows 각 줄의 줄 번호. csv는 파일의 줄(칸 이름 줄이 1), 엑셀은 시트의 행 번호다.
    # 가져오기가 건너뛴 줄을 알릴 때와 같은 번호라서, 화면이 두 번호를 맞춰 보일 수 있다.
    lines: list[int]

    # 전체 데이터 줄 수 (첫 줄 제외, 빈 줄 제외)
    row_count: int | None


class HuggingFacePreviewCreate(BaseModel):
    """허깅페이스 데이터셋 미리 보기 입력."""

    model_config = ConfigDict(str_strip_whitespace=True)

    # 저장소 이름. 예: "klue/klue"
    repo: str = Field(min_length=1, max_length=HF_NAME_MAX_LENGTH)

    # 구성 이름. 없으면 첫 구성.
    config: str | None = Field(default=None, max_length=HF_NAME_MAX_LENGTH)

    # 미리 볼 분할 이름. 없으면 첫 분할.
    split: str | None = Field(default=None, max_length=HF_NAME_MAX_LENGTH)


class HuggingFaceSplitRead(BaseModel):
    """허깅페이스 데이터셋의 분할 하나."""

    # 분할 이름 (예: train)
    name: str

    # 줄 수. 모르면 null.
    num_rows: int | None


class HuggingFacePreviewRead(BaseModel):
    """허깅페이스 데이터셋의 미리 보기."""

    # 저장소 이름
    repo: str

    # 구성 이름들
    configs: list[str]

    # 미리 보는 구성
    config: str

    # 이 구성의 분할들
    splits: list[HuggingFaceSplitRead]

    # 미리 보는 분할
    split: str

    # 열 이름들
    columns: list[str]

    # 번호로 저장된 라벨 열(ClassLabel)의 이름 목록 {열 이름: [라벨 이름, ...]}
    label_names: dict[str, list[str]]

    # 앞쪽 몇 줄. 라벨 번호는 이름으로 바꿔 보여 준다.
    rows: list[dict[str, CellValue]]


# ---------- 가져오기 ----------


# 가져오기 분할 계획에 적을 수 있는 원본 분할 값 수 (허깅페이스 분할 · 분할 칸 값)
MAX_PLAN_VALUES = 100


class SplitPlanValueCreate(BaseModel):
    """원본 분할 값 하나를 넣을 분할 (없는 이름이면 새로 만든다)."""

    model_config = ConfigDict(str_strip_whitespace=True)

    # 원본 분할 값 (분할 칸 값 · 허깅페이스 분할 이름)
    value: str = Field(min_length=1, max_length=SPLIT_NAME_MAX_LENGTH)

    # 넣을 분할 이름
    name: str = Field(min_length=1, max_length=SPLIT_NAME_MAX_LENGTH)


class SplitPlanCreate(BaseModel):
    """가져오기 · 데이터 추가의 분할 계획."""

    model_config = ConfigDict(str_strip_whitespace=True)

    # source: 원본 분할 그대로(분할 칸 · 허깅페이스 이름, 없는 줄은 규칙) · existing: 기존 분할 하나로 ·
    # new: 새 분할 하나로 · rule: 지금 규칙으로 나눔
    mode: Literal["source", "existing", "new", "rule"] = "source"

    # source: 원본 값마다 넣을 분할 (주지 않은 값은 이름 그대로)
    values: list[SplitPlanValueCreate] = Field(default_factory=list, max_length=MAX_PLAN_VALUES)

    # existing: 넣을 분할 번호
    split_id: int | None = None

    # new: 새 분할 이름
    name: str | None = Field(default=None, min_length=1, max_length=SPLIT_NAME_MAX_LENGTH)

    # 이미 있는 항목과 같은 묶음이면 그 항목의 분할을 따른다(누수 막음)
    follow_groups: bool = True


class SourceCreate(BaseModel):
    """가져올 곳 입력: 올린 파일이나 허깅페이스. 모듈의 가져오기 입력이 이것을 이어 받는다."""

    model_config = ConfigDict(str_strip_whitespace=True)

    # 가져올 곳: file · huggingface
    source: ImportSource

    # 올린 파일 번호 (file)
    upload_id: str | None = None

    # 엑셀 시트 이름 (file, xlsx). 없으면 첫 시트.
    sheet: str | None = None

    # 허깅페이스 저장소 이름 (huggingface)
    repo: str | None = Field(default=None, max_length=HF_NAME_MAX_LENGTH)

    # 허깅페이스 구성 이름 (huggingface). 없으면 첫 구성.
    config: str | None = Field(default=None, max_length=HF_NAME_MAX_LENGTH)

    # 가져올 허깅페이스 분할들 (huggingface). null이면 전부.
    splits: list[str] | None = None

    # 분할 계획. 비면 원본 분할 그대로(없는 줄은 규칙) · 이미 있는 묶음을 따름
    split_plan: SplitPlanCreate | None = None


class ExamplePlantedRead(BaseModel):
    """예시 데이터에 일부러 심은 문제 하나: 검사 이름과 수 (진단에 그 수만큼 보여야 한다)."""

    # 검사 이름 (진단과 같은 낱말)
    name: str

    # 심은 수 (검사의 단위대로: 건 · 무리 · 쌍 · 문서 …)
    count: int

    # 수의 단위 (건 · 무리 · 쌍 · 문서 · 배 …)
    unit: str


class ExampleRead(BaseModel):
    """내장 예시 데이터셋 하나 (모듈의 example_data)."""

    # 예시 열쇠 (넣기 주소에 쓴다)
    key: str

    # 넣을 때 만드는 데이터셋 이름 · 설명
    name: str
    description: str

    # 예시 파일 이름 · 줄 수
    file_name: str
    rows: int

    # 일부러 심은 문제들 (없으면 빈 목록: 깨끗한 대조군)
    planted: list[ExamplePlantedRead]

    # 이미 넣었으면 그 데이터셋 번호 (같은 이름의 데이터셋)
    dataset_id: int | None


class SkippedLineRead(BaseModel):
    """가져오면서 건너뛴 줄 하나."""

    # 원본의 줄 번호. csv는 파일 줄(머리줄 = 1), 엑셀은 시트 행 번호, 허깅페이스는 1부터 센 순서.
    line: int

    # 건너뛴 이유 (예: 빈 문장)
    reason: str


class ImportRead(BaseModel):
    """가져오기 한 번의 기록."""

    model_config = ConfigDict(from_attributes=True)

    # 가져오기 번호
    id: int

    # 데이터셋 번호
    dataset_id: int

    # 가져온 곳: file · huggingface
    source: ImportSource

    # 가져온 곳 이름. 파일 이름이나 "저장소 · 구성"
    source_name: str

    # 상태: queued · running · done · failed
    status: ImportStatus

    # 처리하는 작업 번호. 진행률은 /api/v1/jobs/{job_id}로 본다.
    job_id: int | None

    # 원본 전체 줄 수. 읽기 전에는 null.
    rows_total: int | None

    # 넣은 줄 수
    rows_added: int

    # 건너뛴 줄 수
    rows_skipped: int

    # 건너뛴 줄과 이유 (앞의 몇 줄만)
    skipped_lines: list[SkippedLineRead]

    # 모듈만의 결과 (예: 분류의 new_labels)
    result: dict[str, Any]

    # 실패 이유
    error: str | None

    # 시작한 시각
    created_at: datetime

    # 끝난 시각
    finished_at: datetime | None


# ---------- 작업 ----------


class JobRead(BaseModel):
    """작업 한 건의 상태."""

    model_config = ConfigDict(from_attributes=True)

    # 작업 번호
    id: int

    # 작업을 넣은 모듈 (예: classification)
    module: str

    # 작업 종류 (예: import)
    kind: str

    # 작업이 다루는 데이터셋 번호. 없거나 지운 데이터셋이면 null
    dataset_id: int | None

    # 넣을 때의 데이터셋 이름. 데이터셋을 지웠으면 dataset_id는 null이고 이름만 남는다.
    dataset_name: str | None

    # 상태: queued · running · done · failed · canceled
    status: str

    # 처리한 양
    progress_done: int

    # 전체 양. 모르면 null
    progress_total: int | None

    # 결과 요약. 끝나기 전에는 null
    result: dict[str, Any] | None

    # 실패 이유. 사용자에게 보여줄 한국어 문장
    error: str | None

    # 끊겨서 다시 시작한 횟수
    attempts: int

    # 사용자가 멈추라고 했는지
    cancel_requested: bool

    # 이 작업을 꺼낸 작업 실행기 번호. 꺼내기 전이면 null
    worker: int | None

    # 대기 중인 까닭: dataset(같은 데이터셋의 앞 작업을 기다림) · worker(빈 작업 실행기를 기다림). 대기가 아니면 null
    waiting: str | None = None

    # 일어난 일(시작 · 단계 · 다시 보내기 · 쓴 연결). 한 줄은 {"type", "at", ...}이고 시각 순이다.
    events: list[dict[str, Any]]

    # 넣은 시각
    created_at: datetime

    # 시작한 시각
    started_at: datetime | None

    # 끝난 시각
    finished_at: datetime | None


class JobCountsRead(BaseModel):
    """상태별 작업 수."""

    # 대기
    queued: int

    # 도는 중
    running: int

    # 완료
    done: int

    # 실패
    failed: int

    # 멈춤
    canceled: int


class JobPageRead(BaseModel):
    """작업 목록 한 쪽."""

    # 이 쪽의 작업들. 최근에 넣은 것부터
    items: list[JobRead]

    # 거르기에 맞는 전체 수
    total: int

    # 상태 거르기만 뺀 같은 조건의 상태별 수
    counts: JobCountsRead


# ---------- 작업 실행기 ----------


class WorkersUpdate(BaseModel):
    """작업 실행기 수 바꾸기 입력."""

    # 함께 돌 작업 실행기 수. 저장하면 관리 프로세스가 곧 늘리거나 줄인다.
    count: int = Field(ge=MIN_WORKERS, le=MAX_WORKERS)


class WorkerSlotRead(BaseModel):
    """작업 실행기 번호 하나."""

    # 번호 (1부터)
    slot: int

    # 상태: running · starting · draining(끝나면 종료) · restarting · failed · stopped
    state: str

    # 이 번호가 도는 작업. 없으면 null
    job: JobRead | None


class WorkersRead(BaseModel):
    """작업 실행기 전체 모습."""

    # 정한 실행기 수
    count: int

    # 고를 수 있는 범위
    min_count: int
    max_count: int

    # 관리 프로세스가 지켜보는지. false면 수를 바꿔도 저장만 한다(실행기를 손으로 띄운 개발 실행).
    managed: bool

    # 자리를 잡고 실행 중인 실행기 수
    running: int

    # 도는 작업 수
    busy: int

    # 대기 작업 수
    queued: int

    # 번호마다
    slots: list[WorkerSlotRead]


# ---------- 외부 모델 연결 ----------


class ConnectionUpdate(BaseModel):
    """등록한 모델 고치기 입력(역할은 바꾸지 않는다)."""

    model_config = ConfigDict(str_strip_whitespace=True)

    # 화면에 보일 이름. 비우면 모델 이름(없으면 역할 이름)으로 채운다.
    name: str | None = Field(default=None, max_length=CONNECTION_NAME_MAX_LENGTH)

    # 서버 주소. http:// 또는 https://로 시작한다. 끝의 /는 떼고 저장한다.
    base_url: str = Field(min_length=1, max_length=BASE_URL_MAX_LENGTH)

    # 모델 이름. 비우면 서버가 고른다(판정 모델은 자동 고르기). 임베딩은 꼭, LLM은 저장할 때 꼭 있어야 한다.
    model: str | None = Field(default=None, max_length=MODEL_NAME_MAX_LENGTH)

    # LLM 공급자. LLM이면 꼭 있어야 하고, 다른 역할이면 버린다.
    provider: LlmProvider | None = None

    # 서버 API 키. 비우면 그 줄에 저장된 키를 그대로 쓴다(같은 공급자 · 주소일 때만).
    api_key: str | None = Field(default=None, max_length=API_KEY_MAX_LENGTH)


class ConnectionCreate(ConnectionUpdate):
    """모델 등록 입력."""

    # 역할: embedding · decision_model · llm
    role: ConnectionRole


class ConnectionCheckCreate(ConnectionCreate):
    """저장하지 않고 연결만 확인하는 입력."""

    # 고치는 중인 줄의 번호(키를 비웠을 때 그 줄의 키를 쓴다). 새로 등록하는 중이면 null
    connection_id: int | None = None


class DefaultUpdate(BaseModel):
    """역할의 기본 고르기 입력."""

    # 등록한 모델 번호. null이면 로드해 둔 내장 모델
    connection_id: int | None = None


class ConnectionCheckRead(BaseModel):
    """연결을 확인한 결과."""

    # 쓸 수 있는지
    ok: bool

    # 짧은 낱말 줄. 되면 사실(예: '1024차원 · 42ms'), 안 되면 까닭(예: '연결 거부')
    detail: str

    # 알아낸 값. 임베딩: dim · latency_ms, 판정 모델: device · loaded · latency_ms · model,
    # LLM: models(이름 순) · latency_ms · model
    facts: dict[str, FactValue]


class ConnectionRead(BaseModel):
    """등록한 모델(또는 로드해 둔 내장 모델) 하나와 마지막 확인 결과."""

    # 등록 번호. 로드해 둔 내장 모델이면 null(받기 · 로드는 /api/v1/models/builtin)
    id: int | None

    # 역할: embedding · decision_model · llm
    role: ConnectionRole

    # 화면에 보일 이름
    name: str

    # 내장 모델 이름(bge-m3 · d1-2B). 등록한 모델이면 null
    embedded: str | None

    # 역할의 기본인지(쓰는 곳이 따로 고르지 않으면 이것을 쓴다)
    is_default: bool

    # 서버 주소
    base_url: str

    # 모델 이름. 비어 있으면 서버가 고른다.
    model: str | None

    # LLM 공급자. LLM이 아니면 null
    provider: LlmProvider | None

    # 저장된 API 키의 앞뒤 몇 글자(예: 'sk-p…rCoA'). 키 자체는 내보내지 않는다. 없으면 null
    api_key_hint: str | None

    # 마지막으로 저장한 시각. 내장 모델이면 null
    updated_at: datetime | None

    # 마지막 확인 결과
    check: ConnectionCheckRead


# ---------- LLM 에이전트 ----------


class HelperProgress(BaseModel):
    """목록에서 보여 줄 최신 실행. 원문, 승인 내용, 모델 정보는 상세 창에서만 읽는다."""

    id: int
    dataset_id: int
    kind: HelperRunKind
    status: HelperRunStatus
    changed: int
    held: int
    created_at: datetime


class HelperRunRead(BaseModel):
    """에이전트 실행 한 번 (에이전트 창의 머리와 단계 줄)."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    module: str
    dataset_id: int

    # 처리하는 작업 번호. 없으면 null
    job_id: int | None

    # running · asking · done · stopped · failed
    status: HelperRunStatus

    # 종류: data(데이터 에이전트) · training(학습 에이전트)
    kind: str

    # 단계 줄: [{key, no, title, status, facts, delta, plan}]
    steps: list[dict[str, Any]]

    # 지금 단계 번호 (0 = 계획)
    step_now: int

    # 쓴 LLM 모델 이름
    model: str | None

    # 쓴 LLM 토큰 · 판정 모델에 물은 수 · 바꾼 문장 수 · 사람에게 넘긴 수
    llm_tokens: int
    decision_model_calls: int
    changed: int
    held: int

    # [멈추기]를 눌렀는지
    stop_requested: bool

    # 허락을 묻는 새 문장 만들기 계획 (asking일 때)
    permission: dict[str, Any] | None

    # 실패 · 멈춤 이유 (한국어 문장)
    error: str | None

    created_at: datetime
    finished_at: datetime | None


class HelperEventRead(BaseModel):
    """에이전트 사건 하나 (에이전트 창의 말 · 카드 한 줄)."""

    model_config = ConfigDict(from_attributes=True)

    id: int

    # 단계 번호 (0 = 계획)
    step: int

    # say · decision_model · llm · change · result · hold · permission · notice · report
    kind: HelperEventKind

    # 종류마다 다른 내용 (화면이 그대로 그린다)
    payload: dict[str, Any]

    created_at: datetime


# AI로 고치기: 한 번에 고를 수 있는 검사 열쇠의 최대 수
MAX_FIX_KEYS = 32

# AI로 고치기에 사람이 고친 더할 수: 검사마다 칸 수 · 칸 하나의 최대 수
MAX_FIX_ADD_CELLS = 200
MAX_FIX_ADD = 10_000

# 검사 하나의 더할 수 {칸 열쇠: 수}
FixAdds = Annotated[
    dict[str, Annotated[int, Field(ge=0, le=MAX_FIX_ADD)]], Field(max_length=MAX_FIX_ADD_CELLS)
]


class HelperLeftAddRead(BaseModel):
    """남은 것 줄에서 사람이 고칠 수 있는 더할 수 한 칸 (예: 라벨마다 새 문장 수)."""

    model_config = ConfigDict(from_attributes=True)

    # 칸 열쇠 (AI로 고치기의 adds에 보낸다)
    key: str

    # 칸 이름 · 지금 수 · 계획한 더할 수 · 상한
    name: str
    now: int
    add: int
    max: int


class HelperLeftItemRead(BaseModel):
    """에이전트가 끝난 뒤 남은 것 한 줄 (지금 진단으로 센다)."""

    # 검사 열쇠 (AI로 고치기에 보낸다)
    key: str

    # 검사 이름 · 값 · 단위 · 작은 글
    name: str
    value: str
    unit: str
    sub: str

    # 등급 (warn · bad)
    grade: str

    # 묶음: ai(AI로 고칠 수 있음) · direct(직접 권장, 고를 수는 있다) · blocked(AI로 못 고침)
    group: Literal["ai", "direct", "blocked"]

    # AI로 고치면 하는 일 (blocked면 빈 글)
    how: str

    # 어림 비용: LLM 토큰 · 판정 모델 호출
    tokens: int
    decision_model: int

    # AI로 못 고칠 때 할 일 (blocked만)
    action: str

    # → 로 갈 곳을 모듈 화면이 정하는 대상 · 문제 거르기 (모듈마다 뜻이 다르다. 없으면 빈 글)
    view_target: str
    view_problem: str

    # 사람이 고칠 수 있는 더할 수 칸들과 그 표의 작은 글 (없으면 빈 목록)
    adds: list[HelperLeftAddRead]
    adds_note: str


class HelperLeftRead(BaseModel):
    """남은 것 목록. 에이전트 실행이 없으면 빈 목록."""

    items: list[HelperLeftItemRead]


class HelperFixCreate(BaseModel):
    """AI로 고치기: 고른 검사 열쇠들 (남은 것의 ai · direct 줄)과 사람이 고친 더할 수."""

    keys: list[str] = Field(min_length=1, max_length=MAX_FIX_KEYS)

    # 검사마다 {칸 열쇠: 더할 수} (남은 것 줄의 adds를 고친 값). 주지 않으면 모듈의 계획대로.
    adds: dict[str, FixAdds] = Field(default_factory=dict, max_length=MAX_FIX_KEYS)


# ---------- 내보낸 파일 ----------


class ExportRead(BaseModel):
    """내보내기 한 번 (내려받기는 /api/v1/exports/{id}/file)."""

    model_config = ConfigDict(from_attributes=True)

    id: int

    # 만든 모듈
    module: str

    # 데이터셋 번호
    dataset_id: int

    # 모듈이 정한 형식 이름
    format: str

    # 모듈이 받은 선택
    options: dict[str, Any]

    # queued · running · done · failed
    status: ExportStatus

    # 내려받을 때의 파일 이름
    file_name: str

    # 파일 크기(바이트). 만들기 전에는 null.
    size_bytes: int | None

    # 모듈만의 결과 (질의 · 판정 수 …)
    result: dict[str, Any]

    # 만드는 작업 번호 (진행률은 /api/v1/jobs/{job_id})
    job_id: int | None

    # 실패 이유
    error: str | None

    created_at: datetime
    finished_at: datetime | None

    # 파일을 지운 시각 (보관 기간이 지남)
    deleted_at: datetime | None


# ---------- 모델 목록 (/api/v1/models) ----------

# 정리 한 번에 고르는 열쇠 하나의 길이 상한 (storage 안 경로를 담는다)
CLEANUP_KEY_MAX_LENGTH = 1024

# 정리 한 번에 받는 열쇠 수 상한
CLEANUP_MAX_KEYS = 500

# 버전을 로드할 장치 글자의 최대 길이 (버전 기록의 장치 칸과 같다)
LOAD_DEVICE_MAX_LENGTH = STATUS_MAX_LENGTH

# 예측할 문장 하나의 최대 글자 수 · 한 번에 받는 문장 수(serving과 모델 서버가 같은 값을 쓴다)
PREDICT_TEXT_MAX_LENGTH = 5_000
PREDICT_MAX_TEXTS = 64

# 검색 임베딩 버전으로 찾을 때 질의마다 돌려줄 위 문서 수(기본 · 상한, serving과 모델 서버가 같은 값을 쓴다)
SEARCH_TOP_DEFAULT = 10
SEARCH_TOP_MAX = 100


class ModelUseRead(BaseModel):
    """모델을 쓰는 곳 하나."""

    # 모듈 이름(예: classification). 모든 모듈이 같이 쓰는 연결이면 null
    module: str | None

    # 쓰는 일: 학습한 버전 · 학습 베이스 · 길이 세기
    role: str


class ModelEntryRead(BaseModel):
    """목록의 한 줄: 모델 하나(학습한 모델은 데이터셋 하나)."""

    # 줄 열쇠: trained:<데이터셋> · base:<저장소> · tokenizer:<폴더>
    key: str

    # 출처: trained(학습한 모델) · base(학습 베이스 모델) · tokenizer. 시스템 모델은 설정 › 시스템 모델에서 본다
    source: Literal["trained", "base", "tokenizer"]

    # 보일 이름: 데이터셋 이름 · 허깅페이스 저장소
    name: str

    # 학습한 모델의 모듈 · 데이터셋. 아니면 null
    module: str | None
    dataset_id: int | None

    # 쓰는 곳
    uses: list[ModelUseRead]

    # 이 PC(storage)에서 차지하는 크기(바이트)
    size_bytes: int

    # 마지막으로 바뀐 때. 모르면 null
    last_at: datetime | None

    # 학습한 모델: 버전 수 · 가장 좋은 버전 · 그 점수 · 학습이 도는지
    versions: int
    best_number: int | None
    best_score: float | None
    running: bool

    # 베이스 모델 · 토크나이저: 상태(ready) · 저장소 · 커밋 · 폴더 · 파일 수 · 크기
    state: str
    repo: str | None
    revision: str | None
    folder: str | None
    file_count: int
    total_bytes: int


class ModelCatalogRead(BaseModel):
    """모델 목록과 합계."""

    entries: list[ModelEntryRead]

    # 모두 더한 크기 · storage 디스크 여유 · 정리하면 비울 수 있는 크기(바이트)
    total_bytes: int
    free_bytes: int
    cleanable_bytes: int


class BaseModelRead(BaseModel):
    """학습 베이스 모델 하나(기본 kcbert-large · 허깅페이스에서 받은 모델)."""

    model_config = ConfigDict(from_attributes=True)

    # 이름(허깅페이스 저장소) · 출처(default · hub) · 이 PC에 파일이 있는지 · 받은 커밋
    name: str
    source: str
    ready: bool
    revision: str

    # 가중치 파일 크기(바이트) · 모델 종류 · 층 수 · 숨은 크기 · 받는 가장 긴 입력(토큰)
    weight_bytes: int
    model_type: str
    layers: int
    hidden: int
    max_tokens: int


class BaseModelCreate(BaseModel):
    """베이스 모델 받기 · 살피기 입력: 허깅페이스 저장소 이름."""

    model_config = ConfigDict(str_strip_whitespace=True)

    # 저장소 이름(소유자/이름)
    name: str = Field(min_length=3, max_length=MODEL_NAME_MAX_LENGTH)


class RepoFileRead(BaseModel):
    """받을 파일 하나."""

    path: str
    size: int


class RepoPlanRead(BaseModel):
    """받기 전에 본 저장소: 버전 · 모양 · 받을 파일과 크기."""

    name: str
    revision: str
    model_type: str
    layers: int
    hidden: int
    max_tokens: int
    files: list[RepoFileRead]
    total_bytes: int


class BaseDownloadRead(BaseModel):
    """넣은 받기 작업."""

    name: str
    job_id: int


class BoardValueRead(BaseModel):
    """리더보드 지표 하나(모듈이 정한 이름 · 값)."""

    # 지표 이름(열 이름, 예: Accuracy · F1) · 평가셋 값
    name: str
    value: float


class LossCurveRead(BaseModel):
    """에폭마다 손실(첫 폴드): 학습 · 검증. 검증 손실이 가장 낮은 에폭에서 멈춘다."""

    train: list[float]
    valid: list[float]

    # 검증 손실이 가장 낮았던 에폭(1부터). 모르면 None
    best_epoch: int | None


class TrainedVersionRead(BaseModel):
    """학습한 모델의 버전 하나."""

    # 버전 번호(#n)와 상태
    number: int
    status: str

    # 바탕 모델 · 장치
    base_model: str
    device: str

    # 평가셋 점수(모듈의 주 지표) · 가장 좋은 버전인지 · 학습 에이전트의 결정(유지 · 되돌림)
    score: float | None
    is_best: bool
    kept: bool | None

    # 학습에 쓴 줄 수 · 평가셋 줄 수
    train_count: int
    eval_count: int

    # 학습 설정(학습률 · 에폭 · 배치 · 최대 길이 · 폴드 …)과 걸린 초 · 장치의 최대 메모리(바이트)
    settings: dict[str, Any]
    seconds: float | None
    peak_bytes: int | None

    # 리더보드 지표(모듈이 정한 차례). 다 학습하지 못했으면 빈 목록
    board: list[BoardValueRead]

    # 에폭마다 손실(리더보드의 그림). 모듈이 적지 않았으면 None
    curve: LossCurveRead | None

    # 학습 · 평가 데이터 지문. 같으면 같은 데이터로 학습한 버전이다. 모르면 None
    data_key: str | None

    # 파일 크기(바이트). 파일을 지웠으면 0 · 파일이 있는지
    size_bytes: int
    has_files: bool

    # 만든 실행 번호
    run_id: int | None

    created_at: datetime
    finished_at: datetime | None


class TrainedLineRead(BaseModel):
    """데이터셋 하나의 버전 줄."""

    dataset_id: int
    dataset_name: str
    module: str

    # 버전들, 새것부터
    versions: list[TrainedVersionRead]

    # 체크포인트를 남길 버전 수(이 데이터셋에 정한 수, 없으면 지난번 값) · 고를 수 있는 범위
    keep_files: int
    keep_files_range: list[int]


class KeepVersionRead(BaseModel):
    """남길 수를 바꿀 때 보이는 버전 하나."""

    # 버전 번호 · 평가셋 점수(모듈의 주 지표) · 가장 좋은 버전인지
    number: int
    score: float | None
    is_best: bool

    # 체크포인트 크기(바이트)
    size_bytes: int


class KeepPlanRead(BaseModel):
    """남길 체크포인트 수를 count로 두면 남는 것 · 지우는 것."""

    dataset_id: int

    # 볼 수 · 지금 정해 둔 수 · 고를 수 있는 범위
    count: int
    saved: int
    keep_files_range: list[int]

    # 체크포인트가 남는 버전(남기는 차례) · 수 밖이지만 로드되어 남기는 버전 · 지우는 버전(새것부터)
    keep: list[KeepVersionRead]
    held: list[KeepVersionRead]
    remove: list[KeepVersionRead]

    # 지우면 비우는 바이트
    freed_bytes: int

    # 학습이 기다리거나 도는 중이라 학습이 끝날 때 지우는지
    deferred: bool


class KeepUpdate(BaseModel):
    """남길 체크포인트 수 바꾸기."""

    # 남길 버전 수. 범위 밖이면 422
    keep_files: int


class KeepResultRead(BaseModel):
    """남길 체크포인트 수를 바꾼 결과."""

    count: int

    # 체크포인트를 지운 버전 번호 · 비운 바이트
    removed: list[int]
    freed_bytes: int

    # 학습이 끝날 때 지우는지
    deferred: bool


class CleanupItemRead(BaseModel):
    """정리할 수 있는 것 하나."""

    # 열쇠: version:<모델 번호> · folder:<storage 안 경로> · part:<storage 안 경로>
    key: str
    name: str
    why: str
    size_bytes: int


class CleanupGroupRead(BaseModel):
    """까닭이 같은 정리 묶음."""

    # versions · folders · parts
    key: str
    title: str
    items: list[CleanupItemRead]


class ProtectedModelRead(BaseModel):
    """지우지 않는 것 하나."""

    name: str
    why: str


class CleanupPlanRead(BaseModel):
    """정리할 수 있는 것과 지우지 않는 것."""

    groups: list[CleanupGroupRead]
    protected: list[ProtectedModelRead]

    # 모두 더한 크기(바이트)
    total_bytes: int


class CleanupCreate(BaseModel):
    """정리 입력: 지울 것의 열쇠들."""

    model_config = ConfigDict(str_strip_whitespace=True)

    # 지울 것의 열쇠(정리 계획의 key). 그사이 정리할 것이 아니게 된 열쇠는 건너뛴다.
    keys: list[Annotated[str, Field(min_length=1, max_length=CLEANUP_KEY_MAX_LENGTH)]] = Field(
        min_length=1, max_length=CLEANUP_MAX_KEYS
    )


class CleanupResultRead(BaseModel):
    """정리한 결과."""

    # 지운 것 수 · 비운 크기(바이트) · 건너뛴 수
    removed: int
    freed_bytes: int
    skipped: int


class ModelRemovedRead(BaseModel):
    """모델 하나를 지운 결과."""

    # 비운 크기(바이트)
    freed_bytes: int


class ModelSettingsRead(BaseModel):
    """학습한 모델 파일의 설정(지난번에 정한 남길 체크포인트 수: 아직 정하지 않은 데이터셋이 쓴다)."""

    # 체크포인트를 남길 버전 수(점수 높은 버전부터) · 고를 수 있는 범위
    keep_files: int
    min_keep_files: int
    max_keep_files: int


class ModelSettingsUpdate(BaseModel):
    """학습한 모델 파일의 설정 바꾸기."""

    # 아직 정하지 않은 데이터셋이 쓸 남길 체크포인트 수. 범위 밖이면 422
    keep_files: int


class DeviceRead(BaseModel):
    """이 PC의 장치 하나(버전을 로드할 곳)."""

    # 장치 글자(cuda:0 · mps · cpu) · 사람이 읽는 이름 · 자세한 이름
    key: str
    label: str
    name: str

    # GPU인지 · 전체 · 여유 메모리(바이트, 모르면 None)
    is_gpu: bool
    total_bytes: int | None
    free_bytes: int | None


class EmbeddedRowRead(BaseModel):
    """설정 › 시스템 모델의 내장 모델 한 줄."""

    # 열쇠(bge-m3 · d1-2b) · 보일 이름 · 역할 · 받을 크기(바이트)
    key: str
    name: str
    role: ConnectionRole
    total_bytes: int

    # 라이선스의 제한 태그 · 그 내용. 제한이 없으면 ''
    license_tag: str
    license_note: str

    # 상태: none · downloading · ready, 로드했으면 starting · loading · ok · failed · stopped · no_supervisor
    state: str

    # 까닭 (실패 까닭 · 로그 파일). 없으면 ''
    detail: str

    # 로드한 장치 글자(mps · cuda:0 · cpu). 로드하지 않았으면 null
    device: str | None

    # 받는 중: 단계(packages · downloading) · 받은 바이트
    phase: str | None
    done_bytes: int

    # 파일은 있는데 패키지가 없는지
    needs_packages: bool


class EmbeddedDownloadRead(BaseModel):
    """받기 작업을 넣은 결과."""

    # 내장 모델 열쇠 · 작업 번호
    key: str
    job_id: int


class LoadCreate(BaseModel):
    """버전 · 내장 모델 로드 입력."""

    model_config = ConfigDict(str_strip_whitespace=True)

    # 로드할 장치 (PyTorch 장치 글자): cuda:0 · mps · cpu
    device: str = Field(min_length=1, max_length=LOAD_DEVICE_MAX_LENGTH)


class LoadedRead(BaseModel):
    """로드한 버전 하나와 지금 단계."""

    # 버전 기록 번호(모든 데이터셋에서 하나) · 데이터셋 · 버전 번호 · 모듈 · 베이스 모델 · 점수
    model_id: int
    dataset_id: int
    dataset_name: str
    number: int
    module: str
    base_model: str
    score: float | None

    # 로드한 장치 · 포트 · 로드한 시각
    device: str
    port: int
    created_at: datetime

    # 단계: starting · loading · ok · failed · stopped · no_supervisor, 화면 글 · 까닭이나 장치 글
    phase: str
    phase_text: str
    detail: str

    # 장치 메모리(바이트) · 불러온 초. 모르면 None
    memory_bytes: int | None
    load_seconds: float | None


class LoadedListRead(BaseModel):
    """로드한 버전 목록(로드한 순서)."""

    # 로드한 버전들 · 로드할 수 있는 최대 수
    items: list[LoadedRead]
    max_loaded: int


class ServerSpecRead(BaseModel):
    """관리 프로세스가 띄울 버전 서버 하나."""

    # 로드한 번호 · 포트 · 장치 · 모델 폴더(절대 경로) · 최대 토큰 길이 · 화면에 보일 이름
    loaded_id: int
    port: int
    device: str
    folder: str
    max_len: int
    name: str


class UnloadedRead(BaseModel):
    """버전 언로드 결과."""

    # 로드되어 있었는지(False면 이미 언로드되어 있었음)
    unloaded: bool


class PredictCreate(BaseModel):
    """로드한 버전으로 예측하기 입력."""

    # 문장들. 앞뒤 공백은 그대로 둔다(학습한 글과 같게).
    texts: list[Annotated[str, Field(min_length=1, max_length=PREDICT_TEXT_MAX_LENGTH)]] = Field(
        min_length=1, max_length=PREDICT_MAX_TEXTS
    )


class PredictLabelRead(BaseModel):
    """라벨 하나의 logit · 확률."""

    # 라벨 이름 · logit · 확률(softmax)
    name: str
    logit: float
    prob: float


class PredictRowRead(BaseModel):
    """문장 하나의 예측."""

    # 넣은 문장 · 토큰(특수 토큰 포함, 잘린 뒤) · 잘린 토큰 수
    text: str
    tokens: list[str]
    cut: int

    # 라벨마다 logit · 확률(확률이 높은 것부터, 맨 앞이 예측)
    labels: list[PredictLabelRead]


class PredictRead(BaseModel):
    """예측 한 번의 결과."""

    # 문장마다 예측 · 모델 서버의 계산 시간(밀리초) · 학습 때의 최대 토큰 길이
    rows: list[PredictRowRead]
    ms: float
    max_len: int


class GraphVersionRead(TrainedVersionRead):
    """그래프의 버전 하나: 버전 자세히에 버전 번호 · 부모 · 데이터셋을 더한 것."""

    # 버전 번호(모든 데이터셋에서 하나) · 가중치를 이어받은 부모 버전 번호(처음부터면 None)
    id: int
    parent_id: int | None

    # 데이터셋 번호 · 이름 · 모듈
    dataset_id: int
    dataset_name: str
    module: str


class GraphRootRead(BaseModel):
    """베이스 모델(나무) 하나."""

    # 바탕 모델 이름
    name: str

    # 출처: default(기본 kcbert-large) · other(허깅페이스에서 받은 모델)
    source: Literal["default", "other"]


class GraphRead(BaseModel):
    """버전 그래프."""

    # 베이스 모델들(가장 먼저 쓴 것부터) · 버전들(만든 차례대로)
    roots: list[GraphRootRead]
    versions: list[GraphVersionRead]

    # 학습이 기다리거나 도는 데이터셋(그 버전들은 바꾸거나 지우지 않는다)
    busy_dataset_ids: list[int]


# ---------- 학습 (분류 · 검색이 함께 쓴다) ----------


class DeviceFitRead(BaseModel):
    """학습에 쓸 수 있는 장치 하나와 맞음."""

    # 장치 글자 · 보이는 이름 · 자세한 이름
    key: str
    label: str
    name: str

    # 맞음: fits(들어감) · tight(빠듯) · no(안 들어감) · slow(CPU라 느림)
    fit: Literal["fits", "tight", "no", "slow"]

    # 필요한 메모리 · 여유 메모리(바이트). 모르면 null
    need_bytes: int
    free_bytes: int | None

    # 모델 하나 학습의 어림(초)
    seconds: int

    # 학습 에이전트가 고른 장치인지
    recommended: bool


class TrainingProgressRead(BaseModel):
    """도는 학습의 작업 진행."""

    # 작업 상태 · 단계 이름(예: '학습 #3') · 단계 시작 시각
    status: str
    phase: str | None
    phase_started_at: str | None

    # 진행: 한 걸음 · 전체 걸음
    done: int | None
    total: int | None

    # 시작할 때 고른 것 (장치 · 방식 · 시간)
    params: dict[str, Any]

    # 작업이 시작한 시각
    started_at: str | None


# ---------- 분할 (분류 · 검색이 같은 모양을 쓴다) ----------

# 나누기 한 번에 나눌 분할 수 상한 (system/splits.MAX_OUTPUTS와 같은 값)
MAX_SPLIT_OUTPUTS = 8

# 나누기의 수 상한 (항목 수보다 클 수 없다는 뜻의 넉넉한 끝)
MAX_SPLIT_COUNT = 10_000_000

# 단위 열쇠의 최대 길이
SPLIT_KEY_MAX_LENGTH = 200

# 랜덤 시드의 끝 (32비트 정수)
MAX_SPLIT_SEED = 2**31 - 1


class SplitRead(BaseModel):
    """분할 하나와 그 항목 수."""

    # 분할 번호 · 이름 · 보이는 차례 · 출처 글
    id: int
    name: str
    position: int
    note: str

    # 휴지통 밖 항목 수와 비율(%)
    count: int
    share: float


class SplitCreate(BaseModel):
    """빈 분할 만들기 입력."""

    model_config = ConfigDict(str_strip_whitespace=True)

    # 이름 (데이터셋 안에서 겹치지 않게)
    name: str = Field(min_length=1, max_length=SPLIT_NAME_MAX_LENGTH)


class SplitUpdate(BaseModel):
    """분할 이름 바꾸기 입력."""

    model_config = ConfigDict(str_strip_whitespace=True)

    # 새 이름
    name: str = Field(min_length=1, max_length=SPLIT_NAME_MAX_LENGTH)


class SplitOutputCreate(BaseModel):
    """나누기에서 항목을 받을 분할 하나: 있는 분할(split_id) 또는 새 분할(name), 비율(share %) 또는 수(count).

    비율 · 수가 둘 다 없으면 나머지를 받는다(분할에서 떼기는 원래 분할이 나머지를 가진다).
    """

    model_config = ConfigDict(str_strip_whitespace=True)

    # 있는 분할 번호
    split_id: int | None = None

    # 새 분할 이름
    name: str | None = Field(default=None, min_length=1, max_length=SPLIT_NAME_MAX_LENGTH)

    # 비율 (%) · 개수 (라벨별 개수면 라벨마다)
    share: float | None = Field(default=None, gt=0, le=100)
    count: int | None = Field(default=None, ge=0, le=MAX_SPLIT_COUNT)


class SplitRequestCreate(BaseModel):
    """나누기 입력: 대상 · 받을 분할들 · 단위 · 방법 · 시드. 미리 보기와 적용이 같은 입력을 쓴다."""

    model_config = ConfigDict(str_strip_whitespace=True)

    # all: 모두 다시 · from: 분할 하나에서 떼기 · unassigned: 분할 없는 항목만
    target: Literal["all", "from", "unassigned"]

    # from: 뗄 분할 번호
    source_split_id: int | None = None

    # 받을 분할들
    outputs: list[SplitOutputCreate] = Field(min_length=1, max_length=MAX_SPLIT_OUTPUTS)

    # 단위 (모듈이 정한 열쇠: 분류 record · group, 검색 query · group · answer · origin)
    unit: str = Field(min_length=1, max_length=SPLIT_KEY_MAX_LENGTH)

    # 방법: random 라벨 상관없이 · label_share 라벨별 비율 · label_count 라벨별 개수(라벨이 있는 모듈만)
    method: Literal["random", "label_share", "label_count"] = "random"

    # 랜덤 시드 (같은 시드 = 같은 결과)
    seed: int = Field(default=42, ge=0, le=MAX_SPLIT_SEED)

    # AI가 만든 항목: keep 그대로 둠(기본, 만든 글이 나뉜 분할로 새지 않게) · split 함께 나눔
    synthetic: Literal["keep", "split"] = "keep"


class SplitBreakdownRowRead(BaseModel):
    """나눠 보기 표의 한 줄 (분류는 라벨, 검색은 출처): 분할 열쇠('s<번호>' · 'n<차례>' 새 분할 · 'none')마다 수."""

    # 줄 이름
    name: str

    # 지금 수
    counts: dict[str, int]

    # 나누기 뒤의 수 (미리 보기에서만)
    after: dict[str, int] | None = None


class SplitBreakdownRead(BaseModel):
    """분할마다 나눠 보기 표."""

    # 줄의 뜻 (라벨 · 출처)
    title: str

    # 줄들
    rows: list[SplitBreakdownRowRead]


class SplitLogRead(BaseModel):
    """분할을 바꾼 기록 하나."""

    # 번호 · 종류
    id: int
    kind: str

    # 보이는 요약 (분할마다 전 → 후 · 고른 값 · 옮긴 수)
    summary: dict[str, Any]

    # 옮긴 항목 수
    moved: int

    # 지금 되돌릴 수 있는지 (가장 최근의 옮긴 일만)
    undoable: bool

    # 되돌린 시각 · 한 시각
    undone_at: datetime | None
    created_at: datetime


class SplitUnitRead(BaseModel):
    """고를 수 있는 단위 하나."""

    # 열쇠와 이름 · 설명
    key: str
    name: str
    hint: str


class SplitsRead(BaseModel):
    """데이터셋의 분할 요약: 분할 카드 · 나눠 보기 표 · 누수 · 기록 · 나누기에서 고를 것."""

    # 휴지통 밖 항목 수 · 분할 없는 항목 수
    total: int
    unassigned: int

    # 분할들 (보이는 차례)
    splits: list[SplitRead]

    # 누수: 분할 둘 이상에 걸친 묶음 수와 그 묶음의 항목 수 (분할 없는 항목은 세지 않음)
    leak_groups: int
    leak_items: int

    # 등급: 누수가 있으면 warn
    grade: str

    # 나눠 보기 표
    breakdown: SplitBreakdownRead

    # 가장 최근 기록들 (새것 먼저)
    logs: list[SplitLogRead]

    # 나누기에서 고를 단위 · 기본 단위 · 방법
    units: list[SplitUnitRead]
    default_unit: str
    methods: list[str]

    # AI가 만든 항목 수 (나누기의 'AI가 만든 항목' 줄에 보인다)
    synthetic: int

    # 규칙으로 새 항목의 분할을 정할 때 test 비율(%, 나머지는 train)
    eval_share: int


class SplitPreviewColumnRead(BaseModel):
    """미리 보기의 분할 하나: 전 → 후."""

    # 열쇠('s<번호>' · 'n<차례>' · 'none') · 이름 · 새로 만드는지
    key: str
    name: str
    is_new: bool

    # 전 · 후 항목 수
    before: int
    after: int


class SplitPreviewRead(BaseModel):
    """나누기 미리 보기 (적용 전)."""

    # 분할마다 전 → 후 (새 분할 · 분할 없음 포함)
    columns: list[SplitPreviewColumnRead]

    # 옮길 항목 수 · 나눈 단위 수
    moved: int
    units: int

    # 누수 묶음 수: 지금 · 나누기 뒤
    leaks_before: int
    leaks_after: int

    # 단위를 바꾸면 나누기 뒤 누수 묶음 수 (단위 열쇠마다, 고를 때 옆에 보인다)
    unit_leaks: dict[str, int]

    # 나눠 보기 표 (counts = 전, after = 후)
    breakdown: SplitBreakdownRead


# 학습에 쓸 분할 줄 수의 상한 (분할 상한 + 분할 없는 항목 한 줄)
MAX_TRAINING_SPLITS = MAX_SPLITS + 1

# 학습에 쓸 분할 줄 하나의 글 '분할 번호:자리'. 0은 분할 없는 항목, 자리는 train · dev · eval · none(안 씀)
SPLIT_ROLE_PATTERN = r"^\d{1,18}:(train|dev|eval|none)$"
SplitRoleText = Annotated[str, Field(pattern=SPLIT_ROLE_PATTERN, max_length=40)]


class TrainingSplitRead(BaseModel):
    """학습 준비 카드의 분할 줄: 분할마다 이번 학습에서 쓰는 자리."""

    # 분할 번호(분할 없는 항목은 null) · 이름
    id: int | None
    name: str

    # 학습에 쓸 수 있는 항목 수(분류: 라벨 있는 학습에 쓰는 문장, 검색: 정답이 있는 학습에 쓰는 질의)
    count: int

    # 이번 학습의 자리: 학습 · 검증(검색만) · 평가 · 안 씀
    role: TrainingRole


# ---------- 모델 평가 (분류 · 검색이 같은 모양을 쓴다) ----------

# 한 번에 고를 수 있는 칸 수 (버전 × 대상)
MAX_MODEL_EVAL_CELLS = 200

# 표 줄 · 열 열쇠의 최대 길이 ('v12' · 'base:BAAI/bge-m3' · 'split:31' · 'data:7:split:31')
MODEL_EVAL_KEY_MAX_LENGTH = 300

# 데이터셋 밖 대상 열쇠: 'data:<데이터셋 번호>:split:<분할 번호>'
MODEL_EVAL_OUT_TARGET_PATTERN = r"^data:\d{1,18}:split:\d{1,18}$"


class ModelEvalMetricRead(BaseModel):
    """평가 표에서 고를 지표 하나 (모듈이 정한다: 검색 nDCG@10 · Recall@10 · MRR@10 · 1위, 분류 Accuracy · P · R · F1)."""

    key: str
    name: str


class ModelEvalRowRead(BaseModel):
    """평가 표의 줄 하나: 버전(또는 베이스 모델을 학습 없이)."""

    # 줄 열쇠 ('v<번호>' · 'base:<베이스 모델>') · 버전 번호(베이스면 null) · 베이스 모델 이름
    key: str
    number: int | None
    base_model: str

    # 둘째 줄 (설정 값 · '학습 안 함')
    sub: str

    # 잴 수 있는지 · 못 재는 까닭 (파일 없음 · 베이스 모델을 받지 않음)
    ready: bool
    blocked: str | None

    # 학습 때 평가 자리에 둔 분할 이름들 · 그때의 리더보드 지표 (평가 표가 '학습 때'로 견준다)
    trained_eval: list[str]
    trained_metrics: dict[str, float]


class ModelEvalColumnRead(BaseModel):
    """평가 표의 열 하나: 대상(데이터셋 안의 분할 · 다른 데이터셋의 분할)."""

    # 대상 열쇠 ('split:<번호>' · 'data:<데이터셋>:split:<번호>') · 이름 · 묶음(in 데이터셋 안 · out 데이터셋 밖)
    key: str
    name: str
    group: Literal["in", "out"]

    # 대상의 데이터셋 · 분할 (지운 대상이면 null)
    dataset_id: int | None
    dataset_name: str | None
    split_id: int | None

    # 잴 항목 수 (분류 라벨 있는 문장 · 검색 정답이 있는 질의) · 코퍼스 문서 수(검색)
    items: int
    documents: int | None

    # 표에서 뺄 수 있는지 (데이터셋 밖 열만) · 대상이 없어졌는지
    removable: bool
    missing: bool


class ModelEvalCellRead(BaseModel):
    """평가 표의 칸 하나 (줄 × 열)."""

    row: str
    column: str

    # done 잼 · skipped 잴 것 없음 · queued 대기 · running 재는 중 · failed 실패 · stopped 멈춤
    status: Literal["done", "skipped", "queued", "running", "failed", "stopped"]

    # 지표 (열쇠 → 값, 가장 최근에 잰 것) · 점수 · 평가 번호 · 까닭
    metrics: dict[str, float]
    score_id: int | None
    eval_id: int | None
    error: str | None

    # 재는 중이면 단계 · 한 수 · 전체
    phase: str | None = None
    done: int | None = None
    total: int | None = None


class ModelEvalRunRead(BaseModel):
    """기다리거나 도는 평가 한 번 (표 아래 진행 줄)."""

    id: int
    row: str
    device: str
    status: Literal["queued", "running", "done", "failed", "stopped"]
    targets: list[str]
    current: str | None
    phase: str | None
    done: int | None
    total: int | None
    error: str | None
    created_at: datetime


class ModelEvalBoardRead(BaseModel):
    """모델 모드 평가 탭: 줄(버전 + 베이스) × 열(대상) 표와 진행."""

    metrics: list[ModelEvalMetricRead]
    rows: list[ModelEvalRowRead]
    columns: list[ModelEvalColumnRead]
    cells: list[ModelEvalCellRead]
    runs: list[ModelEvalRunRead]

    # 데이터셋 밖 열을 더할 수 있는지 (검색만: 분류는 머리가 이 데이터셋 라벨에 고정)
    can_add_out: bool


class ModelEvalCellCreate(BaseModel):
    """잴 칸 하나 (줄 열쇠 · 열 열쇠)."""

    row: str = Field(min_length=1, max_length=MODEL_EVAL_KEY_MAX_LENGTH)
    column: str = Field(min_length=1, max_length=MODEL_EVAL_KEY_MAX_LENGTH)


class ModelEvalPlanCreate(BaseModel):
    """평가 어림 입력: 고른 칸들."""

    cells: list[ModelEvalCellCreate] = Field(min_length=1, max_length=MAX_MODEL_EVAL_CELLS)


class ModelEvalCreate(ModelEvalPlanCreate):
    """평가 시작 입력: 고른 칸들 · 로드할 곳."""

    model_config = ConfigDict(str_strip_whitespace=True)

    # 로드할 곳 (PyTorch 장치 글자: cuda:0 · mps · cpu)
    device: str = Field(min_length=1, max_length=STATUS_MAX_LENGTH)


class ModelEvalPlanRead(BaseModel):
    """평가 어림: 줄마다 평가 한 번 · 대상 수 · 잴 항목 수 · 장치마다 맞음 · 시간."""

    # 평가 수(줄 수) · 대상 수(열) · 잴 항목 수
    evals: int
    targets: int
    items: int

    # 장치마다 맞음 (필요 메모리는 가장 큰 모델 · 시간은 모든 평가의 합)
    devices: list[DeviceFitRead]

    # 시작할 수 없는 까닭 (없으면 null)
    blocked: str | None


class ModelEvalColumnCreate(BaseModel):
    """평가 표에 데이터셋 밖 열 더하기 입력."""

    target: str = Field(pattern=MODEL_EVAL_OUT_TARGET_PATTERN, max_length=MODEL_EVAL_KEY_MAX_LENGTH)


class ModelEvalSplitOptionRead(BaseModel):
    """데이터셋 밖 열 후보의 분할 하나."""

    # 대상 열쇠 · 분할 이름 · 잴 항목 수 · 이미 표에 있는지
    target: str
    name: str
    items: int
    added: bool


class ModelEvalDatasetOptionRead(BaseModel):
    """데이터셋 밖 열 후보: 같은 모듈의 다른 데이터셋과 그 분할들."""

    dataset_id: int
    name: str
    documents: int
    splits: list[ModelEvalSplitOptionRead]


class ModelEvalValueRead(BaseModel):
    """평가 칸 자세히의 이름: 값 한 줄 (지표는 베이스와 견줌)."""

    name: str
    value: str
    base: str | None = None


class ModelEvalItemRead(BaseModel):
    """평가 칸 자세히의 항목 하나 (틀린 것 먼저): 질의 · 문장, 맞았는지, 주 값 · 견줄 값."""

    text: str
    ok: bool
    main: str
    sub: str | None = None


class ModelEvalScoreRead(BaseModel):
    """평가 칸 자세히 (곁 패널): 지표 · 사실 · 칸(정답 순위 · 라벨) · 항목."""

    score_id: int
    row: str
    column: str
    title: str
    status: Literal["done", "skipped"]
    error: str | None

    # 지표(베이스와 견줌) · 사실(잰 항목 · 문서 · 장치 · 시각)
    metrics: list[ModelEvalValueRead]
    facts: list[ModelEvalValueRead]

    # 칸: 검색 정답 순위(1 · 2~3 · 4~10 · 11~100 · 100 밖), 분류 라벨마다 틀림
    buckets: list[ModelEvalValueRead]

    # 항목 (틀린 것 먼저, 많으면 앞 MAX개) · 모든 항목 수
    items: list[ModelEvalItemRead]
    total_items: int
