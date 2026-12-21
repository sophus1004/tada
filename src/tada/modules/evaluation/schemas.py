"""평가 모듈 API의 입출력 모양: 데이터셋, 필드 맞춤 · 가져오기, 진단, 과제 · 실행 · 검토 결정, 분석, 채점기 검증,
에이전트, 내보내기."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from tada.modules.evaluation.models import AnalysisStatus, Question
from tada.modules.evaluation.rules import CheckKey, GradeKind, Who
from tada.system.models import DATASET_NAME_MAX_LENGTH
from tada.system.schemas import HelperRunRead, SourceCreate

# 원본 열 이름의 최대 길이
COLUMN_NAME_MAX_LENGTH = 500

# 필드 맞춤 짐작에 넘기는 열 이름의 최대 개수
MAPPING_COLUMNS_MAX = 1_000

# 사람 판정의 까닭 최대 길이
REASON_MAX_LENGTH = 1_000

# 한 번에 평가에서 빼거나 되살리는 과제의 최대 수
BULK_MAX_IDS = 1_000

# 가져올 것: 실행 기록 · 대조할 학습 데이터
ImportKind = Literal["runs", "reference"]

# 등급
Grade = Literal["good", "warn", "bad"]

# 목록의 상태 거르기: 평가에 쓰는 것 · 휴지통(평가에서 뺀 과제의 실행)
RunStatusFilter = Literal["active", "trash"]

# 목록의 출처 거르기: 원본 · 만든 실패 · 모두
RunSourceFilter = Literal["original", "synthetic", "all"]

# 문제 거르기: 검사 이름 · 문제 있음(any) · 문제 없음(none)
ProblemFilter = CheckKey | Literal["any", "none"]

# 판정한 쪽 (채점기 검증이 재는 채점기)
JudgeName = Literal["decision_model", "import"]

# 내보낼 파일 모양: 평가셋 · 단계 판정(판정 모델 모양) · 실행 판정 + 까닭(생성형 판정기 SFT) · 에이전트 SFT · 단계 쌍 DPO · 신뢰도 보고
ExportFormat = Literal[
    "eval_jsonl",
    "steps_jsonl",
    "judge_sft_jsonl",
    "agent_sft_jsonl",
    "agent_dpo_jsonl",
    "report_md",
]


# ---------- 데이터셋 ----------


class DatasetSummaryRead(BaseModel):
    """데이터셋 목록의 한 줄."""

    # 데이터셋 번호 · 이름 · 설명
    id: int
    name: str
    description: str | None

    # 평가에 쓰는 과제 수 · 원본 실행 수 · 사람 정답이 있는 실행 수
    task_count: int
    run_count: int
    judged_count: int

    # 문제(규칙 표시 · 판정 전)가 있는 실행 수 · 평가에서 뺀 과제 수
    problem_count: int
    trash_count: int

    # 채점기 ↔ 사람 일치 · 순서 뒤집힘 (다 만든 분석이 있을 때, 0~1)
    agreement: float | None = None
    order_flip: float | None = None

    # 가져오기가 대기 중이거나 실행 중인지
    importing: bool

    # 만든 시각 · 마지막으로 바뀐 시각
    created_at: datetime
    updated_at: datetime


class SettingsRead(BaseModel):
    """데이터셋 설정."""

    model_config = ConfigDict(from_attributes=True)

    # 사람에게 넘길 확률 범위 (채점기가 '예 · 성공'을 이 사이로 본 판정)
    handoff_low: float
    handoff_high: float


class SettingsUpdate(BaseModel):
    """데이터셋 설정 고치기."""

    # 사람에게 넘길 확률 범위 (0 ≤ low < high ≤ 1)
    handoff_low: float = Field(ge=0.0, le=1.0)
    handoff_high: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _ordered(self) -> "SettingsUpdate":
        if self.handoff_low >= self.handoff_high:
            raise ValueError("넘길 범위의 아래가 위보다 작아야 합니다.")
        return self


class DatasetRead(DatasetSummaryRead):
    """데이터셋 하나: 목록 줄 + 설정 · 대조할 학습 데이터 수 · 만든 실패 수."""

    settings: SettingsRead
    reference_count: int
    synthetic_count: int


# ---------- 필드 맞춤 · 가져오기 ----------


class FieldMappingRead(BaseModel):
    """열 이름으로 짐작한 필드 맞춤. 못 찾은 칸은 null."""

    # 가져올 것
    kind: ImportKind

    # 실행 메시지 목록 칸 (OpenAI messages · ShareGPT conversations)
    messages: str | None
    tools: str | None

    # 과제 글 · 과제 번호 · 실행 번호
    task: str | None
    task_key: str | None
    run_key: str | None

    # 사람 판정 · 틀린 단계 · 실패 유형 · 평가자 · 까닭
    outcome: str | None
    failed_step: str | None
    failure: str | None
    rater: str | None
    reason: str | None

    # 사용자 채점기의 점수 (성공 확률 0~1)
    judge_score: str | None

    # 대조할 학습 데이터의 글 칸
    text: str | None


class MappingSuggestCreate(BaseModel):
    """필드 맞춤 짐작 입력: 원본의 열 이름들."""

    columns: list[str] = Field(max_length=MAPPING_COLUMNS_MAX)


class FieldMappingCreate(BaseModel):
    """가져올 때 쓸 필드 맞춤. 실행 기록은 messages가, 학습 데이터는 text나 messages가 꼭 있어야 한다."""

    model_config = ConfigDict(str_strip_whitespace=True)

    # 가져올 것: runs(실행 기록) · reference(대조할 학습 데이터)
    kind: ImportKind = "runs"

    # 메시지 목록 칸 (실행 기록에서 꼭. 학습 데이터면 첫 사용자 말을 글로 쓴다)
    messages: str | None = Field(default=None, max_length=COLUMN_NAME_MAX_LENGTH)

    # 도구 정의 칸 (선택)
    tools: str | None = Field(default=None, max_length=COLUMN_NAME_MAX_LENGTH)

    # 과제 글 칸 (선택: 없으면 첫 사용자 말)
    task: str | None = Field(default=None, max_length=COLUMN_NAME_MAX_LENGTH)

    # 과제 번호 칸 (선택: 같은 번호의 실행을 한 과제로. 없으면 과제 글로 묶는다)
    task_key: str | None = Field(default=None, max_length=COLUMN_NAME_MAX_LENGTH)

    # 실행 번호 칸 (선택: 같은 번호의 줄을 한 실행으로 모으고 평가자마다 판정을 둔다)
    run_key: str | None = Field(default=None, max_length=COLUMN_NAME_MAX_LENGTH)

    # 사람 판정 칸 (선택: 성공 · 실패 · success · fail · 1 · 0 · true · false · 예 · 아니오)
    outcome: str | None = Field(default=None, max_length=COLUMN_NAME_MAX_LENGTH)

    # 틀린 단계 칸 (선택: 메시지 번호, 1부터)
    failed_step: str | None = Field(default=None, max_length=COLUMN_NAME_MAX_LENGTH)

    # 실패 유형 칸 (선택: 질문 이름이나 그 한국어 이름, 모르는 말이면 '그 밖')
    failure: str | None = Field(default=None, max_length=COLUMN_NAME_MAX_LENGTH)

    # 평가자 칸 (선택)
    rater: str | None = Field(default=None, max_length=COLUMN_NAME_MAX_LENGTH)

    # 까닭 칸 (선택)
    reason: str | None = Field(default=None, max_length=COLUMN_NAME_MAX_LENGTH)

    # 사용자 채점기 점수 칸 (선택: 성공 확률 0~1)
    judge_score: str | None = Field(default=None, max_length=COLUMN_NAME_MAX_LENGTH)

    # 학습 데이터 글 칸 (reference: text나 messages 가운데 하나)
    text: str | None = Field(default=None, max_length=COLUMN_NAME_MAX_LENGTH)

    @model_validator(mode="after")
    def _needs_columns(self) -> "FieldMappingCreate":
        is_missing = not self.messages if self.kind == "runs" else not (self.text or self.messages)
        if is_missing:
            raise ValueError("이 가져오기에 꼭 있어야 하는 칸을 골라 주세요.")
        return self

    def used_columns(self) -> set[str]:
        """맞춤에 쓴 열 이름들 (남는 열은 extra에 담는다)."""
        names = {
            self.messages,
            self.tools,
            self.task,
            self.task_key,
            self.run_key,
            self.outcome,
            self.failed_step,
            self.failure,
            self.rater,
            self.reason,
            self.judge_score,
            self.text,
        }
        return {name for name in names if name}


class ImportCreate(SourceCreate):
    """가져오기 시작 입력: 가져올 곳과 데이터셋, 필드 맞춤. dataset_id와 new_dataset_name 가운데 하나만 준다."""

    # 더할 기존 데이터셋 번호
    dataset_id: int | None = None

    # 새로 만들 데이터셋 이름
    new_dataset_name: str | None = Field(
        default=None, min_length=1, max_length=DATASET_NAME_MAX_LENGTH
    )

    # 필드 맞춤
    mapping: FieldMappingCreate


# ---------- 진단 ----------


class CheckRead(BaseModel):
    """진단의 검사 한 줄: 수 · 비율 · 등급과 등급 규칙, 누가 고치는지."""

    # 검사 이름 · 흐름 단계(1 시험지 · 2 채점) · 단위(task · run · type)
    key: CheckKey
    stage: int
    unit: Literal["task", "run", "type"]

    # 문제가 남은 수 (지표면 그 지표가 걸린 수: 갈린 판정 · 뒤집힌 판정 …)
    count: int

    # 비율의 분모 (지표면 잰 수)
    total: int

    # 비율 · 몫 · 지표 값 (0~1, 긴 답 편향은 %p 차이)
    rate: float

    # 사람이 '그대로 두기'로 둔 수
    kept: int = 0

    # 덧붙인 낱말 (실패 유형 쏠림의 가장 큰 유형 · 실패 예 부족의 유형들)
    detail: str = ""

    # 등급
    grade: Grade

    # 등급 매기는 방식과 경계 (화면의 ⓘ 등급 사다리)
    kind: GradeKind
    good_max: float
    warn_max: float

    # 고치는 쪽 · 과제 결정 · 채점기를 재는 지표인지
    who: list[Who]
    actions: list[str]
    metric: bool


class WaitingRead(BaseModel):
    """아직 재지 못한 검사 한 줄 (진단의 흐린 줄)."""

    key: CheckKey
    stage: int

    # 까닭 (분석 전 · 판정 모델 미연결 · 학습 데이터 없음 · 사람 판정 없음 · 평가자 한 명 …)
    reason: str


class OverviewRead(BaseModel):
    """데이터셋 진단: 수, 검사들, 흐름에서 지금 단계."""

    dataset_id: int

    # 평가에 쓰는 과제 · 원본 실행 · 사람 정답이 있는 실행 · 만든 실패 · 대조할 학습 데이터 · 뺀 과제
    tasks: int
    runs: int
    judged: int
    synthetic: int
    references: int
    trashed: int

    # 지표를 잰 채점기: decision_model(분석의 판정 모델 판정) · import(가져온 점수) · null(없음)과 그 이름
    judge: JudgeName | None
    judge_name: str | None

    # 사람 판정의 평가자 수
    raters: int

    # 잰 검사들 · 아직 재지 못한 검사들
    checks: list[CheckRead]
    waiting: list[WaitingRead]

    # 흐름에서 지금 단계: 1 시험지 · 2 채점 · 3 내보내기 (지표 검사는 세지 않는다)
    now_stage: int

    # 계산한 시각
    computed_at: datetime


# ---------- 과제 · 실행 · 검토 ----------


class MessageRead(BaseModel):
    """실행의 메시지 하나."""

    role: str
    content: str
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None


class VerdictRead(BaseModel):
    """판정 한 건."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    judge: str
    rater: str | None
    question: str
    step: int | None
    choice: str
    flipped: str | None
    probability: float | None
    reason: str | None
    created_at: datetime


class GoldRead(BaseModel):
    """지금 사람 정답 (가장 최근에 적은 사람 판정)."""

    # success · fail
    outcome: str

    # 틀린 단계 (메시지 자리, 0부터) · 실패 유형
    step: int | None
    failure: str | None

    # 평가자 · 까닭 · 적은 시각
    rater: str | None
    reason: str | None
    at: datetime


class SuggestRead(BaseModel):
    """채점기가 본 결과: 과제 성공 판정과 처음으로 '아니오'인 단계 (검토의 1번 결정이 이것을 적는다)."""

    # success · fail (판정이 없으면 null)
    outcome: str | None

    # 성공 확률 · 순서를 바꾸면 답이 뒤집혔는지
    probability: float | None
    flipped: bool

    # 처음으로 '아니오'인 단계와 질문 (없으면 null)
    step: int | None
    failure: str | None

    # 판정한 쪽 (decision_model · import · llm)
    judge: str | None


class StepProblemRead(BaseModel):
    """메시지 하나의 규칙 문제 (도구 호출 형식)."""

    turn: int | None
    text: str


class RunRead(BaseModel):
    """실행 한 건: 메시지 전체 · 과제 · 판정들 · 지금 정답 · 채점기 제안 · 남은 문제."""

    id: int
    dataset_id: int
    task_id: int
    task_text: str
    task_key: str | None
    run_key: str | None
    messages: list[MessageRead]
    tools: list[dict[str, Any]] | None
    source: str
    synthetic_of: int | None

    # 남은 문제 (검사 이름)
    problems: list[CheckKey]

    # 규칙 문제의 자리와 낱말
    step_problems: list[StepProblemRead]

    # 판정들 (되돌린 것은 빼고, 오래된 것부터)
    verdicts: list[VerdictRead]

    # 지금 사람 정답 · 평가자마다 정답 · 채점기 제안 · LLM 합의
    gold: GoldRead | None
    raters: list[GoldRead]
    suggest: SuggestRead | None
    llm: SuggestRead | None

    trashed: bool
    extra: dict[str, Any]
    created_at: datetime


class RunListItemRead(BaseModel):
    """실행 목록의 한 줄."""

    id: int
    task_id: int
    task_text: str
    steps: int
    answer_length: int
    source: str
    gold: str | None
    gold_step: int | None
    judge: str | None
    judge_probability: float | None
    problems: list[CheckKey]
    trashed: bool


class RunPageRead(BaseModel):
    """실행 목록 한 쪽."""

    items: list[RunListItemRead]
    total: int
    limit: int
    offset: int


class TaskRunRead(BaseModel):
    """과제의 실행 한 줄 (과제 보기)."""

    id: int
    source: str
    gold: str | None
    judge: str | None


class ContaminationRead(BaseModel):
    """과제가 겹친 학습 데이터 글."""

    reference_id: int
    text: str
    method: str
    coverage: float | None
    similarity: float | None


class PartnerRead(BaseModel):
    """같은 과제의 짝 (글이 같거나 뜻이 거의 같은 과제)."""

    task_id: int
    text: str
    similarity: float | None
    trashed: bool


class TaskRead(BaseModel):
    """과제 한 건: 글 · 실행들 · 겹친 학습 글 · 같은 과제 짝 · 남은 문제."""

    id: int
    dataset_id: int
    text: str
    task_key: str | None
    source: str
    trashed: bool
    kept: list[CheckKey]
    problems: list[CheckKey]
    runs: list[TaskRunRead]
    contamination: ContaminationRead | None
    partners: list[PartnerRead]


class ReviewQueueRead(BaseModel):
    """검토 큐: 한 검사의 문제가 남은 번호들(과제 검사면 과제 번호)과 전체 수."""

    check: CheckKey
    unit: Literal["task", "run"]
    ids: list[int]
    total: int


class VerdictCreate(BaseModel):
    """사람 판정 하나: 과제 성공 · 실패(틀린 단계 · 실패 유형) · 까닭."""

    model_config = ConfigDict(str_strip_whitespace=True)

    # success · fail
    outcome: Literal["success", "fail"]

    # 틀린 단계 (메시지 자리, 0부터. 실패면 꼭)
    step: int | None = Field(default=None, ge=0)

    # 실패 유형 (실패면 꼭)
    failure: Question | None = None

    # 까닭 (선택)
    reason: str | None = Field(default=None, max_length=REASON_MAX_LENGTH)

    # 어느 검사를 보고 한 결정인지 (선택)
    check: CheckKey | None = None

    @model_validator(mode="after")
    def _fail_needs_step(self) -> "VerdictCreate":
        is_fail_without_step = self.outcome == "fail" and (
            self.step is None or self.failure is None
        )
        if is_fail_without_step:
            raise ValueError("실패면 틀린 단계와 실패 유형을 골라 주세요.")
        if self.failure == Question.OUTCOME:
            raise ValueError("실패 유형으로 과제 성공은 고를 수 없습니다.")
        return self


class TaskDecisionCreate(BaseModel):
    """과제 결정 하나."""

    # 검사 이름 (겹친 과제 · 같은 과제)
    check: CheckKey

    # exclude(평가에서 빼기) · merge(같은 과제를 하나로) · keep(그대로 두기)
    action: Literal["exclude", "merge", "keep"]


class TaskBulkUpdate(BaseModel):
    """여러 과제를 평가에서 빼거나 되살린다."""

    ids: list[int] = Field(min_length=1, max_length=BULK_MAX_IDS)
    action: Literal["exclude", "restore"]


class ChangeRead(BaseModel):
    """결정 기록 한 줄."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    task_id: int | None
    run_id: int | None
    check_key: str | None
    action: str
    created_at: datetime
    undone_at: datetime | None


class ChangedRead(BaseModel):
    """여러 줄을 바꾼 결과 (실제로 바뀐 수)."""

    changed: int


class RunDecisionRead(BaseModel):
    """판정한 뒤의 실행과 결정 기록."""

    run: RunRead
    change: ChangeRead


class TaskDecisionRead(BaseModel):
    """결정한 뒤의 과제와 결정 기록."""

    task: TaskRead
    change: ChangeRead


# ---------- 분석 ----------


class AnalysisRead(BaseModel):
    """분석 한 번의 상태."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    dataset_id: int
    status: AnalysisStatus
    task_count: int
    run_count: int
    checks: dict[str, Any]
    job_id: int | None
    error: str | None
    created_at: datetime
    finished_at: datetime | None


class AnalysisStateRead(BaseModel):
    """분석 상태: 다 만든 것 · 도는 것 · 분석 이후 바뀌었는지."""

    done: AnalysisRead | None
    run: AnalysisRead | None
    outdated: bool


# ---------- 채점기 검증 ----------


class QuestionStatRead(BaseModel):
    """질문 하나의 채점기 성적."""

    question: Question

    # 채점기가 답한 수 · 사람 정답과 견준 수 · 일치 · 순서 뒤집힘 (견줄 것이 없으면 null)
    judged: int
    compared: int
    agreement: float | None
    flip_rate: float | None

    # 사람과 갈린 판정에서 가장 자주 나온 도구와 그 수
    top_tool: str | None
    top_tool_count: int


class ConfusionRead(BaseModel):
    """과제 성공의 혼동 표: 채점기 × 사람."""

    judge_success_human_success: int
    judge_success_human_fail: int
    judge_fail_human_success: int
    judge_fail_human_fail: int


class CalibrationBinRead(BaseModel):
    """보정 칸 하나: 채점기가 준 확률 범위의 판정 수 · 평균 확률 · 실제 맞은 몫."""

    low: float
    high: float
    count: int
    predicted: float
    actual: float


class CurvePointRead(BaseModel):
    """넘기기 곡선의 점: 확신 낮은 것부터 사람에게 넘긴 몫 → 남은 판정의 오류."""

    handoff: float
    error: float


class BandRead(BaseModel):
    """지금 넘길 범위로 넘기는 몫과 남은 판정의 오류."""

    low: float
    high: float
    handoff: float
    error: float
    count: int


class ValidationRead(BaseModel):
    """채점기 검증: 네 수 · 질문마다 · 혼동 표 · 보정 · 넘기기 곡선."""

    # 잰 채점기 (없으면 null: 분석 전이거나 가져온 점수가 없다)
    judge: JudgeName | None
    judge_name: str | None

    # 사람 정답과 견준 판정 수
    compared: int

    # 사람과 일치 · 순서 뒤집힘 · 보정 오차(ECE) · 사람끼리 일치 (잴 수 없으면 null)
    agreement: float | None
    flip_rate: float | None
    calibration_error: float | None
    rater_agreement: float | None

    questions: list[QuestionStatRead]
    confusion: ConfusionRead
    calibration: list[CalibrationBinRead]
    curve: list[CurvePointRead]
    band: BandRead | None


# ---------- LLM 에이전트 ----------


class HelperStateRead(BaseModel):
    """데이터셋의 에이전트 상태: 가장 최근 실행과 모든 줄을 되돌린 카드 번호들."""

    run: HelperRunRead | None
    undone_events: list[int]


class HelperUndo(BaseModel):
    """되돌리기 입력. event_id가 있으면 그 카드만, 없으면 실행 전체."""

    event_id: int | None = None


class HelperUndoRead(BaseModel):
    """되돌린 결과."""

    reverted: int
    skipped: int


class HelperPermission(BaseModel):
    """에이전트의 허락에 답한다(실패 만들기)."""

    approve: bool


# ---------- 내보내기 ----------


class ExportCreate(BaseModel):
    """내보내기 입력: 만들 파일 모양들."""

    formats: list[ExportFormat] = Field(min_length=1)


class ExportFileRead(BaseModel):
    """만들 파일 하나의 미리 보기."""

    format: ExportFormat
    file_name: str

    # 넣을 줄 수와 단위(run · step · pair · report)
    rows: int
    unit: Literal["run", "step", "pair", "report"]

    # 이 파일을 막는 심각이 있는지
    blocked: bool = False


class ExportCheckRead(BaseModel):
    """내보내기 창의 남은 문제 한 줄."""

    key: CheckKey
    count: int
    grade: Grade


class ExportPreviewRead(BaseModel):
    """내보내기 미리 보기: 첫 줄 · 파일마다 수 · 남은 문제 · 막힘."""

    line: str
    files: list[ExportFileRead]
    checks: list[ExportCheckRead]
    blocked: bool
