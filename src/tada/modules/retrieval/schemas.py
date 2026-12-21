"""검색 모듈의 입출력 모양 (Pydantic). JSON 이름은 snake_case이고 모두 /api/v1/retrieval 아래에서 쓴다.

입력은 <Name>Create·<Name>Update, 출력은 <Name>Read로 이름 짓는다.
입력 문자열은 앞뒤 공백을 지운 뒤 길이를 검사한다(공백만 있는 값도 걸리게).
데이터셋 목록 · 가져오기 기록 · 올린 파일 · 에이전트 실행의 모양은 시스템(tada.system.schemas)의 것을 쓴다.
"""

from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from tada.modules.retrieval.models import (
    GRADE_MAX,
    GRADE_MIN,
    QUERY_MAX_LENGTH,
    TITLE_MAX_LENGTH,
    AnalysisStatus,
    EvalAnswerBy,
    EvalRunStatus,
    ExcludeReason,
    JudgmentSource,
    QuerySource,
    RepeatDecision,
    RepeatKind,
    Shape,
    SuggestionDecision,
    SuggestionKind,
)
from tada.system.models import (
    DATASET_NAME_MAX_LENGTH,
    MODEL_NAME_MAX_LENGTH,
    UPLOAD_ID_LENGTH,
)
from tada.system.schemas import (
    LOAD_DEVICE_MAX_LENGTH,
    MAX_TRAINING_SPLITS,
    PREDICT_TEXT_MAX_LENGTH,
    SEARCH_TOP_DEFAULT,
    SEARCH_TOP_MAX,
    BaseModelRead,
    DeviceFitRead,
    HelperRunRead,
    SourceCreate,
    SplitRoleText,
    TrainingProgressRead,
    TrainingSplitRead,
)
from tada.system.training import LEARNING_RATE_RANGE

# 열 이름의 최대 길이
COLUMN_NAME_MAX_LENGTH = 500

# 필드 맞춤을 짐작할 때 한 번에 받는 열 이름 수
MAPPING_COLUMNS_MAX = 1_000

# 오답 칸을 여럿 고를 때의 최대 수
NEGATIVE_COLUMNS_MAX = 50

# 머리말 칸을 여럿 고를 때의 최대 수
HEADER_COLUMNS_MAX = 10

# 원문 속성 칸의 최대 수 (머리말 칸과 같은 까닭)
ATTRIBUTE_COLUMNS_MAX = 10

# 한 번에 고칠 수 있는 질의 · 문서 수
BULK_MAX_ITEMS = 1_000

# 문서 본문을 고칠 때의 최대 글자 수
DOCUMENT_EDIT_MAX_LENGTH = 200_000

# 설정의 범위: 최대 토큰 · 오답 수 · 순위 · 유사도 배 · 오답 풀 · 쉬운 쌍 상한
MAX_TOKENS_RANGE = (8, 8_192)
NEGATIVES_RANGE = (1, 50)
MINE_RANK_RANGE = (1, 1_000)
MINE_MARGIN_RANGE = (0.5, 1.0)
NEGATIVE_POOL_RANGE = (1, 100)
EASY_PAIR_CAP_RANGE = (0.0, 1.0)
# 에이전트 실행 설정: 오버랩 토큰 · 청크마다 질의 수 · 질문형 몫(%)
CHUNK_OVERLAP_RANGE = (0, 256)
QUERIES_PER_CHUNK_RANGE = (1, 8)
QUESTION_SHARE_RANGE = (0, 100)

# 각 질문의 1위 문서를 전부 담을 수 있어야 한다. 원 질문까지 함께 보여주므로 두 목록을 짧게 제한한다.
PREVIEW_MAX_PARTS = 3
PREVIEW_MAX_HITS = 10

# 등급: 좋음 · 살펴볼 것 · 고칠 것
Grade = Literal["good", "warn", "bad"]

# 질의 목록의 상태 거르기: 휴지통 밖 전체 · 학습에 씀 · 학습에서 뺌 · 휴지통
StatusFilter = Literal["active", "included", "excluded", "trash"]

# 질의 목록의 문제 거르기 (진단 검사 이름)
QueryProblem = Literal[
    "no_positive",
    "short_long",
    "conflict",
    "duplicate",
    "context",
    "easy_pair",
    "suspect",
    "false_negative",
    "missing",
    "no_negative",
    "same_negative",
    "easy_negative",
    "split_leak",
]

# 질의의 정답 모양 (origins.AnswerShape): 하나 · 한 원문 · 같은 글 반복 · 여러 원문
AnswerShapeName = Literal["single", "one_origin", "repeated", "scattered"]

# 원문을 정한 방법: group(원문 칸) · split(나누기) · single(문서 하나)
OriginByName = Literal["group", "split", "single"]

# 원문 목록의 정렬: 조각 많은 순 · 정답 질의 많은 순 · 번호 순
OriginSortName = Literal["parts", "queries", "number"]


# 문서 목록의 문제 거르기 (repeat = 고르지 않은 반복 구간이 든 문서)
DocumentProblem = Literal["broken", "repeat", "long", "duplicate", "near", "pick"]

# 문서 쓰임 거르기: 정답으로 · 오답으로 · 안 쓰임
DocumentUse = Literal["positive", "negative", "unused"]

# 여러 질의에 한 번에 하는 일 (to_train · to_eval은 묶음째 옮긴다)
QueryBulkAction = Literal["exclude", "include", "trash", "restore", "move_split"]

# 여러 문서에 한 번에 하는 일
DocumentBulkAction = Literal["trash", "restore", "skip_generation", "allow_generation"]

# 흐름 칸의 상태: done 끝 · bad 심각 · warn 주의 · todo 할 차례 · ask 허락 기다림 · skip 필요 없음 · wait 앞 단계 뒤 · lock 잠김
FlowState = Literal["done", "bad", "warn", "todo", "ask", "skip", "wait", "lock"]


# ---------- 필드 맞춤 ----------


class FieldMappingCreate(BaseModel):
    """가져올 때 쓸 필드 맞춤: 원본의 모양과, 어느 열이 무엇인지.

    모양마다 필수 칸: documents(text) · pair(query, positive) · mrc(query, positive) ·
    triplet(query, positive) · scored(query, document, score).
    """

    model_config = ConfigDict(str_strip_whitespace=True)

    # 원본의 모양
    shape: Shape

    # 문서 본문 열 (문서만)
    text: str | None = Field(default=None, max_length=COLUMN_NAME_MAX_LENGTH)

    # 질의 열 (쌍 · MRC의 질문 · 세 쌍 · 점수)
    query: str | None = Field(default=None, max_length=COLUMN_NAME_MAX_LENGTH)

    # 정답 문서 열 (쌍 · MRC의 지문 · 세 쌍)
    positive: str | None = Field(default=None, max_length=COLUMN_NAME_MAX_LENGTH)

    # 오답 문서 열들 (세 쌍, 여럿)
    negatives: list[str] = Field(default_factory=list, max_length=NEGATIVE_COLUMNS_MAX)

    # 문서 열 (점수)
    document: str | None = Field(default=None, max_length=COLUMN_NAME_MAX_LENGTH)

    # 점수 열 (점수: 0/1, 0~3, 0~1 실수)
    score: str | None = Field(default=None, max_length=COLUMN_NAME_MAX_LENGTH)

    # 답 열 (MRC의 답 근거)
    answer: str | None = Field(default=None, max_length=COLUMN_NAME_MAX_LENGTH)

    # 문서 제목 열
    title: str | None = Field(default=None, max_length=COLUMN_NAME_MAX_LENGTH)

    # 원래 문서 번호 열 (문서만)
    doc_key: str | None = Field(default=None, max_length=COLUMN_NAME_MAX_LENGTH)

    # 머리말 칸들: 값을 학습 글 머리말에 붙인다(제목 다음, 고른 순서대로)
    header_columns: list[str] = Field(default_factory=list, max_length=HEADER_COLUMNS_MAX)

    # 원문 칸: 값이 같은 문서는 한 원문의 조각이다(이미 나눠 둔 원본의 원문 번호 칸)
    group_column: str | None = Field(default=None, max_length=COLUMN_NAME_MAX_LENGTH)

    # 원문 속성 칸들: 값을 문서에 {칸 이름: 값}으로 두고 코퍼스 내보내기에 싣는다(시행일 · 버전 · 부서 …)
    attribute_columns: list[str] = Field(default_factory=list, max_length=ATTRIBUTE_COLUMNS_MAX)

    # 분할 칸 (선택): train → 학습, test · validation · dev … → 평가. 없거나 모르는 값이면 묶음 · 규칙으로 정한다.
    split: str | None = Field(default=None, min_length=1, max_length=COLUMN_NAME_MAX_LENGTH)

    @model_validator(mode="after")
    def _check_required(self) -> "FieldMappingCreate":
        """모양마다 필수 칸이 있는지 본다."""
        required: dict[Shape, tuple[str, ...]] = {
            Shape.DOCUMENTS: ("text",),
            Shape.PAIR: ("query", "positive"),
            Shape.MRC: ("query", "positive"),
            Shape.TRIPLET: ("query", "positive"),
            Shape.SCORED: ("query", "document", "score"),
        }
        missing = [name for name in required[self.shape] if not getattr(self, name)]
        if missing:
            raise ValueError(f"{self.shape.value} 모양에는 {', '.join(missing)} 칸이 필요합니다.")
        return self

    def used_columns(self) -> set[str]:
        """맞춘 열 이름들 (나머지 열은 메타데이터가 된다)."""
        names = [
            self.text,
            self.query,
            self.positive,
            self.document,
            self.score,
            self.answer,
            self.title,
            self.doc_key,
            self.group_column,
            self.split,
            *self.negatives,
            *self.header_columns,
            *self.attribute_columns,
        ]
        return {name for name in names if name}


class FieldMappingRead(BaseModel):
    """열 이름으로 짐작한 모양과 필드 맞춤. 못 찾은 칸은 null."""

    shape: Shape
    text: str | None
    query: str | None
    positive: str | None
    negatives: list[str]
    document: str | None
    score: str | None
    answer: str | None
    title: str | None
    doc_key: str | None
    header_columns: list[str]
    group_column: str | None
    # 원문 속성 칸들 (짐작하지 않는다, 늘 빈 목록)
    attribute_columns: list[str] = []
    # 분할 열 (질의가 있는 모양만)
    split: str | None = None


class MappingSuggestCreate(BaseModel):
    """필드 맞춤 짐작 입력: 원본의 열 이름들."""

    # 원본의 열 이름들 (시스템 미리 보기의 columns)
    columns: list[str] = Field(max_length=MAPPING_COLUMNS_MAX)


class ImportCreate(SourceCreate):
    """가져오기 시작 입력: 가져올 곳(SourceCreate)과 데이터셋, 필드 맞춤. dataset_id와 new_dataset_name 가운데 하나만."""

    # 더할 기존 데이터셋 번호
    dataset_id: int | None = None

    # 새로 만들 데이터셋 이름
    new_dataset_name: str | None = Field(
        default=None, min_length=1, max_length=DATASET_NAME_MAX_LENGTH
    )

    # 필드 맞춤 (분할 칸을 고르면 질의의 학습 · 평가를 그 값으로, 허깅페이스는 분할 이름으로 정한다)
    mapping: FieldMappingCreate


# ---------- 데이터셋 · 설정 ----------


class SettingsRead(BaseModel):
    """검색 데이터셋의 설정."""

    model_config = ConfigDict(from_attributes=True)

    # 처음 가져온 원본의 모양
    shape: Shape

    # 학습할 모델. null이면 연결된 임베딩 모델.
    target_model: str | None

    # 질의 · 문서 최대 토큰
    query_max_tokens: int
    doc_max_tokens: int

    # 질의마다 오답 수
    negatives: int

    # 오답 찾기 순위 범위와 거짓 오답 경계(정답 유사도의 배)
    mine_rank_from: int
    mine_rank_to: int
    mine_margin: float

    # 질의마다 모아 두는 오답 풀
    negative_pool: int

    # 학습 글 머리말에 구획 경로를 붙이는지 · 질의 만들기의 되찾기 거르기 · 쉬운 쌍 상한(몫)
    section_header: bool
    round_trip: bool
    easy_pair_cap: float

    # 에이전트 실행 설정: 문서 나누기 오버랩(토큰) · 청크마다 질의 수 · 질문형 몫(%)
    chunk_overlap: int
    queries_per_chunk: int
    question_share: int

    # 가장 최근 오답 훑기 결과 (없으면 빈 객체) · 반복 구간을 살핀 시각
    negative_scan: dict[str, Any]
    scanned_at: datetime | None


class SettingsUpdate(BaseModel):
    """데이터셋 설정 고치기. 준 값만 바꾼다. target_model을 빈 문자열로 주면 연결된 임베딩으로 돌린다."""

    model_config = ConfigDict(str_strip_whitespace=True)

    target_model: str | None = Field(default=None, max_length=MODEL_NAME_MAX_LENGTH)
    query_max_tokens: int | None = Field(
        default=None, ge=MAX_TOKENS_RANGE[0], le=MAX_TOKENS_RANGE[1]
    )
    doc_max_tokens: int | None = Field(default=None, ge=MAX_TOKENS_RANGE[0], le=MAX_TOKENS_RANGE[1])
    negatives: int | None = Field(default=None, ge=NEGATIVES_RANGE[0], le=NEGATIVES_RANGE[1])
    mine_rank_from: int | None = Field(default=None, ge=MINE_RANK_RANGE[0], le=MINE_RANK_RANGE[1])
    mine_rank_to: int | None = Field(default=None, ge=MINE_RANK_RANGE[0], le=MINE_RANK_RANGE[1])
    mine_margin: float | None = Field(
        default=None, ge=MINE_MARGIN_RANGE[0], le=MINE_MARGIN_RANGE[1]
    )
    negative_pool: int | None = Field(
        default=None, ge=NEGATIVE_POOL_RANGE[0], le=NEGATIVE_POOL_RANGE[1]
    )
    section_header: bool | None = None
    round_trip: bool | None = None
    easy_pair_cap: float | None = Field(
        default=None, ge=EASY_PAIR_CAP_RANGE[0], le=EASY_PAIR_CAP_RANGE[1]
    )
    chunk_overlap: int | None = Field(
        default=None, ge=CHUNK_OVERLAP_RANGE[0], le=CHUNK_OVERLAP_RANGE[1]
    )
    queries_per_chunk: int | None = Field(
        default=None, ge=QUERIES_PER_CHUNK_RANGE[0], le=QUERIES_PER_CHUNK_RANGE[1]
    )
    question_share: int | None = Field(
        default=None, ge=QUESTION_SHARE_RANGE[0], le=QUESTION_SHARE_RANGE[1]
    )


class DatasetSummaryRead(BaseModel):
    """데이터셋 목록의 한 줄."""

    id: int
    name: str
    description: str

    # 휴지통 밖 질의 · 문서 수
    query_count: int
    document_count: int

    # 분할 수
    split_count: int

    # 판정 수 · 정답 · 오답 (휴지통 밖 질의 · 문서)
    judgment_count: int
    positive_count: int
    negative_count: int

    # 휴지통에 있는 질의 · 문서 수
    trash_count: int

    # 가져오는 중인지
    importing: bool

    # 처음 가져온 모양과 흐름의 입구 단계 (가져오기 전이면 null)
    shape: Shape | None
    entry_stage: int | None

    created_at: datetime
    updated_at: datetime


class DatasetRead(DatasetSummaryRead):
    """데이터셋 하나의 자세한 정보."""

    # 설정 (가져오기 전이면 null)
    settings: SettingsRead | None


# ---------- 질의 · 문서 · 판정 ----------


class DocumentBriefRead(BaseModel):
    """문서를 한 줄로 보일 때의 모양."""

    id: int
    title: str
    # 본문 앞부분
    snippet: str
    token_count: int


class QueryRead(BaseModel):
    """질의 한 건 (목록의 한 줄)."""

    id: int
    dataset_id: int
    text: str
    source: QuerySource
    source_document_id: int | None
    answer: str | None
    exclude_reason: ExcludeReason | None
    # 분할 번호 · 이름 (비면 분할 없음)
    split_id: int | None
    split_name: str | None
    is_trashed: bool
    trashed_at: datetime | None
    row_version: int
    extra: dict[str, Any]
    import_id: int | None
    created_at: datetime
    updated_at: datetime

    # 정답 · 오답 수
    positive_count: int
    negative_count: int

    # 정답 문서 (앞의 몇 개)
    positives: list[DocumentBriefRead]

    # 이 질의에 걸린 문제 (검사 이름)
    marks: list[str]


class QueryPageRead(BaseModel):
    """질의 목록 한 쪽."""

    items: list[QueryRead]
    total: int
    limit: int
    offset: int


class QueryUpdate(BaseModel):
    """질의 하나 고치기. 준 값만 바꾼다. row_version은 불러올 때 받은 값을 그대로 보낸다."""

    model_config = ConfigDict(str_strip_whitespace=True)

    text: str | None = Field(default=None, min_length=1, max_length=QUERY_MAX_LENGTH)
    # 학습에서 빼기(true) · 되돌리기(false)
    excluded: bool | None = None
    # 휴지통으로(true) · 되살리기(false)
    trashed: bool | None = None
    # 다른 분할로 옮기기 (묶음째, 분할 번호)
    split_id: int | None = None
    row_version: int


class QueryBulkUpdate(BaseModel):
    """여러 질의에 한 번에 하는 일."""

    query_ids: list[int] = Field(min_length=1, max_length=BULK_MAX_ITEMS)
    action: QueryBulkAction
    # move_split일 때 받을 분할 번호
    split_id: int | None = None


class DocumentRead(BaseModel):
    """문서 한 건 (목록의 한 줄)."""

    id: int
    dataset_id: int
    doc_key: str | None
    title: str
    text: str
    # 머리말 칸 값 · 구획 경로 · 원문 칸 값
    header: str
    section: str
    group_key: str | None
    # 원문 속성 {칸 이름: 값}
    attributes: dict[str, str]
    # 학습 글 (머리말 + 떼기로 고른 구간을 뺀 본문). 임베딩 · 내보내기가 쓰는 글.
    training_text: str
    token_count: int
    source_document_id: int | None
    chunk_index: int | None
    skip_generation: bool
    is_trashed: bool
    is_replaced: bool
    row_version: int
    extra: dict[str, Any]
    import_id: int | None
    created_at: datetime
    updated_at: datetime

    # 이 문서를 정답 · 오답으로 쓰는 질의 수
    positive_count: int
    negative_count: int

    # 이 문서로 만든 합성 질의 수
    synthetic_count: int

    # 이 문서에 걸린 문제 (검사 이름)
    marks: list[str]


class DocumentPageRead(BaseModel):
    """문서 목록 한 쪽."""

    items: list[DocumentRead]
    total: int
    limit: int
    offset: int


class DocumentUpdate(BaseModel):
    """문서 하나 고치기. 준 값만 바꾼다."""

    model_config = ConfigDict(str_strip_whitespace=True)

    title: str | None = Field(default=None, max_length=TITLE_MAX_LENGTH)
    text: str | None = Field(default=None, min_length=1, max_length=DOCUMENT_EDIT_MAX_LENGTH)
    skip_generation: bool | None = None
    trashed: bool | None = None
    row_version: int


class DocumentBulkUpdate(BaseModel):
    """여러 문서에 한 번에 하는 일."""

    document_ids: list[int] = Field(min_length=1, max_length=BULK_MAX_ITEMS)
    action: DocumentBulkAction


class ChangedRead(BaseModel):
    """여러 줄을 바꾼 결과."""

    changed: int


class JudgmentSet(BaseModel):
    """판정 하나 두기: 등급 0(오답) ~ 3."""

    grade: int = Field(ge=GRADE_MIN, le=GRADE_MAX)
    # 사람이 충돌을 해결한 직후 판정을 되돌리면 검토 목록에도 복구한다.
    restore_conflict: bool = False


class JudgmentRead(BaseModel):
    """판정 한 줄."""

    model_config = ConfigDict(from_attributes=True)

    query_id: int
    document_id: int
    grade: int
    source: JudgmentSource
    conflict: bool
    teacher_score: float | None


class RankedDocumentRead(BaseModel):
    """질의 패널의 판정 · 순위 한 줄: 문서와 그 판정 · 기준 검색 순위 · 유사도 · 판정 모델."""

    document: DocumentBriefRead

    # 판정 등급 (없으면 null = 모름) · 출처
    grade: int | None
    source: JudgmentSource | None
    conflict: bool

    # 기준 검색 순위 · 유사도 (뜻 분석 전이면 null)
    rank: int | None
    similarity: float | None

    # 제안(거짓 오답 · 빠진 정답 · 정답 의심)이 있으면 그 종류와 판정 모델 예 확률
    flag: SuggestionKind | None
    decision_model_probability: float | None


class SplitPieceRead(BaseModel):
    section: str
    snippet: str
    tokens: int
    positives: int


class TopicBoundaries(BaseModel):
    starts: list[Annotated[int, Field(strict=True, ge=2)]] = Field(max_length=100_000)


class DocumentSplitPreviewRead(BaseModel):
    starts: list[int] | None = None
    preview_key: str
    limit: int
    overlap: int
    tokenizer: str | None
    pieces: list[SplitPieceRead]


class QueryDetailRead(BaseModel):
    """질의 패널: 질의와, 판정 · 순위(상위 10 + 10위 밖 판정)."""

    query: QueryRead

    # 첫 정답 순위 (뜻 분석 전이거나 정답이 없으면 null)
    first_positive_rank: int | None

    # 기준 검색 상위 (판정 · 모름 모두). 뜻 분석 전이면 판정 목록만.
    ranked: list[RankedDocumentRead]

    # 10위 밖의 판정 (정답 · 오답)
    outside: list[RankedDocumentRead]

    # 순위가 있는지 (뜻 분석이 있는지)
    has_ranking: bool


class JudgedQueryRead(BaseModel):
    """문서 패널의 한 줄: 이 문서를 쓰는 질의(또는 가까운 질의)와 판정."""

    query_id: int
    text: str
    grade: int | None
    rank: int | None
    similarity: float | None
    decision_model_probability: float | None


class DocumentLayersRead(BaseModel):
    """문서 패널의 세 층: 원문 번호 · 원문 안 차례(0부터) · 조각 수 · 원문을 정한 방법 · 같은 글 문서들."""

    origin: int
    order: int
    parts: int
    # group(원문 칸) · split(나누기) · single(문서 하나)
    origin_by: OriginByName
    # 본문이 같은 다른 코퍼스 문서 (최대 LAYER_SHOWN)
    same_body: list[DocumentBriefRead]


class SourcePositionRead(BaseModel):
    """가져온 원문의 파일·행과 그때의 메타데이터."""

    import_id: int
    name: str
    line: int
    field: str
    title: str
    group: str | None
    key: str | None
    split: str | None
    attributes: dict[str, str]
    matches: bool


class DocumentOriginalRead(BaseModel):
    """저장된 원문 전체와 선택한 조각(나눈 경우), 같은 원문 내의 앞뒤 조각."""

    root_id: int
    positions: list[SourcePositionRead]
    title: str
    doc_key: str | None
    group_key: str | None
    attributes: dict[str, str]
    header: str
    text: str
    document_id: int
    row_version: int
    section: str
    passage: str | None
    is_trashed: bool
    # 가린 원문 · 휴지통 문서는 코퍼스에서의 차례가 없다.
    order: int | None
    parts: int
    previous_id: int | None
    next_id: int | None


class OriginSummaryRead(BaseModel):
    """코퍼스 탭 머리: 원문 · 문서 · 같은 글 · 원문 속성 · 정답 모양."""

    # 원문 수와 정한 방법(원문 칸 · 나누기 · 문서 하나)별 수
    origins: int
    by_group: int
    by_split: int
    by_single: int
    # 코퍼스 문서 수 · 한 원문의 가장 많은 조각 수
    documents: int
    max_parts: int
    # 같은 글 묶음(본문이 같은 코퍼스 문서 2개 이상) 수 · 묶음에 든 문서 수
    same_groups: int
    same_documents: int
    # 원문 속성 칸 이름 (가나다순) · 속성이 있는 원문 수
    attribute_columns: list[str]
    with_attributes: int
    # 정답 모양별 학습에 쓰는 질의 수 (정답이 있는 질의만, 열쇠 = 정답 모양)
    answer_shapes: dict[str, int]


class OriginRead(BaseModel):
    """원문 목록의 한 줄."""

    # 원문 번호 (원문에 든 문서의 가장 작은 번호)
    id: int
    # 원문 번호 문서의 제목 · 본문 앞부분 (제목이 없을 때 보인다)
    title: str
    snippet: str
    origin_by: OriginByName
    # 원문 칸 값 (원문 칸 원문만)
    group_key: str | None
    # 코퍼스 조각 수
    parts: int
    # 같은 글이 다른 코퍼스 문서에도 있는 조각 수
    same_body: int
    # 이 원문의 조각을 정답으로 둔 학습에 쓰는 질의 수
    queries: int
    attributes: dict[str, str]


class OriginPageRead(BaseModel):
    """원문 목록 한 쪽."""

    items: list[OriginRead]
    total: int
    limit: int
    offset: int


class AnswerQueryRead(BaseModel):
    """정답이 있는 질의 한 건과 정답 모양 · 조각 수 · 조각을 가진 원문 수."""

    id: int
    text: str
    # 정답 모양 (휴지통 밖 코퍼스 정답이 없으면 비움)
    shape: AnswerShapeName | None
    pieces: int
    origins: int


class AnswerQueryPageRead(BaseModel):
    """코퍼스 탭의 질의 목록 한 쪽 · 정답 모양별 수 (검색어만 걸러 셈)."""

    items: list[AnswerQueryRead]
    total: int
    limit: int
    offset: int
    counts: dict[str, int]


class GraphOriginRead(BaseModel):
    """그림의 원문 한 칸."""

    id: int
    title: str
    snippet: str
    origin_by: OriginByName
    group_key: str | None
    parts: int
    attributes: dict[str, str]
    # 고른 원문인지 (원문 그림)
    selected: bool
    # 그리지 않은 조각 수
    hidden: int


class GraphChunkRead(BaseModel):
    """그림의 조각(코퍼스 문서) 한 칸."""

    document: DocumentBriefRead
    # 원문 번호 · 원문 안 차례(0부터)
    origin: int
    order: int
    # 같은 글 대표 번호
    body: int
    # 질의 그림: positive(판정한 정답) · same(정답과 같은 글, 판정 없음)
    mark: Literal["positive", "same"] | None
    # 질의 그림: 조각 번호 (정답 본문마다 1부터)
    piece: int | None
    # 이 문서를 정답으로 둔 학습에 쓰는 질의 수
    positives: int


class GraphBodyRead(BaseModel):
    """그림의 같은 글 한 칸 (본문 하나)."""

    # 같은 글 대표 번호 (가장 작은 번호)
    id: int
    # 이 본문을 가진 코퍼스 문서 수 (그리지 않은 것 포함)
    documents: int
    # 질의 그림: 조각 번호
    piece: int | None


class OriginGraphRead(BaseModel):
    """코퍼스 탭의 그림: 고른 원문 · 질의 둘레의 원문 → 조각 → 같은 글."""

    origins: list[GraphOriginRead]
    chunks: list[GraphChunkRead]
    bodies: list[GraphBodyRead]
    # 같은 글인데 그리지 않은 문서 수 (원문 · 문서 상한을 넘은 것)
    hidden_documents: int
    # 원문 그림: 이 원문의 조각을 정답으로 둔 질의 (앞의 일부) · 모두의 수
    queries: list[AnswerQueryRead]
    query_total: int
    # 질의 그림: 고른 질의
    query: AnswerQueryRead | None


class DocumentDetailRead(BaseModel):
    """문서 패널: 문서와, 쓰는 질의 · 가까운 질의(판정 없음) · 이 문서로 만든 질의 · 같은 원문의 조각 · 세 층."""

    semantic_requests: int
    document: DocumentRead
    uses: list[JudgedQueryRead]
    nearby: list[JudgedQueryRead]
    synthetic: list[JudgedQueryRead]
    # 같은 원문의 다른 조각 (차례대로, 최대 LAYER_SHOWN)
    siblings: list[DocumentBriefRead]
    # 코퍼스 문서가 아니면(휴지통 · 나누기로 대신함) null
    layers: DocumentLayersRead | None


# ---------- 반복 구간 ----------


class RepeatRead(BaseModel):
    """반복 구간 하나(틀)."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    kind: RepeatKind
    text: str
    samples: list[str]

    # 든 문서 수 · 앞머리 · 꼬리에 있는 문서 수
    document_count: int
    head_count: int
    tail_count: int

    # 규칙 · 에이전트의 제안과 까닭, 사람의 결정 (아직이면 null)
    suggestion: RepeatDecision
    reason: str | None
    decision: RepeatDecision | None


class RepeatListRead(BaseModel):
    """반복 구간 목록과 결정별 수(remove · keep · undecided) · 든 문서 수 · 살핀 시각."""

    items: list[RepeatRead]
    counts: dict[str, int]
    documents: int
    scanned_at: datetime | None


class RepeatUpdate(BaseModel):
    """반복 구간 고르기: remove(학습 글에서 뗌) · keep(남김) · null(고르기 전으로)."""

    decision: RepeatDecision | None


class RepeatBulkUpdate(BaseModel):
    """반복 구간 여럿을 한 번에 고르기. follow_suggestion이면 틀마다 제안대로(decision은 보지 않는다)."""

    repeat_ids: list[int] = Field(min_length=1, max_length=BULK_MAX_ITEMS)
    decision: RepeatDecision | None = None
    follow_suggestion: bool = False


class RepeatSampleRead(BaseModel):
    """반복 구간이 든 보기 문서 하나: 구간 앞 글 · 구간 · 뒤 글(앞뒤는 잘라서)."""

    document_id: int
    title: str
    before: str
    span: str
    after: str


# ---------- 진단 ----------


class LadderStepRead(BaseModel):
    """등급 사다리 한 칸의 글자. 예: 통과 '< 2%'."""

    grade: Grade
    text: str


class CheckRead(BaseModel):
    """검사 한 줄 (진단 카드 · 흐름 줄의 항목)."""

    # 검사 이름 (예: no_positive)
    key: str

    # 흐름 단계 1 · 2 · 3 과 흐름 항목 (예: answer)
    stage: int
    item: str | None

    grade: Grade

    # 큰 숫자 · 단위 · 아래 작은 사실
    value: str
    unit: str
    sub: str

    # 등급 사다리 (ⓘ)
    ladder: list[LadderStepRead]

    # 볼 데이터: 대상(queries · documents · suggestions)과 문제 거르기, 그 수
    view_target: Literal["queries", "documents", "suggestions"] | None
    view_problem: str | None
    view_count: int


class FlowItemRead(BaseModel):
    """흐름 단계의 전처리 항목 하나의 상태."""

    key: str
    state: FlowState
    text: str


class FlowStageRead(BaseModel):
    """흐름 단계 하나 (1 문서 · 2 질의 · 3 하드 네거티브)."""

    no: int
    name: str
    # 이 단계의 수 (문서 · 질의 · 오답)
    count: int
    state: FlowState
    # 남은 문제 수 (심각 + 주의)
    open_count: int
    items: list[FlowItemRead]


class FlowMoveRead(BaseModel):
    """단계 사이 넘어가기 (질의 만들기 · 오답 찾기 · 나누기 · 내보내기)."""

    key: Literal["generate", "mine", "export"]
    state: FlowState
    text: str


class FlowRead(BaseModel):
    """흐름: 단계 셋 · 넘어가기 셋 · 입구 · 지금."""

    stages: list[FlowStageRead]
    moves: list[FlowMoveRead]
    # 입구 단계 (가져오기 전이면 null)
    entry: int | None
    # 지금: 남은 일이 있는 첫 단계(1 · 2 · 3) 또는 넘어가기(generate · mine · export)
    current: int | str | None


class KpiRead(BaseModel):
    """기준 검색 점수 (학습에 쓰는 질의 전부)."""

    recall_at_10: float
    mrr_at_10: float
    # 판정 등급을 이득으로 본 nDCG@10. 이 값을 재기 전에 만든 분석이면 null
    ndcg_at_10: float | None
    # 잰 질의 수
    evaluated: int
    # 첫 뜻 분석의 값 (정제 전). 첫 분석이 nDCG를 재기 전이었으면 baseline_ndcg_at_10은 null
    baseline_recall_at_10: float | None
    baseline_mrr_at_10: float | None
    baseline_ndcg_at_10: float | None


class BinRead(BaseModel):
    """분포 막대 한 칸."""

    label: str
    count: int
    # 칸 색: 보통 · 주의 · 심각 · 흐림(아직 모르는 것. 예: 분석에 없는 질의)
    tone: Literal["normal", "warn", "bad", "muted"]
    # 누르면 거를 값 (정답 모양 칸만). 없으면 누를 수 없다.
    key: str | None = None


class SplitSummaryRead(BaseModel):
    """진단의 분할 줄: 분할 수 · 분할 없음 · 누수(한 묶음이 분할 둘 이상에 걸침) · AI가 만든 질의."""

    # 분할 수 · 분할 없는 질의 수 (휴지통 밖)
    splits: int
    unassigned: int

    # 분할 둘 이상에 걸친 묶음 수와 그 질의 수
    leak_groups: int
    leak_queries: int

    # AI가 만든 질의 수 (원본 질의가 있으면 학습할 때 평가에 쓰지 않는다)
    synthetic: int

    # 등급: 누수가 있으면 warn
    grade: Grade


class OverviewRead(BaseModel):
    """진단: 흐름 · 단계별 검사 · 기준 검색 점수 · 분포."""

    dataset_id: int
    query_count: int
    document_count: int
    positive_count: int
    negative_count: int
    unmined_documents: int = 0
    flow: FlowRead
    checks: list[CheckRead]
    kpi: KpiRead | None

    # 질의의 분할 (평가용 수 · 누수)
    split: SplitSummaryRead

    # 분포: 첫 정답 순위 · 질의당 오답 · 질의 유형 · 문서 길이(토큰) · 판정 출처
    # · 정답 모양(정답이 있는 학습에 쓰는 질의, 칸의 key = AnswerShape 값, 누르면 데이터 탭 ?answer=)
    first_rank: list[BinRead]
    negatives_per_query: list[BinRead]
    query_types: list[BinRead]
    document_lengths: list[BinRead]
    judgment_sources: list[BinRead]
    answer_shapes: list[BinRead]

    # 진단 시각
    computed_at: datetime


# ---------- 뜻 분석 ----------


class AnalysisRead(BaseModel):
    """뜻 분석 한 번의 상태."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    dataset_id: int
    status: AnalysisStatus
    query_count: int
    document_count: int
    job_id: int | None
    error: str | None
    created_at: datetime
    finished_at: datetime | None


class AnalysisStateRead(BaseModel):
    """뜻 분석 상태: 다 만든 것 · 도는(또는 막 끝난) 것 · 분석 이후 바뀌었는지 · 모델."""

    done: AnalysisRead | None
    run: AnalysisRead | None
    outdated: bool
    model: str | None


class MapPointsRead(BaseModel):
    """지도의 점들 (칸마다 목록: 같은 자리가 같은 점)."""

    analysis_id: int
    kinds: list[str]
    ids: list[int]
    x: list[float]
    y: list[float]
    clusters: list[int]
    # 점마다 출처 · 문제 표시(문제 이름 목록의 자리 비트)
    sources: list[str | None]
    flags: list[int]
    # 문제 표시 비트의 이름 (자리 순서)
    flag_names: list[str]
    # 질의 없는 무리 (문서가 있는데 질의가 0인 무리 번호)
    empty_clusters: list[int]


class MapMatchesRead(BaseModel):
    """검색어가 든 질의 · 문서 번호들 (지도 강조)."""

    query_ids: list[int]
    document_ids: list[int]


class MapTextRead(BaseModel):
    """지도 점 하나의 글 (말풍선). 질의면 제목은 빈 글."""

    text: str
    title: str


class JobStartedRead(BaseModel):
    """작업을 넣은 결과 (진행률은 /api/v1/jobs/{job_id})."""

    job_id: int


# ---------- 제안 ----------


class SuggestionRead(BaseModel):
    """제안 한 건."""

    id: int
    kind: SuggestionKind
    query_id: int
    query_text: str
    document: DocumentBriefRead
    # 지금 판정 (없으면 null = 모름)
    grade: int | None
    rank: int
    similarity: float
    decision_model_probability: float | None
    is_confirmed: bool
    decision: SuggestionDecision | None


class SuggestionPageRead(BaseModel):
    """제안 목록 한 쪽과 종류별 대기 수."""

    items: list[SuggestionRead]
    total: int
    limit: int
    offset: int
    pending_counts: dict[str, int]
    confirmed_pending: int


# ---------- 에이전트 ----------


class HelperStateRead(BaseModel):
    """데이터셋의 에이전트 상태: 가장 최근 실행과 되돌린 카드."""

    run: HelperRunRead | None
    undone_events: list[int]


class HelperUndo(BaseModel):
    """되돌리기: 카드 하나(event_id) 또는 실행 전체(null)."""

    event_id: int | None = None


class HelperUndoRead(BaseModel):
    """되돌린 결과."""

    reverted: int
    skipped: int


class HelperEstimateRead(BaseModel):
    """에이전트 실행 설정 카드의 어림 (고른 값으로 나누기 · 질의 만들기를 해 보면)."""

    # 청크 크기를 넘는 문서 수 · 그 문서들이 나뉠 청크 수 · 나누면 코퍼스의 청크 수
    long_documents: int
    long_chunks: int
    chunks: int

    # 질의를 만들 청크 수 · 남을 질의 수(청크마다 수 × 청크) · LLM 토큰 어림
    targets: int
    queries: int
    tokens: int


class HelperPermission(BaseModel):
    """허락에 답한다. action이 chunk_first면 질의 만들기 허락 카드의 [먼저 나누기](건너뛴 문서 나누기부터)."""

    approve: bool
    action: Literal["chunk_first", "semantic_chunk"] | None = None


# ---------- 내보내기 ----------

# 내보내기 파일 모양: 학습 jsonl(bge-m3 FlagEmbedding) · 학습 표(sentence-transformers) · 평가 BEIR ·
# 코퍼스(운영 색인에 넣을 학습 글 + 정리 규칙)
ExportFormat = Literal["train_jsonl", "train_table", "beir", "corpus"]


class ExportCreate(BaseModel):
    """내보내기 시작: 파일 모양들 · 넣을 출처 · 질의마다 오답 수(학습 표) · 교사 점수(기본 켬) · 출처 칸."""

    formats: list[ExportFormat] = Field(min_length=1, max_length=4)
    sources: list[JudgmentSource] = Field(
        default_factory=lambda: [
            JudgmentSource.ORIGINAL,
            JudgmentSource.MINED,
            JudgmentSource.SYNTHETIC,
            JudgmentSource.HELPER,
            JudgmentSource.HUMAN,
        ],
        min_length=1,
    )
    negatives: int = Field(default=7, ge=NEGATIVES_RANGE[0], le=NEGATIVES_RANGE[1])
    teacher_scores: bool = True
    # 학습 표에 출처 · 묶음 칸(source: original · synthetic · human, group)을 넣을지. jsonl · BEIR에는 늘 넣는다.
    source_column: bool = True
    # 평가 BEIR의 정답에 정답 문서의 중복 묶음(같은 본문 · 근접 중복)도 넣을지. 끄면 판정한 문서만 정답이다
    # (다른 평가와 견주려고 원래 정답만 둘 때).
    qrels_groups: bool = True


class ExportFileRead(BaseModel):
    """내보낼 파일 하나의 수."""

    format: ExportFormat
    file_name: str

    # 넣은 질의 · 정답 · 오답 · 문서 수 (학습 · 평가 질의 모두, 쪽은 split 칸)
    queries: int
    positives: int
    negatives: int
    documents: int


class ExportPreviewRead(BaseModel):
    """내보내기 미리 보기: 한 줄 · 파일마다 수 · 출처별 판정 수 · 오답 모자람 · 남은 주의."""

    # 학습 jsonl의 첫 줄 (고른 대로, 글은 줄여서)
    line: str
    files: list[ExportFileRead]
    # 출처마다 판정 수 (넣을 출처 칸)
    source_counts: dict[str, int]
    # 오답이 목표보다 적은 학습 질의 수 · 학습 질의 평균 오답 수(풀 전체)
    lacking: int
    average_negatives: float
    # 교사 점수가 없어 판정 모델에 물을 판정 수 (교사 점수를 고르면)
    teacher_missing: int
    # 그 판정을 판정 모델에 묻는 데 걸릴 어림 시간(초). 가장 최근에 잰 교사 점수 속도로 센다. 잰 적이 없으면 null
    teacher_seconds: float | None
    # 남은 주의 (검사 이름: 수)
    warnings: dict[str, int]
    # 남은 심각 (검사 이름들). 있으면 내보낼 수 없다.
    blocked: list[str]


# ---------- 학습 (검색 임베딩) ----------

# 사람이 직접 정하는 학습 칸의 범위(넘으면 422): 학습률은 분류와 같고, 에폭 · 배치(질의 수) · 오답 수는 검색 학습의 범위
# (한 걸음에 배치 × (1 + 오답 수)개 문서가 들어 분류보다 좁다).
TRAINING_SETTING_RANGES: dict[str, tuple[float, float]] = {
    "lr": LEARNING_RATE_RANGE,
    "epochs": (1, 10),
    "batch": (1, 64),
    "negatives": (1, 31),
}


class TrainingSettingsInput(BaseModel):
    """사람이 직접 정하는 학습 설정 칸. 비운 칸은 학습 에이전트의 값을 쓴다."""

    # 학습률 · 에폭 · 배치(질의 수) · 질의마다 오답 수
    lr: float | None = Field(
        default=None,
        ge=TRAINING_SETTING_RANGES["lr"][0],
        le=TRAINING_SETTING_RANGES["lr"][1],
    )
    epochs: int | None = Field(
        default=None,
        ge=TRAINING_SETTING_RANGES["epochs"][0],
        le=TRAINING_SETTING_RANGES["epochs"][1],
    )
    batch: int | None = Field(
        default=None,
        ge=TRAINING_SETTING_RANGES["batch"][0],
        le=TRAINING_SETTING_RANGES["batch"][1],
    )
    negatives: int | None = Field(
        default=None,
        ge=TRAINING_SETTING_RANGES["negatives"][0],
        le=TRAINING_SETTING_RANGES["negatives"][1],
    )


class TrainingPlanQuery(TrainingSettingsInput):
    """계획 다시 재기의 쿼리: 직접 정한 칸 + 장치 + 베이스 모델 + 분할마다 자리."""

    # 장치를 고르지 않으면 권장 장치의 설정을 보여 준다.
    device: str | None = Field(default=None, min_length=1, max_length=LOAD_DEVICE_MAX_LENGTH)

    # 베이스 모델 이름(없으면 bge-m3)
    base: str | None = Field(default=None, max_length=MODEL_NAME_MAX_LENGTH)

    # 분할마다 이번 학습의 자리 '분할 번호:자리'(0은 분할 없는 질의, 자리 train · dev · eval · none). 없으면 분할 이름으로 짐작
    splits: list[SplitRoleText] | None = Field(default=None, max_length=MAX_TRAINING_SPLITS)


class TrainingCreate(BaseModel):
    """학습 시작 입력(한 번 학습)."""

    model_config = ConfigDict(str_strip_whitespace=True)

    method: Literal["standard", "fact_lora_v1"] = "standard"
    # 장치 글자(cuda:0 · mps · cpu)
    device: str = Field(min_length=1, max_length=LOAD_DEVICE_MAX_LENGTH)

    # 직접 정한 설정 칸(없으면 모두 학습 에이전트)
    settings: TrainingSettingsInput | None = None

    # 베이스 모델 이름(없으면 bge-m3)
    base: str | None = Field(default=None, min_length=3, max_length=MODEL_NAME_MAX_LENGTH)

    # 체크포인트를 남길 버전 수(없으면 이 데이터셋에 정한 수)
    keep_files: int | None = None

    # 분할마다 자리 '분할 번호:자리'(0은 분할 없는 질의). 없으면(null) 분할 이름으로 짐작. 적지 않은 분할은 쓰지 않는다
    splits: list[SplitRoleText] | None = Field(default=None, max_length=MAX_TRAINING_SPLITS)


class TrainingSettingsRead(BaseModel):
    """한 버전을 학습하는 설정."""

    lr: float
    epochs: int
    batch: int
    negatives: int
    # 질의 · 문서 최대 토큰 길이(가장 긴 글로 정함)
    query_max_len: int
    doc_max_len: int


class TrainingPlanRead(BaseModel):
    """학습 에이전트의 계획 (학습 준비 카드)."""

    base_model: str
    base_ready: bool
    bases: list[BaseModelRead]
    missing_packages: list[str]

    # 학습 · 검증 · 평가 질의 · 문서 수 · 평가 묶음이라 학습에서 뺀 AI가 만든 질의 수
    train_queries: int
    fact_queries: int
    dev_queries: int
    eval_queries: int
    documents: int
    dropped: int

    # 판정 오답 수 · 오답이 모자라 무작위로 채울 학습 질의 수
    negatives: int
    short_negatives: int

    # 평가에 든 AI가 만든 질의 수(합성 평가) · 분할 누수 묶음 수
    synthetic_eval: int
    split_leaks: int

    # 분할마다 이번 학습의 자리(학습 · 검증 · 평가 · 안 씀)와 정답이 있는 학습에 쓰는 질의 수
    splits: list[TrainingSplitRead]

    # 이번 설정 · 학습 에이전트의 값 · 직접 정한 칸 · 장치마다 학습 에이전트의 설정
    settings: TrainingSettingsRead
    auto: TrainingSettingsRead
    manual: list[str]
    device_auto: dict[str, TrainingSettingsRead]

    # 직접 정하는 칸의 빠른 고르기 · 범위
    choices: dict[str, list[float]]
    ranges: dict[str, list[float]]

    # 가장 긴 질의 · 문서 토큰과 잰 방법(tokenizer · chars)
    longest_query: int
    longest_doc: int
    length_check: dict[str, int | bool]
    tokens_by: str

    devices: list[DeviceFitRead]

    # 베이스 점수가 이미 있는지 · 베이스 재기 어림(장치 종류마다 초) · 지금 데이터 지문
    has_base_score: bool
    base_seconds: dict[str, int]
    data_key: str

    # 시작할 수 없는 까닭(시작할 수 있으면 null)
    blocked: str | None

    # 체크포인트를 남길 버전 수 · 고를 수 있는 범위
    keep_files: int
    keep_files_range: list[int]


class TrainedModelRead(BaseModel):
    """학습한 검색 버전 하나."""

    model_config = ConfigDict(from_attributes=True)

    number: int
    status: str
    # 평가 질의 nDCG@10. 끝나기 전이면 null
    score: float | None
    kept: bool | None
    base_model: str
    device: str
    settings: dict[str, Any]
    # 잰 것: nDCG@10 · Recall@10 · MRR@10 · 정답 순위 칸 · 리더보드 지표 · 곡선 · 베이스
    metrics: dict[str, Any]
    # 학습 · 검증 질의 수 · 평가 질의 수
    train_count: int
    eval_count: int
    has_files: bool
    error: str | None
    data_key: str | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None


class BaseScoreRead(BaseModel):
    """베이스 모델을 학습 없이 잰 점수(리더보드의 '베이스' 줄)."""

    model_config = ConfigDict(from_attributes=True)

    base_model: str
    data_key: str
    # nDCG@10 · Recall@10 · MRR@10 · 정답 순위 칸 · 리더보드 지표 · 걸린 초
    metrics: dict[str, Any]
    created_at: datetime


class TrainingStateRead(BaseModel):
    """학습 · 모델 모드의 상태."""

    plan: TrainingPlanRead
    # 버전들(새것부터) · 가장 좋은 버전 번호
    models: list[TrainedModelRead]
    best: int | None
    run: HelperRunRead | None
    progress: TrainingProgressRead | None
    # 베이스 점수들(데이터 지문 · 베이스 모델마다)
    bases: list[BaseScoreRead]
    # 가장 좋은 버전 뒤 데이터가 바뀌었는지(지문이 다름)
    data_changed: bool


class ResultRowRead(BaseModel):
    """평가 질의 하나의 결과."""

    query_id: int
    text: str
    # 첫 정답 순위 · 같은 데이터의 베이스 순위 · nDCG@10
    rank: int
    base_rank: int | None
    ndcg: float
    # 위 1 문서(번호 · 글 · 판정 등급(없으면 null, 0 오답) · 점수)
    top_id: int | None
    top_text: str
    top_grade: int | None
    top_score: float | None


class ResultPageRead(BaseModel):
    """평가 결과 한 쪽과 거르기마다 수(all · not_first · miss)."""

    rows: list[ResultRowRead]
    total: int
    counts: dict[str, int]


class ResultDocumentRead(BaseModel):
    """위 문서 하나."""

    rank: int
    document_id: int
    score: float
    text: str
    grade: int | None
    # 정답의 중복 묶음에 든 문서인지(근접 중복)
    near_duplicate: bool


class ResultPositiveRead(BaseModel):
    """정답 문서 하나와 그 순위."""

    document_id: int
    grade: int
    rank: int
    text: str


class ResultDetailRead(BaseModel):
    """평가 질의 하나 자세히(위 10 · 정답들의 순위)."""

    query_id: int
    text: str
    rank: int
    base_rank: int | None
    ndcg: float
    top: list[ResultDocumentRead]
    positives: list[ResultPositiveRead]


class ResultGroupRead(BaseModel):
    """묶음 하나의 점수(length: short · mid · long · cluster: 무리 번호)."""

    key: str
    queries: int
    ndcg: float
    recall: float
    misses: int


PreviewText = Annotated[
    str, Field(min_length=1, max_length=PREDICT_TEXT_MAX_LENGTH, pattern=r"^[^\x00]+$")
]
PreviewMode = Literal["literal", "semantic", "hybrid"]


class SearchPreviewCreate(BaseModel):
    """학습 전 검색. AI 분해와 검토본 사용은 요청마다 명시한다."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    # 원 질문
    text: PreviewText
    # 본문 글자 검색 또는 학습 글 뜻 검색
    mode: PreviewMode
    organize: bool = True
    rerank: bool = False
    # 직접 나눈 질문 (비우면 원 질문만)
    parts: list[PreviewText] = Field(default_factory=list, max_length=PREVIEW_MAX_PARTS)
    # 결과 목록 하나의 최대 문서 수
    top: int = Field(default=PREVIEW_MAX_PARTS, ge=PREVIEW_MAX_PARTS, le=PREVIEW_MAX_HITS)
    trained_version: int | None = Field(default=None, gt=0)
    auto_split: bool = False
    agent_key: str | None = Field(default=None, min_length=64, max_length=64)
    run_id: int | None = Field(default=None, gt=0)
    version: int | None = Field(default=None, gt=0)
    query_id: int | None = Field(default=None, gt=0)
    query_version: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def check_parts(self) -> "SearchPreviewCreate":
        """한 개만 넣거나 질문이 겹치면 ValueError."""
        if self.rerank and self.mode == "literal":
            raise ValueError("재순위화는 뜻 검색과 결합 검색에서 사용할 수 있습니다.")
        if self.trained_version and self.mode == "literal":
            raise ValueError("본문 찾기에는 학습 버전을 사용하지 않습니다.")
        if self.auto_split and (self.parts or self.mode == "literal"):
            raise ValueError("자동 분해는 직접 나눈 질문 없이 뜻 검색에서만 사용합니다.")
        if (self.run_id is None) != (self.version is None) or (
            self.run_id and self.mode != "hybrid"
        ):
            raise ValueError("결합 검색에 사용할 검토본과 버전을 함께 선택하세요.")
        if (self.query_id is None) != (self.query_version is None):
            raise ValueError("기존 질문 번호와 버전을 함께 지정하세요.")
        if len(self.parts) == 1:
            raise ValueError("질문을 2~3개로 나누거나 나눈 질문을 모두 비워 주세요.")
        if len({part.casefold() for part in self.parts}) != len(self.parts):
            raise ValueError("나눈 질문을 서로 다르게 입력해 주세요.")
        return self


class SearchPassageRead(BaseModel):
    """원문 속 인용과 그 위치. 검토자가 만든 문장은 결과 본문으로 사용하지 않는다."""

    root_id: int
    root_version: int
    document_id: int
    title: str
    quote: str
    start: int
    end: int
    fact: int
    revision: int


class SearchEvidenceRead(SearchPassageRead):
    part: int
    fact_score: float
    passage_score: float
    score: float
    alternatives: list[SearchPassageRead]


class RelatedSourceRead(BaseModel):
    document_id: int
    row_version: int
    title: str


class SearchPreviewHitRead(BaseModel):
    """순위는 결과 목록 안에서 센다. parts는 이 문서가 1위인 나눈 질문 번호(1부터)."""

    # 결과 순위 (1부터)
    rank: int
    # 코퍼스 문서 · 원문 번호
    document_id: int
    origin: int
    # 제목 · 구획 · 실제 본문 (임베딩에 쓴 머리말은 붙이지 않는다)
    title: str
    section: str
    text: str
    # 뜻 검색의 코사인 유사도. 나눈 질문 여러 개의 1위면 그중 최댓값
    score: float | None
    # 이 문서를 뽑은 질문 번호들. 원 질문 순위로 채운 문서는 빈 목록
    parts: list[int]
    # 검색할 때의 문서 버전
    row_version: int
    evidence: list[SearchEvidenceRead] = Field(default_factory=list)
    conflicts: list[SearchPassageRead] = Field(default_factory=list)
    original_rank: int | None = None
    fact_rank: int | None = None
    paired_with: int | None = None
    period: str = ""
    related: list[RelatedSourceRead] = Field(default_factory=list)
    editions: list[RelatedSourceRead] = Field(default_factory=list)
    previous_rank: int | None = None
    rerank_score: float | None = None
    judgment: int | None = None


class SearchSplitRead(BaseModel):
    method: Literal["original", "manual", "agent"]
    status: Literal["original", "split", "failed", "partial", "unavailable", "overflow"]
    model: str | None = None
    tokens: int = 0
    ms: float = 0
    failed_parts: list[int] = Field(default_factory=list)
    restored: list[int] = Field(default_factory=list)


class SearchIndexRead(BaseModel):
    available: bool = False
    run_id: int
    version: int
    facts: int
    passages: int
    excluded: int
    fingerprint: str
    cached: bool


class SearchRerankRead(BaseModel):
    model: str
    status: Literal["applied", "unavailable", "failed", "skipped"]
    candidates: int
    ms: float = 0
    truncated: int = 0


class SearchPreviewRead(BaseModel):
    """현재 코퍼스의 검색 결과와 원 질문만으로 찾은 순위. 글자 검색에는 모델과 점수가 없다."""

    # 검색에 쓴 원 질문 · 검색 방법 · 나눈 질문
    text: str
    mode: PreviewMode
    parts: list[str]
    # 사용한 임베딩 모델 이름
    model: str | None
    # 검색 대상 문서 수 · 걸린 시간(밀리초)
    documents: int
    ms: float
    # 나눈 질문을 반영한 순위 · 원 질문만으로 찾은 순위
    organized: bool = False
    hits: list[SearchPreviewHitRead]
    baseline: list[SearchPreviewHitRead]
    unsplit: list[SearchPreviewHitRead] = Field(default_factory=list)
    split_originals: list[SearchPreviewHitRead] = Field(default_factory=list)
    rerank: SearchRerankRead | None = None
    before_rerank: list[SearchPreviewHitRead] = Field(default_factory=list)
    split: SearchSplitRead
    index: SearchIndexRead | None = None
    warnings: list[str] = Field(default_factory=list)
    positives: int | None = None
    snapshot: str


class SearchCreate(BaseModel):
    """써 보기: 로드한 버전으로 질의 하나 찾기."""

    model_config = ConfigDict(str_strip_whitespace=True)

    # 질의 글
    text: str = Field(min_length=1, max_length=PREDICT_TEXT_MAX_LENGTH)

    # 위 문서 수
    top: int = Field(default=SEARCH_TOP_DEFAULT, ge=1, le=SEARCH_TOP_MAX)


class SearchHitRead(BaseModel):
    """찾은 문서 하나."""

    rank: int
    document_id: int
    score: float
    text: str
    # 같은 질의가 데이터에 있으면 판정 등급(없으면 null)
    grade: int | None


class SearchAnswerRead(BaseModel):
    """써 보기 한 번의 결과."""

    text: str
    hits: list[SearchHitRead]
    # 토큰 수 · 잘린 토큰 수 · 계산 시간(밀리초) · 질의 최대 길이
    tokens: int
    cut: int
    ms: float
    max_len: int
    # 찾은 문서 풀(학습 때) · 지금 문서 수
    documents: int
    documents_now: int
    # 같은 질의가 데이터에 있으면 번호 · 분할 이름
    query_id: int | None
    split: str | None


class CompareItemRead(BaseModel):
    """두 버전이 갈렸거나 함께 틀린 평가 질의 하나."""

    model_config = ConfigDict(from_attributes=True)

    # 질의 번호 · 글 · 정답 문서 글 · 앞 · 뒤 버전이 1위로 고른 문서 글
    record_id: int
    text: str
    label: str | None
    a_label: str | None
    b_label: str | None


class ModelCompareRead(BaseModel):
    """두 버전 견주기(1위 기준 네 칸 · 부호 검정)."""

    model_config = ConfigDict(from_attributes=True)

    a: int
    b: int
    eval_count: int
    both_right: int
    a_only: int
    b_only: int
    both_wrong: int
    same_wrong: int
    p: float
    same: bool
    items: dict[str, list[CompareItemRead]]


class ModelAgreementRead(BaseModel):
    """기준 버전과 견준 버전 하나."""

    model_config = ConfigDict(from_attributes=True)

    number: int
    won: int
    lost: int
    both_wrong: int
    p: float
    same: bool


class ModelItemRead(BaseModel):
    """평가 질의 하나와 버전마다 1위로 고른 문서."""

    model_config = ConfigDict(from_attributes=True)

    record_id: int
    text: str
    label: str | None
    current_label: str | None
    kind: str
    shaky: bool
    picks: list[str | None]
    probs: list[float]
    # 버전마다 1위 문서 번호(판정 의심을 정답으로 붙일 때)
    pick_ids: list[int | None]


class LabelOptionRead(BaseModel):
    """고를 수 있는 답 하나(판정 의심의 1위 문서)."""

    id: int
    name: str


class ModelItemsRead(BaseModel):
    """버전 N개의 평가 질의들(질의로 보기)."""

    numbers: list[int]
    eval: bool
    total: int
    counts: dict[str, int]
    filtered_total: int
    items: list[ModelItemRead]
    labels: list[LabelOptionRead]


# ---------- 평가 데이터 ----------


class EvalPreviewCreate(BaseModel):
    """평가 데이터 미리 보기 입력: 올린 파일 · 시트 · (고르면) 질의 칸 · 정답 칸."""

    model_config = ConfigDict(str_strip_whitespace=True)

    # 올린 파일 번호
    upload_id: str = Field(min_length=1, max_length=UPLOAD_ID_LENGTH)
    # 엑셀 시트 이름. 없으면 첫 시트.
    sheet: str | None = Field(default=None, max_length=COLUMN_NAME_MAX_LENGTH)
    # 질의 칸 · 정답 칸. 없으면 칸 이름으로 짐작한다.
    query_column: str | None = Field(default=None, min_length=1, max_length=COLUMN_NAME_MAX_LENGTH)
    answer_column: str | None = Field(default=None, min_length=1, max_length=COLUMN_NAME_MAX_LENGTH)


class EvalKindRead(BaseModel):
    """정답 종류 하나로 앞 정답들을 지금 코퍼스에서 찾아 본 몫."""

    answer_by: EvalAnswerBy
    sampled: int
    matched: int


class EvalSampleRead(BaseModel):
    """미리 보기의 한 줄."""

    query: str
    answer: str


class EvalPreviewRead(BaseModel):
    """평가 데이터 미리 보기: 칸 · 짐작한 칸 · 수 · 정답 종류마다 찾은 몫 · 권하는 종류."""

    columns: list[str]
    query_column: str | None
    answer_column: str | None
    # 데이터 줄 수 · 건너뛴 줄 수 · 질의 수(같은 질의를 합친 뒤) · 정답 수
    rows: int
    skipped: int
    queries: int
    answers: int
    sample: list[EvalSampleRead]
    kinds: list[EvalKindRead]
    suggested: EvalAnswerBy | None


class EvalSetCreate(BaseModel):
    """평가 데이터 넣기 입력."""

    model_config = ConfigDict(str_strip_whitespace=True)

    # 올린 파일 번호 · 시트
    upload_id: str = Field(min_length=1, max_length=UPLOAD_ID_LENGTH)
    sheet: str | None = Field(default=None, max_length=COLUMN_NAME_MAX_LENGTH)
    # 질의 칸 · 정답 칸
    query_column: str = Field(min_length=1, max_length=COLUMN_NAME_MAX_LENGTH)
    answer_column: str = Field(min_length=1, max_length=COLUMN_NAME_MAX_LENGTH)
    # 정답 칸이 가리키는 것
    answer_by: EvalAnswerBy


class EvalRunCreate(BaseModel):
    """평가 데이터를 잴 버전."""

    # 버전 번호(로드되어 있어야 한다)
    number: int = Field(ge=1)


class EvalRunRead(BaseModel):
    """평가 데이터를 버전 하나로 잰 한 번."""

    id: int
    eval_set_id: int
    # 버전 번호
    number: int
    status: EvalRunStatus
    error: str | None
    # nDCG@10 · Recall@10 · MRR@10 · 모두 찾음@10 · 1위 · 정답 순위 칸 · 잰 질의 · 코퍼스에 없는 정답 · 문서 수 · 리더보드 지표
    metrics: dict[str, Any]
    created_at: datetime
    finished_at: datetime | None


class EvalSetRead(BaseModel):
    """평가 데이터 한 벌과 잰 기록들(새것부터)."""

    id: int
    name: str
    answer_by: EvalAnswerBy
    # 고른 칸 {"query", "answer", "sheet"}
    columns: dict[str, Any]
    query_count: int
    answer_count: int
    created_at: datetime
    runs: list[EvalRunRead]


class EvalFoundRead(BaseModel):
    """정답 하나의 첫 순위(위 100 안, 없으면 null) · 지금 코퍼스에 없는지."""

    rank: int | None
    missing: bool


class EvalResultRead(BaseModel):
    """평가 데이터의 질의 하나를 찾은 결과."""

    eval_query_id: int
    text: str
    answers: list[str]
    # 잰 질의인지(정답 가운데 하나라도 코퍼스에 있음)
    scored: bool
    # 첫 정답 순위(위 100 밖이면 null) · nDCG@10 · Recall@10 · 모든 정답을 위 10에서 찾음
    rank: int | None
    ndcg: float
    recall: float
    all_found: bool
    found: list[EvalFoundRead]
    # 1위 문서 번호(없으면 null)
    first_document_id: int | None


class EvalResultPageRead(BaseModel):
    """결과 한 쪽 · 거른 수 · 거르기마다 수(all · not_first · miss · missing)."""

    rows: list[EvalResultRead]
    total: int
    counts: dict[str, int]


class EvalHitRead(BaseModel):
    """결과 자세히의 위 문서 하나: 순위 · 점수 · 글 앞부분 · 이 문서가 맞는 정답 차례들."""

    rank: int
    document_id: int
    score: float
    text: str
    answers: list[int]


class EvalResultDetailRead(EvalResultRead):
    """질의 하나의 결과 자세히: 정답마다 순위 · 위 10."""

    hits: list[EvalHitRead]
