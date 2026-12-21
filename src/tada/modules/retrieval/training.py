"""검색 학습: 학습 에이전트가 검색 임베딩(바이 인코더)을 대조 학습한다(한 번 학습). 데이터셋 화면의 학습 · 모델 모드가 읽는다.

사람은 장치를 고르고, 설정(학습률 · 에폭 · 배치 · 오답 수)은 학습 에이전트에 맡기거나 칸마다 직접 정한다.
- 데이터: 학습 질의(학습용 분할, splitting.training_split) × 정답(등급 ≥ 1) × 오답(원본 오답 · 오답 찾기 · 사람 판정).
  정답의 중복 묶음에 든 문서는 오답으로 쓰지 않는다(같은 글을 밀어내지 않게). 오답이 모자라면 학습 프로세스가 문서에서 무작위로 채운다.
- 검증: 검증용 분할의 질의로 에폭마다 nDCG@10을 재고 가장 좋은 에폭을 남긴다. 검증용 분할이 없으면 학습 질의 가운데
  묶음 열쇠의 해시로 약 10%를 뗀다.
- 평가: 평가 질의마다 문서 전체(휴지통 밖 · 나누기로 대신하지 않은 문서의 학습 글)에서 순위를 매겨 nDCG@10 · Recall@10 · MRR@10.
  분석(semantic_checks)과 같은 정의(이득 = 등급, 할인 = log2(순위 + 1))이고, 정답의 중복 묶음(같은 글 · 근접 중복)도 정답으로 센다
  (BEIR 내보내기의 기본과 같음). 단 한 묶음은 정답 하나로 센다(가장 위의 자리 · 가장 높은 등급): 같은 글이 원문 30개에 있으면
  정답 30개로 세어 위 10을 모두 맞혀도 Recall@10이 0.33이 되고, 흩어진 정답에서 한 정답의 복사본이 위 10을 채우면 nDCG@10이 높게 나왔다.
- 베이스: 같은 데이터 지문 · 같은 베이스 모델로 학습 없이 잰 점수를 한 번 남긴다(리더보드의 '베이스' 줄, 학습으로 얻은 몫).
흐름: 계획 → 메모리 확인(가장 긴 배치로 두 걸음, 모자라면 배치 반으로) → 베이스 재기(처음 한 번) → 학습 #n → 보고.
끝나면 체크포인트를 이 데이터셋에 정한 남길 버전 수만큼(점수 높은 버전부터)만 남긴다(기록 · 결과는 남긴다).
"""

import logging
import math
import shutil
import time
from dataclasses import asdict, dataclass, fields, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from tada.modules.retrieval import service as retrieval_service
from tada.modules.retrieval import splitting
from tada.modules.retrieval.models import (
    BaseScore,
    Document,
    Judgment,
    MapPoint,
    ModelResult,
    Query,
)
from tada.modules.retrieval.schemas import TRAINING_SETTING_RANGES
from tada.modules.retrieval.training_inputs import (
    QueryRow,
    TrainingData,
    split_counts,
    training_data,
    training_roles,
)
from tada.system import base_models, jobs, model_catalog, serving, splits, tokenizers
from tada.system import devices as devices_service
from tada.system import helper as helper_service
from tada.system import training as training_service
from tada.system.agent import end_run
from tada.system.config import get_settings
from tada.system.db import any_id, flush_or_conflict
from tada.system.exceptions import ExternalServiceError, InvalidInputError, NotFoundError
from tada.system.models import (
    HelperEventKind,
    HelperRun,
    HelperRunKind,
    HelperRunStatus,
    Job,
    Split,
    TrainedModel,
    TrainingStatus,
)
from tada.system.ranking import RANK_AT, answer_units, unit_ndcg
from tada.system.schemas import TrainingSplitRead
from tada.system.text import make_text_hash, normalize_text

logger = logging.getLogger("tada.retrieval.training")

# 작업 종류 (작업 실행기의 HANDLERS 열쇠)
TRAINING_JOB_KIND = "train"

# 학습 에이전트의 설정: 큰 인코더의 대조 미세 조정에서 흔한 학습률 · 에폭(BGE · E5의 미세 조정 예시와 같은 자리),
# 배치는 장치 종류마다(한 걸음에 배치 × (1 + 오답 수)개 문서가 들어 분류보다 작게), 질의마다 오답 7(내보내기의 group 8과 같음).
LEARNING_RATE = 1e-5
EPOCHS = 2
BATCH_BY_KIND = {"cuda": 16, "mps": 8, "cpu": 8}
NEGATIVES = 7
# InfoNCE 온도: bge 계열의 학습 기본값. 사람이 고르지 않는다(바꾸면 점수 규모가 달라져 버전끼리 견주기 어렵다).
TEMPERATURE = 0.02
SEED = 42

# 최대 토큰 길이: 가장 긴 글보다 조금 크게(8의 배수) 하되 질의 64 · 문서 512를 넘지 않는다
# (문서는 나누기가 512토큰 청크를 만들고, 그보다 긴 문서는 앞부분으로 배운다).
QUERY_TOKENS_LIMIT = 64
DOC_TOKENS_LIMIT = 512
MAX_LEN_MARGIN = 2
MAX_LEN_MULTIPLE = 8
CHARS_PER_TOKEN_FALLBACK = 1.0

# 학습할 수 있는 최소: 정답이 있는 학습 질의 · 문서
MIN_TRAIN_QUERIES = 20
MIN_DOCUMENTS = 2

# 메모리가 모자랄 때 배치를 반으로 줄여 다시 보는 하한
MIN_PROBE_BATCH = 2

# 사람이 직접 정하는 칸 · 범위(넘으면 422) · 화면의 빠른 고르기
SETTING_KEYS = ("lr", "epochs", "batch", "negatives")
SETTING_RANGES = TRAINING_SETTING_RANGES
SETTING_CHOICES: dict[str, tuple[float, ...]] = {"lr": (5e-6, 1e-5, 2e-5, 3e-5)}
RATE_DIGITS = 3

# 정답 순위 칸: (열쇠, 처음, 끝(없으면 끝없음))
RANK_BUCKETS: tuple[tuple[str, int, int | None], ...] = (
    ("1", 1, 1),
    ("2-3", 2, 3),
    ("4-10", 4, 10),
    ("11-100", 11, 100),
    ("100+", 101, None),
)
# 질의 길이 묶음(낱말 수): 질의 만들기의 길이 칸과 같은 경계
LENGTH_BUCKETS: tuple[tuple[str, int, int | None], ...] = (
    ("short", 0, 4),
    ("mid", 5, 10),
    ("long", 11, None),
)

# 평가 결과 거르기: 모두 · 1위 아님 · 위 10 밖(놓침)
RESULT_ALL = "all"
RESULT_NOT_FIRST = "not_first"
RESULT_MISS = "miss"
RESULT_FILTERS = (RESULT_ALL, RESULT_NOT_FIRST, RESULT_MISS)
MAX_RESULT_PAGE = 200

# 어림의 바탕(바이 인코더 · 층마다 활성값을 다시 계산). Apple M4(24GB)에서 bge-m3 · 예시 '질의와 오답'(학습 질의 218 · 배치 8 ·
# 오답 7 · 문서 224토큰 · 2에폭 = 56걸음)으로 잰 값에 맞췄다: 장치가 잡은 최대 메모리 17.4GB(캐시 포함, 메모리 확인 두 걸음은 10.1GB) ·
# 버전 하나 991초(걸음마다 약 16초) · 베이스 재기 11초. CUDA · CPU는 분류의 장치 비(M4 대비 0.35배 · 11배)로 어림한다(아직 재지 않음).
# 메모리 = 가중치 × WEIGHT_SHARE + 학습하는 층의 변수 × 12바이트(기울기 · Adam 둘)
#        + 토큰 × (층 경계의 숨은 값 4바이트 × 층 × CHECKPOINT_STATES + 다시 계산하는 층 하나의 활성값)
# (경계 · 활성값은 장치의 캐시까지 넣어 잰 최대에 맞춰 분류의 두 배로 둔다)
WEIGHT_SHARE = 1.1
LAYER_PARAMETERS = 12 * 1024 * 1024
OPTIMIZER_BYTES_PER_PARAMETER = 12
CHECKPOINT_STATES = 4
ACTIVATION_BYTES_PER_TOKEN = 372 * 1024
ESTIMATE_BASE_HIDDEN = 1024
ESTIMATE_BASE_LAYERS = 24
# 시간 = 걸음 × 걸음의 토큰 × 토큰마다 초(앞 · 뒤 · 다시 계산) + 문서 벡터 계산(검증 · 평가 때마다) + 준비(불러오기 · 저장)
SECONDS_PER_TRAIN_TOKEN = {"cuda": 3.9e-4, "mps": 1.1e-3, "cpu": 1.2e-2}
SECONDS_PER_ENCODE_TOKEN = {"cuda": 6.0e-5, "mps": 1.7e-4, "cpu": 1.9e-3}
# 문서는 최대 길이를 다 채우지 않는다(길이가 비슷한 글끼리 묶어 패딩을 줄임): 평균 몫
ENCODE_FILL = 0.6
ESTIMATE_OVERHEAD_S = 30
# 베이스 재기의 준비(불러오기만, 저장 없음)
BASE_OVERHEAD_S = 5

# 진행을 작업 기록에 적는 간격(초)
PROGRESS_WRITE_S = 2.0
# 위 1 문서 글을 화면에 보일 때 자르는 길이(글자)
SNIPPET_CHARS = 160

PLAN_KEY = "plan"
REPORT_KEY = "report"
WHO_TRAINING = "학습"

BASE_MISSING_MESSAGE = training_service.BASE_MODEL_MISSING_MESSAGE
TOO_FEW_MESSAGE = f"학습할 질의가 모자랍니다(정답이 있는 학습 질의 {MIN_TRAIN_QUERIES} 이상)."
NO_EVAL_MESSAGE = (
    "평가에 쓸 질의가 없습니다. 분할 줄에서 평가를 고르거나 분할 탭에서 평가용 분할을 나누세요."
)
NO_DOCUMENTS_MESSAGE = f"문서가 모자랍니다({MIN_DOCUMENTS} 이상)."
PROBE_FAILED_MESSAGE = (
    "장치 메모리가 모자랍니다({device} · 배치 {batch} · 문서 {max_len}토큰). "
    "다른 장치를 고르거나 배치 · 오답 수를 줄이세요."
)
UNKNOWN_DEVICE_MESSAGE = "이 PC에 없는 장치입니다: {device}"
NO_FIT_MESSAGE = "이 장치에는 모델이 들어가지 않습니다({device}). 다른 장치를 고르세요."
NO_DEVICE_FITS_MESSAGE = (
    "현재 설정으로는 모든 장치의 메모리가 부족할 것으로 예상됩니다. "
    "배치나 오답 수를 줄이거나 더 작은 모델을 선택해 주세요."
)
ALREADY_RUNNING_MESSAGE = "에이전트가 이미 일하는 중입니다."
UNEXPECTED_MESSAGE = "학습 중 뜻밖의 오류가 났습니다. 로그를 확인하세요."
RANGE_MESSAGE = "{name}은(는) {low}~{high}입니다."
NO_RESULT_MESSAGE = "이 버전의 평가 결과에 없는 질의입니다."


# ---------- 설정 · 어림 ----------


@dataclass(frozen=True)
class EmbeddingSettings:
    """한 버전을 학습하는 설정. 학습 에이전트가 정하거나 사람이 칸마다 직접 정한다."""

    # 학습률 · 에폭 · 배치(질의 수) · 질의마다 오답 수
    lr: float
    epochs: int
    batch: int
    negatives: int
    # 질의 · 문서 최대 토큰 길이(가장 긴 글로 정한다, 고르지 않는다)
    query_max_len: int
    doc_max_len: int


def max_len_for(longest: int, limit: int) -> int:
    """가장 긴 글의 토큰 수(특수 토큰 포함)보다 조금 큰 8의 배수(한도 안)."""
    rounded = math.ceil((longest + MAX_LEN_MARGIN) / MAX_LEN_MULTIPLE) * MAX_LEN_MULTIPLE
    return max(MAX_LEN_MULTIPLE, min(limit, rounded))


# Cache the distribution, never the query or document text.
_LENGTH_CACHE: dict[tuple[str, int, int], tuple[int, ...]] = {}


def token_lengths(
    texts: list[str], base: base_models.BaseModel | Path
) -> tuple[tuple[int, ...], str]:
    if not texts:
        return (), "tokenizer"
    folder = base if isinstance(base, Path) else base.folder
    revision = None if isinstance(base, Path) else base.revision
    key = (str(folder), len(texts), hash((revision, tuple(texts))))
    if key not in _LENGTH_CACHE:
        counts = tokenizers.count_folder_texts(folder, texts) if folder else None
        if counts is None:
            return tuple(
                math.ceil(len(t) * CHARS_PER_TOKEN_FALLBACK) + MAX_LEN_MARGIN for t in texts
            ), "chars"
        if len(_LENGTH_CACHE) >= 16:
            _LENGTH_CACHE.pop(next(iter(_LENGTH_CACHE)))
        _LENGTH_CACHE[key] = tuple(counts)
    return _LENGTH_CACHE[key], "tokenizer"


def longest_tokens(texts: list[str], base: base_models.BaseModel) -> tuple[int, str]:
    lengths, method = token_lengths(texts, base)
    return max(lengths, default=0), method


def length_check(
    queries: list[str],
    documents: list[str],
    base: base_models.BaseModel | Path,
    query_limit: int,
    document_limit: int,
) -> dict[str, int | bool]:
    q, qm = token_lengths(queries, base)
    d, dm = token_lengths(documents, base)
    return {
        "queries_cut": sum(n > query_limit for n in q),
        "documents_cut": sum(n > document_limit for n in d),
        "query_limit": query_limit,
        "document_limit": document_limit,
        "query_needed": max(q, default=0),
        "document_needed": max(d, default=0),
        "estimated": "chars" in (qm, dm),
    }


def check_inputs(data: TrainingData, base: base_models.BaseModel, settings: EmbeddingSettings):
    return length_check(
        [r.text for r in (*data.train, *data.dev, *data.eval)],
        [t for _, t in data.documents],
        base,
        settings.query_max_len,
        settings.doc_max_len,
    )


# 짧은 훈련 예시만 있어도 이후 긴 검색 질문·근거를 받을 여유를 둔다.
def auto_settings(
    *, device: str | None, longest_query: int, longest_doc: int, base: base_models.BaseModel
) -> EmbeddingSettings:
    """학습 에이전트가 정하는 설정: 장치(배치) · 가장 긴 질의 · 문서(최대 길이, 베이스 모델의 한도 안)로 정한다."""
    kind = (device or "cuda").split(":", 1)[0]
    return EmbeddingSettings(
        lr=LEARNING_RATE,
        epochs=EPOCHS,
        batch=BATCH_BY_KIND.get(kind, BATCH_BY_KIND["cpu"]),
        negatives=NEGATIVES,
        query_max_len=max_len_for(
            max(QUERY_TOKENS_LIMIT - MAX_LEN_MARGIN, longest_query),
            min(QUERY_TOKENS_LIMIT, base.max_tokens),
        ),
        doc_max_len=max_len_for(
            max(192 - MAX_LEN_MARGIN, longest_doc), min(DOC_TOKENS_LIMIT, base.max_tokens)
        ),
    )


def check_manual(manual: dict[str, Any] | None) -> dict[str, Any]:
    """직접 정한 칸(비운 칸은 뺀다). 범위를 넘으면 InvalidInputError."""
    chosen = {k: v for k, v in (manual or {}).items() if k in SETTING_KEYS and v is not None}
    names = {"lr": "학습률", "epochs": "에폭", "batch": "배치", "negatives": "오답 수"}
    for key, value in chosen.items():
        low, high = SETTING_RANGES[key]
        if not low <= value <= high:
            raise InvalidInputError(
                RANGE_MESSAGE.format(name=names[key], low=_number(low), high=_number(high))
            )
    return chosen


def apply_manual(auto: EmbeddingSettings, manual: dict[str, Any] | None) -> EmbeddingSettings:
    """사람이 직접 정한 칸만 바꾼 설정. 비운 칸은 학습 에이전트의 값 그대로다."""
    chosen = check_manual(manual)
    if "lr" in chosen:
        chosen["lr"] = float(f"{float(chosen['lr']):.{RATE_DIGITS - 1}e}")
    for key in ("epochs", "batch", "negatives"):
        if key in chosen:
            chosen[key] = int(chosen[key])
    return replace(auto, **chosen)


def tokens_per_step(settings: EmbeddingSettings) -> int:
    """학습 한 걸음에 드는 토큰: 배치 × (질의 + (정답 1 + 오답) × 문서)."""
    return settings.batch * (
        settings.query_max_len + (1 + settings.negatives) * settings.doc_max_len
    )


def need_bytes(settings: EmbeddingSettings, base: base_models.BaseModel) -> int:
    """학습에 필요한 장치 메모리 어림(바이트). 층마다 활성값을 다시 계산하는 학습 프로세스의 모양에 맞춘다."""
    width = base.hidden / ESTIMATE_BASE_HIDDEN
    trainable = LAYER_PARAMETERS * width**2 * base.layers
    tokens = tokens_per_step(settings)
    activations = (
        tokens * base.hidden * 4 * base.layers * CHECKPOINT_STATES
        + tokens * ACTIVATION_BYTES_PER_TOKEN * width
    )
    return round(
        base.weight_bytes * WEIGHT_SHARE + trainable * OPTIMIZER_BYTES_PER_PARAMETER + activations
    )


def estimate_seconds(
    *,
    train: int,
    dev: int,
    documents: int,
    settings: EmbeddingSettings,
    base: base_models.BaseModel,
) -> dict[str, int]:
    """장치 종류마다 버전 하나의 어림(초): 학습 걸음 + 문서 벡터 계산(검증 질의가 있으면 처음 · 에폭마다, 끝에 한 번) + 준비."""
    scale = (base.layers / ESTIMATE_BASE_LAYERS) * (base.hidden / ESTIMATE_BASE_HIDDEN) ** 2
    steps = settings.epochs * math.ceil(max(train, 1) / settings.batch)
    passes = (settings.epochs + 1 if dev else 0) + 1
    encode_tokens = passes * documents * settings.doc_max_len * ENCODE_FILL
    return {
        kind: round(
            (
                steps * tokens_per_step(settings) * SECONDS_PER_TRAIN_TOKEN[kind]
                + encode_tokens * SECONDS_PER_ENCODE_TOKEN[kind]
            )
            * scale
            + ESTIMATE_OVERHEAD_S
        )
        for kind in SECONDS_PER_TRAIN_TOKEN
    }


def base_seconds(
    *, documents: int, settings: EmbeddingSettings, base: base_models.BaseModel
) -> dict[str, int]:
    """베이스 재기(학습 없이 문서 벡터 한 번)의 어림(초)."""
    scale = (base.layers / ESTIMATE_BASE_LAYERS) * (base.hidden / ESTIMATE_BASE_HIDDEN) ** 2
    tokens = documents * settings.doc_max_len * ENCODE_FILL
    return {
        kind: round(tokens * per_token * scale + BASE_OVERHEAD_S)
        for kind, per_token in SECONDS_PER_ENCODE_TOKEN.items()
    }


def rate_text(rate: float) -> str:
    """학습률 글: '1e-5' · '2.5e-5' 모양(유효 숫자 셋까지)."""
    mantissa, exponent = f"{rate:.{RATE_DIGITS - 1}e}".split("e")
    if "." in mantissa:
        mantissa = mantissa.rstrip("0").rstrip(".")
    return f"{mantissa}e{int(exponent)}"


def _number(value: float) -> str:
    return rate_text(value) if value < 1 else str(int(value))


# ---------- 계획 ----------


@dataclass(frozen=True)
class TrainingPlan:
    """학습 에이전트가 정한 계획 (학습 준비 카드)."""

    base_model: str
    base_ready: bool
    # 고를 수 있는 베이스 모델들(기본 bge-m3 + 받은 모델)
    bases: list[base_models.BaseModel]
    # 학습에 필요한데 없는 패키지
    missing_packages: list[str]
    # 학습 · 검증 · 평가 질의 · 문서 수 · 평가 묶음이라 학습에서 뺀 AI가 만든 질의 수
    train_queries: int
    fact_queries: int
    dev_queries: int
    eval_queries: int
    documents: int
    dropped: int
    # 학습 질의의 판정 오답 수 · 오답이 오답 수보다 모자라 무작위로 채울 질의 수
    negatives: int
    short_negatives: int
    # 평가에 든 AI가 만든 질의 수('합성 평가') · 분할 누수 묶음 수(이번 학습의 자리로)
    synthetic_eval: int
    split_leaks: int
    # 분할마다 이번 학습의 자리(학습 · 검증 · 평가 · 안 씀)와 정답이 있는 학습에 쓰는 질의 수
    splits: list[TrainingSplitRead]
    # 이번 학습의 설정 · 학습 에이전트의 값 · 사람이 직접 정한 칸 · 장치마다 학습 에이전트의 설정
    settings: EmbeddingSettings
    auto: EmbeddingSettings
    manual: list[str]
    device_auto: dict[str, EmbeddingSettings]
    # 가장 긴 질의 · 문서 토큰과 잰 방법
    longest_query: int
    longest_doc: int
    length_check: dict[str, int | bool]
    tokens_by: str
    devices: list[training_service.DeviceFit]
    # 이 데이터 지문 · 베이스 모델의 베이스 점수가 이미 있는지(없으면 학습 앞에 한 번 잰다)와 그 어림(초, 고른 장치)
    has_base_score: bool
    base_seconds: dict[str, int]
    data_key: str
    blocked: str | None
    keep_files: int = training_service.DEFAULT_KEEP_FILES


def _data_problem(data: TrainingData) -> str | None:
    if len(data.documents) < MIN_DOCUMENTS:
        return NO_DOCUMENTS_MESSAGE
    if len(data.train) < MIN_TRAIN_QUERIES:
        return TOO_FEW_MESSAGE
    if not data.eval:
        return NO_EVAL_MESSAGE
    return None


async def training_plan(
    db: AsyncSession,
    *,
    dataset_id: int,
    manual: dict[str, Any] | None = None,
    device: str | None = None,
    base: str | None = None,
    chosen_splits: list[str] | None = None,
) -> TrainingPlan:
    """학습 에이전트의 계획. 데이터셋 · 베이스 모델 · 고른 분할이 없으면 NotFoundError,
    직접 정한 칸이 범위 밖이거나 분할 자리가 틀리면 InvalidInputError.

    chosen_splits는 분할마다 자리('분할 번호:자리', 없으면 분할 이름으로 짐작).
    """
    await retrieval_service.get_dataset(db, dataset_id=dataset_id)
    manual = check_manual(manual)
    settings = get_settings()
    base_model = base_models.get_base_model(settings, base, default=base_models.BGE_M3)
    roles = await training_roles(db, dataset_id=dataset_id, chosen=chosen_splits)
    data = await training_data(db, dataset_id=dataset_id, roles=roles)
    query_texts = [row.text for row in (*data.train, *data.dev, *data.eval)]
    longest_query, measured_by = longest_tokens(query_texts, base_model)
    longest_doc, doc_by = longest_tokens([text for _id, text in data.documents], base_model)
    tokens_by = "chars" if "chars" in (measured_by, doc_by) else "tokenizer"
    rows: list[training_service.DeviceFit] = []
    device_auto: dict[str, EmbeddingSettings] = {}
    for item in devices_service.list_devices():
        auto = auto_settings(
            device=item.key, longest_query=longest_query, longest_doc=longest_doc, base=base_model
        )
        device_auto[item.key] = auto
        chosen = apply_manual(auto, manual)
        kind = item.key.split(":", 1)[0]
        seconds = estimate_seconds(
            train=len(data.train),
            dev=len(data.dev),
            documents=len(data.documents),
            settings=chosen,
            base=base_model,
        )
        rows.append(
            training_service.device_fit(
                item,
                need_bytes=need_bytes(chosen, base_model),
                seconds=seconds.get(kind, seconds["cpu"]),
            )
        )
    if device is not None and device not in device_auto:
        raise InvalidInputError(UNKNOWN_DEVICE_MESSAGE.format(device=device))
    fits = training_service.with_recommended(rows)
    recommended = next((row.key for row in fits if row.recommended), None)
    fallback = fits[0].key if fits else ""
    auto = device_auto.get(device or recommended or fallback) or auto_settings(
        device=device, longest_query=longest_query, longest_doc=longest_doc, base=base_model
    )
    chosen = apply_manual(auto, manual)
    leak_groups = data.leak_groups
    has_base = await _base_score(db, dataset_id=dataset_id, base=base_model.name, key=data.data_key)
    missing = training_service.missing_packages()
    blocked = None
    if not base_model.ready:
        blocked = BASE_MISSING_MESSAGE
    elif missing:
        blocked = training_service.packages_missing_message(missing)
    else:
        blocked = _data_problem(data)
        if data.fact_queries and data.leak_groups:
            blocked = "학습과 평가에 같은 근거가 있습니다. 분할을 확인하세요."
        if not blocked and recommended is None:
            blocked = NO_DEVICE_FITS_MESSAGE
    return TrainingPlan(
        base_model=base_model.name,
        base_ready=base_model.ready,
        bases=base_models.list_base_models(settings, default=base_models.BGE_M3),
        missing_packages=missing,
        train_queries=len(data.train),
        fact_queries=data.fact_queries,
        dev_queries=len(data.dev),
        eval_queries=len(data.eval),
        documents=len(data.documents),
        dropped=data.dropped,
        negatives=sum(len(row.negatives) for row in (*data.train, *data.dev)),
        short_negatives=sum(1 for row in data.train if len(row.negatives) < chosen.negatives),
        synthetic_eval=sum(1 for row in data.eval if row.synthetic),
        split_leaks=leak_groups,
        splits=await splits.training_split_reads(
            db,
            dataset_id=dataset_id,
            roles=roles,
            counts=(await split_counts(db, dataset_ids={dataset_id}))[dataset_id],
        ),
        settings=chosen,
        auto=auto,
        manual=[key for key in SETTING_KEYS if key in manual],
        device_auto=device_auto,
        longest_query=longest_query,
        longest_doc=longest_doc,
        length_check=check_inputs(data, base_model, chosen),
        tokens_by=tokens_by,
        devices=fits,
        has_base_score=_matches_base(has_base, chosen, base_model.revision),
        base_seconds=base_seconds(documents=len(data.documents), settings=chosen, base=base_model),
        data_key=data.data_key,
        blocked=blocked,
        keep_files=await training_service.get_keep_files(db, dataset_id=dataset_id),
    )


# ---------- 시작 (API) ----------


async def latest_training_run(db: AsyncSession, *, dataset_id: int) -> HelperRun | None:
    """데이터셋의 마지막 학습 에이전트 실행."""
    return await helper_service.latest_run(
        db,
        module=retrieval_service.MODULE_NAME,
        dataset_id=dataset_id,
        kind=HelperRunKind.TRAINING,
    )


async def start_training(
    db: AsyncSession,
    *,
    dataset_id: int,
    device: str,
    manual: dict[str, Any] | None = None,
    base: str | None = None,
    keep_files: int | None = None,
    chosen_splits: list[str] | None = None,
    method: str = "standard",
) -> HelperRun:
    """학습을 시작한다(한 번 학습). manual은 직접 정한 칸, base는 베이스 모델(없으면 bge-m3),
    keep_files는 체크포인트를 남길 버전 수(없으면 이 데이터셋에 정한 수 · 지난번 값),
    chosen_splits는 분할마다 자리('분할 번호:자리', 없으면 분할 이름으로 짐작).

    데이터셋 · 베이스 모델이 없으면 NotFoundError, 베이스 모델 · 질의 · 평가셋이 모자라거나 장치가 없거나 들어가지 않거나
    범위를 넘으면 InvalidInputError, 에이전트(데이터 · 학습)가 도는 중이면 ConflictError.
    """
    if keep_files is not None:
        training_service.check_keep_files(keep_files)
    plan = await training_plan(
        db,
        dataset_id=dataset_id,
        manual=manual,
        device=device,
        base=base,
        chosen_splits=chosen_splits,
    )
    if plan.blocked is not None:
        raise InvalidInputError(plan.blocked)
    if method == "fact_lora_v1" and not plan.fact_queries:
        raise InvalidInputError("핵심 사실에서 채택한 학습 질문이 필요합니다.")
    if plan.fact_queries and plan.split_leaks:
        raise InvalidInputError("분할이 겹칩니다. 학습 전에 데이터 분할에서 누수를 해결하세요.")
    fit = next(row for row in plan.devices if row.key == device)
    if fit.fit == "no":
        raise InvalidInputError(NO_FIT_MESSAGE.format(device=device))
    run = helper_service.new_run(
        module=retrieval_service.MODULE_NAME,
        dataset_id=dataset_id,
        model=plan.base_model,
        steps=[{"key": PLAN_KEY, "no": 0, "title": "계획", "status": "todo"}],
        kind=HelperRunKind.TRAINING,
    )
    db.add(run)
    # 같은 데이터셋에 도는 에이전트(데이터 · 학습)가 있으면 부분 UNIQUE가 막는다.
    await flush_or_conflict(db, message=ALREADY_RUNNING_MESSAGE)
    job = await jobs.enqueue_job(
        db,
        module=retrieval_service.MODULE_NAME,
        kind=TRAINING_JOB_KIND,
        params={
            "run_id": run.id,
            "device": device,
            # 시작할 때 정한 설정(그 장치에서 학습 에이전트의 값 + 직접 정한 칸)
            "settings": {**asdict(plan.settings), "method": method},
            "manual": plan.manual,
            "base": plan.base_model,
            # 분할마다 자리(계획과 같은 분할로 학습 · 평가한다)
            "splits": splits.role_texts({row.id: row.role for row in plan.splits}),
        },
        dataset_id=dataset_id,
    )
    run.job_id = job.id
    await training_service.remember_keep_files(
        db, count=keep_files or plan.keep_files, dataset_id=dataset_id
    )
    await db.commit()
    return await helper_service.get_run(db, run_id=run.id)


# ---------- 읽기 (API) ----------


async def job_progress(db: AsyncSession, *, run: HelperRun | None) -> dict[str, Any] | None:
    """도는 학습의 작업 진행 (단계 · 한 수 · 전체 · 단계 시작 시각)."""
    if run is None or run.job_id is None or run.status != HelperRunStatus.RUNNING:
        return None
    job = await db.get(Job, run.job_id, populate_existing=True)
    if job is None:
        return None
    result = job.result or {}
    return {
        "status": job.status,
        "phase": result.get("phase"),
        "phase_started_at": result.get("phase_started_at"),
        "done": job.progress_done,
        "total": job.progress_total,
        "params": job.params,
        "started_at": job.started_at.isoformat() if job.started_at else None,
    }


async def base_scores(db: AsyncSession, *, dataset_id: int) -> list[BaseScore]:
    """이 데이터셋의 베이스 점수들(데이터 지문 · 베이스 모델마다 하나, 새것부터)."""
    return list(
        await db.scalars(
            select(BaseScore)
            .where(BaseScore.dataset_id == dataset_id)
            .order_by(BaseScore.created_at.desc(), BaseScore.id.desc())
        )
    )


async def _base_score(
    db: AsyncSession, *, dataset_id: int, base: str, key: str
) -> BaseScore | None:
    return await db.scalar(
        select(BaseScore).where(
            BaseScore.dataset_id == dataset_id,
            BaseScore.base_model == base,
            BaseScore.data_key == key,
        )
    )


@dataclass(frozen=True)
class ResultRow:
    """평가 질의 하나의 결과(버전 페이지의 평가 결과 표)."""

    query_id: int
    text: str
    # 첫 정답 순위 · 같은 데이터의 베이스 순위(없으면 None) · nDCG@10
    rank: int
    base_rank: int | None
    ndcg: float
    # 위 1 문서: 번호 · 글(잘림) · 판정 등급(없으면 None, 0이면 오답) · 점수
    top_id: int | None
    top_text: str
    top_grade: int | None
    top_score: float | None


@dataclass(frozen=True)
class ResultPage:
    """평가 결과 한 쪽과 거르기마다 수."""

    rows: list[ResultRow]
    total: int
    counts: dict[str, int]


async def get_version(db: AsyncSession, *, dataset_id: int, number: int) -> TrainedModel:
    """이 데이터셋의 검색 버전. 데이터셋 · 버전이 없으면 NotFoundError."""
    await retrieval_service.get_dataset(db, dataset_id=dataset_id)
    return await training_service.get_model(db, dataset_id=dataset_id, number=number)


async def model_results(
    db: AsyncSession,
    *,
    dataset_id: int,
    number: int,
    result: str = RESULT_ALL,
    limit: int = 50,
    offset: int = 0,
) -> ResultPage:
    """버전의 평가 결과(나쁜 순: 첫 정답 순위가 큰 것부터). 버전이 없으면 NotFoundError."""
    model = await get_version(db, dataset_id=dataset_id, number=number)
    base = await _base_score(
        db, dataset_id=dataset_id, base=model.base_model, key=model.data_key or ""
    )
    base_ranks = {int(k): int(v) for k, v in ((base.ranks if base else None) or {}).items()}
    conditions = [ModelResult.trained_model_id == model.id]
    counts = {
        RESULT_ALL: await _count(db, *conditions),
        RESULT_NOT_FIRST: await _count(db, *conditions, ModelResult.rank > 1),
        RESULT_MISS: await _count(db, *conditions, ModelResult.rank > RANK_AT),
    }
    if result == RESULT_NOT_FIRST:
        conditions.append(ModelResult.rank > 1)
    elif result == RESULT_MISS:
        conditions.append(ModelResult.rank > RANK_AT)
    found = list(
        await db.execute(
            select(ModelResult, Query.text)
            .join(Query, Query.id == ModelResult.query_id)
            .where(*conditions)
            .order_by(ModelResult.rank.desc(), ModelResult.query_id)
            .limit(limit)
            .offset(offset)
        )
    )
    top_ids = {int(item.top[0][0]) for item, _text in found if item.top}
    texts = await _document_texts(db, top_ids)
    grades = await _grades(
        db, [(item.query_id, int(item.top[0][0])) for item, _ in found if item.top]
    )
    rows = []
    for item, text in found:
        top = item.top[0] if item.top else None
        top_id = int(top[0]) if top else None
        rows.append(
            ResultRow(
                query_id=item.query_id,
                text=text,
                rank=item.rank,
                base_rank=base_ranks.get(item.query_id),
                ndcg=item.ndcg,
                top_id=top_id,
                top_text=_snippet(texts.get(top_id, "")) if top_id else "",
                top_grade=grades.get((item.query_id, top_id)) if top_id else None,
                top_score=float(top[1]) if top else None,
            )
        )
    return ResultPage(rows=rows, total=counts.get(result, counts[RESULT_ALL]), counts=counts)


@dataclass(frozen=True)
class RankedDocument:
    """질의 하나의 위 문서 하나(곁 패널 · 써 보기)."""

    rank: int
    document_id: int
    score: float
    text: str
    # 판정 등급(없으면 None, 0이면 오답) · 정답의 중복 묶음에 든 문서인지
    grade: int | None
    near_duplicate: bool


@dataclass(frozen=True)
class ResultDetail:
    """평가 질의 하나의 위 10과 정답들의 순위."""

    query_id: int
    text: str
    rank: int
    base_rank: int | None
    ndcg: float
    top: list[RankedDocument]
    # 정답 문서마다 (번호, 등급, 순위, 글)
    positives: list[tuple[int, int, int, str]]


async def result_detail(
    db: AsyncSession, *, dataset_id: int, number: int, query_id: int
) -> ResultDetail:
    """버전의 평가 질의 하나 자세히. 버전 · 결과가 없으면 NotFoundError."""
    model = await get_version(db, dataset_id=dataset_id, number=number)
    item = await db.scalar(
        select(ModelResult).where(
            ModelResult.trained_model_id == model.id, ModelResult.query_id == query_id
        )
    )
    if item is None:
        raise NotFoundError(NO_RESULT_MESSAGE)
    text = await db.scalar(select(Query.text).where(Query.id == query_id)) or ""
    base = await _base_score(
        db, dataset_id=dataset_id, base=model.base_model, key=model.data_key or ""
    )
    base_rank = ((base.ranks if base else None) or {}).get(str(query_id))
    positives = {int(k): int(v) for k, v in (item.positives or {}).items()}
    document_ids = {int(doc) for doc, _score in item.top} | set(positives)
    texts = await _document_texts(db, document_ids)
    grades = await _grades(db, [(query_id, document_id) for document_id in document_ids])
    group_of = await retrieval_service.duplicate_groups(db, dataset_id=dataset_id)
    positive_groups = {group_of.get(doc, doc) for doc in positives}
    top = [
        RankedDocument(
            rank=index + 1,
            document_id=int(doc),
            score=float(score),
            text=_snippet(texts.get(int(doc), "")),
            grade=grades.get((query_id, int(doc))),
            near_duplicate=int(doc) not in positives
            and group_of.get(int(doc), int(doc)) in positive_groups,
        )
        for index, (doc, score) in enumerate(item.top)
    ]
    return ResultDetail(
        query_id=query_id,
        text=text,
        rank=item.rank,
        base_rank=int(base_rank) if base_rank is not None else None,
        ndcg=item.ndcg,
        top=top,
        positives=[
            (doc, grades.get((query_id, doc)) or 1, rank, _snippet(texts.get(doc, "")))
            for doc, rank in sorted(positives.items(), key=lambda pair: pair[1])
        ],
    )


@dataclass(frozen=True)
class GroupRow:
    """묶음 하나의 점수(버전 페이지의 묶음별)."""

    key: str
    queries: int
    ndcg: float
    recall: float
    misses: int


async def result_groups(
    db: AsyncSession, *, dataset_id: int, number: int, by: str
) -> list[GroupRow]:
    """버전의 평가 결과를 묶음(length: 질의 길이 · cluster: 정답 문서의 뜻 분석 무리)마다. 버전이 없으면 NotFoundError."""
    model = await get_version(db, dataset_id=dataset_id, number=number)
    found = list(
        await db.execute(
            select(ModelResult, Query.text)
            .join(Query, Query.id == ModelResult.query_id)
            .where(ModelResult.trained_model_id == model.id)
        )
    )
    cluster_of: dict[int, int] = {}
    if by == "cluster":
        analysis = await retrieval_service.latest_done_analysis(db, dataset_id=dataset_id)
        if analysis is not None:
            cluster_of = {
                int(document_id): int(cluster)
                for document_id, cluster in await db.execute(
                    select(MapPoint.document_id, MapPoint.cluster).where(
                        MapPoint.analysis_id == analysis.id, MapPoint.document_id.is_not(None)
                    )
                )
            }
    buckets: dict[str, list[ModelResult]] = {}
    for item, text in found:
        if by == "cluster":
            first = min((item.positives or {}).items(), key=lambda pair: pair[1], default=None)
            cluster = cluster_of.get(int(first[0])) if first else None
            key = f"{cluster + 1}" if cluster is not None else "—"
        else:
            key = _length_key(len(text.split()))
        buckets.setdefault(key, []).append(item)
    order = [key for key, _low, _high in LENGTH_BUCKETS] if by != "cluster" else sorted(buckets)
    rows = []
    for key in order:
        items = buckets.get(key, [])
        if not items:
            continue
        rows.append(
            GroupRow(
                key=key,
                queries=len(items),
                ndcg=round(sum(i.ndcg for i in items) / len(items), 4),
                recall=round(sum(i.recall for i in items) / len(items), 4),
                misses=sum(1 for i in items if i.rank > RANK_AT),
            )
        )
    return rows


@dataclass(frozen=True)
class SearchHit:
    """써 보기의 위 문서 하나."""

    rank: int
    document_id: int
    score: float
    text: str
    # 같은 질의가 데이터에 있으면 그 판정 등급(없으면 None)
    grade: int | None


@dataclass(frozen=True)
class SearchAnswer:
    """써 보기 한 번의 결과."""

    text: str
    hits: list[SearchHit]
    tokens: int
    cut: int
    ms: float
    max_len: int
    # 찾은 문서 풀의 크기(학습 때 문서 수) · 지금 문서 수(다르면 학습 뒤 문서가 바뀜)
    documents: int
    documents_now: int
    # 같은 질의가 데이터에 있으면 그 번호 · 분할 이름
    query_id: int | None
    split: str | None


async def search(
    db: AsyncSession, *, dataset_id: int, number: int, text: str, top: int
) -> SearchAnswer:
    """로드한 버전으로 질의 하나를 찾는다(학습이 끝날 때 저장한 문서 벡터에서). 같은 질의가 있으면 판정을 붙인다.

    버전이 없으면 NotFoundError, 검색 버전이 아니거나 위 문서 수가 범위 밖이면 InvalidInputError,
    로드되어 있지 않거나 준비 전이면 ConflictError, 모델 서버가 답하지 않으면 ExternalServiceError.
    """
    await get_version(db, dataset_id=dataset_id, number=number)
    result = await serving.search(db, dataset_id=dataset_id, number=number, texts=[text], top=top)
    row = result.rows[0]
    query = (
        await db.execute(
            select(Query.id, Split.name)
            .outerjoin(Split, Split.id == Query.split_id)
            .where(
                Query.dataset_id == dataset_id,
                Query.text_hash == make_text_hash(text),
                retrieval_service.QUERY_ACTIVE,
            )
        )
    ).first()
    document_ids = {document for document, _score in row.hits}
    texts = await _document_texts(db, document_ids)
    grades = await _grades(db, [(query.id, document) for document in document_ids]) if query else {}
    documents_now = await db.scalar(
        select(func.count())
        .select_from(Document)
        .where(Document.dataset_id == dataset_id, retrieval_service.DOCUMENT_ACTIVE)
    )
    return SearchAnswer(
        text=text,
        hits=[
            SearchHit(
                rank=index + 1,
                document_id=document,
                score=score,
                text=_snippet(texts.get(document, "")),
                grade=grades.get((query.id, document)) if query else None,
            )
            for index, (document, score) in enumerate(row.hits)
        ],
        tokens=row.tokens,
        cut=row.cut,
        ms=result.ms,
        max_len=result.max_len,
        documents=result.documents,
        documents_now=int(documents_now or 0),
        query_id=query.id if query else None,
        split=query[1] if query else None,
    )


async def _count(db: AsyncSession, *conditions: Any) -> int:
    return int(
        await db.scalar(select(func.count()).select_from(ModelResult).where(*conditions)) or 0
    )


async def _document_texts(db: AsyncSession, document_ids: set[int]) -> dict[int, str]:
    if not document_ids:
        return {}
    return {
        int(document_id): text
        for document_id, text in await db.execute(
            select(Document.id, retrieval_service.DOCUMENT_INPUT).where(
                Document.id == any_id(document_ids)
            )
        )
    }


async def _grades(db: AsyncSession, pairs: list[tuple[int, int]]) -> dict[tuple[int, int], int]:
    """(질의, 문서) 쌍마다 판정 등급(0 오답 · 1~3 정답). 판정이 없는 쌍은 뺀다."""
    if not pairs:
        return {}
    queries = {query for query, _doc in pairs}
    documents = {doc for _query, doc in pairs}
    return {
        (int(query), int(doc)): int(grade)
        for query, doc, grade in await db.execute(
            select(Judgment.query_id, Judgment.document_id, Judgment.grade).where(
                Judgment.query_id == any_id(queries), Judgment.document_id == any_id(documents)
            )
        )
    }


def _snippet(text: str) -> str:
    clean = " ".join(text.split())
    return clean if len(clean) <= SNIPPET_CHARS else clean[: SNIPPET_CHARS - 1] + "…"


def _length_key(words: int) -> str:
    for key, low, high in LENGTH_BUCKETS:
        if words >= low and (high is None or words <= high):
            return key
    return LENGTH_BUCKETS[-1][0]


# ---------- 점수 ----------


@dataclass(frozen=True)
class QueryScore:
    """평가 질의 하나의 점수."""

    rank: int
    ndcg: float
    recall: float
    reciprocal: float


def score_query(
    ranks: dict[int, int], grades: dict[int, int], units: dict[int, int] | None = None
) -> QueryScore:
    """정답들의 순위 · 등급 · 묶음(모두 문서 번호 → 값)으로 첫 정답 순위 · nDCG@10 · Recall@10 · 역순위@10.

    한 정답 묶음(units, 없으면 문서마다 하나)은 정답 하나로 센다: 묶음의 순위는 가장 위의 문서, 등급은 가장 높은 등급.
    묶음 안의 나머지 문서는 이득 없이 자리만 차지한다(운영 검색에서도 한 줄을 차지하므로).
    """
    unit_rank, unit_grade = answer_units(ranks, grades, units)
    first = min(unit_rank.values()) if unit_rank else 10**9
    within = [rank for rank in unit_rank.values() if rank <= RANK_AT]
    return QueryScore(
        rank=first,
        ndcg=round(unit_ndcg(unit_rank, unit_grade), 4),
        recall=round(len(within) / len(unit_grade), 4) if unit_grade else 0.0,
        reciprocal=round(1 / min(within), 4) if within else 0.0,
    )


def summarize(scores: list[QueryScore]) -> dict[str, Any]:
    """평가 질의 점수들의 평균(nDCG@10 · Recall@10 · MRR@10)과 정답 순위 칸 · 리더보드 지표."""
    count = len(scores) or 1
    ndcg = round(sum(s.ndcg for s in scores) / count, 4)
    recall = round(sum(s.recall for s in scores) / count, 4)
    mrr = round(sum(s.reciprocal for s in scores) / count, 4)
    buckets = {
        key: sum(1 for s in scores if s.rank >= low and (high is None or s.rank <= high))
        for key, low, high in RANK_BUCKETS
    }
    return {
        "ndcg_at_10": ndcg,
        "recall_at_10": recall,
        "mrr_at_10": mrr,
        "rank_buckets": buckets,
        "evaluated": len(scores),
        # 리더보드 지표(모델 화면이 이 차례로 보인다, 첫째가 주 지표)
        "board": [
            {"name": "nDCG@10", "value": ndcg},
            {"name": "Recall@10", "value": recall},
            {"name": "MRR@10", "value": mrr},
        ],
    }


# ---------- 학습 에이전트 실행 ----------


def _matches_base(base, settings, revision):
    return bool(
        base
        and base.metrics.get("inputs") == [settings.query_max_len, settings.doc_max_len, revision]
        and "per_query" in base.metrics
    )


MIN_ADOPTION_QUERIES = 30


def comparison(
    before: dict, after: dict, scores: list[QueryScore], data: TrainingData, check: dict
) -> dict:
    """Evaluate paired differences on the same held-out questions before promotion."""
    import statistics

    prior = before.get("per_query", {})
    differences = [
        s.ndcg - prior[str(row.query_id)]
        for row, s in zip(data.eval, scores, strict=True)
        if str(row.query_id) in prior
    ]
    n = len(differences)
    lower = (
        statistics.mean(differences) - 1.96 * statistics.stdev(differences) / math.sqrt(n)
        if n >= 2
        else None
    )
    reasons = []
    independent = {normalize_text(r.text).casefold() for r in data.eval if not r.synthetic}
    if len(independent) < MIN_ADOPTION_QUERIES or len(independent) != len(data.eval):
        reasons.append(
            f"중복과 합성 질문을 제외한 평가 질문을 {MIN_ADOPTION_QUERIES}개 이상 별도로 준비하세요."
        )
    if data.leak_groups:
        reasons.append("분할 사이에 겹치는 근거를 분리하세요.")
    if check["queries_cut"] or check["documents_cut"] or check["estimated"]:
        reasons.append("실제 토큰 수를 확인하고 입력 한도를 넘는 자료를 나누세요.")
    if not n or n != len(data.eval) or before.get("evaluated") != n:
        reasons.append("같은 질문으로 학습 전 점수를 다시 측정하세요.")
    elif lower is None or lower <= 0 or after["ndcg_at_10"] <= before["ndcg_at_10"]:
        reasons.append("정답 순위가 안정적으로 개선됐다고 보기 어렵습니다.")
    if after["recall_at_10"] < before.get("recall_at_10", 1):
        reasons.append("상위 10개에서 찾은 정답 비율이 떨어졌습니다.")
    return {
        "verified": not reasons,
        "reasons": reasons,
        "paired": n,
        "lower": lower,
        "wins": sum(v > 0 for v in differences),
        "losses": sum(v < 0 for v in differences),
    }


class LoopStopped(Exception):
    """사람이 멈추라고 해서 실행을 끝낸다."""


class TrainingLoop:
    """학습 에이전트 실행 한 번 (작업 실행기의 세션 하나). 사건마다 커밋해 화면이 바로 본다."""

    def __init__(
        self,
        db: AsyncSession,
        *,
        run: HelperRun,
        job_id: int,
        device: str,
        chosen: EmbeddingSettings,
        manual_keys: list[str],
        base: str,
        roles: splits.TrainingRoles | None,
        command: list[str] | None,
    ) -> None:
        self.db = db
        # 분할마다 이번 학습의 자리(시작할 때 정함, 없으면 분할 이름으로 짐작: 분할을 고르기 전에 넣은 작업)
        self.roles = roles
        self.run_id = run.id
        self.dataset_id = run.dataset_id
        self.job_id = job_id
        self.device = device
        # 시작할 때 정한 설정 · 사람이 직접 정한 칸 · 베이스 모델 이름
        self.method = "standard"
        self.chosen = chosen
        self.manual_keys = manual_keys
        self.base = base
        # 메모리 확인의 결과(버전의 settings.memory)
        self.probe: dict[str, Any] | None = None
        self.command = command
        self.steps: list[dict[str, Any]] = [dict(step) for step in run.steps]
        self.step_no = 0
        self.settings = get_settings()
        self.base_model = base_models.get_base_model(
            self.settings, self.base, default=base_models.BGE_M3
        )
        self.started = time.monotonic()
        self.model_id: int | None = None
        self.stop_reason = ""

    # ----- 말 · 단계 -----

    async def emit(self, kind: HelperEventKind, payload: dict[str, Any]) -> None:
        await helper_service.add_event(
            self.db, run_id=self.run_id, step=self.step_no, kind=kind, payload=payload
        )
        await self.db.commit()

    async def say(self, question: str, answer: str) -> None:
        await self.emit(HelperEventKind.SAY, {"text": question, "ask": True})
        await self.emit(HelperEventKind.SAY, {"text": answer, "ask": False})

    async def add_step(self, key: str, title: str, *, stage: int, stage_title: str) -> None:
        no = max((int(row["no"]) for row in self.steps), default=0) + 1
        self.steps.append(
            {
                "key": key,
                "no": no,
                "title": title,
                "status": "running",
                "stage": stage,
                "stage_title": stage_title,
                "facts": {"who": WHO_TRAINING},
            }
        )
        self.step_no = no
        await self.save_steps()

    async def update_step(self, key: str, **values: Any) -> None:
        row = next((item for item in self.steps if item["key"] == key), None)
        if row is not None:
            facts = values.pop("facts", None)
            row.update(values)
            if facts:
                row["facts"] = {**row.get("facts", {}), **facts}
        await self.save_steps()

    async def save_steps(self) -> None:
        await helper_service.set_steps(
            self.db, run_id=self.run_id, steps=self.steps, step_now=self.step_no
        )
        await self.db.commit()

    async def should_stop(self) -> bool:
        return await helper_service.is_stop_requested(self.db, run_id=self.run_id)

    def elapsed(self) -> float:
        return time.monotonic() - self.started

    # ----- 흐름 -----

    async def run(self) -> None:
        data = await training_data(self.db, dataset_id=self.dataset_id, roles=self.roles)
        if problem := _data_problem(data):
            raise ExternalServiceError(problem)
        if self.method == "fact_lora_v1" and not data.fact_queries:
            raise ExternalServiceError(
                "핵심 사실의 학습 질문이 변경되었습니다. 근거를 다시 확인하세요."
            )
        if data.fact_queries and data.leak_groups:
            raise ExternalServiceError("학습과 평가에 같은 근거가 있습니다. 분할을 확인하세요.")
        await self._plan(data)
        await self._probe(data)
        base = await self._base(data)
        await self._train(data, base)
        self.stop_reason = "한 번 학습"
        await self._finish(status=HelperRunStatus.DONE)

    def _base_folder(self) -> Path:
        base = self.base_model
        if base.folder is None:
            raise ExternalServiceError(BASE_MISSING_MESSAGE)
        return base.folder

    def _spec(self, data: TrainingData, *, mode: str, settings: EmbeddingSettings) -> dict:
        """학습 프로세스에 넘길 설정 파일 내용(문서는 차례로 가리킨다)."""
        index_of = data.index_of

        def train_row(row: QueryRow) -> dict[str, Any]:
            return {
                "text": row.text,
                **(
                    {
                        "grades": {
                            str(index_of[doc]): grade
                            for doc, grade in row.grades.items()
                            if doc in index_of
                        }
                    }
                    if self.method == "fact_lora_v1"
                    else {}
                ),
                "pos": [index_of[doc] for doc in row.grades if doc in index_of],
                "neg": [index_of[doc] for doc in row.negatives if doc in index_of],
                "skip": [index_of[doc] for doc in row.skip if doc in index_of],
            }

        def graded_row(row: QueryRow) -> dict[str, Any]:
            return {
                **train_row(row),
                "grades": {str(index_of[doc]): grade for doc, grade in row.grades.items()},
                # 정답 묶음: 검증 nDCG@10도 평가와 같게 한 묶음을 정답 하나로 센다
                "units": {str(index_of[doc]): unit for doc, unit in row.units.items()},
            }

        return {
            "task": training_service.TASK_EMBEDDING,
            "mode": mode,
            "method": self.method,
            "base": str(self._base_folder()),
            "device": self.device,
            "seed": SEED,
            "documents": [text for _id, text in data.documents],
            "document_ids": [document_id for document_id, _text in data.documents],
            "train": [train_row(row) for row in data.train],
            "dev": [graded_row(row) for row in data.dev],
            "eval": [graded_row(row) for row in data.eval],
            "temperature": TEMPERATURE,
            **asdict(settings),
        }

    async def _plan(self, data: TrainingData) -> None:
        chosen = self.chosen
        seconds = estimate_seconds(
            train=len(data.train),
            dev=len(data.dev),
            documents=len(data.documents),
            settings=chosen,
            base=self.base_model,
        ).get(self.device.split(":", 1)[0])
        await self.update_step(PLAN_KEY, status="running")
        who = f"직접 {len(self.manual_keys)}칸" if self.manual_keys else "설정 모두 학습 에이전트"
        await self.say(
            "무엇으로 어떻게 학습하나?",
            f"{self.base} {'다중 정답 LoRA' if self.method == 'fact_lora_v1' else '전체 층'} · 대조 학습 · 학습률 {rate_text(chosen.lr)} · 에폭 {chosen.epochs} · "
            f"배치 {chosen.batch} · 오답 {chosen.negatives} · 질의 {chosen.query_max_len} · "
            f"문서 {chosen.doc_max_len}토큰 · {who} · {self.device}",
        )
        estimate = f"약 {math.ceil(seconds / 60)}분" if seconds else "—"
        await self.say(
            "무엇으로 재나?",
            f"학습 질의 {len(data.train):,} · 검증 {len(data.dev):,} · 평가 질의 {len(data.eval):,} · "
            f"문서 {len(data.documents):,}에서 순위 · nDCG@10 · 모델 {estimate}",
        )
        await self.update_step(PLAN_KEY, status="done", facts={"time": _clock(self.elapsed())})

    async def _run(
        self, spec: dict[str, Any], *, work_dir: Path, key: str, phase: str
    ) -> dict[str, Any]:
        """학습 프로세스를 돌린다. 진행을 작업 기록 · 단계 줄에 적고, 멈추라고 하면 LoopStopped."""
        await jobs.start_phase(self.db, job_id=self.job_id, phase=phase, total=None)
        await self.db.commit()
        written = {"at": 0.0}

        async def on_progress(message: dict[str, Any]) -> None:
            now = time.monotonic()
            if now - written["at"] < PROGRESS_WRITE_S:
                return
            written["at"] = now
            done = int(message.get("done") or 0)
            total = int(message.get("total") or 0) or None
            if message.get("phase") == "train":
                await jobs.set_progress(self.db, job_id=self.job_id, done=done, total=total)
                percent = f"{min(99, round(done * 100 / total))}%" if total else ""
                await self.update_step(key, plan=percent)

        try:
            return await training_service.run_trainer(
                spec,
                work_dir=work_dir,
                on_progress=on_progress,
                should_stop=self.should_stop,
                command=self.command,
            )
        except training_service.TrainingStopped:
            raise LoopStopped from None

    async def _probe(self, data: TrainingData) -> None:
        """메모리 확인: 가장 긴 질의 · 문서들로 배치 하나를 두 걸음 먼저 돌린다. 모자라면 배치를 반으로 줄여 다시 본다."""
        key = "probe"
        await self.add_step(key, "메모리 확인", stage=0, stage_title="설정")
        work_dir = training_service.model_folder(
            self.settings, dataset_id=self.dataset_id, number=0
        ).with_name(f"probe-{self.run_id}")
        started = time.monotonic()
        batch = self.chosen.batch
        halved = 0
        try:
            while True:
                await self.update_step(key, plan=f"배치 {batch}")
                spec = self._spec(data, mode="probe", settings=replace(self.chosen, batch=batch))
                result = await self._run(spec, work_dir=work_dir, key=key, phase="메모리 확인")
                if result.get("ok"):
                    break
                can_halve = "batch" not in self.manual_keys and batch // 2 >= MIN_PROBE_BATCH
                if not can_halve:
                    raise ExternalServiceError(
                        PROBE_FAILED_MESSAGE.format(
                            device=self.device, batch=batch, max_len=self.chosen.doc_max_len
                        )
                    )
                await self.say(
                    "메모리가 버티나?",
                    f"배치 {batch} · 문서 {self.chosen.doc_max_len}토큰에서 모자람 → 배치 {batch // 2}로 다시 봄",
                )
                batch //= 2
                halved += 1
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)
        self.chosen = replace(self.chosen, batch=batch)
        peak = int(result.get("peak_bytes") or 0)
        self.probe = {
            "batch": batch,
            "doc_max_len": self.chosen.doc_max_len,
            "tokens": int(result.get("tokens") or 0),
            "peak_bytes": peak,
            "halved": halved,
        }
        memory = f"최대 {peak / 1024**3:.1f}GB" if peak else "메모리는 재지 않음(CPU)"
        await self.say(
            "끝까지 돌 수 있나?",
            f"가장 긴 {batch}질의 · 문서 {batch * (1 + self.chosen.negatives)}개로 두 걸음 · {memory} · 버팀",
        )
        await self.update_step(
            key, status="done", plan="", facts={"time": _clock(time.monotonic() - started)}
        )

    async def _base(self, data: TrainingData) -> BaseScore:
        """베이스 재기: 같은 데이터 지문 · 베이스 모델의 점수가 없으면 학습 없이 한 번 잰다(리더보드의 '베이스' 줄)."""
        found = await _base_score(
            self.db, dataset_id=self.dataset_id, base=self.base, key=data.data_key
        )
        if _matches_base(found, self.chosen, self.base_model.revision):
            return found
        key = "base"
        await self.add_step(key, "베이스 재기", stage=0, stage_title="설정")
        work_dir = training_service.model_folder(
            self.settings, dataset_id=self.dataset_id, number=0
        ).with_name(f"base-{self.run_id}")
        try:
            result = await self._run(
                self._spec(data, mode="eval", settings=self.chosen),
                work_dir=work_dir,
                key=key,
                phase="베이스 재기",
            )
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)
        scores = [
            score_query({int(k): int(v) for k, v in item["ranks"].items()}, *_indexed(row, data))
            for item, row in zip(result["eval"], data.eval, strict=True)
        ]
        metrics = summarize(scores)
        metrics["seconds"] = result.get("seconds")
        metrics["inputs"] = [
            self.chosen.query_max_len,
            self.chosen.doc_max_len,
            self.base_model.revision,
        ]
        metrics["per_query"] = {
            str(r.query_id): s.ndcg for r, s in zip(data.eval, scores, strict=True)
        }
        statement = pg_insert(BaseScore).values(
            dataset_id=self.dataset_id,
            base_model=self.base,
            data_key=data.data_key,
            metrics=metrics,
            ranks={
                str(row.query_id): score.rank for row, score in zip(data.eval, scores, strict=True)
            },
        )
        statement = statement.on_conflict_do_update(
            index_elements=["dataset_id", "base_model", "data_key"],
            set_={
                "metrics": statement.excluded.metrics,
                "ranks": statement.excluded.ranks,
                "created_at": func.now(),
            },
        )
        await self.db.execute(statement)
        await self.db.commit()
        if found is not None:
            await self.db.refresh(found)
        stored = await _base_score(
            self.db, dataset_id=self.dataset_id, base=self.base, key=data.data_key
        )
        assert stored is not None
        await self.say(
            "학습하지 않으면 얼마나 찾나?",
            f"{self.base} 그대로 · nDCG@10 {metrics['ndcg_at_10']:.3f} · "
            f"Recall@10 {metrics['recall_at_10']:.3f} · MRR@10 {metrics['mrr_at_10']:.3f}",
        )
        await self.update_step(
            key, status="done", facts={"time": _clock(float(result.get("seconds") or 0))}
        )
        return stored

    async def _train(self, data: TrainingData, base: BaseScore) -> TrainedModel:
        """버전 하나를 학습하고 평가 질의로 잰다."""
        number = await training_service.next_number(self.db, dataset_id=self.dataset_id)
        key = f"train-{number}"
        await self.add_step(key, f"학습 #{number}", stage=1, stage_title=f"모델 #{number}")
        chosen = self.chosen
        settings = {
            "task": training_service.TASK_EMBEDDING,
            **asdict(chosen),
            "method": self.method,
            "fact_queries": data.fact_queries,
            "corpus_key": data.corpus_key,
            "temperature": TEMPERATURE,
            "seed": SEED,
            "eval_share": await splitting.eval_share(self.db, dataset_id=self.dataset_id),
            # 자리마다 분할 이름 (버전 페이지가 어느 분할로 학습 · 검증 · 평가했는지 보인다)
            "splits": await splits.role_names(
                self.db,
                dataset_id=self.dataset_id,
                roles=self.roles or await training_roles(self.db, dataset_id=self.dataset_id),
            ),
            # 사람이 직접 정한 칸 (버전 페이지 · 리더보드가 '직접'으로 보인다)
            "manual": [k for k in SETTING_KEYS if k in self.manual_keys],
            **({"memory": self.probe} if self.probe else {}),
            "documents": len(data.documents),
            "dev_queries": len(data.dev),
            # 모델 서버가 쓰는 질의 최대 길이(분류 버전의 max_len 자리)
            "max_len": chosen.query_max_len,
        }
        model = TrainedModel(
            dataset_id=self.dataset_id,
            module=retrieval_service.MODULE_NAME,
            number=number,
            run_id=self.run_id,
            status=TrainingStatus.RUNNING.value,
            base_model=self.base,
            device=self.device,
            settings=settings,
            train_count=len(data.train) + len(data.dev),
            eval_count=len(data.eval),
            data_key=data.data_key,
            started_at=datetime.now(UTC),
        )
        self.db.add(model)
        await self.db.commit()
        self.model_id = model.id
        work_dir = training_service.model_folder(
            self.settings, dataset_id=self.dataset_id, number=number
        )
        try:
            result = await self._run(
                self._spec(data, mode="train", settings=chosen),
                work_dir=work_dir,
                key=key,
                phase=f"학습 #{number}",
            )
        except LoopStopped:
            model.status = TrainingStatus.STOPPED.value
            model.finished_at = datetime.now(UTC)
            await self.db.commit()
            raise
        except ExternalServiceError as error:
            model.status = TrainingStatus.FAILED.value
            model.error = error.message
            model.finished_at = datetime.now(UTC)
            await self.db.commit()
            raise
        scores = []
        values = []
        index_ids = [document_id for document_id, _text in data.documents]
        for item, row in zip(result["eval"], data.eval, strict=True):
            ranks = {int(k): int(v) for k, v in item["ranks"].items()}
            score = score_query(ranks, *_indexed(row, data))
            scores.append(score)
            values.append(
                {
                    "trained_model_id": model.id,
                    "query_id": row.query_id,
                    "rank": score.rank,
                    "ndcg": score.ndcg,
                    "recall": score.recall,
                    "top": [[index_ids[int(index)], float(value)] for index, value in item["top"]],
                    "positives": {
                        str(index_ids[int(index)]): int(rank) for index, rank in ranks.items()
                    },
                }
            )
        if values:
            await self.db.execute(pg_insert(ModelResult), values)
        metrics = summarize(scores)
        metrics.update(
            {
                "curve": result.get("curve") or {},
                "ndcg_curve": result.get("ndcg") or [],
                # 리더보드의 에폭 그림이 가장 좋은 에폭을 표시한다(분류는 폴드마다, 여기는 하나)
                "best_epochs": [result.get("best_epoch")] if result.get("best_epoch") else [],
                "seconds": result.get("seconds"),
                "peak_bytes": result.get("peak_bytes"),
                "pooling": result.get("pooling"),
                "synthetic_eval": sum(1 for row in data.eval if row.synthetic),
                # 같은 데이터 · 같은 베이스 모델을 학습 없이 잰 점수(버전 페이지의 '베이스')
                "base": {
                    "ndcg_at_10": base.metrics.get("ndcg_at_10"),
                    "recall_at_10": base.metrics.get("recall_at_10"),
                    "mrr_at_10": base.metrics.get("mrr_at_10"),
                    "rank_buckets": base.metrics.get("rank_buckets"),
                },
            }
        )
        check = check_inputs(data, self.base_model, chosen)
        metrics["length_check"] = check
        metrics["comparison"] = comparison(base.metrics, metrics, scores, data, check)
        model.metrics = metrics
        model.score = metrics["ndcg_at_10"]
        model.kept = True
        model.status = TrainingStatus.DONE.value
        model.finished_at = datetime.now(UTC)
        model.folder = str(work_dir.relative_to(self.settings.storage_path) / "model")
        await self.db.commit()
        await self.update_step(
            key, status="done", plan="", facts={"time": _clock(float(result.get("seconds") or 0))}
        )
        gain = metrics["ndcg_at_10"] - float(base.metrics.get("ndcg_at_10") or 0)
        await self.say(
            f"#{number}은 얼마나 찾나?",
            f"nDCG@10 {metrics['ndcg_at_10']:.3f}(베이스 {gain:+.3f}) · Recall@10 "
            f"{metrics['recall_at_10']:.3f} · MRR@10 {metrics['mrr_at_10']:.3f} · "
            f"1위 {metrics['rank_buckets']['1']}/{metrics['evaluated']}",
        )
        verdict = metrics["comparison"]
        await self.say(
            "대표 모델로 사용할 수 있나요?",
            "학습 전보다 개선되어 대표 후보입니다."
            if verdict["verified"]
            else "채택 보류 · " + " ".join(verdict["reasons"]),
        )
        return model

    async def _finish(self, *, status: HelperRunStatus, message: str | None = None) -> None:
        """남길 것 밖의 체크포인트를 지우고, 보고를 적고 끝낸다."""
        await model_catalog.prune_checkpoints(
            self.db, settings=self.settings, dataset_id=self.dataset_id
        )
        no = max((int(row["no"]) for row in self.steps), default=0) + 1
        self.steps.append({"key": REPORT_KEY, "no": no, "title": "보고", "status": "running"})
        self.step_no = no
        await self.save_steps()
        await self._report()
        await self.update_step(REPORT_KEY, status="done")
        await helper_service.finish_run(self.db, run_id=self.run_id, status=status, error=message)
        await self.db.commit()

    async def _report(self) -> None:
        model = (
            await self.db.get(TrainedModel, self.model_id, populate_existing=True)
            if self.model_id
            else None
        )
        metrics = (model.metrics if model is not None else None) or {}
        base = metrics.get("base") or {}

        def text(value: Any) -> str:
            return f"{float(value):.3f}" if isinstance(value, (int, float)) else "—"

        name = f"#{model.number} {text(model.score)}" if model is not None else "—"
        payload = {
            "title": "보고 · 학습",
            "overall": [f"베이스 {text(base.get('ndcg_at_10'))}", name],
            "overall_grade": ["good", "good"],
            "counts": None,
            "kpi": [
                {
                    "name": "nDCG@10",
                    "from": text(base.get("ndcg_at_10")),
                    "to": text(metrics.get("ndcg_at_10")),
                },
                {
                    "name": "Recall@10",
                    "from": text(base.get("recall_at_10")),
                    "to": text(metrics.get("recall_at_10")),
                },
                {
                    "name": "MRR@10",
                    "from": text(base.get("mrr_at_10")),
                    "to": text(metrics.get("mrr_at_10")),
                },
            ],
            "rows": [],
            "more": 0,
            "changed": "",
            "cost": {"llm": 0, "decision_model": 0, "time": _clock(self.elapsed())},
        }
        await self.emit(HelperEventKind.REPORT, payload)
        if self.stop_reason:
            await self.emit(
                HelperEventKind.NOTICE, {"text": f"끝냄 · {self.stop_reason}", "tone": "info"}
            )


def _indexed(row: QueryRow, data: TrainingData) -> tuple[dict[int, int], dict[int, int]]:
    """질의의 정답 등급 · 정답 묶음을 문서 차례(학습 프로세스의 번호)로."""
    index_of = data.index_of
    grades = {index_of[doc]: grade for doc, grade in row.grades.items() if doc in index_of}
    units = {index_of[doc]: unit for doc, unit in row.units.items() if doc in index_of}
    return grades, units


async def run_training(
    db: AsyncSession,
    *,
    run_id: int,
    job_id: int,
    device: str,
    settings: dict[str, Any],
    manual_keys: list[str] | None = None,
    base: str | None = None,
    split_roles: list[str] | None = None,
    command: list[str] | None = None,
) -> None:
    """학습 에이전트 실행 한 번을 끝까지 돈다. settings는 시작할 때 정한 설정, split_roles는 분할마다 자리
    ('분할 번호:자리', 없으면 분할 이름으로 짐작)다. 멈춤 · 실패는 실행 상태와 알림으로 남긴다."""
    run = await helper_service.get_run(db, run_id=run_id)
    if run.status != HelperRunStatus.RUNNING:
        return
    loop = TrainingLoop(
        db,
        run=run,
        job_id=job_id,
        device=device,
        chosen=EmbeddingSettings(
            **{item.name: settings[item.name] for item in fields(EmbeddingSettings)}
        ),
        manual_keys=list(manual_keys or []),
        base=base or base_models.BGE_M3.name,
        roles=splits.parse_roles(split_roles) if split_roles else None,
        command=command,
    )
    try:
        loop.method = settings.get("method", "standard")
        await loop.run()
    except LoopStopped:
        await db.rollback()
        await training_service.stop_unfinished(db, dataset_id=loop.dataset_id)
        await db.commit()
        await end_run(db, run_id=run_id, status=HelperRunStatus.STOPPED, message="멈춤")
    except ExternalServiceError as error:
        await training_service.stop_unfinished(db, dataset_id=loop.dataset_id)
        await db.commit()
        await end_run(db, run_id=run_id, status=HelperRunStatus.FAILED, message=error.message)


async def fail_training(db: AsyncSession, *, run_id: int, message: str) -> None:
    """너무 여러 번 끊긴 학습을 실패로 둔다(작업 실행기의 뒷정리)."""
    run = await helper_service.get_run(db, run_id=run_id)
    await training_service.stop_unfinished(db, dataset_id=run.dataset_id)
    await db.commit()
    await end_run(db, run_id=run_id, status=HelperRunStatus.FAILED, message=message)


def _clock(seconds: float) -> str:
    total = int(seconds)
    return f"{total // 60}:{total % 60:02d}"
