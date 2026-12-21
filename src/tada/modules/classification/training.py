"""분류 학습: 학습 에이전트가 문장 분류 모델을 학습하고, 모델이 틀린 문장을 데이터 에이전트의 일로 넘겨 고친 뒤
다시 학습한다(되풀이 학습). 데이터셋 화면의 학습 모드(진행 · 모델 · 틀린 것 · 평가셋)가 읽는다.

사람은 장치(와 시간)를 고르고, 설정(학습률 · 최대 에폭 · 배치 · 최대 길이 · 폴드)은 학습 에이전트에 맡기거나
칸마다 직접 정한다(직접 정한 칸만 사람의 값, 나머지는 학습 에이전트의 값). 되풀이 학습은 모든 버전이 같은 설정이다:
데이터와 설정을 한 회차에 함께 바꾸면 점수가 바뀐 까닭을 가를 수 없다. 학습 에이전트가 정하는 것:
- 바탕 모델: 고른 베이스 모델(기본 kcbert-large, system/base_models)의 전체 층과 분류 머리를 미세 조정한다(임베딩은 얼림).
- 학습률: 학습률을 직접 정하지 않았으면 첫 버전 전에 '설정 찾기'로 후보를 실제로 학습해 교차 검증 점수로 고른다
  (성능에 가장 큰 설정이라 고르는 데 시간을 쓴다. 후보를 걸러 가며 재 버전 하나의 약 1.3배).
- 나누기: 평가셋은 데이터 쪽에서 문장마다 정한 분할(splitting)을 쓴다. 학습 에이전트는 평가셋을 고치지 않는다
  (데이터 쪽 · 사람은 고친다). 학습 쪽은 묶음 열쇠의 해시로 폴드를 나눈다(같은 글 · 근접 중복이 한 폴드에 든다).
- 에폭: 폴드마다 검증 손실이 나빠지면 멈추고, 마지막 학습은 폴드들이 고른 에폭(중간값)만큼 한다.

회차 하나 (모델 버전 #n):
1. 학습 → 평가셋 점수(매크로 F1)
2. 결정: 가장 좋은 버전보다 MIN_GAIN 넘게 나쁘고, 평가셋에서 두 버전이 엇갈린 문장의 부호 검정으로도 우연이라 보기 어려우면
   앞 회차의 고치기를 되돌린다(데이터 되돌림). 되돌린 문장은 사람 확인으로.
3. 틀린 것 나누기(평가셋 밖, 교차 검증 예측): 모델이 다른 라벨을 확신하고 판정 모델도 그 라벨을 고르면 데이터 탓,
   판정 모델이 지금 라벨을 고르거나 모델이 확신하지 않으면 모델 탓, 나머지는 애매(사람 확인).
4. 데이터 탓 가운데 확신이 큰 것부터 절반까지만 라벨을 고친다(데이터 에이전트의 일, 되돌리기 카드 단위).
   한 번에 다 고치지 않는 것은 고친 효과를 다음 모델로 재기 위해서다.
멈춤: 시간 상한 · 나아지지 않은 버전 NO_GAIN_LIMIT번 · 고칠 것 없음 · 최대 버전 수 · [지금 끝내기](가장 좋은 버전으로 끝냄) · [멈추기].
끝나면 체크포인트를 이 데이터셋에 정한 남길 버전 수만큼(점수 높은 버전부터)만 남긴다(기록은 남긴다).
"""

import logging
import math
import shutil
import time
from collections import Counter
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import UTC, datetime
from typing import Any

import httpx
import numpy as np
from sqlalchemy import func, insert, select
from sqlalchemy.ext.asyncio import AsyncSession

from tada.modules.classification import helper_tools, semantic_checks, splitting
from tada.modules.classification import service as classification_service
from tada.modules.classification.metrics import training_metrics
from tada.modules.classification.models import (
    Label,
    ModelBucket,
    ModelPrediction,
    Record,
)
from tada.system import (
    base_models,
    connections,
    decision_model,
    jobs,
    model_catalog,
    splits,
    tokenizers,
)
from tada.system import devices as devices_service
from tada.system import helper as helper_service
from tada.system import training as training_service
from tada.system.agent import end_run
from tada.system.config import get_settings
from tada.system.db import flush_or_conflict
from tada.system.exceptions import (
    ConflictError,
    ExternalServiceError,
    InvalidInputError,
)
from tada.system.models import (
    ConnectionRole,
    HelperEvent,
    HelperEventKind,
    HelperRun,
    HelperRunKind,
    HelperRunStatus,
    Job,
    TrainedModel,
    TrainingRole,
    TrainingStatus,
)
from tada.system.schemas import TrainingSplitRead

logger = logging.getLogger("tada.classification.training")

TRAINING_JOB_KIND = "train"

# 방식: 한 번 학습 · 되풀이 학습
MODE_ONCE = "once"
MODE_AUTO = "auto"


# 되풀이 학습이 만드는 최대 버전 수 (시간 상한이 없을 때도 끝이 있게)
MAX_MODELS = 8

# 나아짐 문턱(평가셋 매크로 F1). 이보다 작게 오르면 나아지지 않은 것, 이보다 크게 내리면 나빠진 것이다.
MIN_GAIN = 0.003

# 되돌림 문턱: 가장 좋은 버전과 견줘 평가셋에서 새로 틀린 문장이 새로 맞힌 문장보다 많은 것이 우연일 확률
# (엇갈린 문장의 한쪽 부호 검정, 정확한 McNemar 검정)이 이 값 이하일 때만 나빠졌다고 본다.
# 평가셋이 작으면 F1이 한두 문장으로 흔들린다: 백과 문장 평가셋 178에서 새로 맞힘 1 · 새로 틀림 2로 F1이 0.006 내려
# 맞게 고친 라벨까지 되돌린 일이 있었다.
ROLLBACK_P = 0.1

# 나아지지 않은 버전이 이만큼 이어지면 멈춘다.
NO_GAIN_LIMIT = 2

# 버전의 예측 줄 거르기(평가 결과 탭): 모두 · 맞힌 것 · 틀린 것
ROW_RESULT_ALL = "all"
ROW_RESULT_CORRECT = "correct"
ROW_RESULT_WRONG = "wrong"

# 틀린 것 나누기: 모델이 다른 라벨을 이 확률 이상으로 고르면 '확신', 이 확률 미만이면 '확신 없음'(모델 탓)
CONFIDENT_PROB = 0.9
UNSURE_PROB = 0.5

# 판정 모델이 라벨을 이 확률 이상으로 고르면 그 판정을 믿는다(진단 · 에이전트와 같은 문턱).
DECISION_MODEL_MIN = 0.8

# 회차마다 판정 모델에 묻는 최대 문장 수 (확신이 큰 것부터). 넘으면 나머지는 애매로 둔다.
MAX_DECISION_MODEL_PER_ROUND = 300

# 한 회차에 고치는 몫: 찾은 데이터 탓의 이 몫까지만 (나머지는 다음 모델로 다시 잰다)
FIX_SHARE = 0.5

# 문턱 표(버전의 metrics.thresholds): 평가셋에서 가장 높은 확률이 문턱 이상인 문장(자동으로 보낼 것)의 수와 그중 맞힌 수.
# 스튜디오가 워크플로우의 갈림 문턱을 데이터로 정할 때 읽는다(목표 정확도를 맞는 가장 낮은 문턱).
THRESHOLD_STEPS = (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98, 0.99)

# 학습에 필요한 최소 문장 수 · 라벨 수
MIN_TRAIN_ROWS = 30
MIN_LABELS = 2

# 학습 에이전트가 정하는 설정 (사람이 직접 정하면 그 칸은 사람의 값을 쓴다)
# 학습률: 큰 인코더(XLM-R large)를 전체 미세 조정할 때 흔히 쓰는 범위(1e-5 ~ 3e-5) 안의 값. 설정 찾기를 못 했을 때
# (시간이 모자람) 쓴다. 고객 문의 600문장 · 전체 층에서 5e-5는 평가셋 97.8%, 2e-5는 100%(89문장)였다.
LEARNING_RATE = 2e-5
# 최대 에폭: 조기 종료에 맡기려고 넉넉히 둔다(6으로 두었을 때 2e-5에서 폴드 다섯 중 셋이 6에서 잘렸다).
MAX_EPOCHS = 10
EARLY_STOP_PATIENCE = 1
SPLIT_SEED = 42
# 폴드 수: 평가셋 밖 문장이 이보다 많으면 3폴드(빠르게), 아니면 5폴드
FOLDS_SMALL = 5
FOLDS_LARGE = 3
LARGE_POOL_ROWS = 5_000
# 장치마다 배치 크기 (CPU는 메모리 · 속도 때문에 작게)
BATCH_BY_KIND = {"cuda": 32, "mps": 32, "cpu": 16}
# 최대 길이(토큰): 바탕 모델 토크나이저로 센 가장 긴 문장(시작 · 끝 토큰 포함)보다 조금 크게, 8의 배수로 올려 자르지 않는다.
# 배치는 그 안에서 가장 긴 줄에 맞춰 채우므로 짧은 문장이 많아도 걸음마다의 길이는 늘지 않는다.
MAX_LEN_MARGIN = 2
MAX_LEN_MULTIPLE = 8
# 기본 베이스 모델(kcbert-large)이 받는 가장 긴 입력(위치 임베딩 300). 다른 베이스 모델은 그 모델의 한도(base_models)
MODEL_MAX_TOKENS = base_models.DEFAULT_SHAPE[3]
# 토크나이저 파일이 없을 때(바탕 모델이 없으면 어차피 학습을 막는다) 글자 수로 어림하는 몫
CHARS_PER_TOKEN_FALLBACK = 1.0

# 메모리 확인: 가장 긴 문장들로 배치 하나를 몇 걸음 먼저 돌려 끝까지 버티는지 본다. 모자라면 배치를 반으로 줄여
# 다시 본다(배치를 직접 정했으면 멈춘다). 이보다 작게는 줄이지 않는다.
MIN_PROBE_BATCH = 4

# 사람이 정할 수 있는 학습 설정의 칸. 이름은 학습 프로세스에 넘기는 설정 · 버전의 settings와 같다.
# 학습하는 층은 늘 전체, 최대 길이는 데이터의 가장 긴 문장으로 정해 칸이 아니다(사용자가 정함).
SETTING_KEYS = ("lr", "epochs", "batch", "folds")

# 설정 찾기: 학습률 후보. 직접 정할 때 바로 고르는 값도 이것이다(다른 값은 범위 안에서 적는다).
SEARCH_LEARNING_RATES = (1e-5, 2e-5, 3e-5, 5e-5)
# 학습률 글의 유효 숫자 수 (2.5e-5처럼 적은 값이 2e-5 · 3e-5로 반올림되어 보이지 않게)
RATE_DIGITS = 3
# 걸러 가며 재기(successive halving): 후보 모두를 첫 폴드들로 재고, 위 SEARCH_KEEP개만 다음 폴드들을 더 재
# 지금까지 잰 폴드 전체의 교차 검증 매크로 F1로 고른다. 평가셋은 보지 않는다(버전을 견주는 데에만 쓴다).
SEARCH_FIRST_FOLDS = (0,)
SEARCH_MORE_FOLDS = (1, 2)
SEARCH_KEEP = 2

# 직접 정할 때 고르는 값: 학습률 · 폴드는 몇 가지 가운데 고르고(학습 에이전트가 정한 값이 여기 없으면
# 화면이 그 값도 함께 보인다), 학습률은 범위 안의 다른 값도 적을 수 있다. 에폭 · 배치는 범위 안의 자연수를 적는다.
SETTING_CHOICES: dict[str, tuple[float, ...]] = {
    "lr": SEARCH_LEARNING_RATES,
    "folds": (3, 5),
}
# 칸마다 받는 범위 (넘으면 422, 화면도 같은 범위로 막는다)
SETTING_RANGES: dict[str, tuple[float, float]] = {
    "lr": training_service.LEARNING_RATE_RANGE,
    "epochs": training_service.EPOCHS_RANGE,
    "batch": training_service.BATCH_RANGE,
    "folds": training_service.FOLDS_RANGE,
}

# 어림: 최대 길이 ESTIMATE_BASE_LEN토큰인 문장 하나 · 에폭 하나에 걸리는 초 (bge-m3 위 ESTIMATE_BASE_LAYERS층).
# mps는 Apple M4에서 잰 값(백과 문장 1,057줄 · 최대 65토큰 · 5폴드: 327초), cuda는 그 1/3, cpu는 10배 남짓.
# 걸리는 시간은 최대 길이에 거의 비례해 그 비로 늘린다. 앞으로 가기는 모든 층을, 뒤로 가기(앞으로의 약 두 배)는
# 학습하는 층만 지나므로 층 수는 (전체 층 + 2 × 학습하는 층)의 비로 늘린다(M4 고객 문의 600문장: 위 4층 153초 ·
# 전체 335초, 비 2.19 · 공식 2.25). 배치 크기는 장치마다 달라 넣지 않았다.
# mps는 전체 층 · 학습률이 0까지 줄어드는 일정에서 다시 맞췄다(고객 문의 600문장 · 36토큰 · 최대 10에폭: 버전 하나 638초).
SECONDS_PER_ROW_EPOCH = {"cuda": 0.0035, "mps": 0.01, "cpu": 0.11}
ESTIMATE_BASE_LEN = 32
ESTIMATE_BASE_LAYERS = 4
# 위 값을 잰 모델의 숨은 크기. 다른 베이스 모델은 층의 계산이 숨은 크기의 제곱에 비례한다고 보고 늘리거나 줄인다
ESTIMATE_BASE_HIDDEN = 1024
# 어림에 쓰는 에폭: 최대 에폭의 이 몫. 학습률이 최대 에폭 끝에서 0이 되게 줄어 검증 손실이 끝까지 나아지는 일이 많아
# 조기 종료가 늦다(잰 폴드들이 고른 에폭 10 · 10 · 10 · 8 · 7, 최대 10). · 불러오기 · 판정 모델 몫(초)
ESTIMATE_EPOCH_SHARE = 0.9
ESTIMATE_OVERHEAD_S = 20

# 필요한 메모리 어림 = 바탕 모델 파일 × MEMORY_BASE_SHARE(무게 · 앞으로 가기 · 장치 할당 여유)
#   + 학습하는 층마다 (기울기 · AdamW 두 모멘트 = 층의 변수 × 12바이트 + 활성값 = 토큰(배치 × 최대 길이) × 바이트).
# 층의 변수는 XLM-R large 한 층(어텐션 4h² + 피드포워드 8h², h = 1024)이다. 바탕 몫과 토큰마다의 활성값은 M4에서 잰
# 최대 메모리(고객 문의 600문장, 배치 32 · 36토큰: 위 4층 6.1GiB · 전체 24층 13.0GiB)에 맞췄다. 토큰마다의 값은 fp32
# 트랜스포머 층의 흔한 이론 어림(약 68h바이트)의 2.7배인데, Apple GPU 할당자가 에폭마다 캐시를 더 잡기 때문이다
# (같은 전체 층을 학습률만 바꿔 에폭이 더 돌았을 때 10.1 → 13.0GiB).
MEMORY_BASE_SHARE = 2.22
LAYER_PARAMETERS = 12 * 1024 * 1024
OPTIMIZER_BYTES_PER_PARAMETER = 12
ACTIVATION_BYTES_PER_TOKEN = 186 * 1024

# 진행을 작업 기록에 적는 간격(초)
PROGRESS_WRITE_S = 2.0

# 화면에 보이는 수
SAMPLES_PER_BUCKET = 3
MAX_WRONG_PAGE = 200

# 끝냄 표시: [지금 끝내기]가 실행의 permission 칸에 남긴다(멈춤과 같이 학습을 끊되 가장 좋은 버전으로 끝낸다).
FINISH_FLAG = "finish"

# 변경 카드의 도구 이름
FIX_TOOL = "학습 에이전트 · 모델 + 판정 모델"

BASE_MISSING_MESSAGE = training_service.BASE_MODEL_MISSING_MESSAGE
TOO_FEW_MESSAGE = f"학습할 문장이 모자랍니다(문장 {MIN_TRAIN_ROWS} · 라벨 {MIN_LABELS} 이상)."
NO_EVAL_MESSAGE = (
    "평가에 쓸 문장이 없습니다. 분할 줄에서 평가를 고르거나 분할 탭에서 평가용 분할을 나누세요."
)
NO_TRAIN_MESSAGE = "학습에 쓸 문장이 없습니다. 분할 줄에서 학습을 고르세요."
PROBE_FAILED_MESSAGE = "장치 메모리가 모자랍니다({device} · 배치 {batch} · {max_len}토큰). 다른 장치를 고르거나 배치를 줄이세요."
UNKNOWN_DEVICE_MESSAGE = "이 PC에 없는 장치입니다: {device}"
NO_FIT_MESSAGE = "이 장치에는 모델이 들어가지 않습니다({device}). 다른 장치를 고르세요."
DECISION_MODEL_NEEDED_MESSAGE = (
    "되풀이 학습에는 판정 모델 연결이 필요합니다(틀린 라벨을 누가 고칠지 판정 모델이 함께 본다)."
)
ALREADY_RUNNING_MESSAGE = "에이전트가 이미 일하는 중입니다."
NOT_RUNNING_MESSAGE = "도는 학습이 없습니다."
UNEXPECTED_MESSAGE = "학습 중 뜻밖의 오류가 났습니다. 로그를 확인하세요."

# 단계 열쇠
PLAN_KEY = "plan"
REPORT_KEY = "report"

# 학습 에이전트 · 데이터 에이전트 (단계 칩)
WHO_TRAINING = "학습"
WHO_DATA = "데이터"


# ---------- 계획 ----------


@dataclass(frozen=True)
class TrainingRow:
    """학습에 쓰는 문장 하나."""

    record_id: int
    text: str
    label_id: int
    # 나누기: -1 평가셋, 0 이상 폴드 번호
    split: int


@dataclass(frozen=True)
class TrainingSettings:
    """한 버전을 학습하는 설정. 학습 에이전트가 정하거나 사람이 칸마다 직접 정한다."""

    # 학습하는 층 수 (늘 바탕 모델의 전체 층, 고르지 않는다)
    unfreeze: int
    # 학습률
    lr: float
    # 최대 에폭 (검증 손실이 나빠지면 일찍 멈춘다)
    epochs: int
    # 배치 크기
    batch: int
    # 최대 토큰 길이
    max_len: int
    # K-Fold 교차 검증의 폴드 수
    folds: int


@dataclass(frozen=True)
class TrainingPlan:
    """학습 에이전트가 정한 계획 (화면의 '계획' · 시작 화면)."""

    base_model: str
    base_ready: bool
    # 고를 수 있는 베이스 모델들(기본 베이스 모델 + 받은 모델)
    bases: list[base_models.BaseModel]
    # 학습에 필요한데 없는 패키지. 베이스 모델의 [모델 받기]가 설치한다
    missing_packages: list[str]
    rows: int
    labels: int
    eval_rows: int
    # 이번 학습의 설정 · 학습 에이전트가 정한 값 · 사람이 직접 정한 칸
    settings: TrainingSettings
    auto: TrainingSettings
    manual: list[str]
    # 장치마다 학습 에이전트의 설정 (배치가 장치 종류에 따라 다르다)
    device_auto: dict[str, TrainingSettings]
    # 설정 찾기에 드는 시간: 버전 하나 어림의 몇 배인지. 학습률을 직접 정했으면 None(찾지 않는다)
    search_share: float | None
    # 분할 누수: 이번 학습의 학습 · 평가 자리에 함께 걸친 묶음 수 (데이터 쪽에서 맞춘다)
    split_leaks: int
    # 분할마다 이번 학습의 자리(학습 · 평가 · 안 씀)와 학습에 쓸 수 있는 문장 수
    splits: list[TrainingSplitRead]
    # 학습에 쓰는 문장 가운데 가장 긴 토큰 수(특수 토큰 포함)와 잰 방법(tokenizer · chars). 최대 길이를 정한다
    longest_tokens: int
    tokens_by: str
    devices: list[training_service.DeviceFit]
    # 시작할 수 없는 까닭. 시작할 수 있으면 None
    blocked: str | None
    # 학습이 끝날 때 모델 파일을 남길 버전 수(지난번 학습에 적은 값, 처음이면 기본)
    keep_files: int = training_service.DEFAULT_KEEP_FILES


async def training_roles(
    db: AsyncSession, *, dataset_id: int, chosen: list[str] | None = None
) -> splits.TrainingRoles:
    """이번 학습에서 분할마다 쓰는 자리(학습 · 평가 · 안 씀). chosen('분할 번호:자리')이 없으면 분할 이름으로 짐작한다.

    분류는 K-Fold 교차 검증으로 에폭 · 학습률을 고르므로 검증으로 짐작한 분할은 학습 자리에 두고, 검증 자리는 받지 않는다.
    모르는 분할이면 NotFoundError, 한 분할을 두 번 적거나 검증 자리를 적으면 InvalidInputError.
    """
    return await splits.training_roles(
        db, dataset_id=dataset_id, chosen=chosen, dev_as=TrainingRole.TRAIN
    )


async def training_rows(
    db: AsyncSession,
    *,
    dataset_id: int,
    folds: int | None,
    roles: splits.TrainingRoles | None = None,
) -> list[TrainingRow]:
    """학습에 쓰는 문장(학습 포함 · 라벨 있음)과 나누기: 평가 자리는 -1, 학습 자리는 폴드 번호.

    roles는 분할마다 이번 학습의 자리(없으면 분할 이름으로 짐작: validation도 학습 자리). 안 씀은 뺀다.
    새로 만든 문장은 평가 자리에 있어도 평가에 쓰지 않는다.
    폴드는 묶음 열쇠(묶음 안 가장 작은 글 해시)로 정해 같은 글 · 근접 중복이 한 폴드에 든다.
    """
    keys = await splitting.hash_keys(db, dataset_id=dataset_id)
    role_of = roles if roles is not None else await training_roles(db, dataset_id=dataset_id)
    result = await db.execute(
        select(
            Record.id,
            Record.text,
            Record.text_hash,
            Record.label_id,
            Record.split_id,
            classification_service.IS_SYNTHETIC,
        )
        .where(
            Record.dataset_id == dataset_id,
            classification_service.IS_INCLUDED,
            Record.label_id.is_not(None),
        )
        .order_by(Record.id)
    )
    selected = []
    for record_id, text, text_hash, label_id, split_id, synthetic in result:
        role = role_of.get(split_id, TrainingRole.NONE)
        is_eval = role == TrainingRole.EVAL
        # 새로 만든 문장(에이전트)으로는 평가하지 않는다: 평가 자리의 분할에 들어 있어도 뺀다.
        if role == TrainingRole.NONE or (is_eval and synthetic):
            continue
        selected.append(
            (record_id, text, label_id, None if is_eval else keys.get(text_hash, text_hash))
        )
    if folds is None:
        folds = folds_for(sum(key is not None for _, _, _, key in selected))
    rows: list[TrainingRow] = []
    for record_id, text, label_id, key in selected:
        split = -1 if key is None else splits.fold_of(key, folds)
        rows.append(TrainingRow(record_id=record_id, text=text, label_id=label_id, split=split))
    return rows


def folds_for(pool_rows: int) -> int:
    """평가셋 밖 문장 수에 맞는 폴드 수."""
    return FOLDS_LARGE if pool_rows > LARGE_POOL_ROWS else FOLDS_SMALL


def max_len_for(longest_tokens: int, limit: int = MODEL_MAX_TOKENS) -> int:
    """가장 긴 문장의 토큰 수(특수 토큰 포함)보다 조금 큰 8의 배수 (베이스 모델이 받는 한도 안)."""
    rounded = math.ceil((longest_tokens + MAX_LEN_MARGIN) / MAX_LEN_MULTIPLE) * MAX_LEN_MULTIPLE
    return min(limit, rounded)


# 데이터셋 글 모음마다 가장 긴 토큰 수 (계획을 자주 읽어도 다시 세지 않게, 최근 것 몇 개만)
_LONGEST_CACHE: dict[tuple[str, int, int], int] = {}
LONGEST_CACHE_SIZE = 16


def longest_tokens(rows: list[TrainingRow], base: base_models.BaseModel) -> tuple[int, str]:
    """학습에 쓰는 문장 가운데 가장 긴 토큰 수와 잰 방법(tokenizer · chars).

    베이스 모델의 토크나이저(tokenizer.json, 없으면 vocab.txt)로 센다. 없으면 글자 수로 어림한다
    (베이스 모델 파일이 없으면 그때는 학습을 막는다).
    """
    if not rows:
        return 0, "tokenizer"
    texts = list(dict.fromkeys(row.text for row in rows))
    key = (str(base.folder), len(texts), hash(tuple(texts)))
    if key not in _LONGEST_CACHE:
        counts = tokenizers.count_folder_texts(base.folder, texts) if base.folder else None
        if counts is None:
            longest = max(len(row.text) for row in rows)
            return math.ceil(longest * CHARS_PER_TOKEN_FALLBACK) + MAX_LEN_MARGIN, "chars"
        if len(_LONGEST_CACHE) >= LONGEST_CACHE_SIZE:
            _LONGEST_CACHE.pop(next(iter(_LONGEST_CACHE)))
        _LONGEST_CACHE[key] = max(counts)
    return _LONGEST_CACHE[key], "tokenizer"


def estimate_seconds(
    pool_rows: int, *, settings: TrainingSettings, base: base_models.BaseModel
) -> dict[str, int]:
    """장치 종류마다 모델 하나 학습의 어림(초): (폴드마다 (folds-1)/folds 줄 + 마지막 학습) × 에폭 × 길이 비 × 층 비 × 폭 비."""
    epochs = settings.epochs * ESTIMATE_EPOCH_SHARE
    row_epochs = pool_rows * epochs * ((settings.folds - 1) + 1)
    length_ratio = settings.max_len / ESTIMATE_BASE_LEN
    depth_ratio = (base.layers + 2 * settings.unfreeze) / (
        training_service.BASE_MODEL_LAYERS + 2 * ESTIMATE_BASE_LAYERS
    )
    width_ratio = (base.hidden / ESTIMATE_BASE_HIDDEN) ** 2
    return {
        kind: round(
            row_epochs * per_row * length_ratio * depth_ratio * width_ratio + ESTIMATE_OVERHEAD_S
        )
        for kind, per_row in SECONDS_PER_ROW_EPOCH.items()
    }


def need_bytes(settings: TrainingSettings, base: base_models.BaseModel) -> int:
    """학습에 필요한 장치 메모리 어림(바이트). 층의 변수는 숨은 크기의 제곱, 활성값은 숨은 크기에 비례해 늘리거나 줄인다."""
    width = base.hidden / ESTIMATE_BASE_HIDDEN
    per_layer = (
        LAYER_PARAMETERS * width**2 * OPTIMIZER_BYTES_PER_PARAMETER
        + ACTIVATION_BYTES_PER_TOKEN * width * settings.batch * settings.max_len
    )
    return round(base.weight_bytes * MEMORY_BASE_SHARE + per_layer * settings.unfreeze)


def auto_settings(
    *, pool_rows: int, longest_tokens: int, device: str | None, base: base_models.BaseModel
) -> TrainingSettings:
    """학습 에이전트가 정하는 설정: 데이터 크기(폴드) · 가장 긴 문장의 토큰(최대 길이, 베이스 모델의 한도 안) ·
    장치(배치)로 정한다. 층은 늘 베이스 모델의 전체."""
    kind = (device or "cuda").split(":", 1)[0]
    return TrainingSettings(
        unfreeze=base.layers,
        lr=LEARNING_RATE,
        epochs=MAX_EPOCHS,
        batch=BATCH_BY_KIND.get(kind, BATCH_BY_KIND["cpu"]),
        max_len=max_len_for(longest_tokens, base.max_tokens),
        folds=folds_for(pool_rows),
    )


def apply_manual(auto: TrainingSettings, manual: dict[str, Any] | None) -> TrainingSettings:
    """사람이 직접 정한 칸만 바꾼 설정. 비운 칸은 학습 에이전트의 값 그대로다."""
    chosen = {
        key: value
        for key, value in (manual or {}).items()
        if key in SETTING_KEYS and value is not None
    }
    return replace(auto, **chosen)


def rate_text(rate: float) -> str:
    """학습률 글: 화면과 같은 '2e-5' · '2.5e-5' 모양 (1e-05 · 2.50e-05가 아니라, 유효 숫자 셋까지)."""
    mantissa, exponent = f"{rate:.{RATE_DIGITS - 1}e}".split("e")
    if "." in mantissa:
        mantissa = mantissa.rstrip("0").rstrip(".")
    return f"{mantissa}e{int(exponent)}"


def minutes_text(minutes: int) -> str:
    """시간 상한 글: '45분' · '2시간' · '1시간 30분'. 0은 '나아지지 않을 때까지'."""
    if minutes <= 0:
        return "나아지지 않을 때까지"
    hours, rest = divmod(minutes, 60)
    if not hours:
        return f"{rest}분"
    return f"{hours}시간 {rest}분" if rest else f"{hours}시간"


def search_share(folds: int) -> float:
    """설정 찾기에 드는 시간이 버전 하나(폴드들 + 마지막 학습)의 몇 배인지: 걸러 가며 재는 폴드 학습 수 ÷ (폴드 + 1)."""
    fold_runs = len(SEARCH_LEARNING_RATES) * len(SEARCH_FIRST_FOLDS) + SEARCH_KEEP * len(
        SEARCH_MORE_FOLDS
    )
    return round(fold_runs / (folds + 1), 2)


def device_plan(
    devices: list[devices_service.Device],
    *,
    pool_rows: int,
    longest_tokens: int,
    manual: dict[str, Any],
    base: base_models.BaseModel,
) -> tuple[list[training_service.DeviceFit], dict[str, TrainingSettings]]:
    """장치마다 맞음 · 어림과 학습 에이전트의 설정(배치가 장치 종류에 따라 다르다).

    맞음 · 어림은 사람이 정한 칸까지 넣은 이번 학습의 설정으로 잰다. 전체 층이 들어가지 않는 장치는 '안 들어감'이다.
    """
    rows: list[training_service.DeviceFit] = []
    device_auto: dict[str, TrainingSettings] = {}
    for device in devices:
        auto = auto_settings(
            pool_rows=pool_rows, longest_tokens=longest_tokens, device=device.key, base=base
        )
        device_auto[device.key] = auto
        chosen = apply_manual(auto, manual)
        kind = device.key.split(":", 1)[0]
        seconds = estimate_seconds(pool_rows, settings=chosen, base=base)
        rows.append(
            training_service.device_fit(
                device,
                need_bytes=need_bytes(chosen, base),
                seconds=seconds.get(kind, seconds["cpu"]),
            )
        )
    return training_service.with_recommended(rows), device_auto


def _data_problem(rows: list[TrainingRow], folds: int) -> str | None:
    train_labels = {row.label_id for row in rows if row.split >= 0}
    pool = sum(row.split >= 0 for row in rows)
    if not pool and rows:
        return NO_TRAIN_MESSAGE
    if pool < MIN_TRAIN_ROWS or len(train_labels) < MIN_LABELS:
        return TOO_FEW_MESSAGE
    if pool == len(rows):
        return NO_EVAL_MESSAGE
    if any(row.label_id not in train_labels for row in rows):
        return "평가에만 있는 라벨이 있습니다. 모든 라벨에 학습 문장을 배정하세요."
    if len({row.split for row in rows if row.split >= 0}) != folds:
        return "빈 검증 폴드가 있습니다. 폴드 수를 줄이거나 학습 문장을 더 넣으세요."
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
    """학습 에이전트의 계획. 데이터셋 · 베이스 모델 · 고른 분할이 없으면 NotFoundError.

    manual은 사람이 직접 정한 칸(없으면 모두 자동), device는 고른 장치(없으면 권한 장치의 설정을 보인다),
    base는 베이스 모델 이름(없으면 기본 베이스 모델), chosen_splits는 분할마다 자리('분할 번호:자리', 없으면 분할 이름으로 짐작).
    """
    await classification_service.get_dataset(db, dataset_id=dataset_id)
    settings = get_settings()
    base_model = base_models.get_base_model(settings, base)
    roles = await training_roles(db, dataset_id=dataset_id, chosen=chosen_splits)
    rows = await training_rows(
        db, dataset_id=dataset_id, folds=(manual or {}).get("folds"), roles=roles
    )
    pool = sum(1 for row in rows if row.split >= 0)
    longest, measured_by = longest_tokens(rows, base_model)
    labels = len({row.label_id for row in rows})
    base_ready = base_model.ready
    fits, device_auto = device_plan(
        devices_service.list_devices(),
        pool_rows=pool,
        longest_tokens=longest,
        manual=manual or {},
        base=base_model,
    )
    recommended = next((row.key for row in fits if row.recommended), None)
    auto = device_auto.get(device or recommended or "") or auto_settings(
        pool_rows=pool, longest_tokens=longest, device=device, base=base_model
    )
    chosen = apply_manual(auto, manual)
    missing = training_service.missing_packages()
    blocked = None
    if not base_ready:
        blocked = BASE_MISSING_MESSAGE
    elif missing:
        blocked = training_service.packages_missing_message(missing)
    else:
        blocked = _data_problem(rows, chosen.folds)
    return TrainingPlan(
        base_model=base_model.name,
        base_ready=base_ready,
        bases=base_models.list_base_models(settings),
        missing_packages=missing,
        rows=len(rows),
        labels=labels,
        eval_rows=len(rows) - pool,
        settings=chosen,
        auto=auto,
        manual=[key for key in SETTING_KEYS if (manual or {}).get(key) is not None],
        device_auto=device_auto,
        search_share=None if "lr" in (manual or {}) else search_share(auto.folds),
        split_leaks=len(await splitting.leaks(db, dataset_id=dataset_id, roles=roles)),
        splits=await splits.training_split_reads(
            db,
            dataset_id=dataset_id,
            roles=roles,
            counts=await split_counts(db, dataset_id=dataset_id),
        ),
        longest_tokens=longest,
        tokens_by=measured_by,
        devices=fits,
        blocked=blocked,
        keep_files=await training_service.get_keep_files(db, dataset_id=dataset_id),
    )


async def split_counts(db: AsyncSession, *, dataset_id: int) -> dict[int | None, int]:
    """분할마다 학습에 쓸 수 있는 문장 수(학습 포함 · 라벨 있음, training_rows와 같은 조건)."""
    rows = await db.execute(
        select(Record.split_id, func.count())
        .where(
            Record.dataset_id == dataset_id,
            classification_service.IS_INCLUDED,
            Record.label_id.is_not(None),
        )
        .group_by(Record.split_id)
    )
    return {split_id: int(count) for split_id, count in rows.tuples()}


# ---------- 시작 · 끝내기 (API) ----------


async def latest_training_run(db: AsyncSession, *, dataset_id: int) -> HelperRun | None:
    """데이터셋의 마지막 학습 에이전트 실행."""
    return await helper_service.latest_run(
        db,
        module=classification_service.MODULE_NAME,
        dataset_id=dataset_id,
        kind=HelperRunKind.TRAINING,
    )


async def start_training(
    db: AsyncSession,
    *,
    dataset_id: int,
    device: str,
    mode: str,
    minutes: int,
    manual: dict[str, Any] | None = None,
    base: str | None = None,
    keep_files: int | None = None,
    chosen_splits: list[str] | None = None,
) -> HelperRun:
    """학습을 시작한다(한 번 학습 · 되풀이 학습). manual은 사람이 직접 정한 설정 칸(없으면 모두 자동),
    chosen_splits는 분할마다 자리('분할 번호:자리', 없으면 분할 이름으로 짐작, 모든 버전이 이 분할로 학습 · 평가한다),
    base는 베이스 모델 이름(없으면 기본 베이스 모델, 모르는 이름이면 NotFoundError),
    keep_files는 체크포인트를 남길 버전 수(없으면 이 데이터셋에 정한 수 · 지난번 값, 범위 밖이면 InvalidInputError).
    이 데이터셋의 수로 적어 학습이 끝날 때 따르고(그사이 모델 화면에서 바꾸면 바꾼 수), 다음 학습 준비 카드의 처음 값이 된다.

    데이터셋이 없으면 NotFoundError, 바탕 모델 · 문장이 모자라거나 장치가 없거나 들어가지 않거나
    되풀이 학습인데 판정 모델이 없으면 InvalidInputError, 에이전트(데이터 · 학습)가 도는 중이면 ConflictError.
    """
    manual = {key: value for key, value in (manual or {}).items() if value is not None}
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
    fit = next((row for row in plan.devices if row.key == device), None)
    if fit is None:
        raise InvalidInputError(UNKNOWN_DEVICE_MESSAGE.format(device=device))
    if fit.fit == "no":
        raise InvalidInputError(NO_FIT_MESSAGE.format(device=device))
    if (
        mode == MODE_AUTO
        and await connections.get_connection(db, role=ConnectionRole.DECISION_MODEL) is None
    ):
        raise InvalidInputError(DECISION_MODEL_NEEDED_MESSAGE)
    run = helper_service.new_run(
        module=classification_service.MODULE_NAME,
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
        module=classification_service.MODULE_NAME,
        kind=TRAINING_JOB_KIND,
        params={
            "run_id": run.id,
            "device": device,
            "mode": mode,
            "minutes": minutes,
            # 시작할 때 정한 설정(그 장치에서 학습 에이전트의 값 + 직접 정한 칸). 모든 버전이 이 설정이다.
            "settings": asdict(plan.settings),
            "manual": plan.manual,
            "base": plan.base_model,
            # 분할마다 자리. 되풀이 학습의 모든 버전이 같은 분할로 학습 · 평가한다(버전끼리 견주게)
            "splits": splits.role_texts({row.id: row.role for row in plan.splits}),
        },
        dataset_id=dataset_id,
    )
    run.job_id = job.id
    # 이 데이터셋의 남길 수로 적는다: 끝날 때 따르고 정리 화면 · 다음 학습 준비 카드가 읽는다(커밋은 아래에서 함께)
    await training_service.remember_keep_files(
        db, count=keep_files or plan.keep_files, dataset_id=dataset_id
    )
    await db.commit()
    return await helper_service.get_run(db, run_id=run.id)


async def finish_training(db: AsyncSession, *, dataset_id: int) -> HelperRun:
    """[지금 끝내기]: 도는 학습을 끊고 지금까지 가장 좋은 버전으로 끝낸다. 도는 학습이 없으면 ConflictError."""
    await classification_service.get_dataset(db, dataset_id=dataset_id)
    run = await latest_training_run(db, dataset_id=dataset_id)
    if run is None or run.status != HelperRunStatus.RUNNING:
        raise ConflictError(NOT_RUNNING_MESSAGE)
    run.permission = {FINISH_FLAG: True}
    run.stop_requested = True
    await db.commit()
    return run


# ---------- 읽기 (API) ----------


@dataclass(frozen=True)
class StaleInfo:
    """가장 좋은 버전 뒤에 데이터가 얼마나 바뀌었나 (다시 학습 권함)."""

    number: int
    changed: int
    total: int


async def stale_info(db: AsyncSession, *, dataset_id: int) -> StaleInfo | None:
    """가장 좋은 버전을 학습한 뒤 바뀐 학습 문장 수. 다 학습한 버전이 없으면 None."""
    model = await training_service.best_model(db, dataset_id=dataset_id)
    if model is None or model.started_at is None:
        return None
    active = [Record.dataset_id == dataset_id, classification_service.IS_ACTIVE]
    total = await db.scalar(select(func.count()).select_from(Record).where(*active))
    changed = await db.scalar(
        select(func.count())
        .select_from(Record)
        .where(*active, Record.updated_at > model.started_at)
    )
    return StaleInfo(number=model.number, changed=int(changed or 0), total=int(total or 0))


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


@dataclass(frozen=True)
class WrongRow:
    """모델이 틀린 문장 하나 (틀린 것 탭 · 평가셋 탭)."""

    record_id: int
    text: str
    label: str | None
    predicted: str | None
    predicted_prob: float
    label_prob: float
    decision_model_label: str | None
    decision_model_prob: float | None
    bucket: str | None
    correct: bool


async def model_rows(
    db: AsyncSession,
    *,
    dataset_id: int,
    number: int,
    bucket: str | None,
    in_eval: bool,
    result: str,
    limit: int,
    offset: int,
) -> tuple[list[WrongRow], int]:
    """버전의 예측 줄들(평가셋 · 교차 검증, 맞음 · 틀림 · 칸으로 거름). 틀린 것이 먼저, 그 안에서 확신이 큰 것부터.

    result는 all · correct · wrong. 버전이 없으면 NotFoundError.
    """
    model = await training_service.get_model(db, dataset_id=dataset_id, number=number)
    is_wrong = ModelPrediction.predicted_label_id != ModelPrediction.label_id
    conditions = [ModelPrediction.model_id == model.id, ModelPrediction.in_eval == in_eval]
    if bucket is not None:
        conditions.append(ModelPrediction.bucket == bucket)
    if result == ROW_RESULT_WRONG:
        conditions.append(is_wrong)
    elif result == ROW_RESULT_CORRECT:
        conditions.append(ModelPrediction.predicted_label_id == ModelPrediction.label_id)
    total = await db.scalar(select(func.count()).select_from(ModelPrediction).where(*conditions))
    names = await _label_names(db, dataset_id=dataset_id)
    result = await db.execute(
        select(ModelPrediction, Record.text)
        .join(Record, Record.id == ModelPrediction.record_id)
        .where(*conditions)
        # 틀린 것이 먼저, 그 안에서 확신이 큰 것부터, 같으면 문장 번호 순
        .order_by(is_wrong.desc(), ModelPrediction.predicted_prob.desc(), ModelPrediction.record_id)
        .limit(min(limit, MAX_WRONG_PAGE))
        .offset(offset)
    )
    rows = [
        WrongRow(
            record_id=prediction.record_id,
            text=text,
            label=names.get(prediction.label_id),
            predicted=names.get(prediction.predicted_label_id),
            predicted_prob=float(prediction.predicted_prob),
            label_prob=float(prediction.label_prob),
            decision_model_label=names.get(prediction.decision_model_label_id),
            decision_model_prob=float(prediction.decision_model_prob)
            if prediction.decision_model_prob is not None
            else None,
            bucket=prediction.bucket,
            correct=prediction.predicted_label_id == prediction.label_id,
        )
        for prediction, text in result
    ]
    return rows, int(total or 0)


async def row_counts(
    db: AsyncSession, *, dataset_id: int, number: int, in_eval: bool
) -> tuple[int, int]:
    """버전의 예측 가운데 맞힌 수 · 틀린 수(평가셋 · 교차 검증 가운데 하나). 버전이 없으면 NotFoundError."""
    model = await training_service.get_model(db, dataset_id=dataset_id, number=number)
    is_wrong = ModelPrediction.predicted_label_id != ModelPrediction.label_id
    row = (
        await db.execute(
            select(
                func.count().filter(~is_wrong),
                func.count().filter(is_wrong),
            ).where(ModelPrediction.model_id == model.id, ModelPrediction.in_eval == in_eval)
        )
    ).one()
    return int(row[0] or 0), int(row[1] or 0)


@dataclass(frozen=True)
class ConfusionCell:
    """평가셋 혼동 표의 칸 하나: 정답 라벨 · 예측 라벨 · 문장 수."""

    label: str
    predicted: str
    count: int


async def eval_confusion(db: AsyncSession, *, dataset_id: int, number: int) -> list[ConfusionCell]:
    """버전이 평가셋을 예측한 혼동 표(빈 칸은 뺀다). 버전이 없으면 NotFoundError."""
    model = await training_service.get_model(db, dataset_id=dataset_id, number=number)
    names = await _label_names(db, dataset_id=dataset_id)
    result = await db.execute(
        select(ModelPrediction.label_id, ModelPrediction.predicted_label_id, func.count())
        .where(ModelPrediction.model_id == model.id, ModelPrediction.in_eval)
        .group_by(ModelPrediction.label_id, ModelPrediction.predicted_label_id)
        .order_by(ModelPrediction.label_id, ModelPrediction.predicted_label_id)
    )
    return [
        ConfusionCell(
            label=names.get(label, "—"), predicted=names.get(predicted, "—"), count=int(count)
        )
        for label, predicted, count in result
    ]


async def bucket_samples(
    db: AsyncSession, *, dataset_id: int, number: int
) -> dict[str, list[WrongRow]]:
    """칸마다 확신이 큰 보기 몇 개 (모델 머리의 세 칸)."""
    samples: dict[str, list[WrongRow]] = {}
    for bucket in ModelBucket:
        rows, _ = await model_rows(
            db,
            dataset_id=dataset_id,
            number=number,
            bucket=bucket.value,
            in_eval=False,
            result=ROW_RESULT_WRONG,
            limit=SAMPLES_PER_BUCKET,
            offset=0,
        )
        samples[bucket.value] = rows
    return samples


# ---------- 실행 (작업 실행기) ----------


class LoopStopped(Exception):
    """사람이 멈추거나 끝내라고 했다."""


@dataclass
class RoundState:
    """되풀이 학습의 지금 상태. 버전은 번호(id)로 기억한다(세션을 되돌리면 객체가 만료되므로 다시 읽는다)."""

    best_id: int | None = None
    previous_id: int | None = None
    no_gain: int = 0
    # 되돌려 사람 확인으로 넘긴 문장 (다시 고치지 않는다)
    tried: set[int] = field(default_factory=set)
    first_score: float | None = None
    first_counts: dict[str, int] = field(default_factory=dict)
    stop_reason: str = ""


class TrainingLoop:
    """학습 에이전트 실행 한 번 (작업 실행기의 세션 하나). 사건마다 커밋해 화면이 바로 본다."""

    def __init__(
        self,
        db: AsyncSession,
        *,
        run: HelperRun,
        job_id: int,
        device: str,
        mode: str,
        minutes: int,
        chosen: TrainingSettings,
        manual_keys: list[str],
        base: str,
        roles: splits.TrainingRoles | None,
        decision_model_connection: Any,
        decision_model_transport: httpx.AsyncBaseTransport | None,
        command: list[str] | None,
    ) -> None:
        self.db = db
        # 분할마다 이번 학습의 자리(시작할 때 정함, 없으면 분할 이름으로 짐작: 분할을 고르기 전에 넣은 작업)
        self.roles = roles
        # 시작할 때 정한 설정과 사람이 직접 정한 칸. 되풀이 학습의 모든 버전이 같은 설정이다
        # (바뀌는 것은 데이터뿐이라 고친 효과를 잴 수 있다).
        self.chosen = chosen
        self.manual_keys = manual_keys
        # 베이스 모델 이름(버전의 base_model, 학습 프로세스가 가중치를 가져오는 폴더)
        self.base = base
        # 설정 찾기의 결과(버전의 settings.search) · 계획의 버전 하나 어림(초, 설정 찾기를 할 시간이 있는지 본다)
        self.search: dict[str, Any] | None = None
        # 메모리 확인의 결과(버전의 settings.memory): 배치 · 최대 길이 · 잰 최대 메모리 · 배치를 줄인 횟수
        self.probe: dict[str, Any] | None = None
        self.plan_seconds: float | None = None
        self.run_id = run.id
        self.dataset_id = run.dataset_id
        self.job_id = job_id
        self.device = device
        self.mode = mode
        self.minutes = minutes
        self.decision_model_connection = decision_model_connection
        self.decision_model_transport = decision_model_transport
        self.command = command
        self.steps: list[dict[str, Any]] = [dict(step) for step in run.steps]
        self.step_no = 0
        self.settings = get_settings()
        self.started = time.monotonic()
        self.labels: list[Label] = []
        self.state = RoundState()

    # ----- 말 · 단계 -----

    async def emit(self, kind: HelperEventKind, payload: dict[str, Any]) -> int:
        event = await helper_service.add_event(
            self.db, run_id=self.run_id, step=self.step_no, kind=kind, payload=payload
        )
        await self.db.commit()
        return event.id

    async def say(self, question: str, answer: str) -> None:
        await self.emit(HelperEventKind.SAY, {"text": question, "ask": True})
        await self.emit(HelperEventKind.SAY, {"text": answer, "ask": False})

    async def notice(self, text: str, *, tone: str = "info") -> None:
        await self.emit(HelperEventKind.NOTICE, {"text": text, "tone": tone})

    def _row(self, key: str) -> dict[str, Any] | None:
        return next((row for row in self.steps if row["key"] == key), None)

    async def add_step(
        self, key: str, title: str, *, stage: int, stage_title: str, who: str
    ) -> None:
        """단계 하나를 더하고 지금 단계로 삼는다."""
        no = max((int(row["no"]) for row in self.steps), default=0) + 1
        self.steps.append(
            {
                "key": key,
                "no": no,
                "title": title,
                "status": "running",
                "stage": stage,
                "stage_title": stage_title,
                "facts": {"who": who},
            }
        )
        self.step_no = no
        await self.save_steps()

    async def update_step(self, key: str, **fields: Any) -> None:
        row = self._row(key)
        if row is not None:
            facts = fields.pop("facts", None)
            row.update(fields)
            if facts:
                row["facts"] = {**row.get("facts", {}), **facts}
        await self.save_steps()

    async def save_steps(self) -> None:
        await helper_service.set_steps(
            self.db, run_id=self.run_id, steps=self.steps, step_now=self.step_no
        )
        await self.db.commit()

    async def check_stop(self) -> None:
        if await helper_service.is_stop_requested(self.db, run_id=self.run_id):
            raise LoopStopped

    def elapsed(self) -> float:
        return time.monotonic() - self.started

    def remaining(self) -> float | None:
        if self.minutes <= 0:
            return None
        return self.minutes * 60 - self.elapsed()

    # ----- 흐름 -----

    async def run(self) -> None:
        self.labels = list(
            await self.db.scalars(
                select(Label).where(Label.dataset_id == self.dataset_id).order_by(Label.id)
            )
        )
        await self._plan()
        await self._probe()
        if "lr" not in self.manual_keys:
            await self._search()
        round_no = 0
        while True:
            round_no += 1
            await self.check_stop()
            model = await self._train(round_no)
            await self._decide(model)
            if self.mode == MODE_ONCE:
                self.state.stop_reason = "한 번 학습"
                break
            reason = self._stop_reason(round_no, model)
            if reason:
                self.state.stop_reason = reason
                break
            source = model if model.kept else await self._model(self.state.best_id)
            fixed = await self._fix(round_no, source=source, holder=model)
            if fixed == 0:
                self.state.stop_reason = "고칠 데이터 탓 없음"
                break
        await self._finish(status=HelperRunStatus.DONE)

    def _stop_reason(self, round_no: int, model: TrainedModel) -> str:
        if self.state.no_gain >= NO_GAIN_LIMIT:
            return f"나아지지 않음 {NO_GAIN_LIMIT}번"
        if round_no >= MAX_MODELS:
            return f"최대 {MAX_MODELS}버전"
        remaining = self.remaining()
        seconds = float(model.metrics.get("seconds") or 0)
        # 다음 모델을 다 학습할 시간이 남지 않았으면 여기서 끝낸다.
        if remaining is not None and remaining < seconds:
            return f"시간 {minutes_text(self.minutes)}"
        return ""

    async def _plan(self) -> None:
        chosen = self.chosen
        plan = await training_plan(
            self.db,
            dataset_id=self.dataset_id,
            manual=asdict(chosen),
            device=self.device,
            base=self.base,
            chosen_splits=splits.role_texts(self.roles) if self.roles is not None else None,
        )
        if plan.blocked:
            raise ExternalServiceError(plan.blocked)
        fit = next((row for row in plan.devices if row.key == self.device), None)
        minutes = minutes_text(self.minutes)
        mode = "되풀이 학습" if self.mode == MODE_AUTO else "한 번 학습"
        estimate = f"약 {math.ceil((fit.seconds if fit else 0) / 60)}분" if fit else "—"
        self.plan_seconds = float(fit.seconds) if fit else None
        await self.update_step(PLAN_KEY, status="running")
        who = (
            f"직접 {len(self.manual_keys)}칸 · 나머지 학습 에이전트"
            if self.manual_keys
            else "설정 모두 학습 에이전트"
        )
        await self.say(
            "무엇으로 어떻게 학습하나?",
            f"{plan.base_model} 전체 층 · 학습률 {self._lr_text()} · 최대 {chosen.epochs}에폭 · "
            f"배치 {chosen.batch} · 최대 {chosen.max_len}토큰 · {chosen.folds}폴드 · {who} · "
            f"문장 {plan.rows:,} · 라벨 {plan.labels} · 평가셋 {plan.eval_rows:,}(데이터의 분할) · {self.device}",
        )
        await self.say(
            "얼마나 하나?",
            f"{mode} · {minutes} · 모델마다 {estimate} · 나빠지면 되돌림",
        )
        await self.update_step(PLAN_KEY, status="done", facts={"time": _clock(self.elapsed())})

    def _lr_text(self) -> str:
        """계획 말의 학습률: 직접 정했으면 그 값, 아니면 설정 찾기."""
        if "lr" in self.manual_keys:
            return rate_text(self.chosen.lr)
        return "찾기(" + " · ".join(rate_text(rate) for rate in SEARCH_LEARNING_RATES) + ")"

    def _spec(
        self, rows: list[TrainingRow], label_ids: list[int], settings: dict[str, Any]
    ) -> dict:
        """학습 프로세스에 넘길 설정 파일 내용."""
        base = base_models.get_base_model(self.settings, self.base).folder
        if base is None:
            raise ExternalServiceError(BASE_MISSING_MESSAGE)
        index_of = {label_id: index for index, label_id in enumerate(label_ids)}
        return {
            "task": "text_classification",
            "base": str(base),
            "device": self.device,
            "texts": [row.text for row in rows],
            "labels": [index_of[row.label_id] for row in rows],
            "split": [row.split for row in rows],
            "num_labels": len(label_ids),
            "save_model": True,
            **settings,
        }

    async def _probe(self) -> None:
        """메모리 확인: 가장 긴 문장들로 배치 하나를 몇 걸음 먼저 돌려 끝까지 버티는지 본다.

        모자라면 배치를 반으로 줄여 다시 본다(MIN_PROBE_BATCH까지). 배치를 직접 정했거나 더 줄일 수 없으면
        ExternalServiceError로 실행을 끝낸다(한참 학습한 뒤에 터지지 않게).
        """
        key = "probe"
        await self.add_step(key, "메모리 확인", stage=0, stage_title="설정", who=WHO_TRAINING)
        await jobs.start_phase(self.db, job_id=self.job_id, phase="메모리 확인", total=None)
        await self.db.commit()
        rows = await training_rows(
            self.db, dataset_id=self.dataset_id, folds=self.chosen.folds, roles=self.roles
        )
        label_ids = sorted({row.label_id for row in rows})
        work_dir = training_service.model_folder(
            self.settings, dataset_id=self.dataset_id, number=0
        ).with_name(f"probe-{self.run_id}")
        started = time.monotonic()
        batch = self.chosen.batch
        halved = 0

        async def should_stop() -> bool:
            return await helper_service.is_stop_requested(self.db, run_id=self.run_id)

        async def ignore(_message: dict[str, Any]) -> None:
            return None

        try:
            while True:
                await self.update_step(key, plan=f"배치 {batch}")
                settings = {
                    **asdict(replace(self.chosen, batch=batch)),
                    "probe": True,
                    "save_model": False,
                }
                try:
                    result = await training_service.run_trainer(
                        self._spec(rows, label_ids, settings),
                        work_dir=work_dir,
                        on_progress=ignore,
                        should_stop=should_stop,
                        command=self.command,
                    )
                except training_service.TrainingStopped:
                    raise LoopStopped from None
                if result.get("ok"):
                    break
                can_halve = "batch" not in self.manual_keys and batch // 2 >= MIN_PROBE_BATCH
                if not can_halve:
                    raise ExternalServiceError(
                        PROBE_FAILED_MESSAGE.format(
                            device=self.device, batch=batch, max_len=self.chosen.max_len
                        )
                    )
                await self.say(
                    "메모리가 버티나?",
                    f"배치 {batch} · {self.chosen.max_len}토큰에서 모자람 → 배치 {batch // 2}로 다시 봄",
                )
                batch //= 2
                halved += 1
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)
        self.chosen = replace(self.chosen, batch=batch)
        peak = int(result.get("peak_bytes") or 0)
        self.probe = {
            "batch": batch,
            "max_len": self.chosen.max_len,
            "tokens": int(result.get("tokens") or 0),
            "peak_bytes": peak,
            "halved": halved,
        }
        memory = f"최대 {peak / 1024**3:.1f}GB" if peak else "메모리는 재지 않음(CPU)"
        await self.say(
            "끝까지 돌 수 있나?",
            f"가장 긴 {batch}문장 · {result.get('tokens')}토큰으로 두 걸음 · {memory} · 버팀",
        )
        await self.update_step(
            key, status="done", plan="", facts={"time": _clock(time.monotonic() - started)}
        )

    async def _search(self) -> None:
        """설정 찾기: 학습률 후보를 실제로 학습해 교차 검증 매크로 F1로 고른다(평가셋은 보지 않는다).

        후보 모두를 첫 폴드들로 재고 위 SEARCH_KEEP개만 다음 폴드들을 더 잰다. 시간 상한 안에 찾기와 버전 하나를
        다 할 수 없으면 찾지 않고 학습 에이전트의 기본 학습률을 쓴다.
        """
        key = "search"
        await self.add_step(key, "설정 찾기", stage=0, stage_title="설정", who=WHO_TRAINING)
        remaining = self.remaining()
        plan_seconds = self.plan_seconds or 0
        share = search_share(self.chosen.folds)
        if remaining is not None and remaining < plan_seconds * (share + 1):
            await self.say(
                "학습률은 얼마로 하나?",
                f"시간이 모자라 찾지 않음 · 기본 {rate_text(LEARNING_RATE)}",
            )
            await self.update_step(key, status="done", facts={"time": "—"})
            return
        rows = await training_rows(
            self.db, dataset_id=self.dataset_id, folds=self.chosen.folds, roles=self.roles
        )
        label_ids = sorted({row.label_id for row in rows})
        index_of = {label_id: index for index, label_id in enumerate(label_ids)}
        truth = np.asarray([index_of[row.label_id] for row in rows])
        names = {label.id: label.name for label in self.labels}
        started = time.monotonic()
        await jobs.start_phase(self.db, job_id=self.job_id, phase="설정 찾기", total=None)
        await self.db.commit()

        predictions: dict[float, np.ndarray] = {}
        scores: dict[float, float] = {}
        # 후보마다의 학습 폴더 (재고 나면 지운다, 모델 파일은 남기지 않는다)
        search_root = training_service.model_folder(
            self.settings, dataset_id=self.dataset_id, number=0
        ).with_name(f"search-{self.run_id}")

        async def measure(rate: float, folds: tuple[int, ...]) -> float:
            """학습률 rate로 folds를 학습해 지금까지 잰 폴드 전체의 교차 검증 매크로 F1을 돌려준다."""
            settings = {
                **asdict(replace(self.chosen, lr=rate)),
                "patience": EARLY_STOP_PATIENCE,
                "seed": SPLIT_SEED,
                "folds_to_run": list(folds),
                "final": False,
                "save_model": False,
            }
            spec = self._spec(rows, label_ids, settings)
            work_dir = search_root / rate_text(rate)
            await self.update_step(key, plan=rate_text(rate))

            async def on_progress(message: dict[str, Any]) -> None:
                done = int(message.get("done") or 0)
                total = int(message.get("total") or 0) or None
                percent = f" {min(99, round(done * 100 / total))}%" if total else ""
                await self.update_step(key, plan=f"{rate_text(rate)}{percent}")

            async def should_stop() -> bool:
                return await helper_service.is_stop_requested(self.db, run_id=self.run_id)

            try:
                result = await training_service.run_trainer(
                    spec,
                    work_dir=work_dir,
                    on_progress=on_progress,
                    should_stop=should_stop,
                    command=self.command,
                )
            except training_service.TrainingStopped:
                raise LoopStopped from None
            finally:
                shutil.rmtree(work_dir, ignore_errors=True)
            done_rows = [index for index, row in enumerate(result["probabilities"]) if row]
            merged = predictions.get(rate, np.full(len(rows), -1))
            for index in done_rows:
                merged[index] = int(np.argmax(result["probabilities"][index]))
            predictions[rate] = merged
            measured = merged >= 0
            metrics = training_metrics(
                truth, merged, is_eval=measured, label_ids=label_ids, names=names
            )
            return float(metrics["macro_f1"])

        # 폴드 수가 적으면(직접 2폴드 등) 있는 폴드만 잰다.
        first_folds = tuple(fold for fold in SEARCH_FIRST_FOLDS if fold < self.chosen.folds)
        more_folds = tuple(fold for fold in SEARCH_MORE_FOLDS if fold < self.chosen.folds)
        try:
            for rate in SEARCH_LEARNING_RATES:
                scores[rate] = await measure(rate, first_folds)
            first = dict(scores)
            # 같은 점수면 기본 학습률에 가까운 것을 먼저 둔다(로그 거리).
            ranked = sorted(
                SEARCH_LEARNING_RATES,
                key=lambda rate: (-scores[rate], abs(math.log(rate / LEARNING_RATE))),
            )
            finalists = ranked[:SEARCH_KEEP]
            for rate in finalists:
                if more_folds:
                    scores[rate] = await measure(rate, more_folds)
        finally:
            # 멈추거나 실패해도 후보 학습 폴더를 남기지 않는다.
            shutil.rmtree(search_root, ignore_errors=True)
        best = min(finalists, key=lambda rate: (-scores[rate], abs(math.log(rate / LEARNING_RATE))))
        self.chosen = replace(self.chosen, lr=best)
        self.search = {
            "lr": {
                rate_text(rate): {"first": round(first[rate], 4), "final": round(scores[rate], 4)}
                if rate in finalists
                else {"first": round(first[rate], 4)}
                for rate in SEARCH_LEARNING_RATES
            },
            "picked": best,
            "folds": [*first_folds, *more_folds],
        }
        first_line = " · ".join(
            f"{rate_text(rate)} {first[rate]:.3f}" for rate in SEARCH_LEARNING_RATES
        )
        final_line = " · ".join(f"{rate_text(rate)} {scores[rate]:.3f}" for rate in finalists)
        await self.say(
            "학습률은 얼마가 좋나?",
            f"폴드 {len(first_folds)}개: {first_line} → 위 {SEARCH_KEEP}개 폴드 "
            f"{len(first_folds) + len(more_folds)}개: {final_line} → {rate_text(best)}",
        )
        await self.update_step(
            key,
            status="done",
            plan="",
            facts={"time": _clock(time.monotonic() - started)},
        )

    async def _train(self, round_no: int) -> TrainedModel:
        """버전 하나를 학습하고 잰다(예측 · 지표 · 틀린 것 나누기)."""
        number = await training_service.next_number(self.db, dataset_id=self.dataset_id)
        stage_title = f"모델 #{number}"
        key = f"train-{number}"
        await self.add_step(
            key, f"학습 #{number}", stage=round_no, stage_title=stage_title, who=WHO_TRAINING
        )
        chosen = self.chosen
        rows = await training_rows(
            self.db, dataset_id=self.dataset_id, folds=chosen.folds, roles=self.roles
        )
        if problem := _data_problem(rows, chosen.folds):
            raise ExternalServiceError(problem)
        pool_count = sum(1 for row in rows if row.split >= 0)
        label_ids = sorted({row.label_id for row in rows})
        index_of = {label_id: index for index, label_id in enumerate(label_ids)}
        names = {label.id: label.name for label in self.labels}
        settings = {
            **asdict(chosen),
            "patience": EARLY_STOP_PATIENCE,
            "seed": SPLIT_SEED,
            "eval_share": await splitting.eval_share(self.db, dataset_id=self.dataset_id),
            # 자리마다 분할 이름 (버전 페이지가 어느 분할로 학습 · 평가했는지 보인다)
            "splits": await splits.role_names(
                self.db,
                dataset_id=self.dataset_id,
                roles=self.roles or await training_roles(self.db, dataset_id=self.dataset_id),
            ),
            # 사람이 직접 정한 칸 (모델 탭의 설정 카드가 '직접'으로 보인다)
            "manual": [key for key in SETTING_KEYS if key in self.manual_keys],
            # 설정 찾기의 후보 점수와 고른 값 (찾지 않았으면 없음)
            **({"search": self.search} if self.search else {}),
            # 메모리 확인의 결과 (학습 프로세스의 probe 표시와 겹치지 않게 다른 이름)
            **({"memory": self.probe} if self.probe else {}),
            # 모델이 내는 칸 차례의 라벨 이름 (로드해서 예측할 때 칸 번호 → 이름, 스튜디오도 읽는다).
            # 학습 프로세스 설정의 labels(문장마다 라벨 번호)와 겹치지 않는 이름이다.
            "label_names": [names.get(label_id, str(label_id)) for label_id in label_ids],
        }
        model = TrainedModel(
            dataset_id=self.dataset_id,
            module=classification_service.MODULE_NAME,
            number=number,
            run_id=self.run_id,
            status=TrainingStatus.RUNNING.value,
            base_model=self.base,
            device=self.device,
            settings=settings,
            train_count=pool_count,
            eval_count=len(rows) - pool_count,
            data_key=training_service.data_key(
                (row.record_id, (row.label_id, row.text), row.split < 0) for row in rows
            ),
            started_at=datetime.now(UTC),
        )
        self.db.add(model)
        await self.db.commit()
        await jobs.start_phase(self.db, job_id=self.job_id, phase=f"학습 #{number}", total=None)
        await self.db.commit()

        work_dir = training_service.model_folder(
            self.settings, dataset_id=self.dataset_id, number=number
        )
        spec = self._spec(rows, label_ids, settings)
        written = {"at": 0.0}

        async def on_progress(message: dict[str, Any]) -> None:
            now = time.monotonic()
            if now - written["at"] < PROGRESS_WRITE_S:
                return
            written["at"] = now
            done = int(message.get("done") or 0)
            total = int(message.get("total") or 0) or None
            await jobs.set_progress(self.db, job_id=self.job_id, done=done, total=total)
            percent = f"{min(99, round(done * 100 / total))}%" if total else ""
            await self.update_step(key, plan=percent)

        async def should_stop() -> bool:
            return await helper_service.is_stop_requested(self.db, run_id=self.run_id)

        try:
            result = await training_service.run_trainer(
                spec,
                work_dir=work_dir,
                on_progress=on_progress,
                should_stop=should_stop,
                command=self.command,
            )
        except training_service.TrainingStopped:
            model.status = TrainingStatus.STOPPED.value
            model.finished_at = datetime.now(UTC)
            await self.db.commit()
            raise LoopStopped from None
        except ExternalServiceError as error:
            model.status = TrainingStatus.FAILED.value
            model.error = error.message
            model.finished_at = datetime.now(UTC)
            await self.db.commit()
            raise

        probabilities = np.asarray(result["probabilities"], dtype=np.float32)
        predicted_index = probabilities.argmax(axis=1)
        truth_index = np.asarray([index_of[row.label_id] for row in rows])
        is_eval = np.asarray([row.split < 0 for row in rows])
        metrics = training_metrics(
            truth_index,
            predicted_index,
            is_eval=is_eval,
            label_ids=label_ids,
            names=names,
        )
        metrics["thresholds"] = threshold_table(
            probabilities.max(axis=1)[is_eval], (predicted_index == truth_index)[is_eval]
        )
        metrics.update(
            {
                "curve": result.get("curve") or {},
                "best_epochs": result.get("best_epochs") or [],
                "final_epochs": result.get("final_epochs"),
                "seconds": result.get("seconds"),
                # 학습하는 동안 장치가 가장 많이 쓴 메모리(바이트, CPU는 0)
                "peak_bytes": result.get("peak_bytes"),
                "train_accuracy": result.get("train_accuracy"),
                "train_minus_eval": round(
                    float(result.get("train_accuracy") or 0) - metrics["accuracy"], 4
                ),
            }
        )
        # 새로 맞힘 · 새로 틀림은 지금까지 가장 좋은 버전과 견준다(유지 · 되돌림을 정하는 기준과 같다).
        best = await self._model(self.state.best_id)
        if best is not None:
            metrics["newly"] = {
                "against": best.number,
                **await self._newly(best, rows, predicted_index, label_ids),
            }

        await self._save_predictions(
            model, rows, probabilities, predicted_index, label_ids=label_ids
        )
        await self.update_step(key, plan="판정 모델")
        counts = await self._blame(model, rows, probabilities, predicted_index, label_ids=label_ids)
        metrics["counts"] = counts
        model.metrics = metrics
        model.score = metrics["macro_f1"]
        model.status = TrainingStatus.DONE.value
        model.finished_at = datetime.now(UTC)
        model.folder = str(work_dir.relative_to(self.settings.storage_path) / "model")
        await self.db.commit()
        if self.state.first_score is None:
            self.state.first_score = model.score
            self.state.first_counts = counts
        await self.update_step(
            key,
            status="done",
            plan="",
            delta=None,
            facts={"time": _clock(float(result.get("seconds") or 0))},
        )
        await self.say(
            f"#{number}은 얼마나 맞히나?",
            f"평가셋 F1 {model.score:.3f} · 정확도 {metrics['accuracy'] * 100:.1f}% · "
            f"틀린 것 데이터 탓 {counts['data']} · 모델 탓 {counts['model']} · 애매 {counts['unsure']}",
        )
        return model

    async def _model(self, model_id: int | None) -> TrainedModel | None:
        """버전을 DB에서 다시 읽는다."""
        if model_id is None:
            return None
        return await self.db.get(TrainedModel, model_id, populate_existing=True)

    async def _decide(self, model: TrainedModel) -> None:
        """가장 좋은 버전과 견줘 유지 · 되돌림을 정한다."""
        state = self.state
        key = f"train-{model.number}"
        best = await self._model(state.best_id)
        previous = await self._model(state.previous_id)
        score = float(model.score or 0)
        best_score = float(best.score or 0) if best is not None else 0.0
        if best is None:
            model.kept = True
            state.best_id = model.id
            verdict = "첫 버전"
        elif score >= best_score + MIN_GAIN:
            model.kept = True
            verdict = f"나아짐 · #{best.number} {best_score:.3f} → {score:.3f}"
            state.best_id = model.id
            state.no_gain = 0
        elif self._is_worse(model, best_score=best_score) and previous is not None:
            model.kept = False
            state.no_gain += 1
            reverted = await self._rollback(previous)
            verdict = f"나빠짐 · #{best.number} {best_score:.3f} → {score:.3f} · 되돌림 {reverted}"
        else:
            model.kept = True
            state.no_gain += 1
            verdict = f"비슷함 · #{best.number} {best_score:.3f} → {score:.3f}"
            if score < best_score - MIN_GAIN:
                newly = model.metrics.get("newly") or {}
                verdict += f" · 우연 범위(새로 맞힘 {newly.get('right', 0)} · 틀림 {newly.get('wrong', 0)})"
            if score > best_score:
                state.best_id = model.id
        await self.db.commit()
        grade = "good" if model.kept else "warn"
        before = f"{best_score:.3f}" if best is not None else "—"
        await self.update_step(key, delta=[before, f"{score:.3f}", grade])
        await self.notice(verdict, tone="info" if model.kept else "warn")
        state.previous_id = model.id

    @staticmethod
    def _is_worse(model: TrainedModel, *, best_score: float) -> bool:
        """F1이 MIN_GAIN 넘게 내렸고, 가장 좋은 버전과 엇갈린 평가셋 문장으로도 우연이라 보기 어려운가."""
        newly = (model.metrics or {}).get("newly") or {}
        is_drop = float(model.score or 0) < best_score - MIN_GAIN
        chance = sign_test_p(int(newly.get("right", 0)), int(newly.get("wrong", 0)))
        return is_drop and chance <= ROLLBACK_P

    async def _rollback(self, previous: TrainedModel) -> int:
        """앞 버전 뒤에 고친 것을 되돌리고 그 문장들을 사람 확인으로 넘긴다. 되돌린 수를 돌려준다."""
        fixes = previous.fixes or {}
        total = 0
        for event_id in fixes.get("events", []):
            result = await helper_tools.undo(self.db, run_id=self.run_id, event_id=int(event_id))
            total += result.reverted
        record_ids = [int(record_id) for record_id in fixes.get("records", [])]
        self.state.tried.update(record_ids)
        if record_ids:
            texts = list(
                await self.db.scalars(
                    select(Record.text).where(Record.id.in_(record_ids)).order_by(Record.id)
                )
            )
            await self.emit(
                HelperEventKind.HOLD,
                {
                    "items": [
                        {"text": text, "facts": "되돌림", "why": "고친 뒤 평가셋 점수가 떨어짐"}
                        for text in texts[: helper_tools.CHANGE_SAMPLE_COUNT * 4]
                    ]
                },
            )
            await helper_service.add_usage(self.db, run_id=self.run_id, held=len(record_ids))
            await self.db.commit()
        previous.fixes = {**fixes, "reverted": total}
        await self.db.commit()
        return total

    async def _fix(
        self, round_no: int, *, source: TrainedModel | None, holder: TrainedModel
    ) -> int:
        """source 버전의 데이터 탓 문장을 확신이 큰 것부터 절반까지 라벨을 고친다(데이터 에이전트의 일).

        고친 것은 holder(방금 학습한 버전)의 '뒤에 고친 것'으로 적는다. 다음 버전이 나빠지면 이것을 되돌린다.
        고친 수를 돌려준다.
        """
        if source is None:
            return 0
        key = f"fix-{holder.number}"
        await self.add_step(
            key,
            "데이터 탓 고치기",
            stage=round_no,
            stage_title=f"모델 #{holder.number}",
            who=WHO_DATA,
        )
        query = (
            select(ModelPrediction.record_id, ModelPrediction.predicted_label_id)
            .join(Record, Record.id == ModelPrediction.record_id)
            .where(
                ModelPrediction.model_id == source.id,
                ModelPrediction.bucket == ModelBucket.DATA.value,
                ModelPrediction.in_eval.is_(False),
                # 학습한 뒤 사람이 라벨을 바꾼 문장은 건드리지 않는다.
                Record.label_id == ModelPrediction.label_id,
                classification_service.IS_INCLUDED,
            )
            .order_by(
                (
                    func.coalesce(ModelPrediction.decision_model_prob, 0)
                    * ModelPrediction.predicted_prob
                ).desc(),
                ModelPrediction.record_id,
            )
        )
        candidates = [row for row in await self.db.execute(query) if row[0] not in self.state.tried]
        if not candidates:
            await self.update_step(key, status="skipped", plan="없음")
            return 0
        take = max(1, math.ceil(len(candidates) * FIX_SHARE))
        picked = candidates[:take]
        await self.say(
            "데이터 탓을 얼마나 고치나?",
            f"{len(candidates)}문장 가운데 확신이 큰 {len(picked)}문장 · 라벨을 모델 = 판정 모델로 · "
            "나머지는 다음 모델로 다시 잼",
        )
        targets = {int(record_id): int(label_id) for record_id, label_id in picked}
        changed = await helper_tools.relabel(
            self.db,
            run_id=self.run_id,
            step=self.step_no,
            dataset_id=self.dataset_id,
            targets=targets,
            tool=FIX_TOOL,
        )
        event_id = await self.db.scalar(
            select(func.max(HelperEvent.id)).where(
                HelperEvent.run_id == self.run_id,
                HelperEvent.kind == HelperEventKind.CHANGE.value,
            )
        )
        holder.fixes = {
            "source": source.number,
            "events": [int(event_id)] if changed and event_id else [],
            "records": list(targets) if changed else [],
            "relabel": changed,
            "found": len(candidates),
        }
        await self.db.commit()
        await self.update_step(
            key,
            status="done",
            delta=[f"{len(candidates)}문장", f"{len(candidates) - changed}문장", "good"],
            facts={"changed": changed, "rule": True},
        )
        return changed

    async def _finish(self, *, status: HelperRunStatus, message: str | None = None) -> None:
        """남길 것 밖의 체크포인트를 지우고, 보고를 적고 끝낸다."""
        best = await self._model(self.state.best_id)
        await model_catalog.prune_checkpoints(
            self.db, settings=self.settings, dataset_id=self.dataset_id
        )
        no = max((int(row["no"]) for row in self.steps), default=0) + 1
        self.steps.append({"key": REPORT_KEY, "no": no, "title": "보고", "status": "running"})
        self.step_no = no
        await self.save_steps()
        await self._report(best)
        await self.update_step(REPORT_KEY, status="done")
        await helper_service.finish_run(self.db, run_id=self.run_id, status=status, error=message)
        await self.db.commit()

    async def _report(self, best: TrainedModel | None) -> None:
        state = self.state
        models = await training_service.list_models(self.db, dataset_id=self.dataset_id)
        done = [
            model
            for model in models
            if model.run_id == self.run_id and model.status == TrainingStatus.DONE
        ]
        first_model = done[-1] if done else None
        last_counts = (best.metrics.get("counts") if best is not None else None) or {}
        rows = [
            {
                "name": name,
                "from": str(state.first_counts.get(bucket, "—")),
                "to": str(last_counts.get(bucket, "—")),
                "grade": "good" if int(last_counts.get(bucket, 0)) == 0 else "warn",
            }
            for bucket, name in (("data", "데이터 탓"), ("model", "모델 탓"), ("unsure", "애매"))
        ]
        reverted = sum(1 for model in done if model.kept is False)
        run = await helper_service.get_run(self.db, run_id=self.run_id)
        first = f"{state.first_score:.3f}" if state.first_score is not None else "—"
        last = f"{best.score:.3f}" if best is not None and best.score is not None else "—"
        first_name = f"#{first_model.number} {first}" if first_model else "—"
        last_name = f"#{best.number} {last}" if best is not None else "—"
        payload = {
            "title": "보고 · 학습",
            "overall": [first_name, last_name],
            "overall_grade": ["good", "good"],
            # 학습 보고에는 검사 등급이 없다(화면은 심각 · 주의 수를 빼고 보인다).
            "counts": None,
            "kpi": [
                {"name": "평가셋 F1", "from": first, "to": last},
                {"name": "모델", "from": str(len(done)), "to": f"되돌림 {reverted}"},
            ],
            "rows": rows,
            "more": 0,
            "changed": f"라벨 바꾸기 {run.changed:,}" if run.changed else "",
            "cost": {
                "llm": 0,
                "decision_model": run.decision_model_calls,
                "time": _clock(self.elapsed()),
            },
        }
        await self.emit(HelperEventKind.REPORT, payload)
        if state.stop_reason:
            await self.notice(f"끝냄 · {state.stop_reason}")

    # ----- 재기 -----

    async def _save_predictions(
        self,
        model: TrainedModel,
        rows: list[TrainingRow],
        probabilities: np.ndarray,
        predicted_index: np.ndarray,
        *,
        label_ids: list[int],
    ) -> None:
        values = []
        for position, row in enumerate(rows):
            predicted = int(predicted_index[position])
            truth = label_ids.index(row.label_id)
            values.append(
                {
                    "model_id": model.id,
                    "record_id": row.record_id,
                    "in_eval": row.split < 0,
                    "label_id": row.label_id,
                    "predicted_label_id": label_ids[predicted],
                    "predicted_prob": float(probabilities[position, predicted]),
                    "label_prob": float(probabilities[position, truth]),
                }
            )
        for start in range(0, len(values), helper_tools.CHANGE_INSERT_CHUNK):
            await self.db.execute(
                insert(ModelPrediction), values[start : start + helper_tools.CHANGE_INSERT_CHUNK]
            )
        await self.db.commit()

    async def _blame(
        self,
        model: TrainedModel,
        rows: list[TrainingRow],
        probabilities: np.ndarray,
        predicted_index: np.ndarray,
        *,
        label_ids: list[int],
    ) -> dict[str, int]:
        """평가셋 밖의 틀린 문장을 누가 고칠지로 나눈다(확신이 큰 것은 판정 모델에 함께 묻는다)."""
        wrong: list[tuple[int, int, float]] = []
        for position, row in enumerate(rows):
            if row.split < 0:
                continue
            predicted = int(predicted_index[position])
            if label_ids[predicted] == row.label_id:
                continue
            wrong.append((position, predicted, float(probabilities[position, predicted])))
        wrong.sort(key=lambda item: -item[2])
        buckets: dict[int, tuple[str, int | None, float | None]] = {}
        asked = 0
        questions = semantic_checks.decision_model_questions(self.labels)
        label_by_name = {label.name: label.id for label in self.labels}
        for position, predicted, prob in wrong:
            row = rows[position]
            if prob < UNSURE_PROB:
                # 모델도 확신이 없다: 라벨은 그대로 두고 다음 학습에 맡긴다.
                buckets[row.record_id] = (ModelBucket.MODEL.value, None, None)
                continue
            decision_model_label: int | None = None
            decision_model_prob: float | None = None
            if self.decision_model_connection is not None and asked < MAX_DECISION_MODEL_PER_ROUND:
                if asked % 20 == 0:
                    await self.check_stop()
                try:
                    decision = await decision_model.decide(
                        self.decision_model_connection,
                        state={"text": row.text},
                        questions=questions,
                        transport=self.decision_model_transport,
                    )
                    asked += 1
                    answer = decision.answers.get(semantic_checks.DECISION_MODEL_QUESTION)
                    if answer is not None and answer.choice in label_by_name:
                        decision_model_label = label_by_name[answer.choice]
                        decision_model_prob = float(answer.probabilities.get(answer.choice, 0.0))
                except ExternalServiceError as error:
                    await self.notice(error.message, tone="warn")
                    self.decision_model_connection = None
            target = label_ids[predicted]
            decision_model_sure = (
                decision_model_prob is not None and decision_model_prob >= DECISION_MODEL_MIN
            )
            if prob >= CONFIDENT_PROB and decision_model_sure and decision_model_label == target:
                bucket = ModelBucket.DATA.value
            elif decision_model_sure and decision_model_label == row.label_id:
                bucket = ModelBucket.MODEL.value
            else:
                bucket = ModelBucket.UNSURE.value
            buckets[row.record_id] = (bucket, decision_model_label, decision_model_prob)
        if asked:
            await helper_service.add_usage(self.db, run_id=self.run_id, decision_model_calls=asked)
        for record_id, (bucket, decision_model_label, decision_model_prob) in buckets.items():
            await self.db.execute(
                ModelPrediction.__table__.update()
                .where(
                    ModelPrediction.model_id == model.id,
                    ModelPrediction.record_id == record_id,
                )
                .values(
                    bucket=bucket,
                    decision_model_label_id=decision_model_label,
                    decision_model_prob=decision_model_prob,
                )
            )
        await self.db.commit()
        counts = Counter(bucket for bucket, _, _ in buckets.values())
        return {bucket.value: counts.get(bucket.value, 0) for bucket in ModelBucket}

    async def _newly(
        self,
        previous: TrainedModel,
        rows: list[TrainingRow],
        predicted_index: np.ndarray,
        label_ids: list[int],
    ) -> dict[str, int]:
        """앞 버전과 견줘 평가셋에서 새로 맞힌 · 새로 틀린 문장 수."""
        before = dict(
            (
                await self.db.execute(
                    select(ModelPrediction.record_id, ModelPrediction.predicted_label_id).where(
                        ModelPrediction.model_id == previous.id, ModelPrediction.in_eval.is_(True)
                    )
                )
            ).all()
        )
        right = wrong = 0
        for position, row in enumerate(rows):
            if row.split >= 0 or row.record_id not in before:
                continue
            was_right = before[row.record_id] == row.label_id
            is_right = label_ids[int(predicted_index[position])] == row.label_id
            right += int(is_right and not was_right)
            wrong += int(was_right and not is_right)
        return {"right": right, "wrong": wrong}


# ---------- 처리 함수 (jobs.py가 부른다) ----------


async def run_training(
    db: AsyncSession,
    *,
    run_id: int,
    job_id: int,
    device: str,
    mode: str,
    minutes: int,
    settings: dict[str, Any],
    manual_keys: list[str] | None = None,
    base: str | None = None,
    split_roles: list[str] | None = None,
    decision_model_transport: httpx.AsyncBaseTransport | None = None,
    command: list[str] | None = None,
) -> None:
    """학습 에이전트 실행 한 번을 끝까지 돈다. settings는 시작할 때 정한 설정(모든 버전이 같다),
    base는 베이스 모델 이름(없으면 기본 베이스 모델: 베이스 모델을 고르기 전에 넣은 작업),
    split_roles는 분할마다 자리('분할 번호:자리', 없으면 분할 이름으로 짐작: 분할을 고르기 전에 넣은 작업).

    멈춤 · 끝내기 · 실패는 실행 상태와 알림으로 남긴다.
    """
    run = await helper_service.get_run(db, run_id=run_id)
    if run.status != HelperRunStatus.RUNNING:
        return
    decision_model_connection = await connections.get_connection(
        db, role=ConnectionRole.DECISION_MODEL
    )
    loop = TrainingLoop(
        db,
        run=run,
        job_id=job_id,
        device=device,
        mode=mode,
        minutes=minutes,
        chosen=TrainingSettings(
            **{item.name: settings[item.name] for item in fields(TrainingSettings)}
        ),
        manual_keys=list(manual_keys or []),
        base=base or training_service.BASE_MODEL_NAME,
        roles=splits.parse_roles(split_roles) if split_roles else None,
        decision_model_connection=decision_model_connection,
        decision_model_transport=decision_model_transport,
        command=command,
    )
    try:
        await loop.run()
    except LoopStopped:
        await db.rollback()
        await training_service.stop_unfinished(db, dataset_id=loop.dataset_id)
        await db.commit()
        fresh = await helper_service.get_run(db, run_id=run_id)
        is_finish = bool((fresh.permission or {}).get(FINISH_FLAG))
        await helper_service.finish_run(db, run_id=run_id, status=HelperRunStatus.RUNNING)
        await db.commit()
        if is_finish:
            loop.state.stop_reason = "지금 끝내기"
            await loop._finish(status=HelperRunStatus.DONE)
        else:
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


# ---------- 작은 도움 ----------


def threshold_table(top_probs: np.ndarray, correct: np.ndarray) -> list[dict[str, float | int]]:
    """문턱마다 가장 높은 확률이 문턱 이상인 문장 수(auto)와 그중 맞힌 수(correct). 평가셋 예측으로 잰다."""
    rows = []
    for threshold in THRESHOLD_STEPS:
        is_auto = top_probs >= threshold
        rows.append(
            {"th": threshold, "auto": int(is_auto.sum()), "correct": int((is_auto & correct).sum())}
        )
    return rows


# 엇갈린 문장의 한쪽 부호 검정(검색 학습과 같은 함수라 system에 둔다)
sign_test_p = training_service.sign_test_p


async def _label_names(db: AsyncSession, *, dataset_id: int) -> dict[int | None, str]:
    rows = await db.execute(select(Label.id, Label.name).where(Label.dataset_id == dataset_id))
    return {label_id: name for label_id, name in rows}


def _clock(seconds: float) -> str:
    total = int(seconds)
    return f"{total // 60}:{total % 60:02d}"
