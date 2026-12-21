"""분류 모델 평가: 학습한 버전을 고른 장치에 로드해 이 데이터셋의 분할마다 문장의 라벨을 예측하고 잰다.

대상은 이 데이터셋의 분할뿐이다(분류 머리가 이 데이터셋의 라벨에 고정되어 다른 데이터셋으로는 재지 않는다).
문장 · 라벨은 잴 때의 값으로 읽고(학습 뒤 고친 라벨도 그대로), 새로 만든 문장으로는 재지 않는다(학습의 평가와 같음).
모델이 모르는 라벨(학습 뒤 더한 라벨)의 문장은 빼고 그 수를 보인다. 지표는 Accuracy · 매크로 Precision · Recall · F1
(리더보드와 같은 계산). 작업 하나가 학습 프로세스를 예측 모드로 띄워 버전을 한 번 로드하고 분할마다 예측한 뒤 끝난다(언로드).
"""

import math
import shutil
from typing import Any

import numpy as np
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from tada.modules.classification import service as classification_service
from tada.modules.classification import training
from tada.modules.classification.metrics import label_metrics
from tada.modules.classification.models import Label, ModelEvalResult
from tada.system import embedded_models, jobs, model_catalog, serving
from tada.system import model_evals as evals_service
from tada.system import training as training_service
from tada.system.config import get_settings
from tada.system.exceptions import ExternalServiceError, InvalidInputError, NotFoundError
from tada.system.models import Dataset, ModelEvalStatus, Split, TrainedModel, TrainingRole
from tada.system.schemas import (
    DeviceFitRead,
    ModelEvalBoardRead,
    ModelEvalColumnRead,
    ModelEvalCreate,
    ModelEvalItemRead,
    ModelEvalMetricRead,
    ModelEvalPlanCreate,
    ModelEvalPlanRead,
    ModelEvalRowRead,
    ModelEvalScoreRead,
    ModelEvalValueRead,
)

# 평가 표의 지표 (첫째가 기본, 리더보드와 같은 차례)
METRICS = [
    ModelEvalMetricRead(key="accuracy", name="Accuracy"),
    ModelEvalMetricRead(key="precision", name="Precision"),
    ModelEvalMetricRead(key="recall", name="Recall"),
    ModelEvalMetricRead(key="f1", name="F1"),
]

# 학습 때 리더보드 지표의 열쇠 차례 (버전 metrics.board의 이름 차례와 같다)
BOARD_KEYS = ("accuracy", "precision", "recall", "f1")

# 곁 패널에 보이는 문장 수 (틀린 것 먼저)
DETAIL_ITEMS = 200

# 로드할 곳 어림: 필요 메모리 = 가중치 × 배수 + 여유, 시간 = 문장 하나마다 초 × 문장 수 + 로드
MEMORY_FACTOR = 1.5
MEMORY_HEADROOM_BYTES = 512 << 20
SECONDS_PER_TEXT = {"cuda": 0.004, "mps": 0.012, "cpu": 0.08}
LOAD_SECONDS = 8

NO_SENTENCES_MESSAGE = "잴 문장이 없습니다(라벨 있는 문장 없음)."
TARGET_GONE_MESSAGE = "대상이 없어졌습니다(분할을 지움)."
NO_FILES_MESSAGE = "버전의 파일이 없습니다(정리 · 파일 지우기로 지움)."
NO_LABELS_REASON = "라벨 이름 없음"


# ---------- 표 ----------


def settings_sub(settings: dict[str, Any]) -> str:
    """버전 줄의 둘째 줄: 학습률 · 에폭 · 배치."""
    parts: list[str] = []
    if isinstance(settings.get("lr"), int | float):
        parts.append(training.rate_text(float(settings["lr"])))
    if isinstance(settings.get("epochs"), int):
        parts.append(f"{settings['epochs']}에폭")
    if isinstance(settings.get("batch"), int):
        parts.append(f"배치 {settings['batch']}")
    return " · ".join(parts)


async def _rows(
    db: AsyncSession, *, dataset_id: int
) -> tuple[list[ModelEvalRowRead], dict[int, TrainedModel]]:
    """줄: 다 학습한 버전(새 버전 먼저). 분류는 베이스 줄이 없다(분류 머리를 학습해야 예측한다)."""
    rows, numbers = await evals_service.version_rows(
        db,
        settings=get_settings(),
        dataset_id=dataset_id,
        board_keys=BOARD_KEYS,
        sub_of=settings_sub,
    )
    fixed: list[ModelEvalRowRead] = []
    for row in rows:
        model = numbers.get(row.number or 0)
        has_labels = bool(model and (model.settings or {}).get("label_names"))
        fixed.append(
            row
            if has_labels or not row.ready
            else row.model_copy(update={"ready": False, "blocked": NO_LABELS_REASON})
        )
    return fixed, numbers


async def _columns(db: AsyncSession, *, dataset: Dataset) -> list[ModelEvalColumnRead]:
    """열: 이 데이터셋의 분할들 (라벨 있는 학습에 쓰는 문장 수)."""
    counts = await training.split_counts(db, dataset_id=dataset.id)
    return [
        ModelEvalColumnRead(
            key=evals_service.split_target(split.id),
            name=split.name,
            group="in",
            dataset_id=dataset.id,
            dataset_name=dataset.name,
            split_id=split.id,
            items=counts.get(split.id, 0),
            documents=None,
            removable=False,
            missing=False,
        )
        for split in await db.scalars(
            select(Split).where(Split.dataset_id == dataset.id).order_by(Split.position, Split.id)
        )
    ]


async def _board(
    db: AsyncSession, *, dataset_id: int
) -> tuple[evals_service.Board, dict[int, TrainedModel]]:
    dataset = await classification_service.get_dataset(db, dataset_id=dataset_id)
    rows, numbers = await _rows(db, dataset_id=dataset_id)
    return evals_service.Board(rows=rows, columns=await _columns(db, dataset=dataset)), numbers


async def board(db: AsyncSession, *, dataset_id: int) -> ModelEvalBoardRead:
    """평가 탭: 줄(버전) × 열(분할) 표 · 칸마다 가장 최근 점수 · 진행. 데이터셋이 없으면 NotFoundError."""
    made, numbers = await _board(db, dataset_id=dataset_id)
    cells, runs = await evals_service.board_cells(
        db,
        dataset_id=dataset_id,
        board=made,
        numbers={model.id: number for number, model in numbers.items()},
    )
    return ModelEvalBoardRead(
        metrics=METRICS,
        rows=made.rows,
        columns=made.columns,
        cells=cells,
        runs=runs,
        can_add_out=False,
    )


# ---------- 어림 · 시작 ----------


async def plan(
    db: AsyncSession, *, dataset_id: int, data: ModelEvalPlanCreate
) -> ModelEvalPlanRead:
    """고른 칸의 어림: 평가 수 · 분할 · 문장 수 · 장치마다 맞음(가장 큰 모델) · 시간(모든 평가의 합)."""
    made, numbers = await _board(db, dataset_id=dataset_id)
    settings = get_settings()
    by_row: dict[str, set[str]] = {}
    for cell in data.cells:
        if cell.row in made.row_of and cell.column in made.column_of:
            by_row.setdefault(cell.row, set()).add(cell.column)
    need = 0
    texts = 0
    for row_key, targets in by_row.items():
        model = numbers.get(made.row_of[row_key].number or 0)
        folder = serving.model_path(settings, model) if model else None
        need = max(need, embedded_models.folder_bytes(folder) if folder else 0)
        texts += sum(made.column_of[key].items for key in targets)
    seconds = {
        kind: int(texts * per_text + LOAD_SECONDS * len(by_row))
        for kind, per_text in SECONDS_PER_TEXT.items()
    }
    fits = evals_service.device_plan(
        need_bytes=int(need * MEMORY_FACTOR) + MEMORY_HEADROOM_BYTES, seconds_by_kind=seconds
    )
    missing = training_service.missing_packages()
    targets = {key for keys in by_row.values() for key in keys}
    return ModelEvalPlanRead(
        evals=len(by_row),
        targets=len(targets),
        items=sum(made.column_of[key].items for key in targets),
        devices=[DeviceFitRead(**row.__dict__) for row in fits],
        blocked=training_service.packages_missing_message(missing) if missing else None,
    )


async def start(db: AsyncSession, *, dataset_id: int, data: ModelEvalCreate) -> list[int]:
    """고른 칸을 줄마다 평가 한 번으로 넣는다. 만든 평가 번호들. 오류는 system/model_evals.create_evals와 같다."""
    missing = training_service.missing_packages()
    if missing:
        raise InvalidInputError(training_service.packages_missing_message(missing))
    made, numbers = await _board(db, dataset_id=dataset_id)
    created = await evals_service.create_evals(
        db,
        module=classification_service.MODULE_NAME,
        dataset_id=dataset_id,
        cells=data.cells,
        device=data.device,
        board=made,
        numbers=numbers,
        training_active=await model_catalog.training_active(db),
    )
    return [item.id for item in created]


# ---------- 재기 (작업) ----------


class _Prepared:
    """학습 프로세스에 넘길 분할 하나: 문장 줄 · 정답 라벨 이름 · 이름 · 사실."""

    def __init__(
        self,
        *,
        key: str,
        name: str,
        rows: list[training.TrainingRow],
        labels: list[str],
        facts: dict[str, Any],
    ) -> None:
        self.key = key
        self.name = name
        self.rows = rows
        self.labels = labels
        self.facts = facts


async def _prepare(
    db: AsyncSession, *, key: str, dataset_id: int, label_names: list[str], names: dict[int, str]
) -> _Prepared | str:
    """분할 하나의 문장 · 라벨을 잴 때의 값으로 읽는다. 잴 수 없으면 까닭(건너뜀)."""
    target = evals_service.parse_target(key, dataset_id=dataset_id)
    split = await db.get(Split, target.split_id) if target else None
    if target is None or target.outside or split is None or split.dataset_id != dataset_id:
        return TARGET_GONE_MESSAGE
    rows = [
        row
        for row in await training.training_rows(
            db, dataset_id=dataset_id, folds=1, roles={target.split_id: TrainingRole.EVAL}
        )
        if row.split < 0
    ]
    known = set(label_names)
    kept = [row for row in rows if names.get(row.label_id) in known]
    if not kept:
        return NO_SENTENCES_MESSAGE
    return _Prepared(
        key=key,
        name=split.name,
        rows=kept,
        labels=[names[row.label_id] for row in kept],
        facts={"sentences": len(kept), "unknown": len(rows) - len(kept), "split": split.name},
    )


async def run_eval(
    db: AsyncSession, *, eval_id: int, job_id: int, command: list[str] | None = None
) -> None:
    """평가 한 번을 끝까지 돈다(로드 → 분할마다 예측 → 언로드). 실패 · 멈춤은 평가 상태로 남긴다.

    command는 테스트가 학습 프로세스 대신 가짜를 줄 때만.
    """
    item = await evals_service.begin(db, eval_id=eval_id)
    if item is None:
        return
    settings = get_settings()
    work_dir = evals_service.work_dir(settings, eval_id=eval_id)
    try:
        model = await db.get(TrainedModel, item.model_id) if item.model_id else None
        folder = serving.model_path(settings, model) if model else None
        if model is None or folder is None:
            raise ExternalServiceError(NO_FILES_MESSAGE)
        label_names = list((model.settings or {}).get("label_names") or [])
        names = {
            label_id: name
            for label_id, name in await db.execute(
                select(Label.id, Label.name).where(Label.dataset_id == item.dataset_id)
            )
        }
        prepared: list[_Prepared] = []
        for key in item.targets:
            found = await _prepare(
                db, key=key, dataset_id=item.dataset_id, label_names=label_names, names=names
            )
            if isinstance(found, str):
                await evals_service.add_score(
                    db,
                    eval_id=eval_id,
                    target=key,
                    target_name=key,
                    metrics={},
                    facts={},
                    skipped=found,
                )
                await db.commit()
                continue
            prepared.append(found)
        if prepared:
            target_names = {target.key: target.name for target in prepared}
            state = {"name": ""}

            async def on_progress(message: dict[str, Any]) -> None:
                phase = str(message.get("phase") or "")
                if phase == "target":
                    key = str(message.get("key") or "")
                    state["name"] = target_names.get(key, key)
                    await evals_service.set_current(db, eval_id=eval_id, target=key)
                    await jobs.start_phase(
                        db, job_id=job_id, phase=f"{state['name']} · 예측", total=None
                    )
                    await db.commit()
                elif phase == "predict":
                    await jobs.set_progress(
                        db,
                        job_id=job_id,
                        done=int(message.get("done") or 0),
                        total=message.get("total"),
                    )
                    await db.commit()

            async def should_stop() -> bool:
                return await jobs.is_cancel_requested(db, job_id=job_id) or jobs.is_stopping()

            values = model.settings or {}
            result = await training_service.run_trainer(
                {
                    "task": training_service.TASK_CLASSIFICATION,
                    "mode": "predict",
                    "base": str(folder),
                    "device": item.device,
                    "max_len": int(values.get("max_len") or training.MODEL_MAX_TOKENS),
                    "batch": int(values.get("batch") or 0) or None,
                    "targets": [
                        {"key": target.key, "texts": [row.text for row in target.rows]}
                        for target in prepared
                    ],
                },
                work_dir=work_dir,
                on_progress=on_progress,
                should_stop=should_stop,
                command=command,
            )
            results = evals_service.checked_targets(
                result, {target.key: len(target.rows) for target in prepared}
            )
            for target in prepared:
                await _save_target(
                    db,
                    eval_id=eval_id,
                    target=target,
                    probabilities=results[target.key],
                    label_names=label_names,
                    device=item.device,
                )
            await db.commit()
        await evals_service.finish(db, eval_id=eval_id, status=ModelEvalStatus.DONE)
    except training_service.TrainingStopped:
        await db.rollback()
        await jobs.cancel_job(db, job_id=job_id)
        await evals_service.finish(
            db, eval_id=eval_id, status=ModelEvalStatus.STOPPED, error="멈춤"
        )
    except (ExternalServiceError, InvalidInputError, NotFoundError) as error:
        await db.rollback()
        await evals_service.finish(
            db, eval_id=eval_id, status=ModelEvalStatus.FAILED, error=error.message
        )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def metrics_of(
    truth: list[str], predicted: list[str], label_names: list[str]
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """정답 · 예측 라벨 이름으로 Accuracy · 매크로 Precision · Recall · F1(리더보드와 같은 계산)과 라벨마다 값."""
    index = {label: i for i, label in enumerate(label_names)}
    board, per_label = label_metrics(
        np.array([index[name] for name in truth], dtype=int),
        np.array([index[name] for name in predicted], dtype=int),
        label_names,
    )
    return {
        key: float(item["value"]) for key, item in zip(BOARD_KEYS, board, strict=True)
    }, per_label


async def _save_target(
    db: AsyncSession,
    *,
    eval_id: int,
    target: _Prepared,
    probabilities: list[list[float]],
    label_names: list[str],
    device: str,
) -> None:
    """분할 하나의 예측을 점수(지표 · 사실)와 문장마다 결과로 적는다. 커밋은 부른 쪽이 한다."""
    predicted: list[str] = []
    best: list[float] = []
    for row in probabilities:
        if (
            not isinstance(row, list)
            or len(row) != len(label_names)
            or not all(
                isinstance(value, (int, float)) and math.isfinite(value) and 0 <= value <= 1
                for value in row
            )
        ):
            raise ExternalServiceError("분류 결과의 라벨 수 또는 확률이 올바르지 않습니다.")
        index = max(range(len(row)), key=row.__getitem__)
        predicted.append(label_names[index])
        best.append(float(row[index]))
    truth = target.labels
    metrics, per_label = metrics_of(truth, predicted, label_names)
    score = await evals_service.add_score(
        db,
        eval_id=eval_id,
        target=target.key,
        target_name=target.name,
        metrics=metrics,
        facts={
            **target.facts,
            "per_label": [item for item in per_label if item["support"]],
            "correct": sum(
                1 for label, guess in zip(truth, predicted, strict=True) if label == guess
            ),
            "device": device,
        },
    )
    if truth:
        await db.execute(
            pg_insert(ModelEvalResult),
            [
                {
                    "score_id": score.id,
                    "record_id": row.record_id,
                    "text": row.text,
                    "label": label,
                    "predicted": guess,
                    "probability": round(probability, 5),
                    "correct": label == guess,
                }
                for row, label, guess, probability in zip(
                    target.rows, truth, predicted, best, strict=True
                )
            ],
        )


# ---------- 칸 자세히 ----------


async def score_detail(db: AsyncSession, *, score_id: int) -> ModelEvalScoreRead:
    """평가 칸 자세히: 지표 · 사실 · 라벨마다 틀림 · 문장(틀린 것 먼저, 확신 큰 순). 없으면 NotFoundError."""
    score, item = await evals_service.score_of(
        db, score_id=score_id, module=classification_service.MODULE_NAME
    )
    model = await db.get(TrainedModel, item.model_id) if item.model_id else None
    metrics = score.metrics or {}
    facts = score.facts or {}
    results = list(
        await db.scalars(
            select(ModelEvalResult)
            .where(ModelEvalResult.score_id == score.id)
            .order_by(
                ModelEvalResult.correct, ModelEvalResult.probability.desc(), ModelEvalResult.id
            )
        )
    )
    sentences = int(facts.get("sentences") or len(results))
    fact_rows = [
        ModelEvalValueRead(name="잰 것", value=str(facts.get("split") or score.target_name)),
        ModelEvalValueRead(name="문장", value=f"{sentences:,}"),
        ModelEvalValueRead(
            name="맞음", value=f"{int(facts.get('correct') or 0):,} / {sentences:,}"
        ),
    ]
    if facts.get("unknown"):
        fact_rows.append(
            ModelEvalValueRead(name="모르는 라벨", value=f"{int(facts['unknown']):,} 뺌")
        )
    fact_rows.append(
        ModelEvalValueRead(
            name="장치", value=f"{facts.get('device', '')} · {score.created_at:%m-%d %H:%M}"
        )
    )
    return ModelEvalScoreRead(
        score_id=score.id,
        row=evals_service.version_row_key(model.number) if model else "",
        column=score.target,
        title=f"{'#' + str(model.number) if model else '—'} × {score.target_name}",
        status=score.status,  # type: ignore[arg-type]
        error=score.error,
        metrics=[
            ModelEvalValueRead(name=metric.name, value=f"{float(metrics[metric.key]):.3f}")
            for metric in METRICS
            if isinstance(metrics.get(metric.key), int | float)
        ],
        facts=fact_rows,
        buckets=[
            ModelEvalValueRead(
                name=str(entry["name"]), value=f"{entry['wrong']} / {entry['support']}"
            )
            for entry in sorted(
                facts.get("per_label") or [], key=lambda entry: -int(entry.get("wrong") or 0)
            )
        ],
        items=[
            ModelEvalItemRead(
                text=result.text,
                ok=result.correct,
                main=f"{result.predicted} {result.probability:.2f}",
                sub=None if result.correct else f"정답 {result.label}",
            )
            for result in results[:DETAIL_ITEMS]
        ],
        total_items=len(results),
    )
