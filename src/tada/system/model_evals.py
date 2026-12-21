"""모델 평가의 바탕 (분류 · 검색이 같이 쓴다): 학습한 버전(또는 베이스 모델)을 고른 장치에 로드해 대상마다 잰다.

평가 한 번 = 버전 하나 · 로드할 곳 하나 · 대상 여럿 = 작업 하나(작업 종류 'model_eval', 버전의 데이터셋 차례).
작업은 학습 프로세스를 평가 모드로 띄워 모델을 한 번 로드하고 대상마다 재며, 프로세스가 끝나면 언로드된다
(성공 · 실패 · 멈춤 모두). 대상은 데이터셋 안의 분할('split:<번호>')과 다른 데이터셋의 분할('data:<데이터셋>:split:<번호>')이다.

여기는 모듈 테이블을 모른다: 표의 줄(버전 · 베이스) · 칸(가장 최근 점수 · 진행) · 평가 만들기 · 작업 줄의 시작과 끝을 맡고,
대상을 읽고 재는 일과 열(대상 목록)은 모듈이 한다.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import defer

from tada.system import datasets, jobs, serving, splits
from tada.system import devices as devices_service
from tada.system import training as training_service
from tada.system.config import Settings
from tada.system.db import any_id
from tada.system.exceptions import (
    ConflictError,
    ExternalServiceError,
    InvalidInputError,
    NotFoundError,
)
from tada.system.models import (
    Job,
    ModelEval,
    ModelEvalScore,
    ModelEvalScoreStatus,
    ModelEvalStatus,
    TrainedModel,
    TrainingStatus,
)
from tada.system.schemas import (
    ModelEvalCellCreate,
    ModelEvalCellRead,
    ModelEvalColumnRead,
    ModelEvalRowRead,
    ModelEvalRunRead,
)

# 작업 종류 (모듈마다 ("<모듈>", "model_eval"))
MODEL_EVAL_JOB_KIND = "model_eval"

# 줄 열쇠: 버전 'v<번호>' · 베이스 모델 'base:<이름>'
VERSION_ROW_PREFIX = "v"
BASE_ROW_PREFIX = "base:"

# 대상 열쇠: 데이터셋 안의 분할 'split:<번호>' · 다른 데이터셋의 분할 'data:<데이터셋>:split:<번호>'
SPLIT_TARGET_PREFIX = "split:"
OUT_TARGET_PREFIX = "data:"

# 평가마다 학습 프로세스의 설정 · 결과 파일을 두는 폴더 (storage 안, 끝나면 지운다)
WORK_DIR_NAME = "model-evals"

# 기다리거나 도는 평가 · 끝난 평가
ACTIVE_STATUSES = (ModelEvalStatus.QUEUED.value, ModelEvalStatus.RUNNING.value)

UNKNOWN_DEVICE_MESSAGE = "이 PC에 없는 장치입니다 · {device}"
UNKNOWN_ROW_MESSAGE = "표에 없는 줄입니다 · {row}"
UNKNOWN_COLUMN_MESSAGE = "표에 없는 대상입니다 · {column}"
ROW_BLOCKED_MESSAGE = "{row}은(는) 잴 수 없습니다 · {reason}"
NO_ITEMS_MESSAGE = "잴 항목이 없는 대상입니다 · {column}"
ALREADY_MESSAGE = "같은 줄 · 대상의 평가가 기다리거나 도는 중입니다 · {row} × {column}"
TRAINING_ON_GPU_MESSAGE = (
    "학습이 도는 동안에는 GPU에 로드하지 않습니다 · 끝난 뒤 평가하거나 cpu로 평가하세요."
)
EVAL_MISSING_MESSAGE = "모델 평가가 없습니다."
NO_FILES_REASON = "파일 없음"


@dataclass(frozen=True)
class Target:
    """평가 대상 하나를 푼 것: 데이터셋 안이면 dataset_id가 그 데이터셋, 밖이면 다른 데이터셋."""

    key: str
    dataset_id: int
    split_id: int
    outside: bool


@dataclass
class Board:
    """표를 만드는 재료: 줄 · 열과 그 열쇠로 찾기."""

    rows: list[ModelEvalRowRead]
    columns: list[ModelEvalColumnRead]
    row_of: dict[str, ModelEvalRowRead] = field(default_factory=dict)
    column_of: dict[str, ModelEvalColumnRead] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.row_of = {row.key: row for row in self.rows}
        self.column_of = {column.key: column for column in self.columns}


# ---------- 열쇠 ----------


def version_row_key(number: int) -> str:
    """버전 줄 열쇠."""
    return f"{VERSION_ROW_PREFIX}{number}"


def base_row_key(base_model: str) -> str:
    """베이스 모델 줄 열쇠."""
    return f"{BASE_ROW_PREFIX}{base_model}"


def split_target(split_id: int) -> str:
    """데이터셋 안의 분할 대상 열쇠."""
    return f"{SPLIT_TARGET_PREFIX}{split_id}"


def out_target(dataset_id: int, split_id: int) -> str:
    """다른 데이터셋의 분할 대상 열쇠."""
    return f"{OUT_TARGET_PREFIX}{dataset_id}:{SPLIT_TARGET_PREFIX}{split_id}"


def parse_target(key: str, *, dataset_id: int) -> Target | None:
    """대상 열쇠를 푼다(모르는 모양이면 None). dataset_id는 평가 표의 데이터셋."""
    try:
        if key.startswith(SPLIT_TARGET_PREFIX):
            return Target(
                key=key, dataset_id=dataset_id, split_id=int(key.split(":")[1]), outside=False
            )
        if key.startswith(OUT_TARGET_PREFIX):
            _data, other, _split, split_id = key.split(":")
            return Target(key=key, dataset_id=int(other), split_id=int(split_id), outside=True)
    except ValueError:
        return None
    return None


def row_of_eval(item: ModelEval, numbers: dict[int, int]) -> str:
    """평가의 줄 열쇠 (버전 번호는 numbers: 버전 기록 번호 → 버전 번호)."""
    if item.model_id is None:
        return base_row_key(item.base_model)
    return version_row_key(numbers.get(item.model_id, 0))


# ---------- 줄 ----------


def trained_eval_names(values: dict[str, Any]) -> list[str]:
    """버전이 학습 때 평가 자리로 쓴 분할 이름들.

    학습 자리를 고르기 전(마이그레이션 0042 전)에 학습한 버전은 기록이 없다. 그때 평가 쪽은 늘 옛 eval이었고
    0042가 그 쪽을 규칙의 test 분할로 옮겼으므로 그 이름으로 본다.
    """
    recorded = values.get("splits")
    if isinstance(recorded, dict):
        return [str(name) for name in recorded.get("eval") or []]
    return [splits.RULE_TEST_NAME]


async def version_rows(
    db: AsyncSession,
    *,
    settings: Settings,
    dataset_id: int,
    board_keys: Sequence[str],
    sub_of: Callable[[dict[str, Any]], str],
) -> tuple[list[ModelEvalRowRead], dict[int, TrainedModel]]:
    """데이터셋의 다 학습한 버전 줄들(새 버전 먼저)과 버전 번호 → 버전 기록.

    board_keys는 학습 때 리더보드 지표의 열쇠 차례(metrics.board의 이름 차례와 같게 모듈이 준다),
    sub_of는 버전 설정 → 둘째 줄 글(학습률 · 에폭 · 배치, 모듈의 글 모양).
    """
    models = [
        model
        for model in await training_service.list_models(db, dataset_id=dataset_id)
        if model.status == TrainingStatus.DONE.value
    ]
    rows: list[ModelEvalRowRead] = []
    by_number: dict[int, TrainedModel] = {}
    for model in sorted(models, key=lambda item: -item.number):
        by_number[model.number] = model
        folder = serving.model_path(settings, model)
        board = (model.metrics or {}).get("board") or []
        trained = {
            key: float(item["value"])
            for key, item in zip(board_keys, board, strict=False)
            if isinstance(item, dict) and isinstance(item.get("value"), int | float)
        }
        rows.append(
            ModelEvalRowRead(
                key=version_row_key(model.number),
                number=model.number,
                base_model=model.base_model,
                sub=sub_of(model.settings or {}),
                ready=folder is not None,
                blocked=None if folder is not None else NO_FILES_REASON,
                trained_eval=trained_eval_names(model.settings or {}),
                trained_metrics=trained,
            )
        )
    return rows, by_number


# ---------- 칸 · 진행 ----------


async def board_cells(
    db: AsyncSession, *, dataset_id: int, board: Board, numbers: dict[int, int]
) -> tuple[list[ModelEvalCellRead], list[ModelEvalRunRead]]:
    """칸마다 가장 최근 점수와 진행, 기다리거나 도는 평가들. numbers는 버전 기록 번호 → 버전 번호."""
    # 큰 facts(JSON)와 과거 칸을 모두 읽지 않는다. 실패·진행 상태는 이전 점수 위에 덧씌운다.
    keys = (ModelEval.model_id, ModelEval.base_model, ModelEvalScore.target)
    latest = (
        select(ModelEvalScore.id)
        .join(ModelEval, ModelEval.id == ModelEvalScore.eval_id)
        .where(ModelEval.dataset_id == dataset_id)
        .distinct(*keys)
        .order_by(*keys, ModelEval.id.desc(), ModelEvalScore.id.desc())
    )
    scores = list(
        await db.scalars(
            select(ModelEvalScore)
            .where(ModelEvalScore.id.in_(latest))
            .options(defer(ModelEvalScore.facts))
        )
    )
    ids = {score.eval_id for score in scores}
    evals = list(
        await db.scalars(
            select(ModelEval)
            .where(
                ModelEval.dataset_id == dataset_id,
                (ModelEval.status != ModelEvalStatus.DONE.value) | (ModelEval.id == any_id(ids)),
            )
            .order_by(ModelEval.id)
        )
    )
    scored: dict[int, dict[str, ModelEvalScore]] = {}
    for score in scores:
        scored.setdefault(score.eval_id, {})[score.target] = score
    job_ids = [item.job_id for item in evals if item.job_id and item.status in ACTIVE_STATUSES]
    job_of = (
        {job.id: job for job in await db.scalars(select(Job).where(Job.id == any_id(job_ids)))}
        if job_ids
        else {}
    )
    cells: dict[tuple[str, str], ModelEvalCellRead] = {}
    runs: list[ModelEvalRunRead] = []
    for item in evals:
        row = row_of_eval(item, numbers)
        if row not in board.row_of:
            continue
        job = job_of.get(item.job_id or 0)
        phase = (job.result or {}).get("phase") if job is not None else None
        done = job.progress_done if job is not None else None
        total = job.progress_total if job is not None else None
        if item.status in ACTIVE_STATUSES:
            runs.append(
                ModelEvalRunRead(
                    id=item.id,
                    row=row,
                    device=item.device,
                    status=item.status,  # type: ignore[arg-type]
                    targets=list(item.targets),
                    current=item.current,
                    phase=phase,
                    done=done,
                    total=total,
                    error=item.error,
                    created_at=item.created_at,
                )
            )
        for target in item.targets:
            if target not in board.column_of:
                continue
            score = scored.get(item.id, {}).get(target)
            previous = cells.get((row, target))
            if score is not None:
                cells[(row, target)] = ModelEvalCellRead(
                    row=row,
                    column=target,
                    status=score.status,  # type: ignore[arg-type]
                    metrics={
                        k: float(v)
                        for k, v in (score.metrics or {}).items()
                        if isinstance(v, int | float)
                    },
                    score_id=score.id,
                    eval_id=item.id,
                    error=score.error,
                )
                continue
            # 점수가 없으면: 기다리거나 도는 중이면 그 상태(앞 점수는 그대로 보이게 지표를 이어 받음), 실패 · 멈춤이면 그 까닭
            if item.status == ModelEvalStatus.DONE.value:
                continue
            is_running_here = (
                item.status == ModelEvalStatus.RUNNING.value and item.current == target
            )
            is_waiting = item.status in ACTIVE_STATUSES
            status = "running" if is_running_here else ("queued" if is_waiting else item.status)
            cells[(row, target)] = ModelEvalCellRead(
                row=row,
                column=target,
                status=status,  # type: ignore[arg-type]
                metrics=previous.metrics if previous else {},
                score_id=previous.score_id if previous else None,
                eval_id=item.id,
                error=None if is_waiting else item.error,
                phase=phase if is_running_here else None,
                done=done if is_running_here else None,
                total=total if is_running_here else None,
            )
    return list(cells.values()), runs


# ---------- 만들기 ----------


async def create_evals(
    db: AsyncSession,
    *,
    module: str,
    dataset_id: int,
    cells: Sequence[ModelEvalCellCreate],
    device: str,
    board: Board,
    numbers: dict[int, TrainedModel],
    training_active: bool,
) -> list[ModelEval]:
    """고른 칸들을 줄마다 평가 한 번으로 묶어 만들고 작업을 넣는다(대상은 표의 열 차례). 커밋한다.

    없는 장치 · 줄 · 열이거나, 못 재는 줄 · 항목 없는 대상이면 InvalidInputError,
    같은 줄 · 대상이 기다리거나 도는 중이거나 학습이 도는데 GPU면 ConflictError.
    numbers는 버전 번호 → 버전 기록(줄 열쇠 'v<번호>'를 푼다).
    """
    found = next((item for item in devices_service.list_devices() if item.key == device), None)
    if found is None:
        raise InvalidInputError(UNKNOWN_DEVICE_MESSAGE.format(device=device))
    if training_active and found.is_gpu:
        raise ConflictError(TRAINING_ON_GPU_MESSAGE)
    wanted: dict[str, set[str]] = {}
    for cell in cells:
        row = board.row_of.get(cell.row)
        if row is None:
            raise InvalidInputError(UNKNOWN_ROW_MESSAGE.format(row=cell.row))
        if not row.ready:
            raise InvalidInputError(ROW_BLOCKED_MESSAGE.format(row=cell.row, reason=row.blocked))
        column = board.column_of.get(cell.column)
        if column is None or column.missing:
            raise InvalidInputError(UNKNOWN_COLUMN_MESSAGE.format(column=cell.column))
        if not column.items:
            raise InvalidInputError(NO_ITEMS_MESSAGE.format(column=column.name))
        wanted.setdefault(cell.row, set()).add(cell.column)
    # 같은 데이터셋의 요청끼리만 직렬화한다. 잠금을 얻은 뒤 활성 칸을 다시 조회한다.
    await datasets.get_dataset(db, dataset_id=dataset_id, for_update=True)
    # 표를 읽은 뒤 정리가 먼저 끝났다면 파일이 없는 버전은 등록하지 않는다.
    requested = {
        numbers[row.number].id for row in board.rows if row.key in wanted and row.number is not None
    }
    if requested:
        available = set(
            await db.scalars(
                select(TrainedModel.id).where(
                    TrainedModel.dataset_id == dataset_id,
                    TrainedModel.id == any_id(requested),
                    TrainedModel.folder.is_not(None),
                )
            )
        )
        if not requested <= available:
            raise ConflictError("평가할 버전의 파일이 삭제되었습니다. 표를 새로 고쳐 주세요.")
    active = list(
        await db.scalars(
            select(ModelEval).where(
                ModelEval.dataset_id == dataset_id, ModelEval.status.in_(ACTIVE_STATUSES)
            )
        )
    )
    numbers_of = {model.id: number for number, model in numbers.items()}
    for item in active:
        row = row_of_eval(item, numbers_of)
        overlap = wanted.get(row, set()) & set(item.targets)
        if overlap:
            first = min(overlap)
            column = board.column_of.get(first)
            raise ConflictError(
                ALREADY_MESSAGE.format(row=row, column=column.name if column else first)
            )
    order = [column.key for column in board.columns]
    made: list[ModelEval] = []
    for row_key in [row.key for row in board.rows if row.key in wanted]:
        row = board.row_of[row_key]
        model = numbers.get(row.number) if row.number is not None else None
        item = ModelEval(
            dataset_id=dataset_id,
            module=module,
            model_id=model.id if model is not None else None,
            base_model=row.base_model,
            device=device,
            targets=[key for key in order if key in wanted[row_key]],
            status=ModelEvalStatus.QUEUED.value,
        )
        db.add(item)
        await db.flush()
        job = await jobs.enqueue_job(
            db,
            module=module,
            kind=MODEL_EVAL_JOB_KIND,
            params={"eval_id": item.id},
            dataset_id=dataset_id,
        )
        item.job_id = job.id
        made.append(item)
    await db.commit()
    return made


async def get_eval(db: AsyncSession, *, eval_id: int) -> ModelEval:
    """모델 평가 하나. 없으면 NotFoundError."""
    item = await db.get(ModelEval, eval_id, populate_existing=True)
    if item is None:
        raise NotFoundError(EVAL_MISSING_MESSAGE)
    return item


async def stop_eval(db: AsyncSession, *, module: str, eval_id: int) -> ModelEval:
    """평가를 멈춘다: 기다리는 중이면 바로 멈춤, 도는 중이면 작업에 멈추라고 적는다(학습 프로세스를 끝내 언로드). 커밋한다.

    없거나 다른 모듈의 평가면 NotFoundError.
    """
    item = await get_eval(db, eval_id=eval_id)
    if item.module != module:
        raise NotFoundError(EVAL_MISSING_MESSAGE)
    if item.status not in ACTIVE_STATUSES:
        return item
    stopped_now = item.job_id is None or await jobs.request_cancel(db, job_id=item.job_id)
    if stopped_now or item.status == ModelEvalStatus.QUEUED.value:
        item.status = ModelEvalStatus.STOPPED.value
        item.finished_at = datetime.now(UTC)
        item.current = None
    await db.commit()
    return item


# ---------- 작업 줄 (모듈의 처리 함수가 부른다) ----------


async def begin(db: AsyncSession, *, eval_id: int) -> ModelEval | None:
    """평가를 시작한다(도는 중으로 · 앞서 끊긴 시도의 점수는 지움). 이미 멈췄거나 끝났으면 None. 커밋한다."""
    item = await db.get(ModelEval, eval_id, populate_existing=True)
    if item is None or item.status not in ACTIVE_STATUSES:
        return None
    await db.execute(delete(ModelEvalScore).where(ModelEvalScore.eval_id == eval_id))
    item.status = ModelEvalStatus.RUNNING.value
    item.started_at = datetime.now(UTC)
    item.error = None
    await db.commit()
    return item


async def set_current(db: AsyncSession, *, eval_id: int, target: str | None) -> None:
    """지금 재는 대상을 적는다. 커밋한다."""
    await db.execute(update(ModelEval).where(ModelEval.id == eval_id).values(current=target))
    await db.commit()


def checked_targets(result: dict[str, Any], expected: dict[str, int]) -> dict[str, list]:
    """요청과 결과를 일대일로 맞춘다. 부분 응답을 점수 0으로 저장하지 않는다."""
    found = result.get("targets") if isinstance(result, dict) else None
    if not isinstance(found, dict) or found.keys() != expected.keys():
        raise ExternalServiceError("모델 평가 결과의 대상 목록이 요청과 다릅니다.")
    for key, count in expected.items():
        if not isinstance(found[key], list) or len(found[key]) != count:
            raise ExternalServiceError(f"모델 평가 결과의 항목 수가 요청과 다릅니다 · {key}")
    return found


async def add_score(
    db: AsyncSession,
    *,
    eval_id: int,
    target: str,
    target_name: str,
    metrics: dict[str, Any],
    facts: dict[str, Any],
    skipped: str | None = None,
) -> ModelEvalScore:
    """대상 하나의 점수를 적는다(skipped를 주면 건너뜀과 그 까닭). 항목 결과는 모듈이 이 줄에 붙인다. 커밋은 부른 쪽이 한다."""
    score = ModelEvalScore(
        eval_id=eval_id,
        target=target,
        target_name=target_name,
        status=(ModelEvalScoreStatus.SKIPPED if skipped else ModelEvalScoreStatus.DONE).value,
        error=skipped,
        metrics=metrics,
        facts=facts,
    )
    db.add(score)
    await db.flush()
    return score


async def finish(
    db: AsyncSession, *, eval_id: int, status: ModelEvalStatus, error: str | None = None
) -> None:
    """평가를 끝낸다(끝남 · 실패 · 멈춤). 커밋한다."""
    await db.execute(
        update(ModelEval)
        .where(ModelEval.id == eval_id)
        .values(status=status.value, error=error, current=None, finished_at=datetime.now(UTC))
    )
    await db.commit()


async def fail_eval(db: AsyncSession, *, eval_id: int, message: str) -> None:
    """너무 여러 번 끊긴 평가를 실패로 둔다(작업 실행기의 뒷정리). 커밋한다."""
    await finish(db, eval_id=eval_id, status=ModelEvalStatus.FAILED, error=message)


UNEXPECTED_MESSAGE = "모델 평가가 뜻밖의 오류로 멈췄습니다. 작업 기록의 로그를 보세요."


async def settle_job(db: AsyncSession, *, job_id: int, eval_id: int) -> None:
    """평가 상태에 맞춰 작업을 끝낸다(실패 · 멈춤 · 끝남). 커밋한다."""
    item = await db.get(ModelEval, eval_id, populate_existing=True)
    status = item.status if item is not None else ModelEvalStatus.FAILED.value
    if status == ModelEvalStatus.FAILED.value:
        await jobs.fail_job(
            db, job_id=job_id, message=(item.error if item else None) or UNEXPECTED_MESSAGE
        )
    elif status == ModelEvalStatus.STOPPED.value:
        await jobs.cancel_job(db, job_id=job_id)
    else:
        await jobs.finish_job(db, job_id=job_id, result={"status": status})
    await db.commit()


async def score_of(
    db: AsyncSession, *, score_id: int, module: str
) -> tuple[ModelEvalScore, ModelEval]:
    """점수와 그 평가. 없거나 다른 모듈이면 NotFoundError."""
    score = await db.get(ModelEvalScore, score_id)
    if score is None:
        raise NotFoundError(EVAL_MISSING_MESSAGE)
    item = await db.get(ModelEval, score.eval_id)
    if item is None or item.module != module:
        raise NotFoundError(EVAL_MISSING_MESSAGE)
    return score, item


async def latest_score(
    db: AsyncSession,
    *,
    dataset_id: int,
    target: str,
    model_id: int | None,
    base_model: str | None = None,
    data_key: str | None = None,
) -> ModelEvalScore | None:
    """줄 하나(버전 기록 번호, 베이스면 None + 베이스 모델 이름)가 대상 하나를 가장 최근에 잰 점수(잰 것만)."""
    conditions = [
        ModelEval.dataset_id == dataset_id,
        ModelEvalScore.target == target,
        ModelEvalScore.status == ModelEvalScoreStatus.DONE.value,
    ]
    if data_key is not None:
        conditions.append(ModelEvalScore.facts["data_key"].astext == data_key)
    if model_id is None:
        conditions += [ModelEval.model_id.is_(None), ModelEval.base_model == base_model]
    else:
        conditions.append(ModelEval.model_id == model_id)
    return await db.scalar(
        select(ModelEvalScore)
        .join(ModelEval, ModelEval.id == ModelEvalScore.eval_id)
        .where(*conditions)
        .order_by(ModelEvalScore.id.desc())
        .limit(1)
    )


def work_dir(settings: Settings, *, eval_id: int) -> Any:
    """평가 한 번의 작업 폴더 (학습 프로세스의 설정 · 결과 파일, 끝나면 부른 쪽이 지운다)."""
    return settings.storage_path / WORK_DIR_NAME / str(eval_id)


# ---------- 장치 ----------


def device_plan(
    *, need_bytes: int, seconds_by_kind: dict[str, int]
) -> list[training_service.DeviceFit]:
    """이 PC의 장치마다 로드가 들어가는지와 어림 시간 (권하는 장치 표시)."""
    return training_service.device_fits(need_bytes=need_bytes, seconds_by_kind=seconds_by_kind)
