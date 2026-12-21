"""검색 모델 평가: 학습한 임베딩 버전(또는 베이스 모델)을 고른 장치에 로드해 대상마다 질의 순위를 잰다.

대상은 이 데이터셋의 분할(질의 × 지금 코퍼스)과, 표에 더한 다른 검색 데이터셋의 분할(그 질의 × 그 데이터셋 코퍼스)이다.
질의 · 정답 · 코퍼스는 잴 때의 값으로 읽고, 점수는 학습 때 평가와 같은 계산(정답 묶음 하나 = 정답 하나, score_query)이다.
원본 질의가 있으면 AI가 만든 질의로는 재지 않는다(학습의 평가와 같음). 다른 데이터셋의 질의 가운데 이 데이터셋에 글이 같은 질의가
있으면 빼고 그 수를 보인다(학습에 썼을 수 있는 질의로 재면 점수가 부푼다).
작업 하나가 학습 프로세스를 평가 모드로 띄워 모델을 한 번 로드하고 대상마다 문서 벡터 → 질의 순위를 낸 뒤 끝난다(언로드).
"""

import logging
import math
import shutil
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from dent.modules.retrieval import service as retrieval_service
from dent.modules.retrieval import training
from dent.modules.retrieval.models import Document, ModelEvalResult, Query
from dent.modules.retrieval.training_inputs import split_counts
from dent.system import base_models, datasets, embedded_models, jobs, model_catalog, serving
from dent.system import model_evals as evals_service
from dent.system import training as training_service
from dent.system.config import get_settings
from dent.system.db import any_id
from dent.system.exceptions import ExternalServiceError, InvalidInputError, NotFoundError
from dent.system.models import Dataset, ModelEvalStatus, Split, TrainedModel, TrainingRole
from dent.system.schemas import (
    DeviceFitRead,
    ModelEvalBoardRead,
    ModelEvalColumnRead,
    ModelEvalCreate,
    ModelEvalDatasetOptionRead,
    ModelEvalItemRead,
    ModelEvalMetricRead,
    ModelEvalPlanCreate,
    ModelEvalPlanRead,
    ModelEvalRowRead,
    ModelEvalScoreRead,
    ModelEvalSplitOptionRead,
    ModelEvalValueRead,
)
from dent.system.text import make_text_hash

logger = logging.getLogger("dent.retrieval.model_evals")

# 평가 표의 지표 (첫째가 기본)
METRICS = [
    ModelEvalMetricRead(key="ndcg_at_10", name="nDCG@10"),
    ModelEvalMetricRead(key="recall_at_10", name="Recall@10"),
    ModelEvalMetricRead(key="mrr_at_10", name="MRR@10"),
    ModelEvalMetricRead(key="top1", name="1위"),
]

# 학습 때 리더보드 지표의 열쇠 차례 (버전 metrics.board의 이름 차례와 같다)
BOARD_KEYS = ("ndcg_at_10", "recall_at_10", "mrr_at_10")

# 정답 순위 칸의 이름 (training.RANK_BUCKETS의 열쇠 차례)
BUCKET_NAMES = {"1": "1위", "2-3": "2~3", "4-10": "4~10", "11-100": "11~100", "100+": "100 밖"}

# 곁 패널에 보이는 질의 수 (틀린 것 먼저)
DETAIL_ITEMS = 200

# 이 순위보다 뒤면 '밖' (정답 순위 칸의 마지막 경계)
RANK_OUT = 100

# 로드할 곳 어림: 필요 메모리 = 가중치 × 배수 + 여유(문서 벡터 · 활성값), 시간 = 글 하나마다 초 × (문서 + 질의) + 로드
MEMORY_FACTOR = 1.6
MEMORY_HEADROOM_BYTES = 1 << 30
SECONDS_PER_TEXT = {"cuda": 0.01, "mps": 0.035, "cpu": 0.2}
LOAD_SECONDS = 10

NO_QUERIES_MESSAGE = "잴 질의가 없습니다(정답이 있는 질의 없음)."
TARGET_GONE_MESSAGE = "대상이 없어졌습니다(데이터셋 · 분할을 지움)."
NO_FILES_MESSAGE = "버전의 파일이 없습니다(정리 · 파일 지우기로 지움)."
BASE_MISSING_MESSAGE = "베이스 모델을 받지 않았습니다."
OWN_DATASET_MESSAGE = "이 데이터셋의 분할은 늘 표에 있습니다."
NOT_RETRIEVAL_MESSAGE = "검색 데이터셋의 분할만 더할 수 있습니다."
BASE_NOT_READY_REASON = "베이스 모델을 받지 않음"
GONE_NAME = "지운 대상"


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
    """줄: 다 학습한 버전(새 버전 먼저) + 베이스 모델(버전들의 베이스 · 기본 bge-m3, 받은 것)."""
    settings = get_settings()
    rows, numbers = await evals_service.version_rows(
        db, settings=settings, dataset_id=dataset_id, board_keys=BOARD_KEYS, sub_of=settings_sub
    )
    names = list(
        dict.fromkeys([*(model.base_model for model in numbers.values()), base_models.BGE_M3.name])
    )
    for name in names:
        try:
            base = base_models.get_base_model(settings, name, default=base_models.BGE_M3)
        except NotFoundError:
            continue
        is_used = any(model.base_model == name for model in numbers.values())
        if not base.ready and not is_used:
            continue
        rows.append(
            ModelEvalRowRead(
                key=evals_service.base_row_key(name),
                number=None,
                base_model=name,
                sub="학습 안 함",
                ready=base.ready,
                blocked=None if base.ready else BASE_NOT_READY_REASON,
                trained_eval=[],
                trained_metrics={},
            )
        )
    return rows, numbers


async def _document_counts(db: AsyncSession, dataset_ids: set[int]) -> dict[int, int]:
    return dict(
        (
            await db.execute(
                select(Document.dataset_id, func.count())
                .where(
                    Document.dataset_id == any_id(dataset_ids), retrieval_service.DOCUMENT_ACTIVE
                )
                .group_by(Document.dataset_id)
            )
        )
        .tuples()
        .all()
    )


async def _columns(db: AsyncSession, *, dataset: Dataset) -> list[ModelEvalColumnRead]:
    """열: 이 데이터셋의 분할들(데이터셋 안) + 표에 더한 다른 데이터셋의 분할들(데이터셋 밖)."""
    columns: list[ModelEvalColumnRead] = []
    targets = {
        key: evals_service.parse_target(key, dataset_id=dataset.id)
        for key in dataset.model_eval_columns or []
    }
    other_ids = {t.dataset_id for t in targets.values() if t and t.outside}
    others = (
        {
            item.id: item
            for item in await db.scalars(
                select(Dataset).where(
                    Dataset.id == any_id(other_ids), Dataset.module == retrieval_service.MODULE_NAME
                )
            )
        }
        if other_ids
        else {}
    )
    split_ids = {t.split_id for t in targets.values() if t and t.outside}
    outside = (
        {
            item.id: item
            for item in await db.scalars(select(Split).where(Split.id == any_id(split_ids)))
        }
        if split_ids
        else {}
    )
    ids = {dataset.id, *others}
    counts = await split_counts(db, dataset_ids=ids)
    documents = await _document_counts(db, ids)
    for split in await db.scalars(
        select(Split).where(Split.dataset_id == dataset.id).order_by(Split.position, Split.id)
    ):
        columns.append(
            ModelEvalColumnRead(
                key=evals_service.split_target(split.id),
                name=split.name,
                group="in",
                dataset_id=dataset.id,
                dataset_name=dataset.name,
                split_id=split.id,
                items=counts[dataset.id].get(split.id, 0),
                documents=documents.get(dataset.id, 0),
                removable=False,
                missing=False,
            )
        )
    for key, target in targets.items():
        other = others.get(target.dataset_id) if target else None
        split = outside.get(target.split_id) if target else None
        columns.append(_out_column(key, other, split, counts, documents))
    return columns


def _out_column(
    key: str,
    other: Dataset | None,
    split: Split | None,
    counts: dict[int, dict[int | None, int]],
    documents: dict[int, int],
) -> ModelEvalColumnRead:
    """데이터셋 밖 열 하나(대상이 없어졌으면 missing)."""
    if other is None or split is None or split.dataset_id != other.id:
        return ModelEvalColumnRead(
            key=key,
            name=GONE_NAME,
            group="out",
            dataset_id=None,
            dataset_name=None,
            split_id=None,
            items=0,
            documents=None,
            removable=True,
            missing=True,
        )
    return ModelEvalColumnRead(
        key=key,
        name=f"{other.name} · {split.name}",
        group="out",
        dataset_id=other.id,
        dataset_name=other.name,
        split_id=split.id,
        items=counts[other.id].get(split.id, 0),
        documents=documents.get(other.id, 0),
        removable=True,
        missing=False,
    )


async def _board(
    db: AsyncSession, *, dataset_id: int
) -> tuple[evals_service.Board, dict[int, TrainedModel]]:
    dataset = await retrieval_service.get_dataset(db, dataset_id=dataset_id)
    rows, numbers = await _rows(db, dataset_id=dataset_id)
    return evals_service.Board(rows=rows, columns=await _columns(db, dataset=dataset)), numbers


async def board(db: AsyncSession, *, dataset_id: int) -> ModelEvalBoardRead:
    """평가 탭: 줄(버전 + 베이스) × 열(대상) 표 · 칸마다 가장 최근 점수 · 진행. 데이터셋이 없으면 NotFoundError."""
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
        can_add_out=True,
    )


# ---------- 어림 · 시작 · 멈추기 ----------


async def plan(
    db: AsyncSession, *, dataset_id: int, data: ModelEvalPlanCreate
) -> ModelEvalPlanRead:
    """고른 칸의 어림: 평가 수 · 대상 · 질의 수 · 장치마다 맞음(가장 큰 모델) · 시간(모든 평가의 합)."""
    made, numbers = await _board(db, dataset_id=dataset_id)
    settings = get_settings()
    by_row: dict[str, set[str]] = {}
    for cell in data.cells:
        if cell.row in made.row_of and cell.column in made.column_of:
            by_row.setdefault(cell.row, set()).add(cell.column)
    need = 0
    texts = 0
    for row_key, targets in by_row.items():
        row = made.row_of[row_key]
        need = max(need, _weight_bytes(settings, row, numbers))
        texts += sum(
            made.column_of[key].items + (made.column_of[key].documents or 0) for key in targets
        )
    seconds = {
        kind: int(texts * per_text + LOAD_SECONDS * len(by_row))
        for kind, per_text in SECONDS_PER_TEXT.items()
    }
    fits = evals_service.device_plan(
        need_bytes=int(need * MEMORY_FACTOR) + MEMORY_HEADROOM_BYTES, seconds_by_kind=seconds
    )
    missing = training_service.missing_packages()
    blocked = training_service.packages_missing_message(missing) if missing else None
    targets = {key for keys in by_row.values() for key in keys}
    return ModelEvalPlanRead(
        evals=len(by_row),
        targets=len(targets),
        items=sum(made.column_of[key].items for key in targets),
        devices=[DeviceFitRead(**row.__dict__) for row in fits],
        blocked=blocked,
    )


def _weight_bytes(settings: Any, row: ModelEvalRowRead, numbers: dict[int, TrainedModel]) -> int:
    """줄의 모델 파일 크기(바이트): 버전은 체크포인트 폴더, 베이스는 받은 가중치."""
    if row.number is not None:
        model = numbers.get(row.number)
        folder = serving.model_path(settings, model) if model else None
        return embedded_models.folder_bytes(folder) if folder else 0
    base = base_models.get_base_model(settings, row.base_model, default=base_models.BGE_M3)
    return base.weight_bytes


async def start(db: AsyncSession, *, dataset_id: int, data: ModelEvalCreate) -> list[int]:
    """고른 칸을 줄마다 평가 한 번으로 넣는다. 만든 평가 번호들. 오류는 system/model_evals.create_evals와 같다."""
    missing = training_service.missing_packages()
    if missing:
        raise InvalidInputError(training_service.packages_missing_message(missing))
    made, numbers = await _board(db, dataset_id=dataset_id)
    created = await evals_service.create_evals(
        db,
        module=retrieval_service.MODULE_NAME,
        dataset_id=dataset_id,
        cells=data.cells,
        device=data.device,
        board=made,
        numbers=numbers,
        training_active=await model_catalog.training_active(db),
    )
    return [item.id for item in created]


# ---------- 데이터셋 밖 열 ----------


async def options(db: AsyncSession, *, dataset_id: int) -> list[ModelEvalDatasetOptionRead]:
    """데이터셋 밖 열 후보: 다른 검색 데이터셋마다 분할들(정답 있는 질의 수 · 이미 더했는지). 질의가 없는 데이터셋은 뺀다."""
    dataset = await retrieval_service.get_dataset(db, dataset_id=dataset_id)
    added = set(dataset.model_eval_columns or [])
    found: list[ModelEvalDatasetOptionRead] = []
    others = list(
        await db.scalars(
            select(Dataset)
            .where(Dataset.module == retrieval_service.MODULE_NAME, Dataset.id != dataset_id)
            .order_by(Dataset.name, Dataset.id)
        )
    )
    if not others:
        return []
    ids = {item.id for item in others}
    counts = await split_counts(db, dataset_ids=ids)
    documents = await _document_counts(db, ids)
    by_dataset: dict[int, list[Split]] = {}
    for split in await db.scalars(
        select(Split).where(Split.dataset_id == any_id(ids)).order_by(Split.position, Split.id)
    ):
        by_dataset.setdefault(split.dataset_id, []).append(split)
    for other in others:
        splits = [
            ModelEvalSplitOptionRead(
                target=evals_service.out_target(other.id, split.id),
                name=split.name,
                items=counts[other.id].get(split.id, 0),
                added=evals_service.out_target(other.id, split.id) in added,
            )
            for split in by_dataset.get(other.id, [])
        ]
        if not any(option.items for option in splits):
            continue
        found.append(
            ModelEvalDatasetOptionRead(
                dataset_id=other.id,
                name=other.name,
                documents=documents.get(other.id, 0),
                splits=splits,
            )
        )
    return found


async def add_column(db: AsyncSession, *, dataset_id: int, target: str) -> None:
    """평가 표에 데이터셋 밖 열을 더한다(이미 있으면 그대로). 커밋한다.

    데이터셋이 없거나 대상 분할이 없으면 NotFoundError, 이 데이터셋 · 검색이 아닌 데이터셋이면 InvalidInputError.
    """
    dataset = await datasets.get_dataset(
        db, dataset_id=dataset_id, module=retrieval_service.MODULE_NAME, for_update=True
    )
    parsed = evals_service.parse_target(target, dataset_id=dataset_id)
    if parsed is None or not parsed.outside:
        raise InvalidInputError(NOT_RETRIEVAL_MESSAGE)
    if parsed.dataset_id == dataset_id:
        raise InvalidInputError(OWN_DATASET_MESSAGE)
    other = await db.get(Dataset, parsed.dataset_id)
    if other is None:
        raise NotFoundError(TARGET_GONE_MESSAGE)
    if other.module != retrieval_service.MODULE_NAME:
        raise InvalidInputError(NOT_RETRIEVAL_MESSAGE)
    split = await db.get(Split, parsed.split_id)
    if split is None or split.dataset_id != other.id:
        raise NotFoundError(TARGET_GONE_MESSAGE)
    current = list(dataset.model_eval_columns or [])
    if target not in current:
        dataset.model_eval_columns = [*current, target]
        await db.commit()


async def remove_column(db: AsyncSession, *, dataset_id: int, target: str) -> None:
    """평가 표에서 데이터셋 밖 열을 뺀다(잰 점수는 남는다). 커밋한다. 데이터셋이 없으면 NotFoundError."""
    dataset = await datasets.get_dataset(
        db, dataset_id=dataset_id, module=retrieval_service.MODULE_NAME, for_update=True
    )
    current = list(dataset.model_eval_columns or [])
    if target in current:
        dataset.model_eval_columns = [key for key in current if key != target]
        await db.commit()


# ---------- 재기 (작업) ----------


class _Prepared:
    """학습 프로세스에 넘길 대상 하나: 질의 줄 · 문서 차례 · 이름 · 사실."""

    def __init__(
        self,
        *,
        key: str,
        name: str,
        rows: list[training.QueryRow],
        documents: list[tuple[int, str]],
        index_of: dict[int, int],
        facts: dict[str, Any],
    ) -> None:
        self.key = key
        self.name = name
        self.rows = rows
        self.documents = documents
        self.facts = facts
        self.index_of = index_of


async def _prepare(
    db: AsyncSession, *, key: str, dataset_id: int, own_hashes: set[str]
) -> _Prepared | str:
    """대상 하나의 질의 · 코퍼스를 잴 때의 값으로 읽는다. 잴 수 없으면 까닭(건너뜀)."""
    target = evals_service.parse_target(key, dataset_id=dataset_id)
    if target is None:
        return TARGET_GONE_MESSAGE
    corpus = await db.get(Dataset, target.dataset_id)
    split = await db.get(Split, target.split_id)
    if corpus is None or split is None or split.dataset_id != corpus.id:
        return TARGET_GONE_MESSAGE
    data = await training.training_data(
        db, dataset_id=corpus.id, roles={target.split_id: TrainingRole.EVAL}
    )
    rows = list(data.eval)
    leaked = 0
    if target.outside:
        kept = [row for row in rows if make_text_hash(row.text) not in own_hashes]
        leaked = len(rows) - len(kept)
        rows = kept
    name = split.name if not target.outside else f"{corpus.name} · {split.name}"
    if not rows:
        return NO_QUERIES_MESSAGE
    return _Prepared(
        key=key,
        name=name,
        rows=rows,
        documents=data.documents,
        index_of=data.index_of,
        facts={
            "data_key": training_service.fingerprint(
                (
                    data.corpus_key,
                    training_service.fingerprint(
                        (row.query_id, row.text, row.grades, row.units) for row in rows
                    ),
                )
            ),
            "queries": len(rows),
            "documents": len(data.documents),
            "dropped": data.dropped,
            "leaked": leaked,
            "dataset": corpus.name,
            "split": split.name,
        },
    )


def _spec_target(prepared: _Prepared) -> dict[str, Any]:
    """학습 프로세스의 대상 하나(문서는 차례로 가리킨다)."""
    index_of = prepared.index_of
    return {
        "key": prepared.key,
        "documents": [text for _id, text in prepared.documents],
        "eval": [
            {
                "text": row.text,
                "grades": {
                    str(index_of[doc]): grade
                    for doc, grade in row.grades.items()
                    if doc in index_of
                },
                "units": {
                    str(index_of[doc]): unit for doc, unit in row.units.items() if doc in index_of
                },
            }
            for row in prepared.rows
        ],
    }


async def run_eval(
    db: AsyncSession, *, eval_id: int, job_id: int, command: list[str] | None = None
) -> None:
    """평가 한 번을 끝까지 돈다(로드 → 대상마다 순위 → 언로드). 실패 · 멈춤은 평가 상태로 남긴다.

    command는 테스트가 학습 프로세스 대신 가짜를 줄 때만.
    """
    item = await evals_service.begin(db, eval_id=eval_id)
    if item is None:
        return
    settings = get_settings()
    work_dir = evals_service.work_dir(settings, eval_id=eval_id)
    try:
        folder, query_max_len, doc_max_len, pooling = await _model_of(db, item=item)
        own_hashes = set(
            await db.scalars(
                select(Query.text_hash).where(
                    Query.dataset_id == item.dataset_id, retrieval_service.QUERY_ACTIVE
                )
            )
        )
        prepared: list[_Prepared] = []
        for key in item.targets:
            found = await _prepare(db, key=key, dataset_id=item.dataset_id, own_hashes=own_hashes)
            if isinstance(found, str):
                target = evals_service.parse_target(key, dataset_id=item.dataset_id)
                name = key
                if target and target.outside:
                    corpus = await db.get(Dataset, target.dataset_id)
                    split = await db.get(Split, target.split_id)
                    name = (
                        f"{corpus.name} · {split.name}"
                        if corpus and split and split.dataset_id == corpus.id
                        else GONE_NAME
                    )
                await evals_service.add_score(
                    db,
                    eval_id=eval_id,
                    target=key,
                    target_name=name,
                    metrics={},
                    facts={},
                    skipped=found,
                )
                await db.commit()
                continue
            prepared.append(found)
        if prepared:
            if query_max_len is None or doc_max_len is None:
                base = base_models.get_base_model(
                    settings, item.base_model, default=base_models.BGE_M3
                )
                longest_query, _ = training.longest_tokens(
                    [row.text for target in prepared for row in target.rows], base
                )
                longest_doc, _ = training.longest_tokens(
                    [text for target in prepared for _id, text in target.documents], base
                )
                query_max_len = training.max_len_for(
                    longest_query, min(training.QUERY_TOKENS_LIMIT, base.max_tokens)
                )
                doc_max_len = training.max_len_for(
                    longest_doc, min(training.DOC_TOKENS_LIMIT, base.max_tokens)
                )
            names = {target.key: target.name for target in prepared}
            state = {"phase": ""}

            async def on_progress(message: dict[str, Any]) -> None:
                phase = str(message.get("phase") or "")
                if phase == "target":
                    key = str(message.get("key") or "")
                    await evals_service.set_current(db, eval_id=eval_id, target=key)
                    state["phase"] = names.get(key, key)
                    await jobs.start_phase(
                        db, job_id=job_id, phase=f"{state['phase']} · 로드", total=None
                    )
                    await db.commit()
                    return
                if phase in ("documents", "queries"):
                    word = "문서" if phase == "documents" else "질의"
                    label = f"{state['phase']} · {word}"
                    if state.get("label") != label:
                        state["label"] = label
                        await jobs.start_phase(db, job_id=job_id, phase=label, total=None)
                    await jobs.set_progress(
                        db,
                        job_id=job_id,
                        done=int(message.get("done") or 0),
                        total=message.get("total"),
                    )
                    await db.commit()

            async def should_stop() -> bool:
                return await jobs.is_cancel_requested(db, job_id=job_id) or jobs.is_stopping()

            result = await training_service.run_trainer(
                {
                    "task": training_service.TASK_EMBEDDING,
                    "mode": "evaluate",
                    "base": str(folder),
                    "device": item.device,
                    "query_max_len": query_max_len,
                    "doc_max_len": doc_max_len,
                    **({"pooling": pooling} if pooling else {}),
                    "targets": [_spec_target(target) for target in prepared],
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
                target.facts["length_check"] = training.length_check(
                    [row.text for row in target.rows],
                    [text for _, text in target.documents],
                    folder,
                    query_max_len,
                    doc_max_len,
                )
                await _save_target(
                    db,
                    eval_id=eval_id,
                    target=target,
                    ranked=results[target.key],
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


async def _model_of(
    db: AsyncSession, *, item: Any
) -> tuple[Any, int | None, int | None, str | None]:
    """잴 모델의 폴더 · 질의 · 문서 최대 길이 · 풀링 (베이스면 길이는 대상의 글로 정한다: None). 없으면 ExternalServiceError."""
    settings = get_settings()
    if item.model_id is None:
        base = base_models.get_base_model(settings, item.base_model, default=base_models.BGE_M3)
        if base.folder is None:
            raise ExternalServiceError(BASE_MISSING_MESSAGE)
        return base.folder, None, None, None
    model = await db.get(TrainedModel, item.model_id)
    folder = serving.model_path(settings, model) if model else None
    if model is None or folder is None:
        raise ExternalServiceError(NO_FILES_MESSAGE)
    values = model.settings or {}
    return (
        folder,
        int(values.get("query_max_len") or training.QUERY_TOKENS_LIMIT),
        int(values.get("doc_max_len") or training.DOC_TOKENS_LIMIT),
        str((model.metrics or {}).get("pooling") or "") or None,
    )


async def _save_target(
    db: AsyncSession, *, eval_id: int, target: _Prepared, ranked: list[dict[str, Any]], device: str
) -> None:
    """대상 하나의 순위를 점수(지표 · 사실)와 질의마다 결과로 적는다. 커밋은 부른 쪽이 한다."""
    ids = [document_id for document_id, _t in target.documents]
    scores = []
    values: list[dict[str, Any]] = []
    for row, line in zip(target.rows, ranked, strict=True):
        try:
            ranks = {int(index): int(rank) for index, rank in line["ranks"].items()}
            top = [(int(index), float(score)) for index, score in line["top"]]
            if (
                any(index < 0 or index >= len(ids) for index in ranks)
                or {ids[index] for index in ranks} != row.grades.keys()
                or any(rank < 1 or rank > len(ids) for rank in ranks.values())
                or not top
                or any(
                    not 0 <= index < len(ids) or not math.isfinite(score) for index, score in top
                )
            ):
                raise ValueError
        except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
            raise ExternalServiceError(
                "검색 결과의 정답 순위 또는 문서 번호가 올바르지 않습니다."
            ) from None
        ranks = {ids[index]: rank for index, rank in ranks.items()}
        scored = training.score_query(ranks, row.grades, row.units)
        scores.append(scored)
        values.append(
            {
                "query_id": row.query_id,
                "text": row.text,
                "rank": scored.rank,
                "ndcg": scored.ndcg,
                "recall": scored.recall,
                "top": [[ids[index], score] for index, score in top],
            }
        )
    summary = training.summarize(scores)
    first = sum(1 for scored in scores if scored.rank == 1)
    score = await evals_service.add_score(
        db,
        eval_id=eval_id,
        target=target.key,
        target_name=target.name,
        metrics={
            "ndcg_at_10": summary["ndcg_at_10"],
            "recall_at_10": summary["recall_at_10"],
            "mrr_at_10": summary["mrr_at_10"],
            "top1": round(first / len(scores), 4) if scores else 0.0,
        },
        facts={
            **target.facts,
            "rank_buckets": summary["rank_buckets"],
            "first": first,
            "device": device,
        },
    )
    if values:
        await db.execute(
            pg_insert(ModelEvalResult), [{**value, "score_id": score.id} for value in values]
        )


# ---------- 칸 자세히 ----------


async def score_detail(db: AsyncSession, *, score_id: int) -> ModelEvalScoreRead:
    """평가 칸 자세히: 지표(베이스와 견줌) · 사실 · 정답 순위 칸 · 질의(틀린 것 먼저). 없으면 NotFoundError."""
    score, item = await evals_service.score_of(
        db, score_id=score_id, module=retrieval_service.MODULE_NAME
    )
    model = await db.get(TrainedModel, item.model_id) if item.model_id else None
    row = (
        evals_service.version_row_key(model.number)
        if model
        else evals_service.base_row_key(item.base_model)
    )
    base = (
        await evals_service.latest_score(
            db,
            dataset_id=item.dataset_id,
            target=score.target,
            model_id=None,
            base_model=item.base_model,
            data_key=score.facts.get("data_key"),
        )
        if model and score.facts.get("data_key")
        else None
    )
    base_ranks: dict[int, int] = {}
    if base is not None:
        base_ranks = dict(
            (
                await db.execute(
                    select(ModelEvalResult.query_id, ModelEvalResult.rank).where(
                        ModelEvalResult.score_id == base.id
                    )
                )
            )
            .tuples()
            .all()
        )
    metrics = score.metrics or {}
    facts = score.facts or {}
    results = list(
        await db.scalars(
            select(ModelEvalResult)
            .where(ModelEvalResult.score_id == score.id)
            .order_by(ModelEvalResult.rank.desc(), ModelEvalResult.id)
        )
    )
    wrong_first = sorted(results, key=lambda result: (result.rank == 1, -result.rank, result.id))
    title = f"{'#' + str(model.number) if model else '베이스'} × {score.target_name}"
    queries = int(facts.get("queries") or len(results))
    return ModelEvalScoreRead(
        score_id=score.id,
        row=row,
        column=score.target,
        title=title,
        status=score.status,  # type: ignore[arg-type]
        error=score.error,
        metrics=[
            ModelEvalValueRead(
                name=metric.name,
                value=_metric_text(metric.key, metrics, facts),
                base=_metric_text(metric.key, base.metrics, base.facts) if base else None,
            )
            for metric in METRICS
            if metric.key in metrics
        ],
        facts=_facts(facts, queries=queries, created=score.created_at),
        buckets=[
            ModelEvalValueRead(name=BUCKET_NAMES.get(key, key), value=str(count))
            for key, count in (facts.get("rank_buckets") or {}).items()
        ],
        items=[
            ModelEvalItemRead(
                text=result.text,
                ok=result.rank == 1,
                main=_rank_text(result.rank),
                sub=_rank_text(base_ranks[result.query_id])
                if result.query_id in base_ranks
                else None,
            )
            for result in wrong_first[:DETAIL_ITEMS]
        ],
        total_items=len(results),
    )


def _metric_text(key: str, metrics: dict[str, Any], facts: dict[str, Any]) -> str:
    value = metrics.get(key)
    if key == "top1" and isinstance(facts.get("first"), int):
        return f"{facts['first']} / {facts.get('queries', 0)}"
    return f"{float(value):.3f}" if isinstance(value, int | float) else "—"


def _rank_text(rank: int) -> str:
    """첫 정답 순위 글 (100위 밖은 '밖')."""
    return str(rank) if rank <= RANK_OUT else "밖"


def _facts(facts: dict[str, Any], *, queries: int, created: Any) -> list[ModelEvalValueRead]:
    found = [
        ModelEvalValueRead(
            name="잰 것", value=f"{facts.get('dataset', '')} · {facts.get('split', '')}"
        ),
        ModelEvalValueRead(name="질의", value=f"{queries:,}"),
        ModelEvalValueRead(name="문서", value=f"{int(facts.get('documents') or 0):,}"),
    ]
    if check := facts.get("length_check"):
        method = "추정" if check["estimated"] else "검사"
        for name, key in (("질문", "query"), ("문서", "document")):
            cut = check["queries_cut" if key == "query" else "documents_cut"]
            value = f"{cut:,}개 잘림 · 한도 {check[key + '_limit']:,}토큰"
            if cut:
                value += f" · 전체를 읽으려면 {check[key + '_needed']:,}토큰 이상 또는 분할"
            found.append(ModelEvalValueRead(name=f"{name} 길이 {method}", value=value))
    if facts.get("dropped"):
        found.append(ModelEvalValueRead(name="뺀 AI 질의", value=f"{int(facts['dropped']):,}"))
    if facts.get("leaked"):
        found.append(
            ModelEvalValueRead(name="이 데이터에 같은 글", value=f"{int(facts['leaked']):,} 뺌")
        )
    found.append(
        ModelEvalValueRead(name="장치", value=f"{facts.get('device', '')} · {created:%m-%d %H:%M}")
    )
    return found
