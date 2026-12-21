"""검색 모델 평가 테스트: 표(버전 · 베이스 줄 × 분할 열) · 시작(줄마다 평가 한 번) · 가짜 학습 프로세스로 재기 · 점수와 자세히 ·
데이터셋 밖 열(같은 글 질의 뺌) · 막기(없는 줄 · 대상 · 장치, 같은 칸이 도는 중) · 멈추기."""

import asyncio
import sys

import pytest
from fastapi import status
from sqlalchemy import select

from tada.modules.retrieval import model_evals
from tada.modules.retrieval.jobs import run_model_eval_job
from tada.system import base_models, devices, jobs
from tada.system import model_evals as shared
from tada.system import training as training_service
from tada.system.config import get_settings
from tada.system.db import get_sessionmaker
from tada.system.devices import Device
from tada.system.exceptions import ConflictError
from tada.system.models import ModelEval, Split, TrainedModel
from tada.system.schemas import ModelEvalCreate
from tests.modules.retrieval.test_training import make_corpus
from tests.system.helpers import place_default_base

API = "/api/v1/retrieval"

FAKE_EVALUATOR = """
import json, sys
from pathlib import Path
spec_path = Path(sys.argv[1])
spec = json.loads(spec_path.read_text(encoding="utf-8"))
assert spec["mode"] == "evaluate"
found = {}
for number, target in enumerate(spec["targets"]):
    print(json.dumps({"phase": "target", "key": target["key"], "done": number, "total": len(spec["targets"])}), flush=True)
    print(json.dumps({"phase": "documents", "done": 1, "total": 1}), flush=True)
    rows = []
    for row in target["eval"]:
        positives = [int(k) for k in row["grades"]]
        first = positives[0]
        rank = 3 if "어려운" in row["text"] else 12 if "놓침" in row["text"] else 1
        others = [i for i in range(len(target["documents"])) if i not in positives]
        top = others[: rank - 1] + [first] + others[rank - 1 :]
        rows.append({"top": [[i, 0.5] for i in top[:10]], "ranks": {str(first): rank}})
    found[target["key"]] = rows
(spec_path.parent / "result.json").write_text(json.dumps({"targets": found, "seconds": 1.0}))
"""
EVALUATOR_COMMAND = [sys.executable, "-c", FAKE_EVALUATOR]

CPU = Device(
    key="cpu", label="CPU", name="10코어", total_bytes=64 * 1024**3, free_bytes=48 * 1024**3
)


@pytest.fixture(autouse=True)
def ready(monkeypatch, tmp_path):
    """bge-m3를 받아 둔 것처럼 두고, 패키지 · 장치는 가짜."""
    place_default_base(monkeypatch, tmp_path / "base", default=base_models.BGE_M3)
    monkeypatch.setattr(training_service, "missing_packages", list)
    monkeypatch.setattr(devices, "list_devices", lambda: [CPU])


async def _version(db_session, dataset_id: int, number: int = 1) -> TrainedModel:
    """다 학습한 검색 버전(체크포인트 폴더 있음)을 바로 넣는다."""
    settings = get_settings()
    folder = (
        settings.embedded_models_path
        / training_service.TRAINED_DIR_NAME
        / str(dataset_id)
        / str(number)
    )
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text("{}")
    model = TrainedModel(
        dataset_id=dataset_id,
        module="retrieval",
        number=number,
        status="done",
        base_model=base_models.BGE_M3.name,
        device="cpu",
        settings={
            "task": training_service.TASK_EMBEDDING,
            "lr": 1e-5,
            "epochs": 2,
            "batch": 8,
            "query_max_len": 64,
            "doc_max_len": 512,
            "splits": {"train": ["train"], "eval": ["test"]},
        },
        metrics={"board": [{"name": "nDCG@10", "value": 0.9}], "pooling": "cls"},
        folder=str(folder.relative_to(settings.storage_path)),
    )
    db_session.add(model)
    await db_session.commit()
    return model


async def _run_all(db_session) -> None:
    """기다리는 평가 작업을 차례대로 가짜 학습 프로세스로 돈다."""
    for item in list(await db_session.scalars(select(ModelEval).order_by(ModelEval.id))):
        if item.status != "queued" or item.job_id is None:
            continue
        job = await jobs.get_job(db_session, job_id=item.job_id)
        await run_model_eval_job(job, command=EVALUATOR_COMMAND)
    db_session.expunge_all()


def _cell(board: dict, row: str, column: str) -> dict:
    return next(cell for cell in board["cells"] if cell["row"] == row and cell["column"] == column)


async def test_board_lists_versions_base_and_split_columns(client, db_session):
    # 준비
    dataset = await make_corpus(db_session)
    await _version(db_session, dataset.id)

    # 실행
    board = (await client.get(f"{API}/datasets/{dataset.id}/model-evals")).json()

    # 확인: 버전 줄 + 베이스 줄, 분할 열(정답 있는 질의 수 · 문서 수), 지표 넷
    assert [row["key"] for row in board["rows"]] == ["v1", "base:BAAI/bge-m3"]
    assert board["rows"][0]["sub"] == "1e-5 · 2에폭 · 배치 8"
    assert board["rows"][0]["trained_eval"] == ["test"]
    assert {(c["name"], c["items"], c["documents"]) for c in board["columns"]} == {
        ("train", 24, 54),
        ("test", 3, 54),
    }
    assert [metric["key"] for metric in board["metrics"]] == [
        "ndcg_at_10",
        "recall_at_10",
        "mrr_at_10",
        "top1",
    ]
    assert board["cells"] == [] and board["can_add_out"] is True


async def test_model_eval_scores_each_target_and_shows_the_detail_against_the_base(
    client, db_session
):
    # 준비
    dataset = await make_corpus(db_session)
    await _version(db_session, dataset.id)
    board = (await client.get(f"{API}/datasets/{dataset.id}/model-evals")).json()
    test = next(column["key"] for column in board["columns"] if column["name"] == "test")
    train = next(column["key"] for column in board["columns"] if column["name"] == "train")
    plan = await client.post(
        f"{API}/datasets/{dataset.id}/model-evals/plan",
        json={
            "cells": [{"row": "v1", "column": test}, {"row": "base:BAAI/bge-m3", "column": test}]
        },
    )

    # 실행: 버전 × (test · train), 베이스 × test → 평가 둘
    started = await client.post(
        f"{API}/datasets/{dataset.id}/model-evals",
        json={
            "device": "cpu",
            "cells": [
                {"row": "v1", "column": test},
                {"row": "v1", "column": train},
                {"row": "base:BAAI/bge-m3", "column": test},
            ],
        },
    )
    await _run_all(db_session)
    after = (await client.get(f"{API}/datasets/{dataset.id}/model-evals")).json()

    # 확인
    assert plan.json()["evals"] == 2 and plan.json()["items"] == 3
    assert started.status_code == status.HTTP_202_ACCEPTED
    assert {(run["row"], run["status"]) for run in started.json()["runs"]} == {
        ("v1", "queued"),
        ("base:BAAI/bge-m3", "queued"),
    }
    cell = _cell(after, "v1", test)
    assert cell["status"] == "done"
    assert cell["metrics"]["top1"] == pytest.approx(1 / 3, abs=1e-3)
    assert _cell(after, "v1", train)["metrics"]["top1"] == 1.0
    assert after["runs"] == []
    detail = (await client.get(f"{API}/model-evals/scores/{cell['score_id']}")).json()
    assert detail["title"] == "#1 × test"
    assert [item["main"] for item in detail["items"]] == ["12", "3", "1"]
    assert detail["items"][0]["sub"] == "12"
    assert detail["metrics"][3] == {"name": "1위", "value": "1 / 3", "base": "1 / 3"}
    assert {bucket["name"]: bucket["value"] for bucket in detail["buckets"]}["11~100"] == "1"


async def test_out_column_scores_another_corpus_and_leaves_out_queries_with_the_same_text(
    client, db_session
):
    # 준비: 다른 데이터셋의 평가 질의 하나는 이 데이터셋에 같은 글이 있다
    dataset = await make_corpus(db_session)
    other = await make_corpus(
        db_session, name="다른 데이터셋", train=3, evals=("평가 쉬운 질의 하나", "새로운 평가 질의")
    )
    await _version(db_session, dataset.id)
    options = (await client.get(f"{API}/datasets/{dataset.id}/model-evals/options")).json()
    target = next(
        split["target"]
        for option in options
        if option["dataset_id"] == other.id
        for split in option["splits"]
        if split["name"] == "test"
    )

    # 실행
    added = await client.post(
        f"{API}/datasets/{dataset.id}/model-evals/columns", json={"target": target}
    )
    await client.post(
        f"{API}/datasets/{dataset.id}/model-evals",
        json={"device": "cpu", "cells": [{"row": "v1", "column": target}]},
    )
    await _run_all(db_session)
    board = (await client.get(f"{API}/datasets/{dataset.id}/model-evals")).json()
    detail = (
        await client.get(f"{API}/model-evals/scores/{_cell(board, 'v1', target)['score_id']}")
    ).json()
    removed = await client.delete(f"{API}/datasets/{dataset.id}/model-evals/columns/{target}")

    # 확인: 같은 글 질의 하나는 빼고 하나만 잰다 · 열을 빼도 점수는 남지만 표에서는 사라진다
    column = next(column for column in added.json()["columns"] if column["key"] == target)
    assert (column["group"], column["name"], column["items"]) == ("out", "다른 데이터셋 · test", 2)
    facts = {fact["name"]: fact["value"] for fact in detail["facts"]}
    assert facts["질의"] == "1"
    assert facts["이 데이터에 같은 글"] == "1 뺌"
    assert target not in [column["key"] for column in removed.json()["columns"]]


async def test_model_eval_rejects_unknown_rows_targets_devices_and_running_cells(
    client, db_session
):
    # 준비
    dataset = await make_corpus(db_session)
    await _version(db_session, dataset.id)
    board = (await client.get(f"{API}/datasets/{dataset.id}/model-evals")).json()
    test = next(column["key"] for column in board["columns"] if column["name"] == "test")
    url = f"{API}/datasets/{dataset.id}/model-evals"

    # 실행
    unknown_row = await client.post(
        url, json={"device": "cpu", "cells": [{"row": "v9", "column": test}]}
    )
    unknown_column = await client.post(
        url, json={"device": "cpu", "cells": [{"row": "v1", "column": "split:999999"}]}
    )
    unknown_device = await client.post(
        url, json={"device": "cuda:7", "cells": [{"row": "v1", "column": test}]}
    )
    first = await client.post(url, json={"device": "cpu", "cells": [{"row": "v1", "column": test}]})
    again = await client.post(url, json={"device": "cpu", "cells": [{"row": "v1", "column": test}]})
    own = await client.post(
        f"{url}/columns", json={"target": f"data:{dataset.id}:split:{test.split(':')[1]}"}
    )

    # 확인
    assert unknown_row.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert unknown_column.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert unknown_device.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert first.status_code == status.HTTP_202_ACCEPTED
    assert again.status_code == status.HTTP_409_CONFLICT
    assert own.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT


async def test_stopping_a_queued_model_eval_marks_its_cells_stopped(client, db_session):
    # 준비
    dataset = await make_corpus(db_session)
    await _version(db_session, dataset.id)
    board = (await client.get(f"{API}/datasets/{dataset.id}/model-evals")).json()
    test = next(column["key"] for column in board["columns"] if column["name"] == "test")
    started = await client.post(
        f"{API}/datasets/{dataset.id}/model-evals",
        json={"device": "cpu", "cells": [{"row": "v1", "column": test}]},
    )
    eval_id = started.json()["runs"][0]["id"]

    # 실행
    stopped = await client.post(f"{API}/model-evals/{eval_id}/stop")

    # 확인
    assert stopped.status_code == status.HTTP_200_OK
    assert stopped.json()["runs"] == []
    assert _cell(stopped.json(), "v1", test)["status"] == "stopped"


async def test_external_target_long_name(db_session):

    db = db_session
    d = await make_corpus(db, train=0, evals=())
    other = await make_corpus(db, name="가" * 200, train=1)
    sid = await db.scalar(
        select(Split.id).where(Split.dataset_id == other.id, Split.name == "test")
    )
    target = shared.out_target(other.id, sid)
    t = await model_evals._prepare(db, key=target, dataset_id=d.id, own_hashes=set())
    item = ModelEval(
        dataset_id=d.id,
        module="retrieval",
        base_model="a",
        device="cpu",
        targets=[target],
        status="running",
    )
    db.add(item)
    await db.flush()
    score = await shared.add_score(
        db, eval_id=item.id, target=target, target_name=t.name, metrics={}, facts={}
    )
    await db.refresh(score)
    assert score.target_name == t.name and len(t.name) > 200


async def test_same_cell_can_only_be_queued_once(db_session):
    dataset = await make_corpus(db_session)
    await _version(db_session, dataset.id)
    board = await model_evals.board(db_session, dataset_id=dataset.id)
    request = ModelEvalCreate(cells=[{"row": "v1", "column": board.columns[0].key}], device="cpu")
    barrier = asyncio.Barrier(2)

    async def enqueue():
        async with get_sessionmaker()() as db:
            await barrier.wait()
            return await model_evals.start(db, dataset_id=dataset.id, data=request)

    results = await asyncio.gather(enqueue(), enqueue(), return_exceptions=True)
    assert sum(isinstance(result, ConflictError) for result in results) == 1
    assert (
        len(
            (
                await db_session.scalars(
                    select(ModelEval).where(ModelEval.dataset_id == dataset.id)
                )
            ).all()
        )
        == 1
    )


async def test_missing_evaluation_result_fails_the_job(db_session):
    db = db_session
    d = await make_corpus(db)
    await _version(db, d.id)
    b = await model_evals.board(db, dataset_id=d.id)
    req = ModelEvalCreate(cells=[{"row": "v1", "column": b.columns[0].key}], device="cpu")
    [eid] = await model_evals.start(db, dataset_id=d.id, data=req)
    item = await db.get(ModelEval, eid)
    job = await jobs.get_job(db, job_id=item.job_id)
    command = [
        *EVALUATOR_COMMAND[:-1],
        EVALUATOR_COMMAND[-1].replace('"targets": found', '"targets": {}'),
    ]
    await run_model_eval_job(job, command=command)
    await db.refresh(item)
    assert item.status == "failed"


async def test_model_detail_does_not_compare_to_base_after_query_edit(db_session):
    from tada.modules.retrieval import records, schemas, training

    dataset = await make_corpus(db_session)
    await _version(db_session, dataset.id)
    board = await model_evals.board(db_session, dataset_id=dataset.id)
    column = next(col.key for col in board.columns if col.name == "test")

    async def measure(row):
        request = ModelEvalCreate(cells=[{"row": row, "column": column}], device="cpu")
        await model_evals.start(db_session, dataset_id=dataset.id, data=request)
        await _run_all(db_session)

    await measure("base:BAAI/bge-m3")
    data = await training.training_data(db_session, dataset_id=dataset.id)
    query = await records.get_query(db_session, query_id=data.eval[0].query_id)
    await records.update_query(
        db_session,
        query_id=query.id,
        data=schemas.QueryUpdate(row_version=query.row_version, text="평가 직전 편집한 질의"),
    )
    await measure("v1")
    board = await model_evals.board(db_session, dataset_id=dataset.id)
    cell = next(cell for cell in board.cells if cell.row == "v1" and cell.column == column)
    detail = await model_evals.score_detail(db_session, score_id=cell.score_id)
    assert detail.metrics and all(item.base is None for item in detail.metrics)
