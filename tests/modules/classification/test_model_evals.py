"""분류 모델 평가 테스트: 표(버전 줄 × 분할 열, 밖 열 없음) · 가짜 학습 프로세스(예측 모드)로 재기 · 지표 · 라벨마다 틀림 ·
모델이 모르는 라벨의 문장 빼기 · 라벨 이름 없는 버전 막기 · 밖 대상 막기."""

import sys

import pytest
from fastapi import status
from sqlalchemy import select

from tada.modules.classification.jobs import run_model_eval_job
from tada.system import devices, jobs
from tada.system import training as training_service
from tada.system.config import get_settings
from tada.system.devices import Device
from tada.system.models import ModelEval, TrainedModel
from tests.modules.classification.helpers import Row

API = "/api/v1/classification"

FAKE_PREDICTOR = """
import json, sys
from pathlib import Path
spec_path = Path(sys.argv[1])
spec = json.loads(spec_path.read_text(encoding="utf-8"))
assert spec["mode"] == "predict"
found = {}
for number, target in enumerate(spec["targets"]):
    print(json.dumps({"phase": "target", "key": target["key"], "done": number, "total": len(spec["targets"])}), flush=True)
    print(json.dumps({"phase": "predict", "done": len(target["texts"]), "total": len(target["texts"])}), flush=True)
    found[target["key"]] = [
        [0.1, 0.9] if text.startswith("나") and "틀림" not in text else [0.8, 0.2]
        for text in target["texts"]
    ]
(spec_path.parent / "result.json").write_text(json.dumps({"targets": found, "seconds": 1.0}))
"""
PREDICTOR_COMMAND = [sys.executable, "-c", FAKE_PREDICTOR]

CPU = Device(
    key="cpu", label="CPU", name="10코어", total_bytes=64 * 1024**3, free_bytes=48 * 1024**3
)

ROWS = [
    *[Row(f"가 학습 문장 {index}", "가", split="train") for index in range(6)],
    *[Row(f"나 학습 문장 {index}", "나", split="train") for index in range(6)],
    Row("가 평가 문장 하나", "가", split="test"),
    Row("가 평가 문장 둘", "가", split="test"),
    Row("나 평가 문장 하나", "나", split="test"),
    Row("나 평가 틀림 문장", "나", split="test"),
    # 학습 뒤 더한 라벨: 모델이 모르므로 재지 않는다
    Row("다 평가 문장", "다", split="test"),
]


@pytest.fixture(autouse=True)
def ready(monkeypatch):
    """학습 패키지 · 장치는 가짜."""
    monkeypatch.setattr(training_service, "missing_packages", list)
    monkeypatch.setattr(devices, "list_devices", lambda: [CPU])


async def _version(
    db_session, dataset_id: int, *, number: int = 1, label_names: list[str] | None = None
) -> TrainedModel:
    """다 학습한 분류 버전(체크포인트 폴더 있음)을 바로 넣는다."""
    settings = get_settings()
    folder = (
        settings.embedded_models_path
        / training_service.TRAINED_DIR_NAME
        / str(dataset_id)
        / str(number)
    )
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text("{}")
    values: dict = {"lr": 2e-5, "epochs": 3, "batch": 16, "max_len": 32}
    if label_names is not None:
        values["label_names"] = label_names
    model = TrainedModel(
        dataset_id=dataset_id,
        module="classification",
        number=number,
        status="done",
        base_model="beomi/kcbert-large",
        device="cpu",
        settings=values,
        metrics={"board": [{"name": "F1", "value": 0.9}]},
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
        await run_model_eval_job(job, command=PREDICTOR_COMMAND)
    db_session.expunge_all()


def _cell(board: dict, row: str, column: str) -> dict:
    return next(cell for cell in board["cells"] if cell["row"] == row and cell["column"] == column)


async def test_board_lists_versions_and_split_columns_without_outside_columns(
    client, db_session, make_dataset
):
    # 준비
    made = await make_dataset("평가", ROWS)
    await _version(db_session, made.dataset.id, label_names=["가", "나"])
    await _version(db_session, made.dataset.id, number=2)

    # 실행
    board = (await client.get(f"{API}/datasets/{made.dataset.id}/model-evals")).json()

    # 확인: 새 버전 먼저, 라벨 이름 없는 버전은 잴 수 없음 · 분할 열만 · 밖 열은 더할 수 없음
    assert [(row["key"], row["ready"], row["blocked"]) for row in board["rows"]] == [
        ("v2", False, "라벨 이름 없음"),
        ("v1", True, None),
    ]
    assert board["rows"][1]["sub"] == "2e-5 · 3에폭 · 배치 16"
    assert [(column["name"], column["group"], column["items"]) for column in board["columns"]] == [
        ("train", "in", 12),
        ("test", "in", 5),
    ]
    assert [metric["name"] for metric in board["metrics"]] == [
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
    ]
    assert board["can_add_out"] is False


async def test_model_eval_predicts_each_split_and_leaves_out_labels_the_model_does_not_know(
    client, db_session, make_dataset
):
    # 준비
    made = await make_dataset("평가", ROWS)
    await _version(db_session, made.dataset.id, label_names=["가", "나"])
    test = f"split:{made.splits['test']}"
    train = f"split:{made.splits['train']}"

    # 실행
    started = await client.post(
        f"{API}/datasets/{made.dataset.id}/model-evals",
        json={
            "device": "cpu",
            "cells": [{"row": "v1", "column": test}, {"row": "v1", "column": train}],
        },
    )
    await _run_all(db_session)
    board = (await client.get(f"{API}/datasets/{made.dataset.id}/model-evals")).json()
    cell = _cell(board, "v1", test)
    detail = (await client.get(f"{API}/model-evals/scores/{cell['score_id']}")).json()

    # 확인: 평가 하나 · test는 4문장 중 3 맞음('다'는 뺌) · train은 모두 맞음
    assert started.status_code == status.HTTP_202_ACCEPTED
    assert len(started.json()["runs"]) == 1
    assert cell["status"] == "done"
    assert cell["metrics"]["accuracy"] == 0.75
    assert _cell(board, "v1", train)["metrics"]["accuracy"] == 1.0
    facts = {fact["name"]: fact["value"] for fact in detail["facts"]}
    assert facts["문장"] == "4"
    assert facts["맞음"] == "3 / 4"
    assert facts["모르는 라벨"] == "1 뺌"
    assert detail["buckets"][0] == {"name": "나", "value": "1 / 2", "base": None}
    assert detail["items"][0] == {
        "text": "나 평가 틀림 문장",
        "ok": False,
        "main": "가 0.80",
        "sub": "정답 나",
    }


async def test_model_eval_rejects_versions_without_label_names_and_outside_targets(
    client, db_session, make_dataset
):
    # 준비
    made = await make_dataset("평가", ROWS)
    other = await make_dataset("다른", ROWS)
    await _version(db_session, made.dataset.id, label_names=["가", "나"])
    await _version(db_session, made.dataset.id, number=2)
    url = f"{API}/datasets/{made.dataset.id}/model-evals"
    test = f"split:{made.splits['test']}"

    # 실행
    no_labels = await client.post(
        url, json={"device": "cpu", "cells": [{"row": "v2", "column": test}]}
    )
    outside = await client.post(
        url,
        json={
            "device": "cpu",
            "cells": [
                {"row": "v1", "column": f"data:{other.dataset.id}:split:{other.splits['test']}"}
            ],
        },
    )
    unknown_eval = await client.post(f"{API}/model-evals/999999/stop")

    # 확인
    assert no_labels.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert outside.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert unknown_eval.status_code == status.HTTP_404_NOT_FOUND
