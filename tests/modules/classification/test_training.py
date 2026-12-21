"""학습 테스트: 시작 조건(바탕 모델 · 장치 · 판정 모델 · 도는 에이전트), 되풀이 학습(학습 → 틀린 것 나누기 → 데이터 탓 절반 고치기 →
다시 학습 → 나빠지면 되돌림 → 가장 좋은 버전을 쓰는 모델로), 한 번 학습, 멈추기, 버전 읽기 · 쓰는 모델 바꾸기,
데이터 탭의 '모델이 틀린 것' 거르기.

학습 프로세스는 PyTorch 없이 도는 가짜다: '엉뚱'이 든 문장(라벨 가, 사실은 나)을 '나' 0.95로 예측하고,
평가셋에서는 회차마다 정해 둔 수만큼(TADA_FAKE_EVAL_WRONG) 다른 라벨로 틀린다. 판정 모델은 '엉뚱'이면 '나' 0.9를 고른다.
설정 찾기(final=false)는 회차로 세지 않고, 돈 폴드의 예측만 내며 TADA_FAKE_BEST_LR이 아닌 학습률은 몇 줄을 더 틀린다.
메모리 확인(probe)은 배치가 TADA_FAKE_PROBE_MAX_BATCH보다 크면 모자람(ok false)을 낸다.
"""

import asyncio
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from alembic import command
from alembic.config import Config
from fastapi import status
from sqlalchemy import select

from tada.modules.classification import training
from tada.modules.classification.jobs import run_training_job
from tada.modules.classification.models import Label, ModelPrediction, Record
from tada.system import base_models, devices, jobs
from tada.system import connections as connections_service
from tada.system import helper as helper_service
from tada.system import training as system_training
from tada.system.checks import ALEMBIC_INI
from tada.system.config import get_settings
from tada.system.devices import Device
from tada.system.models import (
    ConnectionRole,
    HelperEvent,
    HelperEventKind,
    HelperRun,
    HelperRunStatus,
    JobStatus,
    TrainedModel,
    TrainingStatus,
)
from tests.modules.classification.helpers import Row
from tests.system.helpers import DECISION_MODEL_URL, place_default_base

API = "/api/v1/classification"

WRONG_LABEL = "엉뚱"

ROWS = [
    *[Row(f"가 쪽 평범한 문장 {index}", "가") for index in range(30)],
    *[Row(f"나 쪽 평범한 문장 {index}", "나") for index in range(30)],
    # 라벨을 '가'로 잘못 단 '나' 문장
    *[Row(f"{WRONG_LABEL}하게 단 나 문장 {index}", "가") for index in range(10)],
]

FAKE_TRAINER = """
import json, os, sys
from pathlib import Path
spec_path = Path(sys.argv[1])
spec = json.loads(spec_path.read_text(encoding="utf-8"))
state = Path(os.environ["TADA_FAKE_TRAINER_DIR"])
if spec.get("probe"):
    limit = int(os.environ.get("TADA_FAKE_PROBE_MAX_BATCH") or 0)
    ok = not limit or spec["batch"] <= limit
    (state / "probes").open("a").write(f"{spec['batch']}:{int(ok)} ")
    (spec_path.parent / "result.json").write_text(json.dumps({
        "ok": ok, "peak_bytes": 1024, "tokens": spec["max_len"] - 2, "seconds": 1.0,
    }))
    sys.exit(0)
final = spec.get("final", True)
folds_to_run = spec.get("folds_to_run")
counter = state / "count"
n = int(counter.read_text()) if counter.exists() else 0
if final:
    n += 1
    counter.write_text(str(n))
(state / "lrs").open("a").write(f"{spec['lr']}:{int(final)} ")
schedule = [int(x) for x in os.environ["TADA_FAKE_EVAL_WRONG"].split(",")]
eval_wrong = schedule[min(max(n, 1), len(schedule)) - 1]
best_lr = float(os.environ.get("TADA_FAKE_BEST_LR") or 0)
num = spec["num_labels"]
probabilities = []
wrong_left = eval_wrong
search_wrong_left = 0 if not best_lr or abs(spec["lr"] - best_lr) < 1e-12 else 2
for step in range(1, 4):
    print(json.dumps({"phase": "fold 1/1", "done": step, "total": 3}), flush=True)
for text, label, part in zip(spec["texts"], spec["labels"], spec["split"]):
    if not final and (part < 0 or part not in folds_to_run):
        probabilities.append(None)
        continue
    predicted, prob = label, 0.9
    if "엉뚱" in text:
        predicted, prob = 1, 0.95
    elif not final and search_wrong_left > 0:
        predicted, prob = (label + 1) % num, 0.6
        search_wrong_left -= 1
    elif part < 0 and wrong_left > 0:
        predicted, prob = (label + 1) % num, 0.6
        wrong_left -= 1
    row = [(1 - prob) / (num - 1)] * num
    row[predicted] = prob
    probabilities.append(row)
if not final:
    (spec_path.parent / "result.json").write_text(json.dumps({
        "probabilities": probabilities, "best_epochs": [2], "fold_losses": [0.5], "seconds": 1.0,
    }))
    sys.exit(0)
(spec_path.parent / "model").mkdir(exist_ok=True)
(spec_path.parent / "result.json").write_text(json.dumps({
    "probabilities": probabilities,
    "curve": {"train": [0.9, 0.4], "valid": [0.8, 0.5]},
    "best_epochs": [2],
    "final_epochs": 2,
    "train_accuracy": 1.0,
    "seconds": 1.0,
}))
"""

TRAINER_COMMAND = [sys.executable, "-c", FAKE_TRAINER]


def fake_decision_model() -> httpx.MockTransport:
    """'엉뚱'이 든 문장은 '나' 0.9, 나머지는 '가' 0.95를 고르는 가짜 판정 모델."""

    def reply(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        choice, prob = ("나", 0.9) if WRONG_LABEL in body["state"]["text"] else ("가", 0.95)
        other = "가" if choice == "나" else "나"
        answer = {
            "type": "choice",
            "choice": choice,
            "probabilities": {choice: prob, other: 1 - prob},
            "confidence": 0.8,
        }
        return httpx.Response(
            200, json={"model": "laya", "answers": {name: answer for name in body["questions"]}}
        )

    return httpx.MockTransport(reply)


@pytest.fixture
def fake_base(monkeypatch, tmp_path) -> Path:
    """기본 베이스 모델과 학습 패키지가 있는 것처럼 둔다(가짜 학습 프로세스는 파일을 읽지 않는다)."""
    monkeypatch.setattr(system_training, "missing_packages", list)
    # 가짜 학습의 성공 여부가 테스트 PC의 순간 여유 메모리에 좌우되지 않도록 한다.
    cpu = Device(key="cpu", label="CPU", name="8코어", free_bytes=64 * 1024**3)
    monkeypatch.setattr(devices, "cpu_device", lambda: cpu)
    return place_default_base(monkeypatch, tmp_path)


def schedule(monkeypatch, tmp_path, eval_wrong: str) -> None:
    """가짜 학습 프로세스가 회차마다 평가셋에서 틀릴 수."""
    state = tmp_path / "fake-trainer"
    state.mkdir(exist_ok=True)
    monkeypatch.setenv("TADA_FAKE_TRAINER_DIR", str(state))
    monkeypatch.setenv("TADA_FAKE_EVAL_WRONG", eval_wrong)


async def _connect_decision_model(db_session) -> None:
    await connections_service.save_connection(
        db_session, role=ConnectionRole.DECISION_MODEL, base_url=DECISION_MODEL_URL, model=None
    )


async def _start(client, dataset_id: int, **body: Any) -> int:
    payload = {"device": "cpu", "mode": "auto", "minutes": 0, **body}
    response = await client.post(f"{API}/datasets/{dataset_id}/training", json=payload)
    assert response.status_code == status.HTTP_201_CREATED, response.text
    return response.json()["id"]


async def _run(db_session, run_id: int) -> None:
    """작업 실행기처럼 실행의 작업을 처리 함수에 넘긴다."""
    run = await helper_service.get_run(db_session, run_id=run_id)
    assert run.job_id is not None
    job = await jobs.get_job(db_session, job_id=run.job_id)
    await run_training_job(
        job, decision_model_transport=fake_decision_model(), command=TRAINER_COMMAND
    )


async def _labels_of(db_session, record_ids: list[int]) -> dict[int, str]:
    rows = await db_session.execute(
        select(Record.id, Record.label_id)
        .where(Record.id.in_(record_ids))
        .execution_options(populate_existing=True)
    )
    return dict(rows.all())


# ---------- 되풀이 학습 ----------


async def test_auto_training_fixes_data_rolls_back_a_worse_round_and_uses_the_best(
    client, db_session, make_dataset, fake_base, monkeypatch, tmp_path
):
    # 준비: 평가셋 틀림 2 → 1(나아짐) → 6(새로 틀림 5 · 나빠짐 · 되돌림) → 6(또 나빠짐 → 멈춤)
    made = await make_dataset("학습", ROWS)
    await _connect_decision_model(db_session)
    schedule(monkeypatch, tmp_path, "2,1,6,6")
    run_id = await _start(client, made.dataset.id)

    # 실행
    await _run(db_session, run_id)

    # 확인: 버전마다 결정과 가장 좋은 버전
    models = list(
        reversed(await system_training.list_models(db_session, dataset_id=made.dataset.id))
    )
    assert [model.status for model in models] == [TrainingStatus.DONE] * len(models)
    assert [model.kept for model in models][:3] == [True, True, False]
    best = await system_training.best_model(db_session, dataset_id=made.dataset.id)
    assert best is not None and best.number == 2
    assert models[0].metrics["counts"]["data"] > 0

    # 확인: #1 뒤 고친 것은 남고, #2 뒤 고친 것은 #3이 나빠져 되돌렸다
    na = made.labels["나"].id
    ga = made.labels["가"].id
    first_fixed = models[0].fixes["records"]
    second_fixed = models[1].fixes["records"]
    assert first_fixed and second_fixed
    assert set(first_fixed).isdisjoint(second_fixed)
    labels = await _labels_of(db_session, [*first_fixed, *second_fixed])
    assert {labels[record_id] for record_id in first_fixed} == {na}
    assert {labels[record_id] for record_id in second_fixed} == {ga}
    assert models[1].fixes["reverted"] == len(second_fixed)

    # 확인: 실행은 보고로 끝나고 작업도 끝났다
    run = await helper_service.get_run(db_session, run_id=run_id)
    assert run.status == HelperRunStatus.DONE
    kinds = list(
        await db_session.scalars(select(HelperEvent.kind).where(HelperEvent.run_id == run_id))
    )
    assert HelperEventKind.REPORT.value in kinds
    assert HelperEventKind.HOLD.value in kinds
    job = await jobs.get_job(db_session, job_id=run.job_id)
    assert job.status == JobStatus.DONE


async def test_auto_training_keeps_model_files_only_up_to_the_setting(
    client, db_session, make_dataset, fake_base, monkeypatch, tmp_path
):
    # 준비: 시작할 때 체크포인트는 2개까지 남기기로 적음 · 평가셋 틀림 2 → 1 → 6 → 6(버전 넷, #2가 가장 좋아 쓰는 버전)
    made = await make_dataset("학습", ROWS)
    await _connect_decision_model(db_session)
    schedule(monkeypatch, tmp_path, "2,1,6,6")
    run_id = await _start(client, made.dataset.id, keep_files=2)

    # 실행
    await _run(db_session, run_id)

    # 확인: 쓰는 버전(#2)과 그다음 점수가 높은 버전(#1)만 파일이 남고, 버전 기록 · 점수는 모두 남는다
    models = await system_training.list_models(db_session, dataset_id=made.dataset.id)
    with_files = sorted(model.number for model in models if model.folder is not None)
    assert with_files == [1, 2]
    assert len(models) == 4
    assert all(model.score is not None for model in models)
    # 확인: 다음 학습 준비 카드의 처음 값으로 기억한다
    plan = (await client.get(f"{API}/datasets/{made.dataset.id}/training/plan")).json()
    assert (plan["keep_files"], plan["keep_files_range"]) == (2, [1, 20])
    system_training.remove_dataset_models(get_settings(), dataset_id=made.dataset.id)


async def test_training_follows_keep_count_changed_while_it_runs(
    client, db_session, make_dataset, fake_base, monkeypatch, tmp_path
):
    # 준비: 시작할 때 2개 · 학습이 도는 동안 모델 화면에서 1개로 줄임
    made = await make_dataset("학습", ROWS)
    await _connect_decision_model(db_session)
    schedule(monkeypatch, tmp_path, "2,1,6,6")
    run_id = await _start(client, made.dataset.id, keep_files=2)
    changed = await client.put(
        f"/api/v1/models/trained/{made.dataset.id}/keep", json={"keep_files": 1}
    )

    # 실행
    await _run(db_session, run_id)

    # 확인: 바꿀 때는 지우지 않고(학습 중), 끝날 때 바꾼 수대로 쓰는 버전(#2)만 남는다
    assert changed.json()["deferred"] is True
    models = await system_training.list_models(db_session, dataset_id=made.dataset.id)
    assert sorted(model.number for model in models if model.folder is not None) == [2]
    system_training.remove_dataset_models(get_settings(), dataset_id=made.dataset.id)


async def test_start_training_returns_422_when_keep_files_is_out_of_range(
    client, db_session, make_dataset, fake_base
):
    # 준비
    made = await make_dataset("학습", ROWS)

    # 실행
    response = await client.post(
        f"{API}/datasets/{made.dataset.id}/training",
        json={"device": "cpu", "mode": "once", "keep_files": 0},
    )

    # 확인
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert response.json() == {"detail": "남길 체크포인트 수는 1~20입니다."}


async def test_auto_training_keeps_the_fixes_when_the_drop_is_within_chance(
    client, db_session, make_dataset, fake_base, monkeypatch, tmp_path
):
    # 준비: 평가셋 틀림 2 → 1 → 3(F1은 내리지만 새로 틀림 2 · 새로 맞힘 0이라 우연 범위)
    made = await make_dataset("학습", ROWS)
    await _connect_decision_model(db_session)
    schedule(monkeypatch, tmp_path, "2,1,3,3")
    run_id = await _start(client, made.dataset.id)

    # 실행
    await _run(db_session, run_id)

    # 확인: 되돌리지 않고 #2 뒤 고친 라벨이 남는다
    models = list(
        reversed(await system_training.list_models(db_session, dataset_id=made.dataset.id))
    )
    assert [model.kept for model in models][:3] == [True, True, True]
    assert "reverted" not in models[1].fixes
    second_fixed = models[1].fixes["records"]
    labels = await _labels_of(db_session, second_fixed)
    assert {labels[record_id] for record_id in second_fixed} == {made.labels["나"].id}
    best = await system_training.best_model(db_session, dataset_id=made.dataset.id)
    assert best is not None and best.number == 2


def test_sign_test_p_is_small_only_when_new_mistakes_clearly_outnumber():
    # 실행 · 확인
    assert training.sign_test_p(0, 0) == 1.0
    assert training.sign_test_p(1, 2) == 0.5
    assert training.sign_test_p(0, 5) == 1 / 32
    assert training.sign_test_p(3, 0) == 1.0
    assert training.sign_test_p(1, 6) <= training.ROLLBACK_P < training.sign_test_p(1, 5)


async def test_auto_training_fixes_only_half_of_the_data_blame_each_round(
    client, db_session, make_dataset, fake_base, monkeypatch, tmp_path
):
    # 준비: 평가셋 점수는 그대로(나아지지 않음 두 번에서 멈춘다)
    made = await make_dataset("학습", ROWS)
    await _connect_decision_model(db_session)
    schedule(monkeypatch, tmp_path, "1")
    run_id = await _start(client, made.dataset.id)

    # 실행
    await _run(db_session, run_id)

    # 확인: 첫 버전의 데이터 탓 가운데 절반(올림)만 고쳤다
    first = (await system_training.list_models(db_session, dataset_id=made.dataset.id))[-1]
    found = first.fixes["found"]
    assert first.fixes["relabel"] == -(-found // 2)
    run = await helper_service.get_run(db_session, run_id=run_id)
    assert run.status == HelperRunStatus.DONE


async def test_once_training_makes_one_model_without_fixing(
    client, db_session, make_dataset, fake_base, monkeypatch, tmp_path
):
    # 준비: 판정 모델 없이 한 번 학습
    made = await make_dataset("학습", ROWS)
    schedule(monkeypatch, tmp_path, "1")
    run_id = await _start(client, made.dataset.id, mode="once")

    # 실행
    await _run(db_session, run_id)

    # 확인: 버전 하나(가장 좋은 버전) · 고친 것 없음 · 판정 모델 없이 확신한 틀림은 애매(사람 확인)
    models = await system_training.list_models(db_session, dataset_id=made.dataset.id)
    assert [model.number for model in models] == [1]
    assert system_training.best_of(models) is models[0]
    assert models[0].fixes == {}
    assert models[0].metrics["counts"]["data"] == 0
    assert models[0].metrics["counts"]["unsure"] > 0
    assert models[0].score is not None
    assert models[0].metrics["per_label"]


async def test_training_records_label_names_in_model_order_and_a_threshold_table(
    client, db_session, make_dataset, fake_base, monkeypatch, tmp_path
):
    # 준비
    made = await make_dataset("학습", ROWS)
    schedule(monkeypatch, tmp_path, "1")
    run_id = await _start(client, made.dataset.id, mode="once")
    labels = list(
        await db_session.scalars(
            select(Label.name).where(Label.dataset_id == made.dataset.id).order_by(Label.id)
        )
    )

    # 실행
    await _run(db_session, run_id)

    # 확인: 칸 차례(라벨 번호 순)의 이름 · 문턱마다 자동 수 ≥ 맞힌 수, 문턱이 오를수록 자동이 줄거나 같다
    [model] = await system_training.list_models(db_session, dataset_id=made.dataset.id)
    assert model.settings["label_names"] == labels
    table = model.metrics["thresholds"]
    assert [row["th"] for row in table] == list(training.THRESHOLD_STEPS)
    assert all(0 <= row["correct"] <= row["auto"] <= model.eval_count for row in table)
    assert [row["auto"] for row in table] == sorted((row["auto"] for row in table), reverse=True)


async def test_migration_fills_label_names_and_thresholds_of_versions_trained_before(
    db_session, make_dataset
):
    # 준비: 라벨 이름 · 문턱 표를 적기 전에 학습한 버전(문장마다 예측만 있음, 평가셋 둘 중 하나는 낮은 확률로 틀림)
    made = await make_dataset("학습", ROWS)
    records = list(
        await db_session.scalars(
            select(Record).where(Record.dataset_id == made.dataset.id).order_by(Record.id)
        )
    )
    model = TrainedModel(
        dataset_id=made.dataset.id,
        module="classification",
        number=1,
        status=TrainingStatus.DONE,
        base_model=system_training.BASE_MODEL_NAME,
        device="cpu",
        score=0.5,
        metrics={"accuracy": 0.5},
    )
    db_session.add(model)
    await db_session.flush()
    other = next(record.label_id for record in records if record.label_id != records[0].label_id)
    db_session.add_all(
        ModelPrediction(
            model_id=model.id,
            record_id=record.id,
            in_eval=index < 2,
            label_id=record.label_id,
            predicted_label_id=record.label_id if index != 1 else other,
            predicted_prob=0.95 if index != 1 else 0.6,
            label_prob=0.9,
        )
        for index, record in enumerate(records)
        if record.label_id is not None
    )
    await db_session.commit()
    names = dict(
        (
            await db_session.execute(
                select(Label.id, Label.name).where(Label.dataset_id == made.dataset.id)
            )
        ).all()
    )
    expected_labels = [
        names[label_id] for label_id in sorted({r.label_id for r in records if r.label_id})
    ]
    dataset_id = made.dataset.id
    config = Config(str(ALEMBIC_INI))

    # 실행
    await asyncio.to_thread(command.downgrade, config, "0031")
    await asyncio.to_thread(command.upgrade, config, "head")

    # 확인: 문턱 0.5에선 둘 다 자동(하나 틀림), 0.8부터는 맞힌 하나만
    db_session.expire_all()
    filled = await system_training.get_model(db_session, dataset_id=dataset_id, number=1)
    assert filled.settings["label_names"] == expected_labels
    table = {row["th"]: (row["auto"], row["correct"]) for row in filled.metrics["thresholds"]}
    assert table[0.5] == (2, 1)
    assert table[0.8] == (1, 1)
    assert filled.metrics["accuracy"] == 0.5


async def test_training_records_the_board_and_the_data_key_of_its_predictions(
    client, db_session, make_dataset, fake_base, monkeypatch, tmp_path
):
    # 준비
    made = await make_dataset("학습", ROWS)
    schedule(monkeypatch, tmp_path, "1")
    run_id = await _start(client, made.dataset.id, mode="once")

    # 실행
    await _run(db_session, run_id)

    # 확인: 지표는 리더보드 차례로, F1은 버전 점수와 같고, 지문은 남긴 예측(학습할 때 라벨 · 분할)으로 다시 세어도 같다
    model = (await system_training.list_models(db_session, dataset_id=made.dataset.id))[0]
    board = model.metrics["board"]
    assert [item["name"] for item in board] == ["Accuracy", "Precision", "Recall", "F1"]
    assert board[-1]["value"] == model.score
    predictions = await db_session.execute(
        select(
            ModelPrediction.record_id,
            ModelPrediction.label_id,
            ModelPrediction.in_eval,
            Record.text,
        )
        .join(Record, Record.id == ModelPrediction.record_id)
        .where(ModelPrediction.model_id == model.id)
    )
    assert model.data_key == system_training.data_key(
        (rid, (label, body), is_eval) for rid, label, is_eval, body in predictions
    )


async def test_migration_fills_the_board_and_data_key_of_versions_trained_before(
    db_session, make_dataset
):
    # 준비: 지표 · 지문을 적기 전에 학습한 버전(라벨별 지표와 문장마다 예측만 있음, 셋째 라벨은 평가셋에 없음)
    made = await make_dataset("학습", ROWS)
    records = list(
        await db_session.scalars(
            select(Record).where(Record.dataset_id == made.dataset.id).order_by(Record.id)
        )
    )
    per_label = [
        {"precision": 1.0, "recall": 0.5, "f1": 0.6667, "support": 2},
        {"precision": 0.5, "recall": 1.0, "f1": 0.6667, "support": 1},
        {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0},
    ]
    model = TrainedModel(
        dataset_id=made.dataset.id,
        module="classification",
        number=1,
        status=TrainingStatus.DONE,
        base_model=system_training.BASE_MODEL_NAME,
        device="cpu",
        score=0.6667,
        metrics={"accuracy": 0.75, "macro_f1": 0.6667, "per_label": per_label},
    )
    db_session.add(model)
    await db_session.flush()
    db_session.add_all(
        ModelPrediction(
            model_id=model.id,
            record_id=record.id,
            in_eval=index == 0,
            label_id=record.label_id,
            predicted_label_id=record.label_id,
            predicted_prob=0.9,
            label_prob=0.9,
        )
        for index, record in enumerate(records)
    )
    await db_session.commit()
    # 0031 당시에는 본문을 저장하지 않아 당시 형식으로만 복원할 수 있다.
    legacy = "\n".join(
        f"{record.id}:{record.label_id}:{int(index == 0)}" for index, record in enumerate(records)
    )
    expected_key = hashlib.sha256(legacy.encode()).hexdigest()[:16]
    dataset_id = made.dataset.id
    config = Config(str(ALEMBIC_INI))

    # 실행: 지문 칸이 없던 버전으로 내렸다가 다시 올린다(alembic은 제 이벤트 루프를 돌려 스레드에서 부른다)
    await asyncio.to_thread(command.downgrade, config, "0030")
    await asyncio.to_thread(command.upgrade, config, "head")

    # 확인: 매크로 평균은 평가셋에 있는 라벨만 센다
    db_session.expire_all()
    filled = await system_training.get_model(db_session, dataset_id=dataset_id, number=1)
    assert filled.data_key == expected_key
    assert filled.metrics["board"] == [
        {"name": "Accuracy", "value": 0.75},
        {"name": "Precision", "value": 0.75},
        {"name": "Recall", "value": 0.75},
        {"name": "F1", "value": 0.6667},
    ]


def _hub_base(folder: Path, *, max_tokens: int = 16, layers: int = 2) -> None:
    """받은 베이스 모델처럼 폴더를 꾸민다: dent.json + vocab.txt(낱말 하나가 토큰 하나)."""
    folder.mkdir(parents=True, exist_ok=True)
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", *(f"w{index}" for index in range(40))]
    (folder / "vocab.txt").write_text("\n".join(words), encoding="utf-8")
    manifest = {
        "name": "owner/tiny-bert",
        "revision": "a" * 40,
        "weight_bytes": 1_000_000,
        "model_type": "bert",
        "layers": layers,
        "hidden": 64,
        "max_tokens": max_tokens,
    }
    (folder / "dent.json").write_text(json.dumps(manifest), encoding="utf-8")


async def test_a_downloaded_base_model_sets_layers_length_limit_and_reaches_the_trainer(
    client, db_session, make_dataset, fake_base, monkeypatch, tmp_path
):
    # 준비: 층 2 · 받는 가장 긴 입력 16토큰인 받은 모델
    folder = base_models.base_folder(get_settings(), "owner/tiny-bert")
    _hub_base(folder)
    made = await make_dataset("학습", ROWS)
    schedule(monkeypatch, tmp_path, "1")

    try:
        # 실행
        plan = await client.get(
            f"{API}/datasets/{made.dataset.id}/training/plan", params={"base": "owner/tiny-bert"}
        )
        run_id = await _start(client, made.dataset.id, mode="once", base="owner/tiny-bert")
        await _run(db_session, run_id)

        # 확인: 층 · 최대 길이는 그 모델의 것, 버전의 베이스 모델 · 학습 프로세스의 폴더도 그 모델
        body = plan.json()
        assert body["base_model"] == "owner/tiny-bert"
        assert [item["name"] for item in body["bases"]] == [
            system_training.BASE_MODEL_NAME,
            "owner/tiny-bert",
        ]
        assert (body["settings"]["unfreeze"], body["settings"]["max_len"]) == (2, 16)
        assert body["tokens_by"] == "tokenizer"
        [model] = await system_training.list_models(db_session, dataset_id=made.dataset.id)
        assert model.base_model == "owner/tiny-bert"
        work = system_training.model_folder(get_settings(), dataset_id=made.dataset.id, number=1)
        spec = json.loads((work / system_training.SPEC_FILE_NAME).read_text(encoding="utf-8"))
        assert spec["base"] == str(folder)
    finally:
        shutil.rmtree(folder.parent, ignore_errors=True)


async def test_training_plan_returns_404_for_an_unknown_base_model(client, make_dataset):
    # 준비
    made = await make_dataset("학습", ROWS)

    # 실행
    response = await client.get(
        f"{API}/datasets/{made.dataset.id}/training/plan", params={"base": "owner/missing"}
    )

    # 확인
    assert response.status_code == status.HTTP_404_NOT_FOUND
    assert response.json() == {"detail": base_models.NOT_FOUND_MESSAGE}


async def test_manual_settings_reach_the_trainer_and_the_model_record(
    client, db_session, make_dataset, fake_base, monkeypatch, tmp_path
):
    # 준비: 층 · 학습률 · 에폭 · 배치 · 길이 · 폴드를 직접 정하고 한 번 학습
    made = await make_dataset("학습", ROWS)
    schedule(monkeypatch, tmp_path, "1")
    manual = {"lr": 3e-5, "epochs": 3, "batch": 8, "folds": 3}
    run_id = await _start(client, made.dataset.id, mode="once", settings=manual)

    # 실행
    await _run(db_session, run_id)

    # 확인: 버전의 설정과 학습 프로세스에 넘긴 설정이 직접 정한 값이다
    [model] = await system_training.list_models(db_session, dataset_id=made.dataset.id)
    assert {key: model.settings[key] for key in manual} == manual
    assert model.settings["manual"] == list(manual)
    folder = system_training.model_folder(get_settings(), dataset_id=made.dataset.id, number=1)
    spec = json.loads((folder / system_training.SPEC_FILE_NAME).read_text(encoding="utf-8"))
    assert {key: spec[key] for key in manual} == manual
    assert set(spec["split"]) == {-1, 0, 1, 2}


async def test_chosen_split_roles_reach_the_trainer_and_the_model_record(
    client, db_session, make_dataset, fake_base, monkeypatch, tmp_path
):
    # 준비: 학습용 · 평가용을 바꿔 고르고 한 번 학습
    made = await make_dataset(
        "자리 바꿈",
        [
            Row(row.text, row.label, split="test" if i % 2 else "train")
            for i, row in enumerate(ROWS)
        ],
    )
    schedule(monkeypatch, tmp_path, "1")
    train, test = made.splits["train"], made.splits["eval"]
    eval_before = sum(1 for record in made.records if record.split_id == train)
    run_id = await _start(
        client, made.dataset.id, mode="once", splits=[f"{train}:eval", f"{test}:train"]
    )

    # 실행
    await _run(db_session, run_id)

    # 확인: 학습용 분할의 문장으로 평가하고, 버전에 자리마다 분할 이름이 남는다
    [model] = await system_training.list_models(db_session, dataset_id=made.dataset.id)
    assert model.settings["splits"] == {"eval": ["train"], "train": ["test"]}
    assert model.eval_count == eval_before
    folder = system_training.model_folder(get_settings(), dataset_id=made.dataset.id, number=1)
    spec = json.loads((folder / system_training.SPEC_FILE_NAME).read_text(encoding="utf-8"))
    assert spec["split"].count(-1) == eval_before


async def test_auto_settings_leave_the_model_record_without_manual_fields(
    client, db_session, make_dataset, fake_base, monkeypatch, tmp_path
):
    # 준비: 설정을 비우고(자동) 한 번 학습
    made = await make_dataset("학습", ROWS)
    schedule(monkeypatch, tmp_path, "1")
    run_id = await _start(client, made.dataset.id, mode="once", settings=None)

    # 실행
    await _run(db_session, run_id)

    # 확인: 학습 에이전트의 값(전체 층 · cpu 배치 16)이고 직접 정한 칸이 없다
    [model] = await system_training.list_models(db_session, dataset_id=made.dataset.id)
    assert model.settings["unfreeze"] == system_training.BASE_MODEL_LAYERS
    assert model.settings["batch"] == training.BATCH_BY_KIND["cpu"]
    assert model.settings["manual"] == []


async def test_search_picks_the_learning_rate_with_the_best_cross_validated_score(
    client, db_session, make_dataset, fake_base, monkeypatch, tmp_path
):
    # 준비: 3e-5만 교차 검증 예측을 덜 틀리는 가짜, 학습률은 자동(찾기)
    made = await make_dataset("학습", ROWS)
    schedule(monkeypatch, tmp_path, "1")
    monkeypatch.setenv("TADA_FAKE_BEST_LR", "3e-5")
    run_id = await _start(client, made.dataset.id, mode="once")

    # 실행
    await _run(db_session, run_id)

    # 확인: 후보 넷을 재고 위 둘을 더 잰 뒤 3e-5로 학습했다(버전은 하나, 찾기는 버전으로 세지 않음)
    [model] = await system_training.list_models(db_session, dataset_id=made.dataset.id)
    assert model.settings["lr"] == 3e-5
    assert model.settings["search"]["picked"] == 3e-5
    assert set(model.settings["search"]["lr"]) == {
        training.rate_text(rate) for rate in training.SEARCH_LEARNING_RATES
    }
    calls = (tmp_path / "fake-trainer" / "lrs").read_text().split()
    searched = [call for call in calls if call.endswith(":0")]
    assert len(searched) == len(training.SEARCH_LEARNING_RATES) + training.SEARCH_KEEP
    assert calls[-1] == "3e-05:1"


async def test_search_is_skipped_when_the_learning_rate_is_set_by_hand(
    client, db_session, make_dataset, fake_base, monkeypatch, tmp_path
):
    # 준비
    made = await make_dataset("학습", ROWS)
    schedule(monkeypatch, tmp_path, "1")
    run_id = await _start(client, made.dataset.id, mode="once", settings={"lr": 5e-5})
    plan = await client.get(f"{API}/datasets/{made.dataset.id}/training/plan", params={"lr": 5e-5})

    # 실행
    await _run(db_session, run_id)

    # 확인: 찾기 없이 정한 학습률로 한 번만 학습했다
    assert plan.json()["search_share"] is None
    [model] = await system_training.list_models(db_session, dataset_id=made.dataset.id)
    assert model.settings["lr"] == 5e-5
    assert "search" not in model.settings
    assert (tmp_path / "fake-trainer" / "lrs").read_text().split() == ["5e-05:1"]


async def test_a_typed_learning_rate_between_the_choices_reaches_the_trainer(
    client, db_session, make_dataset, fake_base, monkeypatch, tmp_path
):
    # 준비: 후보(1e-5 · 2e-5 · 3e-5 · 5e-5)에 없는 값을 적는다
    made = await make_dataset("학습", ROWS)
    schedule(monkeypatch, tmp_path, "1")
    run_id = await _start(client, made.dataset.id, mode="once", settings={"lr": 2.5e-5})

    # 실행
    await _run(db_session, run_id)

    # 확인: 적은 값 그대로 학습했다
    [model] = await system_training.list_models(db_session, dataset_id=made.dataset.id)
    assert model.settings["lr"] == 2.5e-5
    assert (tmp_path / "fake-trainer" / "lrs").read_text().split() == ["2.5e-05:1"]


def test_rate_and_minutes_texts_keep_typed_values():
    # 실행 · 확인: 적은 학습률이 반올림되어 보이지 않고, 시간은 시간 · 분으로
    assert [training.rate_text(rate) for rate in (2e-5, 2.5e-5, 1.25e-4, 1e-3)] == [
        "2e-5",
        "2.5e-5",
        "1.25e-4",
        "1e-3",
    ]
    assert [training.minutes_text(minutes) for minutes in (0, 45, 120, 90)] == [
        "나아지지 않을 때까지",
        "45분",
        "2시간",
        "1시간 30분",
    ]


async def test_auto_training_takes_a_typed_time_limit(client, db_session, make_dataset, fake_base):
    # 준비
    made = await make_dataset("학습", ROWS)
    await _connect_decision_model(db_session)

    # 실행
    plan = await client.get(f"{API}/datasets/{made.dataset.id}/training/plan")
    run_id = await _start(client, made.dataset.id, mode="auto", minutes=45)

    # 확인: 화면이 쓸 범위 · 버전 상한을 싣고, 적은 시간이 작업에 그대로 간다
    assert plan.json()["minutes_range"] == list(system_training.TRAINING_MINUTES_RANGE)
    assert plan.json()["max_models"] == training.MAX_MODELS
    run = await helper_service.get_run(db_session, run_id=run_id)
    assert run.job_id is not None
    job = await jobs.get_job(db_session, job_id=run.job_id)
    assert job.params["minutes"] == 45


async def test_training_plan_reestimates_memory_and_time_for_manual_settings(
    client, make_dataset, fake_base
):
    # 준비
    made = await make_dataset("학습", ROWS)

    # 실행: 자동 계획, 작은 배치 · 적은 에폭으로 직접 정한 계획, 많은 에폭으로 직접 정한 계획
    url = f"{API}/datasets/{made.dataset.id}/training/plan"
    auto = await client.get(url)
    fewer = await client.get(url, params={"batch": 8, "epochs": 3})
    longer = await client.get(url, params={"epochs": 20})

    # 확인: 직접 정한 칸만 바뀌고, 메모리 · 시간 어림이 그만큼 줄거나 는다
    assert auto.status_code == fewer.status_code == longer.status_code == status.HTTP_200_OK
    auto_plan, fewer_plan, longer_plan = auto.json(), fewer.json(), longer.json()
    assert auto_plan["manual"] == [] and auto_plan["settings"] == auto_plan["auto"]
    assert fewer_plan["manual"] == ["epochs", "batch"]
    assert fewer_plan["settings"]["batch"] == 8
    assert fewer_plan["settings"]["unfreeze"] == system_training.BASE_MODEL_LAYERS
    assert auto_plan["search_share"] and fewer_plan["search_share"]

    def cpu_row(plan: dict) -> dict:
        return next(row for row in plan["devices"] if row["key"] == "cpu")

    assert cpu_row(fewer_plan)["need_bytes"] < cpu_row(auto_plan)["need_bytes"]
    assert cpu_row(fewer_plan)["seconds"] < cpu_row(auto_plan)["seconds"]
    assert cpu_row(longer_plan)["need_bytes"] == cpu_row(auto_plan)["need_bytes"]
    assert cpu_row(longer_plan)["seconds"] > cpu_row(auto_plan)["seconds"]
    manual_plan = longer_plan
    assert set(manual_plan["choices"]) == {"lr", "folds"}
    assert set(manual_plan["ranges"]) == set(training.SETTING_KEYS)
    assert manual_plan["ranges"]["epochs"] == list(system_training.EPOCHS_RANGE)
    assert manual_plan["device_auto"]["cpu"]["batch"] == training.BATCH_BY_KIND["cpu"]
    assert manual_plan["device_auto"]["cpu"]["unfreeze"] == system_training.BASE_MODEL_LAYERS


def test_device_plan_trains_all_layers_and_marks_a_small_gpu_as_not_fitting():
    # 준비: 넉넉한 GPU · 작은 GPU · CPU
    gib = 1024**3
    devices = [
        Device(
            key="cuda:0", label="GPU 0", name="큰 GPU", total_bytes=48 * gib, free_bytes=40 * gib
        ),
        Device(
            key="cuda:1", label="GPU 1", name="작은 GPU", total_bytes=8 * gib, free_bytes=7 * gib
        ),
        Device(key="cpu", label="CPU", name="16코어", total_bytes=64 * gib, free_bytes=40 * gib),
    ]

    # 실행
    rows, device_auto = training.device_plan(
        devices,
        pool_rows=1_000,
        longest_tokens=60,
        manual={},
        base=base_models.get_base_model(get_settings(), None),
    )

    # 확인: 어느 장치든 전체 층이고, 전체가 안 들어가는 작은 GPU는 '안 들어감', 큰 GPU를 권한다
    by_key = {row.key: row for row in rows}
    assert {settings.unfreeze for settings in device_auto.values()} == {
        system_training.BASE_MODEL_LAYERS
    }
    assert by_key["cuda:1"].fit == "no"
    assert [row.key for row in rows if row.recommended] == ["cuda:0"]


async def test_training_returns_422_when_a_manual_setting_is_out_of_range(
    client, make_dataset, fake_base
):
    # 준비
    made = await make_dataset("학습", ROWS)

    # 실행
    plan = await client.get(f"{API}/datasets/{made.dataset.id}/training/plan", params={"lr": 0.5})
    start = await client.post(
        f"{API}/datasets/{made.dataset.id}/training",
        json={"device": "cpu", "mode": "once", "settings": {"batch": 500}},
    )
    too_long = [
        await client.post(
            f"{API}/datasets/{made.dataset.id}/training",
            json={"device": "cpu", "mode": "auto", "minutes": minutes},
        )
        for minutes in (-1, system_training.TRAINING_MINUTES_RANGE[1] + 1)
    ]

    # 확인
    assert plan.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert start.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert [response.status_code for response in too_long] == [
        status.HTTP_422_UNPROCESSABLE_CONTENT
    ] * 2


async def test_deleting_the_dataset_removes_its_model_files(
    client, db_session, make_dataset, fake_base, monkeypatch, tmp_path
):
    # 준비: 한 번 학습해 모델 파일 폴더가 생긴다
    made = await make_dataset("학습", ROWS)
    schedule(monkeypatch, tmp_path, "1")
    run_id = await _start(client, made.dataset.id, mode="once")
    await _run(db_session, run_id)
    folder = system_training.model_folder(get_settings(), dataset_id=made.dataset.id, number=1)
    assert folder.is_dir()

    # 실행
    response = await client.delete(f"{API}/datasets/{made.dataset.id}")

    # 확인
    assert response.status_code == status.HTTP_204_NO_CONTENT
    assert not folder.parent.exists()


async def test_training_rows_split_the_same_text_the_same_way_in_another_dataset(
    db_session, make_dataset
):
    # 준비: 같은 문장을 다른 순서로 가져온 두 데이터셋
    first = await make_dataset("학습 하나", ROWS)
    second = await make_dataset("학습 둘", list(reversed(ROWS)))

    # 실행
    rows_one = await training.training_rows(db_session, dataset_id=first.dataset.id, folds=5)
    rows_two = await training.training_rows(db_session, dataset_id=second.dataset.id, folds=5)

    # 확인: 평가셋 · 폴드가 문장 번호가 아니라 글로 정해진다
    assert {row.text: row.split for row in rows_one} == {row.text: row.split for row in rows_two}
    assert any(row.split < 0 for row in rows_one)


async def test_probe_halves_the_auto_batch_until_it_fits(
    client, db_session, make_dataset, fake_base, monkeypatch, tmp_path
):
    # 준비: 배치 8까지만 들어가는 장치처럼 둔다(cpu 자동 배치 16)
    made = await make_dataset("학습", ROWS)
    schedule(monkeypatch, tmp_path, "1")
    monkeypatch.setenv("TADA_FAKE_PROBE_MAX_BATCH", "8")
    run_id = await _start(client, made.dataset.id, mode="once", settings={"lr": 2e-5})

    # 실행
    await _run(db_session, run_id)

    # 확인: 16에서 모자라 8로 다시 보고, 그 배치로 학습했다
    [model] = await system_training.list_models(db_session, dataset_id=made.dataset.id)
    assert model.settings["batch"] == 8
    assert model.settings["memory"]["halved"] == 1
    probes = (tmp_path / "fake-trainer" / "probes").read_text().split()
    assert probes == ["16:0", "8:1"]


async def test_probe_stops_the_run_when_a_hand_set_batch_does_not_fit(
    client, db_session, make_dataset, fake_base, monkeypatch, tmp_path
):
    # 준비: 배치를 직접 32로 정했는데 8까지만 들어간다
    made = await make_dataset("학습", ROWS)
    schedule(monkeypatch, tmp_path, "1")
    monkeypatch.setenv("TADA_FAKE_PROBE_MAX_BATCH", "8")
    run_id = await _start(client, made.dataset.id, mode="once", settings={"lr": 2e-5, "batch": 32})

    # 실행
    await _run(db_session, run_id)

    # 확인: 버전을 만들지 않고 까닭과 함께 실패한다
    run = await helper_service.get_run(db_session, run_id=run_id)
    assert run.status == HelperRunStatus.FAILED
    assert "장치 메모리가 모자랍니다" in (run.error or "")
    assert await system_training.list_models(db_session, dataset_id=made.dataset.id) == []


def test_max_len_comes_from_the_longest_sentence_in_tokens(monkeypatch, tmp_path):
    # 준비: 낱말 하나가 토큰 하나인 토크나이저와 가장 긴 문장 20낱말
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    words = [f"w{index}" for index in range(30)]
    tokenizer = Tokenizer(
        WordLevel({word: index for index, word in enumerate(words)}, unk_token="w0")
    )
    tokenizer.pre_tokenizer = Whitespace()
    place_default_base(monkeypatch, tmp_path)
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    rows = [
        training.TrainingRow(record_id=1, text=" ".join(words[:5]), label_id=1, split=0),
        training.TrainingRow(record_id=2, text=" ".join(words[:20]), label_id=1, split=0),
    ]

    # 실행
    longest, measured_by = training.longest_tokens(
        rows, base_models.get_base_model(get_settings(), None)
    )

    # 확인: 20토큰 → 조금 크게 8의 배수(24)
    assert (longest, measured_by) == (20, "tokenizer")
    assert training.max_len_for(longest) == 24
    assert training.max_len_for(100_000) == training.MODEL_MAX_TOKENS


# ---------- 시작 조건 ----------


async def test_start_training_returns_422_when_base_model_is_missing(client, make_dataset):
    # 준비
    made = await make_dataset("학습", ROWS)

    # 실행
    response = await client.post(
        f"{API}/datasets/{made.dataset.id}/training", json={"device": "cpu", "mode": "once"}
    )

    # 확인
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert response.json() == {"detail": system_training.BASE_MODEL_MISSING_MESSAGE}


async def test_start_training_returns_422_when_training_packages_are_missing(
    client, make_dataset, fake_base, monkeypatch
):
    # 준비
    made = await make_dataset("학습", ROWS)
    monkeypatch.setattr(system_training, "missing_packages", lambda: ["torch", "transformers"])

    # 실행
    state = await client.get(f"{API}/datasets/{made.dataset.id}/training")
    response = await client.post(
        f"{API}/datasets/{made.dataset.id}/training", json={"device": "cpu", "mode": "once"}
    )

    # 확인
    message = system_training.packages_missing_message(["torch", "transformers"])
    assert state.json()["plan"]["blocked"] == message
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert response.json() == {"detail": message}


async def test_start_training_returns_422_for_an_unknown_device(client, make_dataset, fake_base):
    # 준비
    made = await make_dataset("학습", ROWS)

    # 실행
    response = await client.post(
        f"{API}/datasets/{made.dataset.id}/training", json={"device": "cuda:9", "mode": "once"}
    )

    # 확인
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert response.json() == {"detail": "이 PC에 없는 장치입니다: cuda:9"}


async def test_start_training_returns_422_when_auto_has_no_decision_model(
    client, make_dataset, fake_base
):
    # 준비
    made = await make_dataset("학습", ROWS)

    # 실행
    response = await client.post(
        f"{API}/datasets/{made.dataset.id}/training", json={"device": "cpu", "mode": "auto"}
    )

    # 확인
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert response.json() == {"detail": training.DECISION_MODEL_NEEDED_MESSAGE}


async def test_start_training_returns_422_when_there_are_too_few_sentences(
    client, make_dataset, fake_base
):
    # 준비
    made = await make_dataset("학습", ROWS[:10])

    # 실행
    response = await client.post(
        f"{API}/datasets/{made.dataset.id}/training", json={"device": "cpu", "mode": "once"}
    )

    # 확인
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert response.json() == {"detail": training.TOO_FEW_MESSAGE}


async def test_start_training_returns_409_while_the_data_helper_runs(
    client, db_session, make_dataset, fake_base
):
    # 준비: 데이터 에이전트가 도는 중
    made = await make_dataset("학습", ROWS)
    db_session.add(
        HelperRun(
            module="classification",
            dataset_id=made.dataset.id,
            status=HelperRunStatus.RUNNING.value,
        )
    )
    await db_session.commit()

    # 실행
    response = await client.post(
        f"{API}/datasets/{made.dataset.id}/training", json={"device": "cpu", "mode": "once"}
    )

    # 확인
    assert response.status_code == status.HTTP_409_CONFLICT
    assert response.json() == {"detail": training.ALREADY_RUNNING_MESSAGE}


async def test_training_state_returns_404_for_an_unknown_dataset(client):
    # 실행
    response = await client.get(f"{API}/datasets/999999/training")

    # 확인
    assert response.status_code == status.HTTP_404_NOT_FOUND


# ---------- 멈추기 · 끝내기 ----------


async def test_stopping_during_training_stops_the_model_and_the_run(
    client, db_session, make_dataset, fake_base, monkeypatch, tmp_path
):
    # 준비: 학습 프로세스가 진행을 낸 뒤에 멈추라고 한 것처럼 둔다(학습률을 정해 설정 찾기 없이 바로 학습)
    made = await make_dataset("학습", ROWS)
    schedule(monkeypatch, tmp_path, "1")
    run_id = await _start(client, made.dataset.id, mode="once", settings={"lr": 2e-5})
    calls = {"count": 0}

    async def stop_after_start(_db, *, run_id: int) -> bool:
        calls["count"] += 1
        return calls["count"] > 1

    monkeypatch.setattr(helper_service, "is_stop_requested", stop_after_start)

    # 실행
    await _run(db_session, run_id)

    # 확인
    run = await helper_service.get_run(db_session, run_id=run_id)
    assert run.status == HelperRunStatus.STOPPED
    models = await system_training.list_models(db_session, dataset_id=made.dataset.id)
    assert [model.status for model in models] == [TrainingStatus.STOPPED]
    job = await jobs.get_job(db_session, job_id=run.job_id)
    assert job.status == JobStatus.CANCELED


async def test_stopping_during_the_search_leaves_no_model_and_no_search_files(
    client, db_session, make_dataset, fake_base, monkeypatch, tmp_path
):
    # 준비: 설정 찾기의 첫 후보가 진행을 낸 뒤에 멈추라고 한 것처럼 둔다
    made = await make_dataset("학습", ROWS)
    schedule(monkeypatch, tmp_path, "1")
    run_id = await _start(client, made.dataset.id, mode="once")
    calls = {"count": 0}

    async def stop_after_start(_db, *, run_id: int) -> bool:
        calls["count"] += 1
        return calls["count"] > 1

    monkeypatch.setattr(helper_service, "is_stop_requested", stop_after_start)

    # 실행
    await _run(db_session, run_id)

    # 확인: 버전은 없고 후보 학습 폴더도 남지 않는다
    run = await helper_service.get_run(db_session, run_id=run_id)
    assert run.status == HelperRunStatus.STOPPED
    assert await system_training.list_models(db_session, dataset_id=made.dataset.id) == []
    trained = get_settings().embedded_models_path / system_training.TRAINED_DIR_NAME
    assert not list((trained / str(made.dataset.id)).glob("search-*"))


async def test_finish_training_returns_409_when_nothing_runs(client, make_dataset):
    # 준비
    made = await make_dataset("학습", ROWS)

    # 실행
    response = await client.post(f"{API}/datasets/{made.dataset.id}/training/finish")

    # 확인
    assert response.status_code == status.HTTP_409_CONFLICT
    assert response.json() == {"detail": training.NOT_RUNNING_MESSAGE}


async def test_finish_training_marks_the_run_to_finish_with_the_best(
    client, db_session, make_dataset, fake_base, monkeypatch, tmp_path
):
    # 준비
    made = await make_dataset("학습", ROWS)
    await _connect_decision_model(db_session)
    schedule(monkeypatch, tmp_path, "1")
    run_id = await _start(client, made.dataset.id)

    # 실행
    response = await client.post(f"{API}/datasets/{made.dataset.id}/training/finish")

    # 확인
    assert response.status_code == status.HTTP_200_OK
    run = await helper_service.get_run(db_session, run_id=run_id)
    assert run.stop_requested
    assert run.permission == {training.FINISH_FLAG: True}


# ---------- 읽기 · 쓰는 모델 ----------


async def test_training_state_and_model_reads_show_plan_models_buckets_and_rows(
    client, db_session, make_dataset, fake_base, monkeypatch, tmp_path
):
    # 준비
    made = await make_dataset("학습", ROWS)
    await _connect_decision_model(db_session)
    schedule(monkeypatch, tmp_path, "2,1,3,3")
    run_id = await _start(client, made.dataset.id)
    await _run(db_session, run_id)
    dataset_id = made.dataset.id

    # 실행
    state = (await client.get(f"{API}/datasets/{dataset_id}/training")).json()
    detail = (await client.get(f"{API}/datasets/{dataset_id}/training/models/1")).json()
    wrong = (
        await client.get(f"{API}/datasets/{dataset_id}/training/models/1/rows?bucket=data")
    ).json()
    eval_rows = (
        await client.get(
            f"{API}/datasets/{dataset_id}/training/models/1/rows?eval=true&wrong=false"
        )
    ).json()
    eval_correct = (
        await client.get(
            f"{API}/datasets/{dataset_id}/training/models/1/rows?eval=true&result=correct"
        )
    ).json()
    eval_wrong = (
        await client.get(
            f"{API}/datasets/{dataset_id}/training/models/1/rows?eval=true&result=wrong"
        )
    ).json()
    helper_state = (await client.get(f"{API}/datasets/{dataset_id}/training/helper")).json()

    # 확인
    assert state["plan"]["rows"] == len(ROWS)
    assert "cpu" in [device["key"] for device in state["plan"]["devices"]]
    assert state["plan"]["blocked"] is None
    assert "used" not in state
    assert state["best"] == 2
    assert [model["number"] for model in state["models"]][-1] == 1
    assert state["run"]["kind"] == "training"
    assert detail["number"] == 1
    assert detail["samples"]["data"]
    # 확인: 평가셋 혼동 표의 수를 모두 더하면 평가셋 문장 수
    assert sum(cell["count"] for cell in detail["confusion"]) == state["models"][-1]["eval_count"]
    assert {row["bucket"] for row in wrong["items"]} == {"data"}
    assert all(WRONG_LABEL in row["text"] for row in wrong["items"])
    assert eval_rows["total"] == state["models"][-1]["eval_count"]
    # 확인: 맞음 · 틀림으로 거르고, 맞힌 수 · 틀린 수는 거르기와 상관없이 같고, 모두 보면 틀린 것이 먼저다
    wrong_total = eval_wrong["total"]
    assert wrong_total > 0
    assert all(row["correct"] for row in eval_correct["items"])
    assert all(not row["correct"] for row in eval_wrong["items"])
    assert eval_wrong["wrong_count"] == eval_rows["wrong_count"] == wrong_total
    assert (
        eval_correct["total"] == eval_correct["correct_count"] == eval_rows["total"] - wrong_total
    )
    assert [row["correct"] for row in eval_rows["items"]][:wrong_total] == [False] * wrong_total
    assert helper_state["run"]["id"] == run_id


async def test_records_can_be_filtered_by_the_best_model_bucket(
    client, db_session, make_dataset, fake_base, monkeypatch, tmp_path
):
    # 준비
    made = await make_dataset("학습", ROWS)
    schedule(monkeypatch, tmp_path, "1")
    run_id = await _start(client, made.dataset.id, mode="once")
    await _run(db_session, run_id)

    # 실행
    response = await client.get(
        f"{API}/datasets/{made.dataset.id}/records?model_bucket=unsure&limit=200"
    )

    # 확인: 가장 좋은 버전(#1)이 애매로 둔 문장(판정 모델 없이 확신한 '엉뚱' 틀림)만
    body = response.json()
    assert response.status_code == status.HTTP_200_OK
    unsure = await db_session.scalar(
        select(ModelPrediction.id).where(ModelPrediction.bucket == "unsure").limit(1)
    )
    assert unsure is not None
    assert body["total"] > 0
    assert all(WRONG_LABEL in item["text"] for item in body["items"])


async def test_one_training_row_is_blocked(db_session, make_dataset, fake_base):
    data = await make_dataset(
        "학습",
        [Row("학습1", "A", split="train")]
        + [Row(f"평가{i}", "B", split="test") for i in range(29)],
    )
    plan = await training.training_plan(db_session, dataset_id=data.dataset.id, device="cpu")
    assert plan.blocked is not None, (plan.rows, plan.eval_rows, plan.labels, plan.settings.folds)


async def test_text_edit_changes_the_training_data_key(
    client, db_session, make_dataset, fake_base, monkeypatch, tmp_path
):
    from tada.modules.classification import records as edits
    from tada.modules.classification.schemas import RecordUpdate

    data = await make_dataset("문장 편집", ROWS)
    did = data.dataset.id
    schedule(monkeypatch, tmp_path, "1,1")

    async def train():
        run = await _start(client, did, mode="once", settings={"lr": 2e-5})
        await _run(db_session, run)

    await train()
    q = next(x for x in data.records if x.split_id == data.splits["eval"])
    await edits.update_record(
        db_session,
        record_id=q.id,
        data=RecordUpdate(text="고친 다른 평가 문장", row_version=q.row_version),
    )
    await train()
    models = await system_training.list_models(db_session, dataset_id=did)
    assert len(models) == 2
    assert models[0].data_key != models[1].data_key


async def test_training_rejects_label_found_only_in_evaluation(db_session, make_dataset, fake_base):
    data = await make_dataset(
        "평가 전용 라벨",
        [Row(f"문장{i}", "A" if i % 2 else "B", split="train") for i in range(40)]
        + [Row("평가", "C", split="test")],
    )
    plan = await training.training_plan(db_session, dataset_id=data.dataset.id, device="cpu")
    assert plan.blocked and "평가에만" in plan.blocked
