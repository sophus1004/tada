"""학습의 바탕 테스트: 장치 맞음 · 권함, 학습 프로세스 띄우기
(진행 넘기기 · 결과 읽기 · 실패 까닭 · 멈추면 프로세스 끝내기), 바탕 모델 폴더 찾기, 지운 데이터셋의 모델 파일 정리,
버전 번호 매기기(마지막 번호 뒤로 · 데이터셋 수정 시각은 그대로), 학습 · 평가 데이터 지문.

학습 프로세스는 PyTorch 없이 도는 가짜 파이썬 글(-c)로 바꿔 잰다.
"""

import json
import sys

import pytest
from sqlalchemy import select

from tada.system import training
from tada.system.config import get_settings
from tada.system.devices import Device
from tada.system.exceptions import ExternalServiceError, InvalidInputError
from tada.system.models import Dataset, TrainedModel, TrainingStatus
from tests.system.helpers import make_trained_line

GIB = 1024**3


# ---------- 장치 ----------


def test_device_fits_marks_memory_and_recommends_the_roomiest_gpu():
    # 준비
    devices = [
        Device(
            key="cuda:0", label="GPU 0", name="RTX 4090", total_bytes=24 * GIB, free_bytes=20 * GIB
        ),
        Device(
            key="cuda:1",
            label="GPU 1",
            name="RTX 4090",
            total_bytes=24 * GIB,
            free_bytes=int(4.5 * GIB),
        ),
        Device(
            key="cuda:2", label="GPU 2", name="RTX 3060", total_bytes=12 * GIB, free_bytes=2 * GIB
        ),
        Device(key="cpu", label="CPU", name="16코어", total_bytes=64 * GIB, free_bytes=40 * GIB),
    ]

    # 실행
    fits = training.device_fits(
        need_bytes=4 * GIB, seconds_by_kind={"cuda": 60, "cpu": 900}, devices=devices
    )

    # 확인
    by_key = {row.key: row for row in fits}
    assert by_key["cuda:0"].fit == "fits"
    assert by_key["cuda:1"].fit == "tight"
    assert by_key["cuda:2"].fit == "no"
    assert by_key["cpu"].fit == "slow"
    assert by_key["cuda:0"].seconds == 60
    assert by_key["cpu"].seconds == 900
    assert [row.key for row in fits if row.recommended] == ["cuda:0"]


def test_device_fits_recommends_cpu_when_no_gpu_fits():
    # 준비
    devices = [
        Device(
            key="cuda:0", label="GPU 0", name="GT 1030", total_bytes=2 * GIB, free_bytes=1 * GIB
        ),
        Device(key="cpu", label="CPU", name="8코어", total_bytes=16 * GIB, free_bytes=8 * GIB),
    ]

    # 실행
    fits = training.device_fits(need_bytes=4 * GIB, seconds_by_kind={"cpu": 900}, devices=devices)

    # 확인
    assert [row.key for row in fits if row.recommended] == ["cpu"]


def test_no_recommended_device_when_the_cpu_cannot_fit_either():
    devices = [
        Device(key="mps", label="GPU", name="M4", total_bytes=24 * GIB, free_bytes=5 * GIB),
        Device(key="cpu", label="CPU", name="10코어", total_bytes=24 * GIB, free_bytes=5 * GIB),
    ]
    fits = training.device_fits(need_bytes=30 * GIB, seconds_by_kind={"cpu": 600}, devices=devices)
    assert all(row.fit == "no" and not row.recommended for row in fits)


def test_cpu_fit_checks_available_memory_and_falls_back_to_total_if_unknown():
    cpu = Device(key="cpu", label="CPU", name="", total_bytes=16 * GIB, free_bytes=4 * GIB)
    assert training.fit_of(cpu, 5 * GIB) == "no"
    assert training.fit_of(cpu, 4 * GIB) == "slow"
    total_only = Device(key="cpu", label="CPU", name="", total_bytes=4 * GIB)
    assert training.fit_of(total_only, 5 * GIB) == "no"
    assert training.fit_of(Device(key="cpu", label="CPU", name=""), 5 * GIB) == "slow"


def test_fit_of_apple_gpu_is_tight_beyond_free_memory_within_the_metal_limit():
    # 준비: 통합 메모리 24GB · 여유 9GB인 Apple GPU
    apple = Device(
        key="mps", label="Apple GPU", name="M4", total_bytes=24 * GIB, free_bytes=9 * GIB
    )

    # 실행 · 확인: 여유를 넘어도 Metal이 쓸 수 있는 한도(약 74%) 안이면 빠듯, 넘으면 안 들어감
    assert training.fit_of(apple, 6 * GIB) == "fits"
    assert training.fit_of(apple, 11 * GIB) == "tight"
    assert training.fit_of(apple, 19 * GIB) == "no"


def test_missing_packages_checks_only_training_packages(monkeypatch):
    # 준비: transformers만 없다
    monkeypatch.setattr(
        training.embedded_models, "_has_package", lambda name: name != "transformers"
    )

    # 실행 · 확인
    assert training.missing_packages() == ["transformers"]


# ---------- 학습 프로세스 ----------

FAKE_OK = """
import json, sys
from pathlib import Path
spec_path = Path(sys.argv[1])
spec = json.loads(spec_path.read_text(encoding="utf-8"))
print("loading weights...", flush=True)
for step in range(1, 4):
    print(json.dumps({"phase": "fold 1/1", "done": step, "total": 3}), flush=True)
(spec_path.parent / "result.json").write_text(json.dumps({"rows": len(spec["texts"]), "seconds": 1.0}))
"""

FAKE_FAIL = """
import sys
print("error: 장치 메모리가 모자랍니다(cuda:0). 다른 장치를 고르세요.", flush=True)
sys.exit(1)
"""

FAKE_SLOW = """
import json, sys, time
for step in range(1, 1000):
    print(json.dumps({"phase": "fold 1/1", "done": step, "total": 1000}), flush=True)
    time.sleep(0.05)
"""


def _command(script: str) -> list[str]:
    """가짜 학습 프로세스 (설정 파일 경로는 run_trainer가 뒤에 붙인다)."""
    return [sys.executable, "-c", script]


async def test_run_trainer_passes_progress_and_returns_result(tmp_path):
    # 준비
    seen: list[dict] = []

    async def on_progress(message: dict) -> None:
        seen.append(message)

    async def never() -> bool:
        return False

    # 실행
    result = await training.run_trainer(
        {"texts": ["가", "나"]},
        work_dir=tmp_path,
        on_progress=on_progress,
        should_stop=never,
        command=_command(FAKE_OK),
    )

    # 확인
    assert result == {"rows": 2, "seconds": 1.0}
    assert [message["done"] for message in seen] == [1, 2, 3]
    assert json.loads((tmp_path / training.SPEC_FILE_NAME).read_text(encoding="utf-8")) == {
        "texts": ["가", "나"]
    }


async def test_run_trainer_raises_the_trainer_reason_when_it_fails(tmp_path, monkeypatch):
    # 부모 프로세스의 기본 파이프 인코딩이 한글을 표현하지 못하는 경우를 재현한다.
    monkeypatch.setenv("PYTHONIOENCODING", "cp1252")

    # 준비
    async def ignore(_message: dict) -> None:
        return None

    async def never() -> bool:
        return False

    # 실행
    with pytest.raises(ExternalServiceError) as caught:
        await training.run_trainer(
            {"texts": []},
            work_dir=tmp_path,
            on_progress=ignore,
            should_stop=never,
            command=_command(FAKE_FAIL),
        )

    # 확인
    assert caught.value.message == (
        "학습이 실패했습니다 · 장치 메모리가 모자랍니다(cuda:0). 다른 장치를 고르세요."
    )


async def test_run_trainer_stops_the_process_when_asked(tmp_path):
    # 준비
    seen: list[int] = []

    async def on_progress(message: dict) -> None:
        seen.append(message["done"])

    async def after_three() -> bool:
        return len(seen) >= 3

    # 실행
    with pytest.raises(training.TrainingStopped):
        await training.run_trainer(
            {"texts": []},
            work_dir=tmp_path,
            on_progress=on_progress,
            should_stop=after_three,
            command=_command(FAKE_SLOW),
        )

    # 확인: 멈춘 뒤 더 진행하지 않는다
    assert len(seen) == 3
    assert not (tmp_path / training.RESULT_FILE_NAME).exists()


# ---------- 모델 파일 정리 ----------


async def test_discard_orphan_models_removes_only_folders_of_deleted_datasets(db_session):
    # 준비: 살아 있는 데이터셋과 지운 데이터셋의 모델 폴더
    settings = get_settings()
    alive = Dataset(module="classification", name="살아 있음")
    db_session.add(alive)
    await db_session.flush()
    gone_id = alive.id + 1_000
    for dataset_id in (alive.id, gone_id):
        folder = training.model_folder(settings, dataset_id=dataset_id, number=1)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "model.safetensors").write_bytes(b"0")

    # 실행
    removed = await training.discard_orphan_models(db_session, settings=settings)

    # 확인
    assert removed == 1
    assert training.model_folder(settings, dataset_id=alive.id, number=1).is_dir()
    assert not training.model_folder(settings, dataset_id=gone_id, number=1).parent.exists()
    training.remove_dataset_models(settings, dataset_id=alive.id)
    assert not training.model_folder(settings, dataset_id=alive.id, number=1).exists()


async def test_next_number_continues_after_the_last_number_and_keeps_the_dataset_time(db_session):
    # 준비: 버전 #1 · #2 기록만 남았지만 마지막으로 매긴 번호는 #3
    dataset = await make_trained_line(db_session, "고객 문의", [(1, 0.90, False), (2, 0.95, False)])
    dataset.last_model_number = 3
    await db_session.commit()
    updated_at = await db_session.scalar(select(Dataset.updated_at).where(Dataset.id == dataset.id))

    # 실행
    first = await training.next_number(db_session, dataset_id=dataset.id)
    second = await training.next_number(db_session, dataset_id=dataset.id)
    await db_session.commit()

    # 확인: 번호는 다시 쓰지 않고, 버전 번호는 데이터가 아니라 뜻 분석 이후 바뀜을 재는 시각을 건드리지 않는다
    assert (first, second) == (4, 5)
    stamp = await db_session.scalar(select(Dataset.updated_at).where(Dataset.id == dataset.id))
    assert stamp == updated_at


# ---------- 데이터 지문 ----------


def test_data_key_is_the_same_for_the_same_rows_in_any_order():
    # 준비
    rows = [(3, 7, False), (1, 7, True), (2, 8, False)]

    # 실행
    key = training.data_key(rows)

    # 확인
    assert key == training.data_key(list(reversed(rows)))
    assert len(key) == 16


def test_data_key_changes_when_a_label_or_the_split_changes():
    # 준비
    rows = [(1, 7, True), (2, 8, False)]

    # 실행
    relabeled = training.data_key([(1, 7, True), (2, 7, False)])
    moved = training.data_key([(1, 7, False), (2, 8, False)])

    # 확인
    assert len({training.data_key(rows), relabeled, moved}) == 3


async def test_files_to_keep_keeps_the_highest_scores_with_files(db_session):
    # 준비: #1 0.95 · #2 0.90 · #3 0.97 · #4 0.99(파일 없음) · #5 0.93
    dataset = await make_trained_line(
        db_session,
        "고객 문의",
        [
            (1, 0.95, True),
            (2, 0.90, True),
            (3, 0.97, True),
            (4, 0.99, False),
            (5, 0.93, True),
        ],
    )
    models = await training.list_models(db_session, dataset_id=dataset.id)

    # 실행
    kept = training.files_to_keep(models, count=3)

    # 확인: 파일 있는 버전의 점수 순으로 셋까지
    assert [model.number for model in kept] == [3, 1, 5]
    training.remove_dataset_models(get_settings(), dataset_id=dataset.id)


def test_embedding_keeps_latest_checkpoint_and_compares_scores_only_on_like_data():
    def version(n, score, key, eval_count=25):
        return TrainedModel(
            number=n,
            settings={"task": training.TASK_EMBEDDING},
            folder=f"model-{n}",
            metrics={"comparison": {"verified": True}},
            status=TrainingStatus.DONE,
            data_key=key,
            score=score,
            eval_count=eval_count,
        )

    old = [version(1, 0.99, "old"), version(2, 0.98, "old"), version(3, 0.97, "old")]
    first = version(4, 0.93, "new")
    assert training.best_of([*old, first]) is first
    assert training.files_to_keep([*old, first], count=3) == [first, *old[:2]]

    newest = version(5, 0.91, "new")
    models = [newest, *old, first]
    assert training.best_of(models) is first
    assert training.files_to_keep(models, count=1) == [first]
    assert training.files_to_keep(models, count=2) == [first, newest]

    newest.eval_count = 30
    assert training.best_of(models) is newest
    newest.kept = False
    assert training.files_to_keep(models, count=1) == [first]


async def test_keep_files_setting_defaults_to_three_and_rejects_out_of_range(db_session):
    # 실행 · 확인
    assert await training.get_keep_files(db_session) == training.DEFAULT_KEEP_FILES
    assert await training.set_keep_files(db_session, count=1) == 1
    assert await training.get_keep_files(db_session) == 1
    with pytest.raises(InvalidInputError):
        await training.set_keep_files(db_session, count=0)


async def test_keep_files_of_a_dataset_falls_back_to_the_last_value(db_session):
    # 준비: 지난번 값 5 · 데이터셋 하나는 2로 정함
    own = Dataset(module="classification", name="규정")
    other = Dataset(module="classification", name="고객 문의")
    db_session.add_all([own, other])
    await db_session.flush()
    await training.set_keep_files(db_session, count=5)
    await training.remember_keep_files(db_session, count=2, dataset_id=own.id)
    await training.set_keep_files(db_session, count=5)

    # 실행 · 확인: 정한 데이터셋은 제 값, 정하지 않은 데이터셋은 지난번 값
    assert await training.get_keep_files(db_session, dataset_id=own.id) == 2
    assert await training.get_keep_files(db_session, dataset_id=other.id) == 5
    assert await training.get_keep_files(db_session) == 5


# ---------- 부호 검정 · 버전 종류 ----------


def test_sign_test_p_is_one_without_disagreement_and_small_for_one_sided_wins():
    # 실행 · 확인: 엇갈림이 없으면 1, 4 : 0이면 1/16
    assert training.sign_test_p(0, 0) == 1.0
    assert training.sign_test_p(0, 4) == 1 / 16
    assert training.sign_test_p(2, 2) == 11 / 16


async def test_task_of_treats_old_versions_as_classification(db_session):
    # 준비
    dataset = await make_trained_line(db_session, "고객 문의", [(1, 0.9, False), (2, 0.8, False)])
    models = await training.list_models(db_session, dataset_id=dataset.id)
    models[0].settings = {"task": training.TASK_EMBEDDING}

    # 실행 · 확인
    assert training.task_of(models[0]) == training.TASK_EMBEDDING
    assert training.task_of(models[1]) == training.TASK_CLASSIFICATION


async def test_rolled_back_version_does_not_displace_the_best_kept_model(db_session):
    dataset = await make_trained_line(db_session, "되돌림", [(1, 0.9, True), (2, 0.9, True)])
    models = await training.list_models(db_session, dataset_id=dataset.id)
    models[0].kept = False
    kept = training.files_to_keep(models, count=1)
    assert kept == [training.best_of(models)]
    assert kept[0].number == 1
